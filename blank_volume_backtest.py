# -*- coding: utf-8 -*-
"""
中轴横盘+均价线连贯回测: 之后5个交易日内是否涨停 / 次日开盘买、第5日收盘卖
用法 (参数与原版相同, yml 不用改):
  python blank_volume_backtest.py --days 60 --shard 0/10
  python blank_volume_backtest.py --merge parts
"""
import argparse
import glob
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

import blank_volume_scan as s

BAND = 3.0      # 中轴横盘: 4日收盘都在基准价 ±3% 以内 (基准价=窗口前一日收盘)
GAP = 1.0       # 连贯: 每天开盘与前收相差 ≤1% (无跳空, 均价线不断层)
AMP = 3.0       # 连贯: 每天高低差 ≤前收的3% (价格贴着均价线)
SHRINK = 0.8    # 缩量: 4日均量 / 之前20日均量
HOLD = 5        # 向后观察天数
NAMES = ["连贯横盘(缩量)", "连贯横盘(不缩量)", "其他横盘", "非横盘"]
COLS = ["n", "zt5", "zt1", "up", "ret"]


def load(sym, bars=130):
    """[日期, 开, 收, 量, 高, 低]"""
    for i in range(3):
        try:
            r = requests.get(s.URL, params={"param": f"{sym},day,,,{bars},qfq"}, timeout=10)
            d = r.json()["data"][sym]
            rows = d.get("qfqday") or d.get("day") or []
            return [(x[0], float(x[1]), float(x[2]), float(x[5]),
                     float(x[3]), float(x[4])) for x in rows]
        except Exception:
            time.sleep(1 + i)
    return None


def one_stock(code, dates, signal_days):
    rows = load(s.symbol(code))
    if rows is None:
        return None
    pos = {x[0]: i for i, x in enumerate(rows)}
    at = {d: k for k, d in enumerate(dates)}
    limit = (20 if code.startswith(("30", "68")) else 10) - 0.3
    out = []
    for day in signal_days:
        i = pos.get(day)
        if i is None or i < 24 or i + HOLD >= len(rows):
            continue
        k = at[day]
        if [x[0] for x in rows[i + 1:i + HOLD + 1]] != dates[k + 1:k + HOLD + 1]:
            continue  # 之后有停牌
        pct = lambda j: (rows[j][2] / rows[j - 1][2] - 1) * 100
        if pct(i) >= limit:
            continue  # 信号日已涨停, 不算“启动前”
        ref = rows[i - 4][2]
        flat = all(abs(rows[j][2] / ref - 1) * 100 <= BAND for j in range(i - 3, i + 1))
        base = sum(x[3] for x in rows[i - 23:i - 3]) / 20
        shrink = base > 0 and sum(x[3] for x in rows[i - 3:i + 1]) / 4 / base <= SHRINK
        coherent = all(abs(rows[j][1] / rows[j - 1][2] - 1) * 100 <= GAP
                       and (rows[j][4] - rows[j][5]) / rows[j - 1][2] * 100 <= AMP
                       for j in range(i - 3, i + 1))
        if not flat:
            group = NAMES[3]
        elif not coherent:
            group = NAMES[2]
        else:
            group = NAMES[0 if shrink else 1]
        ret = (rows[i + HOLD][2] / rows[i + 1][1] - 1) * 100
        out.append((day, group, 1,
                    int(any(pct(j) >= limit for j in range(i + 1, i + HOLD + 1))),
                    int(pct(i + 1) >= limit), int(ret > 0), ret))
    return out


def run(shard, n_days):
    idx, total = map(int, shard.split("/"))
    index = load("sh000001")
    if not index:
        raise SystemExit("行情接口连接失败")
    dates = [x[0] for x in index]
    signal_days = dates[:-HOLD][-n_days:]
    stocks = s.stock_list()[idx::total]
    rows, failed = [], 0
    with ThreadPoolExecutor(s.WORKERS) as ex:
        futs = [ex.submit(one_stock, c, dates, signal_days) for c, _ in stocks]
        for i, f in enumerate(as_completed(futs), 1):
            res = f.result()
            if res is None:
                failed += 1
            else:
                rows += res
            if i % 100 == 0:
                print(f"进度 {i}/{len(stocks)}, 失败 {failed}")
    df = pd.DataFrame(rows, columns=["日期", "组"] + COLS)
    df.groupby(["日期", "组"], as_index=False)[COLS].sum().to_csv(
        f"part_{idx}.csv", index=False, encoding="utf-8-sig")
    with open(f"stat_{idx}.json", "w") as fh:
        json.dump({"failed": failed}, fh)


def line(name, g):
    t = g[COLS].sum()
    if not t["n"]:
        return f"- {name}: 无样本"
    return (f"- {name}: 样本{int(t['n'])} 5日内涨停{t['zt5'] / t['n'] * 100:.1f}% "
            f"次日涨停{t['zt1'] / t['n'] * 100:.1f}% 盈利占比{t['up'] / t['n'] * 100:.1f}% "
            f"均收益{t['ret'] / t['n']:.2f}%")


def merge(folder, shards):
    stats = [json.load(open(f)) for f in glob.glob(f"{folder}/**/stat_*.json", recursive=True)]
    files = glob.glob(f"{folder}/**/part_*.csv", recursive=True)
    if not files:
        raise SystemExit("没有可合并的结果")
    df = pd.concat([pd.read_csv(f) for f in files])
    days = sorted(df["日期"].unique())
    mid = days[len(days) // 2]
    print(f"信号日 {days[0]} 至 {days[-1]}, 持有{HOLD}日")
    print(f"取数失败 {sum(x['failed'] for x in stats)} 只")
    if len(files) < shards:
        print(f"警告: 只完成 {len(files)}/{shards} 片, 结果不完整")
    for title, v in (("全部", df), ("前半段", df[df["日期"] < mid]), ("后半段", df[df["日期"] >= mid])):
        print(f"\n[{title}]")
        print(line("全市场对照", v))
        for name in NAMES:
            print(line(name, v[v["组"] == name]))

    daily = df.groupby(["日期", "组"])[["n", "zt5", "ret"]].sum()
    market = df.groupby("日期")[["n", "zt5", "ret"]].sum()
    print("\n### 逐日对比: 跑赢当天全市场的天数")
    for name in NAMES[:3]:
        if name not in daily.index.get_level_values("组"):
            continue
        g = daily.xs(name, level="组")
        m = market.loc[g.index]
        for col, label in (("zt5", "5日内涨停率"), ("ret", "均收益")):
            win = (g[col] / g["n"] > m[col] / m["n"]).sum()
            print(f"- {name} {label}: {win}/{len(g)}天")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--merge")
    ap.add_argument("--shards", type=int, default=10)
    a = ap.parse_args()
    if a.merge:
        merge(a.merge, a.shards)
    else:
        run(a.shard, min(a.days, 90))
