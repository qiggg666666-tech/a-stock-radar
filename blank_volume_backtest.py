# -*- coding: utf-8 -*-
"""
量能空白信号回测: 信号日次日表现 + 分组涨停率 (复用 blank_volume_scan.py 的条件)
用法:
  python blank_volume_backtest.py --days 20 --shard 0/10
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

MIN_SAMPLE = 30   # 分组样本少于此数不参与排名
CACHE = {}


def load(sym, end="", bars=120):
    """[日期, 收, 量, 开]"""
    for i in range(3):
        try:
            r = requests.get(s.URL, params={"param": f"{sym},day,,{end},{bars},qfq"}, timeout=10)
            d = r.json()["data"][sym]
            rows = d.get("qfqday") or d.get("day") or []
            return [(x[0], float(x[2]), float(x[5]), float(x[1])) for x in rows]
        except Exception:
            time.sleep(1 + i)
    return None


# 让扫描脚本的 check() 读缓存中截至 end 的数据, 看不到未来
s.fetch = lambda sym, end: [x[:3] for x in CACHE[sym] if x[0] <= end]


def one_stock(code, name, days):
    """days: [(信号日, 次日), ...]"""
    sym = s.symbol(code)
    rows = load(sym)
    if rows is None:
        return None
    CACHE[sym] = rows
    pos = {x[0]: i for i, x in enumerate(rows)}
    limit = 20 if code.startswith(("30", "68")) else 10
    hits, base = [], [0, 0, 0, 0.0]  # 样本, 涨停, 上涨, 涨幅和
    for day, nxt in days:
        i = pos.get(day)
        if i is None or i < 1 or i + 1 >= len(rows) or rows[i + 1][0] != nxt:
            continue
        close, n_close, n_open = rows[i][1], rows[i + 1][1], rows[i + 1][3]
        pct = (n_close / close - 1) * 100
        base[0] += 1
        base[1] += pct >= limit - 0.3
        base[2] += pct > 0
        base[3] += pct
        found = s.check(code, name, day, day) or []
        today = (close / rows[i - 1][1] - 1) * 100
        prev = (rows[i - 1][1] / rows[i - 2][1] - 1) * 100 if i >= 2 else 0
        # 首板对照组: 当天涨停、前一天没涨停、上市数据足够
        if i >= s.BASE_DAYS + 4 and today >= limit - 0.3 and prev < limit - 0.3:
            found = found + [{"类型": "首板", "代码": code, "名称": name, "日期": day,
                              "命中": int(any(h["类型"] == "启动" for h in found))}]
        for h in found:
            h.pop("ok", None)
            h.pop("mean", None)
            h["次日涨幅%"] = round(pct, 2)
            h["次日涨停"] = int(pct >= limit - 0.3)
            h["开盘买到收盘%"] = round((n_close / n_open - 1) * 100, 2)
            h["开盘即涨停"] = int((n_open / close - 1) * 100 >= limit - 0.3)
            hits.append(h)
    CACHE.pop(sym)
    return hits, base


def run(shard, n_days):
    idx, total = map(int, shard.split("/"))
    index = load("sh000001")
    if not index:
        raise SystemExit("行情接口连接失败")
    dates = [x[0] for x in index][-(n_days + 1):]
    days = list(zip(dates[:-1], dates[1:]))
    stocks = s.stock_list()[idx::total]
    hits, base, failed = [], [0, 0, 0, 0.0], 0
    with ThreadPoolExecutor(s.WORKERS) as ex:
        futs = [ex.submit(one_stock, c, n, days) for c, n in stocks]
        for i, f in enumerate(as_completed(futs), 1):
            res = f.result()
            if res is None:
                failed += 1
            else:
                hits += res[0]
                base = [a + b for a, b in zip(base, res[1])]
            if i % 100 == 0:
                print(f"进度 {i}/{len(stocks)}, 失败 {failed}")
    if hits:
        pd.DataFrame(hits).to_csv(f"part_{idx}.csv", index=False, encoding="utf-8-sig")
    with open(f"stat_{idx}.json", "w") as fh:
        json.dump({"shard": idx, "base": [float(v) for v in base], "failed": failed,
                   "start": days[0][0], "end": days[-1][0]}, fh)


def summary(g):
    return {"样本": len(g), "涨停率%": round(g["次日涨停"].mean() * 100, 1),
            "上涨率%": round((g["次日涨幅%"] > 0).mean() * 100, 1),
            "均涨%": round(g["次日涨幅%"].mean(), 2),
            "开盘买均收益%": round(g["开盘买到收盘%"].mean(), 2)}


def line(name, x):
    return (f"- {name}: 样本{x['样本']} 涨停率{x['涨停率%']}% 上涨率{x['上涨率%']}% "
            f"均涨{x['均涨%']}% 开盘买{x['开盘买均收益%']}%")


def compare(boards):
    """首板股里, 带量能空白的和不带的有没有区别"""
    print("\n### 首板对照 (关键)")
    if boards.empty:
        print("没有首板样本")
        return
    top_day = boards[boards["命中"] == 1]["日期"].value_counts()
    days = sorted(boards["日期"].unique())
    mid = days[len(days) // 2]
    views = [("全部", boards),
             ("剔除次日开盘涨停", boards[boards["开盘即涨停"] == 0])]
    if len(top_day):
        views.append((f"剔除命中最多的{top_day.index[0]}", boards[boards["日期"] != top_day.index[0]]))
    views += [("前半段", boards[boards["日期"] < mid]), ("后半段", boards[boards["日期"] >= mid])]
    for title, v in views:
        print(f"\n[{title}]")
        for flag, label in ((1, "有空白"), (0, "无空白")):
            g = v[v["命中"] == flag]
            if len(g):
                print(line(label, summary(g)))


def merge(folder, shards):
    stats = [json.load(open(f)) for f in glob.glob(f"{folder}/**/stat_*.json", recursive=True)]
    files = glob.glob(f"{folder}/**/part_*.csv", recursive=True)
    if not stats or not files:
        raise SystemExit("没有可合并的结果")
    df = pd.concat([pd.read_csv(f, dtype={"代码": str}) for f in files])
    n, zt, up, total = [sum(x["base"][k] for x in stats) for k in range(4)]
    print(f"信号日 {min(x['start'] for x in stats)} 至 {max(x['end'] for x in stats)}")
    print(f"取数失败 {sum(x['failed'] for x in stats)} 只")
    if len(stats) < shards:
        print(f"警告: 只完成 {len(stats)}/{shards} 片, 结果不完整")
    print(f"\n对照(全市场任意一天): 涨停率{zt / n * 100:.1f}% 上涨率{up / n * 100:.1f}% 均涨{total / n:.2f}%")

    boards = df[df["类型"] == "首板"]
    df = df[df["类型"] != "首板"]
    compare(boards)

    print("\n### 按类型")
    for kind, g in df.groupby("类型"):
        print(line(kind, summary(g)))
        if kind == "启动":
            buyable = g[g["开盘即涨停"] == 0]
            if len(buyable):
                print(line("启动(剔除次日开盘涨停)", summary(buyable)))

    groups = []
    bins = {"缩量比": [0, 0.35, 0.45, 0.6, 0.75, 9], "放量倍数": [0, 2, 3, 4.5, 999],
            "横盘波动%": [-1, 1.5, 3, 99]}
    for kind, g in df.groupby("类型"):
        for col, edges in bins.items():
            if col not in g or g[col].isna().all():
                continue
            for part, sub in g.groupby(pd.cut(g[col], edges), observed=True):
                if len(sub) >= MIN_SAMPLE:
                    groups.append((f"{kind} {col}{part}", summary(sub)))
    print("\n### 涨停率最高的分组")
    for name, x in sorted(groups, key=lambda t: -t[1]["涨停率%"])[:8]:
        print(line(name, x))

    last = df["日期"].max()
    print(f"\n### 最近信号日 {last} 次日涨幅前10")
    for _, r in df[df["日期"] == last].nlargest(10, "次日涨幅%").iterrows():
        print(f"- {r['类型']} {r['代码']} {r['名称']} {r['次日涨幅%']}%")
    df.sort_values(["日期", "次日涨幅%"], ascending=False).to_csv(
        "backtest_detail.csv", index=False, encoding="utf-8-sig")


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
        run(a.shard, min(a.days, 60))
