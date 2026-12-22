# -*- coding: utf-8 -*-
"""
多周期低点阶梯回测: 把 ladder_scan 的条件放到过去的每个交易日, 看之后5个交易日的表现
- 每个信号日只用该日及以前的数据重建 日/周/月/季/年 最低价 (没完成的周、月用日线补, 不偷看未来)
- 之后5日: 是否涨停、次日开盘买入第5日收盘卖出的收益; 和同一天的全市场对比
用法:
  python ladder_backtest.py --days 60 --shard 0/10
  python ladder_backtest.py --merge parts
"""
import argparse
import glob
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

import blank_volume_scan as s
import ladder_scan as L

HOLD = 5
GROUPS = ["最接近中新赛克", "五级", "四级", "非阶梯"]
COLS = ["n", "zt5", "zt1", "up", "ret"]


def levels_asof(day, week, month, i):
    """day 的第 i 根为信号日 D; 返回 {日低, 周低, 月低, 季低, 年低}"""
    D = day[i][0]
    lows = [x[4] for x in day[i - L.N_DAY + 1:i + 1]]
    d_low = min(lows)

    def completed(rows):
        n = 0
        while n < len(rows) and rows[n][0] <= D:
            n += 1
        return rows[:n]            # 日期<=D 的已完成K线(周K/月K以最后一个交易日为日期)

    def partial_low(after):         # 最后一根已完成K线之后到 D 的日线最低价
        v = [x[4] for x in day[:i + 1] if x[0] > after]
        return min(v) if v else float("inf")

    wk = completed(week)
    wk_last = wk[-1][0] if wk else ""
    w_low = min([x[4] for x in wk[-(L.N_WEEK - 1):]] + [partial_low(wk_last)])

    mo = completed(month)
    mo_last = mo[-1][0] if mo else ""
    p_m = partial_low(mo_last)
    m_low = min([x[4] for x in mo[-(L.N_MONTH - 1):]] + [p_m])

    q = {}
    for x in mo:
        key = f"{x[0][:4]}Q{(int(x[0][5:7]) - 1) // 3 + 1}"
        q[key] = min(q.get(key, 1e9), x[4])
    key = f"{D[:4]}Q{(int(D[5:7]) - 1) // 3 + 1}"
    q[key] = min(q.get(key, 1e9), p_m)
    q_low = min(q[k] for k in sorted(q)[-L.N_QUARTER:])
    y_low = min([x[4] for x in mo] + [p_m])
    return {"日低": d_low, "周低": w_low, "月低": m_low, "季低": q_low, "年低": y_low}


def one_stock(code, dates, signal_days):
    sym = s.symbol(code)
    day, week, month = L.kline(sym, "day", 360), L.kline(sym, "week", 420), L.kline(sym, "month", 420)
    if day is None or week is None or month is None:
        return None
    at = {d: k for k, d in enumerate(dates)}
    pos = {x[0]: i for i, x in enumerate(day)}
    limit = (20 if code.startswith(("30", "68")) else 10) - 0.3
    out = []
    for D in signal_days:
        i = pos.get(D)
        if i is None or i < L.N_DAY or i + HOLD >= len(day):
            continue
        k = at[D]
        if [x[0] for x in day[i + 1:i + HOLD + 1]] != dates[k + 1:k + HOLD + 1]:
            continue                                  # 之后有停牌
        pct = lambda j: (day[j][2] / day[j - 1][2] - 1) * 100
        if pct(i) >= limit:
            continue
        # 上市时间不够 5 年的不参与 (和 ladder_scan 一致)
        if len([x for x in month if x[0] <= D]) < L.MIN_MONTHS:
            continue
        v = levels_asof(day, week, month, i)
        v["现价"] = day[i][2]
        typ, step = L.classify(v)
        ret = (day[i + HOLD][2] / day[i + 1][1] - 1) * 100
        zt5 = int(any(pct(j) >= limit for j in range(i + 1, i + HOLD + 1)))
        zt1 = int(pct(i + 1) >= limit)
        sim = typ == "五级" and step <= L.SIM_STEP and (v["现价"] / v["年低"] - 1) * 100 <= L.SIM_FROM_LOW
        groups = ["全市场"]
        groups.append("非阶梯" if not typ else ("五级" if typ == "五级" else "四级"))
        if sim:
            groups.append("最接近中新赛克")
        for g in groups:
            out.append((D, g, 1, zt5, zt1, int(ret > 0), ret))
    return out


def run(shard, n_days):
    idx, total = map(int, shard.split("/"))
    index = L.kline("sh000001", "day", 360)
    if not index:
        raise SystemExit("行情接口连接失败")
    dates = [x[0] for x in index]
    signal_days = dates[:-HOLD][-n_days:]
    stocks = s.stock_list()[idx::total]
    rows, failed = [], 0
    with ThreadPoolExecutor(s.WORKERS) as ex:
        futs = [ex.submit(one_stock, c, dates, signal_days) for c, _ in stocks]
        for i, f in enumerate(as_completed(futs), 1):
            try:
                r = f.result()
            except Exception as e:
                print(f"[warn] {type(e).__name__}: {str(e)[:100]}")
                r = None
            if r is None:
                failed += 1
            else:
                rows += r
            if i % 100 == 0:
                print(f"进度 {i}/{len(stocks)}, 失败 {failed}")
    df = pd.DataFrame(rows, columns=["日期", "组"] + COLS)
    df.groupby(["日期", "组"], as_index=False)[COLS].sum().to_csv(f"part_{idx}.csv", index=False, encoding="utf-8-sig")
    with open(f"stat_{idx}.json", "w") as fh:
        json.dump({"failed": failed, "total": len(stocks)}, fh)


def line(name, g):
    t = g[COLS].sum()
    if not t["n"]:
        return f"- {name}: 无样本"
    return (f"- {name}: 样本{int(t['n'])} 5日内涨停{t['zt5'] / t['n'] * 100:.1f}% 次日涨停{t['zt1'] / t['n'] * 100:.1f}% "
            f"盈利占比{t['up'] / t['n'] * 100:.1f}% 均收益{t['ret'] / t['n']:.2f}%")


def merge(folder, shards):
    files = glob.glob(f"{folder}/**/part_*.csv", recursive=True)
    stats = [json.load(open(f)) for f in glob.glob(f"{folder}/**/stat_*.json", recursive=True)]
    if not files:
        raise SystemExit("没有可合并的结果")
    df = pd.concat([pd.read_csv(f) for f in files])
    days = sorted(df["日期"].unique())
    mid = days[len(days) // 2]
    print(f"信号日 {days[0]} 至 {days[-1]}, 持有{HOLD}日")
    print(f"取数失败 {sum(x['failed'] for x in stats)} 只 / 共 {sum(x['total'] for x in stats)} 只")
    if len(files) < shards:
        print(f"警告: 只完成 {len(files)}/{shards} 片, 结果不完整")
    for title, v in (("全部", df), ("前半段", df[df["日期"] < mid]), ("后半段", df[df["日期"] >= mid])):
        print(f"\n[{title}]")
        print(line("全市场对照", v[v["组"] == "全市场"]))
        for g in GROUPS:
            print(line(g, v[v["组"] == g]))
    daily = df.groupby(["日期", "组"])[["n", "zt5", "ret"]].sum()
    mk = daily.xs("全市场", level="组")
    print("\n### 逐日对比: 跑赢当天全市场的天数")
    for g in GROUPS[:3]:
        if g not in daily.index.get_level_values("组"):
            continue
        a = daily.xs(g, level="组")
        m = mk.loc[a.index]
        for col, lab in (("zt5", "5日内涨停率"), ("ret", "均收益")):
            win = int((a[col] / a["n"] > m[col] / m["n"]).sum())
            print(f"- {g} {lab}: {win}/{len(a)}天")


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
        run(a.shard, min(a.days, 120))
