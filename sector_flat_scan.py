# -*- coding: utf-8 -*-
"""
先选板块再选个股 (基于 blank_line_scan 保存的快照)
1. 读取 snapshots/ 里最新的 line_*.csv (每只股票是否“均价线连贯横盘”)
2. 取行业板块成分股, 统计每个板块里符合的占比, 和全市场占比比较
3. 板块占比够高(且股票数够多)的入选, 再列出板块里符合的个股

依赖: pip install akshare pandas requests
用法: python sector_flat_scan.py
"""
import glob
import os
import time

import pandas as pd

MIN_STOCKS = 10      # 板块股票数下限 (快照里有数据的)
MIN_SHARE = 0.25     # 板块内符合占比下限 (全市场约11%, 约2倍)
MIN_LIFT = 2.0       # 板块占比 / 全市场占比 下限
TOP_SECTORS = 15     # 最多入选板块数
TOP_STOCKS = 5       # 每个板块最多列几只


def latest_snapshot():
    files = sorted(glob.glob("snapshots/line_*.csv"))
    if not files:
        raise SystemExit("没有找到快照, 请先运行 blank-line-scan")
    df = pd.read_csv(files[-1], dtype={"代码": str})
    return df, files[-1]


def get_members():
    """行业板块 -> 成分股代码 (东方财富, 通过 akshare)"""
    import akshare as ak
    boards = ak.stock_board_industry_name_em()
    name_col = "板块名称"
    rows, failed = [], []
    for name in boards[name_col]:
        for i in range(3):
            try:
                cons = ak.stock_board_industry_cons_em(symbol=name)
                for c in cons["代码"].astype(str).str.zfill(6):
                    rows.append((name, c))
                break
            except Exception:
                time.sleep(1 + i)
        else:
            failed.append(name)
        time.sleep(0.3)
    print(f"板块 {len(boards)} 个, 成分股取数失败 {len(failed)} 个")
    if len(failed) > len(boards) * 0.3:
        raise SystemExit("板块成分股大量取数失败 (可能是数据源被限制), 请改用 sector_score.py 里能用的板块数据")
    return pd.DataFrame(rows, columns=["板块", "代码"])


def main():
    snap, path = latest_snapshot()
    day = snap["日期"].iloc[0]
    members = get_members()
    df = members.merge(snap[["代码", "名称", "连贯", "价格带%", "漂移%"]], on="代码", how="inner")
    market = snap["连贯"].mean()
    print(f"快照 {path}, 数据截至 {day}, 全市场符合占比 {market * 100:.1f}%")

    g = df.groupby("板块").agg(股票数=("代码", "size"), 符合数=("连贯", "sum"))
    g["占比"] = g["符合数"] / g["股票数"]
    g["倍数"] = g["占比"] / market
    chosen = g[(g["股票数"] >= MIN_STOCKS) & (g["占比"] >= MIN_SHARE) & (g["倍数"] >= MIN_LIFT)]
    chosen = chosen.sort_values("占比", ascending=False).head(TOP_SECTORS)

    lines = [f"数据截至 {day}, 全市场符合 {market * 100:.1f}%"]
    out = []
    if chosen.empty:
        lines.append("没有板块达到入选条件")
    for name, r in chosen.iterrows():
        stocks = df[(df["板块"] == name) & (df["连贯"] == 1)].sort_values("价格带%").head(TOP_STOCKS)
        lines.append(f"### {name} {int(r['符合数'])}/{int(r['股票数'])}只 ({r['占比'] * 100:.0f}%)")
        for _, s in stocks.iterrows():
            lines.append(f"- {s['代码']} {s['名称']} 价格带{s['价格带%']}% 漂移{s['漂移%']}%")
            out.append({"日期": day, "板块": name, "板块占比": round(r["占比"], 3),
                        "代码": s["代码"], "名称": s["名称"], "价格带%": s["价格带%"], "漂移%": s["漂移%"]})
    print("\n".join(lines))

    os.makedirs("snapshots", exist_ok=True)
    pd.DataFrame(out).to_csv(f"snapshots/sector_{day}.csv", index=False, encoding="utf-8-sig")
    with open("sector.md", "w", encoding="utf-8") as fh:
        fh.write("\n\n".join(lines))
    g.sort_values("占比", ascending=False).to_csv(f"snapshots/sector_all_{day}.csv", encoding="utf-8-sig")


if __name__ == "__main__":
    main()
