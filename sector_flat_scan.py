# -*- coding: utf-8 -*-
"""
先选板块再选个股 (复用 sector_score.py 里已经跑通的数据获取, 不再调用东方财富成分股接口)

1. 板块: 用同花顺行业指数(sector_score 的 choose_source/fetch_all), 看最近 WIN 个交易日
   指数是否横盘(价格带窄、没有方向), 选出横盘的板块
2. 个股: 读取 snapshots/ 里最新的 line_*.csv, 取其中“均价线连贯横盘”的股票,
   按近100日走势与各行业指数的相关性归到板块(sector_score 里 assign_sector 同一方法),
   列出落在横盘板块里的个股

依赖: 仓库根目录有 sector_score.py; pip install akshare pandas numpy requests
"""
import glob
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

import sector_score as ss

WIN = 3            # 看板块指数最近几个交易日
SEC_BAND = 1.5     # 板块指数 WIN 日内收盘最大偏离(%) 上限
SEC_DRIFT = 0.7    # 板块指数 WIN 日漂移(%)绝对值上限
TOP_STOCKS = 8     # 每个板块最多列几只
WORKERS = int(os.getenv("WORKERS", "6") or 6)


def latest_snapshot():
    files = sorted(glob.glob("snapshots/line_*.csv"))
    if not files:
        raise SystemExit("没有找到快照, 请先运行 blank-line-scan")
    return pd.read_csv(files[-1], dtype={"代码": str}), files[-1]


def sector_flat_table(data: dict) -> pd.DataFrame:
    rows = []
    for name, d in data.items():
        c = d["close"].astype(float).to_numpy()
        if len(c) < WIN + 1:
            continue
        ref = c[-WIN - 1]
        win = c[-WIN:]
        rows.append({"板块": name,
                     "带宽%": round(max(abs(win / ref - 1)) * 100, 2),
                     "漂移%": round((c[-1] / ref - 1) * 100, 2)})
    return pd.DataFrame(rows)


def main():
    snap, path = latest_snapshot()
    snap_day = str(snap["日期"].iloc[0])
    flagged = snap[snap["连贯"] == 1].copy()

    src, names = ss.choose_source()
    if src is None:
        raise SystemExit("板块数据源都不可用(可能被限流), 稍后重试")
    data = ss.fetch_all(src, "行业", names)
    if len(data) < 10:
        raise SystemExit(f"行业板块只取到 {len(data)} 个, 结果不可信")
    asof0 = pd.Series([d["date"].iloc[-1] for d in data.values()]).mode().iloc[0]
    data = ss.align_asof(data, asof0)
    asof_txt = asof0.strftime("%Y%m%d")
    print(f"板块数据截至 {asof0}, 行业板块 {len(data)} 个; 快照 {path} 截至 {snap_day}")

    warn_lines = []
    if asof_txt != snap_day:
        warn_lines.append(f"警告: 板块数据截至{asof_txt}, 个股快照截至{snap_day}, 日期不一致, 结果仅供参考")

    flat = sector_flat_table(data)
    flat_sel = flat[(flat["带宽%"] <= SEC_BAND) & (flat["漂移%"].abs() <= SEC_DRIFT)]
    print(f"板块指数横盘: {len(flat_sel)}/{len(flat)} 个 (带宽≤{SEC_BAND}%, |漂移|≤{SEC_DRIFT}%)")
    print("带宽分位:", flat["带宽%"].quantile([.1, .25, .5, .75]).round(2).to_dict())

    # 个股归板块: 只处理快照里符合的股票; 东财个股日线先关掉, 避免再触发限流
    ss.IND_RET = pd.DataFrame({n: d.set_index("date")["close"].astype(float).pct_change()
                               for n, d in data.items()})
    ss._STK_STATE["em"]["off"] = True

    def work(r):
        h = ss.stock_daily(r["代码"], count=False)
        if h is None:
            return r, None, 0.0
        sec, corr = ss.assign_sector(h)
        return r, sec, corr

    assigned, nodata = [], 0
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for r, sec, corr in ex.map(work, [row for _, row in flagged.iterrows()]):
            if sec is None or corr < ss.CORR_MIN:
                nodata += 1
                continue
            assigned.append({"代码": r["代码"], "名称": r["名称"], "板块": sec, "相关": round(corr, 2),
                             "价格带%": r["价格带%"], "漂移%": r["漂移%"]})
    print(f"符合个股 {len(flagged)} 只, 归到板块 {len(assigned)} 只, 无法归属 {nodata} 只")
    st = pd.DataFrame(assigned)

    lines = warn_lines + [f"数据截至 {asof_txt}; 横盘板块 {len(flat_sel)}/{len(flat)} 个; "
                          f"符合个股 {len(flagged)} 只, 归属成功 {len(st)} 只"]
    out = []
    if st.empty or flat_sel.empty:
        lines.append("没有横盘板块, 或个股都没能归到板块" if flat_sel.empty else "个股都没能归到板块")
    else:
        for _, s in flat_sel.sort_values("带宽%").iterrows():
            g = st[st["板块"] == s["板块"]].sort_values("价格带%")
            lines.append(f"### {s['板块']} 带宽{s['带宽%']}% 漂移{s['漂移%']}% 个股{len(g)}只")
            for _, x in g.head(TOP_STOCKS).iterrows():
                lines.append(f"- {x['代码']} {x['名称']} 价格带{x['价格带%']}% 漂移{x['漂移%']}% 相关{x['相关']}")
                out.append({"日期": asof_txt, "板块": s["板块"], "板块带宽%": s["带宽%"], **x.to_dict()})
    print("\n".join(lines))

    os.makedirs("snapshots", exist_ok=True)
    pd.DataFrame(out).to_csv(f"snapshots/sector_{asof_txt}.csv", index=False, encoding="utf-8-sig")
    flat.assign(横盘=flat["板块"].isin(flat_sel["板块"]).astype(int)).to_csv(
        f"snapshots/sector_all_{asof_txt}.csv", index=False, encoding="utf-8-sig")
    with open("sector.md", "w", encoding="utf-8") as fh:
        fh.write("\n\n".join(lines))


if __name__ == "__main__":
    main()
