# -*- coding: utf-8 -*-
"""
先选板块再选个股 (复用 sector_score.py 里已经跑通的数据获取, 不再调用东方财富成分股接口)

1. 板块: 用同花顺行业指数(sector_score 的 choose_source/fetch_all), 看最近 WIN 个交易日
   指数是否横盘(价格带窄、没有方向), 选出横盘的板块
2. 个股: 读取 snapshots/ 里最新的 line_*.csv, 取其中“均价线连贯横盘”的股票,
   按近100日走势与各行业指数的相关性归到板块(sector_score 里 assign_sector 同一方法),
   列出落在横盘板块里的个股

3. 龙头: 在每个横盘板块的个股里, 按 20日相对强度(个股20日涨幅 - 板块指数20日涨幅) 和 近5日成交额 打分,
   最高的标 ★ 龙头候选。这是技术面定义的"强势且活跃", 不是行业地位/市值意义上的龙头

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
MIN_LEADER = 3     # 板块里至少有几只个股才标龙头(只有1-2只时没有比较意义)
CORR_MIN = float(os.getenv("CORR_MIN2", "0.6") or 0.6)   # 归板块: 与最相关板块的相关系数下限(比 sector_score 的 0.45 更严)
GAP_MIN = float(os.getenv("GAP_MIN", "0.08") or 0.08)    # 归板块: 第一名比第二名至少高多少, 避免似是而非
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


def assign_strict(h: pd.DataFrame):
    """近100日日收益与各行业指数的相关性: 返回 (最相关板块, 相关系数, 领先第二名的幅度)"""
    r = h.set_index("date")["close"].astype(float).pct_change().dropna().tail(100)
    j = ss.IND_RET.join(r.rename("__s"), how="inner").dropna(subset=["__s"])
    if len(j) < 60:
        return None, 0.0, 0.0
    c = j.drop(columns="__s").corrwith(j["__s"]).dropna().sort_values(ascending=False)
    if len(c) < 2:
        return None, 0.0, 0.0
    return str(c.index[0]), float(c.iloc[0]), float(c.iloc[0] - c.iloc[1])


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

    sec_r20 = {n: float(d["close"].iloc[-1] / d["close"].iloc[-21] - 1) * 100
               for n, d in data.items() if len(d) >= 22}

    def work(r):
        h = ss.stock_daily(r["代码"], count=False)
        if h is None:
            return r, None, 0.0, 0.0, None, None
        h = h[h["date"] <= asof0].reset_index(drop=True)
        sec, corr, gap = assign_strict(h)
        if len(h) < 22:
            return r, sec, corr, gap, None, None
        r20 = float(h["close"].iloc[-1] / h["close"].iloc[-21] - 1) * 100
        amt5 = float((h["close"] * h["vol"]).tail(5).mean())
        return r, sec, corr, gap, r20, amt5

    assigned, nodata, weak = [], 0, 0
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for r, sec, corr, gap, r20, amt5 in ex.map(work, [row for _, row in flagged.iterrows()]):
            if sec is None or r20 is None:
                nodata += 1
                continue
            if corr < CORR_MIN or gap < GAP_MIN:
                weak += 1
                continue
            assigned.append({"代码": r["代码"], "名称": r["名称"], "板块": sec, "相关": round(corr, 2),
                             "价格带%": r["价格带%"], "漂移%": r["漂移%"],
                             "相对强度%": round(r20 - sec_r20.get(sec, 0.0), 2), "近5日成交额": amt5})
    print(f"符合个股 {len(flagged)} 只, 归属成功 {len(assigned)} 只, "
          f"相关不够明确 {weak} 只(相关<{CORR_MIN} 或领先第二名<{GAP_MIN}), 数据不足 {nodata} 只")
    st = pd.DataFrame(assigned)
    if not st.empty:
        g = st.groupby("板块")
        st["龙头分"] = (0.6 * g["相对强度%"].rank(pct=True) + 0.4 * g["近5日成交额"].rank(pct=True)).round(3)
        st["成交额名次"] = g["近5日成交额"].rank(ascending=False, method="min").astype(int)
        st["板块个股数"] = g["代码"].transform("size")

    lines = warn_lines + [f"数据截至 {asof_txt}; 横盘板块 {len(flat_sel)}/{len(flat)} 个; "
                          f"符合个股 {len(flagged)} 只, 归属成功 {len(st)} 只 (归属按走势相关性, 有误差)"]
    out = []
    if st.empty or flat_sel.empty:
        lines.append("没有横盘板块, 或个股都没能归到板块" if flat_sel.empty else "个股都没能归到板块")
    else:
        for _, s in flat_sel.sort_values("带宽%").iterrows():
            g = st[st["板块"] == s["板块"]].sort_values(["龙头分", "价格带%"], ascending=[False, True])
            if g.empty:
                continue  # 没有个股落在这个板块里, 不列
            lines.append(f"### {s['板块']} 带宽{s['带宽%']}% 漂移{s['漂移%']}% 个股{len(g)}只")
            for k, (_, x) in enumerate(g.head(TOP_STOCKS).iterrows()):
                tag = "★龙头候选 " if (k == 0 and len(g) >= MIN_LEADER) else ""
                lines.append(f"- {tag}{x['代码']} {x['名称']} 相对强度{x['相对强度%']:+.1f}% "
                             f"成交额第{x['成交额名次']}/{x['板块个股数']} 价格带{x['价格带%']}% 相关{x['相关']}")
                out.append({"日期": asof_txt, "板块": s["板块"], "板块带宽%": s["带宽%"],
                            "龙头": int(k == 0 and len(g) >= MIN_LEADER), **x.drop(labels=["近5日成交额"]).to_dict()})
    print("\n".join(lines))

    os.makedirs("snapshots", exist_ok=True)
    pd.DataFrame(out).to_csv(f"snapshots/sector_{asof_txt}.csv", index=False, encoding="utf-8-sig")
    flat.assign(横盘=flat["板块"].isin(flat_sel["板块"]).astype(int)).to_csv(
        f"snapshots/sector_all_{asof_txt}.csv", index=False, encoding="utf-8-sig")
    with open("sector.md", "w", encoding="utf-8") as fh:
        fh.write("\n\n".join(lines))


if __name__ == "__main__":
    main()
