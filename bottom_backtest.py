# -*- coding: utf-8 -*-
"""
bottom_backtest.py  大底规则回测(全市场, 分片)
问题: 按 bottom_scan.py 的规则(近22个月大底 + 底部抬高 + 日线买点)给股票分类, 各类入选之后到底涨得怎么样?

做法:
  对过去 BT_DAYS 个交易日里的每一天 D, 只用 D 当天及以前的数据给全市场股票分类(不偷看未来),
  类别与 bottom_scan 一致: A(底部已抬高+当日有买点) / B(底部已抬高无买点) / C(底部未抬高),
  并按"当天大盘集体探底日"划出"随大盘"批; 再统计 D 收盘买入、持有 5/10/20 个交易日后的涨跌幅,
  同时和"同一天全市场所有股票的等权平均"比较(超额收益)。

三步(GitHub Actions 里由三个 job 串起来):
  MODE=prepare : 取全A股票列表 + 回测日期 -> prep/
  MODE=scan    : 按 SHARD_INDEX/SHARD_TOTAL 取一片股票, 逐只逐日分类并算后续涨幅 -> results/
  MODE=merge   : 合并, 汇总统计, 推送 Server酱 -> output/
  MODE=all     : 本地一把跑完(测试用)

环境变量: SENDKEY, FORCE, BT_DAYS(默认60), PER_SHARD(400), SCAN_WORKERS(4), NEAR_PCT/REBOUND_MIN/PULLBACK_MIN/HL_MIN/CLUSTER_PCT(同 bottom_scan)
取数、买点判断复用 sector_score.py, 分类规则复用 bottom_scan.py(请放在同一目录并保持最新)。

重要局限(结果里也会写明):
  1) 样本只有最近约两年的数据, 回测窗口很短, 相邻日期的样本高度重叠, 结论的可靠性有限;
  2) 股票池是当前的上市公司, 已退市的不在里面(幸存者偏差, 会让结果偏乐观);
  3) 假设信号日收盘价买入, 没有计交易费用、滑点、涨停买不进/跌停卖不出;
  4) "所属板块刚启动"(★)没有回测, 因为历史上的板块状态没有保存。
不是投资建议。
"""
import os
import sys
import json
import math
import glob
import datetime as dt
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import sector_score as ss
import bottom_scan as bs

MODE = os.getenv("MODE", "all")
FORCE = os.getenv("FORCE", "0") == "1"
BT_DAYS = int(os.getenv("BT_DAYS", "60") or 60)
PER_SHARD = int(os.getenv("PER_SHARD", "400") or 400)
MAX_SHARDS = int(os.getenv("MAX_SHARDS", "16") or 16)
SHARD_INDEX = int(os.getenv("SHARD_INDEX", "0") or 0)
SHARD_TOTAL = int(os.getenv("SHARD_TOTAL", "1") or 1)
WORKERS = int(os.getenv("SCAN_WORKERS", "4") or 4)
HZ = (5, 10, 20)

PREP_DIR, RES_DIR, OUT_DIR = "prep", "results", "output"
TODAY = ss.TODAY
HIST_START = (TODAY - dt.timedelta(days=bs.WEEK_DAYS + int(BT_DAYS * 1.6) + 60)).strftime("%Y%m%d")
ROW_COLS = ["代码", "日期", "类别", "大底日", "距大底%", "类型", "买点", "f5", "f10", "f20"]


def gh_output(key: str, value: str):
    bs.gh_output(key, value)


def trade_dates_upto(limit: dt.date) -> list:
    for name in ("calendar_trade_date_hist_sina", "tool_trade_date_hist_sina"):
        fn = ss.pick_fn(name)
        if fn is None:
            continue
        try:
            cal = fn()
            col = "trade_date" if "trade_date" in cal.columns else cal.columns[0]
            ds = sorted(set(pd.to_datetime(cal[col]).dt.date))
            return [d for d in ds if d <= limit]
        except Exception as e:
            ss.warn("calendar", f"{type(e).__name__}: {str(e)[:100]}")
    d, out = limit - dt.timedelta(days=900), []
    while d <= limit:
        if d.weekday() < 5:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


# ------------------------------------------------------------ 单只股票逐日分类 ----
def backtest_stock(h: pd.DataFrame, code: str, bt_dates: list):
    """返回 (入选记录列表, 每日基准累加 dict)。只用 D 当天及以前的数据分类。"""
    d = h.reset_index(drop=True)
    n = len(d)
    if n < 250:
        return [], {}
    dates = pd.to_datetime(d["date"]).to_numpy()
    low = d["low"].to_numpy(float)
    high = d["high"].to_numpy(float)
    close = d["close"].to_numpy(float)
    lim = ss.limit_ratio(code)
    pos = {pd.Timestamp(x).date(): i for i, x in enumerate(dates)}
    rows, bench = [], {}
    for D in bt_dates:
        t = pos.get(D)
        if t is None or t < 120:
            continue
        b = bench.setdefault(D, {"n": 0, **{f"s{k}": 0.0 for k in HZ}, **{f"c{k}": 0 for k in HZ}})
        b["n"] += 1
        fw = {}
        for k in HZ:
            if t + k < n and close[t] > 0:
                fw[k] = close[t + k] / close[t] - 1
                b[f"s{k}"] += fw[k]
                b[f"c{k}"] += 1
        # --- 分类(规则同 bottom_scan.analyze_bottom, 只用截至 t 的数据) ---
        end = dates[t]
        sp = int(np.searchsorted(dates, end - np.timedelta64(bs.WEEK_DAYS, "D"), side="right"))
        wi = sp + int(np.argmin(low[sp:t + 1]))
        week_low = low[wi]
        day_low = low[max(0, t - 69):t + 1].min()
        if week_low <= 0 or abs(day_low - week_low) / week_low > 0.005:
            continue
        dist = (close[t] / week_low - 1) * 100
        if dist > bs.NEAR_PCT:
            continue
        age = t - wi
        hls = bs.higher_low_state(high[:t + 1], low[:t + 1], wi)
        confirmed = bool(hls["确认"]) or (bs.BOTTOM_MIN_DAYS > 0 and age >= bs.BOTTOM_MIN_DAYS)
        cat, tags = "C", []
        if confirmed:
            bp = ss.buy_points(d.iloc[:t + 1], lim)
            tags = bp[0] if bp else []
            cat = "A" if tags else "B"
        rows.append({
            "代码": code, "日期": D, "类别": cat, "大底日": pd.Timestamp(dates[wi]).strftime("%Y-%m-%d"),
            "距大底%": round(dist, 1), "类型": "双底" if age > 70 else "新底", "买点": "、".join(tags),
            **{f"f{k}": (round(fw[k], 4) if k in fw else np.nan) for k in HZ},
        })
    return rows, bench


# ------------------------------------------------------------ 三个阶段 ----
def do_prepare():
    os.makedirs(PREP_DIR, exist_ok=True)
    if not FORCE and not ss.is_trade_day(TODAY):
        print(f"{TODAY} 非交易日, 跳过")
        gh_output("trade", "false")
        return
    u = bs.get_universe()
    print(f"股票池: {len(u)} 只")
    if len(u) < 500:
        msg = f"股票池只取到 {len(u)} 只(正常应有5000多只), 回测已停止。"
        print(msg)
        ss.push("大底回测: 股票池获取失败", msg)
        gh_output("trade", "false")
        return
    u.to_csv(f"{PREP_DIR}/universe.csv", index=False, encoding="utf-8-sig")
    last_done = TODAY - dt.timedelta(days=1) if ss.CUT_TODAY else TODAY
    bt = trade_dates_upto(last_done)[-BT_DAYS:]
    print(f"回测日期: {bt[0]} ~ {bt[-1]} 共 {len(bt)} 个交易日")
    pd.DataFrame({"日期": [str(x) for x in bt]}).to_csv(f"{PREP_DIR}/bt_dates.csv", index=False)
    total = min(MAX_SHARDS, max(1, math.ceil(len(u) / PER_SHARD)))
    print(f"分 {total} 片, 每片约 {math.ceil(len(u) / total)} 只")
    gh_output("trade", "true")
    gh_output("total", str(total))
    gh_output("shards", json.dumps(list(range(total))))


def do_scan(index: int, total: int):
    os.makedirs(RES_DIR, exist_ok=True)
    u = pd.read_csv(f"{PREP_DIR}/universe.csv", dtype={"代码": str})
    mine = u.iloc[index::total]
    bt = [dt.datetime.strptime(x, "%Y-%m-%d").date() for x in pd.read_csv(f"{PREP_DIR}/bt_dates.csv")["日期"]]
    print(f"分片 {index}/{total}: {len(mine)} 只; 回测 {len(bt)} 天")

    def work(code):
        h = ss.stock_daily(code, start=HIST_START, count=False)
        if h is None:
            return None
        return backtest_stock(h, code, bt)

    all_rows, bench, ok, nodata = [], {}, 0, 0
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for f in [ex.submit(work, c) for c in mine["代码"]]:
            try:
                r = f.result()
                if r is None:
                    nodata += 1
                    continue
                ok += 1
                rows, b = r
                all_rows += rows
                for D, v in b.items():
                    cur = bench.setdefault(D, {kk: 0 for kk in v})
                    for kk, vv in v.items():
                        cur[kk] += vv
            except Exception as e:
                ss.warn("bt", f"{type(e).__name__}: {str(e)[:120]}")
    pd.DataFrame(all_rows).reindex(columns=ROW_COLS).to_csv(f"{RES_DIR}/bt_rows_{index}.csv", index=False, encoding="utf-8-sig")
    bdf = pd.DataFrame([{"日期": str(D), **v} for D, v in bench.items()])
    bdf.to_csv(f"{RES_DIR}/bt_bench_{index}.csv", index=False)
    with open(f"{RES_DIR}/bt_stats_{index}.json", "w", encoding="utf-8") as f:
        json.dump({"股票": len(mine), "取到日线": ok, "失败": nodata, "入选记录": len(all_rows)}, f)
    print(f"分片 {index} 完成: 取到日线 {ok}/{len(mine)}, 入选记录 {len(all_rows)} 条")


# ------------------------------------------------------------ 汇总 ----
def pct(x, nd=1, sign=True):
    return "-" if x is None or pd.isna(x) else (f"{x * 100:+.{nd}f}%" if sign else f"{x * 100:.{nd}f}%")


def do_merge():
    os.makedirs(OUT_DIR, exist_ok=True)
    files = sorted(glob.glob(f"{RES_DIR}/bt_rows_*.csv"))
    got_idx = sorted(int(os.path.basename(f)[8:-4]) for f in files)
    expected = int(os.getenv("SHARD_TOTAL", "0") or 0)
    missing = [i for i in range(expected) if i not in got_idx] if expected else []
    rows = [x for x in (bs.safe_read(f, dtype={"代码": str}) for f in files) if not x.empty]
    rows = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=ROW_COLS)
    bench = [x for x in (bs.safe_read(f) for f in sorted(glob.glob(f"{RES_DIR}/bt_bench_*.csv"))) if not x.empty]
    bench = pd.concat(bench, ignore_index=True).groupby("日期").sum(numeric_only=True) if bench else pd.DataFrame()
    st = {"股票": 0, "取到日线": 0, "失败": 0}
    for f in glob.glob(f"{RES_DIR}/bt_stats_*.json"):
        x = json.load(open(f, encoding="utf-8"))
        for k in st:
            st[k] += x.get(k, 0)
    print(f"收到分片 {len(files)}/{expected or '?'}; 缺少 {missing}; {st}; 入选记录 {len(rows)} 条")
    if rows.empty or bench.empty:
        ss.push("大底回测: 没有结果", "没有取到足够的数据, 回测没有结果。可稍后重试。")
        return

    mk = {k: (bench[f"s{k}"] / bench[f"c{k}"].replace(0, np.nan)).to_dict() for k in HZ}   # 日期 -> 全市场等权平均后续涨幅
    rows["日期"] = rows["日期"].astype(str)

    # 每一天各自识别"大盘集体探底日"
    flags = np.zeros(len(rows), dtype=bool)
    rows = rows.reset_index(drop=True)
    for D, g in rows.groupby("日期"):
        analyzed = float(bench.loc[D, "n"]) if D in bench.index else len(g)
        vc = pd.to_datetime(g["大底日"]).value_counts()
        thr = max(30, bs.CLUSTER_PCT / 100 * analyzed)
        fl = vc[vc >= thr].index
        if len(fl):
            lo, hi = fl.min(), fl.max()
            dd = pd.to_datetime(g["大底日"])
            flags[g.index[((dd >= lo) & (dd <= hi)).to_numpy()]] = True
    rows["随大盘"] = flags
    rows["组"] = np.where(rows["随大盘"], "随大盘", "") + rows["类别"]

    groups = [("A类(个股大底+抬高+有买点)", rows["组"] == "A"), ("A类·新底", (rows["组"] == "A") & (rows["类型"] == "新底")),
              ("A类·双底", (rows["组"] == "A") & (rows["类型"] == "双底")),
              ("B类(抬高,无买点)", rows["组"] == "B"), ("C类(未抬高)", rows["组"] == "C"),
              ("随大盘A类", rows["组"] == "随大盘A"), ("随大盘B类", rows["组"] == "随大盘B"), ("随大盘C类", rows["组"] == "随大盘C")]

    out_rows, daily = [], []
    for name, m in groups:
        g = rows[m]
        for k in HZ:
            x = g[["日期", f"f{k}"]].dropna()
            if x.empty:
                out_rows.append({"组": name, "持有": k, "样本数": 0})
                continue
            f = x[f"f{k}"].astype(float)
            ex = f - x["日期"].map(mk[k]).astype(float)
            per_date = x.assign(ex=ex).groupby("日期")["ex"].mean()
            out_rows.append({
                "组": name, "持有": k, "样本数": len(x), "日期数": x["日期"].nunique(),
                "均值": f.mean(), "中位数": f.median(), "上涨占比": (f > 0).mean(),
                "超额均值": ex.mean(), "超额中位数": ex.median(), "跑赢占比": (ex > 0).mean(),
                "按日平均超额": per_date.mean(), "10分位": f.quantile(0.1), "最差": f.min(),
            })
            for D, v in x.assign(ex=ex).groupby("日期").agg(n=("ex", "size"), f=(f"f{k}", "mean"), ex=("ex", "mean")).iterrows():
                daily.append({"组": name, "持有": k, "日期": D, "样本数": int(v["n"]), "均值": v["f"], "超额均值": v["ex"]})
    summ = pd.DataFrame(out_rows)
    summ.to_csv(f"{OUT_DIR}/backtest_summary_{TODAY.strftime('%Y%m%d')}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(daily).to_csv(f"{OUT_DIR}/backtest_daily_{TODAY.strftime('%Y%m%d')}.csv", index=False, encoding="utf-8-sig")
    rows.to_csv(f"{OUT_DIR}/backtest_rows_{TODAY.strftime('%Y%m%d')}.csv", index=False, encoding="utf-8-sig")

    dts = sorted(rows["日期"].unique())
    lines = [
        f"**大底规则回测** 过去{len(bench)}个交易日({bench.index.min()}~{bench.index.max()}), 每天只用当天及以前的数据分类, "
        f"信号日收盘价买入, 持有5/10/20个交易日; 股票{st['股票']}只, 取到日线{st['取到日线']}只, 入选记录{len(rows)}条",
    ]
    if missing:
        lines.append(f"- ⚠ 缺少分片 {missing}, 结果不完整")
    lines.append("- 基准=同一天全市场所有股票的等权平均; 超额=个股涨幅-基准; 跑赢占比=超额>0的比例")
    lines.append("- 全市场等权基准的平均后续涨幅: " + "  ".join(
        f"{k}日{pct(pd.Series(mk[k]).mean())}" for k in HZ))
    for k in HZ:
        lines += ["", f"**持有{k}个交易日后**"]
        for name, _ in groups:
            r = summ[(summ["组"] == name) & (summ["持有"] == k)].iloc[0]
            if r["样本数"] == 0 or pd.isna(r.get("均值")):
                lines.append(f"- {name}: 无样本")
                continue
            lines.append(
                f"- {name}: 样本{int(r['样本数'])}/{int(r['日期数'])}天 | 均值{pct(r['均值'])} 中位{pct(r['中位数'])} 上涨{pct(r['上涨占比'], 0, False)} | "
                f"超额均值{pct(r['超额均值'])} 中位{pct(r['超额中位数'])} 跑赢{pct(r['跑赢占比'], 0, False)} | "
                f"按日平均超额{pct(r['按日平均超额'])} | 差的10%样本≤{pct(r['10分位'])} 最差{pct(r['最差'])}")
    lines += ["", "**怎么看这个结果(局限)**",
              f"- 回测窗口只有{len(bench)}个交易日, 持有20日时互相不重叠的窗口只有{max(1, len(bench) // 20)}个左右, 同一天入选的股票涨跌高度相关, 样本数看着大, 独立信息其实很少",
              "- 股票池是当前上市的公司, 已退市的不在里面(幸存者偏差, 会偏乐观); 没计交易费用和滑点, 涨停买不进、跌停卖不出也没考虑",
              "- 近两周大盘是杀跌后反弹的阶段, 这段表现不一定能代表别的行情; '所属板块刚启动'没有回测(历史板块状态没保存)",
              "- 结论只能说明这套规则在这段历史里的表现, 不代表以后; 不是买入建议"]
    ss.push(f"大底规则回测 近{len(bench)}个交易日", "\n\n".join(lines))
    print("\n".join(lines).replace("**", ""))


def main():
    if MODE == "prepare":
        do_prepare()
    elif MODE == "scan":
        do_scan(SHARD_INDEX, SHARD_TOTAL)
    elif MODE == "merge":
        do_merge()
    elif MODE == "all":
        do_prepare()
        if os.path.exists(f"{PREP_DIR}/universe.csv"):
            total = min(MAX_SHARDS, max(1, math.ceil(len(pd.read_csv(f"{PREP_DIR}/universe.csv")) / PER_SHARD)))
            for i in range(total):
                do_scan(i, total)
            os.environ["SHARD_TOTAL"] = str(total)
            do_merge()
    else:
        print("未知 MODE:", MODE)
        sys.exit(1)


if __name__ == "__main__":
    main()
