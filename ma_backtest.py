# -*- coding: utf-8 -*-
"""
ma_backtest.py  均线形态回测(全市场, 分片)
问题: "五日线在月线(20日线)上方, 之后上涨的概率是不是更大?" 用历史数据直接检验, 而不是凭印象。

做法: 在过去 BT_DAYS 个交易日里每隔 BT_STEP 个交易日取一天 D, 只用 D 当天及以前的收盘价算
  MA5(五日线)、MA20(月线, 20个交易日约一个月), 把全市场股票按状态分组:
    三个二元特征: 5日线>20日线 / 收盘>20日线 / 收盘>5日线 (共8种组合) + 当天金叉(5日线上穿20日线)/死叉(下穿)
  再统计 D 收盘买入、持有 5/10/20 个交易日后: 平均涨幅、上涨占比、相对"同一天全市场等权平均"的超额,
  以及超额的粗略显著性(按有效独立窗口校正的t, |t|<2 基本不能说明有差别)。

三步(GitHub Actions 里由三个 job 串起来): MODE=prepare / scan / merge, 本地测试用 MODE=all。
环境变量: SENDKEY, FORCE, BT_DAYS(默认500), BT_STEP(默认5), PER_SHARD(400), SCAN_WORKERS(4)
取数复用 sector_score.py, 股票池/日期工具复用 bottom_scan.py 与 bottom_backtest.py(请放在同一目录并保持最新)。

局限: 股票池是当前上市公司(幸存者偏差); 没计交易费用和滑点, 涨停买不进/跌停卖不出没考虑;
      只有最近约两年的数据, 行情风格不同时结论可能不同; 只统计历史, 不代表以后。不是投资建议。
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
import bottom_backtest as bb

MODE = os.getenv("MODE", "all")
FORCE = os.getenv("FORCE", "0") == "1"
BT_DAYS = int(os.getenv("BT_DAYS", "500") or 500)
BT_STEP = max(1, int(os.getenv("BT_STEP", "5") or 5))
PER_SHARD = int(os.getenv("PER_SHARD", "400") or 400)
MAX_SHARDS = int(os.getenv("MAX_SHARDS", "16") or 16)
SHARD_INDEX = int(os.getenv("SHARD_INDEX", "0") or 0)
SHARD_TOTAL = int(os.getenv("SHARD_TOTAL", "1") or 1)
WORKERS = int(os.getenv("SCAN_WORKERS", "4") or 4)
HZ = (5, 10, 20)

PREP_DIR, RES_DIR, OUT_DIR = "prep", "results", "output"
TODAY = ss.TODAY
HIST_START = (TODAY - dt.timedelta(days=int(BT_DAYS * 1.6) + 120)).strftime("%Y%m%d")
COLS = ["日期", "状态", "n"] + [f"{x}{k}" for k in HZ for x in ("c", "s", "p")]


def state_key(a: bool, b: bool, c: bool) -> str:
    return f"{'5>20' if a else '5<=20'}|{'收>20' if b else '收<=20'}|{'收>5' if c else '收<=5'}"


def scan_stock(h: pd.DataFrame, bt_dates: list) -> dict:
    """返回 {(日期, 状态): 计数字典}; 状态包括8种组合、事件(金叉/死叉)和 ALL(全部股票, 用作基准)。"""
    d = h.reset_index(drop=True)
    n = len(d)
    if n < 60:
        return {}
    close = d["close"].to_numpy(float)
    s = pd.Series(close)
    ma5, ma20 = s.rolling(5).mean().to_numpy(), s.rolling(20).mean().to_numpy()
    pos = {pd.Timestamp(x).date(): i for i, x in enumerate(pd.to_datetime(d["date"]))}
    acc = {}

    def add(key, fw):
        a = acc.setdefault(key, {"n": 0, **{f"{x}{k}": 0.0 for k in HZ for x in ("c", "s", "p")}})
        a["n"] += 1
        for k, v in fw.items():
            a[f"c{k}"] += 1
            a[f"s{k}"] += v
            a[f"p{k}"] += 1 if v > 0 else 0

    for D in bt_dates:
        t = pos.get(D)
        if t is None or t < 25 or np.isnan(ma20[t]) or close[t] <= 0:
            continue
        fw = {k: close[t + k] / close[t] - 1 for k in HZ if t + k < n}
        a_, b_, c_ = ma5[t] > ma20[t], close[t] > ma20[t], close[t] > ma5[t]
        add((D, state_key(a_, b_, c_)), fw)
        add((D, "ALL"), fw)
        if a_ and ma5[t - 1] <= ma20[t - 1]:
            add((D, "事件:金叉(5日线当天上穿20日线)"), fw)
        if (not a_) and ma5[t - 1] > ma20[t - 1]:
            add((D, "事件:死叉(5日线当天下穿20日线)"), fw)
    return acc


# ------------------------------------------------------------ 三个阶段 ----
def do_prepare():
    os.makedirs(PREP_DIR, exist_ok=True)
    if not FORCE and not ss.is_trade_day(TODAY):
        print(f"{TODAY} 非交易日, 跳过")
        bs.gh_output("trade", "false")
        return
    u = bs.get_universe()
    print(f"股票池: {len(u)} 只")
    if len(u) < 500:
        msg = f"股票池只取到 {len(u)} 只(正常应有5000多只), 均线回测已停止。"
        print(msg)
        ss.push("均线回测: 股票池获取失败", msg)
        bs.gh_output("trade", "false")
        return
    u.to_csv(f"{PREP_DIR}/universe.csv", index=False, encoding="utf-8-sig")
    last_done = TODAY - dt.timedelta(days=1) if ss.CUT_TODAY else TODAY
    bt = bb.trade_dates_upto(last_done)[-BT_DAYS:]
    bt = bt[::-1][::BT_STEP][::-1]
    print(f"回测日期: {bt[0]} ~ {bt[-1]} 共 {len(bt)} 个样本日(每{BT_STEP}个交易日取一天)")
    pd.DataFrame({"日期": [str(x) for x in bt]}).to_csv(f"{PREP_DIR}/bt_dates.csv", index=False)
    total = min(MAX_SHARDS, max(1, math.ceil(len(u) / PER_SHARD)))
    print(f"分 {total} 片, 每片约 {math.ceil(len(u) / total)} 只")
    bs.gh_output("trade", "true")
    bs.gh_output("total", str(total))
    bs.gh_output("shards", json.dumps(list(range(total))))


def do_scan(index: int, total: int):
    os.makedirs(RES_DIR, exist_ok=True)
    u = pd.read_csv(f"{PREP_DIR}/universe.csv", dtype={"代码": str})
    mine = u.iloc[index::total]
    bt = [dt.datetime.strptime(x, "%Y-%m-%d").date() for x in pd.read_csv(f"{PREP_DIR}/bt_dates.csv")["日期"]]
    print(f"分片 {index}/{total}: {len(mine)} 只; 样本日 {len(bt)} 个")

    def work(code):
        h = ss.stock_daily(code, start=HIST_START, count=False)
        return None if h is None else scan_stock(h, bt)

    tot, ok, nodata = {}, 0, 0
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for f in [ex.submit(work, c) for c in mine["代码"]]:
            try:
                r = f.result()
                if r is None:
                    nodata += 1
                    continue
                ok += 1
                for key, v in r.items():
                    cur = tot.setdefault(key, {kk: 0.0 for kk in v})
                    for kk, vv in v.items():
                        cur[kk] += vv
            except Exception as e:
                ss.warn("ma", f"{type(e).__name__}: {str(e)[:120]}")
    pd.DataFrame([{"日期": str(D), "状态": st, **v} for (D, st), v in tot.items()]).reindex(columns=COLS).to_csv(
        f"{RES_DIR}/ma_{index}.csv", index=False, encoding="utf-8-sig")
    with open(f"{RES_DIR}/ma_stats_{index}.json", "w", encoding="utf-8") as f:
        json.dump({"股票": len(mine), "取到日线": ok, "失败": nodata}, f)
    print(f"分片 {index} 完成: 取到日线 {ok}/{len(mine)}")


# ------------------------------------------------------------ 汇总 ----
def pct(x, nd=1, sign=True):
    return "-" if x is None or pd.isna(x) else (f"{x * 100:+.{nd}f}%" if sign else f"{x * 100:.{nd}f}%")


def do_merge():
    os.makedirs(OUT_DIR, exist_ok=True)
    files = sorted(glob.glob(f"{RES_DIR}/ma_[0-9]*.csv"))
    got = sorted(int(os.path.basename(f)[3:-4]) for f in files)
    expected = int(os.getenv("SHARD_TOTAL", "0") or 0)
    missing = [i for i in range(expected) if i not in got] if expected else []
    frames = [x for x in (bs.safe_read(f) for f in files) if not x.empty]
    if not frames:
        ss.push("均线回测: 没有结果", "没有取到足够的数据, 回测没有结果。")
        return
    allr = pd.concat(frames, ignore_index=True).groupby(["日期", "状态"], as_index=False).sum(numeric_only=True)
    st = {"股票": 0, "取到日线": 0, "失败": 0}
    for f in glob.glob(f"{RES_DIR}/ma_stats_*.json"):
        x = json.load(open(f, encoding="utf-8"))
        for k in st:
            st[k] += x.get(k, 0)
    print(f"收到分片 {len(files)}/{expected or '?'}; 缺少 {missing}; {st}")

    base = allr[allr["状态"] == "ALL"].set_index("日期")
    mk = {k: (base[f"s{k}"] / base[f"c{k}"].replace(0, np.nan)) for k in HZ}      # 日期 -> 全市场等权平均后续涨幅
    body = allr[allr["状态"] != "ALL"]

    def sel(pred):
        m = body["状态"].map(pred)
        return body[m].groupby("日期").sum(numeric_only=True)

    groups = [
        ("5日线在20日线上方", lambda s: s.startswith("5>20|")),
        ("5日线在20日线下方(含等于)", lambda s: s.startswith("5<=20|")),
        ("收盘在20日线上方", lambda s: "|收>20|" in s),
        ("收盘在20日线下方(含等于)", lambda s: "|收<=20|" in s),
        ("收盘在5日线上方", lambda s: s.endswith("|收>5")),
        ("收盘在5日线下方(含等于)", lambda s: s.endswith("|收<=5")),
        ("多头排列(5>20 且 收>5)", lambda s: s.startswith("5>20|") and s.endswith("|收>5")),
        ("空头排列(5<=20 且 收<=5)", lambda s: s.startswith("5<=20|") and s.endswith("|收<=5")),
        ("当天金叉(5日线上穿20日线)", lambda s: s.startswith("事件:金叉")),
        ("当天死叉(5日线下穿20日线)", lambda s: s.startswith("事件:死叉")),
    ]
    out, per_date = [], {}
    for name, pred in groups:
        g = sel(pred)
        for k in HZ:
            c, s_, p_ = g[f"c{k}"], g[f"s{k}"], g[f"p{k}"]
            c = c[c > 0]
            if c.empty:
                out.append({"组": name, "持有": k, "样本数": 0})
                continue
            m = (s_[c.index] / c)                                    # 每个样本日该组的平均后续涨幅
            ex = m - mk[k].reindex(c.index)                          # 超额: 减去同日全市场等权平均
            neff = max(1.0, len(c) * min(1.0, BT_STEP / k))
            sd = ex.std(ddof=1)
            t_adj = ex.mean() / (sd / np.sqrt(neff)) if (len(ex) > 2 and sd and sd > 0) else np.nan
            out.append({
                "组": name, "持有": k, "样本数": int(c.sum()), "日期数": len(c),
                "均值": s_[c.index].sum() / c.sum(), "上涨占比": p_[c.index].sum() / c.sum(),
                "超额均值": (c * ex).sum() / c.sum(), "按日平均超额": ex.mean(), "校正t": t_adj, "有效窗口": neff,
            })
            per_date[(name, k)] = ex
    summ = pd.DataFrame(out)
    summ.to_csv(f"{OUT_DIR}/ma_backtest_summary_{TODAY.strftime('%Y%m%d')}.csv", index=False, encoding="utf-8-sig")
    allr.to_csv(f"{OUT_DIR}/ma_backtest_raw_{TODAY.strftime('%Y%m%d')}.csv", index=False, encoding="utf-8-sig")

    lines = [f"**均线形态回测** {base.index.min()}~{base.index.max()}, 共{len(base)}个样本日(每{BT_STEP}个交易日取一天); "
             f"股票{st['股票']}只, 取到日线{st['取到日线']}只。五日线=MA5, 月线=20日线(MA20)。"
             "买入=信号日收盘价; 超额=相对同一天全市场等权平均; 校正t按有效独立窗口算, |t|<2基本不能说明有差别"]
    if missing:
        lines.append(f"- ⚠ 缺少分片 {missing}, 结果不完整")
    lines.append("- 全市场等权基准平均后续涨幅: " + "  ".join(f"{k}日{pct(mk[k].mean())}" for k in HZ))
    for k in HZ:
        lines += ["", f"**持有{k}个交易日后**"]
        for name, _ in groups:
            r = summ[(summ["组"] == name) & (summ["持有"] == k)].iloc[0]
            if r["样本数"] == 0 or pd.isna(r.get("均值")):
                lines.append(f"- {name}: 无样本")
                continue
            lines.append(f"- {name}: 样本{int(r['样本数'])} | 均值{pct(r['均值'])} 上涨{pct(r['上涨占比'], 0, False)} | "
                         f"超额均值{pct(r['超额均值'])} 按日平均超额{pct(r['按日平均超额'])}(校正t≈{r['校正t']:.1f}, 有效窗口≈{r['有效窗口']:.0f})")
    # 分季度: 看是不是随行情变化(持有20日, 5日线在20日线上方 vs 下方)
    try:
        qa, qb = per_date[("5日线在20日线上方", 20)], per_date[("5日线在20日线下方(含等于)", 20)]
        q = lambda s: pd.PeriodIndex(pd.to_datetime(s.index), freq="Q").astype(str)
        bq = mk[20].dropna()
        bq.index = pd.PeriodIndex(pd.to_datetime(bq.index), freq="Q").astype(str)
        bq = bq.groupby(level=0).mean()
        da, db = qa.groupby(q(qa)).mean(), qb.groupby(q(qb)).mean()
        lines += ["", "**分季度(持有20日): 当季全市场平均后续涨幅 / 5日线在20日线上方的超额 / 下方的超额**"]
        for qq in sorted(set(da.index) | set(db.index)):
            lines.append(f"- {qq}: 基准{pct(bq.get(qq))} | 上方{pct(da.get(qq))} | 下方{pct(db.get(qq))}")
    except Exception as e:
        print(f"[warn] 分季度汇总失败: {type(e).__name__}: {str(e)[:100]}")
    lines += ["", "**怎么看**",
              "- 只有校正t绝对值明显大于2、并且在不同季度方向一致, 才能说\"这个条件下上涨概率确实更大\"; 否则只是这段行情里的巧合",
              "- 5日线和20日线都是收盘价的平均, 信号滞后, 短期(1~4周)的A股常见反转效应(近期涨得多的反而容易回吐), 所以\"多头排列=更容易涨\"不一定成立",
              "- 幸存者偏差(退市股不在内)、没计交易成本、涨停买不进都没考虑; 历史统计不代表以后, 不是投资建议"]
    ss.push(f"均线形态回测 {len(base)}个样本日", "\n\n".join(lines))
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
