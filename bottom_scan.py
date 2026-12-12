# -*- coding: utf-8 -*-
"""
bottom_scan.py  全市场分片扫描: 找"大底"股票
规则(与 sector_score.py / stock_review.py 一致):
  大底 = 近22个月(周K窗口, 默认672天)最低价; 日K(近70根)与周K最低价相同(大底出现在最近70个交易日内);
  现价距大底 <= NEAR_PCT; 底部抬高确认(大底后反弹>=REBOUND_MIN%、回踩>=PULLBACK_MIN%、回踩低点高出大底>=HL_MIN%);
  今日出现日线买点(放量突破平台/回踩企稳/底部放量阳线/均线金叉/MACD零轴下金叉)。
并按走势相关性给入选股票标注所属行业板块, 标出"刚启动"的板块(★)。
合并时自动识别"大盘集体探底日"(很多股票共享同一个大底日, 说明是大盘集体杀跌, 不是个股自己的大底),
把这批"随大盘探底后反弹"的单独归类; 个股自己的大底再区分"新底"和"双底"(大底在70个交易日前, 近期再探不破)。
合并时会读取上一次的结果(prev/ 目录, 由工作流自动下载), 默认只推送变化: 新进A类的、掉出A类的; 找不到上次结果就推完整榜单。
另外单独找"V反转形态"(类似士兰微): 近22个月内从高点深度回撤(默认≥50%)到大底、底部已抬高、现价站上MA5/10/20、
日线 MACD 在零轴下方金叉(10日内); 不管是不是随大盘探底都会列出(标注), 并显示获利盘比例的近似值。

分三步(GitHub Actions 里由三个 job 串起来):
  MODE=prepare : 取全A股票列表 + 行业板块打分/走势 -> prep/
  MODE=scan    : 按 SHARD_INDEX/SHARD_TOTAL 取一片股票逐只分析 -> results/scan_N.csv
  MODE=merge   : 合并各片结果, 推送 Server酱 -> output/
  MODE=all     : 本地一把跑完(测试用)

环境变量: SENDKEY, FORCE, PER_SHARD(每片股票数, 默认400), MAX_SHARDS(默认16), SCAN_WORKERS(默认4),
         NEAR_PCT(30), REBOUND_MIN(8), PULLBACK_MIN(2), HL_MIN(3), BOTTOM_MIN_DAYS(0), WEEK_DAYS(672), TOP_N(25), CLUSTER_PCT(1.0, 某个大底日占全部取到日线股票的比例达到此值就算大盘集体探底日), FULL_LIST(1=有上次结果时也附带完整榜单), DD_MIN(50, V反转要求的最小回撤%), MACD_AGE(10, 金叉后最多几个交易日)
说明: 取数、买点判断、板块打分都复用 sector_score.py(请和它放在同一目录, 并保持是最新版)。仅为形态筛选, 不是买入建议。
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
import akshare as ak

import sector_score as ss

MODE = os.getenv("MODE", "all")
FORCE = os.getenv("FORCE", "0") == "1"
PER_SHARD = int(os.getenv("PER_SHARD", "400") or 400)
MAX_SHARDS = int(os.getenv("MAX_SHARDS", "16") or 16)
SHARD_INDEX = int(os.getenv("SHARD_INDEX", "0") or 0)
SHARD_TOTAL = int(os.getenv("SHARD_TOTAL", "1") or 1)
WORKERS = int(os.getenv("SCAN_WORKERS", "4") or 4)
NEAR_PCT = float(os.getenv("NEAR_PCT", "30") or 30)
REBOUND_MIN = float(os.getenv("REBOUND_MIN", "8") or 8)
PULLBACK_MIN = float(os.getenv("PULLBACK_MIN", "2") or 2)
HL_MIN = float(os.getenv("HL_MIN", "3") or 3)
BOTTOM_MIN_DAYS = int(os.getenv("BOTTOM_MIN_DAYS", "0") or 0)
WEEK_DAYS = int(os.getenv("WEEK_DAYS", "672") or 672)
TOP_N = int(os.getenv("TOP_N", "25") or 25)
CLUSTER_PCT = float(os.getenv("CLUSTER_PCT", "1.0") or 1.0)

FULL_LIST = os.getenv("FULL_LIST", "0") == "1"
DD_MIN = float(os.getenv("DD_MIN", "50") or 50)
MACD_AGE = int(os.getenv("MACD_AGE", "10") or 10)
PREP_DIR, RES_DIR, OUT_DIR, PREV_DIR = "prep", "results", "output", "prev"
TODAY = ss.TODAY
SCAN_START = (TODAY - dt.timedelta(days=WEEK_DAYS + 90)).strftime("%Y%m%d")   # 多取约3个月, 保证周K窗口完整
CODE_PREFIX = ("600", "601", "603", "605", "688", "689", "000", "001", "002", "003", "300", "301")


def safe_read(path: str, **kw) -> pd.DataFrame:
    """读取 CSV, 文件不存在或为空时返回空表, 不崩溃(本文件自带, 不依赖 sector_score.py 的版本)"""
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        return pd.read_csv(path, **kw)
    except Exception as e:
        print(f"[warn] 读取 {path} 失败: {type(e).__name__}")
        return pd.DataFrame()


# ------------------------------------------------------------ 共用判定 ----
def higher_low_state(high, low, bi: int) -> dict:
    """"底部抬高"确认(与 sector_score.py 里的同名函数一致)"""
    n = len(low)
    base = float(low[bi])
    peak, pl = float(high[bi]), float("inf")
    got = None
    for i in range(bi + 1, n):
        if high[i] > peak:
            peak, pl = float(high[i]), float("inf")
        else:
            pl = min(pl, float(low[i]))
        if pl < float("inf") and got is None:
            rebound = (peak / base - 1) * 100
            pull = (1 - pl / peak) * 100
            hl = (pl / base - 1) * 100
            if rebound >= REBOUND_MIN and pull >= PULLBACK_MIN and hl >= HL_MIN:
                got = (rebound, pull, hl)
    if got is not None:
        return {"确认": True, "反弹%": got[0], "回踩%": got[1], "回踩低点高出%": got[2]}
    return {"确认": False, "反弹%": (peak / base - 1) * 100,
            "回踩%": (1 - pl / peak) * 100 if pl < float("inf") else 0.0,
            "回踩低点高出%": (pl / base - 1) * 100 if pl < float("inf") else None}


def analyze_bottom(h: pd.DataFrame, code: str):
    """返回 (结果dict或None, 是否日周同底)。只保留日/周K同底且距大底<=NEAR_PCT的股票。"""
    d = h.reset_index(drop=True)
    if len(d) < 250:
        return None, False
    dates = pd.to_datetime(d["date"])
    low = d["low"].astype(float)
    high = d["high"].astype(float)
    close = d["close"].astype(float)
    n = len(d)
    end = dates.iloc[-1]
    wi = int(low[dates > end - pd.Timedelta(days=WEEK_DAYS)].idxmin())
    week_low = float(low.iloc[wi])
    day_low = float(low.iloc[-70:].min())
    same = abs(day_low - week_low) / week_low <= 0.005
    if not same:
        return None, False
    last = float(close.iloc[-1])
    dist = (last / week_low - 1) * 100
    if dist > NEAR_PCT:
        return None, True
    age = n - 1 - wi
    hls = higher_low_state(high.to_numpy(), low.to_numpy(), wi)
    confirmed = bool(hls["确认"]) or (BOTTOM_MIN_DAYS > 0 and age >= BOTTOM_MIN_DAYS)
    bp = ss.buy_points(d, ss.limit_ratio(code)) if n >= 40 else None
    tags = bp[0] if bp else []
    cat = "A" if (confirmed and tags) else ("B" if confirmed else "C")
    r5 = (last / float(close.iloc[-6]) - 1) * 100 if n > 6 else 0.0
    chg = float(d["chg"].iloc[-1])
    di = int(low.iloc[-70:].idxmin())                       # 最近70根里的最低点(近期低点)
    kind = "双底" if age > 70 else "新底"                    # 大底在70个交易日前、近期再探不破 = 双底

    # --- "V反转"特征(类似士兰微): 深度回撤 + 底部抬高 + 站上均线 + MACD零轴下金叉 ---
    in_win = (dates > end - pd.Timedelta(days=WEEK_DAYS)).to_numpy()
    s0 = int(np.argmax(in_win))                                   # 周K窗口起点位置
    hi_arr = high.to_numpy()
    pi = s0 + int(np.argmax(hi_arr[s0:wi + 1])) if wi > s0 else wi   # 大底之前的最高点
    peak = float(hi_arr[pi])
    drawdown = (1 - week_low / peak) * 100 if peak > 0 else 0.0
    ma5, ma10, ma20 = (float(close.rolling(k).mean().iloc[-1]) for k in (5, 10, 20))
    above_ma = bool(last >= ma5 and last >= ma10 and last >= ma20)
    dif = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    dea = dif.ewm(span=9, adjust=False).mean()
    kk = 0
    while kk < 30 and kk < n and dif.iloc[-1 - kk] > dea.iloc[-1 - kk]:
        kk += 1                                                   # DIF在DEA上方已连续几根
    macd0 = bool(dif.iloc[-1] < 0 and dif.iloc[-1] > dea.iloc[-1] and kk <= MACD_AGE)
    tp = ((high + low + close) / 3).iloc[-250:]
    v250 = d["vol"].astype(float).iloc[-250:]
    profit = float(v250[tp <= last].sum() / v250.sum() * 100) if v250.sum() > 0 else float("nan")   # 获利盘比例(近似)
    vshape = bool(confirmed and drawdown >= DD_MIN and above_ma and macd0)
    return {
        "类别": cat, "现价": round(last, 2), "大底": round(week_low, 2), "大底日": dates.iloc[wi].strftime("%Y-%m-%d"),
        "大底距今": age, "距大底%": round(dist, 1), "底部抬高": confirmed,
        "反弹%": round(hls["反弹%"], 1), "回踩%": round(hls["回踩%"], 1),
        "回踩低点高出%": None if hls["回踩低点高出%"] is None else round(hls["回踩低点高出%"], 1),
        "买点": "、".join(tags), "5日%": round(r5, 1), "今日%": round(chg, 1),
        "类型": kind, "近期低点": round(float(low.iloc[di]), 2), "近期低点日": dates.iloc[di].strftime("%Y-%m-%d"),
        "回撤%": round(drawdown, 1), "高点": round(peak, 2), "高点到大底(日)": int(wi - pi), "站上均线": above_ma,
        "MACD零轴下金叉": macd0, "获利盘%": None if pd.isna(profit) else round(profit, 0), "V反转": vshape,
    }, True


# ------------------------------------------------------------ 股票池 ----
def get_universe() -> pd.DataFrame:
    """取全A股票(代码+名称)。依次尝试多个来源, 失败自动换下一个。"""
    def norm(df):
        if df is None or len(df) == 0:
            return None
        ccol = next((c for c in ("code", "证券代码", "A股代码", "代码", "股票代码") if c in df.columns), None)
        ncol = next((c for c in ("name", "证券简称", "A股简称", "名称", "股票简称") if c in df.columns), None)
        if ccol is None:
            return None
        o = pd.DataFrame({"代码": df[ccol].astype(str).str.zfill(6),
                          "名称": df[ncol].astype(str) if ncol else df[ccol].astype(str)})
        return o

    frames = []
    fn = ss.pick_fn("stock_info_a_code_name")
    if fn is not None:
        o = norm(ss.call(fn, n=2))
        if o is not None:
            frames.append(o)
    if not frames:
        parts = []
        for fname, kw in (("stock_info_sh_name_code", {"symbol": "主板A股"}), ("stock_info_sh_name_code", {"symbol": "科创板"}),
                          ("stock_info_sz_name_code", {"symbol": "A股列表"})):
            f = ss.pick_fn(fname)
            if f is None:
                continue
            o = norm(ss.call(f, n=2, **kw))
            if o is not None:
                parts.append(o)
        if parts:
            frames.append(pd.concat(parts))
    if not frames:
        for fname in ("stock_zh_a_spot_em", "stock_zh_a_spot"):
            f = ss.pick_fn(fname)
            if f is None:
                continue
            o = norm(ss.call(f, n=1))
            if o is not None:
                frames.append(o)
                break
    if not frames:
        return pd.DataFrame(columns=["代码", "名称"])
    u = pd.concat(frames, ignore_index=True).drop_duplicates("代码")
    u = u[u["代码"].str.startswith(CODE_PREFIX)]
    u = u[~u["名称"].str.contains("ST|退", na=False)]
    return u.sort_values("代码").reset_index(drop=True)


# ------------------------------------------------------------ 三个阶段 ----
def do_prepare():
    os.makedirs(PREP_DIR, exist_ok=True)
    if not FORCE and not ss.is_trade_day(TODAY):
        print(f"{TODAY} 非交易日, 跳过")
        gh_output("trade", "false")
        return
    u = get_universe()
    print(f"股票池: {len(u)} 只")
    if len(u) < 500:
        msg = f"股票池只取到 {len(u)} 只(正常应有5000多只), 已停止。可稍后重试。"
        print(msg)
        ss.push(f"{TODAY} 全市场大底扫描: 股票池获取失败", msg)
        gh_output("trade", "false")
        return
    u.to_csv(f"{PREP_DIR}/universe.csv", index=False, encoding="utf-8-sig")

    # 行业板块: 打分 + 走势(用来给入选股票按走势相关性归板块), 失败不影响主流程
    try:
        src, names = ss.choose_source()
        if src is not None:
            mkt = ss.fetch_market()
            data = ss.fetch_all(src, "行业", names)
            if len(data) >= 10:
                asof0 = pd.Series([x["date"].iloc[-1] for x in data.values()]).mode().iloc[0]
                data = ss.align_asof(data, asof0)
                rows = [r for r in (ss.score_sector("行业", n, x, mkt) for n, x in data.items()) if r]
                ind = pd.DataFrame(rows)
                hot = ss.just_started(ind)
                hot[["板块", "得分", "周期阶段"]].to_csv(f"{PREP_DIR}/hot_sectors.csv", index=False, encoding="utf-8-sig")
                ret = pd.DataFrame({n: x.set_index("date")["close"].astype(float).pct_change() for n, x in data.items()})
                ret.index = pd.to_datetime(ret.index)
                ret.to_csv(f"{PREP_DIR}/ind_ret.csv", encoding="utf-8-sig")
                print(f"行业板块 {len(data)} 个, 刚启动 {len(hot)} 个")
    except Exception as e:
        print(f"[warn] 行业板块准备失败, 入选股票将不标注板块: {type(e).__name__}: {str(e)[:150]}")

    total = min(MAX_SHARDS, max(1, math.ceil(len(u) / PER_SHARD)))
    print(f"分 {total} 片, 每片约 {math.ceil(len(u) / total)} 只")
    gh_output("trade", "true")
    gh_output("total", str(total))
    gh_output("shards", json.dumps(list(range(total))))


def gh_output(key: str, value: str):
    print(f"[output] {key}={value}")
    path = os.getenv("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"{key}={value}\n")


def load_sector_tools():
    hot_set, ok = set(), False
    p1, p2 = f"{PREP_DIR}/ind_ret.csv", f"{PREP_DIR}/hot_sectors.csv"
    if os.path.exists(p1):
        ret = pd.read_csv(p1, index_col=0)
        ret.index = pd.Index([x.date() for x in pd.to_datetime(ret.index)])
        ss.IND_RET = ret
        ok = True
    if os.path.exists(p2):
        hs = safe_read(p2)
        hot_set = set(hs["板块"].astype(str)) if "板块" in hs.columns else set()
    return hot_set, ok


def do_scan(index: int, total: int):
    os.makedirs(RES_DIR, exist_ok=True)
    u = pd.read_csv(f"{PREP_DIR}/universe.csv", dtype={"代码": str})
    mine = u.iloc[index::total]
    hot_set, sector_ok = load_sector_tools()
    print(f"分片 {index}/{total}: {len(mine)} 只; 板块标注{'可用' if sector_ok else '不可用'}")

    def work(item):
        code, name = item
        h = ss.stock_daily(code, start=SCAN_START, count=False)
        if h is None:
            return code, name, None, False, None
        res, same = analyze_bottom(h, code)
        if res is not None and sector_ok:
            sec, corr = ss.assign_sector(h)
            res["板块"] = sec if (sec is not None and corr >= ss.CORR_MIN) else ""
            res["相关"] = round(corr, 2) if sec else None
            res["刚启动"] = bool(res["板块"] and res["板块"] in hot_set)
        return code, name, res, same, True

    rows, ok, nodata, same_n = [], 0, 0, 0
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for f in [ex.submit(work, (r["代码"], r["名称"])) for _, r in mine.iterrows()]:
            try:
                code, name, res, same, got = f.result()
                if not got:
                    nodata += 1
                    continue
                ok += 1
                same_n += int(same)
                if res is not None:
                    rows.append({"代码": code, "名称": name, **res})
            except Exception as e:
                ss.warn("scan", f"{type(e).__name__}: {str(e)[:120]}")
    cols = ["代码", "名称", "类别", "现价", "大底", "大底日", "大底距今", "距大底%", "底部抬高", "反弹%", "回踩%",
            "回踩低点高出%", "买点", "5日%", "今日%", "板块", "相关", "刚启动", "类型", "近期低点", "近期低点日",
            "回撤%", "高点", "高点到大底(日)", "站上均线", "MACD零轴下金叉", "获利盘%", "V反转"]
    out = pd.DataFrame(rows).reindex(columns=cols)
    out.to_csv(f"{RES_DIR}/scan_{index}.csv", index=False, encoding="utf-8-sig")
    with open(f"{RES_DIR}/stats_{index}.json", "w", encoding="utf-8") as f:
        json.dump({"股票": len(mine), "取到日线": ok, "失败": nodata, "日周同底": same_n, "入选": len(out)}, f)
    print(f"分片 {index} 完成: 取到日线 {ok}/{len(mine)}, 日/周K同底 {same_n}, 距大底<={NEAR_PCT:.0f}% {len(out)}")


def load_prev():
    """读取上一次的最终结果(prev/bottom_scan_YYYYMMDD.csv)。没有或格式不对返回 (None, None)"""
    fs = sorted(glob.glob(f"{PREV_DIR}/bottom_scan_*.csv"))
    if not fs:
        return None, None
    df = safe_read(fs[-1], dtype={"代码": str})
    if df.empty or "类别" not in df.columns or "代码" not in df.columns:
        return None, None
    for c, dv in (("随大盘", False), ("刚启动", False)):
        if c not in df.columns:
            df[c] = dv
        df[c] = df[c].fillna(False).astype(bool)
    d = os.path.basename(fs[-1])[12:20]
    return df, f"{d[:4]}-{d[4:6]}-{d[6:]}" if len(d) == 8 else d


def labels(df: pd.DataFrame) -> dict:
    """代码 -> 状态: A/B/C(个股自己的大底) 或 随大盘A/随大盘B/随大盘C"""
    return {r["代码"]: ("随大盘" if r["随大盘"] else "") + str(r["类别"]) for _, r in df.iterrows()}


def do_merge():
    os.makedirs(OUT_DIR, exist_ok=True)
    files = sorted(glob.glob(f"{RES_DIR}/scan_*.csv"))
    got_idx = sorted(int(os.path.basename(f)[5:-4]) for f in files)
    frames = [safe_read(f, dtype={"代码": str}) for f in files]
    frames = [x for x in frames if not x.empty]
    allr = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    tot = {"股票": 0, "取到日线": 0, "失败": 0, "日周同底": 0}
    for f in glob.glob(f"{RES_DIR}/stats_*.json"):
        st = json.load(open(f, encoding="utf-8"))
        for k in tot:
            tot[k] += st.get(k, 0)
    expected = int(os.getenv("SHARD_TOTAL", "0") or 0)
    missing = [i for i in range(expected) if i not in got_idx] if expected else []
    print(f"收到分片 {len(files)}/{expected or '?'}; 缺少 {missing}; 汇总 {tot}")

    need = ["代码", "名称", "类别", "刚启动", "距大底%", "买点", "类型", "大底日", "板块", "V反转", "回撤%"]
    for c in need:
        if c not in allr.columns:
            allr[c] = np.nan
    allr["刚启动"] = allr["刚启动"].fillna(False).astype(bool)
    allr["V反转"] = allr["V反转"].fillna(False).astype(bool)

    # 大盘集体探底日: 某个大底日被超过 CLUSTER_PCT% 的股票共享, 说明是大盘集体杀跌, 不是个股自己的大底
    lo_d = hi_d = None
    allr["随大盘"] = False
    if len(allr):
        dts = pd.to_datetime(allr["大底日"])
        vc = dts.value_counts()
        thr = max(30, CLUSTER_PCT / 100 * max(tot["取到日线"], 1))
        flagged = vc[vc >= thr].index
        if len(flagged):
            lo_d, hi_d = flagged.min(), flagged.max()        # 把首尾之间的日子也算进去(中间几天零散)
            allr["随大盘"] = ((dts >= lo_d) & (dts <= hi_d)).to_numpy()

    own, beta = allr[~allr["随大盘"]], allr[allr["随大盘"]]
    key = ["刚启动", "距大底%"]
    A = own[own["类别"] == "A"].sort_values(key, ascending=[False, True])
    B = own[own["类别"] == "B"].sort_values(key, ascending=[False, True])
    C = own[own["类别"] == "C"]
    bA, bB, bC = (int((beta["类别"] == x).sum()) for x in ("A", "B", "C"))
    allr.sort_values(["随大盘", "类别", "刚启动", "距大底%"], ascending=[True, True, False, True]).to_csv(
        f"{OUT_DIR}/bottom_scan_{TODAY.strftime('%Y%m%d')}.csv", index=False, encoding="utf-8-sig")

    def fmt(r) -> str:
        sec = ""
        if isinstance(r.get("板块"), str) and r["板块"]:
            sec = f" | {r['板块']}{'★刚启动' if r['刚启动'] else ''}(相关{r['相关']})"
        hlv = r["回踩低点高出%"]
        hl = f"{hlv:+.0f}%" if pd.notna(hlv) else "-"
        buy = f" | 买点: {r['买点']}" if isinstance(r["买点"], str) and r["买点"] else ""
        if r.get("类型") == "双底":
            base = f"双底: 旧底{r['大底']}({r['大底日']}) 近期再探{r['近期低点']}({r['近期低点日']})"
        else:
            base = f"新底: 大底{r['大底']}({r['大底日']}, 距今{int(r['大底距今'])}日)"
        return (f"- {r['名称']}({r['代码']}){sec} | {base} | 现价{r['现价']} 距大底{r['距大底%']:+.0f}% | "
                f"反弹{r['反弹%']:+.0f}% 回踩-{r['回踩%']:.0f}% 高出大底{hl}{buy} | 5日{r['5日%']:+.1f}% 今日{r['今日%']:+.1f}%")

    def brief(r) -> str:
        sec = f" | {r['板块']}{'★' if r['刚启动'] else ''}" if isinstance(r.get("板块"), str) and r["板块"] else ""
        return f"- {r['名称']}({r['代码']}){sec} | 现价{r['现价']} 距大底{r['距大底%']:+.0f}% | 今日{r['今日%']:+.1f}%"

    lines = [
        f"**全市场大底扫描** 分片{len(files)}/{expected or '?'}; 股票{tot['股票']}只, 取到日线{tot['取到日线']}只(失败{tot['失败']}只); "
        f"日/周K同底{tot['日周同底']}只 -> 距大底≤{NEAR_PCT:.0f}%共{len(allr)}只",
    ]
    if missing:
        lines.append(f"- ⚠ 缺少分片 {missing}: 这几片的股票没有扫描到, 请去 Actions 看是否失败后重跑")
    if lo_d is not None:
        lines.append(f"- 大盘集体探底日: {lo_d.date()}~{hi_d.date()}, 共{len(beta)}只股票在这几天见底(占入选的{len(beta) / max(len(allr), 1):.0%}), "
                     f"已单独归类, A/B/C只含个股自己的大底({len(own)}只)")
    else:
        lines.append("- 没有发现集中的大盘探底日, 全部按个股大底处理")

    prev, prev_date = load_prev()
    cur_lab = labels(allr)

    # V反转形态(类似士兰微): 不管是不是随大盘探底都列出, 标注类型
    V = allr[allr["V反转"]].sort_values(["刚启动", "回撤%"], ascending=[False, False])
    prev_v = set(prev[prev["V反转"].fillna(False).astype(bool)]["代码"]) if (prev is not None and "V反转" in prev.columns) else set()

    def fmt_v(r) -> str:
        sec = f" | {r['板块']}{'★刚启动' if r['刚启动'] else ''}(相关{r['相关']})" if isinstance(r.get("板块"), str) and r["板块"] else ""
        new = "(新)" if (prev is not None and r["代码"] not in prev_v) else ""
        kind = "随大盘探底" if r["随大盘"] else "个股大底"
        prof = f"{r['获利盘%']:.0f}%" if pd.notna(r["获利盘%"]) else "-"
        return (f"- {new}{r['名称']}({r['代码']}){sec} | {kind} | 高点{r['高点']}→大底{r['大底']}({r['大底日']}) "
                f"回撤-{r['回撤%']:.0f}% 历时{int(r['高点到大底(日)'])}日 | 现价{r['现价']} 距大底{r['距大底%']:+.0f}% | "
                f"反弹{r['反弹%']:+.0f}% 回踩-{r['回踩%']:.0f}% | MACD零轴下金叉, 站上MA5/10/20 | 获利盘≈{prof} | 今日{r['今日%']:+.1f}%")

    v_lines = ["", f"**【V反转形态(类似士兰微: 深度回撤≥{DD_MIN:.0f}% + 底部已抬高 + 站上MA5/10/20 + MACD零轴下金叉)】{len(V)}只**"
                   + (f"(新进{sum(1 for c in V['代码'] if c not in prev_v)}只)" if prev is not None else "")]
    v_lines += [fmt_v(r) for _, r in V.head(TOP_N).iterrows()] or ["- 暂无"]
    v_lines.append("- 获利盘≈=近250日成交量里成交价不高于现价的比例(近似, 和软件里的筹码分布有差别); 该形态里随大盘探底的也在其中, 请看标注")
    title = f"{TODAY:%m-%d}大底扫描 A{len(A)}/B{len(B)} V{len(V)}"    # Server酱标题最长32字, 要短
    full_sections = [
        f"**【A类: 个股自己的大底 + 底部已抬高 + 今日有买点】{len(A)}只**(★=所属板块刚启动, 排前面)",
        *([fmt(r) for _, r in A.head(TOP_N).iterrows()] or ["- 暂无"]),
        "", f"**【B类: 个股自己的大底 + 底部已抬高, 今日无买点(观察)】{len(B)}只**",
        *([fmt(r) for _, r in B.head(max(10, TOP_N // 2)).iterrows()] or ["- 暂无"]),
        "", f"**【个股自己的大底, 但底部还没抬高(暂不入选)】{len(C)}只**",
        "", f"**【随大盘探底后反弹(仅供参考)】A类{bA}只/B类{bB}只/C类{bC}只**",
    ]
    bs = beta[(beta["类别"] == "A") & beta["刚启动"]].sort_values("距大底%").head(8)
    if len(bs):
        full_sections.append("- 其中所属板块刚启动的A类(按距大底从近到远, 前8只):")
        full_sections += [fmt(r) for _, r in bs.iterrows()]
    rule = (f"- 规则: 近22个月最低价为大底(日/周K同底); 底部抬高=反弹≥{REBOUND_MIN:.0f}%、回踩≥{PULLBACK_MIN:.0f}%、回踩低点高出大底≥{HL_MIN:.0f}%; "
            "买点=放量突破平台/回踩企稳/底部放量阳线/均线金叉/MACD零轴下金叉; 板块按走势相关性近似归属; 双底=大底在70个交易日前、近期再探不破")

    if prev is None:
        lines += ["- 没有找到上次的结果, 本次推送完整榜单; 下次起默认只推送变化(新进A类/掉出A类)", rule] + v_lines + [""] + full_sections
    else:
        prev_lab = labels(prev)
        pa = sum(1 for v in prev_lab.values() if v == "A")
        pb = sum(1 for v in prev_lab.values() if v == "B")
        pc = sum(1 for v in prev_lab.values() if v == "C")
        lines.append(f"- 与上次({prev_date})对比, 个股自己的大底: A类 {pa}→{len(A)}, B类 {pb}→{len(B)}, C类 {pc}→{len(C)}")
        a_cur = {r["代码"] for _, r in A.iterrows()}
        a_prev = {c for c, v in prev_lab.items() if v == "A"}
        new_codes = [c for c in A["代码"] if c not in a_prev]
        drop_codes = [c for c in a_prev if c not in a_cur]
        idx = allr.set_index("代码")
        pidx = prev.set_index("代码")

        def why_new(c):
            v = prev_lab.get(c)
            return {"B": "上次是B类, 今日出现买点", "C": "上次底部还没抬高, 现已确认且有买点", None: "上次不在榜内(新进入距大底≤%d%%范围或新形成大底)" % NEAR_PCT}.get(
                v, "上次属于随大盘探底批, 现归个股大底" if v and v.startswith("随大盘") else "-")

        def why_drop(c):
            v = cur_lab.get(c)
            if v == "B":
                return "买点消失, 仍是B类(底部仍抬高)"
            if v == "C":
                return "现为C类(底部抬高未确认, 多半又创新低)"
            if v and v.startswith("随大盘"):
                return "现归随大盘探底批"
            return "已不在榜内(现价距大底超过%d%%或日/周K不再同底)" % NEAR_PCT

        lines += [rule, "", f"**【新进A类(个股大底+底部已抬高+今日有买点)】{len(new_codes)}只**(★=所属板块刚启动)"]
        newdf = A[A["代码"].isin(new_codes)]
        for _, r in newdf.head(TOP_N).iterrows():
            lines += [fmt(r), f"  ↳ {why_new(r['代码'])}"]
        if not len(newdf):
            lines.append("- 无")
        lines += ["", f"**【掉出A类】{len(drop_codes)}只**"]
        for c in drop_codes[:TOP_N]:
            if c in idx.index:
                r = idx.loc[c]
                lines += [f"- {r['名称']}({c}) | 现价{r['现价']} 距大底{r['距大底%']:+.0f}% | 今日{r['今日%']:+.1f}%", f"  ↳ {why_drop(c)}"]
            else:
                r = pidx.loc[c]
                lines += [f"- {r['名称']}({c}) | 上次距大底{r['距大底%']:+.0f}%", f"  ↳ {why_drop(c)}"]
        if not drop_codes:
            lines.append("- 无")
        lines += ["", f"**【当前A类共{len(A)}只】**(★=所属板块刚启动)"]
        lines += [brief(r) for _, r in A.head(TOP_N).iterrows()] or ["- 暂无"]
        lines.append(f"- 随大盘探底批: A类{bA}只/B类{bB}只/C类{bC}只(不单独列出, 完整结果在 Artifacts 的 CSV 里)")
        lines += v_lines
        if FULL_LIST:
            lines += [""] + full_sections
        title = f"{TODAY:%m-%d}大底扫描 新进{len(new_codes)}掉出{len(drop_codes)} A{len(A)} V{len(V)}"

    ss.push(title, "\n\n".join(lines))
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
