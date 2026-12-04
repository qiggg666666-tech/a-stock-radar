# -*- coding: utf-8 -*-
"""
sector_score.py  板块信号打分 (行业板块, 可选概念板块)

每个交易日盘后: 对每个板块按 趋势 / 动量 / 量能 / 位置 四类共 13 项条件打 0-100 分,
对比前一交易日分数变化, 附大盘环境, 推送 Server酱。
数据源: 同花顺(THS)优先, 失败自动切东方财富(EM); 沪深300 作大盘参照。

环境变量:
  SENDKEY          Server酱 SendKey
  FORCE=1          非交易日也运行(测试用)
  INCLUDE_CONCEPT=1  同时给概念板块打分(默认只做行业板块)
  MAX_CONCEPT      概念板块最多处理多少个(默认 200)
  TOP_N            推送榜单长度(默认 15)
  WATCH            关注板块关键词, 逗号分隔(默认 证券,券商)
  SOURCE           auto / ths / em (默认 auto)
  WORKERS          并发数(默认 3, 太大容易被限流)
  CYCLE_TH         判定一轮涨/跌波段的反转幅度(默认 0.10 即 10%)
  ROT_DAYS         轮动时间线只看多少个交易日内启动的板块(默认 60)
  ROT_N            轮动时间线最多列几个(默认 15)
  LEADLAG_MIN      领先/跟随关系的最低周收益相关系数(默认 0.25)
  BOARD_MIN        连续涨停至少几板才入选(默认 2)
  JUST_DAYS        本轮启动不超过多少个交易日算"刚启动"(默认 15), 另外周期阶段为"启动期"的也算
  JUST_SCORE       刚启动板块的最低得分(默认 50)
  BOARD_TOP        连板股/涨停因子榜单最多列几只(默认 15)
  FACTOR_MIN       涨停因子分最低多少才入选(默认 6, 满分12)
  FACTOR_SECTORS   最多取几个刚启动板块做涨停因子筛选(默认 8)
  PER_SECTOR       每个板块最多取几只成分股(按成交额, 默认 30)
  MAX_CAND         涨停因子候选股总数上限(默认 120)
  POOL_DAYS        取最近几个交易日的炸板池/强势股池/涨停池做候选(默认 3)
  LADDER_N         多周期低点筛选只看因子分/蓄势分靠前的前N只(默认 40)
  NEAR_UNIV        \"大底+买点\"筛选的候选股上限(默认 200)
  CORR_MIN         按走势相关性把股票归到板块时的最低相关系数(默认 0.45)
  LADDER_ON        1=同时输出上一版的\"低点阶梯\"榜(默认关闭)
  BOTTOM_MIN_DAYS  另一条放行途径: 大底至少出现在多少个交易日之前也算\"底部已确认\"(默认 0=不启用)
  REBOUND_MIN      底部抬高确认: 大底之后至少反弹多少%(默认 8)
  PULLBACK_MIN     底部抬高确认: 反弹之后至少回踩多少%(默认 2)
  HL_MIN           底部抬高确认: 回踩低点至少比大底高多少%(默认 3, 即回踩不破前低)
  NEAR_PCT         \"接近大底\"的阈值: 现价距年低不超过多少%(默认 30)
  PRE_MIN          \"即将具备涨停因子\"的蓄势分下限(默认 5, 满分8)

说明: 分数是技术面信号的汇总, 不是买入建议。
"""
import os
import re
import sys
import time
import threading
import datetime as dt
from collections import Counter
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import akshare as ak
import requests

SENDKEY = os.getenv("SENDKEY", "")
FORCE = os.getenv("FORCE", "0") == "1"
INCLUDE_CONCEPT = os.getenv("INCLUDE_CONCEPT", "0") == "1"
MAX_CONCEPT = int(os.getenv("MAX_CONCEPT", "200") or 200)
TOP_N = int(os.getenv("TOP_N", "15") or 15)
WATCH = [w.strip() for w in os.getenv("WATCH", "证券,券商").split(",") if w.strip()]
SOURCE = os.getenv("SOURCE", "auto").lower()
WORKERS = int(os.getenv("WORKERS", "3") or 3)
CYCLE_TH = float(os.getenv("CYCLE_TH", "0.10") or 0.10)
ROT_DAYS = int(os.getenv("ROT_DAYS", "60") or 60)
ROT_N = int(os.getenv("ROT_N", "15") or 15)
LEADLAG_MIN = float(os.getenv("LEADLAG_MIN", "0.25") or 0.25)
BOARD_MIN = int(os.getenv("BOARD_MIN", "2") or 2)
JUST_DAYS = int(os.getenv("JUST_DAYS", "15") or 15)
JUST_SCORE = float(os.getenv("JUST_SCORE", "50") or 50)
BOARD_TOP = int(os.getenv("BOARD_TOP", "15") or 15)
FACTOR_MIN = int(os.getenv("FACTOR_MIN", "6") or 6)
FACTOR_SECTORS = int(os.getenv("FACTOR_SECTORS", "8") or 8)
PER_SECTOR = int(os.getenv("PER_SECTOR", "30") or 30)
MAX_CAND = int(os.getenv("MAX_CAND", "120") or 120)
PRE_MIN = int(os.getenv("PRE_MIN", "5") or 5)
POOL_DAYS = int(os.getenv("POOL_DAYS", "3") or 3)
LADDER_N = int(os.getenv("LADDER_N", "40") or 40)
NEAR_PCT = float(os.getenv("NEAR_PCT", "30") or 30)
NEAR_UNIV = int(os.getenv("NEAR_UNIV", "200") or 200)
BOTTOM_MIN_DAYS = int(os.getenv("BOTTOM_MIN_DAYS", "0") or 0)
REBOUND_MIN = float(os.getenv("REBOUND_MIN", "8") or 8)
PULLBACK_MIN = float(os.getenv("PULLBACK_MIN", "2") or 2)
HL_MIN = float(os.getenv("HL_MIN", "3") or 3)
CORR_MIN = float(os.getenv("CORR_MIN", "0.45") or 0.45)
LADDER_ON = os.getenv("LADDER_ON", "0") == "1"
OUT_DIR = "output"

TODAY = dt.datetime.now(ZoneInfo("Asia/Shanghai")).date()
START = (TODAY - dt.timedelta(days=1100)).strftime("%Y%m%d")  # 约3年, 周期统计需要较长历史
END = TODAY.strftime("%Y%m%d")
STK_START = (TODAY - dt.timedelta(days=150)).strftime("%Y%m%d")
LONG_START = (TODAY - dt.timedelta(days=3000)).strftime("%Y%m%d")   # 约8年, 与K线软件的季K/年K范围相当
FACTOR_ROWS = []   # factor_lines 算出的候选股结果, 供多周期低点筛选使用
IND_RET = None     # 各行业板块的日收益矩阵(日期 x 板块), 用来按走势相关性给股票归板块
NOW_BJ = dt.datetime.now(ZoneInfo("Asia/Shanghai"))
CUT_TODAY = NOW_BJ.hour * 60 + NOW_BJ.minute < 15 * 60 + 30   # 15:30 前当日K线还没走完, 不计入


def keep_done(o):
    """只保留走完的交易日K线"""
    return (o[o["date"] < TODAY] if CUT_TODAY else o[o["date"] <= TODAY]).reset_index(drop=True)

SRC_NAME = {"ths": "同花顺", "em": "东方财富"}


# ------------------------------------------------------------ 工具 ----
_WARNED = {}


def warn(tag: str, msg: str, limit: int = 3):
    c = _WARNED.get(tag, 0) + 1
    _WARNED[tag] = c
    if c <= limit:
        print(f"[warn] {tag}: {msg}")


def pick_fn(*names):
    """按顺序找第一个存在的 akshare 函数。akshare 改名后旧名字会报 AttributeError 并在信息里写出新名字,
    这里自动跟过去; 都找不到返回 None"""
    for n in names:
        try:
            fn = getattr(ak, n)
            if fn is not None:
                return fn
        except AttributeError as e:
            m = re.search(r"更名为\s*([A-Za-z0-9_]+)", str(e))
            if m:
                fn = getattr(ak, m.group(1), None)
                if fn is not None:
                    print(f"[info] {n} 已改名为 {m.group(1)}, 自动改用")
                    return fn
    return None


def call(fn, *args, n=2, **kw):
    """调用接口; 被限流立刻放弃(不原地干等), 交给上层换数据源"""
    name = getattr(fn, "__name__", str(fn))
    for _ in range(n):
        try:
            r = fn(*args, **kw)
            if r is not None and len(r) > 0:
                return r
            warn(name + ":empty", "返回空数据")
        except Exception as e:
            warn(name, f"{type(e).__name__}: {str(e)[:160]}")
            if "RateLimit" in type(e).__name__ or "限流" in str(e):
                return None
        time.sleep(1)
    return None


def push(title: str, text: str):
    if not SENDKEY:
        print("未设置 SENDKEY, 跳过推送")
        return
    try:
        r = requests.post(
            f"https://sctapi.ftqq.com/{SENDKEY}.send",
            data={"title": title[:90], "desp": text}, timeout=15,
        )
        print("Server酱返回:", r.status_code, r.text[:200])
    except Exception as e:
        print("推送失败:", e)


def is_trade_day(d: dt.date) -> bool:
    for name in ("calendar_trade_date_hist_sina", "tool_trade_date_hist_sina"):
        fn = pick_fn(name)
        if fn is None:
            continue
        try:
            cal = fn()
            col = "trade_date" if "trade_date" in cal.columns else cal.columns[0]
            return d in set(pd.to_datetime(cal[col]).dt.date)
        except Exception as e:
            warn("trade_cal", f"{type(e).__name__}: {str(e)[:120]}")
    return d.weekday() < 5


# ------------------------------------------------------------ 数据 ----
_COLMAP = {
    "日期": "date", "date": "date", "时间": "date",
    "收盘价": "close", "收盘": "close", "close": "close",
    "成交量": "vol", "volume": "vol",
    "成交额": "amt", "amount": "amt",
}


def norm_hist(df):
    """统一列名为 date/close/vol/amt, 按日期升序"""
    if df is None or len(df) == 0:
        return None
    out = {}
    for col in df.columns:
        key = _COLMAP.get(str(col).strip())
        if key and key not in out:
            out[key] = df[col]
    if "date" not in out or "close" not in out:
        return None
    o = pd.DataFrame(out)
    o["date"] = pd.to_datetime(o["date"]).dt.date
    for k in ("close", "vol", "amt"):
        if k in o.columns:
            o[k] = pd.to_numeric(o[k], errors="coerce")
    o = o.dropna(subset=["close"]).sort_values("date").drop_duplicates("date")
    o = keep_done(o)
    return o if len(o) >= 30 else None


def names_from(df) -> list:
    if df is None or len(df) == 0:
        return []
    for col in ("name", "板块名称", "概念名称", "板块", "名称"):
        if col in df.columns:
            return df[col].astype(str).tolist()
    return df.iloc[:, 0].astype(str).tolist()


def list_names(src: str, kind: str) -> list:
    if src == "ths":
        fn = pick_fn("stock_board_industry_name_ths" if kind == "行业" else "stock_board_concept_name_ths")
    else:
        fn = pick_fn("stock_board_industry_name_em" if kind == "行业" else "stock_board_concept_name_em")
    return names_from(call(fn)) if fn else []


def fetch_hist(src: str, kind: str, name: str):
    df = None
    if src == "ths":
        fn = pick_fn("stock_board_industry_index_ths" if kind == "行业" else "stock_board_concept_index_ths")
        if fn:
            df = call(fn, symbol=name, start_date=START, end_date=END)
    else:
        if kind == "行业":
            fn = pick_fn("stock_board_industry_hist_em")
            if fn:
                df = call(fn, symbol=name, start_date=START, end_date=END, period="日k", adjust="")
        else:
            fn = pick_fn("stock_board_concept_hist_em")
            if fn:
                df = call(fn, symbol=name, period="daily", start_date=START, end_date=END, adjust="")
    return norm_hist(df)


def choose_source():
    """依次探测数据源, 返回 (源, 行业板块名列表); 都不可用返回 (None, [])"""
    order = ["ths", "em"] if SOURCE == "auto" else [SOURCE]
    for src in order:
        names = list_names(src, "行业")
        if not names:
            print(f"[warn] {SRC_NAME.get(src, src)} 板块列表获取失败")
            continue
        for n in names[:3]:
            if fetch_hist(src, "行业", n) is not None:
                print(f"数据源: {SRC_NAME.get(src, src)}, 行业板块 {len(names)} 个")
                return src, names
        print(f"[warn] {SRC_NAME.get(src, src)} 历史行情探测失败")
    return None, []


def fetch_market():
    """沪深300 日线: 依次尝试多个来源, 并把失败原因打出来"""
    tries = [
        ("stock_zh_index_daily", {"symbol": "sh000300"}),
        ("stock_zh_index_daily_em", {"symbol": "sh000300"}),
        ("stock_zh_index_daily_tx", {"symbol": "sh000300"}),
        ("index_zh_a_hist", {"symbol": "000300", "period": "daily", "start_date": START, "end_date": END}),
    ]
    for fname, kw in tries:
        fn = pick_fn(fname)
        if fn is None:
            warn(f"market:{fname}", f"{fname} 在当前 akshare 版本里找不到")
            continue
        df = call(fn, **kw)
        m = norm_hist(df)
        if m is not None:
            print(f"沪深300 数据来自 {fname}")
            return m
        if df is not None:
            warn(f"market:{fname}", f"{fname} 返回{len(df)}行, 列{list(df.columns)[:6]}, 无法使用")
    return None


def align_asof(data: dict, asof0) -> dict:
    """所有板块截齐到同一个日期; 最后一根K线不是该日的(数据没更新)直接剔除"""
    out = {}
    for n, d in data.items():
        d2 = d[d["date"] <= asof0].reset_index(drop=True)
        if len(d2) and d2["date"].iloc[-1] == asof0:
            out[n] = d2
    return out


def fetch_all(src: str, kind: str, names: list) -> dict:
    def work(n):
        d = fetch_hist(src, kind, n)
        time.sleep(0.2)
        return n, d

    res = {}
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for f in [ex.submit(work, n) for n in names]:
            try:
                n, d = f.result()
                if d is not None:
                    res[n] = d
            except Exception as e:
                warn("fetch_all", f"{type(e).__name__}: {str(e)[:120]}")
    return res


# ------------------------------------------------------------ 打分 ----
def pick_vol(x: pd.DataFrame):
    for col in ("amt", "vol"):
        if col in x.columns:
            v = x[col].to_numpy(dtype=float)
            tail = v[-25:]
            if len(tail) >= 25 and np.isfinite(tail).all() and (tail > 0).all():
                return v
    return None


def score_at(d: pd.DataFrame, k: int):
    """用截至第 k 行的数据给板块打分(0-100)。返回 dict 或 None。
    只统计能算出来的条件, 缺数据的项目不计入分母。"""
    x = d.iloc[: k + 1]
    if len(x) < 65:
        return None
    c = x["close"].to_numpy(dtype=float)
    pts = [0.0, 0.0]  # [得分, 满分]
    tags = []

    def add(cond, w, tag=None):
        pts[1] += w
        if cond:
            pts[0] += w
            if tag:
                tags.append(tag)

    ma5, ma5p = c[-5:].mean(), c[-6:-1].mean()
    ma20, ma20p = c[-20:].mean(), c[-21:-1].mean()
    ma60 = c[-60:].mean()
    ma20_5 = c[-25:-5].mean()
    r5 = c[-1] / c[-6] - 1
    r20 = c[-1] / c[-21] - 1

    # 趋势 30
    add(c[-1] > ma20, 8)
    add(c[-1] > ma60, 7, "站上60日线")
    add(ma20 > ma60, 5)
    add(ma20 > ma20_5, 5)
    add(c[-1] >= c[-20:].max() * 0.97, 5, "近20日高位")

    # 动量 25 (相对沪深300)
    if "mkt" in x.columns and x["mkt"].notna().tail(21).all():
        m = x["mkt"].to_numpy(dtype=float)
        add(r5 > m[-1] / m[-6] - 1, 8, "5日强于大盘")
        add(r20 > m[-1] / m[-21] - 1, 8)
    add(r5 > 0, 4)
    add((np.diff(c[-4:]) > 0).sum() >= 2, 5)

    # 量能 25
    v = pick_vol(x)
    vr = None
    if v is not None:
        v20 = v[-21:-1].mean()
        vr = v[-1] / v20 if v20 > 0 else 0
        v5r = v[-5:].mean() / v20 if v20 > 0 else 0
        add(1.2 <= vr <= 3.5, 10, "放量")
        add(v5r > 1.1, 8)
        add(c[-1] > c[-2] and vr > 1.2, 7, "放量上涨")
        if c[-1] > ma20 and c[-2] <= ma20p and vr > 1.2:
            tags.append("放量上穿20日线")

    # 位置与风险 20
    add(c[-1] / c[-20:].min() - 1 < 0.25, 10)
    add(r20 < 0.30, 5)
    add(r5 < 0.15, 5)
    if r5 >= 0.15:
        tags.append("短线过热")
    if ma5 > ma20 and ma5p <= ma20p:
        tags.append("短均线金叉")

    if pts[1] <= 0:
        return None
    return {
        "score": round(pts[0] / pts[1] * 100, 1),
        "r5": round(r5 * 100, 2), "r20": round(r20 * 100, 2),
        "vr": round(vr, 2) if vr is not None else None,
        "tags": tags,
    }


# ------------------------------------------------------------ 周期 ----
CYC_KEYS = ["周期阶段", "周期进度%", "本轮天数", "本轮幅度%", "均涨天数", "均涨幅%",
            "均跌天数", "均跌幅%", "周期均长天", "波段数", "本轮方向", "本轮起点"]


def zigzag(c, th: float):
    """反转幅度 >= th 才确认一个拐点。返回 (已确认拐点[(下标, 价格, 'H'/'L')], 当前方向, 当前极值下标, 当前极值价)。"""
    pivots = []
    trend = 0
    ext_i, ext_p = 0, c[0]
    for i in range(1, len(c)):
        p = c[i]
        if trend == 0:
            if p >= c[0] * (1 + th):
                pivots.append((0, c[0], "L"))
                trend, ext_i, ext_p = 1, i, p
            elif p <= c[0] * (1 - th):
                pivots.append((0, c[0], "H"))
                trend, ext_i, ext_p = -1, i, p
        elif trend == 1:
            if p > ext_p:
                ext_i, ext_p = i, p
            elif p <= ext_p * (1 - th):
                pivots.append((ext_i, ext_p, "H"))
                trend, ext_i, ext_p = -1, i, p
        else:
            if p < ext_p:
                ext_i, ext_p = i, p
            elif p >= ext_p * (1 + th):
                pivots.append((ext_i, ext_p, "L"))
                trend, ext_i, ext_p = 1, i, p
    return pivots, trend, ext_i, ext_p


def cycle_info(df: pd.DataFrame, th: float = CYCLE_TH):
    """用历史涨跌波段统计板块的平均周期, 并判断当前处在本轮的哪个阶段。
    历史不足(少于约一年)或波段太少时返回 None。"""
    c = df["close"].to_numpy(dtype=float)
    n = len(c)
    if n < 250:
        return None
    pv, trend, ext_i, ext_p = zigzag(c, th)
    if trend == 0 or len(pv) < 3:
        return None

    waves = []  # (方向, 天数, 涨跌幅)
    for a, b in zip(pv[:-1], pv[1:]):
        waves.append(("up" if a[2] == "L" else "dn", b[0] - a[0], b[1] / a[1] - 1))
    if pv[0][0] == 0 and len(waves) >= 4:
        waves = waves[1:]  # 首段起点不是真实拐点, 不计入统计
    up = [w for w in waves if w[0] == "up"]
    dn = [w for w in waves if w[0] == "dn"]
    if len(up) < 2 or len(dn) < 2:
        return None
    up_days, up_ret = float(np.mean([w[1] for w in up])), float(np.mean([w[2] for w in up]))
    dn_days, dn_ret = float(np.mean([w[1] for w in dn])), float(np.mean([w[2] for w in dn]))

    base_i, base_p, _ = pv[-1]
    days = n - 1 - base_i
    if trend == 1:   # 当前处于上涨波(自最近一个低点起)
        gain = c[-1] / base_p - 1
        prog = max(days / up_days, gain / up_ret) if up_ret > 0 else days / up_days
        stage = "启动期" if prog < 0.35 else "上升中期" if prog < 0.8 else "上升后期"
        if c[-1] <= ext_p * (1 - th * 0.5):
            stage += "·高位回撤"
        move = gain
    else:            # 当前处于回落波(自最近一个高点起)
        drop = c[-1] / base_p - 1
        prog = max(days / dn_days, drop / dn_ret) if dn_ret < 0 else days / dn_days
        stage = "回落初期" if prog < 0.35 else "回落中期" if prog < 0.8 else "回落后期"
        if c[-1] >= ext_p * (1 + th * 0.5):
            stage += "·反弹中"
        move = drop
    return {
        "周期阶段": stage, "周期进度%": round(min(prog, 1.5) * 100),
        "本轮天数": int(days), "本轮幅度%": round(move * 100, 1),
        "均涨天数": round(up_days), "均涨幅%": round(up_ret * 100, 1),
        "均跌天数": round(dn_days), "均跌幅%": round(dn_ret * 100, 1),
        "周期均长天": round(up_days + dn_days), "波段数": len(waves),
        "本轮方向": "涨波" if trend == 1 else "回落波",
        "本轮起点": df["date"].iloc[base_i].strftime("%Y-%m-%d"),
    }


def score_sector(kind: str, name: str, df: pd.DataFrame, mkt):
    d = df.copy()
    if mkt is not None:
        mm = mkt[["date", "close"]].rename(columns={"close": "mkt"})
        d = d.merge(mm, on="date", how="left")
        d["mkt"] = d["mkt"].ffill()
    now = score_at(d, len(d) - 1)
    if now is None:
        return None
    prev = score_at(d, len(d) - 2)
    cyc = cycle_info(df) or {}
    row = {
        "类型": kind, "板块": name, "数据日期": d["date"].iloc[-1],
        "得分": now["score"],
        "前日得分": prev["score"] if prev else None,
        "变化": round(now["score"] - prev["score"], 1) if prev else None,
        "5日%": now["r5"], "20日%": now["r20"], "量比": now["vr"],
        "信号": "、".join(now["tags"][:4]),
    }
    for k in CYC_KEYS:
        row[k] = cyc.get(k)
    return row


def market_env(mkt, ind_data: dict):
    parts, score, cnt = [], 0, 0
    if mkt is not None and len(mkt) >= 61:
        c = mkt["close"].to_numpy(dtype=float)
        a20, a60 = c[-1] > c[-20:].mean(), c[-1] > c[-60:].mean()
        score += int(a20) + int(a60)
        cnt += 2
        parts.append(f"沪深300{'站上' if a20 else '低于'}20日线、{'站上' if a60 else '低于'}60日线")
    amts = [d.set_index("date")["amt"] for d in ind_data.values() if "amt" in d.columns]
    if len(amts) >= 20:
        t = pd.concat(amts, axis=1)
        full = t.notna().sum(axis=1) >= 0.8 * t.shape[1]
        tot = t.sum(axis=1)[full]
        if len(tot) >= 22 and tot.iloc[-21:-1].mean() > 0:
            ratio = float(tot.iloc[-1] / tot.iloc[-21:-1].mean())
            score += int(ratio >= 1.0)
            cnt += 1
            parts.append(f"行业板块总成交额为20日均值的{ratio:.2f}倍")
    if cnt == 0:
        return "未知", "大盘数据缺失"
    r = score / cnt
    return ("偏强" if r >= 0.75 else "中性" if r >= 0.4 else "偏弱"), "；".join(parts)


# ------------------------------------------------------------ 轮动 ----
def rotation_timeline(ind_df: pd.DataFrame) -> pd.DataFrame:
    """本轮启动先后: 当前处于上涨波、且在 ROT_DAYS 个交易日内从低点启动的板块, 按启动日期从早到晚排序,
    只保留最近启动的 ROT_N 个。"""
    if "本轮方向" not in ind_df.columns:
        return ind_df.iloc[0:0]
    x = ind_df[(ind_df["本轮方向"] == "涨波") & (ind_df["本轮天数"] <= ROT_DAYS)]
    x = x.dropna(subset=["本轮起点"]).sort_values(["本轮起点", "得分"], ascending=[True, False])
    return x.tail(ROT_N)


def weekly_returns(data: dict, min_weeks: int = 100):
    """各板块的周收益矩阵(周五收盘), 样本不足返回 None"""
    cols = {}
    for n, d in data.items():
        s = d[["date", "close"]].copy()
        s.index = pd.to_datetime(s["date"])
        w = s["close"].resample("W-FRI").last().dropna()
        cols[n] = w.pct_change()
    if not cols:
        return None
    m = pd.DataFrame(cols)
    m = m.dropna(thresh=int(0.8 * m.shape[1])).fillna(0.0)
    return m if len(m) >= min_weeks else None


def lead_lag(w: pd.DataFrame, target: str, max_lag: int = 4, min_corr: float = LEADLAG_MIN):
    """周收益的滞后相关: 返回 (领先target的板块, 跟随target的板块),
    每项 (板块, 相差几周, 相关系数), 按相关系数从高到低。只是统计相关, 不代表因果。"""
    if target not in w.columns:
        return [], []
    t = w[target]
    leaders, followers = [], []
    for a in w.columns:
        if a == target:
            continue
        s = w[a]
        lead = [(k, s.shift(k).corr(t)) for k in range(1, max_lag + 1)]    # a 领先 target k 周
        follow = [(k, s.shift(-k).corr(t)) for k in range(1, max_lag + 1)]  # a 落后 target k 周
        kl, cl = max(lead, key=lambda z: -9 if pd.isna(z[1]) else z[1])
        kf, cf = max(follow, key=lambda z: -9 if pd.isna(z[1]) else z[1])
        if cl >= min_corr:
            leaders.append((a, kl, float(cl)))
        if cf >= min_corr:
            followers.append((a, kf, float(cf)))
    leaders.sort(key=lambda z: -z[2])
    followers.sort(key=lambda z: -z[2])
    return leaders, followers


# ------------------------------------------------------------ 连板 ----
def just_started(ind_df: pd.DataFrame) -> pd.DataFrame:
    """刚启动的板块: 周期阶段为启动期, 或自低点起涨不超过 JUST_DAYS 个交易日; 且得分不低于 JUST_SCORE"""
    stage = ind_df["周期阶段"].fillna("").astype(str).str.startswith("启动")
    days = pd.to_numeric(ind_df["本轮天数"], errors="coerce")
    recent = (ind_df["本轮方向"] == "涨波") & (days <= JUST_DAYS)
    return ind_df[(stage | recent) & (ind_df["得分"] >= JUST_SCORE)]


def fetch_zt_pool(day: dt.date):
    """取涨停池(含连板数、所属行业)。当日没有数据就往前退几天。返回 (DataFrame, 实际日期) 或 (None, None)"""
    fn = pick_fn("stock_zt_pool_em")
    if fn is None:
        return None, None
    d = day
    for _ in range(4):
        if d.weekday() < 5:
            df = call(fn, date=d.strftime("%Y%m%d"), n=1)
            if df is not None and "连板数" in df.columns:
                return df, d
        d -= dt.timedelta(days=1)
    return None, None


def match_sector(industry, names):
    """涨停池的所属行业 -> 板块名: 先完全相同, 再互相包含(取最长)"""
    ind = str(industry)
    if ind in names:
        return ind
    cands = [n for n in names if len(n) >= 2 and (n in ind or ind in n)]
    return max(cands, key=len) if cands else None


def fmt_hhmm(v) -> str:
    t = str(v).split(".")[0].zfill(6)
    return f"{t[:2]}:{t[2:4]}"


def board_lines(ind_df: pd.DataFrame, asof: dt.date):
    """在刚启动的板块里找连续涨停的股票。返回要推送的文字行。"""
    pool, used = fetch_zt_pool(asof)
    if pool is None:
        print("[warn] 涨停池获取失败, 跳过连板筛选")
        return ["", "**【刚启动板块里的连板股】**", "- 涨停池获取失败(可能被限流), 本次跳过"]
    pool = pool.copy()
    pool["连板数"] = pd.to_numeric(pool["连板数"], errors="coerce").fillna(1).astype(int)
    pool = pool[pool["连板数"] >= BOARD_MIN]
    pool = pool[~pool["名称"].astype(str).str.contains("ST|退", na=False)]

    names = set(ind_df["板块"].tolist())
    hot = just_started(ind_df).set_index("板块")
    info = ind_df.set_index("板块")
    pool["板块"] = pool["所属行业"].apply(lambda x: match_sector(x, names))

    def one(r, with_stage=True) -> str:
        parts = []
        if "封板资金" in r.index and pd.notna(r["封板资金"]):
            parts.append(f"封板资金{float(r['封板资金']) / 1e8:.1f}亿")
        if "首次封板时间" in r.index and pd.notna(r["首次封板时间"]):
            parts.append(f"首封{fmt_hhmm(r['首次封板时间'])}")
        if "炸板次数" in r.index and pd.notna(r["炸板次数"]):
            parts.append(f"炸板{int(r['炸板次数'])}次")
        if "换手率" in r.index and pd.notna(r["换手率"]):
            parts.append(f"换手{float(r['换手率']):.1f}%")
        if "流通市值" in r.index and pd.notna(r["流通市值"]):
            parts.append(f"流通{float(r['流通市值']) / 1e8:.0f}亿")
        sec = r["板块"]
        tag = f"{sec if sec else r['所属行业']}"
        if with_stage and sec and sec in info.index and pd.notna(info.loc[sec, "周期阶段"]):
            tag += f"({info.loc[sec, '周期阶段']} 得分{info.loc[sec, '得分']})"
        return f"- {r['名称']}({r['代码']}) {int(r['连板数'])}连板 | {tag} | " + " ".join(parts)

    a = pool[pool["板块"].isin(hot.index)].sort_values(
        ["连板数", "封板资金"] if "封板资金" in pool.columns else ["连板数"], ascending=False
    )
    b = pool[~pool["板块"].isin(hot.index)].sort_values("连板数", ascending=False)
    day_txt = f"{used}" + ("" if used == asof else f"(板块数据{asof}, 涨停池退到此日)")
    lines = ["", f"**【刚启动板块里的连板股】**(涨停池{day_txt}, 连板数≥{BOARD_MIN}; 刚启动板块{len(hot)}个)"]
    lines += [one(r) for _, r in a.head(BOARD_TOP).iterrows()] or ["- 暂无连板股落在刚启动的板块里"]
    if not b.empty:
        lines += ["", "**【其他连板高度榜(所属板块不是刚启动)】**"]
        lines += [one(r) for _, r in b.head(5).iterrows()]
    print("\n刚启动板块:", ", ".join(hot.index.tolist()) or "无")
    print(f"连板股: 刚启动板块内 {len(a)} 只, 其他 {len(b)} 只")
    return lines


# ------------------------------------------------------------ 涨停因子 ----
def limit_ratio(code: str) -> float:
    return 20.0 if code.startswith(("300", "301", "688")) else 10.0


def sina_sym(code: str) -> str:
    return ("sh" if code.startswith(("6", "9")) else "sz") + code


_STK_COLS = {
    "日期": "date", "date": "date", "收盘": "close", "close": "close",
    "最高": "high", "high": "high", "最低": "low", "low": "low",
    "成交量": "vol", "volume": "vol", "涨跌幅": "chg", "换手率": "turn",
    "outstanding_share": "oshare",
}


def norm_stock(df):
    """个股日线统一列: date/close/high/low/vol/chg(%)/可选 turn(%)、cap(元)"""
    if df is None or len(df) == 0:
        return None
    out = {}
    for col in df.columns:
        k = _STK_COLS.get(str(col).strip())
        if k and k not in out:
            out[k] = df[col]
    if "vol" not in out and "amount" in df.columns:
        out["vol"] = df["amount"]   # 腾讯日线的 amount 实为成交量(手), 只用于比值
    if not {"date", "close", "high", "low", "vol"} <= set(out):
        return None
    o = pd.DataFrame(out)
    o["date"] = pd.to_datetime(o["date"]).dt.date
    for k in o.columns:
        if k != "date":
            o[k] = pd.to_numeric(o[k], errors="coerce")
    o = o.dropna(subset=["close"]).sort_values("date").drop_duplicates("date")
    o = keep_done(o)
    if "chg" not in o.columns:
        o["chg"] = o["close"].pct_change() * 100
    if "turn" in o.columns and (o["turn"].tail(1) > 0).all():
        o["cap"] = o["close"] * o["vol"] * 100 / (o["turn"] / 100)   # 东财成交量单位为手
    elif "oshare" in o.columns:
        o["cap"] = o["close"] * o["oshare"]
    return o if len(o) >= 15 else None


_STK_STATE = {"em": {"fails": 0, "off": False}, "tx": {"fails": 0, "off": False},
              "sina": {"fails": 0, "off": False}}
STK_STATS = {"em": 0, "tx": 0, "sina": 0, "fail": 0}
_STK_LOCK = threading.Lock()
_SRC_CN = {"em": "东财", "tx": "腾讯", "sina": "新浪"}


def _try_src(key: str, fn, limit: int, **kw):
    """用某个数据源取一只股票日线; 连续失败 limit 次后整体关闭这个源"""
    st = _STK_STATE[key]
    if fn is None or st["off"]:
        return None
    df = call(fn, n=1, **kw)
    with _STK_LOCK:
        if df is None:
            st["fails"] += 1
            if st["fails"] >= limit and not st["off"]:
                st["off"] = True
                print(f"[warn] {_SRC_CN[key]}个股日线连续失败{limit}次, 本次运行不再使用")
        else:
            st["fails"] = 0
    return norm_stock(df) if df is not None else None


def stock_daily(code: str, start: str = None, count: bool = True):
    """个股日线(前复权): 东财 -> 腾讯 -> 新浪, 哪个能用用哪个。start 默认近150天, 做多周期低点时传更早的日期"""
    sym = sina_sym(code)
    st = start or STK_START
    src = "em"
    h = _try_src("em", pick_fn("stock_zh_a_hist_em", "stock_zh_a_hist"), 3,
                 symbol=code, period="daily", start_date=st, end_date=END, adjust="qfq")
    if h is None:
        src = "tx"
        h = _try_src("tx", pick_fn("stock_zh_a_hist_tx"), 6,
                     symbol=sym, start_date=st, end_date=END, adjust="qfq")
    if h is None:
        src = "sina"
        h = _try_src("sina", pick_fn("stock_zh_a_daily"), 6,
                     symbol=sym, start_date=st, end_date=END, adjust="")
        time.sleep(0.3)
    if count:
        with _STK_LOCK:
            STK_STATS[src if h is not None else "fail"] += 1
    return h


def fetch_pool(fname: str, day: dt.date):
    """取涨停相关股池(炸板池/强势股池等), 当日没有就往前退几天"""
    fn = pick_fn(fname)
    if fn is None:
        return None, None
    d = day
    for _ in range(4):
        if d.weekday() < 5:
            df = call(fn, date=d.strftime("%Y%m%d"), n=1)
            if df is not None:
                return df, d
        d -= dt.timedelta(days=1)
    return None, None


def limit_factors(h: pd.DataFrame, code: str, flags: set, stage_bonus: int, cap_hint=None):
    """给一只还没涨停的股票算涨停因子分(满分12)。昨日(最新交易日)已涨停的返回 None。"""
    last = h.iloc[-1]
    lim = limit_ratio(code)
    chg = float(last["chg"])
    if chg >= lim - 0.3:
        return None
    c = h["close"].to_numpy(float)
    v = h["vol"].to_numpy(float)
    pts, tags = 0, []

    def add(cond, w, tag):
        nonlocal pts
        if cond:
            pts += w
            tags.append(tag)

    pts += stage_bonus
    tags.append("板块启动期" if stage_bonus >= 2 else "板块刚启动")
    add("炸板" in flags, 2, "炸板(曾触及涨停)")
    add("强势股池" in flags, 1, "强势股池")
    add((h["chg"].iloc[-21:-1] >= lim - 0.3).any(), 1, "近20日有涨停")
    vr = v[-1] / v[-6:-1].mean() if v[-6:-1].mean() > 0 else 0
    add(1.3 <= vr <= 4, 1, "放量")
    hl = float(last["high"] - last["low"])
    pos = (float(last["close"]) - float(last["low"])) / hl if hl > 0 else 0
    add(pos >= 0.7 and 2 <= chg <= lim * 0.7, 1, "收盘偏强")
    ma5 = c[-5:].mean()
    dist5 = (c[-1] / ma5 - 1) * 100
    add(0 <= dist5 <= 5, 1, "站上5日线")
    add(v[-6:-1].min() <= v[-11:-1].mean() * 0.6, 1, "前期缩量")
    cap = float(last["cap"]) if "cap" in h.columns and pd.notna(last.get("cap")) else None
    if cap is None and cap_hint:
        cap = float(cap_hint)   # 腾讯日线没有换手率/市值, 用股池里的流通市值
    cap_ok = cap is not None and 20e8 <= cap <= 300e8
    add(cap_ok, 1, "市值适中")
    r5 = (c[-1] / c[-6] - 1) * 100
    add(r5 <= 15, 1, "未过热")

    # 蓄势分(满分8): 还没出现涨停因子, 但正在酝酿的迹象
    pre, ptags = 0, []

    def padd(cond, tag):
        nonlocal pre
        if cond:
            pre += 1
            ptags.append(tag)

    hi = h["high"].to_numpy(float)
    lo = h["low"].to_numpy(float)
    amp = (hi - lo) / c
    ma10 = c[-10:].mean()
    padd(c[-1] >= hi[-20:].max() * 0.97, "逼近20日高点")
    padd(1.0 <= vr <= 1.3 and v[-5:-1].mean() < v[-15:-5].mean() * 0.9, "缩量后量能抬头")
    padd(amp[-5:].mean() < amp[-15:-5].mean() * 0.7, "振幅收敛")
    padd(ma5 >= ma10 or (ma5 > c[-6:-1].mean() and ma5 / ma10 - 1 >= -0.015), "均线将金叉/已金叉")
    padd(0 < chg <= 3, "小阳试探")
    padd(c[-1] >= c[-20:].mean(), "站上20日线")
    padd(stage_bonus >= 2, "板块启动期")
    padd(cap_ok, "市值适中")
    return {"分": pts, "涨幅": chg, "量比": vr, "5日%": r5,
            "市值亿": round(cap / 1e8) if cap else None, "因子": tags,
            "蓄势": pre, "蓄势项": ptags}


def factor_lines(ind_df: pd.DataFrame, asof: dt.date):
    """刚启动板块里, 最新交易日还没涨停、但具备涨停因子的股票"""
    title = "**【刚启动板块里未涨停、具备涨停因子的股票】**"
    hot_df = just_started(ind_df).sort_values("得分", ascending=False).head(FACTOR_SECTORS)
    if hot_df.empty:
        return ["", title, "- 暂无刚启动的板块"]
    hot = hot_df.set_index("板块")
    hot_names = set(hot.index)

    cand = {}

    def add(code, name, sec, flag=None, cap=None):
        code = str(code).zfill(6)
        nm = str(name)
        if code.startswith(("8", "4", "9")) or "ST" in nm or "退" in nm:
            return
        c = cand.setdefault(code, {"name": nm, "sector": sec, "flags": set()})
        if flag:
            c["flags"].add(flag)
        if "cap" not in c and cap is not None:
            try:
                if pd.notna(cap):
                    c["cap"] = float(cap)
            except (TypeError, ValueError):
                pass

    # A) 刚启动板块的成分股(按成交额取前 PER_SECTOR 只); 连续失败就放弃, 只用 B)
    cons_fn = pick_fn("stock_board_industry_cons_em")
    got = fails = 0
    for sec in hot.index:
        if cons_fn is None or (fails >= 2 and got == 0):
            break
        df = call(cons_fn, symbol=sec, n=1)
        if df is None:
            fails += 1
            continue
        got += 1
        d = df.reindex(columns=["代码", "名称", "涨跌幅", "成交额"]).copy()
        d["成交额"] = pd.to_numeric(d["成交额"], errors="coerce")
        for _, r in d.sort_values("成交额", ascending=False).head(PER_SECTOR).iterrows():
            add(r["代码"], r["名称"], sec)
    src_txt = "成分股" if got else "无(成分股获取失败)"

    # B) 近几个交易日的炸板池/强势股池/涨停池里, 所属行业对得上刚启动板块的
    pool_days, d = [], asof
    while len(pool_days) < POOL_DAYS:
        if d.weekday() < 5:
            pool_days.append(d)
        d -= dt.timedelta(days=1)
    seen = hit = 0
    for i, day in enumerate(pool_days):
        for fname, flag_new in (("stock_zt_pool_zbgc_em", "炸板"), ("stock_zt_pool_strong_em", "强势股池"),
                                ("stock_zt_pool_em", None)):
            if fname == "stock_zt_pool_em" and i == 0:
                continue  # 最新交易日已涨停的不要
            fn = pick_fn(fname)
            if fn is None:
                continue
            pdf = call(fn, date=day.strftime("%Y%m%d"), n=1)
            if pdf is None or "所属行业" not in pdf.columns:
                continue
            flag = flag_new if i == 0 else "近日"
            for _, r in pdf.iterrows():
                seen += 1
                sec = match_sector(r["所属行业"], hot_names)
                if sec:
                    hit += 1
                    add(r["代码"], r["名称"], sec, flag, r.get("流通市值"))
    print(f"股池行业匹配: {hit}/{seen} (股池所属行业与刚启动板块名称对上的比例)")

    # 去掉最新交易日已涨停的
    zt, _ = fetch_zt_pool(asof)
    if zt is not None:
        for code in zt["代码"].astype(str):
            cand.pop(code.zfill(6), None)

    if not cand:
        return ["", title, f"- 没有候选股(候选来源: {src_txt}、炸板池、强势股池均无结果, 可能被限流)"]
    order = sorted(cand.items(), key=lambda kv: (-len(kv[1]["flags"])))[:MAX_CAND]
    print(f"涨停因子候选: {len(cand)} 只, 取 {len(order)} 只做日线分析")

    def work(item):
        code, c = item
        return code, c, stock_daily(code)

    rows, ok, nzt = [], 0, 0
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for f in [ex.submit(work, it) for it in order]:
            try:
                code, c, h = f.result()
                if h is None:
                    continue
                ok += 1
                sec = c["sector"]
                stage = hot.loc[sec, "周期阶段"] if pd.notna(hot.loc[sec, "周期阶段"]) else ""
                r = limit_factors(h, code, c["flags"], 2 if str(stage).startswith("启动") else 1, c.get("cap"))
                if r is None:
                    nzt += 1
                    continue
                r.update({"代码": code, "名称": c["name"], "板块": sec, "阶段": stage,
                          "板块分": hot.loc[sec, "得分"]})
                rows.append(r)
            except Exception as e:
                warn("factor", f"{type(e).__name__}: {str(e)[:120]}")
    global FACTOR_ROWS
    FACTOR_ROWS = rows
    top = max([r["分"] for r in rows], default=0)
    print(f"涨停因子: 候选{len(order)}只, 日线取到{ok}只 {STK_STATS}, 已涨停剔除{nzt}只, 最高因子分{top}")

    def one(r) -> str:
        mv = f" 市值{r['市值亿']}亿" if r["市值亿"] else ""
        return (
            f"- {r['名称']}({r['代码']}) | {r['板块']}({r['阶段'] or '刚启动'} 得分{r['板块分']}) | "
            f"今日{r['涨幅']:+.1f}% 量比{r['量比']:.1f} 5日{r['5日%']:+.1f}%{mv}"
        )

    os.makedirs(OUT_DIR, exist_ok=True)
    if rows:
        pd.DataFrame([{
            "代码": r["代码"], "名称": r["名称"], "板块": r["板块"], "阶段": r["阶段"], "板块分": r["板块分"],
            "因子分": r["分"], "蓄势分": r["蓄势"], "今日涨幅%": round(r["涨幅"], 2), "量比": round(r["量比"], 2),
            "5日%": round(r["5日%"], 2), "市值亿": r["市值亿"],
            "因子项": "、".join(r["因子"]), "蓄势项": "、".join(r["蓄势项"]),
        } for r in rows]).sort_values(["因子分", "蓄势分"], ascending=False).to_csv(
            f"{OUT_DIR}/factor_candidates_{asof.strftime('%Y%m%d')}.csv", index=False, encoding="utf-8-sig")

    all_by_factor = sorted(rows, key=lambda r: (-r["分"], -r["涨幅"]))
    have = [r for r in all_by_factor if r["分"] >= FACTOR_MIN]
    have_ref = not have
    if have_ref:
        have = all_by_factor[:5]
    rest = sorted([r for r in rows if r["分"] < FACTOR_MIN], key=lambda r: (-r["蓄势"], -r["分"]))
    soon = [r for r in rest if r["蓄势"] >= PRE_MIN]
    soon_ref = not soon
    if soon_ref:
        soon = rest[:5]

    dist = "、".join(f"{k}分{v}只" for k, v in sorted(Counter(r["分"] for r in rows).items(), reverse=True)[:5])
    pdist = "、".join(f"{k}分{v}只" for k, v in sorted(Counter(r["蓄势"] for r in rows).items(), reverse=True)[:4])
    lines = ["", title + f"(候选来源: {src_txt}+近{POOL_DAYS}日股池; 因子分≥{FACTOR_MIN}/12; 刚启动板块{len(hot)}个)",
             f"- 候选{len(order)}只, 日线取到{ok}只(东财{STK_STATS['em']}/腾讯{STK_STATS['tx']}/新浪{STK_STATS['sina']}/失败{STK_STATS['fail']}), "
             f"已涨停剔除{nzt}只",
             f"- 因子分分布: {dist or '无'}"]
    if have_ref and have:
        lines.append(f"- 没有因子分≥{FACTOR_MIN}的股票, 以下是本批得分最高的{len(have)}只, 仅供参考")
    for r in have[:BOARD_TOP]:
        lines.append(one(r).replace(" | ", f" 因子{r['分']} | ", 1) + " | " + "、".join(r["因子"]))
    if not have:
        lines.append("- 没有可分析的股票" + ("" if ok else "(日线一只都没取到, 数据源可能被限流)"))

    lines += ["", f"**【即将具备涨停因子(蓄势中)】**(蓄势分≥{PRE_MIN}/8, 且涨停因子分还不到{FACTOR_MIN})",
              f"- 蓄势分分布: {pdist or '无'}"]
    if soon_ref and soon:
        lines.append(f"- 没有蓄势分≥{PRE_MIN}的股票, 以下是本批蓄势分最高的{len(soon)}只, 仅供参考")
    for r in soon[:BOARD_TOP]:
        lines.append(one(r).replace(" | ", f" 蓄势{r['蓄势']} | ", 1) + " | " + "、".join(r["蓄势项"]))
    if not soon:
        lines.append("- 没有可列出的股票")
    print(f"涨停因子达标 {0 if have_ref else len(have)} 只, 蓄势达标 {0 if soon_ref else len(soon)} 只; 因子分分布 {dist}; 蓄势分分布 {pdist}")
    return lines


def safe_lines(fn, *args):
    """附加板块不能拖垮主推送: 出错只打日志"""
    try:
        return fn(*args)
    except Exception as e:
        print(f"[warn] {fn.__name__} 失败: {type(e).__name__}: {str(e)[:160]}")
        return []


# ------------------------------------------------------------ 多周期低点 ----
def higher_low_state(high, low, bi: int) -> dict:
    """\"底部抬高\"确认。大底在第 bi 根K线(区间最低价)。从大底往后逐根扫描:
    低点后反弹>=REBOUND_MIN%, 之后回踩>=PULLBACK_MIN%, 且回踩低点比大底高>=HL_MIN%(回踩不破前低) -> 确认。
    一旦确认, 之后再创新高不会撤销。没确认时返回当前的反弹/回踩状态。"""
    n = len(low)
    base = float(low[bi])
    peak, pl = float(high[bi]), float("inf")
    got = None
    for i in range(bi + 1, n):
        if high[i] > peak:
            peak, pl = float(high[i]), float("inf")       # 创新高: 重新计回踩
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


def multi_lows(h: pd.DataFrame):
    """各周期K线的最低价(窗口模仿K线软件默认显示范围): 日K近70根、周K近96根、月K近95根、季K近34根、年K近8根。
    h 为日线(含 date/low/close)。数据不足一年返回 None。"""
    d = h.copy()
    d.index = pd.to_datetime(d["date"])
    low = d["low"].astype(float)
    end = d.index[-1]
    if (end - d.index[0]).days < 365:
        return None

    def win(days):
        w = low[low.index > end - pd.Timedelta(days=days)]
        return float(w.min()), w.idxmin().date()

    day_low = float(low.iloc[-70:].min())
    week_low, _ = win(96 * 7)
    month_low, _ = win(95 * 30)
    quarter_low, q_date = win(34 * 91)
    year_low, y_date = win(8 * 365)
    last = float(d["close"].iloc[-1])
    yw = low[low.index > end - pd.Timedelta(days=8 * 365)]
    bottom_age = len(d) - 1 - int(d.index.get_indexer([yw.idxmin()])[0])   # 大底距今多少个交易日
    # 近22个月(周K窗口)最低价作为"大底"; 日K与周K最低价相同 = 大底出现在最近70个交易日内
    ww = low[low.index > end - pd.Timedelta(days=96 * 7)]
    w_ts = ww.idxmin()
    wi = int(d.index.get_indexer([w_ts])[0])
    week_age = len(d) - 1 - wi
    same_dw = abs(day_low - week_low) / week_low <= 0.005
    hls = higher_low_state(d["high"].to_numpy(float), low.to_numpy(float), wi)
    same = abs(quarter_low - year_low) / year_low <= 0.005          # 季K最低与年K最低是同一个价
    ladder = week_low >= year_low * 1.15 and day_low >= week_low * 1.05   # 低点逐级抬高
    return {
        "现价": last, "日低": day_low, "周低": week_low, "月低": month_low, "季低": quarter_low, "年低": year_low,
        "年低日": y_date.strftime("%Y-%m-%d"), "低点距今": bottom_age, "季年同底": same, "低点阶梯": ladder,
        "距年低%": (last / year_low - 1) * 100, "距周低%": (last / week_low - 1) * 100,
        "距日低%": (last / day_low - 1) * 100,
        "周低日": w_ts.strftime("%Y-%m-%d"), "周低距今": week_age, "日周同底": same_dw,
        "底部抬高": hls["确认"], "反弹%": hls["反弹%"], "回踩%": hls["回踩%"], "回踩低点高出%": hls["回踩低点高出%"],
    }


def ladder_lines(asof: dt.date):
    """在刚启动板块的候选股里, 找季K/年K最低价相同(同一个大底)、且周/日低点逐级抬高的股票"""
    title = "**【多周期低点: 季/年同底、低点逐级抬高】**"
    rows = sorted(FACTOR_ROWS, key=lambda r: (-r["分"], -r["蓄势"]))[:LADDER_N]
    if not rows:
        return []

    def work(r):
        return r, stock_daily(r["代码"], start=LONG_START, count=False)

    res, nodata = [], 0
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for f in [ex.submit(work, r) for r in rows]:
            try:
                r, h = f.result()
                m = multi_lows(h) if h is not None else None
                if m is None:
                    nodata += 1
                    continue
                res.append((r, m))
            except Exception as e:
                warn("ladder", f"{type(e).__name__}: {str(e)[:120]}")
    if res:
        os.makedirs(OUT_DIR, exist_ok=True)
        pd.DataFrame([{
            "代码": r["代码"], "名称": r["名称"], "板块": r["板块"], "因子分": r["分"], "蓄势分": r["蓄势"],
            **{k: (round(v, 2) if isinstance(v, float) else v) for k, v in m.items()},
        } for r, m in res]).to_csv(f"{OUT_DIR}/multi_lows_{asof.strftime('%Y%m%d')}.csv", index=False, encoding="utf-8-sig")

    def one(r, m) -> str:
        return (
            f"- {r['名称']}({r['代码']}) | {r['板块']} | 现价{m['现价']:.2f} | "
            f"年/季低{m['年低']:.2f}({m['年低日']}) 周低{m['周低']:.2f} 日低{m['日低']:.2f} | "
            f"距年低{m['距年低%']:+.0f}% 距周低{m['距周低%']:+.0f}% 距日低{m['距日低%']:+.0f}% | 因子{r['分']} 蓄势{r['蓄势']}"
        )

    lad = sorted([x for x in res if x[1]["季年同底"] and x[1]["低点阶梯"]], key=lambda x: (-x[0]["分"], -x[0]["蓄势"]))
    near = sorted([x for x in res if x[1]["季年同底"] and x[1]["距年低%"] <= NEAR_PCT], key=lambda x: x[1]["距年低%"])
    diff = sum(1 for x in res if not x[1]["季年同底"])
    lines = ["", title,
             f"- 分析{len(res)}只(取日线失败或上市不足1年{nodata}只); 季/年不同底{diff}只; "
             f"距低点%=现价/该周期最低价-1; 低点阶梯=周低≥年低×1.15且日低≥周低×1.05"]
    lines += [one(r, m) for r, m in lad[:BOARD_TOP]] or ["- 暂无同时满足的股票"]
    lines += ["", f"**【接近季/年共同大底(现价距年低≤{NEAR_PCT:.0f}%)】**"]
    lines += [one(r, m) for r, m in near[:BOARD_TOP]] or ["- 暂无"]
    print(f"多周期低点: 分析{len(res)}只, 低点阶梯{len(lad)}只, 接近大底{len(near)}只, 季/年不同底{diff}只")
    return lines


# ------------------------------------------------------------ 大底 + 启动板块 + 日线买点 ----
def buy_points(h: pd.DataFrame, lim: float):
    """日线买点: 返回 (命中的买点列表, 5日涨幅%, 今日涨幅%); 已涨停/短线过热/数据不足返回 None。
    买点(命中任意一个即可): 放量突破平台、回踩企稳、底部放量阳线、均线金叉、MACD零轴下金叉。"""
    if len(h) < 40:
        return None
    s_ = h["close"].astype(float)
    c = s_.to_numpy()
    hi = h["high"].to_numpy(float)
    lo = h["low"].to_numpy(float)
    v = h["vol"].to_numpy(float)
    chg = float(h["chg"].iloc[-1])
    r5 = (c[-1] / c[-6] - 1) * 100
    if chg >= lim - 0.3 or r5 > 18:
        return None
    ma5, ma10, ma20 = s_.rolling(5).mean(), s_.rolling(10).mean(), s_.rolling(20).mean()
    vr = v[-1] / v[-6:-1].mean() if v[-6:-1].mean() > 0 else 0
    dif = s_.ewm(span=12, adjust=False).mean() - s_.ewm(span=26, adjust=False).mean()
    dea = dif.ewm(span=9, adjust=False).mean()
    tags = []
    if c[-1] > hi[-21:-1].max() and vr >= 1.5:
        tags.append("放量突破平台")
    if (lo[-5:].min() <= ma20.iloc[-1] * 1.01 and c[-1] > ma10.iloc[-1] and chg > 0
            and v[-3:-1].mean() < v[-13:-3].mean()):
        tags.append("回踩企稳")
    if chg >= 3 and vr >= 1.5 and c[-1] >= ma5.iloc[-1]:
        tags.append("底部放量阳线")
    if ma5.iloc[-1] > ma10.iloc[-1] and ma5.iloc[-2] <= ma10.iloc[-2] and c[-1] > ma20.iloc[-1]:
        tags.append("均线金叉")
    if dif.iloc[-1] > dea.iloc[-1] and dif.iloc[-2] <= dea.iloc[-2] and dif.iloc[-1] < 0:
        tags.append("MACD零轴下金叉")
    return (tags, r5, chg) if tags else None


def assign_sector(h: pd.DataFrame):
    """按近100日走势与各行业板块指数的相关性, 把股票归到相关性最高的板块(近似, 成分股接口不可用时的替代)"""
    if IND_RET is None:
        return None, 0.0
    r = h.set_index("date")["close"].astype(float).pct_change().dropna().tail(100)
    j = IND_RET.join(r.rename("__s"), how="inner").dropna(subset=["__s"])
    if len(j) < 60:
        return None, 0.0
    c = j.drop(columns="__s").corrwith(j["__s"]).dropna()
    if c.empty:
        return None, 0.0
    return str(c.idxmax()), float(c.max())


def rank_universe() -> dict:
    """同花顺技术选股榜单(向上突破20/60日线、量价齐升、持续放量)作为补充候选, 返回 {代码: (名称, 榜单)}"""
    specs = [("stock_rank_xstp_ths", {"symbol": "20日均线"}, "向上突破20日线"),
             ("stock_rank_xstp_ths", {"symbol": "60日均线"}, "向上突破60日线"),
             ("stock_rank_ljqs_ths", {}, "量价齐升"),
             ("stock_rank_cxfl_ths", {}, "持续放量")]
    got = {}
    for fname, kw, label in specs:
        fn = pick_fn(fname)
        if fn is None:
            warn("rank:" + fname, f"{fname} 在当前 akshare 版本里找不到")
            continue
        df = call(fn, n=1, **kw)
        if df is None:
            continue
        ccol = next((c for c in ("股票代码", "证券代码", "代码") if c in df.columns), None)
        ncol = next((c for c in ("股票简称", "证券简称", "名称") if c in df.columns), None)
        if ccol is None:
            warn("rank:" + fname, f"列名不认识: {list(df.columns)[:6]}")
            continue
        for _, r in df.iterrows():
            code = str(r[ccol]).zfill(6)
            nm = str(r[ncol]) if ncol else code
            if code.startswith(("8", "4", "9")) or "ST" in nm or "退" in nm:
                continue
            old = got.get(code, (nm, []))
            old[1].append(label)
            got[code] = old
    # 同时出现在多个榜单里的排前面
    return dict(sorted(got.items(), key=lambda kv: -len(kv[1][1])))


def bottom_buy_lines(ind_df: pd.DataFrame, asof: dt.date):
    """现价在季/年最低价附近 + 所属板块刚启动 + 日线出现买点"""
    title = "**【大底附近 + 启动板块 + 日线买点】**"
    hot = just_started(ind_df).sort_values("得分", ascending=False)
    if hot.empty:
        return ["", title, "- 暂无刚启动的板块"]
    hot = hot.set_index("板块")
    hot_names = set(hot.index)

    # 候选: A) 刚启动板块里的因子榜候选(板块已知)  B) 同花顺技术榜(板块靠走势相关性判断)
    univ = {}
    for r in FACTOR_ROWS:
        univ[r["代码"]] = {"name": r["名称"], "sector": r["板块"], "how": "股池/成分股", "lists": []}
    extra = rank_universe()
    for code, (nm, labels) in extra.items():
        if len(univ) >= NEAR_UNIV:
            break
        if code not in univ:
            univ[code] = {"name": nm, "sector": None, "how": "", "lists": labels}
        else:
            univ[code]["lists"] = labels
    if not univ:
        return ["", title, "- 没有候选股(股池和技术榜都没取到, 可能被限流)"]

    # 第一步: 短日线 -> 日线买点 + 板块归属
    def stage1(item):
        code, u = item
        h = stock_daily(code, count=False)
        if h is None:
            return code, u, None, None
        bp = buy_points(h, limit_ratio(code))
        if bp is None:
            return code, u, None, None
        sec, corr = u["sector"], None
        if sec is None:
            sec, corr = assign_sector(h)
            if sec is None or corr < CORR_MIN:
                return code, u, bp, None
            u = {**u, "sector": sec, "how": f"走势相关{corr:.2f}"}
        if sec not in hot_names:
            return code, u, bp, None
        return code, u, bp, sec

    stage = []
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for f in [ex.submit(stage1, it) for it in list(univ.items())]:
            try:
                code, u, bp, sec = f.result()
                if bp is not None and sec is not None:
                    stage.append((code, u, bp))
            except Exception as e:
                warn("bottom1", f"{type(e).__name__}: {str(e)[:120]}")
    print(f"大底+买点: 候选{len(univ)}只, 刚启动板块内且有日线买点{len(stage)}只")

    # 第二步: 长日线 -> 季/年最低价, 现价距低点
    def stage2(item):
        code, u, bp = item
        h = stock_daily(code, start=LONG_START, count=False)
        return code, u, bp, (multi_lows(h) if h is not None else None)

    final, nolong = [], 0
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for f in [ex.submit(stage2, it) for it in stage[:max(LADDER_N, 60)]]:
            try:
                code, u, bp, m = f.result()
                if m is None:
                    nolong += 1
                    continue
                final.append((code, u, bp, m))
            except Exception as e:
                warn("bottom2", f"{type(e).__name__}: {str(e)[:120]}")

    close_to_bottom = [x for x in final if x[3]["日周同底"] and x[3]["距周低%"] <= NEAR_PCT]

    def confirmed(m):
        return m["底部抬高"] or (BOTTOM_MIN_DAYS > 0 and m["周低距今"] >= BOTTOM_MIN_DAYS)

    fresh = [x for x in close_to_bottom if not confirmed(x[3])]     # 刚创新低后反弹、还没回踩确认的
    near = sorted([x for x in close_to_bottom if confirmed(x[3])],
                  key=lambda x: (-len(x[2][0]), x[3]["距周低%"]))
    if final:
        os.makedirs(OUT_DIR, exist_ok=True)
        pd.DataFrame([{
            "代码": code, "名称": u["name"], "板块": u["sector"], "归属方式": u["how"],
            "买点": "、".join(bp[0]), "5日%": round(bp[1], 2), "今日%": round(bp[2], 2),
            **{k: (round(v, 2) if isinstance(v, float) else v) for k, v in m.items()},
        } for code, u, bp, m in final]).to_csv(
            f"{OUT_DIR}/bottom_buy_{asof.strftime('%Y%m%d')}.csv", index=False, encoding="utf-8-sig")

    lines = ["", title + f"(现价距近22个月最低价≤{NEAR_PCT:.0f}%、日/周K同底、底部已抬高; 刚启动板块{len(hot)}个)",
             f"- 候选{len(univ)}只 -> 刚启动板块内且日线有买点{len(stage)}只 -> 取到长日线{len(final)}只"
             f"(失败或上市不足1年{nolong}只) -> 日/周K同底且距低点≤{NEAR_PCT:.0f}%{len(close_to_bottom)}只 "
             f"-> 底部已抬高{len(near)}只",
             f"- 底部抬高=大底后反弹≥{REBOUND_MIN:.0f}%、再回踩≥{PULLBACK_MIN:.0f}%、回踩低点高出大底≥{HL_MIN:.0f}%(回踩不破前低); "
             "买点: 放量突破平台/回踩企稳/底部放量阳线/均线金叉/MACD零轴下金叉; 板块归属: 股池或走势相关性(近似)"]
    for code, u, bp, m in near[:BOARD_TOP]:
        st = hot.loc[u["sector"], "周期阶段"] if u["sector"] in hot.index else ""
        hlv = m["回踩低点高出%"]
        hl_txt = f"{hlv:+.0f}%" if hlv is not None else "-"
        lines.append(
            f"- {u['name']}({code}) | {u['sector']}({st or '刚启动'} 得分{hot.loc[u['sector'], '得分']}; {u['how']}) | "
            f"现价{m['现价']:.2f} 大底{m['周低']:.2f}({m['周低日']}, 距今{m['周低距今']}个交易日) 距大底{m['距周低%']:+.0f}% | "
            f"底部抬高: 反弹{m['反弹%']:+.0f}% 回踩-{m['回踩%']:.0f}% 回踩低点高出大底{hl_txt} | "
            f"买点: {'、'.join(bp[0])} | 5日{bp[1]:+.1f}% 今日{bp[2]:+.1f}%"
        )
    if not near:
        lines.append("- 暂无同时满足的股票")
    if fresh:
        lines.append("- 已排除(底部还没抬高, 即刚创新低后反弹、尚无回踩确认): "
                     + "、".join(f"{u['name']}(大底距今{m['周低距今']}日 反弹{m['反弹%']:+.0f}%)" for _, u, _, m in fresh[:6]))
    print(f"大底+买点: 日/周同底且距低点<={NEAR_PCT:.0f}% {len(close_to_bottom)} 只, 底部已抬高 {len(near)} 只, 未抬高已排除 {len(fresh)} 只")
    return lines


# ------------------------------------------------------------ 主流程 ----
def fmt_row(i, r) -> str:
    chg = "" if pd.isna(r["变化"]) else f"({'↑' if r['变化'] > 0 else '↓' if r['变化'] < 0 else '→'}{r['变化']:+.1f})"
    vr = "" if pd.isna(r["量比"]) else f" 量比{r['量比']}"
    sig = f" {r['信号']}" if r["信号"] else ""
    stg = f"[{r['周期阶段']}]" if pd.notna(r["周期阶段"]) else ""
    return f"{i}. {r['板块']}{stg} **{r['得分']}**{chg} 5日{r['5日%']:+.1f}% 20日{r['20日%']:+.1f}%{vr}{sig}"


def cycle_line(r) -> str:
    if pd.isna(r["周期阶段"]):
        return f"- {r['板块']}: 周期数据不足(需要约一年以上历史、且至少2轮涨跌波段)"
    return (
        f"- {r['板块']} [{r['周期阶段']} 进度{int(r['周期进度%'])}%] "
        f"本轮已{'涨' if r['本轮幅度%'] >= 0 else '跌'}{r['本轮天数']}天({r['本轮幅度%']:+.1f}%)｜"
        f"历史均涨{r['均涨天数']}天({r['均涨幅%']:+.1f}%)、均回落{r['均跌天数']}天({r['均跌幅%']:+.1f}%)｜"
        f"完整周期约{r['周期均长天']}天(共{r['波段数']}段)"
    )


def main():
    global IND_RET
    if not FORCE and not is_trade_day(TODAY):
        print(f"{TODAY} 非交易日, 跳过")
        return

    src, ind_names = choose_source()
    if src is None:
        msg = "所有数据源都不可用(可能被限流), 今日未能计算板块分数。可稍后手动重新运行。"
        print(msg)
        push(f"{TODAY} 板块信号: 数据获取失败", msg)
        sys.exit(1)

    mkt = fetch_market()
    if mkt is None:
        print("[warn] 沪深300 数据获取失败, 将不计入相对大盘的条件")

    ind_data = fetch_all(src, "行业", ind_names)
    print(f"行业板块取到数据: {len(ind_data)} / {len(ind_names)}")
    if len(ind_data) < 10:
        msg = f"行业板块数据只取到 {len(ind_data)} 个, 结果不可信, 已停止。可稍后重试。"
        print(msg)
        push(f"{TODAY} 板块信号: 数据不足", msg)
        sys.exit(1)

    asof0 = pd.Series([d["date"].iloc[-1] for d in ind_data.values()]).mode().iloc[0]
    n0 = len(ind_data)
    ind_data = align_asof(ind_data, asof0)
    print(f"统一数据日期 {asof0}: 行业板块保留 {len(ind_data)}/{n0}")

    rows = []
    for n, d in ind_data.items():
        r = score_sector("行业", n, d, mkt)
        if r:
            rows.append(r)

    if INCLUDE_CONCEPT:
        cnames = list_names(src, "概念")[:MAX_CONCEPT]
        cdata = fetch_all(src, "概念", cnames)
        c0 = len(cdata)
        cdata = align_asof(cdata, asof0)
        print(f"概念板块统一到 {asof0}: 保留 {len(cdata)}/{c0}")
        print(f"概念板块取到数据: {len(cdata)} / {len(cnames)}")
        for n, d in cdata.items():
            r = score_sector("概念", n, d, mkt)
            if r:
                rows.append(r)

    IND_RET = pd.DataFrame({n: d.set_index("date")["close"].astype(float).pct_change() for n, d in ind_data.items()})
    res = pd.DataFrame(rows)
    if res.empty:
        msg = "没有任何板块算出分数。"
        print(msg)
        push(f"{TODAY} 板块信号: 无结果", msg)
        sys.exit(1)
    res = res.sort_values(["得分", "20日%"], ascending=False).reset_index(drop=True)

    os.makedirs(OUT_DIR, exist_ok=True)
    asof = res["数据日期"].mode().iloc[0]
    res.to_csv(f"{OUT_DIR}/sector_scores_{asof.strftime('%Y%m%d')}.csv", index=False, encoding="utf-8-sig")

    env, env_txt = market_env(mkt, ind_data)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(f"\n数据截至 {asof}  大盘环境: {env} ({env_txt})")
    print(res.head(TOP_N).to_string(index=False))

    ind_df = res[res["类型"] == "行业"].reset_index(drop=True)
    lines = [
        f"**数据截至** {asof} | 数据源: {SRC_NAME.get(src, src)} | 行业板块 {len(ind_df)} 个",
        f"**大盘环境**: {env}（{env_txt}）",
        "",
        f"**【行业板块 得分TOP{TOP_N}】**",
    ]
    lines += [fmt_row(i + 1, r) for i, r in ind_df.head(TOP_N).iterrows()]

    if ind_df["周期阶段"].notna().any():
        lines += ["", f"**【得分前8板块的周期位置】**(反转幅度{CYCLE_TH:.0%}划分一轮涨跌)"]
        lines += [cycle_line(r) for _, r in ind_df.head(8).iterrows()]
        st = ind_df[ind_df["周期阶段"].fillna("").str.startswith("启动")].head(8)
        if not st.empty:
            lines += ["", "**【处于启动期的板块(得分排序)】**"]
            lines += [f"- {r['板块']} 得分{r['得分']} 本轮仅{r['本轮天数']}天({r['本轮幅度%']:+.1f}%)，历史均涨{r['均涨天数']}天({r['均涨幅%']:+.1f}%)" for _, r in st.iterrows()]

    rot = rotation_timeline(ind_df)
    if not rot.empty:
        lines += ["", f"**【轮动先后: 本轮启动时间线】**(自低点起涨、{ROT_DAYS}个交易日内启动, 按启动日期先后)"]
        for i, (_, r) in enumerate(rot.iterrows(), 1):
            lines.append(
                f"{i}. {r['本轮起点']} {r['板块']} 已涨{int(r['本轮天数'])}天({r['本轮幅度%']:+.1f}%) "
                f"{r['周期阶段']} 得分{r['得分']}"
            )
        print("\n轮动时间线:")
        print(rot[["本轮起点", "板块", "本轮天数", "本轮幅度%", "周期阶段", "得分"]].to_string(index=False))

    lines += safe_lines(board_lines, ind_df, asof)
    lines += safe_lines(factor_lines, ind_df, asof)
    lines += safe_lines(bottom_buy_lines, ind_df, asof)
    if LADDER_ON:
        lines += safe_lines(ladder_lines, asof)

    wk = weekly_returns(ind_data)
    if wk is None:
        print("[warn] 周收益样本不足(需要约2年历史), 跳过领先/跟随分析")
    elif WATCH:
        for tgt in [n for n in wk.columns if any(w in n for w in WATCH)][:2]:
            leaders, followers = lead_lag(wk, tgt)
            lines += ["", f"**【历史上倾向领先「{tgt}」的板块】**(周收益滞后相关, 样本{len(wk)}周, 仅统计相关、不代表因果)"]
            lines += [f"- {a} 领先约{k}周 相关{c:.2f}" for a, k, c in leaders[:5]] or ["- 无达到阈值的板块"]
            if followers:
                lines += ["", f"**【倾向跟随「{tgt}」的板块】**"]
                lines += [f"- {a} 滞后约{k}周 相关{c:.2f}" for a, k, c in followers[:3]]
            print(f"\n{tgt} 领先板块:", leaders[:5], " 跟随板块:", followers[:3])

    up = ind_df.dropna(subset=["变化"]).sort_values("变化", ascending=False).head(5)
    if not up.empty:
        lines += ["", "**【较前一日升分最多】**"]
        lines += [f"- {r['板块']} {r['得分']}（{r['变化']:+.1f}）" for _, r in up.iterrows()]

    if INCLUDE_CONCEPT:
        con_df = res[res["类型"] == "概念"].reset_index(drop=True)
        if not con_df.empty:
            lines += ["", "**【概念板块 得分TOP10】**"]
            lines += [fmt_row(i + 1, r) for i, r in con_df.head(10).iterrows()]

    if WATCH:
        mask = res["板块"].apply(lambda s: any(w in s for w in WATCH))
        w = res[mask]
        if not w.empty:
            lines += ["", f"**【关注板块: {'/'.join(WATCH)}】**"]
            for _, r in w.iterrows():
                rank = int(res.index[(res["板块"] == r["板块"]) & (res["类型"] == r["类型"])][0]) + 1
                lines.append(f"- [{r['类型']}] " + fmt_row(rank, r))
                lines.append("  " + cycle_line(r))

    lines += ["", "说明: 满分100, 由趋势/动量/量能/位置共13项条件汇总, 缺数据的项目不计分。仅为技术面信号, 非投资建议。"]
    top = ind_df.iloc[0]
    push(f"{asof} 板块信号 环境{env} 最强:{top['板块']}{top['得分']}", "\n\n".join(lines))


if __name__ == "__main__":
    main()
