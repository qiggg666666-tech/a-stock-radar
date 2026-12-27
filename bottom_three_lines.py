#!/usr/bin/env python3
"""大底 + 二次支撑 + 三线 + MA89 选股（形态筛选，不代表会涨）

python bottom_three_lines.py --codes 002583,300340    # 诊断指定个股
python bottom_three_lines.py --prepare                # 生成 codes.json
python bottom_three_lines.py --shard 0/12             # 扫描一片 -> part_0.json
python bottom_three_lines.py --merge 12               # 合并 -> report.txt, picks.csv
依赖: pip install "akshare>=1.20.65" pandas
"""
import argparse
import datetime as dt
import glob
import json
import re
import time
import urllib.request
import warnings

import akshare as ak
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)

WINDOW_DAYS = 672      # 大底窗口，约22个月
NEAR_BOTTOM = 30.0     # 现价距大底上限%
NEAR_SUPPORT = 10.0    # 现价距二次支撑上限%
REBOUND, PULLBACK, HIGHER = 8.0, 2.0, 3.0
MIN_AMOUNT = 1e8


def load(code):
    symbol = ("sh" if code.startswith("6") else "sz") + code
    for attempt in range(3):
        try:
            df = ak.stock_zh_a_hist_sina(
                symbol=symbol, period="daily", start_date="20190101",
                end_date=dt.date.today().strftime("%Y%m%d"), adjust="qfq")
            df.index = pd.to_datetime(df["date"])
            return df.sort_index().dropna(subset=["close", "low", "high"])
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))


def second_support(high, low, close):
    """从大底(位置0)之后，找最近一个抬高且之后没被跌破的回踩低点。返回 (价格, 位置) 或 None"""
    base = low[0]
    peak, pl, pi = high[0], None, 0
    found = []

    def qualified():
        return (pl is not None and (peak / base - 1) * 100 >= REBOUND
                and (1 - pl / peak) * 100 >= PULLBACK
                and (pl / base - 1) * 100 >= HIGHER)

    for i in range(1, len(low)):
        if high[i] > peak:          # 创新高：上一段回踩结束
            if qualified():
                found.append((pl, pi))
            peak, pl = high[i], None
        elif pl is None or low[i] < pl:
            pl, pi = low[i], i
    if qualified() and close[-1] >= pl * 1.02:   # 当前回踩须已回升2%
        found.append((pl, pi))
    for price, i in reversed(found):
        if min(low[i + 1:], default=price) >= price:
            return price, i
    return None


def three(c):
    m = c.rolling(13).mean()
    up, mid = m.iloc[-2], m.iloc[-1]
    return up, mid, 2 * mid - up


def biweekly(c):
    """周线每两周合成一根，以最新一周为终点"""
    w = c.resample("W-FRI").last().dropna()
    group = (len(w) - 1 - pd.RangeIndex(len(w))) // 2
    return w.groupby(group.values).last().sort_index(ascending=False)


def evaluate(code, df, market_date=None):
    """返回指标字典；数据不足或停牌返回 None"""
    if len(df) < 250 or (market_date is not None and df.index[-1] != market_date):
        return None
    c = df["close"].astype(float)
    close = c.iloc[-1]
    win = df[df.index > df.index[-1] - pd.Timedelta(days=WINDOW_DAYS)]
    pos = int(win["low"].to_numpy().argmin())
    after = win.iloc[pos:]
    bottom = float(after["low"].iloc[0])
    sup = second_support(after["high"].to_numpy(float), after["low"].to_numpy(float),
                         after["close"].to_numpy(float))
    up, mid, low = three(c)
    bi = biweekly(c)
    bi_up, bi_mid, bi_low = three(bi)
    ma89 = bi.rolling(89).mean().iloc[-1]
    amount = float(df["amount"].iloc[-1]) if "amount" in df else 0.0
    bi_top = max(bi_up, bi_mid, bi_low)

    checks = {
        f"距大底≤{NEAR_BOTTOM:.0f}%": close / bottom - 1 <= NEAR_BOTTOM / 100,
        "有未跌破的二次支撑": sup is not None,
        f"距二次支撑≤{NEAR_SUPPORT:.0f}%": sup is not None and close / sup[0] - 1 <= NEAR_SUPPORT / 100,
        "站上日三线": close > max(up, mid, low),
        "日主线向上": mid >= up,
        "当天收涨": close > c.iloc[-2],
        "双周乖离≤10%": pd.isna(bi_top) or close <= bi_top * 1.10,
        "成交额≥1亿": amount >= MIN_AMOUNT,
    }
    failed = [k for k, v in checks.items() if not v]
    if pd.isna(ma89):
        level, note = "B", "MA89历史不足"
    elif close >= ma89:
        level, note = "A", f"MA89支撑 {ma89:.2f}"
    else:
        level, note = "B", f"MA89压力 {ma89:.2f}(+{(ma89 / close - 1) * 100:.0f}%)"
    return {
        "代码": code, "名称": "", "级别": level, "收盘": round(float(close), 2),
        "大底": round(bottom, 2), "大底日": str(after.index[0].date()),
        "二次支撑": None if sup is None else round(float(sup[0]), 2),
        "支撑日": "" if sup is None else str(after.index[sup[1]].date()),
        "距支撑%": None if sup is None else round(float(close / sup[0] - 1) * 100, 1),
        "日主线": round(float(mid), 2), "MA89说明": note,
        "通过": not failed, "未过": "、".join(failed),
    }


def fetch_names(codes):
    found = {}
    for i in range(0, len(codes), 80):
        query = ",".join(("sh" if c.startswith("6") else "sz") + c for c in codes[i:i + 80])
        req = urllib.request.Request("https://hq.sinajs.cn/list=" + query,
                                     headers={"Referer": "https://finance.sina.com.cn"})
        try:
            text = urllib.request.urlopen(req, timeout=20).read().decode("gbk", "replace")
            found.update(re.findall(r'hq_str_[a-z]{2}(\d{6})="([^",]+),', text))
        except Exception as e:
            print(f"::warning::名称查询失败: {e}")
    return found


def market_date():
    idx = ak.index_zh_daily_sina(symbol="sh000001")
    return pd.to_datetime(idx["date"]).max()


def prepare():
    try:
        info = ak.stock_info_a_code_name()
        codes = sorted(str(c).zfill(6) for c in info["code"])
        codes = [c for c in codes if c.startswith(("60", "00", "30", "68"))]
    except Exception as e:
        print(f"::warning::清单获取失败，改用代码段: {e}")
        ranges = [(1, 3100), (300001, 302000), (600000, 606000), (688001, 688900)]
        codes = [f"{n:06d}" for a, b in ranges for n in range(a, b)]
    with open("codes.json", "w") as f:
        json.dump(codes, f)
    print(f"待扫描 {len(codes)} 个代码")


def run_shard(spec):
    i, n = map(int, spec.split("/"))
    with open("codes.json") as f:
        codes = json.load(f)[i::n]
    date, deadline = market_date(), time.time() + 85 * 60
    rows, ok, failed, stopped = [], 0, 0, False
    for k, code in enumerate(codes, 1):
        if time.time() > deadline:
            stopped = True
            break
        try:
            r = evaluate(code, load(code), date)
            ok += 1
            if r and r["通过"]:
                rows.append(r)
        except Exception:
            failed += 1
        if k % 100 == 0:
            print(f"进度 {k}/{len(codes)} 成功{ok} 入选{len(rows)}", flush=True)
        time.sleep(0.3)
    with open(f"part_{i}.json", "w", encoding="utf-8") as f:
        json.dump({"date": str(date.date()), "ok": ok, "failed": failed,
                   "stopped": stopped, "rows": rows}, f, ensure_ascii=False)


def line(r):
    return (f"{r['级别']} {r['代码']} {r['名称']} 收{r['收盘']}\n"
            f"  大底{r['大底']}({r['大底日']}) 二撑{r['二次支撑']}({r['支撑日']}, -{r['距支撑%']}%)\n"
            f"  日主线{r['日主线']} {r['MA89说明']}")


def write_report(text):
    print(text)
    with open("report.txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")


def merge(n):
    parts = []
    for path in glob.glob("part_*.json"):
        with open(path, encoding="utf-8") as f:
            parts.append(json.load(f))
    if not sum(p["ok"] for p in parts):
        raise SystemExit("没有任何查询结果")
    rows = [r for p in parts for r in p["rows"]]
    names = fetch_names([r["代码"] for r in rows])
    for r in rows:
        r["名称"] = names.get(r["代码"], "")
    rows = [r for r in rows if "ST" not in r["名称"] and "退" not in r["名称"]]
    rows.sort(key=lambda r: (r["级别"], r["距支撑%"]))
    bad = len(parts) < n or any(p["stopped"] for p in parts)
    head = [f"【{max(p['date'] for p in parts)}】大底二撑选股{'(不完整)' if bad else ''}",
            f"分片{len(parts)}/{n}，入选{len(rows)}（A=站上MA89，B=MA89下方或不足）",
            f"名称未核对{sum(not r['名称'] for r in rows)}只"]
    write_report("\n".join(head + [line(r) for r in rows[:30]]))
    pd.DataFrame(rows).to_csv("picks.csv", index=False, encoding="utf-8-sig")


def diagnose(codes):
    names = fetch_names(codes)
    out = ["个股诊断"]
    for code in codes:
        try:
            r = evaluate(code, load(code))
        except Exception as e:
            out.append(f"{code} 查询失败: {e}")
            continue
        if r is None:
            out.append(f"{code} 历史数据不足")
            continue
        r["名称"] = names.get(code, "")
        out += [line(r), "  通过" if r["通过"] else f"  未过: {r['未过']}"]
    write_report("\n".join(out))


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--codes")
    g.add_argument("--prepare", action="store_true")
    g.add_argument("--shard")
    g.add_argument("--merge", type=int)
    a = p.parse_args()
    if a.codes:
        diagnose([c.strip() for c in a.codes.split(",") if c.strip()])
    elif a.prepare:
        prepare()
    elif a.shard:
        run_shard(a.shard)
    else:
        merge(a.merge)


if __name__ == "__main__":
    main()
