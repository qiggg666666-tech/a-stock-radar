#!/usr/bin/env python3
"""三线法选股（SMA13 主线 / 昨日主线 / 2倍主线-昨日主线）
python stock_three_lines.py --codes 003043,002583   # 诊断指定个股
python stock_three_lines.py                         # 全市场扫描
依赖: pip install baostock pandas
"""
import argparse
import datetime as dt
import socket
from concurrent.futures import ProcessPoolExecutor

import baostock as bs
import pandas as pd

N = 13
FIELDS = "date,close,volume,amount,tradestatus,isST"


def login():
    socket.setdefaulttimeout(30)
    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"baostock 登录失败: {lg.error_msg}")


def rows(rs):
    if rs.error_code != "0":
        raise RuntimeError(rs.error_msg)
    out = []
    while rs.next():
        out.append(rs.get_row_data())
    return pd.DataFrame(out, columns=rs.fields)


def history(code):
    start = (dt.date.today() - dt.timedelta(days=200)).isoformat()
    for attempt in range(2):
        try:
            df = rows(bs.query_history_k_data_plus(
                code, FIELDS if code != "sh.000001" else "date,close",
                start_date=start, frequency="d", adjustflag="2"))
            if df.empty:
                return df
            for col in ("close", "volume", "amount"):
                if col in df:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            return df
        except Exception:
            if attempt:
                raise
            bs.logout()
            login()


def three_lines(close):
    mid = close.rolling(N).mean()
    d = pd.DataFrame({"c": close, "mid": mid, "upper": mid.shift(1)})
    d["lower"] = 2 * d["mid"] - d["upper"]
    d["top"] = d[["upper", "mid", "lower"]].max(axis=1)
    d["falling"] = d["mid"] < d["upper"]
    return d


def evaluate(code, name, market_date, args):
    df = history(code)
    if len(df) < 70 or df["date"].iloc[-1] != market_date:
        return None  # 次新或停牌
    df = df[df["tradestatus"] == "1"].reset_index(drop=True)
    d = three_lines(df["close"])
    last, prev = d.iloc[-1], d.iloc[-2]
    weekly = df.set_index(pd.to_datetime(df["date"]))["close"].resample("W-FRI").last().dropna()
    wma10 = weekly.tail(10).mean()
    vol_ratio = df["volume"].iloc[-1] / df["volume"].iloc[-6:-1].mean()
    above = last["c"] > last["top"]
    cross = above and prev["c"] <= prev["top"]
    turn = (not last["falling"]) and bool(d["falling"].iloc[-4:-1].any())
    bias = (last["c"] / last["mid"] - 1) * 100
    checks = {
        "站上三线": above,
        "主线向上": not last["falling"],
        "当天收涨": last["c"] > prev["c"],
        "刚突破或刚拐头": cross or turn,
        f"乖离≤{args.max_bias}%": bias <= args.max_bias,
        "在周MA10上": last["c"] > wma10,
        f"量比≥{args.min_vol}": vol_ratio >= args.min_vol,
        "成交额≥1亿": df["amount"].iloc[-1] >= 1e8,
        "非ST": df["isST"].iloc[-1] != "1",
    }
    return {
        "代码": code[3:], "名称": name, "收盘": round(last["c"], 2),
        "涨幅%": round((last["c"] / prev["c"] - 1) * 100, 2),
        "主线": round(last["mid"], 2), "上线": round(last["upper"], 2),
        "下线": round(last["lower"], 2), "方向": "向下" if last["falling"] else "向上",
        "乖离%": round(bias, 1), "量比": round(vol_ratio, 2),
        "周MA10": round(wma10, 2),
        "通过": all(checks.values()),
        "未过": "、".join(k for k, v in checks.items() if not v) or "无",
    }


def work(task):
    code, name, market_date, args = task
    try:
        return evaluate(code, name, market_date, args), None
    except Exception as e:
        return None, f"{code}: {e}"


def line(r):
    return (f"{r['代码']} {r['名称']} 收{r['收盘']}({r['涨幅%']:+}%) "
            f"主线{r['主线']}{r['方向']} 乖离{r['乖离%']}% 量比{r['量比']}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--codes", default="", help="逗号分隔，留空扫全市场")
    p.add_argument("--max-bias", type=float, default=8.0)
    p.add_argument("--min-vol", type=float, default=1.2)
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()

    login()
    idx = history("sh.000001")
    market_date = idx["date"].iloc[-1]
    m = three_lines(idx["close"]).iloc[-1]
    weak = m["falling"] and m["c"] <= m["top"]
    market = (f"上证 {m['c']:.2f} 主线{'向下' if m['falling'] else '向上'}，"
              f"{'弱势：信号降低仓位或只观察' if weak else '环境尚可'}")

    basic = rows(bs.query_stock_basic())
    basic = basic[(basic["type"] == "1") & (basic["status"] == "1")]
    names = dict(zip(basic["code"], basic["code_name"]))
    bs.logout()

    wanted = [c.strip() for c in args.codes.split(",") if c.strip()]
    if wanted:
        codes = [("sh." if c.startswith("6") else "sz.") + c for c in wanted]
    else:
        codes = [c for c in names
                 if c.startswith(("sh.60", "sh.68", "sz.00", "sz.30"))]
    tasks = [(c, names.get(c, ""), market_date, args) for c in codes]

    results, errors = [], []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=login) as ex:
        for i, (r, err) in enumerate(ex.map(work, tasks, chunksize=10), 1):
            if r:
                results.append(r)
            if err:
                errors.append(err)
            if i % 500 == 0:
                print(f"进度 {i}/{len(tasks)}", flush=True)

    out = [f"【{market_date}】三线选股", market]
    if wanted:
        for r in results:
            out += [line(r),
                    f"  上{r['上线']} 中{r['主线']} 下{r['下线']} 周MA10 {r['周MA10']}",
                    f"  {'通过' if r['通过'] else '未过: ' + r['未过']}"]
        if len(results) < len(codes):
            out.append(f"{len(codes) - len(results)} 只无数据/停牌/次新/查询失败")
    else:
        passed = sorted((r for r in results if r["通过"]), key=lambda r: -r["量比"])
        out.append(f"扫描 {len(results)} 只，通过 {len(passed)} 只（按量比从大到小）")
        out += [line(r) for r in passed[:args.top]]
        pd.DataFrame(passed).to_csv("three_lines_picks.csv", index=False,
                                    encoding="utf-8-sig")
    if errors:
        out.append(f"查询失败 {len(errors)} 只，例: {errors[0]}")
    text = "\n".join(out)
    print(text)
    with open("picks_report.txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")
    if errors and len(errors) > len(tasks) * 0.05:
        raise SystemExit("失败比例超过5%，结果不完整")


if __name__ == "__main__":
    main()
