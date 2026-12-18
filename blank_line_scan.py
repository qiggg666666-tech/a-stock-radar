# -*- coding: utf-8 -*-
"""
五日分时“均价线连贯横盘”扫描 (数据: 腾讯五日分时)
对最近3个已收盘交易日量化: 价格带、跳空、均价线跳变、价格贴合均价线程度。
每只股票的指标都会保存(快照), 以后可换阈值回测。

用法:
  python blank_line_scan.py 000881 000796 --skip-last 1            # 校准: 去掉最新一天
  python blank_line_scan.py --shard 0/10                   # 全市场分片
  python blank_line_scan.py --merge parts                  # 合并+筛选+保存快照
"""
import argparse
import glob
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

import blank_volume_scan as s

URL = "https://web.ifzq.gtimg.cn/appstock/app/day/query"
WINDOW = 3
# 阈值按中广核技(12-14至12-16)的实测值定, 只是一个样本, 以后用快照再调
MAX_BAND = 3.0       # 4天内价格离基准价最大偏离 %
MAX_GAP = 1.2        # 隔夜跳空(次日首价 vs 前一日末价) %
MAX_VWAP_JUMP = 1.6  # 各日收盘均价线之间的变化 %
MAX_DRIFT = 1.0      # 横盘不能有方向: 窗口末价 vs 首价的漂移绝对值 ≤1% (向下、向上都排除)
MAX_HUG = 0.5        # 价格与均价线平均偏离 %


def normalize(entries):
    """分时条目 -> [(时间, 价, 累计量(手), 累计额)], 兼容累计/逐分钟两种口径"""
    out = []
    for e in entries:
        try:
            p = e.split() if isinstance(e, str) else list(e)
            if len(p) < 3 or float(p[1]) <= 0 or str(p[0]) > "1500":
                continue  # 15:00 之后的盘后固定价格交易不算进五日分时
            out.append([str(p[0]), float(p[1]), float(p[2]), float(p[3]) if len(p) > 3 else None])
        except (ValueError, TypeError):
            continue  # 个别格式异常的记录直接跳过
    if len(out) > 1 and any(out[i][2] < out[i - 1][2] for i in range(1, len(out))):
        cv = ca = 0.0  # 逐分钟 -> 累计
        for o in out:
            cv += o[2]
            o[2] = cv
            if o[3] is not None:
                ca += o[3]
                o[3] = ca
    return out


ERR = {}


def fetch_days(code):
    sym = s.symbol(code)
    for i in range(3):
        try:
            r = requests.get(URL, params={"code": sym}, timeout=10)
            raw = r.json()["data"][sym]["data"]
            days = []
            for d in raw:
                mins = normalize(d["data"])
                if mins:
                    days.append({"date": str(d["date"]), "prec": d.get("prec"), "mins": mins})
            return sorted(days, key=lambda x: x["date"])
        except Exception as e:
            ERR[code] = f"{type(e).__name__}: {e}"
            time.sleep(1 + i)
    return None


def metrics(days):
    """days: 连续4个交易日"""
    first = days[0]
    ref = float(first["prec"]) if first["prec"] else first["mins"][0][1]
    prices = [m[1] for d in days for m in d["mins"]]
    band = max(abs(p / ref - 1) for p in prices) * 100
    gap = max(abs(days[k]["mins"][0][1] / days[k - 1]["mins"][-1][1] - 1)
              for k in range(1, len(days))) * 100
    vwap_end, hug = [], []
    for d in days:
        last = d["mins"][-1]
        ok = last[3] is not None and last[2] > 0
        vwap_end.append(last[3] / (last[2] * 100) if ok else None)
        for t, p, v, a in d["mins"]:
            if a is not None and v > 0:
                hug.append(abs(p / (a / (v * 100)) - 1) * 100)
    jump = None
    if all(v for v in vwap_end):
        jump = max(abs(vwap_end[k] / vwap_end[k - 1] - 1) for k in range(1, len(days))) * 100
    drift = (days[-1]["mins"][-1][1] / days[0]["mins"][0][1] - 1) * 100
    return {"价格带%": round(band, 2), "漂移%": round(drift, 2), "最大跳空%": round(gap, 2),
            "均价线跳变%": None if jump is None else round(jump, 2),
            "贴合度%": round(sum(hug) / len(hug), 3) if hug else None,
            **{f"量d{k + 1}": int(d["mins"][-1][2]) for k, d in enumerate(days)}}


def check(code, name, skip_last, debug=False, window=WINDOW):
    days = fetch_days(code)
    if days is None:
        if debug:
            print(code, "取数失败:", ERR.get(code))
        return "FAIL"
    if debug:  # 原始情况: 日期 / 分钟数 / 最后一条时间
        print(code, "原始:", [(d["date"], len(d["mins"]), d["mins"][-1][0]) for d in days])
    if days and days[-1]["mins"][-1][0] < "1500":  # 当天还没收盘, 不用
        days = days[:-1]
    if skip_last:
        days = days[:-skip_last]
    if len(days) < window:
        return None
    use = days[-window:]
    if debug:
        print(code, "可用日期:", [d["date"] for d in days], "| 每天分钟数:", [len(d["mins"]) for d in days])
    m = {"代码": code, "名称": name, "日期": use[-1]["date"], **metrics(use)}
    if debug:
        print(m)
    return m


def run(codes, shard, skip_last, window=WINDOW):
    idx, total = map(int, shard.split("/")) if shard else (0, 1)
    stocks = [(c, c) for c in codes] if codes else s.stock_list()[idx::total]
    rows, failed = [], 0
    with ThreadPoolExecutor(s.WORKERS) as ex:
        futs = [ex.submit(check, c, n, skip_last, bool(codes), window) for c, n in stocks]
        for i, f in enumerate(as_completed(futs), 1):
            res = f.result()
            if res == "FAIL":
                failed += 1
            elif res:
                rows.append(res)
            if i % 100 == 0:
                print(f"进度 {i}/{len(stocks)}, 失败 {failed}")
    print(f"扫描 {len(stocks)} 只, 取数失败 {failed} 只, 有效 {len(rows)} 只")
    if codes:
        return
    pd.DataFrame(rows).to_csv(f"part_{idx}.csv", index=False, encoding="utf-8-sig")
    with open(f"stat_{idx}.json", "w") as fh:
        json.dump({"failed": failed, "total": len(stocks)}, fh)


def flag(df):
    return ((df["价格带%"] <= MAX_BAND) & (df["漂移%"].abs() <= MAX_DRIFT) & (df["最大跳空%"] <= MAX_GAP)
            & (df["均价线跳变%"] <= MAX_VWAP_JUMP) & (df["贴合度%"] <= MAX_HUG)).astype(int)


def merge(folder, shards):
    files = glob.glob(f"{folder}/**/part_*.csv", recursive=True)
    stats = [json.load(open(f)) for f in glob.glob(f"{folder}/**/stat_*.json", recursive=True)]
    if not files:
        raise SystemExit("没有可合并的结果")
    df = pd.concat([pd.read_csv(f, dtype={"代码": str}) for f in files])
    day = df["日期"].max()
    df = df[df["日期"] == day].copy()
    df["连贯"] = flag(df)
    print(f"数据截至 {day}, 有效 {len(df)} 只, 取数失败 {sum(x['failed'] for x in stats)} 只")
    if len(files) < shards:
        print(f"警告: 只完成 {len(files)}/{shards} 片, 结果不完整")
    if df["均价线跳变%"].isna().mean() > 0.5:
        print("警告: 多数股票没有成交额字段, 均价线指标无效")
    import os
    os.makedirs("snapshots", exist_ok=True)
    df.to_csv(f"snapshots/line_{day}.csv", index=False, encoding="utf-8-sig")
    hit = df[df["连贯"] == 1].sort_values("价格带%")
    print(f"\n符合连贯横盘 {len(hit)} 只 (显示前30)")
    print(hit.head(30)[["代码", "名称", "价格带%", "漂移%", "最大跳空%", "均价线跳变%", "贴合度%"]]
          .to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("codes", nargs="*")
    ap.add_argument("--shard")
    ap.add_argument("--merge")
    ap.add_argument("--shards", type=int, default=10)
    ap.add_argument("--skip-last", type=int, default=0)
    ap.add_argument("--window", type=int, default=WINDOW)
    a = ap.parse_args()
    if a.merge:
        merge(a.merge, a.shards)
    else:
        run(a.codes, a.shard, a.skip_last, a.window)
