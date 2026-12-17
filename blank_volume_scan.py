# -*- coding: utf-8 -*-
"""
五日图“量能空白”扫描
  潜伏: 最近4个交易日缩量+横盘 (还没启动)
  启动: 前3日缩量+横盘, 最新一日放量涨停 (首板)
依赖: pip install pandas requests
用法:
  python blank_volume_scan.py                               # 全市场
  python blank_volume_scan.py --date 2026-12-16             # 回看某天收盘时的结果
  python blank_volume_scan.py --date 2026-12-16 300608 000546   # 只查指定股票并打印指标
"""
import argparse
import glob
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

# ===== 可调参数 =====
BASE_DAYS = 20       # 基准: 缩量窗口之前的20日均量
QUIET_RATIO = 0.8    # 窗口均量 / 基准均量 上限 (越小空白越多)
SPIKE_RATIO = 1.2    # 窗口内单日最大量 / 基准均量 上限
MAX_RANGE = 6.0      # 窗口内收盘价最大波动 %
START_QUIET = 0.95   # “启动”单独放宽: 窗口均量 / 基准均量 上限
START_SPIKE = 1.5    # “启动”单独放宽: 窗口单日最大量 / 基准均量 上限
BREAK_VOL = 1.5      # 启动日量 / 前3日均量 下限
WORKERS = 8
# ====================

URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
BJ_TZ = timezone(timedelta(hours=8))


def symbol(code):
    return ("sh" if code.startswith("6") else "sz") + code


def fetch(sym, end):
    """腾讯日线: [日期, 开, 收, 高, 低, 量]"""
    for i in range(3):
        try:
            r = requests.get(URL, params={"param": f"{sym},day,,{end},60,qfq"}, timeout=10)
            d = r.json()["data"][sym]
            rows = d.get("qfqday") or d.get("day") or []
            return [(x[0], float(x[2]), float(x[5])) for x in rows if x[0] <= end]
        except Exception:
            time.sleep(1 + i)
    return None


def quiet_stats(rows, days, max_ratio=QUIET_RATIO, max_spike=SPIKE_RATIO):
    """rows 的最后 days 天是否缩量横盘"""
    win, base = rows[-days:], rows[-days - BASE_DAYS:-days]
    base_vol = sum(x[2] for x in base) / len(base)
    if base_vol <= 0:
        return None
    vols = [x[2] for x in win]
    closes = [x[1] for x in win]
    mean = sum(vols) / days
    ratio = mean / base_vol
    spike = max(vols) / base_vol
    rng = (max(closes) / min(closes) - 1) * 100
    ok = ratio <= max_ratio and spike <= max_spike and rng <= MAX_RANGE
    return {"ok": ok, "mean": mean, "缩量比": round(ratio, 2),
            "最大量比": round(spike, 2), "横盘波动%": round(rng, 2)}


def check(code, name, end, last_day, debug=False):
    rows = fetch(symbol(code), end)
    if rows is None:
        return "FAIL"
    if len(rows) < BASE_DAYS + 5 or rows[-1][0] != last_day:  # 次新或停牌
        return None

    pct = (rows[-1][1] / rows[-2][1] - 1) * 100
    limit = 20 if code.startswith(("30", "68")) else 10
    base_info = {"代码": code, "名称": name, "日期": last_day, "涨幅%": round(pct, 2)}
    out = []

    q4 = quiet_stats(rows, 4)
    q3 = quiet_stats(rows[:-1], 3, START_QUIET, START_SPIKE)
    if debug:
        print(code, name, f"最新涨幅 {pct:.2f}%", "\n  潜伏:", q4, "\n  启动:", q3,
              f"\n  启动日放量: {rows[-1][2] / q3['mean']:.2f}" if q3 else "")

    if q4 and q4["ok"] and pct < limit - 0.3:
        out.append({"类型": "潜伏", **base_info, **q4})
    if q3 and q3["ok"] and pct >= limit - 0.3:
        burst = rows[-1][2] / q3["mean"]
        if burst >= BREAK_VOL:
            out.append({"类型": "启动", **base_info, **q3, "放量倍数": round(burst, 2)})
    return out


def quote_names(batch):
    """腾讯实时行情: 批量查代码, 只返回存在的股票"""
    url = "https://qt.gtimg.cn/q=" + ",".join(symbol(c) for c in batch)
    for i in range(4):
        try:
            r = requests.get(url, timeout=15)
            r.raise_for_status()
            r.encoding = "gbk"
            found = re.findall(r'v_s[hz](\d{6})="[^~"]*~([^~"]*)~', r.text)
            return [(c, n) for c, n in found]
        except Exception:
            time.sleep(2 * (i + 1))
    raise SystemExit(f"股票列表获取失败: {batch[0]} 起的一批")


def stock_list():
    """按号段枚举沪深代码, 不依赖 akshare"""
    ranges = [(1, 3999), (300000, 302999), (600000, 601999),
              (603000, 603999), (605000, 605999), (688000, 689999)]
    codes = [f"{n:06d}" for lo, hi in ranges for n in range(lo, hi + 1)]
    stocks = []
    for i in range(0, len(codes), 60):
        stocks += quote_names(codes[i:i + 60])
    stocks = [(c, n) for c, n in stocks if "ST" not in n and "退" not in n]
    print(f"股票列表 {len(stocks)} 只")
    if len(stocks) < 4000:
        raise SystemExit("股票列表数量异常, 停止扫描")
    return stocks


def report(results, last_day):
    if not results:
        print("没有符合条件的股票")
        return
    df = pd.DataFrame(results).drop(columns=["ok", "mean"], errors="ignore")
    df = df.sort_values(["类型", "缩量比"])
    for kind, g in df.groupby("类型"):
        print(f"\n===== {kind}: {len(g)} 只 (显示前30) =====")
        print(g.head(30).dropna(axis=1, how="all").to_string(index=False))
    fn = f"blank_volume_{last_day}.csv"
    df.to_csv(fn, index=False, encoding="utf-8-sig")
    print(f"\n已保存 {fn}")


def merge(folder, shards):
    """合并各分片结果"""
    stats = []
    for f in glob.glob(f"{folder}/**/stat_*.json", recursive=True):
        with open(f, encoding="utf-8") as fh:
            stats.append(json.load(fh))
    if not stats:
        raise SystemExit("没有任何分片完成")
    frames = [pd.read_csv(f, dtype={"代码": str})
              for f in glob.glob(f"{folder}/**/part_*.csv", recursive=True)]
    last_day = max(x["date"] for x in stats)
    print(f"数据截至 {last_day}")
    print(f"扫描 {sum(x['total'] for x in stats)} 只, "
          f"取数失败 {sum(x['failed'] for x in stats)} 只")
    missing = sorted(set(range(shards)) - {x["shard"] for x in stats})
    if missing:
        print(f"警告: 分片失败, 缺少第 {missing} 片, 结果不完整")
    if len({x["date"] for x in stats}) > 1:
        print("警告: 分片数据日期不一致, 合并可能失败, 请重跑")
    results = pd.concat(frames).to_dict("records") if frames else []
    report(results, last_day)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("codes", nargs="*")
    ap.add_argument("--date", help="YYYY-MM-DD")
    ap.add_argument("--shard", help="序号/总数, 如 0/10")
    ap.add_argument("--merge", help="分片结果目录")
    ap.add_argument("--shards", type=int, default=10)
    args = ap.parse_args()

    if args.merge:
        merge(args.merge, args.shards)
        return
    idx, total = map(int, args.shard.split("/")) if args.shard else (0, 1)

    now = datetime.now(BJ_TZ)
    if args.date:
        end = args.date
    else:  # 盘中不把未走完的当日K线算进去
        d = now if (now.hour, now.minute) >= (15, 5) else now - timedelta(days=1)
        end = d.strftime("%Y-%m-%d")

    index = fetch("sh000001", end)
    if not index:
        raise SystemExit("行情接口连接失败")
    last_day = index[-1][0]
    print(f"数据截至 {last_day}")

    stocks = [(c, c) for c in args.codes] if args.codes else stock_list()
    if not args.codes:  # 指定股票时不切分
        stocks = stocks[idx::total]
    results, failed = [], 0
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = [ex.submit(check, c, n, end, last_day, bool(args.codes)) for c, n in stocks]
        for i, f in enumerate(as_completed(futs), 1):
            res = f.result()
            if res == "FAIL":
                failed += 1
            elif res:
                results += res
            if i % 100 == 0:
                print(f"进度 {i}/{len(stocks)}, 失败 {failed}")

    print(f"扫描 {len(stocks)} 只, 取数失败 {failed} 只")
    if failed > len(stocks) * 0.1:
        print("警告: 失败超过10%, 结果不完整, 请调低 WORKERS 重跑")
    if not args.shard:
        report(results, last_day)
        return
    if results:
        pd.DataFrame(results).to_csv(f"part_{idx}.csv", index=False, encoding="utf-8-sig")
    with open(f"stat_{idx}.json", "w", encoding="utf-8") as fh:
        json.dump({"shard": idx, "date": last_day, "total": len(stocks),
                   "failed": failed}, fh)
    print(f"第 {idx} 片完成, 命中 {len(results)} 条")


if __name__ == "__main__":
    main()
