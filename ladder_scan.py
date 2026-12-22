# -*- coding: utf-8 -*-
"""
多周期低点阶梯扫描 (模仿K线软件里 日K/周K/月K/季K/年K 的最低价读数)

中新赛克(12-22)读数: 年K=季K最低 11.76 < 月K 13.77 < 周K 16.50 < 日K 17.75, 现价 22.94
 -> 五个周期的最低价逐级抬高, 每一级都比上一级高出一截 (“五级阶梯”)
亿嘉和读数: 月/季/年K同为 12.86, 周K 18.55, 日K 22.26 (“四级阶梯”)

窗口(与图上显示范围一致): 日K最近70根, 周K最近96根, 月K最近95根, 季K最近40个季度, 年K全部历史
数据: 腾讯日/周/月K线(前复权), 每只股票3次请求; 当日/当周/当月未走完的K线也计入, 与软件一致

用法:
  python ladder_scan.py 002912 --check     # 校准: 打印这只股票的各周期最低价, 对照软件读数
  python ladder_scan.py --shard 0/10       # 全市场分片
  python ladder_scan.py --merge parts      # 合并 + 筛选 + 保存快照
"""
import argparse
import glob
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

import blank_volume_scan as s

URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
N_DAY, N_WEEK, N_MONTH, N_QUARTER = 70, 96, 95, 40   # 季K: 中新赛克图上有37个季度, 取40以免漏掉上市首季
STEP = float(os.getenv("STEP", "5") or 5)    # 相邻两级低点至少抬高多少 %
SAME = 0.5                                   # 视为“同一个低点”的容差 %
SIM_STEP, SIM_FROM_LOW = 25, 120               # “最接近中新赛克”: 五级、最小台阶≤25%、现价距年低≤120% (按一个样本定的, 仅作参考)
MIN_MONTHS = 60                              # 月K至少这么多根(上市约5年), 否则年/季K没有意义


def kline(sym, period, bars):
    """[日期, 开, 收, 高, 低] 升序; 请求失败返回 None, 没有数据返回 []; 低价/收盘价<=0 的坏数据会被丢掉"""
    for i in range(4):
        try:
            r = requests.get(URL, params={"param": f"{sym},{period},,,{bars},qfq"}, timeout=12)
            d = r.json()["data"][sym]
            rows = d.get(f"qfq{period}") or d.get(period) or []
            out = [(x[0], float(x[1]), float(x[2]), float(x[3]), float(x[4])) for x in rows]
            return [x for x in out if x[4] > 0 and x[2] > 0]
        except Exception:
            time.sleep(1 + 2 * i)
    return None


def levels(code):
    sym = s.symbol(code)
    day, week, month = kline(sym, "day", N_DAY + 5), kline(sym, "week", N_WEEK + 4), kline(sym, "month", 420)
    if day is None or week is None or month is None:
        return None       # 请求失败, 算取数失败
    if len(month) < MIN_MONTHS or len(day) < N_DAY or len(week) < N_WEEK:
        return {"短": 1}  # 上市时间不够或没有数据, 不参与
    low = lambda rows, n: min(x[4] for x in rows[-n:])
    # 季K: 把月K按自然季度合并, 取最近36个季度
    qlow = {}
    for x in month:
        y, m = x[0][:4], int(x[0][5:7])
        key = f"{y}Q{(m - 1) // 3 + 1}"
        qlow[key] = min(qlow.get(key, 1e9), x[4])
    q36 = [qlow[k] for k in sorted(qlow)[-N_QUARTER:]]
    d_low, w_low, m_low = low(day, N_DAY), low(week, N_WEEK), low(month, N_MONTH)
    q_low, y_low = min(q36), min(x[4] for x in month)
    close = day[-1][2]
    ma = lambda n: sum(x[2] for x in day[-n:]) / n
    d_idx = min(range(len(day) - N_DAY, len(day)), key=lambda i: day[i][4])
    return {"现价": close, "日低": d_low, "周低": w_low, "月低": m_low, "季低": q_low, "年低": y_low,
            "日低距今": len(day) - 1 - d_idx,
            "站上5/10/20日线": int(close > ma(5) and close > ma(10) and close > ma(20))}


def classify(v):
    """返回 (类型, 最小台阶%) 或 (None, 0)"""
    if "短" in v:
        return None, 0.0
    pct = lambda a, b: (a / b - 1) * 100 if b > 0 else 0.0
    same = lambda a, b: b > 0 and abs(a / b - 1) * 100 <= SAME
    if not same(v["季低"], v["年低"]):
        return None, 0.0
    s_dw, s_wm = pct(v["日低"], v["周低"]), pct(v["周低"], v["月低"])
    if same(v["月低"], v["季低"]):                    # 月/季/年同底: 四级阶梯
        if s_dw >= STEP and pct(v["周低"], v["月低"]) >= STEP:
            return "四级(月季年同底)", round(min(s_dw, s_wm), 1)
        return None, 0.0
    s_mq = pct(v["月低"], v["季低"])
    if min(s_dw, s_wm, s_mq) >= STEP:
        return "五级", round(min(s_dw, s_wm, s_mq), 1)
    return None, 0.0


def check(code, name):
    try:
        return _check(code, name)
    except Exception as e:  # 单只股票出错不能拖垮整片
        print(f"[warn] {code} {type(e).__name__}: {str(e)[:100]}")
        return "FAIL"


def _check(code, name):
    v = levels(code)
    if v is None:
        return "FAIL"
    if "短" in v:
        return None
    typ, step = classify(v)
    return {"代码": code, "名称": name, **{k: round(x, 2) if isinstance(x, float) else x for k, x in v.items()},
            "类型": typ or "", "最小台阶%": step,
            "距日低%": round((v["现价"] / v["日低"] - 1) * 100, 1),
            "距年低%": round((v["现价"] / v["年低"] - 1) * 100, 1),
            "相似": int(typ == "五级" and step <= SIM_STEP and (v["现价"] / v["年低"] - 1) * 100 <= SIM_FROM_LOW)}


def run(codes, shard):
    idx, total = map(int, shard.split("/")) if shard else (0, 1)
    stocks = [(c, c) for c in codes] if codes else s.stock_list()[idx::total]
    rows, failed = [], 0
    with ThreadPoolExecutor(s.WORKERS) as ex:
        futs = [ex.submit(check, c, n) for c, n in stocks]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            if r == "FAIL":
                failed += 1
            elif r:
                rows.append(r)
            if i % 100 == 0:
                print(f"进度 {i}/{len(stocks)}, 失败 {failed}")
    print(f"扫描 {len(stocks)} 只, 取数失败 {failed} 只, 有效 {len(rows)} 只")
    if codes:
        for r in rows:
            print(r)
        return
    pd.DataFrame(rows).to_csv(f"part_{idx}.csv", index=False, encoding="utf-8-sig")
    with open(f"stat_{idx}.json", "w") as fh:
        json.dump({"failed": failed, "total": len(stocks)}, fh)


def merge(folder, shards):
    files = glob.glob(f"{folder}/**/part_*.csv", recursive=True)
    stats = [json.load(open(f)) for f in glob.glob(f"{folder}/**/stat_*.json", recursive=True)]
    if not files:
        raise SystemExit("没有可合并的结果")
    df = pd.concat([pd.read_csv(f, dtype={"代码": str}) for f in files])
    df["类型"] = df["类型"].fillna("")
    day = pd.Timestamp.now(tz="Asia/Shanghai").strftime("%Y%m%d")
    print(f"数据日期 {day}, 有效 {len(df)} 只, 取数失败 {sum(x['failed'] for x in stats)} 只")
    if len(files) < shards:
        print(f"警告: 只完成 {len(files)}/{shards} 片, 结果不完整")
    os.makedirs("snapshots", exist_ok=True)
    df.to_csv(f"snapshots/ladder_{day}.csv", index=False, encoding="utf-8-sig")
    hit = df[df["类型"] != ""].copy()
    print(f"符合阶梯 {len(hit)} 只 (五级 {(hit['类型'] == '五级').sum()} / 四级 {(hit['类型'].str.startswith('四级')).sum()})")
    hit = hit.sort_values("距年低%")  # 离长期低点近的排前面; 不再按台阶大小排, 避免榜单被涨了几倍的股票占满
    ratio = len(hit) / max(len(df), 1) * 100
    n5, n4 = int((hit["类型"] == "五级").sum()), int(hit["类型"].str.startswith("四级").sum())
    sim = hit[hit.get("相似", 0) == 1] if "相似" in hit.columns else hit.iloc[0:0]
    row = lambda r: (f"- {r['代码']} {r['名称']} 现价{r['现价']} 日{r['日低']}/周{r['周低']}/月{r['月低']}/季年{r['年低']} "
                     f"台阶{r['最小台阶%']}% 距日低{r['距日低%']}% 距年低{r['距年低%']}%{' 站上均线' if r['站上5/10/20日线'] else ''}")
    with open("ladder.md", "w", encoding="utf-8") as fh:
        lines = [f"符合阶梯 {len(hit)} 只 / 有效 {len(df)} 只 ({ratio:.1f}%), 五级 {n5} 只, 四级 {n4} 只 (台阶≥{STEP:.0f}%)"]
        if ratio > 10:
            lines.append("符合比例超过10%, 这个形态太常见, 没有辨识度")
        if not sim.empty:
            lines.append(f"### 最接近中新赛克的 {len(sim)} 只 (五级、台阶≤{SIM_STEP}%、距年低≤{SIM_FROM_LOW}%)")
            lines += [row(r) for _, r in sim.iterrows()]
        for title, sub in (("五级(季年同底, 月/周/日逐级抬高)", hit[hit["类型"] == "五级"]),
                           ("四级(月季年同底, 周/日逐级抬高)", hit[hit["类型"].str.startswith("四级")])):
            if sub.empty:
                continue
            lines.append(f"### {title} 离年低最近的前{min(15, len(sub))}只")
            lines += [row(r) for _, r in sub.head(15).iterrows()]
        fh.write("\n\n".join(lines))
    print(open("ladder.md", encoding="utf-8").read())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("codes", nargs="*")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--shard")
    ap.add_argument("--merge")
    ap.add_argument("--shards", type=int, default=10)
    a = ap.parse_args()
    if a.merge:
        merge(a.merge, a.shards)
    else:
        run(a.codes, a.shard)
