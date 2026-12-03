# -*- coding: utf-8 -*-
"""
stock_review.py  单只股票复盘
回答: 这只股票的低点在哪? 低点之后哪天出现什么日线买点? 现在这套筛选规则会不会提示、卡在哪一条?

用法: CODE=000158 python stock_review.py
环境变量:
  CODE         股票代码(必填, 6位)
  SENDKEY      Server酱 SendKey(可选, 不填只打印)
  LOW_DAYS     找"大底"的回看天数(自然日, 默认 672 即 96 周, 对应K线软件周K默认显示范围)
  AFTER_DAYS   低点之后最多逐日复盘多少个交易日(默认 120)
  NEAR_PCT / BOTTOM_MIN_DAYS  与每日筛选相同的两个阈值(默认 30 / 20)
取数、买点判断、周期低点全部复用 sector_score.py, 与每日筛选的口径完全一致(请和它放在同一目录)。
说明: 低点只能事后确定, 买点是低点之后出现的确认信号, 买入价一定高于最低价; 这里不是买入建议。
"""
import os
import sys

import numpy as np
import pandas as pd

import sector_score as ss

CODE = os.getenv("CODE", "").strip().zfill(6)
LOW_DAYS = int(os.getenv("LOW_DAYS", "672") or 672)
AFTER_DAYS = int(os.getenv("AFTER_DAYS", "120") or 120)
OUT_DIR = "output"
# 这两个阈值在本文件里独立定义, 不依赖 sector_score.py 的版本(仓库里的 sector_score.py 较旧时也能跑)
NEAR_PCT = float(os.getenv("NEAR_PCT", "30") or 30)                 # 现价距大底不超过多少%
BOTTOM_MIN_DAYS = int(os.getenv("BOTTOM_MIN_DAYS", "20") or 20)     # 大底至少出现在多少个交易日之前

SIGNALS = ["放量突破平台", "回踩企稳", "底部放量阳线", "均线金叉", "MACD零轴下金叉"]


def win_low(d: pd.DataFrame, days: int):
    """最近 days 个自然日内的最低价: (价格, 日期, 距今交易日数)"""
    dates = pd.to_datetime(d["date"])
    m = dates > dates.iloc[-1] - pd.Timedelta(days=days)
    i = int(d["low"][m].idxmin())
    return float(d["low"].iloc[i]), d["date"].iloc[i], len(d) - 1 - i


def build_report(d: pd.DataFrame):
    n = len(d)
    lim = ss.limit_ratio(CODE)
    last = float(d["close"].iloc[-1])
    end = d["date"].iloc[-1]

    # 各周期K线的最低价(窗口模仿K线软件默认显示范围)
    day_i = int(d["low"].iloc[-70:].idxmin())
    tf = [("日K(近70根)", float(d["low"].iloc[day_i]), d["date"].iloc[day_i], n - 1 - day_i)]
    for name, days in (("周K(近96周)", 96 * 7), ("月K(近95月)", 95 * 30), ("季K(近34季)", 34 * 91), ("年K(近8年)", 8 * 365)):
        p, dt_, age = win_low(d, days)
        tf.append((name, p, dt_, age))

    # 大底: 最近 LOW_DAYS 个自然日内的最低价
    lowp, low_date, low_age = win_low(d, LOW_DAYS)
    li = n - 1 - low_age

    # 低点之后逐日复盘
    recs = []
    for t in range(li, min(n, li + AFTER_DAYS + 1)):
        ht = d.iloc[: t + 1]
        close = float(ht["close"].iloc[-1])
        chg = float(ht["chg"].iloc[-1])
        r5 = (close / float(ht["close"].iloc[-6]) - 1) * 100 if len(ht) > 6 else 0.0
        dist = (close / lowp - 1) * 100
        age = t - li
        bp = ss.buy_points(ht, lim) if len(ht) >= 40 else None
        tags = bp[0] if bp else []
        if bp is None:
            note = "涨停日,不提示" if chg >= lim - 0.3 else ("5日涨幅>18%,不提示" if r5 > 18 else "")
        else:
            note = ""
        ok_dist = dist <= NEAR_PCT
        ok_age = age >= BOTTOM_MIN_DAYS
        recs.append({
            "日期": ht["date"].iloc[-1], "收盘": round(close, 2), "距低点%": round(dist, 1), "低点距今(交易日)": age,
            "当日涨幅%": round(chg, 1), "买点": "、".join(tags), "说明": note,
            f"距低点≤{NEAR_PCT:.0f}%": ok_dist, f"低点距今≥{BOTTOM_MIN_DAYS}日": ok_age,
            "规则会提示": bool(tags) and ok_dist and ok_age,
        })
    return {"last": last, "end": end, "lim": lim, "tf": tf, "lowp": lowp, "low_date": low_date, "low_age": low_age,
            "rec": pd.DataFrame(recs)}


def format_text(r) -> str:
    rec, lowp, last = r["rec"], r["lowp"], r["last"]
    L = [f"**{CODE} 复盘**(数据截至 {r['end']}, 现价 {last:.2f})", ""]
    L.append("**各周期K线最低价**(窗口按K线软件默认范围模拟)")
    for name, p, dt_, age in r["tf"]:
        L.append(f"- {name}: {p:.2f} ({dt_}, 距今{age}个交易日) 现价较其 {(last / p - 1) * 100:+.1f}%")
    d_low, w_low = r["tf"][0][1], r["tf"][1][1]
    same = abs(d_low - w_low) / w_low <= 0.005
    L.append(f"- 日K与周K最低价{'相同' if same else '不同'}(差{abs(d_low - w_low) / w_low * 100:.1f}%)"
             + ("，即这是近22个月的最低价出现在最近70个交易日内" if same else ""))
    y = r["tf"][4][1]
    L.append(f"- 季/年K最低价{r['tf'][3][1]:.2f}/{y:.2f}，现价距年低 {(last / y - 1) * 100:+.0f}% "
             f"→ \"现价距年低≤{NEAR_PCT:.0f}%\" {'满足' if (last / y - 1) * 100 <= NEAR_PCT else '不满足'}")
    L += ["", f"**大底**: 最近{LOW_DAYS}天内最低价 {lowp:.2f}，出现在 {r['low_date']}（距今{r['low_age']}个交易日），"
              f"之后现价 {last:.2f}，涨幅 {(last / lowp - 1) * 100:+.1f}%"]

    L += ["", "**低点之后各买点第一次出现**(收盘价买入; 止损参考=大底价)"]
    got = False
    for sg in SIGNALS:
        hit = rec[rec["买点"].str.contains(sg)]
        if hit.empty:
            continue
        got = True
        x = hit.iloc[0]
        risk = (x["收盘"] - lowp) / x["收盘"] * 100
        L.append(f"- {sg}: {x['日期']} 收盘{x['收盘']}，较低点{x['距低点%']:+.1f}%，低点后第{int(x['低点距今(交易日)'])}个交易日；"
                 f"止损到大底约{risk:.1f}%，至今涨幅{(last / x['收盘'] - 1) * 100:+.1f}%")
    if not got:
        L.append("- 低点之后没有出现任何买点")

    okd = rec[rec["规则会提示"]]
    L += ["", f"**现在的筛选规则会不会提示**(买点 且 距低点≤{NEAR_PCT:.0f}% 且 低点距今≥{BOTTOM_MIN_DAYS}个交易日)"]
    if okd.empty:
        sig = rec[rec["买点"] != ""]
        a = int((~sig[f"低点距今≥{BOTTOM_MIN_DAYS}日"]).sum())
        b = int((~sig[f"距低点≤{NEAR_PCT:.0f}%"]).sum())
        L.append(f"- 从未提示。低点后共 {len(sig)} 天出现买点，其中 {a} 天因为\"低点距今不足{BOTTOM_MIN_DAYS}日\"被挡，"
                 f"{b} 天因为\"距低点超过{NEAR_PCT:.0f}%\"被挡")
    else:
        L.append(f"- 共 {len(okd)} 天会提示，第一天 {okd.iloc[0]['日期']}（收盘{okd.iloc[0]['收盘']}，较低点{okd.iloc[0]['距低点%']:+.1f}%）")
    L += ["", "说明: 低点只能事后确定, 买点只是低点之后的确认信号, 买入价一定高于最低价; 以上是复盘计算, 不是买入建议。"]
    return "\n\n".join(L)


def main():
    if not CODE.strip("0") and CODE == "000000":
        print("请设置环境变量 CODE=股票代码")
        sys.exit(1)
    h = ss.stock_daily(CODE, start=ss.LONG_START, count=False)
    if h is None or len(h) < 120:
        msg = f"{CODE} 日线取不到或历史不足, 无法复盘"
        print(msg)
        ss.push(f"{CODE} 复盘失败", msg)
        sys.exit(1)
    d = h.reset_index(drop=True)
    r = build_report(d)
    text = format_text(r)
    print(text.replace("**", ""))
    os.makedirs(OUT_DIR, exist_ok=True)
    r["rec"].to_csv(f"{OUT_DIR}/review_{CODE}.csv", index=False, encoding="utf-8-sig")
    ss.push(f"{CODE} 复盘: 大底{r['lowp']:.2f}({r['low_date']}) 现价{r['last']:.2f}", text)


if __name__ == "__main__":
    main()
