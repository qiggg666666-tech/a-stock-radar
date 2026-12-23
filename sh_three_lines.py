#!/usr/bin/env python3
"""上证综指三蓝线分析
主线 X = MA(收盘, N)；上线 = 昨日X；下线 = 2X - 昨日X（按当前斜率外推一根）
依赖: pip install akshare pandas matplotlib
示例: python sh_three_lines.py --fit          # 反推 N 和均线类型
      python sh_three_lines.py --n 10 --ma sma
      python sh_three_lines.py --period 60 --n 20
"""
import argparse

import akshare as ak
import matplotlib.pyplot as plt
import pandas as pd

# 从截图估读的最后4根主线数值，仅用于反推参数（换图请修改）
TARGET = [3635.6, 3632.9, 3629.6, 3625.0]


def load(period: str) -> pd.DataFrame:
    # akshare 1.20.44 起接口改名
    if period == "daily":
        df = ak.index_zh_daily_sina(symbol="sh000001")
    else:
        df = ak.index_zh_hist_min_em(symbol="000001", period=period)
    df = df.rename(columns={"日期": "date", "时间": "date", "datetime": "date",
                            "开盘": "open", "收盘": "close",
                            "最高": "high", "最低": "low"})
    need = ["date", "open", "high", "low", "close"]
    miss = [c for c in need if c not in df.columns]
    if miss or df.empty:
        raise SystemExit(f"数据异常: 缺少列 {miss}，实际列 {list(df.columns)}，行数 {len(df)}")
    df = df[need].copy()
    df["date"] = df["date"].astype(str)
    df[need[1:]] = df[need[1:]].astype(float)
    return df.sort_values("date").reset_index(drop=True)


def ma(close: pd.Series, n: int, kind: str) -> pd.Series:
    if kind == "ema":
        return close.ewm(span=n, adjust=False).mean()
    return close.rolling(n).mean()


def add_lines(df: pd.DataFrame, n: int, kind: str) -> pd.DataFrame:
    df = df.copy()
    df["mid"] = ma(df["close"], n, kind)
    df["upper"] = df["mid"].shift(1)
    df["lower"] = 2 * df["mid"] - df["upper"]
    df["falling"] = df["mid"] < df["upper"]
    return df


def fit(df: pd.DataFrame) -> None:
    """在全部历史中找与截图主线最吻合的位置"""
    k, res = len(TARGET), []
    for kind in ("sma", "ema"):
        for n in range(3, 61):
            s = ma(df["close"], n, kind)
            err = sum((s.shift(k - 1 - i) - v).abs() for i, v in enumerate(TARGET)) / k
            err = err.iloc[n + k:].dropna()
            if len(err):
                i = err.idxmin()
                res.append((err[i], kind, n, df["date"][i]))
    print("最吻合的参数（平均误差小于约2点才可信）:")
    for e, kind, n, d in sorted(res)[:5]:
        print(f"  {kind.upper()}{n:<3} 截止 {d}  误差 {e:.2f} 点")


def analyze(df: pd.DataFrame, n: int, kind: str) -> None:
    last, prev = df.iloc[-1], df.iloc[-2]
    c = last["close"]
    print(f"\n【{last['date']}】收盘 {c:.2f} | {kind.upper()}{n}")
    for name, col in (("上线", "upper"), ("主线", "mid"), ("下线", "lower")):
        print(f"  {name} {last[col]:.2f}  较前值 {last[col] - prev[col]:+.2f}  "
              f"收盘距离 {c - last[col]:+.2f}")

    days = 0
    for f in reversed(df["falling"].tolist()):
        if f != last["falling"]:
            break
        days += 1
    print(f"主线方向: {'向下(蓝)' if last['falling'] else '向上/走平(黄)'}，已持续 {days} 根")

    top = max(last["upper"], last["mid"], last["lower"])
    bottom = min(last["upper"], last["mid"], last["lower"])
    if c > top:
        pos = "站上三线"
    elif c < bottom:
        pos = "三线之下"
    else:
        pos = "夹在三线之间"
    print(f"价格位置: {pos}")

    gap = abs(last["mid"] - last["upper"])
    prev_gap = abs(prev["mid"] - prev["upper"])
    print(f"开口: {gap:.2f}（{'扩大' if gap > prev_gap else '收敛'}）")

    if last["high"] > top and c < last["mid"]:
        print("形态: 冲高穿越三线后回落")
    if kind == "sma":
        need = df["close"].iloc[-n]
        print(f"下一根收盘需高于 {need:.2f}，主线才能转为向上")
    else:
        print(f"下一根收盘需高于 {last['mid']:.2f}，主线才能转为向上")


def plot(df: pd.DataFrame, bars: int) -> None:
    d = df.tail(bars).reset_index(drop=True)
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, r in d.iterrows():
        color = "#ff3b30" if r["close"] >= r["open"] else "#7fffff"
        ax.vlines(i, r["low"], r["high"], color=color, lw=1)
        ax.bar(i, abs(r["close"] - r["open"]) or 0.3,
               bottom=min(r["open"], r["close"]), color=color, width=0.6)
    for i in range(1, len(d)):
        down = d["falling"][i]
        ax.plot([i - 1, i], d["mid"].iloc[i - 1:i + 1],
                color="#5fe0f0" if down else "#ffff55", lw=2)
        if down:  # 只在主线向下时展开上下两条蓝线
            for col in ("upper", "lower"):
                start = d[col][i - 1] if d["falling"][i - 1] else d["mid"][i - 1]
                ax.plot([i - 1, i], [start, d[col][i]], color="#5fe0f0", lw=1.5)
    step = max(len(d) // 6, 1)
    ax.set_xticks(range(0, len(d), step))
    ax.set_xticklabels([x[5:16] for x in d["date"][::step]])
    ax.set_title("SSE Composite - three lines")
    fig.tight_layout()
    fig.savefig("sh_three_lines.png", dpi=150)
    print("图已保存: sh_three_lines.png")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--period", default="daily", choices=["daily", "5", "15", "30", "60"])
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--ma", default="sma", choices=["sma", "ema"])
    p.add_argument("--bars", type=int, default=40)
    p.add_argument("--fit", action="store_true")
    a = p.parse_args()

    df = load(a.period)
    if a.fit:
        fit(df)
        return
    df = add_lines(df, a.n, a.ma)
    analyze(df, a.n, a.ma)
    plot(df, a.bars)


if __name__ == "__main__":
    main()
