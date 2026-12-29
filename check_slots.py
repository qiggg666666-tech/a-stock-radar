"""检验某一注的回测命中是否超过纯随机。仅用标准库。

用法（先运行主程序的 backtest）：
  python check_slots.py data/mats_v70.db
  python check_slots.py data/mats_v71.db
只读 walk 表（程序逐期回测结果），不读手工录入的复盘样本。
"""
import sqlite3
import sys
from math import comb, exp, lgamma, log, sqrt

TOTAL = comb(33, 6)
P = [comb(6, k) * comb(27, 6 - k) / TOTAL for k in range(7)]
RED_MEAN = sum(k * p for k, p in enumerate(P))
RED_VAR = sum((k - RED_MEAN) ** 2 * p for k, p in enumerate(P))
P_GE3 = sum(P[3:])
P_BLUE = 1 / 16


def tail(n, x, p):
    """纯随机下，n 期中命中 >= x 期的概率。"""
    return min(1.0, sum(
        exp(lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)
            + k * log(p) + (n - k) * log(1 - p))
        for k in range(x, n + 1)
    ))


def main(path):
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    print("注  | 期数 | 红球均值(随机) | >=3红占比(随机), p | 蓝球命中率(随机), p")
    found = False
    for slot in ("A1", "A2", "B1", "B2", "B3", "C1"):
        rows = db.execute(
            "SELECT hits, blue_hit FROM walk WHERE slot=?", (slot,)
        ).fetchall()
        n = len(rows)
        if not n:
            continue
        found = True
        mean = sum(r[0] for r in rows) / n
        ge3 = sum(r[0] >= 3 for r in rows)
        blue = sum(r[1] for r in rows)
        z = (mean - RED_MEAN) / sqrt(RED_VAR / n)
        print(f"{slot}  | {n} | {mean:.3f}({RED_MEAN:.3f}) z={z:+.2f} | "
              f"{ge3 / n:.2%}({P_GE3:.2%}), {tail(n, ge3, P_GE3):.3f} | "
              f"{blue / n:.2%}({P_BLUE:.2%}), {tail(n, blue, P_BLUE):.3f}")
    if not found:
        print("walk 表为空，请先运行主程序的 backtest --last 500")
    else:
        print("\n同时看了多项指标，单个 p<0.05 很可能是偶然；"
              "p<0.003 且在之后的新开奖期仍成立，才值得关注。")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
