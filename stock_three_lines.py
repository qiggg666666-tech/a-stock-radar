#!/usr/bin/env python3
"""三线法选股（SMA13 主线 / 昨日主线 / 2倍主线-昨日主线）
python stock_three_lines.py --codes 003043,002583   # 诊断指定个股
python stock_three_lines.py --shard 1/10            # 扫第1片
python stock_three_lines.py --merge . --shards 10   # 合并结果
依赖: pip install baostock pandas
"""
import argparse
import contextlib
import datetime as dt
import glob
import io
import json
import multiprocessing as mp
import os
import signal
import socket
import time

import baostock as bs
import pandas as pd

N = 13
FIELDS = "date,close,volume,amount,tradestatus,isST"
logged = False


class Hang(BaseException):
    """继承 BaseException，避免被 baostock 内部的 except Exception 吞掉"""


def on_alarm(*_):
    raise Hang("请求超时")


@contextlib.contextmanager
def guard(seconds=40):
    """单次请求硬超时，并屏蔽 baostock 的刷屏输出"""
    signal.signal(signal.SIGALRM, on_alarm)
    signal.alarm(seconds)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            yield
    finally:
        signal.alarm(0)


def login():
    global logged
    if logged:
        return
    socket.setdefaulttimeout(30)
    with guard():
        lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"baostock 登录失败: {lg.error_msg}")
    logged = True


def reset():
    global logged
    try:
        with guard(10):
            bs.logout()
    except (Exception, Hang):
        pass
    logged = False


def rows(rs):
    if rs.error_code != "0":
        raise RuntimeError(rs.error_msg)
    out = []
    while rs.next():
        out.append(rs.get_row_data())
    if rs.error_code != "0":
        raise RuntimeError(rs.error_msg)
    return pd.DataFrame(out, columns=rs.fields)


def request(query, seconds=40):
    """失败后重连，等待 2、4 秒后重试，共 3 次"""
    for attempt in range(3):
        try:
            login()
            with guard(seconds):
                return rows(query())
        except (Exception, Hang) as e:
            reset()
            if attempt == 2:
                raise RuntimeError(str(e))
            time.sleep(2 ** (attempt + 1))


def history(code):
    start = (dt.date.today() - dt.timedelta(days=200)).isoformat()
    df = request(lambda: bs.query_history_k_data_plus(
        code, FIELDS if code != "sh.000001" else "date,close",
        start_date=start, frequency="d", adjustflag="2"))
    for col in ("close", "volume", "amount"):
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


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
    code = task[0]
    try:
        return code, evaluate(*task), None
    except Exception as e:
        return code, None, f"{code}: {e}"


def scan(tasks, workers, deadline):
    """返回 (结果, 已完成代码, 错误示例)；连续失败或超出时间预算即停止"""
    results, done, error = [], set(), ""
    streak = 0
    pool = mp.Pool(workers)
    try:
        it = pool.imap_unordered(work, tasks)
        for i in range(1, len(tasks) + 1):
            left = deadline - time.time()
            if left <= 0:
                print("到达时间预算，停止")
                break
            try:
                code, r, err = it.next(timeout=min(left, 300))
            except mp.TimeoutError:
                print("长时间无响应，停止")
                break
            if err:
                error, streak = err, streak + 1
                if streak >= 30:
                    print(f"连续失败 {streak} 只，停止。最后错误: {err}")
                    break
            else:
                streak = 0
                done.add(code)
                if r:
                    results.append(r)
            if i % 500 == 0:
                print(f"进度 {i}/{len(tasks)}，成功 {len(done)}", flush=True)
    finally:
        pool.terminate()
        pool.join()
    return results, done, error


def line(r):
    return (f"{r['代码']} {r['名称']} 收{r['收盘']}({r['涨幅%']:+}%) "
            f"主线{r['主线']}{r['方向']} 乖离{r['乖离%']}% 量比{r['量比']}")


def run_shard(args):
    """扫描一个分片，结果写入 shard_<i>.json"""
    i, n = map(int, args.shard.split("/"))
    deadline = time.time() + args.budget * 60

    idx = history("sh.000001")
    market_date = idx["date"].iloc[-1]
    m = three_lines(idx["close"]).iloc[-1]
    weak = m["falling"] and m["c"] <= m["top"]
    market = (f"上证 {m['c']:.2f} 主线{'向下' if m['falling'] else '向上'}，"
              f"{'弱势：信号降低仓位或只观察' if weak else '环境尚可'}")

    started = time.time()
    basic = request(lambda: bs.query_stock_basic(), seconds=240)  # 列表很大，单独放宽
    print(f"股票列表 {len(basic)} 条，耗时 {time.time() - started:.0f} 秒", flush=True)
    basic = basic[(basic["type"] == "1") & (basic["status"] == "1")]
    names = dict(zip(basic["code"], basic["code_name"]))
    reset()  # 子进程各自登录，不共用连接

    wanted = wanted_codes(args)
    if wanted:
        codes = [("sh." if c.startswith("6") else "sz.") + c for c in wanted]
    else:
        codes = sorted(c for c in names
                       if c.startswith(("sh.60", "sh.68", "sz.00", "sz.30")))
    tasks = [(c, names.get(c, ""), market_date, args) for c in codes[i - 1::n]]

    results, done, error = scan(tasks, args.workers, deadline)
    failed = [t for t in tasks if t[0] not in done]
    if failed and deadline - time.time() > 180:
        print(f"60秒后补扫 {len(failed)} 只", flush=True)
        time.sleep(60)
        more, done2, error2 = scan(failed, 1, deadline)
        results += more
        done |= done2
        error = error2 or error

    data = {
        "date": market_date, "market": market, "all": len(codes),
        "done": len(done), "valid": len(results), "error": error,
        "results": results if wanted else [r for r in results if r["通过"]],
    }
    with open(f"shard_{i}.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, default=lambda o: o.item())
    print(f"分片 {i}/{n}: 成功 {len(done)}/{len(tasks)}")


def merge(args):
    """合并所有分片，生成 picks_report.txt 和 CSV"""
    shards = []
    for path in glob.glob(os.path.join(args.merge, "shard_*.json")):
        with open(path, encoding="utf-8") as f:
            shards.append(json.load(f))
    if not shards:
        raise SystemExit("没有任何分片结果")
    date = max(x["date"] for x in shards)
    good = [x for x in shards if x["date"] == date]  # 丢弃数据日期落后的分片
    total = max(x["all"] for x in good)
    done = sum(x["done"] for x in good)
    valid = sum(x["valid"] for x in good)
    results = [r for x in good for r in x["results"]]
    if not done:
        raise SystemExit("没有任何股票查询成功")

    incomplete = total - done > total * 0.05
    flag = f"(不完整 {done}/{total})" if incomplete else ""
    out = [f"【{date}】三线选股{flag}", good[0]["market"]]
    if wanted_codes(args):
        for r in results:
            out += [line(r),
                    f"  上{r['上线']} 中{r['主线']} 下{r['下线']} 周MA10 {r['周MA10']}",
                    f"  {'通过' if r['通过'] else '未过: ' + r['未过']}"]
    else:
        passed = sorted(results, key=lambda r: -r["量比"])
        out.append(f"扫描 {valid} 只，通过 {len(passed)} 只（按量比从大到小）")
        out += [line(r) for r in passed[:args.top]]
        pd.DataFrame(passed).to_csv("three_lines_picks.csv", index=False,
                                    encoding="utf-8-sig")
    if total > done:
        error = next((x["error"] for x in shards if x["error"]), "分片缺失")
        out.append(f"查询失败或未扫到 {total - done} 只，例: {error}")
    out.append(f"分片结果 {len(good)}/{args.shards}，停牌/次新/未更新 {done - valid} 只")
    text = "\n".join(out)
    print(text)
    with open("picks_report.txt", "w", encoding="utf-8") as f:
        f.write(text + "\n")


def wanted_codes(args):
    return [c.strip() for c in args.codes.split(",") if c.strip()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--codes", default="", help="逗号分隔，留空扫全市场")
    p.add_argument("--max-bias", type=float, default=8.0)
    p.add_argument("--min-vol", type=float, default=1.2)
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--budget", type=float, default=40, help="单片时间预算(分钟)")
    p.add_argument("--shard", default="1/1", help="第几片/总片数")
    p.add_argument("--shards", type=int, default=1, help="合并时应有的片数")
    p.add_argument("--merge", default="", help="分片结果所在目录")
    args = p.parse_args()
    if args.merge:
        merge(args)
    else:
        run_shard(args)


if __name__ == "__main__":
    main()
