# -*- coding: utf-8 -*-
"""从 train.log 找 grad_norm 尖峰，并落到具体层（配 HIF8_LAYER 的 csv）。

用法：
    python tools/zyc/gradnorm_spike.py <train.log> [--csv <layer.csv>] [--k 5] [--win 50]

判据只有一条：x_t > k * median(x_{t-win..t-1})，且 x_t 高于全局中位数。
k 默认 5。基线统计一起打出来，方便判断 k 选得合不合适 —— 尖峰判据本身没有
普适阈值，它只回答「这一步比最近 win 步的典型值高了几倍」。
"""
import argparse
import re
import statistics as st

# HF 打的是 'grad_norm': 465.41；有的版本/我们自己的脚本打成 grad_norm: 1e+3
_RN = re.compile(r"grad_norm'?:\s*([0-9.eE+-]+)")


def read_gn(path):
    v = []
    with open(path, "r", errors="replace") as f:
        for line in f:
            m = _RN.search(line)
            if m:
                v.append(float(m.group(1)))
    return v


def spikes(v, k, win):
    """返回 [(step, x, 前 win 步中位数, 倍数)]。前 10 步不足以定基线，跳过。"""
    out = []
    for i, x in enumerate(v):
        prev = v[max(0, i - win):i]
        if len(prev) < 10:
            continue
        med = st.median(prev)
        if med > 0 and x > k * med:
            out.append((i + 1, x, med, x / med))
    return out


def read_csv(path, steps):
    """step -> [(gnorm, label, role, ratio, zero_frac)]"""
    want = dict((s, []) for s in steps)
    with open(path, "r") as f:
        head = f.readline().strip().split(",")
        ix = dict((c, i) for i, c in enumerate(head))
        for line in f:
            p = line.rstrip("\n").split(",")
            if len(p) != len(head) or not p[ix["step"]].isdigit():
                continue
            s = int(p[ix["step"]])
            if s in want:
                want[s].append((float(p[ix["gnorm"]]), p[ix["label"]],
                                p[ix["role"]], float(p[ix["ratio"]]),
                                float(p[ix["zero_frac"]])))
    return want


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--csv", default="")
    ap.add_argument("--k", type=float, default=5.0)
    ap.add_argument("--win", type=int, default=50)
    ap.add_argument("--top", type=int, default=5)
    a = ap.parse_args()

    v = read_gn(a.log)
    if not v:
        print("没在 %s 里找到 grad_norm" % a.log)
        return
    print("步数 %d  中位数 %.6g  p99 %.6g  最大 %.6g（第 %d 步）"
          % (len(v), st.median(v), sorted(v)[int(len(v) * 0.99)],
             max(v), v.index(max(v)) + 1))

    sp = spikes(v, a.k, a.win)
    print("尖峰（>%g x 前%d步中位数）：%d 个" % (a.k, a.win, len(sp)))
    for step, x, med, r in sp[:40]:
        print("  step %d  grad_norm %.6g  基线 %.6g  %5.2fx" % (step, x, med, r))
    if len(sp) > 40:
        print("  … 其余 %d 个略" % (len(sp) - 40))

    if not a.csv:
        return
    want = read_csv(a.csv, [s for s, _, _, _ in sp])
    for step, x, med, r in sp[:20]:
        rows = want.get(step) or []
        if not rows:
            print("  step %d  csv 里没有这一行（EVERY/ROLES/FROM 得对上）" % step)
            continue
        rows.sort(reverse=True)
        print("  step %d  top%d 层 by gnorm:" % (step, a.top))
        for gn, label, role, ratio, zf in rows[:a.top]:
            print("      %-52s %s gnorm %.4g ratio %.3f zero %.3f"
                  % (label, role, gn, ratio, zf))


if __name__ == "__main__":
    main()
