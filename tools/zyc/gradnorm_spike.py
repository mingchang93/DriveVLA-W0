# -*- coding: utf-8 -*-
"""从 train.log 找 grad_norm 尖峰，并落到具体层（配 HIF8_LAYER 的 csv）。

用法：
    python tools/zyc/gradnorm_spike.py <train.log> [--csv <layer.csv>] [--k 5] [--win 50]

判据两条，任一命中就报（见 spikes()）：
    local  = x_t > k  * 前 win 步的中位数   (k 默认 5)
    global = x_t > gk * 全程序中位数        (gk 默认 10)
阈值没有普适值，脚本只回答「这一步比最近 win 步高几倍 / 比全程高几倍」。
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


def spikes(v, k, win, gk):
    """两条判据，任一条命中就报。返回 [(step, x, 前 win 步中位数, 倍数, tag)]。

    local  = x_t > k * 前 win 步中位数：抓「相对最近」的跳变，跟得上基线的衰减。
    global = x_t > gk * 全局中位数：抓绝对离群。只有 local 会漏掉「一路衰减中某个
             值仍远高于全程序中位数」的情况 —— 实测一条 8000 步日志 p99 是全程序中
             位数的 16 倍，local 判据 0 命中，因为前 10 步的基线本身就高。
    """
    gmed = st.median(v)
    out = []
    for i, x in enumerate(v):
        prev = v[max(0, i - win):i]
        med = st.median(prev) if prev else 0.0
        loc = len(prev) >= 10 and med > 0 and x > k * med
        glo = gmed > 0 and x > gk * gmed
        if loc or glo:
            tag = "both" if (loc and glo) else ("local" if loc else "global")
            out.append((i + 1, x, med, x / med if med > 0 else 0.0, tag))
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
    ap.add_argument("--gk", type=float, default=10.0)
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

    sp = spikes(v, a.k, a.win, a.gk)
    print("尖峰（local >%g x 前%d步中位数 或 global >%g x 全程序中位数）：%d 个"
          % (a.k, a.win, a.gk, len(sp)))
    # warmup 段 lr≈0、梯度还没落下来，整段都会命中 global 判据；先数清楚再列，
    # 免得 40 行 warmup 把后面真正的尖峰挤出屏幕。
    early = [s for s in sp if s[0] <= 50]
    late = [s for s in sp if s[0] > 50]
    print("  前 50 步内 %d 个（warmup，一般不算问题），第 51 步之后 %d 个"
          % (len(early), len(late)))
    for step, x, med, r, tag in (early[:5] + late)[:40]:
        print("  step %d  grad_norm %.6g  基线 %.6g  %6.2fx  %s" % (step, x, med, r, tag))
    if len(sp) > 40:
        print("  … 共 %d 个，其余略" % len(sp))

    if not a.csv:
        return
    want = read_csv(a.csv, [s[0] for s in sp])
    for step, x, med, r, tag in sp[:20]:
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
