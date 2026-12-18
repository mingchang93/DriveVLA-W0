#!/usr/bin/env python3
"""Summarise the P1 per-rank amax spread CSVs."""

import argparse
import csv
import glob
import math
import os
import statistics as st


def pct(v, p):
    if not v:
        return 0.0
    v = sorted(v)
    return v[min(len(v) - 1, max(0, int(round((len(v) - 1) * p))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="/mnt/sfs_turbo/lmc/runs/probe_20261203/p1_*/probe.csv")
    ap.add_argument("--out", default="/mnt/sfs_turbo/lmc/runs/probe_20261203/rank_spread.csv")
    args = ap.parse_args()

    groups = {}
    for path in sorted(glob.glob(args.glob)):
        tag = os.path.basename(os.path.dirname(path))
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                try:
                    amax = float(r["amax"])
                except Exception:
                    continue
                if amax <= 0:
                    continue
                key = (tag, int(r["call"]), r["role"], r["label"])
                groups.setdefault(key, []).append((int(r["rank"]), amax))

    out = []
    for (tag, call, role, label), vals in sorted(groups.items()):
        amax = [a for _, a in vals]
        if len(amax) < 2:
            continue
        spread = max(amax) / min(amax)
        out.append({
            "tag": tag, "call": call, "role": role, "label": label,
            "ranks": len(amax), "min_amax": min(amax), "max_amax": max(amax),
            "ratio": spread, "log2_ratio": math.log2(spread),
        })

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)

    print("wrote", args.out, "rows", len(out))
    for tag in sorted({r["tag"] for r in out}):
        for role in ("x", "w", "g"):
            v = [r["log2_ratio"] for r in out if r["tag"] == tag and r["role"] == role]
            if v:
                print("%-24s role=%s n=%d median=%.3f p90=%.3f max=%.3f"
                      % (tag, role, len(v), st.median(v), pct(v, 0.9), max(v)))


if __name__ == "__main__":
    main()
