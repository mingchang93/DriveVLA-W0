#!/usr/bin/env python3
"""Summarise the per-sample shared-scale probe CSVs."""

import argparse
import csv
import glob
import math
import os
import statistics as st


def f(x, d=0.0):
    try:
        return float(x)
    except Exception:
        return d


def pct(v, p):
    if not v:
        return 0.0
    v = sorted(v)
    i = min(len(v) - 1, max(0, int(round((len(v) - 1) * p))))
    return v[i]


def corr(xs, ys):
    if len(xs) < 3 or len(xs) != len(ys):
        return 0.0
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 0 or vy <= 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(vx * vy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="/mnt/sfs_turbo/lmc/runs/probe_20261203/*/scale.csv")
    ap.add_argument("--out", default="/mnt/sfs_turbo/lmc/runs/probe_20261203/summary.csv")
    args = ap.parse_args()

    rows = []
    for path in sorted(glob.glob(args.glob)):
        tag = os.path.basename(os.path.dirname(path))
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                r["tag"] = tag
                rows.append(r)
    if not rows:
        raise SystemExit("no rows in " + args.glob)

    # per (tag, role, layer, recipe): error distribution
    groups = {}
    for r in rows:
        key = (r["tag"], r["role"], int(r["layer"]), r["recipe"])
        groups.setdefault(key, []).append(r)

    out = []
    for key, rs in sorted(groups.items()):
        tag, role, layer, recipe = key
        ein = [f(r["e_input"]) for r in rs]
        eout = [f(r["e_output"]) for r in rs]
        R = [f(r["R"]) for r in rs]
        out.append({
            "tag": tag, "role": role, "layer": layer, "recipe": recipe,
            "n": len(rs),
            "e_input_mean": st.mean(ein), "e_input_p90": pct(ein, 0.9),
            "e_input_max": max(ein),
            "e_output_mean": st.mean(eout), "e_output_p90": pct(eout, 0.9),
            "e_output_max": max(eout),
            "R_mean": st.mean(R), "R_p90": pct(R, 0.9), "R_max": max(R),
        })

    # shared minus sample error, paired by (tag, role, layer, step, sample)
    by_key = {}
    for r in rows:
        k = (r["tag"], r["role"], int(r["layer"]), int(r["step"]), int(r["sample"]))
        by_key.setdefault(k, {})[r["recipe"]] = r
    delta = []
    for k, d in by_key.items():
        if "shared" in d and "sample" in d:
            delta.append({
                "tag": k[0], "role": k[1], "layer": k[2],
                "delta_input": f(d["shared"]["e_input"]) - f(d["sample"]["e_input"]),
                "delta_output": f(d["shared"]["e_output"]) - f(d["sample"]["e_output"]),
                "log2R": math.log2(max(f(d["shared"]["R"]), 1e-30)),
            })

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)

    print("wrote", args.out, "rows", len(out))
    for tag in sorted({r["tag"] for r in rows}):
        for role in ("x", "g"):
            ds = [d for d in delta if d["tag"] == tag and d["role"] == role]
            if not ds:
                continue
            di = [d["delta_input"] for d in ds]
            do = [d["delta_output"] for d in ds]
            c = corr([d["log2R"] for d in ds], do)
            print("%-32s role=%s n=%d d_in mean=%.4g p90=%.4g d_out mean=%.4g "
                  "p90=%.4g corr(log2R,d_out)=%.3f"
                  % (tag, role, len(ds), st.mean(di), pct(di, 0.9),
                     st.mean(do), pct(do, 0.9), c))


if __name__ == "__main__":
    main()
