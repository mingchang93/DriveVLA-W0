#!/usr/bin/env python3
"""Equivalent-progress lag between CTS-196 and BF16, by inverting the BF16 curve.

No tau grid and no shift fitting: the BF16 curve is made monotone (EMA 0.999 +
running min) and inverted, so every CTS loss value maps to the BF16 step that
first reached it.  lag(t) = t - s(t) is then read off directly.

    RUN_ROOT=/mnt/sfs_turbo .plotvenv/bin/python build_cts_vs_bf16_mb12_lag.py
"""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RUN_ROOT = Path(os.environ.get("RUN_ROOT", "/mnt/sfs_turbo"))
OUT = Path(os.environ.get("LOSS_OUT", HERE / "cts-vs-bf16-mb12-lag.png"))
EMA_ALPHA = 0.999
STEPS = 4000
PLOT_FROM = 500
SEEDS = ("42", "43", "44")

CTS_DIR = "cts_mb12_20261202/pt_cts196_mb12_ds42_s{seed}_o{seed}/train.log"
BF16_DIR = "bf16mb12_20261203/pt_bf16_mb12_2va_20261203_s{seed}_o{seed}/train.log"

COLORS = {"42": "tab:gray", "43": "tab:blue", "44": "tab:green"}


def read_series(path: Path, limit: int) -> dict[str, np.ndarray]:
    text = path.read_text(errors="ignore")
    total = np.array([float(v) for v in re.findall(r"\{'loss':\s*([0-9.eE+-]+),", text)][:limit])
    action = np.array([float(v) for v in re.findall(r"'action_loss':\s*([0-9.eE+-]+),", text)][:limit])
    return {"total": total, "action": action}


def ema(values: np.ndarray, alpha: float = EMA_ALPHA) -> np.ndarray:
    out = np.empty_like(values)
    acc = values[0]
    for i, v in enumerate(values):
        acc = alpha * acc + (1.0 - alpha) * v
        out[i] = acc
    return out


def lag_curve(cts: np.ndarray, bf16: np.ndarray, steps: int) -> np.ndarray:
    """t - s(t) where s(t) is the first BF16 step whose loss <= the CTS loss at t."""
    ref = np.minimum.accumulate(ema(bf16))          # non-increasing
    xs = np.arange(1, steps + 1, dtype=float)
    keep = np.r_[True, np.diff(ref) < -1e-12]        # strictly decreasing points
    xp = ref[keep][::-1]                             # increasing for np.interp
    fp = xs[keep][::-1]
    target = ema(cts)
    s = np.interp(target, xp, fp, left=fp[0], right=fp[-1])
    return xs - s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", type=Path, default=RUN_ROOT)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    runs = args.run_root / "lmc" / "runs"
    steps = np.arange(1, STEPS + 1)

    lags = {}
    for seed in SEEDS:
        c = read_series(runs / CTS_DIR.format(seed=seed), STEPS)
        b = read_series(runs / BF16_DIR.format(seed=seed), STEPS)
        lags[seed] = {k: lag_curve(c[k], b[k], STEPS) for k in ("total", "action")}
        print(f"seed {seed}/{seed}")
        for comp in ("total", "action"):
            L = lags[seed][comp]
            row = " ".join(f"{int(L[s - 1]):5d}" for s in (1000, 2000, 3000, 4000))
            speed = " ".join(f"{100 * (1 - L[s - 1] / s):5.1f}%" for s in (2000, 4000))
            print(f"  {comp:6s} lag at 1k/2k/3k/4k: {row} steps | slow-down {speed}")

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "CTS-196 vs BF16, matched cells · equivalent-progress lag (BF16 curve inverted) · "
        "mb 12 x 8 = gbs 96 · holdout=0 · EMA 0.999",
        fontsize=14,
    )

    ax = axes[0]
    for seed in SEEDS:
        ax.plot(steps, lags[seed]["total"], color=COLORS[seed], linewidth=1.6,
                label=f"seed {seed}/{seed}" + (" (action-only gap)" if seed == "43" else ""))
    ax.set_title("lag(t) on the total loss: BF16 step that first reached CTS's loss at t", fontsize=11.5)
    ax.set_xlabel("step")
    ax.set_ylabel("steps behind BF16")
    ax.set_xlim(PLOT_FROM, STEPS)
    ax.grid(True, color="#d0d0d0", linewidth=0.6, alpha=0.7)
    ax.legend(loc="upper left", frameon=False, fontsize=9)

    ax = axes[1]
    for comp, style in (("total", "-"), ("action", "--")):
        ax.plot(steps, lags["43"][comp], linestyle=style, linewidth=1.6, color="tab:blue",
                label=f"seed 43/43 · {comp} loss")
    ax.set_title("seed 43/43: lag on the total vs the action term", fontsize=11.5)
    ax.set_xlabel("step")
    ax.set_ylabel("steps behind BF16")
    ax.set_xlim(PLOT_FROM, STEPS)
    ax.grid(True, color="#d0d0d0", linewidth=0.6, alpha=0.7)
    ax.legend(loc="upper left", frameon=False, fontsize=9)

    fig.tight_layout(rect=(0, 0, 1, 0.92))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
