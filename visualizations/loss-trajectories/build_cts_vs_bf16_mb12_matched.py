#!/usr/bin/env python3
"""CTS-196 vs BF16 at mb 12, matched seed/order cells (12-03 BF16 arms).

Same figure style as cts-vs-bf16-mb12-diagonal.png, but both sides are the
12-02/12-03 mb12 generations with holdout_validation=False, so the pair set
and order seed are equal within each cell.

    RUN_ROOT=/mnt/sfs_turbo .plotvenv/bin/python build_cts_vs_bf16_mb12_matched.py

RUN_ROOT must contain
  lmc/runs/cts_mb12_20261202/pt_cts196_mb12_ds42_s<seed>_o<seed>/train.log
  lmc/runs/bf16mb12_20261203/pt_bf16_mb12_2va_20261203_s<seed>_o<seed>/train.log
"""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RUN_ROOT = Path(os.environ.get("RUN_ROOT", "/mnt/sfs_turbo"))
OUT = Path(os.environ.get("LOSS_OUT", HERE / "cts-vs-bf16-mb12-matched.png"))
EMA_ALPHA = 0.99
STEPS = 4000
PLOT_FROM = 400
SEEDS = ("42", "43", "44")

CTS_DIR = "cts_mb12_20261202/pt_cts196_mb12_ds42_s{seed}_o{seed}"
BF16_DIR = "bf16mb12_20261203/pt_bf16_mb12_2va_20261203_s{seed}_o{seed}"

LABELS = {"bf16": "BF16", "cts": "CTS-196"}
COLORS = {"bf16": "tab:gray", "cts": "tab:blue"}


def read_losses(path: Path, limit: int) -> list[float]:
    if not path.exists():
        raise FileNotFoundError(f"missing log: {path}")
    values = [float(v) for v in re.findall(r"\{'loss':\s*([0-9.eE+-]+),", path.read_text(errors="ignore"))]
    if len(values) < limit:
        raise ValueError(f"{path}: expected >= {limit} loss points, found {len(values)}")
    return values[:limit]


def ema(values: list[float], alpha: float = EMA_ALPHA) -> list[float]:
    acc = values[0]
    out = []
    for v in values:
        acc = alpha * acc + (1.0 - alpha) * v
        out.append(acc)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", type=Path, default=RUN_ROOT)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    runs = args.run_root / "lmc" / "runs"

    fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.6), sharey=True)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "CTS-196 vs BF16, matched seed/order · mb 12 x 8 = gbs 96 · disjoint 2VA · "
        "holdout=0 · steps 400-4,000 of the 8,000-step schedule\n"
        "BF16 = 12-03 mb12 arms · CTS = 12-02 batch · thin = per-step, thick = EMA 0.99",
        fontsize=15,
    )
    steps = list(range(PLOT_FROM, STEPS + 1))

    for ax, seed in zip(axes, SEEDS):
        logs = {
            "bf16": runs / BF16_DIR.format(seed=seed) / "train.log",
            "cts": runs / CTS_DIR.format(seed=seed) / "train.log",
        }
        series = {k: read_losses(p, STEPS) for k, p in logs.items()}
        smooth = {k: ema(v) for k, v in series.items()}

        for key in ("bf16", "cts"):
            ax.plot(steps, series[key][PLOT_FROM - 1:], color=COLORS[key], linewidth=0.5, alpha=0.12)
            ax.plot(steps, smooth[key][PLOT_FROM - 1:], color=COLORS[key], linewidth=1.8, label=LABELS[key])

        d_nats = sum(c - b for c, b in zip(series["cts"][-500:], series["bf16"][-500:])) / 500
        ax.set_title(f"seed {seed}/{seed} · Δ last-500 CTS-196 vs BF16 {d_nats:+.4f} nats", fontsize=12)

        rel = (smooth["cts"][-1] - smooth["bf16"][-1]) / smooth["bf16"][-1]
        ax.text(
            0.97, 0.97,
            f"bf16 {smooth['bf16'][-1]:.4f}\ncts  {smooth['cts'][-1]:.4f}  {rel:+.2%}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9, family="monospace",
            bbox={"facecolor": "white", "edgecolor": "#c0c0c0", "alpha": 0.9},
        )
        print(f"seed {seed}/{seed}: bf16 EMA {smooth['bf16'][-1]:.4f}  cts EMA {smooth['cts'][-1]:.4f}  "
              f"rel {rel:+.2%}  d_nats(last500) {d_nats:+.4f}")

        ax.legend(loc="lower left", frameon=False)
        ax.grid(True, color="#d0d0d0", linewidth=0.6, alpha=0.7)
        ax.set_xlabel("step")
        ax.set_xlim(PLOT_FROM, STEPS)

    axes[0].set_ylabel("total loss")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
