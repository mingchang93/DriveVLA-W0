#!/usr/bin/env python3
"""Plot the HiF8 CTS mb1 (gbs 8) disjoint-2VA pretrain arms across seeds.

Same layout as build_recipe_seed_families.py, but one family instead of three:
left = full 4,000-step run on a log y-axis, right = tail zoom, thin = per-step,
thick = EMA 0.99.

    RUN_ROOT=/mnt/sfs_turbo .plotvenv/bin/python \
        visualizations/loss-trajectories/build_cts_mb1_seed_families.py

RUN_ROOT must contain lmc/runs/night_20261130/pt_cts_mb1_2va_20261130_s<seed>/train.log
(the night queue's own paths). OUT defaults next to this file.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RUN_ROOT = Path(os.environ.get("RUN_ROOT", "/mnt/sfs_turbo"))
OUT = Path(os.environ.get("LOSS_OUT", HERE / "cts-mb1-seed-families.png"))
ALPHA = 0.99
TOTAL_STEPS = 4000          # STOP_AT_STEP; max_steps stays 8000 for the LR schedule
ZOOM_FROM = 2500
SEEDS = ("42", "43", "44")
COLORS = {"42": "tab:blue", "43": "tab:red", "44": "tab:green"}


def log_path(seed: str) -> Path:
    return (
        RUN_ROOT
        / "lmc/runs/night_20261130"
        / f"pt_cts_mb1_2va_20261130_s{seed}/train.log"
    )


def read_losses(seed: str) -> list[float]:
    path = log_path(seed)
    return [float(v) for v in re.findall(r"\{'loss':\s*([0-9.eE+-]+),",
                                         path.read_text(errors="ignore"))]


def ema(values: list[float], alpha: float = ALPHA) -> list[float]:
    out: list[float] = []
    current = values[0]
    for value in values:
        current = alpha * current + (1.0 - alpha) * value
        out.append(current)
    return out


def main() -> None:
    data = {seed: read_losses(seed) for seed in SEEDS}
    fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(17.5, 6.2))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "NuPlan pretraining · HiF8 CTS · mb 1 × 8 = gbs 8 · disjoint 2VA · "
        "4,000 of 8,000 steps (STOP_AT_STEP, 8k LR schedule)",
        fontsize=14,
    )

    ends: dict[str, float] = {}
    for seed in SEEDS:
        values = data[seed]
        smoothed = ema(values)
        steps = list(range(1, len(values) + 1))
        ends[seed] = smoothed[-1]

        ax_full.plot(steps, values, color=COLORS[seed], linewidth=0.55,
                     alpha=0.16)
        ax_full.plot(steps, smoothed, color=COLORS[seed], linewidth=1.8,
                     label=f"seed {seed} ({len(values):,} steps)")

        keep = [i for i, s in enumerate(steps) if s >= ZOOM_FROM]
        ax_zoom.plot([steps[i] for i in keep], [values[i] for i in keep],
                     color=COLORS[seed], linewidth=0.55, alpha=0.16)
        ax_zoom.plot([steps[i] for i in keep], [smoothed[i] for i in keep],
                     color=COLORS[seed], linewidth=1.8, label=f"seed {seed}")

    ax_full.set_yscale("log")
    ax_full.set_xlim(1, TOTAL_STEPS)
    ax_full.set_title("full run (thin = per-step, thick = EMA 0.99)",
                      fontsize=12)
    ax_full.legend(loc="upper right", frameon=False)

    ax_zoom.set_xlim(ZOOM_FROM, TOTAL_STEPS)
    ax_zoom.set_title(f"steps {ZOOM_FROM:,}-{TOTAL_STEPS:,} (zoom)", fontsize=12)
    ax_zoom.legend(loc="lower left", frameon=False)

    spread = max(ends.values()) - min(ends.values())
    ax_full.text(0.02, 0.05,
                 f"end-EMA (step {TOTAL_STEPS:,}): "
                 + "  ".join(f"s{s} {v:.4f}" for s, v in ends.items())
                 + f"   spread {spread:.4f} nats",
                 transform=ax_full.transAxes, fontsize=10, color="#444444")

    for ax in (ax_full, ax_zoom):
        ax.grid(True, color="#d0d0d0", linewidth=0.6, alpha=0.7)
        ax.set_xlabel("step")
        ax.set_ylabel("total loss")

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(OUT)
    for seed in SEEDS:
        v = data[seed]
        print(f"seed {seed}: n={len(v):,} last_raw={v[-1]:.4f} ema={ends[seed]:.4f}")


if __name__ == "__main__":
    main()
