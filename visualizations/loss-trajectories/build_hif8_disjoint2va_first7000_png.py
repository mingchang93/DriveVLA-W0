#!/usr/bin/env python3
"""Plot the first 7,000 loss steps for the three HiF8 disjoint-2VA seeds."""

from __future__ import annotations

import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


LOG_ROOT = Path(
    os.environ.get(
        "LOSS_LOG_ROOT",
        "/mnt/sfs_turbo/zyc/drivevla-w0-zyc/runs",
    )
)
OUT = Path(
    os.environ.get(
        "LOSS_OUT",
        "/tmp/hif8-disjoint2va-first-7000.png",
    )
)
STEPS = 7000
EMA_ALPHA = 0.99
SEEDS = ("42", "43", "44")
COLORS = {"42": "#2f6de0", "43": "#d64a47", "44": "#2f9e62"}


def read_losses(seed: str) -> list[float]:
    path = (
        LOG_ROOT
        / f"pt_dts168_i10_disjoint2va_20261129_s{seed}"
        / "train.log"
    )
    values = [
        float(value)
        for value in re.findall(
            r"\{'loss':\s*([0-9.eE+-]+),",
            path.read_text(errors="ignore"),
        )
    ]
    if len(values) < STEPS:
        raise ValueError(f"{path}: found {len(values)} points, need {STEPS}")
    return values[:STEPS]


def ema(values: list[float]) -> list[float]:
    result: list[float] = []
    acc = values[0]
    for value in values:
        acc = EMA_ALPHA * acc + (1.0 - EMA_ALPHA) * value
        result.append(acc)
    return result


def main() -> None:
    steps = list(range(1, STEPS + 1))
    raw = {seed: read_losses(seed) for seed in SEEDS}
    smoothed = {seed: ema(raw[seed]) for seed in SEEDS}

    fig, (ax_full, ax_zoom) = plt.subplots(
        1,
        2,
        figsize=(16, 6.4),
        gridspec_kw={"width_ratios": [1.5, 1.0]},
    )
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "HiF8 DTS-168 disjoint-2VA · first 7,000 training steps\n"
        "Thin = per-step total loss · thick = EMA(α=0.99)",
        fontsize=15,
    )

    for seed in SEEDS:
        color = COLORS[seed]
        ax_full.plot(
            steps,
            raw[seed],
            color=color,
            linewidth=0.45,
            alpha=0.16,
        )
        ax_full.plot(
            steps,
            smoothed[seed],
            color=color,
            linewidth=1.8,
            label=f"seed {seed} (EMA {smoothed[seed][-1]:.4f})",
        )

        zoom_steps = steps[5999:]
        ax_zoom.plot(
            zoom_steps,
            raw[seed][5999:],
            color=color,
            linewidth=0.5,
            alpha=0.18,
        )
        ax_zoom.plot(
            zoom_steps,
            smoothed[seed][5999:],
            color=color,
            linewidth=1.8,
            label=f"seed {seed}",
        )

    ax_full.set_yscale("log")
    ax_full.set_xlim(1, STEPS)
    ax_full.set_title("Training loss, steps 1–7,000 (log scale)", fontsize=12)
    ax_full.set_xlabel("step")
    ax_full.set_ylabel("total loss")
    ax_full.legend(loc="upper right", frameon=False)

    ax_zoom.set_xlim(6000, STEPS)
    ax_zoom.set_title("Steps 6,000–7,000 (zoom)", fontsize=12)
    ax_zoom.set_xlabel("step")
    ax_zoom.set_ylabel("total loss")
    ax_zoom.legend(loc="lower left", frameon=False)

    for ax in (ax_full, ax_zoom):
        ax.grid(True, color="#d0d0d0", linewidth=0.6, alpha=0.7)
        ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout(rect=(0, 0, 1, 0.91))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=220, facecolor="white", bbox_inches="tight")
    print(OUT)


if __name__ == "__main__":
    main()
