#!/usr/bin/env python3
"""Plot full 8k pretraining losses for HiF8 DTS-196/i200 seeds 42 and 43."""

from __future__ import annotations

import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


LOG_ROOT = Path(
    os.environ.get("LOSS_LOG_ROOT", "/mnt/sfs_turbo/zyc/drivevla-w0-zyc/runs")
)
OUT = Path(
    os.environ.get(
        "LOSS_OUT",
        "/mnt/sfs_turbo/zyc/drivevla-w0-zyc/"
        "hif8-196-i200-disjoint-2va-seeds-42-43.png",
    )
)
EMA_ALPHA = 0.99
EXPECTED_STEPS = 8000
COLORS = {"42": "tab:blue", "43": "tab:red"}


def read_losses(seed: str) -> list[float]:
    path = (
        LOG_ROOT
        / f"pt_dts196_i200_disjoint2va_20261129_s{seed}"
        / "train.log"
    )
    values = [
        float(value)
        for value in re.findall(
            r"\{'loss':\s*([0-9.eE+-]+),",
            path.read_text(errors="ignore"),
        )
    ]
    if len(values) != EXPECTED_STEPS:
        raise ValueError(
            f"{path}: expected {EXPECTED_STEPS} loss points, found {len(values)}"
        )
    return values


def ema(values: list[float], alpha: float = EMA_ALPHA) -> list[float]:
    result: list[float] = []
    current = values[0]
    for value in values:
        current = alpha * current + (1.0 - alpha) * value
        result.append(current)
    return result


def main() -> None:
    seeds = ("42", "43")
    steps = list(range(1, EXPECTED_STEPS + 1))
    raw = {seed: read_losses(seed) for seed in seeds}
    smoothed = {seed: ema(raw[seed]) for seed in seeds}

    fig, (ax_full, ax_zoom, ax_diff) = plt.subplots(
        1,
        3,
        figsize=(19.5, 5.6),
    )
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "HiF8 DTS-196/i200 NuPlan loss trajectories · disjoint 2VA · "
        "8,000 steps · seeds 42 / 43\n"
        "New 768k disjoint-2VA pair set with model-seed ordering",
        fontsize=15,
    )

    for seed in seeds:
        color = COLORS[seed]
        ax_full.plot(
            steps,
            raw[seed],
            color=color,
            linewidth=0.6,
            alpha=0.25,
        )
        ax_full.plot(
            steps,
            smoothed[seed],
            color=color,
            linewidth=1.8,
            label=f"seed {seed}",
        )
        ax_zoom.plot(
            steps[6499:],
            raw[seed][6499:],
            color=color,
            linewidth=0.6,
            alpha=0.25,
        )
        ax_zoom.plot(
            steps[6499:],
            smoothed[seed][6499:],
            color=color,
            linewidth=1.8,
            label=f"seed {seed}",
        )

    ax_full.set_yscale("log")
    ax_full.set_title(
        "total loss, full run (thin = per-step, thick = EMA 0.99)",
        fontsize=12,
    )
    ax_full.legend(loc="upper right", frameon=False)

    ax_zoom.set_xlim(6500, 8000)
    ax_zoom.set_title("total loss, steps 6,500-8,000 (zoom)", fontsize=12)
    ax_zoom.legend(loc="lower left", frameon=False)

    difference = [
        value - reference
        for value, reference in zip(smoothed["43"][200:], smoothed["42"][200:])
    ]
    ax_diff.plot(
        steps[200:],
        difference,
        color=COLORS["43"],
        linewidth=1.8,
        label="seed 43 - seed 42",
    )
    ax_diff.axhline(0.0, color="black", linewidth=0.8)
    ax_diff.set_title(
        "EMA 0.99 difference vs seed 42 (from step 200)",
        fontsize=12,
    )
    ax_diff.legend(loc="lower left", frameon=False)

    for ax in (ax_full, ax_zoom, ax_diff):
        ax.grid(True, color="#d0d0d0", linewidth=0.6, alpha=0.7)
        ax.set_xlabel("step")
    ax_full.set_ylabel("total loss")
    ax_zoom.set_ylabel("total loss")
    ax_diff.set_ylabel("EMA loss difference")

    fig.tight_layout(rect=(0, 0, 1, 0.92))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    main()
