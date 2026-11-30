#!/usr/bin/env python3
"""Plot BF16, DTS-168/i10, and DTS-196/i200 pretraining across seeds."""

from __future__ import annotations

import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


RUN_ROOT = Path(os.environ.get("RUN_ROOT", "/mnt/sfs_turbo"))
OUT = Path(
    os.environ.get(
        "LOSS_OUT",
        "/mnt/sfs_turbo/zyc/drivevla-w0-zyc/"
        "pretrain-recipe-seed-families-196-168-bf16.png",
    )
)
ALPHA = 0.99
TOTAL_STEPS = 8000
SEEDS = ("42", "43", "44")
COLORS = {"42": "tab:blue", "43": "tab:red", "44": "tab:green"}
FAMILIES = (
    ("BF16 disjoint-2VA", "bf16"),
    ("HiF8 DTS-168 / interval 10", "168"),
    ("HiF8 DTS-196 / interval 200", "196"),
)


def log_path(family: str, seed: str) -> Path:
    if family == "bf16":
        return RUN_ROOT / f"lmc/runs/pt_bf16_holdout_20261128_s{seed}/train.log"
    if family == "168":
        return (
            RUN_ROOT
            / "zyc/drivevla-w0-zyc/runs"
            / f"pt_dts168_i10_disjoint2va_20261129_s{seed}/train.log"
        )
    return (
        RUN_ROOT
        / "zyc/drivevla-w0-zyc/runs"
        / f"pt_dts196_i200_disjoint2va_20261129_s{seed}/train.log"
    )


def read_losses(family: str, seed: str) -> list[float]:
    path = log_path(family, seed)
    return [
        float(value)
        for value in re.findall(
            r"\{'loss':\s*([0-9.eE+-]+),",
            path.read_text(errors="ignore"),
        )
    ]


def ema(values: list[float], alpha: float = ALPHA) -> list[float]:
    result: list[float] = []
    current = values[0]
    for value in values:
        current = alpha * current + (1.0 - alpha) * value
        result.append(current)
    return result


def main() -> None:
    data: dict[str, dict[str, list[float]]] = {}
    for family, key in FAMILIES:
        data[key] = {seed: read_losses(key, seed) for seed in SEEDS}

    fig, axes = plt.subplots(3, 2, figsize=(17.5, 13.5), squeeze=False)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "NuPlan pretraining across seeds · disjoint 2VA · 8,000 steps\n"
        "BF16 vs HiF8 DTS-168/i10 vs HiF8 DTS-196/i200 · "
        "seed 44 196/i200 is partial; BF16 uses a 5% log holdout",
        fontsize=15,
    )

    for row, (family_title, key) in enumerate(FAMILIES):
        ax_full, ax_zoom = axes[row]
        completed_ends: list[float] = []

        for seed in SEEDS:
            values = data[key][seed]
            smoothed = ema(values)
            steps = list(range(1, len(values) + 1))
            complete = len(values) == TOTAL_STEPS
            if complete:
                completed_ends.append(smoothed[-1])

            label = f"seed {seed}"
            if key == "196" and not complete:
                label += f" (partial {len(values):,})"

            ax_full.plot(
                steps,
                values,
                color=COLORS[seed],
                linewidth=0.55,
                alpha=0.16,
            )
            ax_full.plot(
                steps,
                smoothed,
                color=COLORS[seed],
                linewidth=1.8,
                linestyle="--" if key == "196" and not complete else "-",
                label=label,
            )

            if len(values) >= 6500:
                ax_zoom.plot(
                    steps[6499:],
                    values[6499:],
                    color=COLORS[seed],
                    linewidth=0.55,
                    alpha=0.16,
                )
                ax_zoom.plot(
                    steps[6499:],
                    smoothed[6499:],
                    color=COLORS[seed],
                    linewidth=1.8,
                    label=label,
                )

        ax_full.set_yscale("log")
        ax_full.set_xlim(1, TOTAL_STEPS)
        ax_full.set_title(
            f"{family_title} — full run "
            "(thin = per-step, thick = EMA 0.99)",
            fontsize=12,
        )
        ax_full.legend(loc="upper right", frameon=False)

        ax_zoom.set_xlim(6500, TOTAL_STEPS)
        ax_zoom.set_title(
            f"{family_title} — steps 6,500-8,000 (zoom)",
            fontsize=12,
        )
        if key == "196":
            ax_zoom.text(
                0.5,
                0.5,
                "seed 44 has not reached this window",
                transform=ax_zoom.transAxes,
                ha="center",
                va="center",
                color="#666666",
                fontsize=11,
            )
        else:
            ax_zoom.legend(loc="lower left", frameon=False)

        if completed_ends:
            spread = max(completed_ends) - min(completed_ends)
            spread_text = f"Completed end-EMA spread: {spread:.4f} nats"
            if key == "196":
                spread_text += " (seeds 42-43)"
            ax_full.text(
                0.02,
                0.04,
                spread_text,
                transform=ax_full.transAxes,
                fontsize=10,
                color="#444444",
            )

        for ax in (ax_full, ax_zoom):
            ax.grid(True, color="#d0d0d0", linewidth=0.6, alpha=0.7)
            ax.set_xlabel("step")
            ax.set_ylabel("total loss")

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    main()
