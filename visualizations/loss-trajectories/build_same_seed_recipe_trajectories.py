#!/usr/bin/env python3
"""Plot BF16, DTS-168/i10, and DTS-196/i200 within each seed."""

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
        "pretrain-same-seed-recipes-bf16-168i10-196i200.png",
    )
)
ALPHA = 0.99
TOTAL_STEPS = 8000
SEEDS = ("42", "43", "44")
RECIPES = (
    ("BF16", "tab:blue", "bf16"),
    ("168i10", "tab:red", "168"),
    ("196i200", "tab:green", "196"),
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
    smoothed_by_recipe: dict[str, dict[str, list[float]]] = {}
    for _, _, key in RECIPES:
        data[key] = {seed: read_losses(key, seed) for seed in SEEDS}
        smoothed_by_recipe[key] = {
            seed: ema(data[key][seed])
            for seed in SEEDS
        }

    fig, axes = plt.subplots(3, 3, figsize=(19.5, 15.2), squeeze=False)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "NuPlan pretraining · same seed, different quant recipes · "
        "disjoint 2VA · 8,000 steps\n"
        "BF16 vs DTS-168/i10 vs DTS-196/i200 · "
        "BF16 uses a 5% log holdout; seed 44 196/i200 is partial",
        fontsize=15,
    )

    for row, seed in enumerate(SEEDS):
        ax_full, ax_zoom, ax_diff = axes[row]
        for label, color, key in RECIPES:
            values = data[key][seed]
            smoothed = smoothed_by_recipe[key][seed]
            steps = list(range(1, len(values) + 1))
            complete = len(values) == TOTAL_STEPS
            line_label = label
            if key == "196" and not complete:
                line_label += f" (partial {len(values):,})"

            ax_full.plot(
                steps,
                values,
                color=color,
                linewidth=0.55,
                alpha=0.16,
            )
            ax_full.plot(
                steps,
                smoothed,
                color=color,
                linewidth=1.8,
                linestyle="--" if key == "196" and not complete else "-",
                label=line_label,
            )

            if len(values) >= 6500:
                ax_zoom.plot(
                    steps[6499:],
                    values[6499:],
                    color=color,
                    linewidth=0.55,
                    alpha=0.16,
                )
                ax_zoom.plot(
                    steps[6499:],
                    smoothed[6499:],
                    color=color,
                    linewidth=1.8,
                    label=label,
                )

            if key != "bf16":
                reference = smoothed_by_recipe["bf16"][seed]
                end = min(len(smoothed), len(reference))
                ax_diff.plot(
                    steps[200:end],
                    [
                        smoothed[index] - reference[index]
                        for index in range(200, end)
                    ],
                    color=color,
                    linewidth=1.7,
                    linestyle="--" if key == "196" and not complete else "-",
                    label=f"{label} - BF16",
                )

        ax_full.set_yscale("log")
        ax_full.set_xlim(1, TOTAL_STEPS)
        ax_full.set_title(
            f"seed {seed} — total loss, full run "
            "(thin = per-step, thick = EMA 0.99)",
            fontsize=12,
        )
        ax_full.legend(loc="upper right", frameon=False)

        ax_zoom.set_xlim(6500, TOTAL_STEPS)
        ax_zoom.set_title(
            f"seed {seed} — total loss, steps 6,500-8,000 (zoom)",
            fontsize=12,
        )
        if seed == "44":
            ax_zoom.text(
                0.5,
                0.5,
                "196/i200 has not reached this window",
                transform=ax_zoom.transAxes,
                ha="center",
                va="center",
                color="#666666",
                fontsize=11,
            )
        else:
            ax_zoom.legend(loc="lower left", frameon=False)

        ax_diff.axhline(0.0, color="black", linewidth=0.8)
        ax_diff.set_title(
            f"seed {seed} — EMA 0.99 difference vs BF16 (from step 200)",
            fontsize=12,
        )
        ax_diff.legend(loc="lower left", frameon=False)

        for ax in (ax_full, ax_zoom, ax_diff):
            ax.grid(True, color="#d0d0d0", linewidth=0.6, alpha=0.7)
            ax.set_xlabel("step")
        ax_full.set_ylabel("total loss")
        ax_zoom.set_ylabel("total loss")
        ax_diff.set_ylabel("EMA loss difference")

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    main()
