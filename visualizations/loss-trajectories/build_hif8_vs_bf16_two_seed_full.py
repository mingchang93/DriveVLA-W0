#!/usr/bin/env python3
"""Compare HiF8 DTS-196/i200 against same-seed disjoint-2VA BF16 pretrains."""

from __future__ import annotations

import math
import os
import re
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


RUN_ROOT = Path(
    os.environ.get("RUN_ROOT", "/mnt/sfs_turbo")
)
OUT = Path(
    os.environ.get(
        "LOSS_OUT",
        "/mnt/sfs_turbo/zyc/drivevla-w0-zyc/"
        "hif8-196-i200-vs-bf16-disjoint-2va-seeds-42-43.png",
    )
)
ALPHA = 0.99
STEPS = 8000
COLORS = {"BF16": "tab:blue", "HiF8": "tab:red"}


def log_path(seed: str, precision: str) -> Path:
    if precision == "BF16":
        return RUN_ROOT / f"lmc/runs/pt_bf16_holdout_20261128_s{seed}/train.log"
    return (
        RUN_ROOT
        / "zyc/drivevla-w0-zyc/runs"
        / f"pt_dts196_i200_disjoint2va_20261129_s{seed}/train.log"
    )


def read_losses(seed: str, precision: str) -> list[float]:
    path = log_path(seed, precision)
    values = [
        float(value)
        for value in re.findall(
            r"\{'loss':\s*([0-9.eE+-]+),",
            path.read_text(errors="ignore"),
        )
    ]
    if len(values) != STEPS:
        raise ValueError(f"{path}: expected {STEPS} losses, found {len(values)}")
    return values


def ema(values: list[float], alpha: float = ALPHA) -> list[float]:
    result: list[float] = []
    current = values[0]
    for value in values:
        current = alpha * current + (1.0 - alpha) * value
        result.append(current)
    return result


def correlation(xs: list[float], ys: list[float]) -> float:
    mean_x = statistics.fmean(xs)
    mean_y = statistics.fmean(ys)
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    denominator = math.sqrt(
        sum((x - mean_x) ** 2 for x in xs)
        * sum((y - mean_y) ** 2 for y in ys)
    )
    return numerator / denominator


def main() -> None:
    steps = list(range(1, STEPS + 1))
    raw: dict[str, dict[str, list[float]]] = {}
    smooth: dict[str, dict[str, list[float]]] = {}
    for seed in ("42", "43"):
        raw[seed] = {
            "BF16": read_losses(seed, "BF16"),
            "HiF8": read_losses(seed, "HiF8"),
        }
        smooth[seed] = {
            precision: ema(values)
            for precision, values in raw[seed].items()
        }

        delta_raw = [
            fp8 - bf16
            for fp8, bf16 in zip(raw[seed]["HiF8"], raw[seed]["BF16"])
        ]
        rel_raw = [
            delta / bf16
            for delta, bf16 in zip(delta_raw, raw[seed]["BF16"])
        ]
        delta_ema = [
            fp8 - bf16
            for fp8, bf16 in zip(smooth[seed]["HiF8"], smooth[seed]["BF16"])
        ]
        rel_ema = [
            delta / bf16
            for delta, bf16 in zip(delta_ema, smooth[seed]["BF16"])
        ]
        print(
            f"seed {seed}: "
            f"corr_raw={correlation(raw[seed]['HiF8'], raw[seed]['BF16']):.6f} "
            f"corr_ema={correlation(smooth[seed]['HiF8'], smooth[seed]['BF16']):.6f} "
            f"mean_delta_raw={statistics.fmean(delta_raw):+.6f} "
            f"mean_signed_rel_raw={100 * statistics.fmean(rel_raw):+.3f}% "
            f"mean_abs_rel_raw={100 * statistics.fmean(abs(x) for x in rel_raw):.3f}% "
            f"ema_delta_end={delta_ema[-1]:+.6f} "
            f"ema_rel_end={100 * rel_ema[-1]:+.3f}% "
            f"ema_delta_min={min(delta_ema):+.6f} "
            f"ema_delta_max={max(delta_ema):+.6f} "
            f"ema_positive_fraction={sum(x > 0 for x in delta_ema) / len(delta_ema):.3f}"
        )

    fig, axes = plt.subplots(2, 3, figsize=(19.5, 11.2), squeeze=False)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "HiF8 DTS-196/i200 vs BF16 · NuPlan disjoint 2VA · "
        "8,000 steps · seeds 42 / 43\n"
        "Same seed and 768k budget; BF16 counterparts additionally held out "
        "5% of logs for validation",
        fontsize=15,
    )

    for row, seed in enumerate(("42", "43")):
        ax_full, ax_zoom, ax_diff = axes[row]
        for precision in ("BF16", "HiF8"):
            color = COLORS[precision]
            values = raw[seed][precision]
            smoothed = smooth[seed][precision]
            ax_full.plot(
                steps,
                values,
                color=color,
                linewidth=0.6,
                alpha=0.25,
            )
            ax_full.plot(
                steps,
                smoothed,
                color=color,
                linewidth=1.8,
                label=precision,
            )
            ax_zoom.plot(
                steps[6499:],
                values[6499:],
                color=color,
                linewidth=0.6,
                alpha=0.25,
            )
            ax_zoom.plot(
                steps[6499:],
                smoothed[6499:],
                color=color,
                linewidth=1.8,
                label=precision,
            )

        ax_full.set_yscale("log")
        ax_full.set_title(
            f"seed {seed} — total loss, full run "
            "(thin = per-step, thick = EMA 0.99)",
            fontsize=12,
        )
        ax_full.legend(loc="upper right", frameon=False)

        ax_zoom.set_xlim(6500, 8000)
        ax_zoom.set_title(
            f"seed {seed} — total loss, steps 6,500-8,000 (zoom)",
            fontsize=12,
        )
        ax_zoom.legend(loc="lower left", frameon=False)

        difference = [
            fp8 - bf16
            for fp8, bf16 in zip(smooth[seed]["HiF8"][200:], smooth[seed]["BF16"][200:])
        ]
        ax_diff.plot(
            steps[200:],
            difference,
            color=COLORS["HiF8"],
            linewidth=1.8,
            label="HiF8 - BF16",
        )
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

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    main()
