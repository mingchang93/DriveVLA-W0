"""Qwen3-VL-2B DriveLM: BF16 vs MXFP8 loss trajectories.

Two separate 3,000-step series from lmc's workspace:

    ab_results_2b_drivelm_align
    ab_results_2b_drivelm_gbs32

Each figure follows the established three-panel layout: full run (thin
per-step + thick EMA 0.9), a tail zoom, and the EMA difference of MXFP8
against BF16 from step 200. The EMA alpha is 0.9 to match the metric request.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


DEFAULT_ROOT = Path(os.environ.get("LOSS_ROOT", "/mnt/sfs_turbo/lmc"))
OUT_DIR = Path(
    os.environ.get("LOSS_OUT_DIR", str(Path(__file__).resolve().parent))
)
EMA_ALPHA = 0.9
STEPS = 3000
ZOOM_FROM = 2000
DIFF_FROM = 200

SERIES = (
    {
        "slug": "drivelm-2b-align-bf16-vs-mxfp8",
        "title": "Qwen3-VL-2B DriveLM · align recipe · BF16 vs MXFP8",
        "dir": "ab_results_2b_drivelm_align",
        "bf16": "bf16_align_3000.log",
        "mxfp8": "mxfp8_align_3000.log",
        "note": "warmup 100 · shuffle on · beta2 0.95",
    },
    {
        "slug": "drivelm-2b-gbs32-bf16-vs-mxfp8",
        "title": "Qwen3-VL-2B DriveLM · gbs32 recipe · BF16 vs MXFP8",
        "dir": "ab_results_2b_drivelm_gbs32",
        "bf16": "2B_drivelm_gbs32_bf16_3000.log",
        "mxfp8": "2B_drivelm_gbs32_mxfp8_3000.log",
        "note": "no warmup · shuffle off · beta2 0.999",
    },
)

COMMON = "mb 4 x 8 = gbs 32 · 3,000 steps · DriveLM · seed 666"
COLORS = {"BF16": "tab:blue", "MXFP8": "tab:orange"}


def read_losses(path: Path) -> list[float]:
    if not path.exists():
        raise FileNotFoundError(f"missing log: {path}")
    values: list[float] = []
    for line in path.read_text(errors="ignore").splitlines():
        if "iteration" not in line:
            continue
        match = re.search(r"loss:\s*([0-9.Ee+-]+)", line)
        if match:
            values.append(float(match.group(1)))
    if len(values) != STEPS:
        raise ValueError(f"{path}: expected {STEPS} losses, found {len(values)}")
    return values


def ema(values: list[float], alpha: float = EMA_ALPHA) -> list[float]:
    smoothed: list[float] = []
    acc = values[0]
    for value in values:
        acc = alpha * acc + (1.0 - alpha) * value
        smoothed.append(acc)
    return smoothed


def summarize(bf16: list[float], mxfp8: list[float]) -> dict:
    e_bf16 = ema(bf16)
    e_mxfp8 = ema(mxfp8)
    raw_rel = [(b - a) / a for a, b in zip(bf16, mxfp8)]
    ema_rel = [(b - a) / a for a, b in zip(e_bf16, e_mxfp8)]
    ema_of_rel = ema(raw_rel)
    mean_delta = statistics.fmean(b - a for a, b in zip(bf16, mxfp8))
    return {
        "raw_signed": statistics.fmean(raw_rel),
        "raw_abs": statistics.fmean(abs(x) for x in raw_rel),
        "raw_ratio": statistics.fmean(abs(x) for x in raw_rel)
        / abs(statistics.fmean(raw_rel)),
        "mean_delta_nats": mean_delta,
        "mean_delta_expm1": math.expm1(mean_delta),
        "ema_rel_end": ema_rel[-1],
        "ema_rel_mean": statistics.fmean(ema_rel),
        "ema_rel_abs": statistics.fmean(abs(x) for x in ema_rel),
        "ema_rel_ratio": statistics.fmean(abs(x) for x in ema_rel)
        / abs(statistics.fmean(ema_rel)),
        "ema_rel_last500": statistics.fmean(ema_rel[-500:]),
        "ema_rel_min": min(ema_rel),
        "ema_rel_max": max(ema_rel),
        "ema_of_rel_end": ema_of_rel[-1],
        "ema_of_rel_mean": statistics.fmean(ema_of_rel),
        "ema_of_rel_abs": statistics.fmean(abs(x) for x in ema_of_rel),
        "ema_of_rel_ratio": statistics.fmean(abs(x) for x in ema_of_rel)
        / abs(statistics.fmean(ema_of_rel)),
        "ema_of_rel_last500": statistics.fmean(ema_of_rel[-500:]),
        "ema_of_rel_min": min(ema_of_rel),
        "ema_of_rel_max": max(ema_of_rel),
        "e_bf16_end": e_bf16[-1],
        "e_mxfp8_end": e_mxfp8[-1],
        "ema_delta_mean_nats": statistics.fmean(
            b - a for a, b in zip(e_bf16, e_mxfp8)
        ),
        "ema_delta_mean_expm1": math.expm1(
            statistics.fmean(b - a for a, b in zip(e_bf16, e_mxfp8))
        ),
        "e_bf16": e_bf16,
        "e_mxfp8": e_mxfp8,
    }


def plot(series: dict, bf16: list[float], mxfp8: list[float], stats: dict, out_dir: Path) -> Path:
    steps = list(range(1, STEPS + 1))
    fig, (ax_full, ax_zoom, ax_diff) = plt.subplots(1, 3, figsize=(19.5, 5.6))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        series["title"] + "\n" + COMMON + " · " + series["note"], fontsize=15
    )

    for label, values, smoothed in (
        ("BF16", bf16, stats["e_bf16"]),
        ("MXFP8", mxfp8, stats["e_mxfp8"]),
    ):
        color = COLORS[label]
        ax_full.plot(steps, values, color=color, linewidth=0.6, alpha=0.25)
        ax_full.plot(
            steps,
            smoothed,
            color=color,
            linewidth=1.8,
            label=f"{label}  end {smoothed[-1]:.4f}",
        )
        ax_zoom.plot(
            steps[ZOOM_FROM - 1 :],
            values[ZOOM_FROM - 1 :],
            color=color,
            linewidth=0.6,
            alpha=0.25,
        )
        ax_zoom.plot(
            steps[ZOOM_FROM - 1 :],
            smoothed[ZOOM_FROM - 1 :],
            color=color,
            linewidth=1.8,
            label=f"{label}  end {smoothed[-1]:.4f}",
        )

    ax_full.set_yscale("log")
    ax_full.set_title(
        "total loss, full run (thin = per-step, thick = EMA 0.9)", fontsize=12
    )
    ax_full.legend(loc="upper right", frameon=False)

    ax_zoom.set_xlim(ZOOM_FROM, STEPS)
    ax_zoom.set_title(
        f"total loss, steps {ZOOM_FROM:,}-{STEPS:,} (zoom)", fontsize=12
    )
    ax_zoom.legend(loc="lower left", frameon=False)

    ax_diff.plot(
        steps[DIFF_FROM:],
        [
            b - a
            for a, b in zip(
                stats["e_bf16"][DIFF_FROM:], stats["e_mxfp8"][DIFF_FROM:]
            )
        ],
        color=COLORS["MXFP8"],
        linewidth=1.8,
        label="MXFP8 - BF16",
    )
    ax_diff.axhline(0.0, color="black", linewidth=0.8)
    span = max(abs(v) for v in ax_diff.lines[0].get_ydata())
    ax_diff.set_ylim(-1.35 * span, 1.35 * span)
    ax_diff.set_title(
        f"EMA 0.9 difference vs BF16 (from step {DIFF_FROM})", fontsize=12
    )
    ax_diff.legend(loc="lower left", frameon=False)

    for ax in (ax_full, ax_zoom, ax_diff):
        ax.grid(True, color="#d0d0d0", linewidth=0.6, alpha=0.7)
        ax.set_xlabel("step")
    ax_full.set_ylabel("total loss")
    ax_zoom.set_ylabel("total loss")
    ax_diff.set_ylabel("EMA loss difference")

    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{series['slug']}.png"
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def print_summary(name: str, stats: dict) -> None:
    print(f"\n{name}")
    print(
        f"  raw rel: signed {100 * stats['raw_signed']:+.3f}%  "
        f"abs {100 * stats['raw_abs']:.3f}%  "
        f"abs/signed {stats['raw_ratio']:.2f}"
    )
    print(
        f"  mean delta: {stats['mean_delta_nats']:+.6f} nats  "
        f"expm1 {100 * stats['mean_delta_expm1']:+.4f}%"
    )
    print(
        f"  rel of EMA.9: end {100 * stats['ema_rel_end']:+.3f}%  "
        f"mean {100 * stats['ema_rel_mean']:+.3f}%  "
        f"abs {100 * stats['ema_rel_abs']:.3f}%  "
        f"ratio {stats['ema_rel_ratio']:.2f}  "
        f"last500 {100 * stats['ema_rel_last500']:+.3f}%  "
        f"range {100 * stats['ema_rel_min']:+.3f}.."
        f"{100 * stats['ema_rel_max']:+.3f}%"
    )
    print(
        f"  EMA.9 of rel: end {100 * stats['ema_of_rel_end']:+.3f}%  "
        f"mean {100 * stats['ema_of_rel_mean']:+.3f}%  "
        f"abs {100 * stats['ema_of_rel_abs']:.3f}%  "
        f"ratio {stats['ema_of_rel_ratio']:.2f}  "
        f"last500 {100 * stats['ema_of_rel_last500']:+.3f}%  "
        f"range {100 * stats['ema_of_rel_min']:+.3f}.."
        f"{100 * stats['ema_of_rel_max']:+.3f}%"
    )
    print(
        f"  endpoint EMA: BF16 {stats['e_bf16_end']:.4f}  "
        f"MXFP8 {stats['e_mxfp8_end']:.4f}  "
        f"mean delta {stats['ema_delta_mean_nats']:+.6f} nats "
        f"({100 * stats['ema_delta_mean_expm1']:+.4f}%)"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    for series in SERIES:
        series_dir = args.root / series["dir"]
        bf16 = read_losses(series_dir / series["bf16"])
        mxfp8 = read_losses(series_dir / series["mxfp8"])
        stats = summarize(bf16, mxfp8)
        path = plot(series, bf16, mxfp8, stats, args.out_dir)
        print_summary(series["title"], stats)
        print(f"  {path} {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
