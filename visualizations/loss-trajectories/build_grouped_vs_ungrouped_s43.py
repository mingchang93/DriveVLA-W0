"""2026-12-08 grouped-order vs ungrouped references, seed 43.

Three comparisons, each in the same three-panel layout as
cts-mb12-diagonal-loss-trajectories.png: full run (thin per-step + thick
EMA 0.99), a zoom on the tail, and the EMA difference against the first arm.

  1. BF16 s43  grouped vs ungrouped
  2. CTS-196 s43 grouped vs ungrouped
  3. grouped BF16 s43 vs grouped CTS-196 s43

Root layout mirrors the box (override with --root or LOSS_ROOT):

    RUNS/grouped_20261208/pt_bf16_mb12_grouped_s43_o43_4000/train.log
    RUNS/grouped_20261208/pt_cts196_mb12_grouped_s43_o43_4000/train.log
    RUNS/cts_mb12_20261202/pt_cts196_mb12_ds42_s43_o43/train.log
    RUNS/bf16mb12_20261203/pt_bf16_mb12_2va_20261203_s43_o43/train.log
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


DEFAULT_ROOT = Path(os.environ.get("LOSS_ROOT", "/mnt/sfs_turbo/lmc/runs"))
OUT_DIR = Path(
    os.environ.get("LOSS_OUT_DIR", str(Path(__file__).resolve().parent))
)
EMA_ALPHA = 0.99
TOTAL_STEPS = 4000
ZOOM_FROM = 2500

GROUPED_BF16 = ("grouped_20261208/pt_bf16_mb12_grouped_s43_o43_4000", "train.log")
GROUPED_CTS = ("grouped_20261208/pt_cts196_mb12_grouped_s43_o43_4000", "train.log")
# The ungrouped 4k runs were resumed to 8k, so their train.log now holds steps
# 4001-8000; the 0-4000 log is the rotated attempt file.
UNGROUPED_BF16 = (
    "bf16mb12_20261203/pt_bf16_mb12_2va_20261203_s43_o43",
    "train.log.attempt-20261205_105143",
)
UNGROUPED_CTS = (
    "cts_mb12_20261202/pt_cts196_mb12_ds42_s43_o43",
    "train.log.attempt-20261204_223508",
)

COMMON = (
    "mb 12 x 8 = gbs 96 · disjoint 2VA, data_seed 42, 768k pair set · "
    "4,000 of 8,000 steps, 8k LR horizon"
)

# (slug, suptitle, [(label, color, run_dir, log_name), ...]) -- first arm is the reference.
COMPARISONS = (
    (
        "grouped-vs-ungrouped-bf16-s43",
        "BF16 s43 · ungrouped vs scene-grouped 12-window order\n" + COMMON,
        [
            ("ungrouped 43/43", "tab:blue", *UNGROUPED_BF16),
            ("grouped 43/43", "tab:red", *GROUPED_BF16),
        ],
    ),
    (
        "grouped-vs-ungrouped-cts196-s43",
        "CTS-196 s43 · ungrouped vs scene-grouped 12-window order\n" + COMMON,
        [
            ("ungrouped 43/43", "tab:blue", *UNGROUPED_CTS),
            ("grouped 43/43", "tab:red", *GROUPED_CTS),
        ],
    ),
    (
        "grouped-bf16-vs-grouped-cts196-s43",
        "Scene-grouped s43 · BF16 vs CTS-196 (196 Linears quantised)\n" + COMMON,
        [
            ("BF16 grouped", "tab:blue", *GROUPED_BF16),
            ("CTS-196 grouped", "tab:red", *GROUPED_CTS),
        ],
    ),
)


def read_losses(root: Path, run_dir: str, log_name: str) -> list[float]:
    path = root / run_dir / log_name
    if not path.exists():
        raise FileNotFoundError(f"missing log: {path}")
    text = path.read_text(errors="ignore")
    values = [
        float(value)
        for value in re.findall(r"\{'loss':\s*([0-9.eE+-]+),", text)
    ]
    if len(values) != TOTAL_STEPS:
        raise ValueError(
            f"{path}: expected {TOTAL_STEPS} loss points, found {len(values)}"
        )
    return values


def ema(values: list[float], alpha: float = EMA_ALPHA) -> list[float]:
    smoothed: list[float] = []
    acc = values[0]
    for value in values:
        acc = alpha * acc + (1.0 - alpha) * value
        smoothed.append(acc)
    return smoothed


def load_arm(root: Path, label: str, color: str, run_dir: str, log_name: str) -> tuple:
    values = read_losses(root, run_dir, log_name)
    steps = list(range(1, len(values) + 1))
    return label, color, steps, values, ema(values)


def plot_one(root: Path, out_dir: Path, slug: str, suptitle: str, arms_def: list) -> Path:
    arms = [load_arm(root, label, color, run_dir, log_name) for label, color, run_dir, log_name in arms_def]

    fig, (ax_full, ax_zoom, ax_diff) = plt.subplots(1, 3, figsize=(19.5, 5.6))
    fig.patch.set_facecolor("white")
    fig.suptitle(suptitle, fontsize=15)

    for label, color, steps, values, smoothed in arms:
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
        "total loss, full run (thin = per-step, thick = EMA 0.99)", fontsize=12
    )
    ax_full.legend(loc="upper right", frameon=False)

    ax_zoom.set_xlim(ZOOM_FROM, TOTAL_STEPS)
    ax_zoom.set_title(
        f"total loss, steps {ZOOM_FROM:,}-{TOTAL_STEPS:,} (zoom)", fontsize=12
    )
    ax_zoom.legend(loc="lower left", frameon=False)

    reference = arms[0][4]
    for label, color, steps, _values, smoothed in arms[1:]:
        ax_diff.plot(
            steps[200:],
            [value - ref for value, ref in zip(smoothed[200:], reference[200:])],
            color=color,
            linewidth=1.8,
            label=f"{label} - {arms[0][0]}",
        )
    ax_diff.axhline(0.0, color="black", linewidth=0.8)
    span = max(
        (max(abs(v) for v in line.get_ydata()) for line in ax_diff.lines), default=0.0
    )
    ax_diff.set_ylim(-1.35 * span, 1.35 * span)
    ax_diff.set_title(
        f"EMA 0.99 difference vs {arms[0][0]} (from step 200)", fontsize=12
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
    path = out_dir / f"{slug}.png"
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    for slug, suptitle, arms_def in COMPARISONS:
        path = plot_one(args.root, args.out_dir, slug, suptitle, arms_def)
        print(f"{path} {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
