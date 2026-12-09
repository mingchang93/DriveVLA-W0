"""CTS-196 mb12 diagonal loss trajectories (42/42, 43/43, 44/44).

Same three-panel layout as pair-sampling-loss-trajectories.png:
full run (thin per-step + thick EMA 0.99), a zoom on the tail, and the
EMA difference against the first arm.

Reads the three diagonal arms of the 2026-12-02 batch. The default root is
the box path; override with LOSS_ROOT (or --root) to run against a local copy:

    LOSS_ROOT=/tmp/cts_mb12_diag python build_cts_mb12_diagonal.py
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


DEFAULT_ROOT = Path(
    os.environ.get("LOSS_ROOT", "/mnt/sfs_turbo/lmc/runs/cts_mb12_20261202")
)
OUT_DIR = Path(
    os.environ.get("LOSS_OUT_DIR", str(Path(__file__).resolve().parent))
)
EMA_ALPHA = 0.99
TOTAL_STEPS = 4000          # STOP_AT_STEP; max_steps stayed 8000 for the LR curve
ZOOM_FROM = 2500            # last 1,500 steps, same window width as the 8k plot
ARMS = (
    ("42/42", "tab:blue", "pt_cts196_mb12_ds42_s42_o42"),
    ("43/43", "tab:red", "pt_cts196_mb12_ds42_s43_o43"),
    ("44/44", "tab:green", "pt_cts196_mb12_ds42_s44_o44"),
)


def read_losses(root: Path, run_dir: str) -> list[float]:
    path = root / run_dir / "train.log"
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


def load_arm(root: Path, label: str, color: str, run_dir: str) -> tuple:
    values = read_losses(root, run_dir)
    steps = list(range(1, len(values) + 1))
    return label, color, steps, values, ema(values)


def plot(root: Path, out_dir: Path) -> Path:
    arms = [
        load_arm(root, label, color, run_dir)
        for label, color, run_dir in ARMS
    ]

    fig, (ax_full, ax_zoom, ax_diff) = plt.subplots(1, 3, figsize=(19.5, 5.6))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "CTS-196 NuPlan loss trajectories · mb 12 x 8 = gbs 96 · "
        "4,000 of 8,000 steps · diagonal model = order seeds 42 / 43 / 44\n"
        "disjoint 2VA, one fixed 768k pair set (data_seed 42), "
        "196 Linear quantized, 8k LR horizon",
        fontsize=15,
    )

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
        "total loss, full run (thin = per-step, thick = EMA 0.99)",
        fontsize=12,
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
            label=f"{label} - 42/42",
        )
    ax_diff.axhline(0.0, color="black", linewidth=0.8)
    # Leave headroom so the legend does not sit on the traces.
    span = max(abs(v) for v in ax_diff.lines[-1].get_ydata()) if len(arms) > 1 else 0.0
    for line in ax_diff.lines:
        span = max(span, max(abs(v) for v in line.get_ydata()))
    ax_diff.set_ylim(-1.35 * span, 1.35 * span)
    ax_diff.set_title(
        "EMA 0.99 difference vs 42/42 (from step 200)", fontsize=12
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
    path = out_dir / "cts-mb12-diagonal-loss-trajectories.png"
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    path = plot(args.root, args.out_dir)
    print(f"{path} {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
