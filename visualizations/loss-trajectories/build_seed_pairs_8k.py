"""BF16 vs CTS-196 over the full 8,000-step grouped run, seeds 42 and 43.

Steps 1-4,000 come from ``train.log.4k`` (the 4k arm, prefix grouped); steps
4,001-8,000 come from ``train.log`` (the resume, tail grouped). The dashed line
at 4,000 marks the resume, so the two halves are visible.

Style mirrors build_grouped_vs_ungrouped_s43.py: per seed one row of three
panels (full run on a log axis with a thin per-step underlay, a tail zoom, and
the EMA difference of CTS-196 against BF16).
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
OUT_DIR = Path(os.environ.get("LOSS_OUT_DIR", str(Path(__file__).resolve().parent)))
EMA_ALPHA = 0.99
TOTAL_STEPS = 8000
RESUME_AT = 4000
ZOOM_FROM = 6500

COLORS = {"BF16": "tab:blue", "CTS-196": "tab:red"}
SEEDS = ((42, "good"), (43, "bad"))

# (seed, precision) -> run dir under the root
RUNS = {
    (42, "BF16"): "grouped6_20261209/pt_bf16_mb12_grouped_s42_o42_4000",
    (42, "CTS-196"): "grouped6_20261209/pt_cts196_mb12_grouped_s42_o42_4000",
    (43, "BF16"): "grouped_20261208/pt_bf16_mb12_grouped_s43_o43_4000",
    (43, "CTS-196"): "grouped_20261208/pt_cts196_mb12_grouped_s43_o43_4000",
}

COMMON = (
    "mb 12 x 8 = gbs 96 · disjoint 2VA, data_seed 42 · "
    "4,000 + 4,000 steps on the 8k cosine"
)


def read_losses(path: Path) -> list:
    if not path.exists():
        raise FileNotFoundError(f"missing log: {path}")
    text = path.read_text(errors="ignore")
    return [float(v) for v in re.findall(r"\{'loss':\s*([0-9.eE+-]+),", text)]


def read_arm(root: Path, run_dir: str) -> list:
    head = read_losses(root / run_dir / "train.log.4k")
    tail = read_losses(root / run_dir / "train.log")
    if len(head) != RESUME_AT or len(tail) != TOTAL_STEPS - RESUME_AT:
        raise ValueError(
            f"{run_dir}: expected {RESUME_AT}+{TOTAL_STEPS - RESUME_AT} points, "
            f"found {len(head)}+{len(tail)}"
        )
    return head + tail


def ema(values: list) -> list:
    smoothed = []
    acc = values[0]
    for value in values:
        acc = EMA_ALPHA * acc + (1.0 - EMA_ALPHA) * value
        smoothed.append(acc)
    return smoothed


def plot_row(axes, seed: int, kind: str, arms: dict, steps: list) -> None:
    ax_full, ax_zoom, ax_diff = axes
    for label in ("BF16", "CTS-196"):
        values, smoothed = arms[label]
        color = COLORS[label]
        ax_full.plot(steps, values, color=color, linewidth=0.6, alpha=0.25)
        ax_full.plot(
            steps, smoothed, color=color, linewidth=1.8,
            label=f"{label}  end {smoothed[-1]:.4f}",
        )
        ax_zoom.plot(
            steps[ZOOM_FROM - 1:], values[ZOOM_FROM - 1:],
            color=color, linewidth=0.6, alpha=0.25,
        )
        ax_zoom.plot(
            steps[ZOOM_FROM - 1:], smoothed[ZOOM_FROM - 1:],
            color=color, linewidth=1.8,
            label=f"{label}  end {smoothed[-1]:.4f}",
        )

    cts = arms["CTS-196"][1]
    bf16 = arms["BF16"][1]
    ax_diff.plot(
        steps[200:], [c - b for c, b in zip(cts[200:], bf16[200:])],
        color=COLORS["CTS-196"], linewidth=1.8,
        label=f"CTS-196 - BF16  end {cts[-1] - bf16[-1]:+.4f}",
    )

    ax_full.set_yscale("log")
    ax_full.set_title(
        f"seed {seed} ({kind}) · total loss, full 8k (thin = per-step, thick = EMA 0.99)",
        fontsize=12,
    )
    ax_full.legend(loc="upper right", frameon=False)

    ax_zoom.set_xlim(ZOOM_FROM, TOTAL_STEPS)
    ax_zoom.set_title(
        f"seed {seed} · steps {ZOOM_FROM:,}-{TOTAL_STEPS:,} (zoom)", fontsize=12
    )
    ax_zoom.legend(loc="lower left", frameon=False)

    ax_diff.axhline(0.0, color="black", linewidth=0.8)
    span = max(abs(c - b) for c, b in zip(cts[200:], bf16[200:]))
    ax_diff.set_ylim(-1.35 * span, 1.35 * span)
    ax_diff.set_title(
        f"seed {seed} · EMA 0.99 difference, CTS-196 - BF16 (from step 200)",
        fontsize=12,
    )
    ax_diff.legend(loc="lower left", frameon=False)

    for ax in axes:
        ax.grid(True, color="#d0d0d0", linewidth=0.6, alpha=0.7)
        ax.set_xlabel("step")
        ax.axvline(RESUME_AT, color="black", linestyle="--", linewidth=0.8, alpha=0.55)
    ax_full.set_ylabel("total loss")
    ax_zoom.set_ylabel("total loss")
    ax_diff.set_ylabel("EMA loss difference")
    ax_full.annotate(
        "resume 4k→8k\n(tail grouped)", xy=(RESUME_AT, ax_full.get_ylim()[0]),
        xytext=(RESUME_AT + 120, ax_full.get_ylim()[0] * 1.6),
        fontsize=8, color="#444444",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    steps = list(range(1, TOTAL_STEPS + 1))
    fig, axes = plt.subplots(2, 3, figsize=(19.5, 10.8))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Grouped order, 4k→8k resume · BF16 vs CTS-196 (196 Linears quantised)\n"
        + COMMON,
        fontsize=15,
    )

    for row, (seed, kind) in enumerate(SEEDS):
        arms = {}
        for label in ("BF16", "CTS-196"):
            values = read_arm(args.root, RUNS[(seed, label)])
            arms[label] = (values, ema(values))
            print(f"seed {seed} {label}: end EMA {arms[label][1][-1]:.4f}")
        plot_row(axes[row], seed, kind, arms, steps)

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / "seed-pairs-bf16-vs-cts196-8k.png"
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"{path} {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
