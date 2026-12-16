"""BF16 nuPlan pretrain -> NAVSIM SFT: BF16 vs HiF8-168 loss trajectories.

Both SFT arms initialise from the same BF16 nuPlan pretrain checkpoint
(`pt_ptlr5e5`, 8,000 steps), so the only difference is the SFT precision:

    BF16      nuPlan pt_ptlr5e5 -> NAVSIM sft_ptlr5e5          4,000 steps
    HiF8-168  nuPlan pt_ptlr5e5 -> NAVSIM sft_bfpt5e5_cts168sft 4,000 steps

Same style as grouped-vs-ungrouped-bf16-s43.png: full run (thin per-step +
thick EMA 0.99), a tail zoom, and the EMA difference of HiF8-168 against BF16
from step 200.

Root layout mirrors the box (override with --root or LOSS_ROOT):

    RUNS/<run_dir>/train.log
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
    os.environ.get(
        "LOSS_ROOT", "/mnt/sfs_turbo/zyc/drivevla-w0-zyc/runs"
    )
)
OUT_DIR = Path(
    os.environ.get("LOSS_OUT_DIR", str(Path(__file__).resolve().parent))
)
EMA_ALPHA = 0.99
STEPS = 4000
ZOOM_FROM = 2500
DIFF_FROM = 200
SLUG = "navsim-sft-bf16pt-bf16-vs-hif8-168"

TITLE = (
    "BF16 nuPlan pretrain -> NAVSIM 2VA SFT · "
    "BF16 vs HiF8-168 (168 Linears, CTS)\n"
    "both arms init from pt_ptlr5e5 · Qwen3-VL-2B · mb 6 x 8 = gbs 48 · "
    "4,000 steps · lr 1e-5, warmup 200 · seed 42"
)

# (label, color, run_dir) -- first arm is the reference.
ARMS = (
    ("BF16", "tab:blue", "sft_ptlr5e5"),
    ("HiF8-168", "tab:red", "sft_bfpt5e5_cts168sft"),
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
    if len(values) != STEPS:
        raise ValueError(
            f"{path}: expected {STEPS} loss points, found {len(values)}"
        )
    return values


def ema(values: list[float], alpha: float = EMA_ALPHA) -> list[float]:
    smoothed: list[float] = []
    acc = values[0]
    for value in values:
        acc = alpha * acc + (1.0 - alpha) * value
        smoothed.append(acc)
    return smoothed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    steps = list(range(1, STEPS + 1))
    arms = []
    for label, color, run_dir in ARMS:
        values = read_losses(args.root, run_dir)
        arms.append((label, color, values, ema(values)))

    fig, (ax_full, ax_zoom, ax_diff) = plt.subplots(1, 3, figsize=(19.5, 5.6))
    fig.patch.set_facecolor("white")
    fig.suptitle(TITLE, fontsize=15)

    for label, color, values, smoothed in arms:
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

    ax_zoom.set_xlim(ZOOM_FROM, STEPS)
    ax_zoom.set_title(
        f"total loss, steps {ZOOM_FROM:,}-{STEPS:,} (zoom)", fontsize=12
    )
    ax_zoom.legend(loc="lower left", frameon=False)

    reference = arms[0][3]
    for label, color, _values, smoothed in arms[1:]:
        ax_diff.plot(
            steps[DIFF_FROM:],
            [
                value - ref
                for value, ref in zip(
                    smoothed[DIFF_FROM:], reference[DIFF_FROM:]
                )
            ],
            color=color,
            linewidth=1.8,
            label=f"{label} - {arms[0][0]}",
        )
    ax_diff.axhline(0.0, color="black", linewidth=0.8)
    span = max(
        (max(abs(v) for v in line.get_ydata()) for line in ax_diff.lines),
        default=0.0,
    )
    ax_diff.set_ylim(-1.35 * span, 1.35 * span)
    ax_diff.set_title(
        f"EMA 0.99 difference vs {arms[0][0]} (from step {DIFF_FROM})",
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
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / f"{SLUG}.png"
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    for label, _color, values, smoothed in arms:
        print(f"{label:>8}  raw end {values[-1]:.4f}  EMA.99 end {smoothed[-1]:.4f}")
    reference = arms[0][3]
    for label, _color, _values, smoothed in arms[1:]:
        delta = smoothed[-1] - reference[-1]
        print(
            f"{label} - {arms[0][0]}: "
            f"{delta:+.4f} nats ({100 * delta / reference[-1]:+.3f} %)"
        )
    print(f"{path} {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
