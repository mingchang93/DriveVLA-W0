"""Ungrouped BF16 4k loss trajectories, six seeds (42/43/44/45/47/50).

Two panels: the full 0-4000 run in the style of the top-left "total training
loss, full run" panel of disjoint-2va-loss-trajectories-cts-holdout.png
(thin per-step loss under a thick EMA curve, log y), plus a zoom on the last
1,000 steps (3,000-4,000). The EMA decay here is 0.9 (not the 0.99 used in
the three-panel figures), since the request is the 4k ungrouped BF16
trajectory comparison at alpha=0.9.

Seeds 42/43/44 were the 2026-12-03 runs, later resumed 4k->8k on 2026-12-05;
their 0-4000 series lives in the rotated attempt log, not train.log. Seeds
45/47/50 ran 4k only on 2026-12-05.

Defaults mirror the box layout; override with --root (or LOSS_ROOT) against a
local copy:

    .plotvenv/bin/python \
      visualizations/loss-trajectories/build_ungrouped_bf16_4k_ema09.py \
      --root /tmp/ungrouped-bf16-4k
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
EMA_ALPHA = 0.9
TOTAL_STEPS = 4000
ZOOM_FROM = 3000

# (seed, color, run dir relative to root, log name)
ARMS = (
    (
        42,
        "tab:blue",
        "bf16mb12_20261203/pt_bf16_mb12_2va_20261203_s42_o42",
        "train.log.attempt-20261205_012940",
    ),
    (
        43,
        "tab:red",
        "bf16mb12_20261203/pt_bf16_mb12_2va_20261203_s43_o43",
        "train.log.attempt-20261205_105143",
    ),
    (
        44,
        "tab:green",
        "bf16mb12_20261203/pt_bf16_mb12_2va_20261203_s44_o44",
        "train.log.attempt-20261205_050813",
    ),
    (
        45,
        "tab:orange",
        "bf16mb12_20261205/pt_bf16_mb12_2va_20261205_s45_o45",
        "train.log",
    ),
    (
        47,
        "tab:purple",
        "bf16mb12_20261205/pt_bf16_mb12_2va_20261205_s47_o47",
        "train.log",
    ),
    (
        50,
        "tab:brown",
        "bf16mb12_20261205/pt_bf16_mb12_2va_20261205_s50_o50",
        "train.log",
    ),
)

# Published BF16 4k EMA 0.99 at step 4000, extraction self-check.
KNOWN_EMA099 = {42: 1.5014, 43: 1.4103, 44: 1.5139, 45: 1.3922, 47: 1.4069, 50: 1.3915}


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


def plot(root: Path, out_dir: Path, alpha: float = EMA_ALPHA) -> Path:
    arms = []
    for seed, color, run_dir, log_name in ARMS:
        values = read_losses(root, run_dir, log_name)
        steps = list(range(1, len(values) + 1))
        check = ema(values, 0.99)[-1]
        known = KNOWN_EMA099[seed]
        if abs(check - known) > 5e-4:
            raise ValueError(
                f"seed {seed}: EMA 0.99 end {check:.4f} != published {known:.4f}"
            )
        arms.append((seed, color, steps, values, ema(values, alpha)))

    fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(19.5, 6.8))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Ungrouped BF16 NuPlan loss trajectories · seeds 42 / 43 / 44 / 45 / 47 / 50\n"
        "mb 12 x 8 = gbs 96 · disjoint 2VA, data_seed 42, 768k pair set · "
        f"4,000 of 8,000 steps · thin = per-step, thick = EMA {alpha:g}",
        fontsize=13.5,
    )

    for seed, color, steps, values, smoothed in arms:
        ax_full.plot(steps, values, color=color, linewidth=0.5, alpha=0.16)
        ax_full.plot(
            steps,
            smoothed,
            color=color,
            linewidth=1.8,
            label=f"seed {seed}  end {smoothed[-1]:.4f}",
        )
        ax_zoom.plot(
            steps[ZOOM_FROM - 1 :],
            values[ZOOM_FROM - 1 :],
            color=color,
            linewidth=0.5,
            alpha=0.16,
        )
        ax_zoom.plot(
            steps[ZOOM_FROM - 1 :],
            smoothed[ZOOM_FROM - 1 :],
            color=color,
            linewidth=1.8,
            label=f"seed {seed}  end {smoothed[-1]:.4f}",
        )

    ax_full.set_yscale("log")
    ax_full.set_xlim(0, TOTAL_STEPS)
    ax_full.set_title(
        f"total training loss, full run (thin = per-step, thick = EMA {alpha:g})",
        fontsize=12,
    )
    ax_full.legend(loc="upper right", frameon=False)

    ax_zoom.set_xlim(ZOOM_FROM, TOTAL_STEPS)
    ax_zoom.set_title(
        f"total training loss, last 1k steps "
        f"({ZOOM_FROM:,}-{TOTAL_STEPS:,}, zoom)",
        fontsize=12,
    )
    ax_zoom.legend(loc="lower left", frameon=False)

    for ax in (ax_full, ax_zoom):
        ax.set_xlabel("step")
        ax.set_ylabel("total loss")
        ax.grid(True, color="#d0d0d0", linewidth=0.6, alpha=0.7)

    fig.tight_layout(rect=(0, 0, 1, 0.90))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "ungrouped-bf16-4k-loss-trajectories-ema09.png"
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--alpha", type=float, default=EMA_ALPHA)
    args = parser.parse_args()
    path = plot(args.root, args.out_dir, args.alpha)
    print(f"{path} {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
