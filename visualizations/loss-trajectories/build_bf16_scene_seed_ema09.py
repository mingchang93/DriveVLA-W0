"""Scene-level BF16 NuPlan pretrain loss trajectories, seeds 42/43/44.

pt_ptlr5e5 = seed 42, pt_bf16_s43 = 43, pt_bf16_s44 = 44; all 8,000 steps,
gbs 96, peak lr 5e-5, non-disjoint scene-level sampling. Thin = per-step
loss, thick = EMA 0.9, log y.

    .plotvenv/bin/python \
      visualizations/loss-trajectories/build_bf16_scene_seed_ema09.py \
      --root /tmp/non-disjoint-bf16/scene
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


DEFAULT_ROOT = Path(os.environ.get("LOSS_ROOT", "/mnt/sfs_turbo/zyc/drivevla-w0-zyc/runs"))
OUT_DIR = Path(os.environ.get("LOSS_OUT_DIR", str(Path(__file__).resolve().parent)))
EMA_ALPHA = 0.9
TOTAL_STEPS = 8000
ZOOM_FROM = 7000

ARMS = (
    (42, "tab:blue", "pt_ptlr5e5"),
    (43, "tab:red", "pt_bf16_s43"),
    (44, "tab:green", "pt_bf16_s44"),
)

# Published tail-20 BF16 loss, extraction self-check.
KNOWN_TAIL20 = {42: 1.225, 43: 1.305, 44: 1.389}


def read_losses(root: Path, run_dir: str) -> list[float]:
    path = root / run_dir / "train.log"
    if not path.exists():
        raise FileNotFoundError(f"missing log: {path}")
    values = [
        float(v)
        for v in re.findall(r"\{'loss':\s*([0-9.eE+-]+),", path.read_text(errors="ignore"))
    ]
    if len(values) != TOTAL_STEPS:
        raise ValueError(f"{path}: expected {TOTAL_STEPS} loss points, found {len(values)}")
    return values


def ema(values: list[float], alpha: float = EMA_ALPHA) -> list[float]:
    acc = values[0]
    out = []
    for value in values:
        acc = alpha * acc + (1.0 - alpha) * value
        out.append(acc)
    return out


def plot(root: Path, out_dir: Path, alpha: float = EMA_ALPHA) -> Path:
    fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(19.5, 6.8))
    fig.patch.set_facecolor("white")
    for seed, color, run_dir in ARMS:
        values = read_losses(root, run_dir)
        tail20 = sum(values[-20:]) / 20.0
        if abs(tail20 - KNOWN_TAIL20[seed]) > 5e-4:
            raise ValueError(
                f"seed {seed}: tail-20 {tail20:.4f} != published {KNOWN_TAIL20[seed]:.4f}"
            )
        steps = list(range(1, len(values) + 1))
        smoothed = ema(values, alpha)
        label = f"seed {seed} ({run_dir})  end {smoothed[-1]:.4f}"
        ax_full.plot(steps, values, color=color, linewidth=0.5, alpha=0.16)
        ax_full.plot(steps, smoothed, color=color, linewidth=1.8, label=label)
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
            label=label,
        )

    fig.suptitle(
        "BF16 NuPlan pretrain loss trajectories · scene-level · seeds 42 / 43 / 44\n"
        "mb 12 x 8 = gbs 96 · 8,000 steps · peak lr 5e-5 · "
        f"thin = per-step, thick = EMA {alpha:g}",
        fontsize=13.5,
    )
    ax_full.set_yscale("log")
    ax_full.set_xlim(0, TOTAL_STEPS)
    ax_full.set_title("total training loss, full run", fontsize=12)
    ax_full.legend(loc="upper right", frameon=False)

    ax_zoom.set_xlim(ZOOM_FROM, TOTAL_STEPS)
    ax_zoom.set_title(
        f"last 1k steps ({ZOOM_FROM:,}-{TOTAL_STEPS:,}, zoom)", fontsize=12
    )
    ax_zoom.legend(loc="lower left", frameon=False)

    for ax in (ax_full, ax_zoom):
        ax.set_xlabel("step")
        ax.set_ylabel("total loss")
        ax.grid(True, color="#d0d0d0", linewidth=0.6, alpha=0.7)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "bf16-scene-seed-loss-trajectories-ema09.png"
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
