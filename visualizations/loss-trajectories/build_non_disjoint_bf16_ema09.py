"""Non-disjoint_2va BF16 8k loss trajectories, seeds 42/43/44.

Two sampling families, one panel each, in the top-left style of
disjoint-2va-loss-trajectories-cts-holdout.png: thin per-step loss under a
thick EMA curve, log y. EMA decay is 0.9 (not 0.99).

  anchor / pair-level (nuplan_pair_sampling=True, mode=anchor):
      pt_aligned_bf16_pair_s42
      pt_aligned_bf16_pair_s43
      pt_bf16_pair_s44_f3d652f_20261128   (s44 on the older f3d652f tree;
                                           pt_aligned_bf16_pair_s44 is the
                                           empty failed attempt)
  scene-level (nuplan_pair_sampling=False, historical default):
      pt_ptlr5e5   = seed 42
      pt_bf16_s43  = seed 43
      pt_bf16_s44  = seed 44

All six are BF16, mb 12 x 8 = gbs 96, 8,000 steps, peak lr 5e-5. Defaults
match the box layout; override for a local mirror:

    .plotvenv/bin/python \
      visualizations/loss-trajectories/build_non_disjoint_bf16_ema09.py \
      --lmc-runs /tmp/non-disjoint-bf16/pair \
      --zyc-runs /tmp/non-disjoint-bf16/scene
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


DEFAULT_LMC_RUNS = Path(os.environ.get("LMC_RUNS", "/mnt/sfs_turbo/lmc/runs"))
DEFAULT_ZYC_RUNS = Path(
    os.environ.get("ZYC_RUNS", "/mnt/sfs_turbo/zyc/drivevla-w0-zyc/runs")
)
OUT_DIR = Path(
    os.environ.get("LOSS_OUT_DIR", str(Path(__file__).resolve().parent))
)
EMA_ALPHA = 0.9
TOTAL_STEPS = 8000
SEED_COLORS = {42: "tab:blue", 43: "tab:red", 44: "tab:green"}

# (seed, run dir relative to root)
ANCHOR_RUNS = (
    (42, "pt_aligned_bf16_pair_s42"),
    (43, "pt_aligned_bf16_pair_s43"),
    (44, "pt_bf16_pair_s44_f3d652f_20261128"),
)
SCENE_RUNS = (
    (42, "pt_ptlr5e5"),
    (43, "pt_bf16_s43"),
    (44, "pt_bf16_s44"),
)

# Published tail-20 BF16 loss, extraction self-check.
KNOWN_TAIL20 = {
    ("anchor", 42): 1.402,
    ("anchor", 43): 1.234,
    ("anchor", 44): 1.2565,
    ("scene", 42): 1.225,
    ("scene", 43): 1.305,
    ("scene", 44): 1.389,
}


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


def load_arm(root: Path, family: str, seed: int, run_dir: str) -> tuple:
    values = read_losses(root, run_dir)
    tail20 = sum(values[-20:]) / 20.0
    known = KNOWN_TAIL20[(family, seed)]
    if abs(tail20 - known) > 5e-4:
        raise ValueError(
            f"{family} seed {seed}: tail-20 {tail20:.4f} != published {known:.4f}"
        )
    steps = list(range(1, len(values) + 1))
    return seed, SEED_COLORS[seed], steps, values, ema(values)


def plot_panel(ax, family: str, arms: list, title: str) -> None:
    for seed, color, steps, values, smoothed in arms:
        ax.plot(steps, values, color=color, linewidth=0.5, alpha=0.16)
        ax.plot(
            steps,
            smoothed,
            color=color,
            linewidth=1.8,
            label=f"seed {seed}  end {smoothed[-1]:.4f}",
        )
    ax.set_yscale("log")
    ax.set_xlim(0, TOTAL_STEPS)
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("step")
    ax.set_ylabel("total loss")
    ax.grid(True, color="#d0d0d0", linewidth=0.6, alpha=0.7)
    ax.legend(loc="upper right", frameon=False)


def plot(
    lmc_runs: Path,
    zyc_runs: Path,
    out_dir: Path,
    alpha: float = EMA_ALPHA,
) -> Path:
    anchor_arms = [
        load_arm(lmc_runs, "anchor", seed, run_dir)
        for seed, run_dir in ANCHOR_RUNS
    ]
    scene_arms = [
        load_arm(zyc_runs, "scene", seed, run_dir)
        for seed, run_dir in SCENE_RUNS
    ]

    fig, (ax_anchor, ax_scene) = plt.subplots(1, 2, figsize=(19.5, 6.6))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Non-disjoint_2va BF16 NuPlan loss trajectories · seeds 42 / 43 / 44\n"
        "mb 12 x 8 = gbs 96 · 8,000 steps · peak lr 5e-5 · "
        f"thin = per-step, thick = EMA {alpha:g}",
        fontsize=14,
    )

    plot_panel(
        ax_anchor,
        "anchor",
        anchor_arms,
        "anchor / pair-level (nuplan_pair_sampling=True, mode=anchor)",
    )
    plot_panel(
        ax_scene,
        "scene",
        scene_arms,
        "scene-level (nuplan_pair_sampling=False, historical default)",
    )

    fig.tight_layout(rect=(0, 0, 1, 0.90))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "non-disjoint-bf16-loss-trajectories-ema09.png"
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lmc-runs", type=Path, default=DEFAULT_LMC_RUNS)
    parser.add_argument("--zyc-runs", type=Path, default=DEFAULT_ZYC_RUNS)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--alpha", type=float, default=EMA_ALPHA)
    args = parser.parse_args()
    path = plot(args.lmc_runs, args.zyc_runs, args.out_dir, args.alpha)
    print(f"{path} {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
