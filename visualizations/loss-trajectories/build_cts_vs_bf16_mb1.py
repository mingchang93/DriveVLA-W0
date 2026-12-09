#!/usr/bin/env python3
"""BF16 vs CTS at mb 1 x 8 = gbs 8: the control the CTS family was missing.

Both families: disjoint_2va, data_seed=42, mb 1 x 8 = gbs 8, STEPS=8000 +
STOP_AT_STEP=4000 (4,000 steps on the 8k LR schedule), pair budget 64,000,
model_seed = pair-order seed. The only difference is the quantisation recipe.

    RUN_ROOT=/mnt/sfs_turbo .plotvenv/bin/python build_cts_vs_bf16_mb1.py

RUN_ROOT must contain
  lmc/runs/night_20261130/pt_cts_mb1_2va_20261130_s<seed>/train.log
  lmc/runs/bf16mb1_20261201/pt_bf16_mb1_2va_20261201_s<seed>/train.log
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RUN_ROOT = Path(os.environ.get("RUN_ROOT", "/mnt/sfs_turbo"))
OUT = Path(os.environ.get("LOSS_OUT", HERE / "cts-vs-bf16-mb1.png"))
ALPHA = 0.99
STEPS = 4000
SEEDS = ("42", "43", "44")
COLORS = {"42": "tab:blue", "43": "tab:red", "44": "tab:green"}


def paths(seed: str) -> dict[str, Path]:
    return {
        "bf16": (RUN_ROOT / "lmc/runs/bf16mb1_20261201"
                 / f"pt_bf16_mb1_2va_20261201_s{seed}/train.log"),
        "cts": (RUN_ROOT / "lmc/runs/night_20261130"
                / f"pt_cts_mb1_2va_20261130_s{seed}/train.log"),
    }


def read_losses(path: Path) -> list[float]:
    values = [float(v) for v in re.findall(r"\{'loss':\s*([0-9.eE+-]+),",
                                           path.read_text(errors="ignore"))]
    return values[:STEPS]


def ema(values: list[float], alpha: float = ALPHA) -> list[float]:
    out: list[float] = []
    current = values[0]
    for value in values:
        current = alpha * current + (1.0 - alpha) * value
        out.append(current)
    return out


def main() -> None:
    """One subfigure per seed: bf16 vs CTS on the same axes, so the pairing is
    visible rather than six curves stacked in one panel."""
    fig, axes = plt.subplots(1, 3, figsize=(24, 6), sharey=True)
    fig.patch.set_facecolor("white")
    fig.suptitle("NuPlan pretraining · mb 1 × 8 = gbs 8 · disjoint 2VA · "
                 "first 4,000 of 8,000 steps · BF16 (solid) vs HiF8 CTS (dashed)",
                 fontsize=14)

    ends: dict[str, dict[str, float]] = {"bf16": {}, "cts": {}}
    for ax, seed in zip(axes, SEEDS):
        for recipe, path in paths(seed).items():
            values = read_losses(path)
            smoothed = ema(values)
            ends[recipe][seed] = smoothed[-1]
            steps = list(range(1, len(values) + 1))
            style = (dict(linewidth=2.2) if recipe == "bf16"
                     else dict(linewidth=1.8, linestyle="--"))
            ax.plot(steps, values, color="tab:" + ("blue" if recipe == "bf16"
                                                   else "orange"),
                    linewidth=0.45, alpha=0.13,
                    linestyle="-" if recipe == "bf16" else ":")
            ax.plot(steps, smoothed, color="tab:" + ("blue" if recipe == "bf16"
                                                     else "orange"),
                    label=f"{recipe}  EMA end {smoothed[-1]:.4f}", **style)

        d = ends["cts"][seed] - ends["bf16"][seed]
        ax.set_title(f"seed {seed}   ·   CTS − BF16 = {d:+.4f} nats",
                     fontsize=12)
        ax.set_yscale("log")
        ax.set_xlim(1, STEPS)
        ax.set_xlabel("step")
        ax.grid(True, color="#d0d0d0", linewidth=0.6, alpha=0.7)
        ax.legend(loc="upper right", frameon=False, fontsize=9)
    axes[0].set_ylabel("total loss")

    for recipe in ("bf16", "cts"):
        vals = list(ends[recipe].values())
        print(f"{recipe}: " + "  ".join(f"s{s} {v:.4f}" for s, v in
                                        ends[recipe].items())
              + f"   mean {sum(vals)/len(vals):.4f}   spread "
              f"{max(vals)-min(vals):.4f} nats")

    fig.tight_layout(rect=(0, 0, 1, 0.92))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    main()
