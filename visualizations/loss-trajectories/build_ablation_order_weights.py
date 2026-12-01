#!/usr/bin/env python3
"""Plot the DTS-196/i200 order-vs-weights ablation: one knob at a time, then both.

Panel 1 = vary model seed (42/43/44) with pair order fixed at 42.
Panel 2 = vary pair order (42/43/44) with model seed fixed at 42.
Panel 3 = the diagonal (seed = order), from the two probe arms plus (42,42).

All cells share the (42,42) cell, which is the 11-29 8k arm truncated to its
first 4,000 steps -- same data stream (pair budget 768,000), same init, same LR
schedule (max_steps=8000), so the truncation is a genuine prefix.

    RUN_ROOT=/mnt/sfs_turbo .plotvenv/bin/python \
        visualizations/loss-trajectories/build_ablation_order_weights.py

RUN_ROOT must contain
  lmc/runs/night_20261130/pt_dts196_i200_abl_20261130_s<seed>_o<order>/train.log
  lmc/runs/night_20261130/pt_dts196_i200_probe_20261130_s<seed>/train.log
  zyc/drivevla-w0-zyc/runs/pt_dts196_i200_disjoint2va_20261129_s42/train.log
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
OUT = Path(os.environ.get("LOSS_OUT", HERE / "ablation-order-weights.png"))
ALPHA = 0.99
STEPS = 4000
SEEDS = ("42", "43", "44")
COLORS = {"42": "tab:blue", "43": "tab:red", "44": "tab:green"}


def abl_log(seed: str, order: str) -> Path:
    if seed == "42" and order == "42":
        return (RUN_ROOT / "zyc/drivevla-w0-zyc/runs"
                / "pt_dts196_i200_disjoint2va_20261129_s42/train.log")
    return (RUN_ROOT / "lmc/runs/night_20261130"
            / f"pt_dts196_i200_abl_20261130_s{seed}_o{order}/train.log")


def probe_log(seed: str) -> Path:
    return (RUN_ROOT / "lmc/runs/night_20261130"
            / f"pt_dts196_i200_probe_20261130_s{seed}/train.log")


def read_losses(path: Path, limit: int = STEPS) -> list[float]:
    values = [float(v) for v in re.findall(r"\{'loss':\s*([0-9.eE+-]+),",
                                           path.read_text(errors="ignore"))]
    return values[:limit]


def ema(values: list[float], alpha: float = ALPHA) -> list[float]:
    out: list[float] = []
    current = values[0]
    for value in values:
        current = alpha * current + (1.0 - alpha) * value
        out.append(current)
    return out


def panel(ax, cells, title):
    """cells: [(label, seed_for_colour, loss_values)]"""
    ends = {}
    for label, colour_key, values in cells:
        steps = list(range(1, len(values) + 1))
        smoothed = ema(values)
        ends[label] = smoothed[-1]
        ax.plot(steps, values, color=COLORS[colour_key], linewidth=0.5,
                alpha=0.14)
        ax.plot(steps, smoothed, color=COLORS[colour_key], linewidth=1.8,
                label=f"{label}  (EMA end {smoothed[-1]:.4f})")
    spread = max(ends.values()) - min(ends.values())
    ax.set_yscale("log")
    ax.set_xlim(1, STEPS)
    ax.set_title(f"{title}   ·   end-EMA spread {spread:.4f} nats",
                 fontsize=12)
    ax.grid(True, color="#d0d0d0", linewidth=0.6, alpha=0.7)
    ax.set_xlabel("step")
    ax.set_ylabel("total loss")
    ax.legend(loc="upper right", frameon=False)
    return spread


def main() -> None:
    # Left: weights vary, order fixed at 42.
    weights_axis = [
        (f"seed {s} · order 42", s, read_losses(abl_log(s, "42")))
        for s in SEEDS
    ]
    # Right: order varies, weights fixed at 42.
    # colour by the order value here, not by the (fixed) seed, otherwise all
    # three curves draw blue and the axis becomes unreadable
    order_axis = [
        (f"seed 42 · order {o}", o, read_losses(abl_log("42", o)))
        for o in SEEDS
    ]
    # Diagonal cells: (43,43) and (44,44) come from the probe arms; (42,42) is
    # the reference. The probe writers only observe, so these are the plain
    # DTS arms for this recipe.
    diagonal = [
        ("seed 42 · order 42", "42", read_losses(abl_log("42", "42"))),
        (f"seed 43 · order 43", "43", read_losses(probe_log("43"))),
        (f"seed 44 · order 44", "44", read_losses(probe_log("44"))),
    ]

    fig, (ax_w, ax_o, ax_d) = plt.subplots(1, 3, figsize=(24.5, 6.4),
                                           sharey=True)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "NuPlan pretraining · HiF8 DTS-196 / interval 200 · disjoint 2VA · "
        "mb 12 × 8 = gbs 96 · first 4,000 of 8,000 steps",
        fontsize=14,
    )

    sw = panel(ax_w, weights_axis,
               "vary weights (model seed), pair order fixed at 42")
    so = panel(ax_o, order_axis,
               "vary pair order, model seed fixed at 42")

    sd = panel(ax_d, diagonal, "diagonal: seed = order (both vary)")

    ax_w.text(0.02, 0.06,
              f"weights axis {sw:.4f} nats · order axis {so:.4f} nats · "
              f"diagonal {sd:.4f} nats",
              transform=ax_w.transAxes, fontsize=10, color="#444444")

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(OUT)
    print(f"weights axis spread {sw:.4f} nats; order axis spread {so:.4f} nats; "
          f"diagonal spread {sd:.4f} nats")
    for label, _, values in weights_axis + order_axis + diagonal:
        print(f"{label}: n={len(values)} ema_end={ema(values)[-1]:.4f}")


if __name__ == "__main__":
    main()
