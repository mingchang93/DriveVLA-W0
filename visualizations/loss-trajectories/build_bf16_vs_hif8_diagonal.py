#!/usr/bin/env python3
"""BF16 vs HiF8 diagonal over the first 4,000 steps of the same recipe.

Both families are disjoint_2va, data_seed=42, mb 12 x 8 = gbs 96, 8,000 steps,
model_seed = pair-order seed. The 11-29/11-28 arms ran the full 8k; the 11-30
arms stopped at 4,000 with max_steps=8000, so both are read over steps 1-4,000
and the LR schedule matches.

Question it answers: is the ~0.1 nats spread seen in the HiF8 ablation a
quantisation artefact or just seed noise? The bf16 family has the same seeds and
the same data pipeline, so its diagonal spread is the seed-noise floor.

    RUN_ROOT=/mnt/sfs_turbo .plotvenv/bin/python build_bf16_vs_hif8_diagonal.py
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
OUT = Path(os.environ.get("LOSS_OUT", HERE / "bf16-vs-hif8-diagonal.png"))
ALPHA = 0.99
STEPS = 4000
SEEDS = ("42", "43", "44")
COLORS = {"42": "tab:blue", "43": "tab:red", "44": "tab:green"}


def logs(seed: str) -> dict[str, Path]:
    # seed 42's HiF8 diagonal cell is the 11-29 8k arm (no probe run for it);
    # seeds 43/44 are the two probe arms from the night queue.
    if seed == "42":
        hif8 = (RUN_ROOT / "zyc/drivevla-w0-zyc/runs"
                / "pt_dts196_i200_disjoint2va_20261129_s42/train.log")
    else:
        hif8 = (RUN_ROOT / "lmc/runs/night_20261130"
                / f"pt_dts196_i200_probe_20261130_s{seed}/train.log")
    return {
        "bf16": RUN_ROOT / f"lmc/runs/pt_bf16_holdout_20261128_s{seed}/train.log",
        "hif8": hif8,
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
    fig, ax = plt.subplots(figsize=(11, 6))
    fig.patch.set_facecolor("white")
    ax.set_title("BF16 vs HiF8 DTS-196/i200 · disjoint 2VA · gbs 96 · "
                 "first 4,000 steps · e-m = EMA 0.99", fontsize=13)

    ends: dict[str, dict[str, float]] = {"bf16": {}, "hif8": {}}
    for seed in SEEDS:
        for recipe, path in logs(seed).items():
            values = read_losses(path)
            smoothed = ema(values)
            ends[recipe][seed] = smoothed[-1]
            steps = list(range(1, len(values) + 1))
            ax.plot(steps, values, color=COLORS[seed], linewidth=0.4,
                    alpha=0.10, linestyle="-" if recipe == "bf16" else ":")
            ax.plot(steps, smoothed, color=COLORS[seed],
                    linewidth=1.8 if recipe == "hif8" else 2.4,
                    linestyle="-" if recipe == "bf16" else "--",
                    label=f"{recipe} s{seed}  (EMA end {smoothed[-1]:.4f})")

    for recipe in ("bf16", "hif8"):
        vals = list(ends[recipe].values())
        spread = max(vals) - min(vals)
        print(f"{recipe}: " + "  ".join(f"s{s} {v:.4f}" for s, v in
                                        ends[recipe].items())
              + f"   spread {spread:.4f} nats")
        ax.text(0.02, 0.10 if recipe == "bf16" else 0.05,
                f"{recipe} diagonal spread {spread:.4f} nats",
                transform=ax.transAxes, fontsize=10, color="#444444")

    ax.set_yscale("log")
    ax.set_xlim(1, STEPS)
    ax.set_xlabel("step")
    ax.set_ylabel("total loss")
    ax.grid(True, color="#d0d0d0", linewidth=0.6, alpha=0.7)
    ax.legend(loc="upper right", frameon=False, fontsize=9, ncol=2)

    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    main()
