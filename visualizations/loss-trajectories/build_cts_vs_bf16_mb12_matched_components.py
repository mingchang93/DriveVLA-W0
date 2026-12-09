#!/usr/bin/env python3
"""CTS-196 vs BF16 at mb 12, matched cells, action and ROSS losses split.

Same style as cts-vs-bf16-mb12-matched.png, but the logging separates
``action_loss`` (LM/action term, the one that drifts) from ``ross_loss``
(the denoiser term). Two rows: action on top, ROSS below.

    RUN_ROOT=/mnt/sfs_turbo .plotvenv/bin/python build_cts_vs_bf16_mb12_matched_components.py
"""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RUN_ROOT = Path(os.environ.get("RUN_ROOT", "/mnt/sfs_turbo"))
OUT = Path(os.environ.get("LOSS_OUT", HERE / "cts-vs-bf16-mb12-matched-components.png"))
EMA_ALPHA = 0.99
STEPS = 4000
PLOT_FROM = 400
SEEDS = ("42", "43", "44")

CTS_DIR = "cts_mb12_20261202/pt_cts196_mb12_ds42_s{seed}_o{seed}/train.log"
BF16_DIR = "bf16mb12_20261203/pt_bf16_mb12_2va_20261203_s{seed}_o{seed}/train.log"

LABELS = {"bf16": "BF16", "cts": "CTS-196"}
COLORS = {"bf16": "tab:gray", "cts": "tab:blue"}


def read_components(path: Path, limit: int) -> dict[str, list[float]]:
    if not path.exists():
        raise FileNotFoundError(f"missing log: {path}")
    text = path.read_text(errors="ignore")
    action = [float(v) for v in re.findall(r"'action_loss':\s*([0-9.eE+-]+),", text)]
    ross = [float(v) for v in re.findall(r"'ross_loss':\s*([0-9.eE+-]+)", text)]
    if len(action) < limit or len(ross) < limit:
        raise ValueError(f"{path}: expected >= {limit} component points, found {len(action)}/{len(ross)}")
    return {"action": action[:limit], "ross": ross[:limit]}


def ema(values: list[float], alpha: float = EMA_ALPHA) -> list[float]:
    acc = values[0]
    out = []
    for v in values:
        acc = alpha * acc + (1.0 - alpha) * v
        out.append(acc)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", type=Path, default=RUN_ROOT)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    runs = args.run_root / "lmc" / "runs"

    fig, axes = plt.subplots(2, 3, figsize=(19.5, 8.8), sharex=True, sharey="row")
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "CTS-196 vs BF16, matched seed/order · components split · mb 12 x 8 = gbs 96 · "
        "disjoint 2VA · holdout=0\n"
        "top = action_loss (LM/action term) · bottom = ross_loss (denoiser) · "
        "steps 400-4,000 · thin = per-step, thick = EMA 0.99",
        fontsize=15,
    )
    steps = list(range(PLOT_FROM, STEPS + 1))
    rows = ("action", "ross")

    for col, seed in enumerate(SEEDS):
        logs = {
            "bf16": runs / BF16_DIR.format(seed=seed),
            "cts": runs / CTS_DIR.format(seed=seed),
        }
        series = {k: read_components(p, STEPS) for k, p in logs.items()}

        for row, comp in enumerate(rows):
            ax = axes[row][col]
            for key in ("bf16", "cts"):
                raw = series[key][comp]
                ax.plot(steps, raw[PLOT_FROM - 1:], color=COLORS[key], linewidth=0.5, alpha=0.12)
                ax.plot(steps, ema(raw)[PLOT_FROM - 1:], color=COLORS[key], linewidth=1.8, label=LABELS[key])

            ends = {k: ema(series[k][comp])[-1] for k in series}
            d = sum(c - b for c, b in zip(series["cts"][comp][-500:], series["bf16"][comp][-500:])) / 500
            print(f"seed {seed}/{seed} {comp:6s}: bf16 {ends['bf16']:.5f}  cts {ends['cts']:.5f}  "
                  f"d_nats(last500) {d:+.5f}")

            ax.text(
                0.97, 0.97,
                "\n".join([
                    f"bf16 {ends['bf16']:.5f}",
                    f"cts  {ends['cts']:.5f}  {(ends['cts'] - ends['bf16']) / ends['bf16']:+.2%}",
                ]),
                transform=ax.transAxes, ha="right", va="top", fontsize=8.5, family="monospace",
                bbox={"facecolor": "white", "edgecolor": "#c0c0c0", "alpha": 0.9},
            )
            if row == 0:
                d_act = sum(c - b for c, b in zip(series["cts"]["action"][-500:], series["bf16"]["action"][-500:])) / 500
                d_ross = sum(c - b for c, b in zip(series["cts"]["ross"][-500:], series["bf16"]["ross"][-500:])) / 500
                ax.set_title(
                    f"seed {seed}/{seed} · Δ last-500 nats: action {d_act:+.4f} · ROSS {d_ross:+.4f}",
                    fontsize=11.5,
                )
            if row == 1:
                ax.set_xlabel("step")
                ax.set_xlim(PLOT_FROM, STEPS)
            ax.legend(loc="lower left", frameon=False, fontsize=9)
            ax.grid(True, color="#d0d0d0", linewidth=0.6, alpha=0.7)

    axes[0][0].set_ylabel("action loss")
    axes[1][0].set_ylabel("ROSS loss")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
