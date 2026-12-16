"""Band-2 s43 8k: BF16 vs CTS-168 loss trajectories.

The two 8k pretrain checkpoints used as the NAVSIM SFT inits:
  BF16     band_20261213/pt_bf16_mb12_band2_s43_o43
  CTS-168  precision_20261214/pt_cts168_mb12_band2_s43_o43

Same three-panel style as band2-match-o{42,43,44}-bf16-vs-cts*.png: full run
(thin per-step + thick EMA 0.99, log y), a zoom on the tail, and the EMA 0.99
difference (CTS-168 - BF16) from step 200.

Losses are read from trainer_state.json log_history (steps 1..8000). Defaults
mirror the box layout; override with --root for a local copy:

    .plotvenv/bin/python \
      visualizations/loss-trajectories/build_band2_8k_bf16_vs_cts168_s43.py \
      --root /tmp/band2_match_20261215
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


DEFAULT_ROOT = Path(os.environ.get("LOSS_ROOT", "/mnt/sfs_turbo/lmc/runs"))
OUT_DIR = Path(
    os.environ.get("LOSS_OUT_DIR", str(Path(__file__).resolve().parent))
)
EMA_ALPHA = 0.99
TOTAL_STEPS = 8000
ZOOM_FROM = 5000

BF16_DIR = "band_20261213/pt_bf16_mb12_band2_s43_o43"
CTS_DIR = "precision_20261214/pt_cts168_mb12_band2_s43_o43"

BF16_PDMS = 0.638697
CTS_PDMS = 0.630253


def read_losses(root: Path, run_dir: str) -> tuple[list[int], list[float]]:
    path = root / run_dir / "trainer_state.json"
    if not path.exists():
        raise FileNotFoundError(f"missing trainer_state.json: {path}")
    state = json.loads(path.read_text())
    by_step = {
        int(entry["step"]): float(entry["loss"])
        for entry in state["log_history"]
        if "loss" in entry and 1 <= int(entry["step"]) <= TOTAL_STEPS
    }
    if sorted(by_step) != list(range(1, TOTAL_STEPS + 1)):
        raise ValueError(
            f"{path}: expected steps 1..{TOTAL_STEPS}, "
            f"found {len(by_step)} values"
        )
    steps = list(range(1, TOTAL_STEPS + 1))
    return steps, [by_step[step] for step in steps]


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

    bf_steps, bf_values = read_losses(args.root, BF16_DIR)
    cts_steps, cts_values = read_losses(args.root, CTS_DIR)
    bf_ema = ema(bf_values)
    cts_ema = ema(cts_values)

    bf_end = bf_ema[-1]
    cts_end = cts_ema[-1]
    delta = cts_end - bf_end
    rel = delta / bf_end

    fig, (ax_full, ax_zoom, ax_diff) = plt.subplots(1, 3, figsize=(19.5, 5.6))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Band-2 s43 · BF16 vs CTS-168 "
        "(168 Linears, 28 o_proj kept in bf16; 8k pretrain)\n"
        "mb 12 x 8 = gbs 96 · disjoint 2VA, data_seed 42, 768k pair set · "
        "8,000 steps, 8k LR horizon\n"
        f"EMA 0.99 @8k end: BF16 {bf_end:.4f} · CTS-168 {cts_end:.4f} "
        f"({delta:+.5f} nats, {rel * 100:+.3f} % rel) · "
        f"PDMS @8k: BF16 {BF16_PDMS:.4f} · CTS-168 {CTS_PDMS:.4f} "
        f"({(CTS_PDMS - BF16_PDMS) * 100:+.2f} pd)",
        fontsize=13.5,
    )

    arms = (
        ("BF16 band 2", "tab:blue", bf_steps, bf_values, bf_ema),
        ("CTS-168 band 2", "tab:red", cts_steps, cts_values, cts_ema),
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
        zoom_mask = [i for i, step in enumerate(steps) if step >= ZOOM_FROM]
        ax_zoom.plot(
            [steps[i] for i in zoom_mask],
            [values[i] for i in zoom_mask],
            color=color,
            linewidth=0.6,
            alpha=0.25,
        )
        ax_zoom.plot(
            [steps[i] for i in zoom_mask],
            [smoothed[i] for i in zoom_mask],
            color=color,
            linewidth=1.8,
            label=f"{label}  end {smoothed[-1]:.4f}",
        )

    ax_full.set_yscale("log")
    ax_full.set_title(
        "total loss, full run (thin = per-step, thick = EMA 0.99)", fontsize=12
    )
    ax_full.legend(loc="upper right", frameon=False)

    ax_zoom.set_xlim(ZOOM_FROM, TOTAL_STEPS)
    ax_zoom.set_title(
        f"total loss, steps {ZOOM_FROM:,}-{TOTAL_STEPS:,} (zoom)", fontsize=12
    )
    ax_zoom.legend(loc="lower left", frameon=False)

    diff_x = bf_steps[199:]
    diff = [cts_ema[i] - bf_ema[i] for i in range(199, TOTAL_STEPS)]
    ax_diff.plot(
        diff_x,
        diff,
        color="tab:red",
        linewidth=1.8,
        label=f"CTS-168 band 2 - BF16 band 2  end {diff[-1]:+.5f} nats",
    )
    ax_diff.axhline(0.0, color="black", linewidth=0.8)
    span = max(abs(value) for value in diff)
    span = max(span, 1e-5)
    ax_diff.set_ylim(-1.35 * span, 1.35 * span)
    ax_diff.set_title(
        "EMA 0.99 difference vs BF16 band 2 (from step 200)", fontsize=12
    )
    ax_diff.legend(loc="lower left", frameon=False)

    for ax in (ax_full, ax_zoom, ax_diff):
        ax.grid(True, color="#d0d0d0", linewidth=0.6, alpha=0.7)
        ax.set_xlabel("step")
    ax_full.set_ylabel("total loss")
    ax_zoom.set_ylabel("total loss")
    ax_diff.set_ylabel("EMA loss difference (nats)")

    fig.tight_layout(rect=(0, 0, 1, 0.92))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / "band2-8k-bf16-vs-cts168-s43.png"
    fig.savefig(out, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"{out} {out.stat().st_size} bytes")
    print(
        f"BF16 end={bf_end:.6f} CTS-168 end={cts_end:.6f} "
        f"diff={delta:+.6f} nats rel={rel * 100:+.3f}%"
    )


if __name__ == "__main__":
    main()
