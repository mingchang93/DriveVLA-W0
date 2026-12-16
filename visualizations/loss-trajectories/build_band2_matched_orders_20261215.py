"""Band-2 s43 4k order screen: the three matched BF16/CTS pairs.

For each order seed, plot BF16 and the CTS arm whose 4k loss matches it:
  order 42: BF16 vs CTS-196
  order 43: BF16 vs CTS-168  (43/43 band-2 anchors)
  order 44: BF16 vs CTS-196

Same three-panel style as grouped-vs-ungrouped-bf16-s43.png: full 4k run
(thin per-step + thick EMA 0.99, log y), a zoom on steps 2,500-4,000, and
the EMA 0.99 difference (CTS - BF16) from step 200.

Losses are read from trainer_state.json log_history (steps 1..4000) so the
resumed cts196/o42 arm keeps its full 0-4000 history. Defaults mirror the box
layout; override with --root for a local copy:

    .plotvenv/bin/python \
      visualizations/loss-trajectories/build_band2_matched_orders_20261215.py \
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
TOTAL_STEPS = 4000
ZOOM_FROM = 2500

COMMON = (
    "mb 12 x 8 = gbs 96 · disjoint 2VA, data_seed 42, 768k pair set · "
    "4,000 of 8,000 steps, 8k LR horizon"
)

# (slug, order label, matching-arm label, arm description, BF16 run dir, CTS run dir)
COMPARISONS = (
    (
        "band2-match-o42-bf16-vs-cts196",
        "42",
        "CTS-196",
        "196 Linears quantised",
        "precision_20261215/pt_bf16_mb12_band2_s43_o42",
        "precision_20261215/pt_cts196_mb12_band2_s43_o42",
    ),
    (
        "band2-match-o43-bf16-vs-cts168",
        "43",
        "CTS-168",
        "168 Linears, 28 o_proj kept in bf16; 43/43 anchor",
        "band_20261213/pt_bf16_mb12_band2_s43_o43",
        "precision_20261214/pt_cts168_mb12_band2_s43_o43",
    ),
    (
        "band2-match-o44-bf16-vs-cts196",
        "44",
        "CTS-196",
        "196 Linears quantised",
        "precision_20261215/pt_bf16_mb12_band2_s43_o44",
        "precision_20261215/pt_cts196_mb12_band2_s43_o44",
    ),
)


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
            f"found {len(by_step)} values ({min(by_step)}..{max(by_step)})"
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


def plot_one(
    root: Path,
    out_dir: Path,
    slug: str,
    order_label: str,
    cts_label: str,
    cts_desc: str,
    bf16_dir: str,
    cts_dir: str,
) -> Path:
    bf_steps, bf_values = read_losses(root, bf16_dir)
    cts_steps, cts_values = read_losses(root, cts_dir)
    bf_ema = ema(bf_values)
    cts_ema = ema(cts_values)

    bf_end = bf_ema[-1]
    cts_end = cts_ema[-1]
    delta = cts_end - bf_end
    rel = delta / bf_end

    fig, (ax_full, ax_zoom, ax_diff) = plt.subplots(1, 3, figsize=(19.5, 5.6))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        f"Band-2 s43 · order {order_label} · BF16 vs {cts_label} ({cts_desc})\n"
        f"{COMMON}\n"
        f"EMA 0.99 @4k end: BF16 {bf_end:.4f} · {cts_label} {cts_end:.4f} "
        f"({delta:+.5f} nats, {rel * 100:+.3f} % rel)",
        fontsize=13.5,
    )

    arms = (
        ("BF16 band 2", "tab:blue", bf_steps, bf_values, bf_ema),
        (f"{cts_label} band 2", "tab:red", cts_steps, cts_values, cts_ema),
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
        label=f"{cts_label} band 2 - BF16 band 2  end {diff[-1]:+.5f} nats",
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
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{slug}.png"
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    for item in COMPARISONS:
        path = plot_one(args.root, args.out_dir, *item)
        print(f"{path} {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
