"""Band-2 s43, 8k: BF16 vs CTS-168 loss trajectories.

Same three-panel style as grouped-vs-ungrouped-bf16-s43.png:
full run (thin per-step + thick EMA 0.99), a zoom on the tail, and
the EMA difference against BF16.

The CTS-168 run is a 4k arm resumed to 8k, so its 0-4000 losses live in
train.log.4k and 4001-8000 in train.log. The 4k file also contains a
short earlier attempt; the parser keeps the last value per step.

Defaults match the box layout; override the three logs for a local copy:

    .plotvenv/bin/python \
      visualizations/loss-trajectories/build_band2_cts168_vs_bf16_s43.py \
      --bf16-log /tmp/bf16_band2_8k.log \
      --cts-4k-log /tmp/cts168_4k.log \
      --cts-8k-log /tmp/cts168_8k.log
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


DEFAULT_ROOT = Path("/mnt/sfs_turbo/lmc/runs")
DEFAULT_BF16 = (
    DEFAULT_ROOT / "band_20261213/pt_bf16_mb12_band2_s43_o43/train.log"
)
DEFAULT_CTS_4K = (
    DEFAULT_ROOT
    / "precision_20261214/pt_cts168_mb12_band2_s43_o43/train.log.4k"
)
DEFAULT_CTS_8K = (
    DEFAULT_ROOT
    / "precision_20261214/pt_cts168_mb12_band2_s43_o43/train.log"
)
OUT = Path(__file__).resolve().parent / "band2-cts168-vs-bf16-s43.png"
EMA_ALPHA = 0.99
ZOOM_FROM = 5000
TOTAL_STEPS = 8000


def parse_step_losses(
    path: Path, sequential_start: int | None = None
) -> dict[int, float]:
    """Read loss values.

    The 4k log has a short earlier attempt mixed in, so it is parsed by its
    step tokens and the last value per step wins. The resume log's step tokens
    are off by one for the first few entries (there are two 4001 losses and no
    4008), so its losses are assigned sequentially from 4001 instead.
    """
    text = path.read_text(errors="ignore").replace("\r", "\n")
    if sequential_start is not None:
        values = [
            float(value)
            for value in re.findall(r"\{'loss':\s*([0-9.eE+-]+)", text)
        ]
        return {sequential_start + i: value for i, value in enumerate(values)}
    step = None
    losses: dict[int, float] = {}
    for line in text.split("\n"):
        match = re.search(r"(\d+)/8000", line)
        if match:
            step = int(match.group(1))
        match = re.search(r"\{'loss':\s*([0-9.eE+-]+)", line)
        if match and step is not None:
            # last value wins: the 4k log has a short earlier attempt
            losses[step] = float(match.group(1))
    return losses


def ema_map(values: dict[int, float], alpha: float = EMA_ALPHA) -> dict[int, float]:
    out: dict[int, float] = {}
    acc = None
    for step in sorted(values):
        value = values[step]
        acc = value if acc is None else alpha * acc + (1.0 - alpha) * value
        out[step] = acc
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bf16-log", type=Path, default=DEFAULT_BF16)
    parser.add_argument("--cts-4k-log", type=Path, default=DEFAULT_CTS_4K)
    parser.add_argument("--cts-8k-log", type=Path, default=DEFAULT_CTS_8K)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    bf16 = parse_step_losses(args.bf16_log)
    cts = {
        **parse_step_losses(args.cts_4k_log),
        **parse_step_losses(args.cts_8k_log, sequential_start=4001),
    }
    if len(bf16) != TOTAL_STEPS:
        raise ValueError(f"{args.bf16_log}: expected {TOTAL_STEPS} steps, found {len(bf16)}")
    if len(cts) != TOTAL_STEPS:
        raise ValueError(f"CTS logs: expected {TOTAL_STEPS} steps, found {len(cts)}")

    bf_steps = sorted(bf16)
    cts_steps = sorted(cts)
    bf_ema = ema_map(bf16)
    cts_ema = ema_map(cts)
    common = [step for step in bf_steps if step in cts_ema]

    fig, (ax_full, ax_zoom, ax_diff) = plt.subplots(1, 3, figsize=(19.5, 5.6))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Band-2 s43 · BF16 vs CTS-168 (28 o_proj layers kept in bf16)\n"
        "mb 12 x 8 = gbs 96 · disjoint 2VA, data_seed 42, 768k pair set · "
        "8,000 steps, 8k LR horizon\n"
        "PDMS @ 8k: BF16 0.6387 · CTS-168 0.6303 (−0.84 pd) · "
        "EMA 0.99 end: BF16 1.2147 · CTS 1.2229 (+0.68 % rel)",
        fontsize=13.5,
    )

    arms = (
        ("BF16 band 2", "tab:blue", bf_steps, bf16, bf_ema),
        ("CTS-168 band 2", "tab:red", cts_steps, cts, cts_ema),
    )
    for label, color, steps, values, smoothed in arms:
        ax_full.plot(
            steps, [values[s] for s in steps],
            color=color, linewidth=0.6, alpha=0.25,
        )
        ax_full.plot(
            steps, [smoothed[s] for s in steps],
            color=color, linewidth=1.8,
            label=f"{label}  end {smoothed[steps[-1]]:.4f}",
        )
        zoom = [s for s in steps if s >= ZOOM_FROM]
        ax_zoom.plot(
            zoom, [values[s] for s in zoom],
            color=color, linewidth=0.6, alpha=0.25,
        )
        ax_zoom.plot(
            zoom, [smoothed[s] for s in zoom],
            color=color, linewidth=1.8,
            label=f"{label}  end {smoothed[steps[-1]]:.4f}",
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

    diff = [(step, cts_ema[step] - bf_ema[step]) for step in common if step >= 200]
    ax_diff.plot(
        [s for s, _ in diff], [v for _, v in diff],
        color="tab:red", linewidth=1.8,
        label="CTS-168 band 2 - BF16 band 2",
    )
    ax_diff.axhline(0.0, color="black", linewidth=0.8)
    span = max(abs(v) for _, v in diff)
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
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(
        f"{args.out} {args.out.stat().st_size} bytes | "
        f"BF16 n={len(bf16)} end={bf_ema[bf_steps[-1]]:.6f} | "
        f"CTS n={len(cts)} end={cts_ema[cts_steps[-1]]:.6f} | "
        f"diff end={cts_ema[cts_steps[-1]] - bf_ema[bf_steps[-1]]:+.6f} nats"
    )


if __name__ == "__main__":
    main()
