"""BF16 vs CTS-196 4k loss trajectories, grouped vs ungrouped order, six seeds.

Style follows build_grouped_vs_ungrouped_s43.py: one row per sampling order,
three panels per row -- full run (thin per-step, thick EMA 0.99), a tail zoom,
and the EMA difference of CTS-196 against BF16 from step 200.

Seeds 43/47/50 are the three large positive CTS-BF16 4k-EMA cells (+0.10 nats);
42/44/45 are the near-zero ones and the only good seeds with a grouped arm.
Seeds 42/43/44 ungrouped logs were rotated by the 12-04/05 8k resume, so their
0-4000 series is the attempt file, not train.log.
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
OUT_DIR = Path(os.environ.get("LOSS_OUT_DIR", str(Path(__file__).resolve().parent)))
EMA_ALPHA = 0.99
TOTAL_STEPS = 4000
ZOOM_FROM = 2500

COLORS = {"BF16": "tab:blue", "CTS-196": "tab:red"}
KIND = {42: "good", 43: "bad", 44: "good", 45: "good", 47: "bad", 50: "bad"}

# (seed, sampling) -> (cts_dir, cts_log, bf16_dir, bf16_log)
RUNS = {
    (42, "grouped"): (
        "grouped6_20261209/pt_cts196_mb12_grouped_s42_o42_4000", "train.log",
        "grouped6_20261209/pt_bf16_mb12_grouped_s42_o42_4000", "train.log",
    ),
    (44, "grouped"): (
        "grouped6_20261209/pt_cts196_mb12_grouped_s44_o44_4000", "train.log",
        "grouped6_20261209/pt_bf16_mb12_grouped_s44_o44_4000", "train.log",
    ),
    (45, "grouped"): (
        "grouped6_20261209/pt_cts196_mb12_grouped_s45_o45_4000", "train.log",
        "grouped6_20261209/pt_bf16_mb12_grouped_s45_o45_4000", "train.log",
    ),
    (43, "grouped"): (
        "grouped_20261208/pt_cts196_mb12_grouped_s43_o43_4000", "train.log",
        "grouped_20261208/pt_bf16_mb12_grouped_s43_o43_4000", "train.log",
    ),
    (47, "grouped"): (
        "grouped_20261208/pt_cts196_mb12_grouped_s47_o47_4000", "train.log",
        "grouped6_20261209/pt_bf16_mb12_grouped_s47_o47_4000", "train.log",
    ),
    (50, "grouped"): (
        "grouped_20261208/pt_cts196_mb12_grouped_s50_o50_4000", "train.log",
        "grouped6_20261209/pt_bf16_mb12_grouped_s50_o50_4000", "train.log",
    ),
    (42, "ungrouped"): (
        "cts_mb12_20261202/pt_cts196_mb12_ds42_s42_o42", "train.log.attempt-20261204_223513",
        "bf16mb12_20261203/pt_bf16_mb12_2va_20261203_s42_o42", "train.log.attempt-20261205_012940",
    ),
    (43, "ungrouped"): (
        "cts_mb12_20261202/pt_cts196_mb12_ds42_s43_o43", "train.log.attempt-20261204_223508",
        "bf16mb12_20261203/pt_bf16_mb12_2va_20261203_s43_o43", "train.log.attempt-20261205_105143",
    ),
    (44, "ungrouped"): (
        "cts_mb12_20261202/pt_cts196_mb12_ds42_s44_o44", "train.log.attempt-20261205_081716",
        "bf16mb12_20261203/pt_bf16_mb12_2va_20261203_s44_o44", "train.log.attempt-20261205_050813",
    ),
    (45, "ungrouped"): (
        "cts_mb12_20261205/pt_cts196_mb12_ds42_s45_o45", "train.log",
        "bf16mb12_20261205/pt_bf16_mb12_2va_20261205_s45_o45", "train.log",
    ),
    (47, "ungrouped"): (
        "cts_mb12_20261205/pt_cts196_mb12_ds42_s47_o47", "train.log",
        "bf16mb12_20261205/pt_bf16_mb12_2va_20261205_s47_o47", "train.log",
    ),
    (50, "ungrouped"): (
        "cts_mb12_20261205/pt_cts196_mb12_ds42_s50_o50", "train.log",
        "bf16mb12_20261205/pt_bf16_mb12_2va_20261205_s50_o50", "train.log",
    ),
}

# Published EMA 0.99 at step 4000, used as the extraction self-check.
KNOWN = {
    ("CTS-196", 42, "ungrouped"): 1.5012,
    ("CTS-196", 43, "ungrouped"): 1.5077,
    ("CTS-196", 44, "ungrouped"): 1.5078,
    ("BF16", 42, "ungrouped"): 1.5014,
    ("BF16", 43, "ungrouped"): 1.4103,
    ("BF16", 44, "ungrouped"): 1.5139,
    ("CTS-196", 43, "grouped"): 1.437951,
    ("CTS-196", 47, "grouped"): 1.364164,
    ("CTS-196", 50, "grouped"): 1.375594,
    ("BF16", 43, "grouped"): 1.436738,
}

COMMON = (
    "mb 12 x 8 = gbs 96 · disjoint 2VA, data_seed 42, 768k pair set · "
    "4,000 of 8,000 steps, 8k LR horizon"
)
ROWS = (
    ("scene-grouped 12-window order", "grouped"),
    ("ungrouped reference order", "ungrouped"),
)


def read_losses(root: Path, run_dir: str, log_name: str) -> list:
    path = root / run_dir / log_name
    if not path.exists():
        raise FileNotFoundError(f"missing log: {path}")
    text = path.read_text(errors="ignore")
    values = [float(v) for v in re.findall(r"\{'loss':\s*([0-9.eE+-]+),", text)]
    if len(values) != TOTAL_STEPS:
        raise ValueError(f"{path}: expected {TOTAL_STEPS} loss points, found {len(values)}")
    return values


def ema(values: list) -> list:
    smoothed = []
    acc = values[0]
    for value in values:
        acc = EMA_ALPHA * acc + (1.0 - EMA_ALPHA) * value
        smoothed.append(acc)
    return smoothed


def plot_seed(root: Path, out_dir: Path, seed: int) -> Path:
    arms = {}
    for _row, sampling in ROWS:
        cts_dir, cts_log, bf16_dir, bf16_log = RUNS[(seed, sampling)]
        for label, run_dir, log_name in (
            ("CTS-196", cts_dir, cts_log),
            ("BF16", bf16_dir, bf16_log),
        ):
            values = read_losses(root, run_dir, log_name)
            arms[(label, sampling)] = (values, ema(values))
            known = KNOWN.get((label, seed, sampling))
            if known is not None and abs(arms[(label, sampling)][1][-1] - known) > 0.005:
                raise ValueError(
                    f"{label} s{seed} {sampling}: EMA end {arms[(label, sampling)][1][-1]:.6f}"
                    f" does not reproduce published {known}"
                )

    fig, axes = plt.subplots(2, 3, figsize=(19.5, 10.8))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        f"Seed {seed} ({KIND[seed]}) · BF16 vs CTS-196 (196 Linears quantised)\n" + COMMON,
        fontsize=15,
    )
    steps = list(range(1, TOTAL_STEPS + 1))

    for row, (row_title, sampling) in enumerate(ROWS):
        ax_full, ax_zoom, ax_diff = axes[row]
        for label in ("BF16", "CTS-196"):
            values, smoothed = arms[(label, sampling)]
            color = COLORS[label]
            ax_full.plot(steps, values, color=color, linewidth=0.6, alpha=0.25)
            ax_full.plot(
                steps, smoothed, color=color, linewidth=1.8,
                label=f"{label}  end {smoothed[-1]:.4f}",
            )
            ax_zoom.plot(
                steps[ZOOM_FROM - 1:], values[ZOOM_FROM - 1:],
                color=color, linewidth=0.6, alpha=0.25,
            )
            ax_zoom.plot(
                steps[ZOOM_FROM - 1:], smoothed[ZOOM_FROM - 1:],
                color=color, linewidth=1.8,
                label=f"{label}  end {smoothed[-1]:.4f}",
            )

        cts = arms[("CTS-196", sampling)][1]
        bf16 = arms[("BF16", sampling)][1]
        ax_diff.plot(
            steps[200:], [c - b for c, b in zip(cts[200:], bf16[200:])],
            color=COLORS["CTS-196"], linewidth=1.8,
            label=f"CTS-196 - BF16  end {cts[-1] - bf16[-1]:+.4f}",
        )

        ax_full.set_yscale("log")
        ax_full.set_title(
            f"{row_title} · total loss, full run (thin = per-step, thick = EMA 0.99)",
            fontsize=12,
        )
        ax_full.legend(loc="upper right", frameon=False)

        ax_zoom.set_xlim(ZOOM_FROM, TOTAL_STEPS)
        ax_zoom.set_title(f"{row_title} · steps {ZOOM_FROM:,}-{TOTAL_STEPS:,} (zoom)", fontsize=12)
        ax_zoom.legend(loc="lower left", frameon=False)

        ax_diff.axhline(0.0, color="black", linewidth=0.8)
        span = max(abs(c - b) for c, b in zip(cts[200:], bf16[200:]))
        ax_diff.set_ylim(-1.35 * span, 1.35 * span)
        ax_diff.set_title(
            f"{row_title} · EMA 0.99 difference, CTS-196 - BF16 (from step 200)", fontsize=12
        )
        ax_diff.legend(loc="lower left", frameon=False)

        for ax in (ax_full, ax_zoom, ax_diff):
            ax.grid(True, color="#d0d0d0", linewidth=0.6, alpha=0.7)
            ax.set_xlabel("step")
        ax_full.set_ylabel("total loss")
        ax_zoom.set_ylabel("total loss")
        ax_diff.set_ylabel("EMA loss difference")

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"seed-pairs-s{seed}-bf16-vs-cts196-grouped-ungrouped.png"
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    print(f"{'seed':>4} {'kind':>5} {'sampling':>9} {'BF16':>8} {'CTS-196':>8} {'delta':>8}")
    for seed in sorted(KIND):
        for _row_title, sampling in ROWS:
            cts_dir, cts_log, bf16_dir, bf16_log = RUNS[(seed, sampling)]
            bf16 = ema(read_losses(args.root, bf16_dir, bf16_log))[-1]
            cts = ema(read_losses(args.root, cts_dir, cts_log))[-1]
            print(f"{seed:>4} {KIND[seed]:>5} {sampling:>9} {bf16:>8.4f} {cts:>8.4f} {cts - bf16:>+8.4f}")

    for seed in sorted(KIND):
        path = plot_seed(args.root, args.out_dir, seed)
        print(f"{path} {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
