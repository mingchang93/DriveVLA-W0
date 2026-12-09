"""mb12 disjoint-2VA diagonal: CTS-196 and DTS-196 i200 against BF16.

Emits three figures (one panel per seed pair in each):
  cts-vs-bf16-mb12-diagonal.png
  dts-vs-bf16-mb12-diagonal.png
  cts-vs-dts-vs-bf16-mb12-diagonal.png

Sources:
  BF16  pt_bf16_holdout_20261128_s{42,43,44}   (8,000 steps, first 4,000 shown)
  CTS   pt_cts196_mb12_ds42_s{S}_o{S}          (2026-12-02 batch, 4,000 steps)
  DTS   pt_dts196_i200_probe_20261130_s{43,44} (4,000 steps) and
        pt_dts196_i200_disjoint2va_20261129_s42 (8,000 steps, first 4,000)

All arms: mb 12 x 8 = gbs 96, disjoint_2VA, data_seed 42, model seed = order
seed, 768k pair budget, 8k cosine with 400-step warmup.

    LOSS_ROOT=/tmp/cts_mb12_diag_vs_bf16 BF16_ROOT=... DTS_ROOT=... \
    DTS_OLD_ROOT=... python build_cts_mb12_diagonal_vs_bf16.py
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


DEFAULT_CTS_ROOT = Path(
    os.environ.get("LOSS_ROOT", "/mnt/sfs_turbo/lmc/runs/cts_mb12_20261202")
)
DEFAULT_BF16_ROOT = Path(os.environ.get("BF16_ROOT", "/mnt/sfs_turbo/lmc/runs"))
DEFAULT_DTS_ROOT = Path(
    os.environ.get("DTS_ROOT", "/mnt/sfs_turbo/lmc/runs/night_20261130")
)
DEFAULT_DTS_OLD_ROOT = Path(
    os.environ.get("DTS_OLD_ROOT", "/mnt/sfs_turbo/zyc/drivevla-w0-zyc/runs")
)
OUT_DIR = Path(os.environ.get("LOSS_OUT_DIR", str(Path(__file__).resolve().parent)))
EMA_ALPHA = 0.99
STEPS = 4000
PLOT_FROM = 400
SEEDS = ("42", "43", "44")

LABELS = {"bf16": "BF16", "cts": "CTS-196", "dts": "DTS-196 i200"}
COLORS = {"bf16": "tab:gray", "cts": "tab:blue", "dts": "tab:orange"}
LINESTYLES = {"bf16": "-", "cts": "-", "dts": "--"}


def read_losses(path: Path, limit: int) -> list[float]:
    if not path.exists():
        raise FileNotFoundError(f"missing log: {path}")
    text = path.read_text(errors="ignore")
    values = [
        float(value)
        for value in re.findall(r"\{'loss':\s*([0-9.eE+-]+),", text)
    ]
    if len(values) < limit:
        raise ValueError(f"{path}: expected >= {limit} loss points, found {len(values)}")
    return values[:limit]


def ema(values: list[float], alpha: float = EMA_ALPHA) -> list[float]:
    smoothed: list[float] = []
    acc = values[0]
    for value in values:
        acc = alpha * acc + (1.0 - alpha) * value
        smoothed.append(acc)
    return smoothed


def dts_log(dts_root: Path, dts_old_root: Path, seed: str) -> Path:
    for path in (
        dts_root / f"pt_dts196_i200_probe_20261130_s{seed}" / "train.log",
        dts_old_root / f"pt_dts196_i200_disjoint2va_20261129_s{seed}" / "train.log",
        dts_root / f"pt_dts196_i200_disjoint2va_20261129_s{seed}" / "train.log",
    ):
        if path.exists():
            return path
    raise FileNotFoundError(f"no DTS-196 i200 log for seed {seed}")


def arm_logs(roots: dict, seed: str) -> dict:
    return {
        "bf16": roots["bf16"] / f"pt_bf16_holdout_20261128_s{seed}" / "train.log",
        "cts": roots["cts"] / f"pt_cts196_mb12_ds42_s{seed}_o{seed}" / "train.log",
        "dts": dts_log(roots["dts"], roots["dts_old"], seed),
    }


def ab_stats(bf16: list[float], arm: list[float]) -> dict:
    """Loss A/B numbers, definitions as used in HANDOFF.

    rel_t            = (L_arm - L_bf16) / L_bf16, per step, whole run
    rel of the EMA   = (EMA(L_arm) - EMA(L_bf16)) / EMA(L_bf16)
    EMA of the rel   = EMA(rel_t), with E_1 = rel_1
    mean delta nats  = mean(L_arm - L_bf16) over the last 500 steps
    """
    bf16_ema, arm_ema = ema(bf16), ema(arm)
    rel = [(arm[t] - bf16[t]) / bf16[t] for t in range(STEPS)]
    rel_ema = [(arm_ema[t] - bf16_ema[t]) / bf16_ema[t] for t in range(STEPS)]
    ema_of_rel = ema(rel)
    tail = range(STEPS - 500, STEPS)
    signed = sum(rel) / len(rel)
    absolute = sum(abs(v) for v in rel) / len(rel)
    delta_nats = sum(arm[t] - bf16[t] for t in tail) / len(tail)
    return {
        "signed_rel": signed,
        "abs_rel": absolute,
        "ratio": absolute / signed if signed else float("inf"),
        "rel_of_ema_end": rel_ema[-1],
        "rel_of_ema_tail": sum(rel_ema[-500:]) / 500,
        "ema_of_rel_end": ema_of_rel[-1],
        "delta_nats_tail": delta_nats,
        "exp_delta_tail": pow(2.718281828459045, delta_nats) - 1.0,
    }


def plot(keys: list[str], title: str, out_name: str, roots: dict, out_dir: Path) -> Path:
    assert keys[0] == "bf16"
    fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.6), sharey=True)
    fig.patch.set_facecolor("white")
    fig.suptitle(title, fontsize=15)
    steps = list(range(PLOT_FROM, STEPS + 1))

    for ax, seed in zip(axes, SEEDS):
        logs = arm_logs(roots, seed)
        series = {key: read_losses(logs[key], STEPS) for key in keys}
        smoothed = {key: ema(values) for key, values in series.items()}

        for key in keys:
            ax.plot(
                steps,
                series[key][PLOT_FROM - 1 :],
                color=COLORS[key],
                linewidth=0.5,
                alpha=0.12,
            )
            ax.plot(
                steps,
                smoothed[key][PLOT_FROM - 1 :],
                color=COLORS[key],
                linewidth=1.8,
                linestyle=LINESTYLES[key],
                label=LABELS[key],
            )

        deltas = {key: ab_stats(series["bf16"], series[key]) for key in keys[1:]}
        if len(keys) == 2:
            stats = deltas[keys[1]]
            ax.set_title(
                f"seed {seed}/{seed} · Δ last-500 {LABELS[keys[1]]} vs BF16 "
                f"{stats['delta_nats_tail']:+.4f} nats",
                fontsize=12,
            )
        else:
            ax.set_title(
                f"seed {seed}/{seed} · Δ last-500 vs BF16: "
                + " · ".join(
                    f"{LABELS[k]} {deltas[k]['delta_nats_tail']:+.4f}"
                    for k in keys[1:]
                )
                + " nats",
                fontsize=12,
            )

        lines = [f"bf16 {smoothed['bf16'][-1]:.4f}"]
        for key in keys[1:]:
            lines.append(
                f"{key:<4} {smoothed[key][-1]:.4f}  "
                f"{deltas[key]['rel_of_ema_end']:+.2%}"
            )
        ax.text(
            0.97,
            0.97,
            "\n".join(lines),
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            family="monospace",
            bbox={"facecolor": "white", "edgecolor": "#c0c0c0", "alpha": 0.9},
        )

        for key in keys[1:]:
            stats = deltas[key]
            print(
                "%s seed %s/%s signed %+.4f%%  abs %.4f%%  ratio %.2f  "
                "rel-of-EMA end %+.4f%% (last500 %+.4f%%)  EMA-of-rel %+.4f%%  "
                "d_nats(last500) %+.4f  exp(d)-1 %+.4f%%"
                % (
                    key.upper(), seed, seed,
                    100 * stats["signed_rel"],
                    100 * stats["abs_rel"],
                    stats["ratio"],
                    100 * stats["rel_of_ema_end"],
                    100 * stats["rel_of_ema_tail"],
                    100 * stats["ema_of_rel_end"],
                    stats["delta_nats_tail"],
                    100 * stats["exp_delta_tail"],
                )
            )

        ax.legend(loc="lower left", frameon=False)
        ax.grid(True, color="#d0d0d0", linewidth=0.6, alpha=0.7)
        ax.set_xlabel("step")
        ax.set_xlim(PLOT_FROM, STEPS)

    axes[0].set_ylabel("total loss")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / out_name
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


HEAD = (
    "mb 12 x 8 = gbs 96 · disjoint 2VA · data_seed 42 · "
    "steps 400-4,000 of the 8,000-step schedule"
)
TAIL = "BF16 = pt_bf16_holdout_20261128_s* (8k run, first 4k)"
DTS_TAIL = (
    "DTS = 11-30 probe arms, except (42,42) which is the 11-29 8k arm's "
    "first 4,000 steps · thin = per-step, thick = EMA 0.99"
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cts-root", type=Path, default=DEFAULT_CTS_ROOT)
    parser.add_argument("--bf16-root", type=Path, default=DEFAULT_BF16_ROOT)
    parser.add_argument("--dts-root", type=Path, default=DEFAULT_DTS_ROOT)
    parser.add_argument("--dts-old-root", type=Path, default=DEFAULT_DTS_OLD_ROOT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    roots = {
        "bf16": args.bf16_root,
        "cts": args.cts_root,
        "dts": args.dts_root,
        "dts_old": args.dts_old_root,
    }
    figures = [
        (
            ["bf16", "cts"],
            f"CTS-196 vs BF16 · {HEAD}\n"
            f"{TAIL} · CTS = 2026-12-02 batch · thin = per-step, thick = EMA 0.99",
            "cts-vs-bf16-mb12-diagonal.png",
        ),
        (
            ["bf16", "dts"],
            f"DTS-196 i200 vs BF16 · {HEAD}\n{TAIL} · {DTS_TAIL}",
            "dts-vs-bf16-mb12-diagonal.png",
        ),
        (
            ["bf16", "cts", "dts"],
            f"CTS-196 vs DTS-196 i200 vs BF16 · {HEAD}\n"
            f"{TAIL} · CTS = 2026-12-02 batch · {DTS_TAIL}",
            "cts-vs-dts-vs-bf16-mb12-diagonal.png",
        ),
    ]
    for keys, title, name in figures:
        path = plot(keys, title, name, roots, args.out_dir)
        print(f"{path} {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
