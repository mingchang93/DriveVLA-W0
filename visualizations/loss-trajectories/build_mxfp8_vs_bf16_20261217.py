"""2026-12-16/17 MXFP8 batch: three loss trajectories vs their BF16 counterparts.

Uses the same three-panel layout as grouped-bf16-vs-grouped-cts196-s43.png
(full run with thin per-step + thick EMA 0.99, tail zoom, relative error of
EMA 0.9 against the BF16 reference from step 200). The third panel computes the
EMA 0.9 loss series for both arms and plots
(EMA0.9_MXFP8 - EMA0.9_BF16) / EMA0.9_BF16 in percent, with the mean over the
plotted window and the endpoint in the legend. The two full chains have one row
per stage (pretrain 8,000 then SFT 4,000); the single-stage SFT comparison has
one row.

Outputs:
  mxfp8-e4m3-168-vs-aligned-bf16-sft.png
      aligned_mxfp8_e4m3_168 vs aligned_bf16 (NAVSIM SFT, 4,000 steps)
  mxfp8-hybrid168-aligned-vs-bf16.png
      aligned_mxfp8_hybrid_168 vs aligned_bf16 (NAVSIM SFT, 4,000 steps)
  mxfp8-hybrid168-sft-from-ptlr5e5-vs-bf16.png
      sft_ptlr5e5_hybrid168_s42 vs sft_ptlr5e5 (NAVSIM SFT from BF16 nuPlan
      8k pt_ptlr5e5, 4,000 steps)
  mxfp8-hybrid168-origscenesampler-s42-vs-bf16.png
      pt/sft_hybrid168_origscenesampler_s42 vs pt_ptlr5e5 -> sft_ptlr5e5
  mxfp8-hybrid168-band2-s43-o43-vs-bf16.png
      pt/sft_hybrid168_band2_s43_o43 vs
      pt_bf16_mb12_band2_s43_o43 -> sft_b2_8k_bf16

Logs are staged under --root (default /tmp/mxfp8_loss_logs_20261217) with one
directory per run name, each holding train.log copied from the box:

  box sources:
    /mnt/sfs_turbo/zyc/drivevla-w0-zyc/runs/{aligned_mxfp8_e4m3_168,aligned_bf16,
      pt_ptlr5e5,sft_ptlr5e5,sft_b2_8k_bf16}/train.log
    /mnt/sfs_turbo/lmc/runs/band_20261213/pt_bf16_mb12_band2_s43_o43/train.log
    ott9-a54:/data2/lmc/mxfp8_hybrid_20261217/
      aligned_mxfp8_hybrid_168/train.log
    ott9-a51:/data2/lmc/mxfp8_hybrid_20261217/
      {pt,sft}_hybrid168_origscenesampler_s42/train.log
    ott9-a51:/data2/lmc/mxfp8_hybrid_20261217/
      sft_ptlr5e5_hybrid168_s42/train.log
    ott9-a52:/data2/lmc/mxfp8_hybrid_20261217/
      {pt,sft}_hybrid168_band2_s43_o43/train.log
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


DEFAULT_ROOT = Path(
    os.environ.get("LOSS_ROOT", "/tmp/mxfp8_loss_logs_20261217")
)
OUT_DIR = Path(
    os.environ.get("LOSS_OUT_DIR", str(Path(__file__).resolve().parent))
)
EMA_ALPHA = 0.99


def read_losses(root: Path, run_name: str, total_steps: int) -> list[float]:
    path = root / run_name / "train.log"
    if not path.exists():
        raise FileNotFoundError(f"missing log: {path}")
    text = path.read_text(errors="ignore")
    values = [
        float(value)
        for value in re.findall(r"\{'loss':\s*([0-9.eE+-]+),", text)
    ]
    if len(values) != total_steps:
        raise ValueError(
            f"{path}: expected {total_steps} loss points, found {len(values)}"
        )
    return values


def ema(values: list[float], alpha: float = EMA_ALPHA) -> list[float]:
    smoothed: list[float] = []
    acc = values[0]
    for value in values:
        acc = alpha * acc + (1.0 - alpha) * value
        smoothed.append(acc)
    return smoothed


def plot_row(
    axes: tuple,
    root: Path,
    stage: str,
    total_steps: int,
    zoom_from: int,
    bf16_run: str,
    mxfp8_run: str,
    mxfp8_label: str,
    bf16_label: str = "BF16",
) -> None:
    ax_full, ax_zoom, ax_diff = axes
    bf_values = read_losses(root, bf16_run, total_steps)
    mx_values = read_losses(root, mxfp8_run, total_steps)
    bf_ema = ema(bf_values)
    mx_ema = ema(mx_values)
    steps = list(range(1, total_steps + 1))
    arms = (
        (bf16_label, "tab:blue", bf_values, bf_ema),
        (mxfp8_label, "tab:red", mx_values, mx_ema),
    )

    for label, color, values, smoothed in arms:
        ax_full.plot(steps, values, color=color, linewidth=0.6, alpha=0.25)
        ax_full.plot(
            steps,
            smoothed,
            color=color,
            linewidth=1.8,
            label=f"{label}  end {smoothed[-1]:.4f}",
        )
        ax_zoom.plot(
            steps[zoom_from - 1 :],
            values[zoom_from - 1 :],
            color=color,
            linewidth=0.6,
            alpha=0.25,
        )
        ax_zoom.plot(
            steps[zoom_from - 1 :],
            smoothed[zoom_from - 1 :],
            color=color,
            linewidth=1.8,
            label=f"{label}  end {smoothed[-1]:.4f}",
        )

    prefix = f"{stage} — " if stage else ""
    ax_full.set_yscale("log")
    ax_full.set_title(
        prefix + "total loss, full run (thin = per-step, thick = EMA 0.99)",
        fontsize=12,
    )
    ax_full.legend(loc="upper right", frameon=False)

    ax_zoom.set_xlim(zoom_from, total_steps)
    ax_zoom.set_title(
        prefix
        + f"total loss, steps {zoom_from:,}-{total_steps:,} (zoom)",
        fontsize=12,
    )
    ax_zoom.legend(loc="lower left", frameon=False)

    bf_ema09 = ema(bf_values, alpha=0.9)
    mx_ema09 = ema(mx_values, alpha=0.9)
    rel_err = [
        100.0 * (mx_value - bf_value) / bf_value
        for bf_value, mx_value in zip(bf_ema09, mx_ema09)
    ]
    plotted = rel_err[199:]
    mean_plotted = sum(plotted) / len(plotted)
    ax_diff.plot(
        steps[199:],
        plotted,
        color="tab:red",
        linewidth=1.8,
        label=f"mean {mean_plotted:+.3f}% · end {rel_err[-1]:+.3f}%",
    )
    ax_diff.axhline(0.0, color="black", linewidth=0.8)
    span = max(max(abs(value) for value in plotted), 1e-5)
    ax_diff.set_ylim(-1.35 * span, 1.35 * span)
    ax_diff.set_title(
        prefix
        + f"relative error of EMA 0.9 vs {bf16_label} (from step 200)",
        fontsize=12,
    )
    ax_diff.legend(loc="lower left", frameon=False)

    for ax in (ax_full, ax_zoom, ax_diff):
        ax.grid(True, color="#d0d0d0", linewidth=0.6, alpha=0.7)
        ax.set_xlabel("step")
    ax_full.set_ylabel("total loss")
    ax_zoom.set_ylabel("total loss")
    ax_diff.set_ylabel("relative error of EMA 0.9 (%)")


def save_figure(fig, out_dir: Path, slug: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{slug}.png"
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return path


def build_e4m3_single_stage(root: Path, out_dir: Path) -> Path:
    total_steps = 4000
    bf_values = read_losses(root, "aligned_bf16", total_steps)
    mx_values = read_losses(root, "aligned_mxfp8_e4m3_168", total_steps)
    bf_end = ema(bf_values)[-1]
    mx_end = ema(mx_values)[-1]
    delta = mx_end - bf_end
    rel = delta / bf_end

    fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.6))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "NAVSIM SFT · BF16 aligned vs MXFP8 E4M3-168 (168 Linears quantised)\n"
        "bs 6 x 8 = gbs 48 · seed 42 · 4,000 steps · lr 1e-5, warmup 200, cosine\n"
        f"EMA 0.99 @4k end: BF16 {bf_end:.4f} · MXFP8 {mx_end:.4f} "
        f"({delta:+.5f} nats, {rel * 100:+.3f} % rel) · no full navtest eval yet",
        fontsize=14,
    )
    plot_row(
        axes,
        root,
        "",
        total_steps,
        2500,
        "aligned_bf16",
        "aligned_mxfp8_e4m3_168",
        "MXFP8 E4M3-168",
        "BF16 aligned",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    return save_figure(fig, out_dir, "mxfp8-e4m3-168-vs-aligned-bf16-sft")


def build_aligned_hybrid_single_stage(root: Path, out_dir: Path) -> Path:
    total_steps = 4000
    bf_values = read_losses(root, "aligned_bf16", total_steps)
    mx_values = read_losses(root, "aligned_mxfp8_hybrid_168", total_steps)
    bf_end = ema(bf_values)[-1]
    mx_end = ema(mx_values)[-1]
    delta = mx_end - bf_end
    rel = delta / bf_end

    fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.6))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "NAVSIM SFT · BF16 aligned vs MXFP8 hybrid-168 (168 Linears quantised)\n"
        "bs 6 x 8 = gbs 48 · seed 42 · 4,000 steps · lr 1e-5, warmup 200, cosine\n"
        f"MXFP8 hybrid: E4M3 inputs/weights, E5M2 gradients · "
        f"PDMS: BF16 0.812033 · MXFP8 0.809193 (−0.28 pd) · "
        f"EMA 0.99 end BF16 {bf_end:.4f} · MXFP8 {mx_end:.4f} "
        f"({delta:+.5f} nats, {rel * 100:+.3f} % rel)",
        fontsize=14,
    )
    plot_row(
        axes,
        root,
        "",
        total_steps,
        2500,
        "aligned_bf16",
        "aligned_mxfp8_hybrid_168",
        "MXFP8 hybrid-168",
        "BF16 aligned",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    return save_figure(fig, out_dir, "mxfp8-hybrid168-aligned-vs-bf16")


def build_ptlr5e5_sft_hybrid_single_stage(root: Path, out_dir: Path) -> Path:
    total_steps = 4000
    bf_values = read_losses(root, "sft_ptlr5e5", total_steps)
    mx_values = read_losses(root, "sft_ptlr5e5_hybrid168_s42", total_steps)
    bf_end = ema(bf_values)[-1]
    mx_end = ema(mx_values)[-1]
    delta = mx_end - bf_end
    rel = delta / bf_end

    fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.6))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "NAVSIM SFT from BF16 nuPlan 8k pt_ptlr5e5 · BF16 vs MXFP8 hybrid-168 "
        "(168 Linears quantised)\n"
        "bs 6 x 8 = gbs 48 · seed 42 · 4,000 steps · lr 1e-5, warmup 200, cosine\n"
        f"MXFP8 hybrid: E4M3 inputs/weights, E5M2 gradients · "
        f"PDMS: BF16 0.854730 · MXFP8 0.854110 (−0.0621 pd, −0.073 % rel) · "
        f"EMA 0.99 end BF16 {bf_end:.4f} · MXFP8 {mx_end:.4f} "
        f"({delta:+.5f} nats, {rel * 100:+.3f} % rel)",
        fontsize=14,
    )
    plot_row(
        axes,
        root,
        "",
        total_steps,
        2500,
        "sft_ptlr5e5",
        "sft_ptlr5e5_hybrid168_s42",
        "MXFP8 hybrid-168",
        "BF16 pt_ptlr5e5",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    return save_figure(fig, out_dir, "mxfp8-hybrid168-sft-from-ptlr5e5-vs-bf16")


def build_chain(
    root: Path,
    out_dir: Path,
    slug: str,
    suptitle: str,
    bf16_pt: str,
    mxfp8_pt: str,
    bf16_sft: str,
    mxfp8_sft: str,
    mxfp8_label: str,
) -> Path:
    fig, rows = plt.subplots(2, 3, figsize=(19.5, 11.6))
    fig.patch.set_facecolor("white")
    fig.suptitle(suptitle, fontsize=14)
    plot_row(
        rows[0],
        root,
        "pretrain",
        8000,
        5000,
        bf16_pt,
        mxfp8_pt,
        mxfp8_label,
    )
    plot_row(
        rows[1],
        root,
        "SFT",
        4000,
        2500,
        bf16_sft,
        mxfp8_sft,
        mxfp8_label,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return save_figure(fig, out_dir, slug)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    outputs = [
        build_e4m3_single_stage(args.root, args.out_dir),
        build_aligned_hybrid_single_stage(args.root, args.out_dir),
        build_ptlr5e5_sft_hybrid_single_stage(args.root, args.out_dir),
        build_chain(
            args.root,
            args.out_dir,
            "mxfp8-hybrid168-origscenesampler-s42-vs-bf16",
            "Pre-11-26 recipe · original scene sampler · seed 42 · "
            "BF16 vs MXFP8 hybrid-168\n"
            "MXFP8 hybrid: E4M3 inputs/weights, E5M2 gradients, "
            "168 Linears (ignore lm_head,o_proj)\n"
            "nuPlan pretrain 8,000 steps (mb 12 x 8, lr 5e-5) -> "
            "NAVSIM SFT 4,000 steps (bs 6 x 8, lr 1e-5)",
            "pt_ptlr5e5",
            "pt_hybrid168_origscenesampler_s42",
            "sft_ptlr5e5",
            "sft_hybrid168_origscenesampler_s42",
            "MXFP8 hybrid-168",
        ),
        build_chain(
            args.root,
            args.out_dir,
            "mxfp8-hybrid168-band2-s43-o43-vs-bf16",
            "Band-2 43/43 disjoint-2VA · seed 43 · BF16 vs MXFP8 hybrid-168\n"
            "nuPlan pretrain 8,000 steps (mb 12 x 8, data_seed 42, 768k pairs, "
            "order_band2_8k_s43.npy) -> NAVSIM SFT 4,000 steps (bs 6 x 8, seed 43)\n"
            "MXFP8 hybrid: E4M3 inputs/weights, E5M2 gradients, 168 Linears · "
            "PDMS: BF16 0.852405 · MXFP8 0.847946 (−0.45 pd)",
            "pt_bf16_mb12_band2_s43_o43",
            "pt_hybrid168_band2_s43_o43",
            "sft_b2_8k_bf16",
            "sft_hybrid168_band2_s43_o43",
            "MXFP8 hybrid-168",
        ),
    ]
    for path in outputs:
        print(f"{path} {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
