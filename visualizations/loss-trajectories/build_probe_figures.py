#!/usr/bin/env python3
"""Three figures for the 11-30 probe findings, one per question.

  1. probe-gradnorm-s43-s44.png  — grad_norm vs step; the only exceedances of
     10x the run median are the warmup decay (steps 1-~120).
  2. probe-staleness-ratio.png   — DTS ratio = used/ideal: histogram across all
     rows and the per-step percentile band.
  3. probe-zerorate-layers.png   — all-zero gradient rows per layer, by module;
     the high cluster is layer 27's q/o and the three MLP projections.

    LOCAL_CSV_DIR=<dir with layer_s43.csv, layer_s44.csv, and the two
    pt_dts196_i200_probe_20261130_s4x/train.log> .plotvenv/bin/python build_probe_figures.py
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
SRC = Path(os.environ.get("LOCAL_CSV_DIR",
                          "/private/var/folders/_0/0947msh53w54c4tyrpmf_"
                          "7tw0000gn/T/opencode/probe"))
RUNS = Path(os.environ.get("LOCAL_RUN_DIR",
                           "/private/var/folders/_0/0947msh53w54c4tyrpmf_"
                           "7tw0000gn/T/opencode/abllogs/lmc/runs/night_20261130"))
ARMS = ("43", "44")
COLORS = {"43": "tab:blue", "44": "tab:orange"}
MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "gate_proj",
           "down_proj")


def load(seed: str) -> dict[str, np.ndarray]:
    raw = np.genfromtxt(SRC / f"layer_s{seed}.csv", delimiter=",", names=True,
                        dtype=None, encoding="utf-8")
    return {name: np.asarray(raw[name]) for name in raw.dtype.names}


def gradnorm(seed: str) -> np.ndarray:
    path = RUNS / f"pt_dts196_i200_probe_20261130_s{seed}/train.log"
    return np.array([float(v) for v in
                     re.findall(r"'grad_norm': ([0-9.eE+-]+)",
                                path.read_text(errors="ignore"))])


def fig_gradnorm() -> Path:
    fig, ax = plt.subplots(figsize=(11, 5.5))
    fig.patch.set_facecolor("white")
    for seed in ARMS:
        gn = gradnorm(seed)
        steps = np.arange(1, len(gn) + 1)
        med = np.median(gn)
        over = np.where(gn > 10 * med)[0]
        last = over.max() + 1 if over.size else 0
        ax.plot(steps, gn, color=COLORS[seed], linewidth=0.7, alpha=0.8,
                label=f"s{seed}: median {med:.2f}, last step >10x = {last}")
        ax.axhline(10 * med, color=COLORS[seed], linestyle=":", linewidth=1.0)
    ax.axvspan(1, 121, color="grey", alpha=0.12)
    ax.text(130, 400, "warmup decay\n(steps 1-121)", fontsize=9, color="#555555")
    ax.set_yscale("log")
    ax.set_xlim(1, 4000)
    ax.set_xlabel("step")
    ax.set_ylabel("grad_norm")
    ax.set_title("grad_norm over the whole run · dotted = 10x the run median\n"
                 "every exceedance is inside the warmup; nothing after step 121",
                 fontsize=12)
    ax.grid(True, color="#d0d0d0", linewidth=0.6, alpha=0.7)
    ax.legend(loc="upper right", frameon=False, fontsize=10)
    out = HERE / "probe-gradnorm-s43-s44.png"
    fig.tight_layout()
    fig.savefig(out, dpi=190, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out


def fig_staleness() -> Path:
    fig, (ax_h, ax_t) = plt.subplots(1, 2, figsize=(15, 5.6))
    fig.patch.set_facecolor("white")
    fig.suptitle("DTS scale staleness  ratio = used / (amax/dst_max) · role=grad",
                 fontsize=13)
    for seed in ARMS:
        d = load(seed)
        g = d["role"] == "g"
        ratio = d["ratio"][g]
        # 不裁剪：裁剪会把 0.5/99.5 分位处的样本堆成两个假峰
        bins = np.logspace(np.log10(ratio.min()), np.log10(ratio.max()), 90)
        ax_h.hist(ratio, bins=bins, histtype="step", linewidth=1.6,
                  color=COLORS[seed],
                  label=f"s{seed}  median {np.median(ratio):.2f}  "
                        f"n={ratio.size:,}")
    ax_h.axvline(1.0, color="black", linestyle=":", linewidth=1.2)
    ax_h.text(1.02, ax_h.get_ylim()[1] * 0.92, "ratio = 1\n(no staleness)",
              fontsize=9, color="#333333")
    ax_h.set_xscale("log")
    ax_h.set_xlabel("ratio (log)")
    ax_h.set_ylabel("rows")
    ax_h.set_title("distribution over all probed rows", fontsize=12)
    ax_h.legend(loc="upper right", frameon=False, fontsize=10)

    d = load(ARMS[0])
    g = d["role"] == "g"
    step, ratio = d["step"][g], d["ratio"][g]
    steps = np.unique(step)
    p05 = [np.percentile(ratio[step == s], 5) for s in steps]
    p50 = [np.percentile(ratio[step == s], 50) for s in steps]
    p95 = [np.percentile(ratio[step == s], 95) for s in steps]
    ax_t.fill_between(steps, p05, p95, color="tab:blue", alpha=0.18,
                      label="p5-p95 across layers")
    ax_t.plot(steps, p50, color="tab:blue", linewidth=1.8, label="median")
    ax_t.axhline(1.0, color="black", linestyle=":", linewidth=1.2)
    ax_t.set_xlabel("step")
    ax_t.set_ylabel("ratio")
    ax_t.set_title(f"s{ARMS[0]}: staleness over the probed window", fontsize=12)
    ax_t.legend(loc="upper left", frameon=False, fontsize=10)

    for ax in (ax_h, ax_t):
        ax.grid(True, color="#d0d0d0", linewidth=0.6, alpha=0.7)
    out = HERE / "probe-staleness-ratio.png"
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=190, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out


def fig_zerorate() -> Path:
    d = load(ARMS[0])
    g = (d["role"] == "g") & (d["step"] == d["step"].max())
    lab, zr = d["label"][g], d["zero_rows"][g]
    layer = np.array([int(re.search(r"layers\.(\d+)\.", l).group(1))
                      for l in lab])
    module = np.array([l.rsplit(".", 2)[-2] for l in lab])

    fig, ax = plt.subplots(figsize=(13, 5.8))
    fig.patch.set_facecolor("white")
    markers = {"q_proj": "o", "k_proj": "s", "v_proj": "^", "o_proj": "D",
               "up_proj": "v", "gate_proj": "P", "down_proj": "X"}
    for i, m in enumerate(MODULES):
        sel = module == m
        # 七个模块在同一 layer 上 x 相同会完全重叠，按模块名错开 0.36 宽
        ax.scatter(layer[sel] + (i - 3) * 0.06, zr[sel], marker=markers[m],
                   s=46, alpha=0.9, label=m)
    high = zr > 0.5
    ax.set_title(
        f"all-zero gradient rows per layer at step {d['step'].max():,} "
        f"(role=grad, seed {ARMS[0]})\n"
        f"{high.sum()} of {len(zr)} layers above 0.5 - all of them layer 27",
        fontsize=12)
    ax.set_xlabel("transformer layer")
    ax.set_ylabel("fraction of rows entirely zero (log)")
    ax.set_yscale("log")
    ax.set_ylim(0.01, 1.3)
    ax.set_xlim(-0.8, 27.8)
    ax.grid(True, color="#d0d0d0", linewidth=0.6, alpha=0.7)
    ax.legend(loc="center left", frameon=False, fontsize=9, ncol=2)
    ax.annotate("layer 27: q, o, up, gate, down = 0.964\n"
                "k, v stay at ~0.017", xy=(27, 0.964), xytext=(20.5, 0.30),
                fontsize=9, color="#333333",
                arrowprops=dict(arrowstyle="->", color="#333333", lw=1.0))
    out = HERE / "probe-zerorate-layers.png"
    fig.tight_layout()
    fig.savefig(out, dpi=190, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    for path in (fig_gradnorm(), fig_staleness(), fig_zerorate()):
        print(path)


if __name__ == "__main__":
    main()
