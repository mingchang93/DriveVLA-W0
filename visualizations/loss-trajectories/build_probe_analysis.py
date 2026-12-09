#!/usr/bin/env python3
"""Analyse the HIF8_LAYER series from the two probe arms of the 11-30 night queue.

Answers three questions the instruments were built for:
  1. How stale is the DTS scale?  ratio = used_scale / (amax/dst_max) per layer.
     ratio > 1 leaves headroom unused; ratio < 1 clips, and `ovr` says how much.
  2. What is the gradient zero-rate per layer?  zero_frac (elements) and
     zero_rows (padding rows), the latter being the one that moves.
  3. Which layers carry the gradient norm?

    python build_probe_analysis.py        (LOCAL_CSV_DIR overrides the input dir)
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
SRC = Path(os.environ.get("LOCAL_CSV_DIR",
                          "/private/var/folders/_0/0947msh53w54c4tyrpmf_"
                          "7tw0000gn/T/opencode/probe"))
OUT = Path(os.environ.get("PROBE_OUT", HERE / "probe-dts196-i200-s43.png"))
ARMS = ("43", "44")
ROLE = "g"


def load(seed: str) -> dict[str, np.ndarray]:
    path = SRC / f"layer_s{seed}.csv"
    raw = np.genfromtxt(path, delimiter=",", names=True, dtype=None,
                        encoding="utf-8")
    return {name: np.asarray(raw[name]) for name in raw.dtype.names}


def summary(seed: str, d: dict[str, np.ndarray]) -> None:
    g = d["role"] == ROLE
    ratio, ovr, zr, zf, gn = (d["ratio"][g], d["ovr"][g],
                              d["zero_rows"][g], d["zero_frac"][g],
                              d["gnorm"][g])
    print(f"\n=== seed {seed} · role={ROLE} · {len(ratio):,} rows")
    print("  ratio  p1 %.3f  p50 %.3f  p99 %.3f  min %.3f  max %.3f"
          % (np.percentile(ratio, 1), np.median(ratio),
             np.percentile(ratio, 99), ratio.min(), ratio.max()))
    print("  ratio<1 (clipping risk) %.1f%% of rows"
          % (100.0 * (ratio < 1).mean()))
    print("  ovr>0                   %.1f%% of rows; max ovr %.3e"
          % (100.0 * (ovr > 0).mean(), ovr.max()))
    print("  zero_frac  p50 %.3f  p99 %.3f" % (np.median(zf),
                                               np.percentile(zf, 99)))
    print("  zero_rows  p50 %.3f  p99 %.3f  max %.3f"
          % (np.median(zr), np.percentile(zr, 99), zr.max()))
    # clipping boundary: largest ratio that still produced any clipping
    clip = ratio[ovr > 0]
    if clip.size:
        print("  ratio among clipped rows: max %.3f (rows with ovr>0 all have"
              " ratio < %.3f)" % (clip.max(), clip.max() + 1e-9))
    # top layers by gnorm at the last sampled step
    last = d["step"] == d["step"].max()
    m = g & last
    order = np.argsort(d["gnorm"][m])[::-1][:5]
    labels = d["label"][m][order]
    print("  top-5 layers by gnorm at step %d:" % d["step"].max())
    for lab, val in zip(labels, d["gnorm"][m][order]):
        print("    %-52s %.3e" % (lab.replace("model.language_model.", ""), val))


def figure(seed: str, d: dict[str, np.ndarray]) -> None:
    g = d["role"] == ROLE
    step, ratio, ovr = d["step"][g], d["ratio"][g], d["ovr"][g]
    zr, gn, lab = d["zero_rows"][g], d["gnorm"][g], d["label"][g]

    fig, (ax_r, ax_z, ax_o) = plt.subplots(1, 3, figsize=(22, 6))
    fig.patch.set_facecolor("white")
    fig.suptitle(f"HiF8 DTS-196 / interval 200 · seed {seed} · role=grad · "
                 f"steps {step.min():,}-{step.max():,}", fontsize=14)

    steps = np.unique(step)
    p05 = [np.percentile(ratio[step == s], 5) for s in steps]
    p50 = [np.percentile(ratio[step == s], 50) for s in steps]
    p95 = [np.percentile(ratio[step == s], 95) for s in steps]
    ax_r.fill_between(steps, p05, p95, color="tab:blue", alpha=0.18,
                      label="p5-p95 across layers")
    ax_r.plot(steps, p50, color="tab:blue", linewidth=1.8, label="median")
    ax_r.axhline(1.0, color="black", linewidth=1.0, linestyle=":")
    ax_r.set_title("DTS scale staleness  ratio = used / ideal", fontsize=12)
    ax_r.set_xlabel("step")
    ax_r.set_ylabel("ratio")
    ax_r.legend(loc="upper left", frameon=False)

    last = step == steps[-1]
    ax_z.hist(zr[last], bins=40, color="tab:green", alpha=0.85)
    ax_z.set_title(f"gradient zero-rate by layer (whole zero rows), "
                   f"step {steps[-1]:,}", fontsize=12)
    ax_z.set_xlabel("zero_rows (fraction of rows that are entirely zero)")
    ax_z.set_ylabel("layers")

    pos = ovr > 0
    ax_o.scatter(ratio[~pos], np.maximum(ovr[~pos], 1e-12), s=4, alpha=0.25,
                 color="#999999", label="no clipping")
    ax_o.scatter(ratio[pos], ovr[pos], s=6, alpha=0.55, color="tab:red",
                 label="clipping (ovr>0)")
    ax_o.set_yscale("log")
    ax_o.set_title("clipping vs staleness", fontsize=12)
    ax_o.set_xlabel("ratio")
    ax_o.set_ylabel("ovr (fraction of elements above used*dst_max)")
    ax_o.legend(loc="lower left", frameon=False)

    for ax in (ax_r, ax_z, ax_o):
        ax.grid(True, color="#d0d0d0", linewidth=0.6, alpha=0.7)

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("\nwrote", OUT)


def main() -> None:
    for seed in ARMS:
        d = load(seed)
        summary(seed, d)
    figure(ARMS[0], load(ARMS[0]))


if __name__ == "__main__":
    main()
