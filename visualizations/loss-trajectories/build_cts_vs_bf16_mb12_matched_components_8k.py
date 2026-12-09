#!/usr/bin/env python3
"""CTS-196 vs BF16 at mb 12, matched cells, action and ROSS split, through step 8,000.

Same figure as ``cts-vs-bf16-mb12-matched-components.png`` (which stops at 4,000),
extended over the resumed second half. A resumed arm's log lives in two files:
``train.log.attempt-*`` holds steps 1-4,000 and ``train.log`` holds 4,001-8,000, so
the reader stitches every ``train.log*`` in the run directory in step order.

Arms still in flight simply stop at their last logged step, and the panel says so.

    RUN_ROOT=/mnt/sfs_turbo .plotvenv/bin/python build_cts_vs_bf16_mb12_matched_components_8k.py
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
OUT = Path(os.environ.get("LOSS_OUT", HERE / "cts-vs-bf16-mb12-matched-components-8k.png"))
EMA_ALPHA = 0.99
STEPS = 8000
PLOT_FROM = 400
RESUME_AT = 4000
SEEDS = ("42", "43", "44")

CTS_DIR = "cts_mb12_20261202/pt_cts196_mb12_ds42_s{seed}_o{seed}"
BF16_DIR = "bf16mb12_20261203/pt_bf16_mb12_2va_20261203_s{seed}_o{seed}"

LABELS = {"bf16": "BF16", "cts": "CTS-196"}
COLORS = {"bf16": "tab:gray", "cts": "tab:blue"}

EVENT = re.compile(
    r"'action_loss':\s*([0-9.eE+-]+),\s*'ross_loss':\s*([0-9.eE+-]+)"
    r"|(?<![\d.])(\d{1,4})/8000\s*\["
)


def read_components(run_dir: Path) -> dict[str, list[float]]:
    """Stitch every train.log* in `run_dir` into one (action, ross) series."""
    parts = []
    for path in sorted(run_dir.glob("train.log*")):
        text = path.read_text(errors="ignore")
        action, ross, start = [], [], None
        for m in EVENT.finditer(text):
            if m.group(3):
                if start is None and int(m.group(3)) > 0:
                    start = int(m.group(3))
            else:
                action.append(float(m.group(1)))
                ross.append(float(m.group(2)))
        if not action:
            continue
        if len(action) < 100:
            # aborted start-up attempts sit beside the real ones with only a
            # handful of steps; the real parts are 4,000-step runs
            print(f"skip {path.name}: {len(action)} component rows")
            continue
        if start is None:
            start = 1
        parts.append((start, action, ross, path.name))
    if not parts:
        raise FileNotFoundError(f"no component lines under {run_dir}")

    parts.sort(key=lambda p: p[0])
    action, ross = [], []
    for i, (start, a, r, name) in enumerate(parts):
        want = 1 if i == 0 else parts[i - 1][0] + len(parts[i - 1][1])
        if start != want:
            raise ValueError(f"{run_dir}/{name}: starts at {start}, expected {want}")
        action += a
        ross += r
    return {"action": action, "ross": ross}


def ema(values: list[float], alpha: float = EMA_ALPHA) -> list[float]:
    acc = values[0]
    out = []
    for v in values:
        acc = alpha * acc + (1.0 - alpha) * v
        out.append(acc)
    return out


def window_delta(a: list[float], b: list[float], end: int, width: int = 500) -> float:
    """mean(a - b) over the `width` steps ending at (1-based) `end`."""
    lo = max(0, end - width)
    return sum(x - y for x, y in zip(a[lo:end], b[lo:end])) / (end - lo)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", type=Path, default=RUN_ROOT)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--no-sharey", action="store_true",
                    help="autoscale every panel so each seed's action/ross split is readable")
    ap.add_argument("--cts-dir", default=CTS_DIR)
    ap.add_argument("--bf16-dir", default=BF16_DIR)
    ap.add_argument("--holdout-label", default="holdout=0")
    ap.add_argument("--rule-label", default="the 4,000-step resume boundary")
    args = ap.parse_args()
    runs = args.run_root / "lmc" / "runs"

    fig, axes = plt.subplots(2, 3, figsize=(19.5, 8.8), sharex=True,
                             sharey=False if args.no_sharey else "row")
    fig.patch.set_facecolor("white")
    fig.suptitle(
        (
            "CTS-196 vs BF16, matched seed/order · components split · mb 12 x 8 = gbs 96 · "
            f"disjoint 2VA · {args.holdout_label}\n"
            "top = action_loss (LM/action term) · bottom = ross_loss (denoiser) · "
            f"steps {PLOT_FROM}-8,000 · thin = per-step, thick = EMA 0.99 · "
            f"dotted rule = {args.rule_label}"
            + (" · panels autoscaled independently" if args.no_sharey else "")
        ),
        fontsize=15,
    )
    rows = ("action", "ross")

    for col, seed in enumerate(SEEDS):
        series, last = {}, {}
        for key, d in (("bf16", args.bf16_dir), ("cts", args.cts_dir)):
            comp = read_components(runs / d.format(seed=seed))
            series[key] = comp
            last[key] = len(comp["action"])
        shortest = min(last.values())

        for row, comp in enumerate(rows):
            ax = axes[row][col]
            for key in ("bf16", "cts"):
                raw = series[key][comp]
                steps = list(range(1, len(raw) + 1))
                keep = [s for s in steps if s >= PLOT_FROM]
                ax.plot(keep, raw[PLOT_FROM - 1:], color=COLORS[key], linewidth=0.5, alpha=0.12)
                ax.plot(keep, ema(raw)[PLOT_FROM - 1:], color=COLORS[key], linewidth=1.8,
                        label=LABELS[key])
            ax.axvline(RESUME_AT, color="#888", linewidth=0.9, linestyle=(0, (2, 3)))

            ends = {k: ema(series[k][comp])[-1] for k in series}
            at_common = {k: ema(series[k][comp])[shortest - 1] for k in series}
            box = [f"bf16 {ends['bf16']:.5f} @{last['bf16']:,}",
                   f"cts  {ends['cts']:.5f} @{last['cts']:,}"]
            if shortest == STEPS:
                box += [f"Δ {shortest - 499:,}-{shortest:,} end  "
                        f"{(at_common['cts'] - at_common['bf16']) / at_common['bf16']:+.2%}"]
            else:
                box += [f"common end {shortest:,}",
                        f"  bf16 {at_common['bf16']:.5f}",
                        f"  cts  {at_common['cts']:.5f}  "
                        f"{(at_common['cts'] - at_common['bf16']) / at_common['bf16']:+.2%}"]
            ax.text(0.97, 0.97, "\n".join(box),
                    transform=ax.transAxes, ha="right", va="top", fontsize=8.5, family="monospace",
                    bbox={"facecolor": "white", "edgecolor": "#c0c0c0", "alpha": 0.9})
            if row == 0:
                d_act = window_delta(series["cts"]["action"], series["bf16"]["action"], shortest)
                d_ross = window_delta(series["cts"]["ross"], series["bf16"]["ross"], shortest)
                tag = "" if shortest == STEPS else f" · common end {shortest:,}"
                ax.set_title(
                    f"seed {seed}/{seed}\nΔ {shortest-499:,}-{shortest:,} nats: "
                    f"action {d_act:+.4f} · ROSS {d_ross:+.4f}{tag}",
                    fontsize=10.5,
                )
            if row == 1:
                ax.set_xlabel("step")
                ax.set_xlim(PLOT_FROM, STEPS)
            ax.legend(loc="lower left", frameon=False, fontsize=9)
            ax.grid(True, color="#d0d0d0", linewidth=0.6, alpha=0.7)
            if args.no_sharey:
                # scale to the EMA band, not the per-step spikes, so the split is legible
                lo = min(min(ema(series[k][comp])[PLOT_FROM - 1:]) for k in ("bf16", "cts"))
                hi = max(max(ema(series[k][comp])[PLOT_FROM - 1:]) for k in ("bf16", "cts"))
                pad = (hi - lo) * 0.12 or 0.01
                ax.set_ylim(lo - pad, hi + pad)

        print(f"seed {seed}: bf16 {last['bf16']} steps, cts {last['cts']} steps, "
              f"common window ends {shortest}")
        for w_end in (RESUME_AT, shortest):
            if w_end <= shortest:
                print(f"  Δ {w_end - 499:,}-{w_end:,}: "
                      f"action {window_delta(series['cts']['action'], series['bf16']['action'], w_end):+.4f} · "
                      f"ROSS {window_delta(series['cts']['ross'], series['bf16']['ross'], w_end):+.4f}")

        # per seed: last/shortest are rebound on each iteration
        if last["bf16"] == last["cts"] == STEPS:
            note = "both arms complete at 8,000"
        elif last["cts"] < last["bf16"]:
            note = f"CTS arm in flight to {last['cts']:,}, BF16 complete — compared at {shortest:,}"
        else:
            note = f"BF16 arm still queued, CTS complete — compared at {shortest:,}"
        axes[1][col].text(0.5, -0.16, f"seed {seed}: {note}", transform=axes[1][col].transAxes,
                          ha="center", va="top", fontsize=9, color="#555")

    axes[0][0].set_ylabel("action loss")
    axes[1][0].set_ylabel("ROSS loss")
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
