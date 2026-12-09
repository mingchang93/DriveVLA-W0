#!/usr/bin/env python3
"""Raw per-step loss spread: 2026-12-08 grouped order vs its ungrouped counterpart.

Pairing rule: same model seed, same order seed, same data_seed=42, same
`disjoint_2va` 768k pool, mb 12 x 8 = gbs 96 -- only the 12-window scene grouping
of the first 384k windows differs. `grouped_s42_o42` stopped at 2,000 steps, so
that pair is compared on steps 1-2,000 only.

Log choice is explicit because the two 4k arms that were resumed to 8k keep
their 0-4,000 log in a rotated `train.log.attempt-*` while `train.log` now holds
steps 4,001-8,000.

    python3 loss_spread_grouped.py [--root /mnt/sfs_turbo/lmc/runs]
"""

from __future__ import annotations

import argparse
import re
import statistics as st
from pathlib import Path

PAIRS = (
    (
        "CTS s43",
        "cts_mb12_20261202/pt_cts196_mb12_ds42_s43_o43",
        "train.log.attempt-20261204_223508",
        "grouped_20261208/pt_cts196_mb12_grouped_s43_o43_4000",
        "train.log",
        4000,
    ),
    (
        "CTS s47",
        "cts_mb12_20261205/pt_cts196_mb12_ds42_s47_o47",
        "train.log",
        "grouped_20261208/pt_cts196_mb12_grouped_s47_o47_4000",
        "train.log",
        4000,
    ),
    (
        "CTS s50",
        "cts_mb12_20261205/pt_cts196_mb12_ds42_s50_o50",
        "train.log",
        "grouped_20261208/pt_cts196_mb12_grouped_s50_o50_4000",
        "train.log",
        4000,
    ),
    (
        "CTS s42",
        "cts_mb12_20261202/pt_cts196_mb12_ds42_s42_o42",
        "train.log.attempt-20261204_223513",
        "grouped_20261208/pt_cts196_mb12_grouped_s42_o42_2000",
        "train.log",
        2000,
    ),
    (
        "BF16 s43",
        "bf16mb12_20261203/pt_bf16_mb12_2va_20261203_s43_o43",
        "train.log.attempt-20261205_105143",
        "grouped_20261208/pt_bf16_mb12_grouped_s43_o43_4000",
        "train.log",
        4000,
    ),
)


def read(path: Path) -> list[float]:
    if not path.exists():
        raise SystemExit(f"missing log: {path}")
    return [
        float(v) for v in re.findall(r"\{'loss':\s*([0-9.eE+-]+),", path.read_text(errors="ignore"))
    ]


def pct(xs: list[float], q: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * len(s)))]


def ema_series(xs: list[float], alpha: float = 0.99) -> list[float]:
    out, acc = [], xs[0]
    for x in xs:
        acc = alpha * acc + (1 - alpha) * x
        out.append(acc)
    return out


def ema(xs: list[float], alpha: float = 0.99) -> float:
    return ema_series(xs, alpha)[-1]


def describe(xs: list[float]) -> dict:
    return {
        "mean": st.fmean(xs),
        "sd": st.pstdev(xs),
        "iqr": pct(xs, 0.75) - pct(xs, 0.25),
        "p01": pct(xs, 0.01),
        "p99": pct(xs, 0.99),
        "min": min(xs),
        "max": max(xs),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/mnt/sfs_turbo/lmc/runs"))
    args = ap.parse_args()

    print("per-arm raw loss, steps 500-1500 (after warm-up)")
    print(f"{'arm':22s} {'n':>5s} {'mean':>7s} {'sd':>6s} {'IQR':>6s} "
          f"{'p01':>6s} {'p99':>6s} {'min':>6s} {'max':>6s} {'sd_res':>7s} {'EMA@end':>8s}")
    data = {}
    for label, ug_dir, ug_log, g_dir, g_log, steps in PAIRS:
        for kind, run, log in (("ungrouped", ug_dir, ug_log), ("grouped", g_dir, g_log)):
            xs = read(args.root / run / log)
            if len(xs) < steps:
                raise SystemExit(f"{run}/{log}: {len(xs)} points, expected {steps}")
            xs = xs[:steps]
            data[(label, kind)] = xs
            d = describe(xs[499:1500])
            resid = [v - e for v, e in zip(xs, ema_series(xs))]
            d["sd_res"] = st.pstdev(resid[499:1500])
            print(f"{label + ' ' + kind:22s} {len(xs):5d} {d['mean']:7.4f} {d['sd']:6.4f} "
                  f"{d['iqr']:6.4f} {d['p01']:6.4f} {d['p99']:6.4f} "
                  f"{d['min']:6.3f} {d['max']:6.3f} {d['sd_res']:7.4f} {ema(xs):8.4f}")

    print("\ngrouped vs ungrouped, same seed/order, same window")
    print(f"{'pair':9s} {'steps':>5s} {'sd_ug':>6s} {'sd_g':>6s} {'ratio':>6s} "
          f"{'N_eff*':>6s} {'r_res':>6s} {'dMean':>7s} {'dEMA_end':>8s} {'dIQR':>6s} {'dp99':>6s}")
    for label, *_rest, steps in PAIRS:
        ug, g = data[(label, "ungrouped")], data[(label, "grouped")]
        a, b = describe(ug[499:1500]), describe(g[499:1500])
        for series, d in ((ug, a), (g, b)):
            resid = [v - e for v, e in zip(series, ema_series(series))]
            d["sd_res"] = st.pstdev(resid[499:1500])
        ratio = b["sd"] / a["sd"]
        print(f"{label:9s} {steps:5d} {a['sd']:6.4f} {b['sd']:6.4f} {ratio:6.2f} "
              f"{96 / ratio ** 2:6.1f} {b['sd_res'] / a['sd_res']:6.2f} "
              f"{b['mean'] - a['mean']:+7.4f} "
              f"{ema(g) - ema(ug):+8.4f} {b['iqr'] - a['iqr']:+6.4f} {b['p99'] - a['p99']:+6.4f}")
    print("\n* N_eff = 96 / ratio^2: independent draws per gbs 96 step implied by the"
          " variance ratio (96 windows/step; grouped steps hold ~9.3 distinct scenes)")


if __name__ == "__main__":
    main()
