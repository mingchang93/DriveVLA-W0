#!/usr/bin/env python3
"""Zero-shot navtest report for the four seed-43 4k arms (2026-12-08).

Reads the per-scene CSVs written by run_pdm_score.py and prints

  * the mean PDMS / hard-flag / soft-term table for every tag, and
  * a paired comparison against --base over the scenes both arms scored.

Units: metrics are means x100. A delta in "pd" is one unit of that x100 scale.
The t values are window-level (12,146 windows over 136 NAVSIM scenes, adjacent
windows share 11 of 12 future steps), so they overstate precision ~1.4x by
cluster inflation; treat |t| < 2 as unresolved.

    python3 zeroshot4k_report.py --base zs4k_bf16_s43_ungrouped \
        zs4k_bf16_s43_grouped zs4k_cts196_s43_ungrouped zs4k_cts196_s43_grouped
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import statistics as st
from pathlib import Path

DEFAULT_WORKSPACE = os.environ.get(
    "NAVSIM_WORKSPACE", "/mnt/sfs_turbo/zyc/drivevla-w0-zyc/navsim_workspace"
)
DEFAULT_TAGS = (
    "zs4k_bf16_s43_ungrouped",
    "zs4k_bf16_s43_grouped",
    "zs4k_cts196_s43_ungrouped",
    "zs4k_cts196_s43_grouped",
)
METRICS = (
    ("no_at_fault_collisions", "NC"),
    ("drivable_area_compliance", "DAC"),
    ("driving_direction_compliance", "DDC"),
    ("ego_progress", "EP"),
    ("time_to_collision_within_bound", "TTC"),
    ("comfort", "comfort"),
)


def load(workspace: Path, tag: str) -> dict[str, dict[str, float]]:
    pattern = str(workspace / "exp" / f"eval_{tag}_full" / "*" / "*.csv")
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise SystemExit(f"no CSV for {tag}: {pattern}")
    rows: dict[str, dict[str, float]] = {}
    with open(paths[-1], newline="") as fh:
        for row in csv.DictReader(fh):
            token = row.get("token")
            if not token or token == "average":
                continue
            rows[token] = {k: float(row[k]) for k, _ in METRICS}
            rows[token]["score"] = float(row["score"])
    return rows


def mean(rows: dict[str, dict[str, float]], token: str) -> float:
    return 100.0 * st.fmean(r[token] for r in rows.values())


def paired(base: dict, arm: dict, key: str) -> tuple[float, float]:
    common = sorted(base.keys() & arm.keys())
    diffs = [100.0 * (arm[t][key] - base[t][key]) for t in common]
    delta = st.fmean(diffs)
    sd = st.stdev(diffs) if len(diffs) > 1 else 0.0
    t = delta / (sd / len(diffs) ** 0.5) if sd else float("nan")
    return delta, t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", type=Path, default=Path(DEFAULT_WORKSPACE))
    ap.add_argument("--base", default=None)
    ap.add_argument("tags", nargs="*", default=list(DEFAULT_TAGS))
    args = ap.parse_args()

    tags = list(args.tags)
    if args.base and args.base not in tags:
        tags.insert(0, args.base)
    data = {tag: load(args.workspace, tag) for tag in tags}

    head = f"{'tag':30s} {'scenes':>6s} {'PDMS':>8s}" + "".join(
        f" {short:>7s}" for _, short in METRICS
    )
    print(head)
    print("-" * len(head))
    for tag, rows in data.items():
        line = f"{tag:30s} {len(rows):6d} {mean(rows, 'score'):8.3f}"
        line += "".join(f" {mean(rows, key):7.3f}" for key, _ in METRICS)
        print(line)

    if not args.base:
        return
    base = data[args.base]
    print(f"\npaired against {args.base} (dPDMS in pd = 1/100 of a PDMS point):")
    print(f"{'tag':30s} {'n':>6s} {'dPDMS':>8s} {'t':>6s}" + "".join(
        f" {short:>8s}" for _, short in METRICS
    ))
    for tag, rows in data.items():
        if tag == args.base:
            continue
        common = len(base.keys() & rows.keys())
        d, t = paired(base, rows, "score")
        cells = "".join(f" {paired(base, rows, key)[0]:8.3f}" for key, _ in METRICS)
        print(f"{tag:30s} {common:6d} {d:8.3f} {t:6.2f}{cells}")


if __name__ == "__main__":
    main()
