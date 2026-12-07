#!/usr/bin/env python3
"""Validate the grouped-run probe files before accepting an arm."""

import argparse
import csv
import glob
import os
import re


LABELS = re.compile(r"layers\.(0|14|27)\.")
MODULES = {
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
}


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir")
    parser.add_argument("--expect-ranks", type=int, default=8)
    parser.add_argument("--expect-layer-roles", default="x,g,w")
    args = parser.parse_args()

    probe_paths = sorted(glob.glob(os.path.join(args.run_dir, "probe_rank*.csv")))
    if len(probe_paths) != args.expect_ranks:
        raise SystemExit(
            f"probe rank files: expected {args.expect_ranks}, got {len(probe_paths)}"
        )

    expected = {
        f"layers.{layer}.{module}"
        for layer in (0, 14, 27)
        for module in MODULES
    }
    sample_rows = {}
    for path in probe_paths:
        rows = read_rows(path)
        if not rows:
            raise SystemExit(f"{path}: no data rows")
        by_role = {}
        for row in rows:
            label = row["label"]
            if not LABELS.search(label):
                raise SystemExit(f"{path}: unexpected label {label}")
            if label.rsplit(".", 1)[-1] not in MODULES:
                raise SystemExit(f"{path}: unexpected module {label}")
            by_role.setdefault(row["role"], set()).add(label)
        for role in args.expect_layer_roles.split(","):
            labels = by_role.get(role, set())
            short = {
                label[label.index("layers.") :]
                .replace(".self_attn.", ".")
                .replace(".mlp.", ".")
                for label in labels
            }
            if short != expected:
                missing = sorted(expected - short)
                extra = sorted(short - expected)
                raise SystemExit(
                    f"{path}: role {role} expected 21 labels, "
                    f"missing={missing} extra={extra}"
                )
            sample_rows[role] = len(rows)

    layer_path = os.path.join(args.run_dir, "layer.csv")
    layer_rows = read_rows(layer_path)
    if not layer_rows:
        raise SystemExit(f"{layer_path}: no data rows")
    by_role = {}
    for row in layer_rows:
        by_role.setdefault(row["role"], set()).add(row["label"])
    for role in args.expect_layer_roles.split(","):
        count = len(by_role.get(role, set()))
        if count != 196:
            raise SystemExit(
                f"{layer_path}: role {role} has {count} labels, expected 196"
            )

    sample_log = os.path.join(args.run_dir, "samples.jsonl")
    if not os.path.isfile(sample_log) or os.path.getsize(sample_log) == 0:
        raise SystemExit(f"{sample_log}: missing or empty")

    print(
        f"PASS probes: ranks={len(probe_paths)} "
        f"labels_per_role=21 layer_labels_per_role=196 "
        f"sample_rows={sample_rows}"
    )


if __name__ == "__main__":
    main()
