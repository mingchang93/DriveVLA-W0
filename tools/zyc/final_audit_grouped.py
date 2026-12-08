#!/usr/bin/env python3
"""Consolidated acceptance audit for the 2026-12-08 grouped-order batch."""

import argparse
import csv
import glob
import json
import re
from functools import reduce
from pathlib import Path


RUNS = (
    ("cts_s43", "pt_cts196_mb12_grouped_s43_o43_4000", 4000, True),
    ("cts_s47", "pt_cts196_mb12_grouped_s47_o47_4000", 4000, True),
    ("bf16_s43", "pt_bf16_mb12_grouped_s43_o43_4000", 4000, False),
    ("cts_s50", "pt_cts196_mb12_grouped_s50_o50_4000", 4000, True),
    ("cts_s42_2k", "pt_cts196_mb12_grouped_s42_o42_2000", 2000, True),
)
LABEL_RE = re.compile(r"layers\.(0|14|27)\.")
GROUPED_RE = re.compile(
    r"\[GroupedOrder\].*pure=([0-9.]+).*"
    r"block_scenes\(median=([0-9.]+) mean=([0-9.]+) "
    r"p90=([0-9.]+) max=([0-9]+)\).*set_equal=True"
)
LOSS_RE = re.compile(r"\{'loss':\s*([0-9.eE+-]+),")
MODULES = {
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
}
EXPECTED_PROBE = {
    f"layers.{layer}.{module}"
    for layer in (0, 14, 27)
    for module in MODULES
}


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def audit_probe(run_dir):
    probe_paths = sorted(run_dir.glob("probe_rank*.csv"))
    assert len(probe_paths) == 8, f"probe ranks={len(probe_paths)}"
    per_role_rows = {}
    for path in probe_paths:
        by_role = {}
        rows = csv_rows(path)
        assert rows, f"{path.name}: empty"
        for row in rows:
            label = row["label"]
            assert LABEL_RE.search(label), f"{path.name}: bad label {label}"
            by_role.setdefault(row["role"], set()).add(label)
        for role in ("x", "g", "w"):
            normalized = {
                label[label.index("layers.") :]
                .replace(".self_attn.", ".")
                .replace(".mlp.", ".")
                for label in by_role.get(role, set())
            }
            assert normalized == EXPECTED_PROBE, (
                f"{path.name}: role={role} labels mismatch"
            )
            per_role_rows[role] = len(rows)

    layer_rows = csv_rows(run_dir / "layer.csv")
    by_role = {}
    for row in layer_rows:
        by_role.setdefault(row["role"], set()).add(row["label"])
    for role in ("x", "g", "w"):
        assert len(by_role.get(role, set())) == 196, (
            f"layer.csv role={role}: {len(by_role.get(role, set()))}"
        )
    return {
        "rank_files": len(probe_paths),
        "labels_per_role": 21,
        "layer_labels_per_role": 196,
        "rows_per_rank_role": per_role_rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--runs-root",
        default="/mnt/sfs_turbo/lmc/runs/grouped_20261208",
    )
    parser.add_argument("--json-out")
    args = parser.parse_args()
    root = Path(args.runs_root)

    results = []
    for label, dirname, expected_steps, cts in RUNS:
        run_dir = root / dirname
        train_log = (run_dir / "train.log").read_text(errors="ignore")
        assert "TRAIN_EXIT=0" in train_log, f"{label}: TRAIN_EXIT"
        assert "samples=768000" in train_log, f"{label}: pair budget"
        grouped_match = GROUPED_RE.search(train_log)
        assert grouped_match, f"{label}: grouped log missing"
        pure, median, mean, p90, maximum = grouped_match.groups()
        pure, median, mean, p90, maximum = (
            float(pure),
            float(median),
            float(mean),
            float(p90),
            int(maximum),
        )
        assert pure >= 0.70
        assert median == 1.0
        assert mean <= 1.5
        assert p90 <= 2.0
        assert maximum == 2

        losses = [float(value) for value in LOSS_RE.findall(train_log)]
        assert len(losses) == expected_steps, (
            f"{label}: losses={len(losses)} expected={expected_steps}"
        )
        ema = reduce(lambda acc, value: 0.99 * acc + 0.01 * value, losses, losses[0])

        checkpoint = run_dir / f"checkpoint-{expected_steps}"
        state = json.loads((checkpoint / "trainer_state.json").read_text())
        assert int(state["global_step"]) == expected_steps
        assert (checkpoint / f"global_step{expected_steps}").exists()
        assert (checkpoint / "rng_state_0.pth").stat().st_size > 0
        shards = list(run_dir.glob("model-*.safetensors"))
        assert len(shards) == 2, f"{label}: model shards={len(shards)}"

        if cts:
            quant = int(
                re.search(r"量化\s+(\d+)\s+个 Linear", train_log).group(1)
            )
            assert quant == 196
            probe = audit_probe(run_dir)
        else:
            quant = 0
            probe = None
        assert (run_dir / "samples.jsonl").stat().st_size > 0

        results.append(
            {
                "arm": label,
                "run_dir": str(run_dir),
                "steps": expected_steps,
                "train_exit": 0,
                "samples": 768000,
                "loss_points": len(losses),
                "ema_0.99": ema,
                "last_loss": losses[-1],
                "pure": pure,
                "block_scene_median": median,
                "block_scene_mean": mean,
                "block_scene_p90": p90,
                "block_scene_max": maximum,
                "quantized_linears": quant,
                "model_shards": len(shards),
                "probe": probe,
            }
        )

    print("arm\testeps\tEMA0.99\tlast\tpure\tmean\tp90\tmax\tquant\tprobes")
    for row in results:
        probes = "n/a" if row["probe"] is None else "PASS"
        print(
            f"{row['arm']}\t{row['steps']}\t{row['ema_0.99']:.6f}\t"
            f"{row['last_loss']:.6f}\t{row['pure']:.6f}\t"
            f"{row['block_scene_mean']:.3f}\t{row['block_scene_p90']:.1f}\t"
            f"{row['block_scene_max']}\t{row['quantized_linears']}\t{probes}"
        )
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(results, indent=2, sort_keys=True) + "\n"
        )
    print("PASS all five grouped-order arms")


if __name__ == "__main__":
    main()
