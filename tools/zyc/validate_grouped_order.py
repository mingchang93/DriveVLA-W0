#!/usr/bin/env python3
"""CPU-only validation of the grouped pair-order prefix."""

import argparse
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch
from transformers import AutoProcessor, AutoTokenizer


ROOT = "/mnt/sfs_turbo/lmc/DriveVLA-W0"
MODEL = "/mnt/sfs_turbo/models/Qwen3-VL-2B-Instruct"
DATA = "/mnt/sfs_turbo/zyc/official_pretrain_meta/meta/nuplan_processed_data_ndarray.pkl"
CAM = "/mnt/sfs_turbo/datasets/nuplan-v1.1/images"

sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "reference/Qwen2.5-VL/qwen-vl-finetune"))

from qwenvl.dataset import data_qwen_vla as dq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--order-seed", type=int, default=43)
    ap.add_argument("--remainder", action="store_true",
                    help="validate PAIR_ORDER_GROUP_REMAINDER=1 (tail grouped, head untouched)")
    opts = ap.parse_args()
    os.environ.setdefault("PAIR_ORDER_MODE", "grouped")
    os.environ.setdefault("PAIR_ORDER_GROUP_PREFIX", "384000")
    os.environ.setdefault("PAIR_ORDER_BLOCK", "12")
    if opts.remainder:
        os.environ["PAIR_ORDER_GROUP_REMAINDER"] = "1"
    dq.local_rank = 0

    processor = AutoProcessor.from_pretrained(MODEL, trust_remote_code=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    tokenizer.add_special_tokens(
        {"additional_special_tokens": ["<action_start>", "<action_end>"]}
    )
    tokenizer.boa_token = "<action_start>"
    tokenizer.eoa_token = "<action_end>"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    args = SimpleNamespace(
        model_type="qwen3_vl",
        image_processor=processor.image_processor,
        data_path=DATA,
        data_root=CAM,
        action_tokenizer_path=os.path.join(ROOT, "configs/fast"),
        actions_format="fast",
        use_actions=True,
        action_dim=3,
        action_hz=2,
        frames_per_second=10,
        va_gap_frames=10,
        use_previous_actions=True,
        cur_frame_idx=3,
        future_nums=8,
        max_pixels=147456,
        min_pixels=12544,
        seed=42,
        model_seed=opts.order_seed,
        nuplan_pair_sampling=True,
        nuplan_pair_sampling_mode="disjoint_2va",
        nuplan_pair_sample_count=768000,
        nuplan_holdout_validation=False,
        nuplan_validation_log_fraction=0.05,
        nuplan_validation_seed=20261127,
        nuplan_validation_pair_count=4096,
        return_raw_vae=True,
        return_masks=True,
    )

    dataset = dq.LazySupervisedNuplan2VAROSSDataset(
        tokenizer=tokenizer,
        data_args=args,
        dataset_role="train",
    )
    stats = dataset.grouped_order_stats
    required = {
        "prefix": 384000,
        "block": 12,
        "blocks": 32000,
        "block_scene_median": 1.0,
        "block_scene_max": 2,
    }
    for key, expected in required.items():
        actual = stats[key]
        if actual != expected:
            raise SystemExit(f"FAIL {key}: expected {expected}, got {actual}")
    if stats["pure_fraction"] < 0.70:
        raise SystemExit(
            f"FAIL pure_fraction {stats['pure_fraction']:.6f} < 0.70"
        )
    if stats["block_scene_mean"] > 1.5:
        raise SystemExit(
            f"FAIL block_scene_mean {stats['block_scene_mean']:.6f} > 1.5"
        )
    if stats["block_scene_p90"] > 2.0:
        raise SystemExit(
            f"FAIL block_scene_p90 {stats['block_scene_p90']:.6f} > 2.0"
        )
    if opts.remainder:
        if stats.get("head_untouched") != 384000 or stats.get("tail_grouped") != 384000:
            raise SystemExit(f"FAIL remainder span: {stats}")
        os.environ["PAIR_ORDER_MODE"] = "random"
        raw = dq.LazySupervisedNuplan2VAROSSDataset(
            tokenizer=tokenizer,
            data_args=args,
            dataset_role="train",
            shared_data=None,
        )
        os.environ["PAIR_ORDER_MODE"] = "grouped"
        if not np.array_equal(raw.pair_indices[:384000], dataset.pair_indices[:384000]):
            raise SystemExit("FAIL head order changed under remainder grouping")
        if not np.array_equal(
            np.sort(raw.pair_indices[384000:]), np.sort(dataset.pair_indices[384000:])
        ):
            raise SystemExit("FAIL tail set changed under remainder grouping")
        if len(set(dataset.pair_indices.tolist())) != 768000:
            raise SystemExit("FAIL pool coverage is not 768000 unique windows")
        print("PASS remainder: head unchanged, tail set preserved, full coverage")
    if dataset.num_duplicate_va_pairs != 0:
        raise SystemExit(
            f"FAIL duplicate VA pairs: {dataset.num_duplicate_va_pairs}"
        )
    sample = dataset._get_item(0)
    if "sample_meta" not in sample:
        raise SystemExit("FAIL first sample has no sample_meta")
    print(f"sample_meta={sample['sample_meta']}")
    os.environ["VLA_SAMPLE_LOG"] = "/tmp/grouped_sample_meta_test.jsonl"
    if os.path.exists("/tmp/grouped_sample_meta_test.jsonl"):
        os.remove("/tmp/grouped_sample_meta_test.jsonl")
    collator = dq.DataCollatorForSupervisedVLADataset(tokenizer)
    collator([sample])
    if not os.path.getsize("/tmp/grouped_sample_meta_test.jsonl"):
        raise SystemExit("FAIL collator did not write sample metadata")
    print("PASS collator sample metadata")

    # Restart from the same seed and prove the grouped order is reproducible.
    first_sha = dataset.pair_order_sha256
    dataset2 = dq.LazySupervisedNuplan2VAROSSDataset(
        tokenizer=tokenizer,
        data_args=args,
        dataset_role="train",
        shared_data=None,
    )
    if dataset2.pair_order_sha256 != first_sha:
        raise SystemExit("FAIL grouped order is not reproducible")

    print("PASS grouped order")
    print(f"pair_set_sha256={dataset.pair_set_sha256}")
    print(f"pair_order_sha256={first_sha}")
    print(f"stats={stats}")


if __name__ == "__main__":
    main()
