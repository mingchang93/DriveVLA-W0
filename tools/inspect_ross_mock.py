#!/usr/bin/env python3
"""Report the exact token budget of one ROSS mock sample."""

import argparse

from transformers import AutoProcessor, AutoTokenizer

from qwenvl.dataset.data_qwen_vla import LazySupervisedNavsim2VAROSSDataset
from qwenvl.train.argument import DataArguments


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--action_tokenizer", required=True)
    parser.add_argument("--max_pixels", type=int, default=1280000)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.add_special_tokens(
        {"additional_special_tokens": ["<action_start>", "<action_end>"]}
    )
    tokenizer.boa_token = "<action_start>"
    tokenizer.eoa_token = "<action_end>"

    processor = AutoProcessor.from_pretrained(args.model)
    data_args = DataArguments(
        dataset_type="navsim2va_ross",
        data_path=args.data,
        data_root=args.data_root,
        action_tokenizer_path=args.action_tokenizer,
        actions_format="fast",
        max_pixels=args.max_pixels,
        min_pixels=12544,
        cur_frame_idx=3,
        future_nums=8,
        use_previous_actions=False,
    )
    data_args.image_processor = processor.image_processor
    data_args.model_type = "qwen3vl"

    dataset = LazySupervisedNavsim2VAROSSDataset(tokenizer, data_args)
    sample = dataset[0]
    image_pad = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    total = int(sample["input_ids"].shape[-1])
    image_tokens = int((sample["input_ids"] == image_pad).sum())
    print(f"grid_thw={sample['image_grid_thw'].tolist()}")
    print(f"image_tokens={image_tokens}")
    print(f"text_and_action_tokens={total - image_tokens}")
    print(f"total_tokens={total}")


if __name__ == "__main__":
    main()
