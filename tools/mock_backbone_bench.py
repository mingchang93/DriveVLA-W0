#!/usr/bin/env python3
"""Run the Qwen3-VL backbone over a fixed messages/images mock JSON.

This is a throughput harness, not a learning-data pipeline. It intentionally
uses the stock Qwen3-VL backbone because the mock sample has one image and no
driving actions, while DriveVLA-W0's ROSS wrapper requires two image/action
segments.
"""

import argparse
import json
import os
import statistics
import time

import torch
from accelerate import Accelerator
from accelerate.utils import DeepSpeedPlugin
from PIL import Image
from torch.optim import SGD
from torch.utils.data import DataLoader, Dataset
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from transformers.optimization import get_linear_schedule_with_warmup


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--deepspeed_config")
    parser.add_argument("--no_deepspeed", action="store_true")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--attn", default="sdpa")
    parser.add_argument("--output", default="/tmp/mock_backbone_steps.json")
    return parser.parse_args()


class FixedMockDataset(Dataset):
    def __init__(self, item, length):
        self.item = item
        self.length = length

    def __len__(self):
        return self.length

    def __getitem__(self, _):
        return self.item


class RepeatCollator:
    def __call__(self, instances):
        first = instances[0]
        batch = {}
        for key, value in first.items():
            if torch.is_tensor(value):
                batch[key] = torch.cat([value] * len(instances), dim=0)
        return batch


def load_item(data_path, processor):
    with open(data_path, encoding="utf-8") as handle:
        sample = json.load(handle)[0]

    root = os.path.dirname(data_path)
    image = Image.open(os.path.join(root, sample["images"][0])).convert("RGB")
    user_text = sample["messages"][0]["content"].replace("<image>\n", "", 1)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": user_text},
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": sample["messages"][1]["content"]}],
        },
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    inputs = processor(text=[text], images=[image], return_tensors="pt")
    inputs["labels"] = inputs["input_ids"].clone()

    grid = inputs["image_grid_thw"][0]
    image_tokens = int(grid.prod().item() // processor.image_processor.merge_size**2)
    input_tokens = int(inputs["input_ids"].shape[1])
    return inputs, {
        "grid_thw": grid.tolist(),
        "image_tokens": image_tokens,
        "text_tokens": input_tokens - image_tokens,
        "total_tokens": input_tokens,
        "vit_patch_tokens": int(grid.prod().item()),
    }


def main():
    args = parse_args()
    if args.no_deepspeed:
        run_data_parallel_probe(args)
        return
    if not args.deepspeed_config:
        raise ValueError("--deepspeed_config is required with DeepSpeed")
    ds_plugin = DeepSpeedPlugin(
        hf_ds_config=args.deepspeed_config,
        gradient_accumulation_steps=1,
    )
    accelerator = Accelerator(mixed_precision="bf16", deepspeed_plugin=ds_plugin)

    processor = AutoProcessor.from_pretrained(args.model)
    item, shape = load_item(args.data, processor)
    if accelerator.is_main_process:
        print(f"SHAPE {json.dumps(shape)}", flush=True)

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        attn_implementation=args.attn,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    # SGD has no momentum state. This is a shape/throughput probe, so avoiding
    # a multi-tens-of-GB Adam state is more useful than an optimizer-quality run.
    optimizer = SGD(model.parameters(), lr=args.lr)
    world_size = accelerator.num_processes
    dataset_length = args.batch_size * args.steps * world_size
    loader = DataLoader(
        FixedMockDataset(item, dataset_length),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        collate_fn=RepeatCollator(),
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=5, num_training_steps=args.steps
    )
    model, optimizer, loader, scheduler = accelerator.prepare(
        model, optimizer, loader, scheduler
    )

    times = []
    losses = []
    for step, batch in enumerate(loader, start=1):
        if step == 1:
            batch = accelerator.prepare(batch)
        torch.npu.synchronize()
        started = time.perf_counter()
        with accelerator.accumulate(model):
            outputs = model(**batch)
            loss = outputs.loss
            accelerator.backward(loss)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
        torch.npu.synchronize()
        elapsed = time.perf_counter() - started
        loss_value = float(loss.detach().float().cpu())
        times.append(elapsed)
        losses.append(loss_value)
        if accelerator.is_main_process:
            print(
                f"STEP {step} time_s {elapsed:.6f} loss {loss_value:.6f}",
                flush=True,
            )
        if step >= args.steps:
            break

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        measured = times[args.warmup :]
        summary = {
            "shape": shape,
            "world_size": world_size,
            "batch_size_per_rank": args.batch_size,
            "global_batch": world_size * args.batch_size,
            "steps": len(times),
            "measurement_steps": [args.warmup + 1, len(times)],
            "step_times_s": times,
            "losses": losses,
            "median_step_s": statistics.median(measured),
            "mean_step_s": statistics.mean(measured),
            "samples_per_s": (
                world_size * args.batch_size * len(measured) / sum(measured)
            ),
            "tokens_per_s": (
                world_size
                * args.batch_size
                * shape["total_tokens"]
                * len(measured)
                / sum(measured)
            ),
        }
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
        print(f"SUMMARY {json.dumps(summary)}", flush=True)

    accelerator.end_training()


def run_data_parallel_probe(args):
    """Run on every local NPU without optimizer-state replication or DDP.

    Each rank executes the same fixed-shape forward/backward independently.
    This fits the 8B model where ZeRO-2 cannot on 92 GB cards and still gives a
    valid per-device compute rate; the aggregate is world_size times that rate.
    """
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    torch.npu.set_device(local_rank)
    device = torch.device("npu", local_rank)

    processor = AutoProcessor.from_pretrained(args.model)
    item, shape = load_item(args.data, processor)
    if local_rank == 0:
        print(f"SHAPE {json.dumps(shape)}", flush=True)

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        attn_implementation=args.attn,
    ).to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    optimizer = SGD(model.parameters(), lr=args.lr)

    loader = DataLoader(
        FixedMockDataset(item, args.batch_size * args.steps),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        collate_fn=RepeatCollator(),
    )

    times = []
    losses = []
    for step, batch in enumerate(loader, start=1):
        batch = {key: value.to(device) for key, value in batch.items()}
        torch.npu.synchronize()
        started = time.perf_counter()
        outputs = model(**batch)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.npu.synchronize()
        elapsed = time.perf_counter() - started
        loss_value = float(loss.detach().float().cpu())
        times.append(elapsed)
        losses.append(loss_value)
        if local_rank == 0:
            print(
                f"STEP {step} time_s {elapsed:.6f} loss {loss_value:.6f}",
                flush=True,
            )
        if step >= args.steps:
            break

    if local_rank == 0:
        measured = times[args.warmup :]
        summary = {
            "mode": "independent_data_parallel_forward_backward",
            "shape": shape,
            "world_size": world_size,
            "batch_size_per_rank": args.batch_size,
            "global_batch": world_size * args.batch_size,
            "steps": len(times),
            "measurement_steps": [args.warmup + 1, len(times)],
            "step_times_s": times,
            "losses": losses,
            "median_step_s": statistics.median(measured),
            "mean_step_s": statistics.mean(measured),
            "samples_per_s": (
                world_size * args.batch_size * len(measured) / sum(measured)
            ),
            "tokens_per_s": (
                world_size
                * args.batch_size
                * shape["total_tokens"]
                * len(measured)
                / sum(measured)
            ),
        }
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
        print(f"SUMMARY {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
