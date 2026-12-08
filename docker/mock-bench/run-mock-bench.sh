#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/models/Qwen3-VL-8B-Instruct}"
DATA_PATH="${DATA_PATH:-/opt/drivevla/data/mock_2500img_500txt/mock_1img_2500imgtok_500txttok_64samples.json}"
NPROC="${NPROC:-8}"
BATCH_SIZE="${BATCH_SIZE:-1}"
STEPS="${STEPS:-50}"
WARMUP="${WARMUP:-20}"
ATTN="${ATTN:-sdpa}"
OUTPUT_PATH="${OUTPUT_PATH:-/outputs/result.json}"

if [[ "${1:-}" == "--check" ]]; then
    exec python - "$MODEL_PATH" "$DATA_PATH" <<'PY'
import json
import os
import sys

import torch
import torch_npu
import transformers
from PIL import Image
from transformers import AutoProcessor

model_path, data_path = sys.argv[1:3]
if not os.path.isdir(model_path):
    raise SystemExit(f"model checkpoint not found: {model_path}")
if not os.path.isfile(data_path):
    raise SystemExit(f"mock data not found: {data_path}")
with open(data_path, encoding="utf-8") as handle:
    samples = json.load(handle)
image_path = os.path.join(os.path.dirname(data_path), samples[0]["images"][0])
with Image.open(image_path) as image:
    image = image.convert("RGB")
    image_size = image.size

processor = AutoProcessor.from_pretrained(model_path)
text = processor.apply_chat_template(
    [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": "dependency check"},
            ],
        }
    ],
    tokenize=False,
    add_generation_prompt=True,
)
processor(text=[text], images=[image], return_tensors="pt")

print(f"torch={torch.__version__}")
print(f"torch_npu={torch_npu.__version__}")
print(f"transformers={transformers.__version__}")
print(f"npu_available={torch.npu.is_available()}")
print(f"visible_npus={torch.npu.device_count()}")
print(f"model={model_path}")
print(f"samples={len(samples)}")
print(f"image_size={image_size}")
print("self-check=OK")
PY
fi

exec python -m torch.distributed.run \
    --standalone \
    --nnodes=1 \
    --nproc_per_node="$NPROC" \
    /opt/drivevla/mock_backbone_bench.py \
    --data "$DATA_PATH" \
    --model "$MODEL_PATH" \
    --batch_size "$BATCH_SIZE" \
    --steps "$STEPS" \
    --warmup "$WARMUP" \
    --attn "$ATTN" \
    --no-deepspeed \
    --output "$OUTPUT_PATH" \
    "$@"
