#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/models/Qwen3-VL-8B-Instruct}"
SD_MODEL_PATH="${SD_MODEL_PATH:-/models/stable-diffusion-v1-5}"
DATA_PATH="${DATA_PATH:-/opt/drivevla/data/ross_mock/ross_mock.pkl}"
DATA_ROOT="${DATA_ROOT:-/opt/drivevla/data/ross_mock/images}"
ACTION_TOKENIZER_PATH="${ACTION_TOKENIZER_PATH:-/opt/drivevla/configs/fast}"
OUTPUT_DIR="${OUTPUT_DIR:-/outputs/ross_run}"
NPROC="${NPROC:-8}"
BATCH_SIZE="${BATCH_SIZE:-24}"
STEPS="${STEPS:-50}"
ATTN="${ATTN:-fa2}"
MAX_PIXELS="${MAX_PIXELS:-1280000}"
ZERO_STAGE="${ZERO_STAGE:-2}"

if [[ "${1:-}" == "--check" ]]; then
    exec python - "$MODEL_PATH" "$SD_MODEL_PATH" "$DATA_PATH" <<'PY'
import importlib.metadata
import os
import pickle
import sys

import torch
import torch_npu
import transformers
from PIL import Image

model_path, sd_path, data_path = sys.argv[1:4]
required = [
    os.path.join(model_path, "config.json"),
    os.path.join(sd_path, "unet", "config.json"),
    os.path.join(sd_path, "vae", "config.json"),
    os.path.join(sd_path, "scheduler", "scheduler_config.json"),
    data_path,
]
missing = [path for path in required if not os.path.isfile(path)]
if missing:
    raise SystemExit("missing required inputs:\n" + "\n".join(missing))

with open(data_path, "rb") as handle:
    scenes = pickle.load(handle)
image_paths = scenes[0]["image"][:2]
sizes = []
for path in image_paths:
    with Image.open(path) as image:
        sizes.append(image.size)

print(f"torch={torch.__version__}")
print(f"torch_npu={torch_npu.__version__}")
print(f"transformers={transformers.__version__}")
print(f"deepspeed={importlib.metadata.version('deepspeed')}")
print(f"diffusers={importlib.metadata.version('diffusers')}")
print(f"npu_available={torch.npu.is_available()}")
print(f"visible_npus={torch.npu.device_count()}")
print(f"qwen_model={model_path}")
print(f"stable_diffusion={sd_path}")
print(f"ross_samples={len(scenes)}")
print(f"ross_image_sizes={sizes}")
print("self-check=OK")
PY
fi

exec bash /opt/drivevla/scripts/scripts_train/train_qwen_vla_navsim.sh \
    --model_name_or_path "$MODEL_PATH" \
    --sd_model_path "$SD_MODEL_PATH" \
    --data_path "$DATA_PATH" \
    --data_root "$DATA_ROOT" \
    --action_tokenizer_path "$ACTION_TOKENIZER_PATH" \
    --dataset_type navsim2va_ross \
    --device npu \
    --ngpus "$NPROC" \
    --batch_size "$BATCH_SIZE" \
    --grad_accum 1 \
    --num_workers 0 \
    --pin_memory false \
    --max_steps "$STEPS" \
    --save_model false \
    --save_steps 1000000 \
    --logging_steps 1 \
    --warmup_steps 5 \
    --attn_type "$ATTN" \
    --max_pixels "$MAX_PIXELS" \
    --model_max_length 4096 \
    --zero_stage "$ZERO_STAGE" \
    --eval_strategy no \
    --report_to none \
    --output_dir "$OUTPUT_DIR" \
    "$@"
