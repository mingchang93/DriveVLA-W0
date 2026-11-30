#!/usr/bin/env bash
# HIF8_LAYER 探针的端到端冒烟：Qwen3-VL-2B + HiF8-DTS，默认 4 步。
#
# 只验证探针这条链，不验证精度：
#   1) 只开 HIF8_LAYER、不开 HIF8_PROBE，量化器仍会调 record()（probe.ON）
#   2) on_step_begin -> set_step(global_step+1) 的步号与 train.log 对得上
#   3) CSV 里真的有 g/w 的逐层行，且同一 (step,role) 的层数 = 量化层数
#
# interval=2 让 4 步里出现两次 scale 刷新，ratio 才有东西可看。
set -e
cd /mnt/sfs_turbo/lmc/DriveVLA-W0

STEPS=${STEPS:-4}
OUT=${OUT:-$PWD/logs/smoke_hif8_layer_20261130}
# 容器里没有激活 venv 时 torchrun 不在 PATH 上，这里补一下（可用 VENV 覆盖）
export PATH="${VENV:-/mnt/sfs_turbo/lmc/venv-hif8}/bin:$PATH"
export DEVICE=npu HCCL_DETERMINISTIC=TRUE INF_NAN_MODE_ENABLE=1
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONPATH="$PWD:$PWD/reference/Qwen2.5-VL/qwen-vl-finetune${PYTHONPATH:+:$PYTHONPATH}"

# 探针：窄表从第 1 步开始每步都采，只要 g 和 w
export HIF8_LAYER="$OUT/layer.csv"
export HIF8_LAYER_FROM=1
export HIF8_LAYER_EVERY=1
export HIF8_LAYER_WIN=0
export HIF8_LAYER_ROLES=g,w

mkdir -p "$OUT"
rm -f "$HIF8_LAYER"

torchrun --nproc_per_node=8 --nnodes=1 --node_rank=0 \
  --master_addr=127.0.0.1 --master_port=23461 \
  utils/train_qwen_vla.py \
  --model_name_or_path /mnt/sfs_turbo/models/Qwen3-VL-2B-Instruct \
  --dataset_type navsim2va_ross \
  --data_path logs/synth_qwen_data/synth_navsim.pkl \
  --data_root logs/synth_qwen_data/images \
  --action_tokenizer_path "$PWD/configs/fast" \
  --actions_format fast --action_dim 3 --cur_frame_idx 3 --future_nums 8 \
  --use_previous_actions false \
  --max_pixels 150528 --min_pixels 12544 --model_max_length 4096 \
  --tune_mm_llm true --tune_mm_mlp true --tune_mm_vision true \
  --deepspeed "$PWD/scripts/sft/zero3_offload.json" \
  --output_dir "$OUT/navsim" \
  --bf16 True --fp16 False --tf32 False --attn_type sdpa \
  --learning_rate 1e-4 --weight_decay 0.1 \
  --lr_scheduler_type cosine_with_min_lr \
  --lr_scheduler_kwargs '{"min_lr": 1e-6}' \
  --max_grad_norm 5.0 --adam_beta1 0.9 --adam_beta2 0.95 --adam_epsilon 1e-6 \
  --max_steps "$STEPS" --warmup_steps 1 \
  --per_device_train_batch_size 2 --gradient_accumulation_steps 1 \
  --gradient_checkpointing True --dataloader_num_workers 4 --dataloader_shuffle true \
  --hif8 dts --hif8_interval 2 \
  --seed 42 --save_strategy no --eval_strategy no --logging_steps 1 --report_to none

echo "=== layer.csv ==="
head -3 "$HIF8_LAYER" 2>/dev/null || echo "没有 csv"
wc -l "$HIF8_LAYER" 2>/dev/null
echo "=== 每步多少行 ==="
awk -F, 'NR>1 {c[$1" "$2]++} END {for (k in c) print k, c[k]}' "$HIF8_LAYER" 2>/dev/null | sort -n | head -20
