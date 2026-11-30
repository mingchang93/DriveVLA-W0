#!/bin/bash
# Run full NAVSIM inference concurrently across nodes, but serialize PDMS scoring.
#
# Usage: eval_concurrent_inference_serial_score.sh <ckpt> <tag> <mini|full> [npus]
#
# The existing eval_ckpt.sh takes a global lock before inference. This variant
# takes the same lock only for the shared NAVSIM scoring phase. Inference writes
# to a tag-specific output directory, so distinct tags can run concurrently.
set -euo pipefail

CKPT=${1:?checkpoint directory}
TAG=${2:?experiment tag}
MODE=${3:-full}
NP=${4:-8}
SCORE_ONLY=${SCORE_ONLY:-0}
SCORE_THREADS=${SCORE_THREADS:-}

D=/mnt/sfs_turbo/lmc/DriveVLA-W0
W=/mnt/sfs_turbo/zyc/drivevla-w0-zyc
OUT=$W/navsim_workspace/eval_${TAG}_${MODE}
LOCKDIR=$W/navsim_workspace/.eval_full.lockdir

if [ "$MODE" = "mini" ]; then
  PKL=$W/navsim_workspace/mini_eval/mini.pkl
  YAML=$W/navsim_workspace/mini_eval/mini_tokens.yaml
  LOG_NAME=$(cat "$W/navsim_workspace/mini_eval/log_name.txt")
  FILTER="train_test_split.scene_filter.log_names=[$LOG_NAME]"
else
  PKL=$W/navsim_workspace/navtest_qwen_2va.pkl
  YAML=$W/navsim_workspace/navtest_tokens.yaml
  FILTER=""
fi

if [ "$SCORE_ONLY" = "0" ]; then
  rm -rf "$OUT/json_output"
  mkdir -p "$OUT/json_output"

  cd "$D"
  source /mnt/sfs_turbo/lmc/venv-hif8/bin/activate
  export PYTHONPATH="$D:$D/reference/Qwen2.5-VL/qwen-vl-finetune"
  export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
  export HCCL_CONNECT_TIMEOUT=1800

  echo "=== [1/2] concurrent inference $TAG ($MODE, $NP NPUs) ==="
  torchrun --nproc_per_node="$NP" --master_port="${EVAL_PORT:-$((25300 + RANDOM % 80))}" \
    inference/qwen/inference_action_navsim_vava.py \
    --qwen_hub "$CKPT" \
    --output_dir "$OUT/json_output" \
    --test_data_pkl "$PKL" \
    --action_tokenizer_path configs/fast \
    --token_yaml "$YAML" \
    --norm_stats_path configs/normalizer_navsim_trainval/norm_stats.json \
    --cur_frame_idx 3 --future_nums 8 --action_dim 3 --model_max_length 1400 \
    --image_cam_subdir CAM_F0 \
    --raw_img_root /mnt/sfs_turbo/lmc/navsim_openscene/openscene-v1.1/sensor_blobs/test \
    --use_previous_actions --bf16 --save_gt
  echo "inference files: $(find "$OUT/json_output" -maxdepth 1 -type f | wc -l)"
else
  [ -d "$OUT/json_output" ] || {
    echo "missing inference output: $OUT/json_output" >&2
    exit 1
  }
  cd "$D"
  echo "=== score-only retry for $TAG ==="
fi

if [ "$MODE" = "full" ]; then
  while ! mkdir "$LOCKDIR" 2>/dev/null; do
    echo "[eval] waiting for serialized full-eval scoring: $LOCKDIR"
    sleep 10
  done
  printf 'phase=score host=%s pid=%s tag=%s started=%s\n' \
    "$(uname -n)" "$$" "$TAG" "$(date '+%F %T %Z')" >"$LOCKDIR/owner"
  trap 'rm -f "$LOCKDIR/owner"; rmdir "$LOCKDIR" 2>/dev/null' EXIT
  echo "=== [2/2] serialized scoring acquired: $(cat "$LOCKDIR/owner") ==="
else
  echo "=== [2/2] mini scoring ==="
fi

source "$D/setenv_zyc.sh"
CONDA=/mnt/sfs_turbo/zyc/miniconda3/envs/navsim/bin/python
SCORE_ARGS=()
if [ -n "$SCORE_THREADS" ]; then
  SCORE_ARGS+=("worker.threads_per_node=$SCORE_THREADS")
fi
$CONDA "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score.py" \
  train_test_split=navtest \
  $FILTER \
  agent=emu_vla_agent \
  agent.experiment_path="$OUT/json_output" \
  experiment_name="eval_${TAG}_${MODE}" \
  metric_cache_path="$NAVSIM_EXP_ROOT/metric_cache" \
  "${SCORE_ARGS[@]}"

if [ "$MODE" = "full" ]; then
  rm -f "$LOCKDIR/owner"
  rmdir "$LOCKDIR" 2>/dev/null || true
  trap - EXIT
fi
echo "EVALDONE_${TAG}_${MODE}"
