#!/bin/bash
# Run the corrected a51 queue:
# BF16 NuPlan pretrain checkpoint -> BF16 NAVSIM SFT 4k -> full navtest eval,
# sequentially for seeds 42/43/44. Inference is concurrent across nodes via the
# eval helper; PDMS scoring remains serialized by its shared lock.
set -uo pipefail
export TZ=Asia/Shanghai

ROOT=/mnt/sfs_turbo/lmc/DriveVLA-W0
T=$ROOT/tools/zyc
W=/mnt/sfs_turbo/zyc/drivevla-w0-zyc
RUNS=$W/runs
NAVSIM=$W/navsim_workspace
OPS=$W/ops
EVAL=$OPS/eval_concurrent_inference_serial_score.sh
PY=/mnt/sfs_turbo/zyc/miniconda3/envs/navsim/bin/python
CKCHECK=$W/ckcheck.py
LOG=$OPS/run_a51_bf16_sft_queue_20261129.log
LOCK=$OPS/.run_a51_bf16_sft_queue_20261129.lockdir

say() {
  printf '[%s] [a51-bf16-sft] %s\n' "$(date '+%F %T %Z')" "$*" | tee -a "$LOG"
}

die() {
  say "!! FAILED: $*"
  say "A51_BF16_SFT_QUEUE_FAILED"
  exit 1
}

occupied() {
  npu-smi info 2>/dev/null |
    awk '/Process id/{f=1;next} f && /^\| [0-9]+ +\| +[0-9]+/{c++} END{print c+0}'
}

wait_free() {
  local i
  for i in $(seq 1 60); do
    [ "$(occupied)" -eq 0 ] && return 0
    sleep 5
  done
  die "NPUs remain occupied: $(npu-smi info 2>/dev/null | awk '/Process id/{f=1} f' | head -10)"
}

check_ckpt() {
  local dir=$1 label=$2 f
  for f in config.json model.safetensors.index.json tokenizer.json \
           preprocessor_config.json video_preprocessor_config.json; do
    [ -s "$dir/$f" ] || die "$label missing $f"
  done
  "$PY" "$CKCHECK" "$dir" "$label" | tee -a "$LOG"
  [ "${PIPESTATUS[0]}" -eq 0 ] || die "$label checkpoint validation failed"
}

validate_bf16_sft() {
  local dir=$1 ex steps hif8 dts q
  ex=$(grep -aoE 'TRAIN_EXIT=[0-9]+' "$dir/train.log" 2>/dev/null | tail -1 || true)
  steps=$(tr -d '\r' <"$dir/train.log" 2>/dev/null | grep -c learning_rate || true)
  hif8=$(grep -am1 'hif8=off' "$dir/train.log" 2>/dev/null || true)
  dts=$(grep -ac 'HiF8-DTS' "$dir/train.log" 2>/dev/null || true)
  q=$(grep -aoE '量化 [0-9]+ 个 Linear' "$dir/train.log" 2>/dev/null | head -1 || true)
  say "SFT $(basename "$dir"): exit=${ex:-missing} steps=$steps hif8_off=${hif8:+yes} dts_lines=$dts quant=${q:-none}"
  [ "$ex" = "TRAIN_EXIT=0" ] || die "SFT failure: $dir/train.log"
  [ "$steps" = "4000" ] || die "SFT reached $steps, expected 4000"
  [ -n "$hif8" ] || die "SFT log does not confirm hif8=off"
  [ "$dts" -eq 0 ] || die "BF16 SFT unexpectedly contains HiF8-DTS entries"
  [ -z "$q" ] || die "BF16 SFT unexpectedly reports quantized Linear layers"
}

copy_processor_files() {
  local src=$1 dst=$2 f
  for f in video_preprocessor_config.json chat_template.json configuration.json preprocessor_config.json; do
    if [ ! -s "$dst/$f" ] && [ -s "$src/$f" ]; then
      cp "$src/$f" "$dst/$f"
      say "copied $f from $(basename "$src")"
    fi
  done
}

score_value() {
  grep -ahoE "Final average score of valid results: [0-9.]+" "$1" 2>/dev/null |
    tail -1 | grep -oE "[0-9.]+$" || true
}

success_count() {
  grep -ahoE "Number of successful scenarios: [0-9]+" "$1" 2>/dev/null |
    tail -1 | grep -oE "[0-9]+$" || true
}

run_eval() {
  local ckpt=$1 tag=$2
  local out=/tmp/a51_bf16_eval_${tag}.out
  local retry=/tmp/a51_bf16_eval_retry_${tag}.out
  local rc pdms succ json_count

  wait_free
  check_ckpt "$ckpt" "eval_$tag"
  say ">>> full eval: $tag"
  rc=0
  docker exec zyc-w0 bash "$EVAL" "$ckpt" "$tag" full 8 >"$out" 2>&1 || rc=$?
  json_count=$(find "$NAVSIM/eval_${tag}_full/json_output" -maxdepth 1 -type f 2>/dev/null | wc -l)
  pdms=$(score_value "$out")
  succ=$(success_count "$out")

  if [ "$json_count" -eq 0 ]; then
    tail -80 "$out" 2>/dev/null | tee -a "$LOG"
    die "$tag inference produced no JSON output (exit=$rc)"
  fi
  if [ -z "$pdms" ] || [ "$succ" != "12146" ]; then
    say "scoring incomplete for $tag; retry with 64 workers"
    docker exec zyc-w0 env SCORE_ONLY=1 SCORE_THREADS=64 \
      bash "$EVAL" "$ckpt" "$tag" full 8 >"$retry" 2>&1
    pdms=$(score_value "$retry")
    succ=$(success_count "$retry")
  fi

  [ "$succ" = "12146" ] || die "$tag scored ${succ:-no} scenarios"
  [ -n "$pdms" ] || die "$tag produced no PDMS"
  say "<<< eval OK: $tag successful=12146 PDMS=$pdms"
  wait_free
}

run_sft() {
  local seed=$1 tag=$2 pt=$3 port=$4 hccl=$5
  local sft=$RUNS/sft_$tag
  local out=/tmp/a51_bf16_sft_${tag}.out

  [ ! -e "$sft" ] || die "SFT directory already exists: $sft"
  [ ! -e "$NAVSIM/eval_${tag}_full" ] || die "eval directory already exists for $tag"
  wait_free
  check_ckpt "$pt" "SFT source $tag"
  say ">>> BF16 SFT seed=$seed tag=$tag from $(basename "$pt")"
  docker exec zyc-w0 env \
    MODEL="$pt" \
    STEPS=4000 BS=6 GA=1 GC=False NPROC=8 LOGSTEP=1 SEED="$seed" \
    DATALOADER_PIN_MEMORY=False \
    HIF8= HIF8_IGNORE=lm_head,o_proj HIF8_INTERVAL=10 \
    DS=scripts/sft/zero2.json \
    OUT="$sft" PORT="$port" HCCL_RANGE="$hccl" \
    bash "$T/run_sft_navsim.sh" >"$out" 2>&1
  validate_bf16_sft "$sft"
  copy_processor_files "$pt" "$sft"
  check_ckpt "$sft" "BF16_SFT_$tag"
  wait_free
  run_eval "$sft" "$tag"
}

mkdir "$LOCK" 2>/dev/null || die "queue lock exists: $LOCK"
trap 'rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null' EXIT
printf 'host=%s pid=%s started=%s\n' "$(hostname -s)" "$$" "$(date '+%F %T %Z')" >"$LOCK/owner"

say "===== CORRECTED BF16 A51 QUEUE START ====="
for seed in 42 43 44; do
  case "$seed" in
    42) port=25852; hccl=28600-28699 ;;
    43) port=25853; hccl=28700-28799 ;;
    44) port=25854; hccl=28800-28899 ;;
  esac
  pt=/mnt/sfs_turbo/lmc/runs/pt_bf16_holdout_20261128_s${seed}
  tag=bf16pt_bf16sft_disjoint2va_20261129_s${seed}
  run_sft "$seed" "$tag" "$pt" "$port" "$hccl"
done

say "===== CORRECTED BF16 A51 QUEUE COMPLETE ====="
say "A51_BF16_SFT_QUEUE_DONE"
