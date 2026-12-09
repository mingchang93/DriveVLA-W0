#!/bin/bash
# Resume the a52-a54 HiF8 chains from their completed 8k pretrain checkpoints.
# Usage: resume_pair_hif8_sft_eval_20261129.sh <seed> <a52|a53|a54>
set -uo pipefail
export TZ=Asia/Shanghai

SEED=${1:?seed}
NODE=${2:?node}
ROOT=/mnt/sfs_turbo/lmc/DriveVLA-W0
T=$ROOT/tools/zyc
W=/mnt/sfs_turbo/zyc/drivevla-w0-zyc
RUNS=$W/runs
NAVSIM=$W/navsim_workspace
OPS=$W/ops
EVAL=$OPS/eval_concurrent_inference_serial_score.sh
PY=/mnt/sfs_turbo/zyc/miniconda3/envs/navsim/bin/python
CKCHECK=$W/ckcheck.py
TAG=dts168_i10_disjoint2va_20261129_s${SEED}
PT=$RUNS/pt_${TAG}
SFT=$RUNS/sft_${TAG}
LOG=$OPS/resume_pair_hif8_sft_eval_20261129_${NODE}.log
LOCK=$OPS/.resume_pair_hif8_sft_eval_20261129_${NODE}.lockdir

say() {
  printf '[%s] [%s] %s\n' "$(date '+%F %T %Z')" "$NODE" "$*" | tee -a "$LOG"
}

die() {
  say "!! FAILED: $*"
  say "RESUME_HIF8_SFT_EVAL_${NODE}_FAILED"
  exit 1
}

occupied() {
  npu-smi info 2>/dev/null |
    awk '/Process id/{f=1;next} f && /^\| [0-9]+ +\| +[0-9]+/{c++} END{print c+0}'
}

wait_free() {
  local i
  local rounds=${WAIT_FREE_ROUNDS:-60}
  for i in $(seq 1 "$rounds"); do
    [ "$(occupied)" -eq 0 ] && return 0
    sleep 5
  done
  die "NPUs remain occupied"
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

validate_sft() {
  local dir=$1 ex steps clock refreshes q
  ex=$(grep -aoE 'TRAIN_EXIT=[0-9]+' "$dir/train.log" 2>/dev/null | tail -1 || true)
  steps=$(tr -d '\r' <"$dir/train.log" 2>/dev/null | grep -c learning_rate || true)
  clock=$(grep -aoE "clock_src': 'trainer'" "$dir/train.log" 2>/dev/null | head -1 || true)
  refreshes=$(tr -d '\r' <"$dir/train.log" 2>/dev/null | grep -ac "points sampled" || true)
  q=$(grep -aoE '量化 168 个 Linear（未量化 329 个）' "$dir/train.log" 2>/dev/null | head -1 || true)
  say "SFT: exit=${ex:-missing} steps=$steps clock=${clock:-missing} refreshes=$refreshes quant=${q:-missing}"
  [ "$ex" = "TRAIN_EXIT=0" ] || die "SFT failure: $dir/train.log"
  [ "$steps" = "4000" ] || die "SFT reached $steps, expected 4000"
  [ -n "$clock" ] || die "SFT missing trainer clock"
  [ "$refreshes" -gt 0 ] || die "SFT has no DTS refreshes"
  [ -n "$q" ] || die "SFT did not report DTS-168"
}

copy_processor_files() {
  local src=$1 dst=$2 f
  for f in video_preprocessor_config.json chat_template.json configuration.json preprocessor_config.json; do
    if [ ! -s "$dst/$f" ] && [ -s "$src/$f" ]; then
      cp "$src/$f" "$dst/$f"
      say "copied $f"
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
  local out=/tmp/resume_hif8_eval_${TAG}.out
  local retry=/tmp/resume_hif8_eval_retry_${TAG}.out
  local rc pdms succ json_count

  wait_free
  check_ckpt "$SFT" "eval_$TAG"
  say ">>> full eval"
  rc=0
  docker exec zyc-w0 bash "$EVAL" "$SFT" "$TAG" full 8 >"$out" 2>&1 || rc=$?
  json_count=$(find "$NAVSIM/eval_${TAG}_full/json_output" -maxdepth 1 -type f 2>/dev/null | wc -l)
  pdms=$(score_value "$out")
  succ=$(success_count "$out")
  if [ "$json_count" -eq 0 ]; then
    tail -80 "$out" 2>/dev/null | tee -a "$LOG"
    die "inference produced no JSON output (exit=$rc)"
  fi
  if [ -z "$pdms" ] || [ "$succ" != "12146" ]; then
    say "scoring incomplete; retry with 64 workers"
    docker exec zyc-w0 env SCORE_ONLY=1 SCORE_THREADS=64 \
      bash "$EVAL" "$SFT" "$TAG" full 8 >"$retry" 2>&1
    pdms=$(score_value "$retry")
    succ=$(success_count "$retry")
  fi
  [ "$succ" = "12146" ] || die "scored ${succ:-no} scenarios"
  [ -n "$pdms" ] || die "produced no PDMS"
  say "<<< eval OK successful=12146 PDMS=$pdms"
  wait_free
}

case "$NODE" in
  a52) port=25942; hccl=28100-28199 ;;
  a53) port=25943; hccl=28300-28399 ;;
  a54) port=25944; hccl=28500-28599 ;;
  *) die "unsupported node: $NODE" ;;
esac

mkdir "$LOCK" 2>/dev/null || die "resume lock exists: $LOCK"
trap 'rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null' EXIT
printf 'host=%s node=%s seed=%s started=%s\n' "$(hostname -s)" "$NODE" "$SEED" "$(date '+%F %T %Z')" >"$LOCK/owner"

say "===== RESUME HIF8 SFT + EVAL ====="
[ ! -e "$SFT" ] || die "SFT directory already exists: $SFT"
[ ! -e "$NAVSIM/eval_${TAG}_full" ] || die "eval directory already exists"
check_ckpt "$PT" "pretrain_$TAG"
wait_free

say ">>> SFT seed=$SEED from completed pretrain"
docker exec zyc-w0 env \
  MODEL="$PT" \
  STEPS=4000 BS=6 GA=1 GC=False NPROC=8 LOGSTEP=1 SEED="$SEED" \
  DATALOADER_PIN_MEMORY=False \
  HIF8=dts HIF8_IGNORE=lm_head,o_proj HIF8_INTERVAL=10 \
  HIF8_DTS_STATIC= HIF8_DTS_HISTORY= HIF8_DTS_ALGO= \
  HIF8_DTS_STAT= HIF8_DTS_STAT_N= HIF8_DTS_STAT_ROLES= \
  DS=scripts/sft/zero2.json \
  OUT="$SFT" PORT="$port" HCCL_RANGE="$hccl" \
  bash "$T/run_sft_navsim.sh" > /tmp/resume_hif8_sft_${TAG}.out 2>&1

validate_sft "$SFT"
copy_processor_files "$PT" "$SFT"
check_ckpt "$SFT" "SFT_$TAG"
run_eval
say "RESUME_HIF8_SFT_EVAL_${NODE}_DONE"
