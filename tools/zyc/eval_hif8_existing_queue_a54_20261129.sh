#!/bin/bash
# Recover the already-completed HiF8 SFT evals for seeds 44 and 42 on a54.
# Seed 43 is handled by its active a52 resume chain.
set -uo pipefail
export TZ=Asia/Shanghai

W=/mnt/sfs_turbo/zyc/drivevla-w0-zyc
OPS=$W/ops
EVAL=$OPS/eval_concurrent_inference_serial_score.sh
PY=/mnt/sfs_turbo/zyc/miniconda3/envs/navsim/bin/python
CKCHECK=$W/ckcheck.py
LOG=$OPS/eval_hif8_existing_queue_a54_20261129.log
LOCK=$OPS/.eval_hif8_existing_queue_a54_20261129.lockdir

say() {
  printf '[%s] [a54-eval-recovery] %s\n' "$(date '+%F %T %Z')" "$*" | tee -a "$LOG"
}

die() {
  say "!! FAILED: $*"
  say "A54_HIF8_EVAL_RECOVERY_FAILED"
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

score_value() {
  grep -ahoE "Final average score of valid results: [0-9.]+" "$1" 2>/dev/null |
    tail -1 | grep -oE "[0-9.]+$" || true
}

success_count() {
  grep -ahoE "Number of successful scenarios: [0-9]+" "$1" 2>/dev/null |
    tail -1 | grep -oE "[0-9]+$" || true
}

run_eval() {
  local seed=$1
  local tag=dts168_i10_disjoint2va_20261129_s${seed}
  local ckpt=$W/runs/sft_${tag}
  local out=/tmp/a54_recover_eval_${tag}.out
  local retry=/tmp/a54_recover_eval_retry_${tag}.out
  local rc pdms succ json_count

  check_ckpt "$ckpt" "eval_$tag"
  grep -q "hif8=dts" "$ckpt/train.log" || die "$tag is not a HiF8 SFT"
  wait_free
  say ">>> full eval seed=$seed"
  rc=0
  docker exec zyc-w0 bash "$EVAL" "$ckpt" "$tag" full 8 >"$out" 2>&1 || rc=$?
  json_count=$(find "$W/navsim_workspace/eval_${tag}_full/json_output" -maxdepth 1 -type f 2>/dev/null | wc -l)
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
  say "<<< eval OK seed=$seed successful=12146 PDMS=$pdms"
  wait_free
}

mkdir "$LOCK" 2>/dev/null || die "queue lock exists: $LOCK"
trap 'rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null' EXIT
printf 'host=%s pid=%s started=%s\n' "$(hostname -s)" "$$" "$(date '+%F %T %Z')" >"$LOCK/owner"

say "===== HIF8 EVAL RECOVERY START: seed 44 then seed 42 ====="
run_eval 44
run_eval 42
say "HIF8_EVAL_RECOVERY_A54_DONE"
