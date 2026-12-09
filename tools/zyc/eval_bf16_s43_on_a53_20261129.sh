#!/bin/bash
# Re-run only the BF16 seed-43 full evaluation on a53.
set -uo pipefail
export TZ=Asia/Shanghai

W=/mnt/sfs_turbo/zyc/drivevla-w0-zyc
OPS=$W/ops
EVAL=$OPS/eval_concurrent_inference_serial_score.sh
PY=/mnt/sfs_turbo/zyc/miniconda3/envs/navsim/bin/python
CKCHECK=$W/ckcheck.py
TAG=bf16pt_bf16sft_disjoint2va_20261129_s43
CKPT=$W/runs/sft_${TAG}
LOG=$OPS/eval_bf16_s43_on_a53_20261129.log
LOCK=$OPS/.eval_bf16_s43_on_a53_20261129.lockdir

say() {
  printf '[%s] [a53-bf16-s43-eval] %s\n' "$(date '+%F %T %Z')" "$*" | tee -a "$LOG"
}

die() {
  say "!! FAILED: $*"
  say "EVAL_BF16_S43_A53_FAILED"
  exit 1
}

occupied() {
  npu-smi info 2>/dev/null |
    awk '/Process id/{f=1;next} f && /^\| [0-9]+ +\| +[0-9]+/{c++} END{print c+0}'
}

wait_free() {
  local i
  for i in $(seq 1 120); do
    [ "$(occupied)" -eq 0 ] && return 0
    sleep 5
  done
  die "NPUs remain occupied"
}

check_ckpt() {
  local f
  for f in config.json model.safetensors.index.json tokenizer.json \
           preprocessor_config.json video_preprocessor_config.json; do
    [ -s "$CKPT/$f" ] || die "checkpoint missing $f"
  done
  "$PY" "$CKCHECK" "$CKPT" "bf16_s43_a53" | tee -a "$LOG"
  [ "${PIPESTATUS[0]}" -eq 0 ] || die "checkpoint validation failed"
}

score_value() {
  grep -ahoE "Final average score of valid results: [0-9.]+" "$1" 2>/dev/null |
    tail -1 | grep -oE "[0-9.]+$" || true
}

success_count() {
  grep -ahoE "Number of successful scenarios: [0-9]+" "$1" 2>/dev/null |
    tail -1 | grep -oE "[0-9]+$" || true
}

mkdir "$LOCK" 2>/dev/null || die "eval lock exists: $LOCK"
trap 'rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null' EXIT
printf 'host=%s pid=%s started=%s\n' "$(hostname -s)" "$$" "$(date '+%F %T %Z')" >"$LOCK/owner"

out=/tmp/bf16_s43_a53_eval.out
retry=/tmp/bf16_s43_a53_eval_retry.out
check_ckpt
grep -q "hif8=off" "$CKPT/train.log" || die "SFT is not BF16"
wait_free

say ">>> full eval BF16 seed 43 on a53"
rc=0
docker exec zyc-w0 bash "$EVAL" "$CKPT" "$TAG" full 8 >"$out" 2>&1 || rc=$?
json_count=$(find "$W/navsim_workspace/eval_${TAG}_full/json_output" -maxdepth 1 -type f 2>/dev/null | wc -l)
pdms=$(score_value "$out")
succ=$(success_count "$out")
if [ "$json_count" -eq 0 ]; then
  tail -80 "$out" 2>/dev/null | tee -a "$LOG"
  die "inference produced no JSON output (exit=$rc)"
fi
if [ -z "$pdms" ] || [ "$succ" != "12146" ]; then
  say "scoring incomplete; retry with 64 workers"
  docker exec zyc-w0 env SCORE_ONLY=1 SCORE_THREADS=64 \
    bash "$EVAL" "$CKPT" "$TAG" full 8 >"$retry" 2>&1
  pdms=$(score_value "$retry")
  succ=$(success_count "$retry")
fi
[ "$succ" = "12146" ] || die "scored ${succ:-no} scenarios"
[ -n "$pdms" ] || die "produced no PDMS"

say "<<< eval OK successful=12146 PDMS=$pdms"
wait_free
say "EVAL_BF16_S43_A53_DONE"
