#!/bin/bash
# Wait for the moved BF16 seed-43 eval to finish, then rerun HiF8 seed-43 on a53.
set -uo pipefail
export TZ=Asia/Shanghai

W=/mnt/sfs_turbo/zyc/drivevla-w0-zyc
OPS=$W/ops
RUNS=$W/runs
BF16_LOG=$OPS/eval_bf16_s43_on_a53_20261129.log
RESUME=$OPS/resume_pair_hif8_sft_eval_20261129.sh
LOG=$OPS/rerun_hif8_s43_on_a53_after_bf16_eval_20261129.log
SFT=$RUNS/sft_dts168_i10_disjoint2va_20261129_s43
QUARANTINE=$RUNS/incomplete_sft_dts168_i10_disjoint2va_20261129_s43_a52_20261129_104412

say() {
  printf '[%s] [a53-hif8-s43-rerun] %s\n' "$(date '+%F %T %Z')" "$*" | tee -a "$LOG"
}

die() {
  say "!! FAILED: $*"
  say "RERUN_HIF8_S43_ON_A53_FAILED"
  exit 1
}

say "waiting for successful BF16 seed-43 eval on a53"
for _ in $(seq 1 360); do
  if grep -q "EVAL_BF16_S43_A53_DONE" "$BF16_LOG" 2>/dev/null; then
    break
  fi
  if grep -q "EVAL_BF16_S43_A53_FAILED" "$BF16_LOG" 2>/dev/null; then
    die "BF16 seed-43 eval failed"
  fi
  sleep 10
done
grep -q "EVAL_BF16_S43_A53_DONE" "$BF16_LOG" 2>/dev/null ||
  die "timed out waiting for BF16 seed-43 eval"
grep -q "eval OK successful=12146 PDMS=" "$BF16_LOG" ||
  die "BF16 eval completion marker lacks 12,146-scenario success"

if [ -e "$SFT" ]; then
  [ ! -s "$SFT/model.safetensors.index.json" ] ||
    die "existing HiF8 seed-43 SFT looks complete; refusing to quarantine it"
  grep -q "TRAIN_EXIT=1" "$SFT/train.log" 2>/dev/null ||
    die "existing SFT directory is neither complete nor a verified failed run"
  [ ! -e "$QUARANTINE" ] ||
    die "quarantine destination already exists: $QUARANTINE"
  mv "$SFT" "$QUARANTINE" ||
    die "could not quarantine incomplete a52 SFT output"
  say "quarantined incomplete a52 SFT at $QUARANTINE"
fi

say "launching HiF8 seed-43 SFT + full eval on a53"
WAIT_FREE_ROUNDS=120 exec bash "$RESUME" 43 a53
