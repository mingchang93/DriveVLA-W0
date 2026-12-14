#!/bin/bash
# Wait for the CTS-168 band2 8k checkpoint, then run the full navtest eval.
# Used because the original tmux wrapper was replaced while the container
# trainer kept running; this only attaches the eval, it never starts training.
set -uo pipefail
export TZ=Asia/Shanghai

ROOT=/mnt/sfs_turbo/lmc/DriveVLA-W0
O=/mnt/sfs_turbo/lmc/ops_sft8k_20261211
BASE=/mnt/sfs_turbo/lmc/runs/precision_20261214/pt_cts168_mb12_band2_s43_o43
LOG=$O/cts168_8k_eval_waiter.log
TAG=zs8k_cts168_s43_band2
TRAIN_PID=${TRAIN_PID:-3832163}

say() { printf '[%s] %s\n' "$(date '+%F %T %Z')" "$*" | tee -a "$LOG"; }
die() { say "!! $*"; exit 1; }

say "waiting for checkpoint-8000 (train pid $TRAIN_PID)"
for _ in $(seq 1 360); do
  # trainer_state.json is written at the end of the checkpoint save;
  # using it avoids reading half-written shards.
  [ -f "$BASE/checkpoint-8000/trainer_state.json" ] && break
  if ! kill -0 "$TRAIN_PID" 2>/dev/null; then
    sleep 60
    [ -f "$BASE/checkpoint-8000/trainer_state.json" ] && break
    die "trainer pid gone without checkpoint-8000"
  fi
  sleep 60
done
[ -f "$BASE/checkpoint-8000/trainer_state.json" ] || die "timeout waiting for checkpoint-8000"
say "checkpoint-8000 complete; waiting for the trainer to release the NPUs"
for _ in $(seq 1 30); do
  kill -0 "$TRAIN_PID" 2>/dev/null || break
  sleep 10
done
if kill -0 "$TRAIN_PID" 2>/dev/null; then
  say "warning: trainer pid still alive after 5 min; proceeding"
else
  say "trainer exited"
fi
sleep 30

CKPT="$BASE/checkpoint-8000"
say "eval $TAG on $CKPT"

docker exec zyc-w0 bash "$ROOT/tools/zyc/eval_ckpt.sh" "$CKPT" "$TAG" full 8 \
  > "$O/cts168_8k_resume_a53_eval.out" 2>&1
pdms=$(grep -ahoE "Final average score of valid results: [0-9.]+" \
  "$O/cts168_8k_resume_a53_eval.out" | tail -1 | grep -oE "[0-9.]+$")
succ=$(grep -ahoE "Number of successful scenarios: [0-9]+" \
  "$O/cts168_8k_resume_a53_eval.out" | tail -1 | grep -oE "[0-9]+$")
say "eval succ=${succ:-none} pdms=${pdms:-none}"

if [ -z "$pdms" ] || [ "${succ:-0}" != "12146" ]; then
  docker exec zyc-w0 env SCORE_ONLY=1 SCORE_THREADS=64 \
    bash "$ROOT/tools/zyc/eval_ckpt.sh" "$CKPT" "$TAG" full 8 \
    > "$O/cts168_8k_resume_a53_eval_retry.out" 2>&1
  pdms=$(grep -ahoE "Final average score of valid results: [0-9.]+" \
    "$O/cts168_8k_resume_a53_eval_retry.out" | tail -1 | grep -oE "[0-9.]+$")
fi

[ -n "$pdms" ] && printf '%s\n' "$pdms" > "$O/cts168_s43_band2_8k.pdms"
say "DONE cts168 8k pdms=${pdms:-none}"
