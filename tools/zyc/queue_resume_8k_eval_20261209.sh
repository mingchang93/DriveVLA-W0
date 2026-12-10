#!/usr/bin/env bash
# 2026-12-10 00:30-09:00 — resume the grouped seeds 42/43 from 4000 to 8000,
# then zero-shot navtest every checkpoint-8000.
#
#   a51: CTS-196 s42 -> eval, BF16 s42 -> eval
#   a52: CTS-196 s43 -> eval, BF16 s43 -> eval
#
# Each arm resumes its own checkpoint-4000 on the unchanged 8k cosine (lr at
# 4001 is 2.75e-5). PAIR_ORDER_GROUP_REMAINDER=1 groups the untouched second
# half of the pool, so the whole 8k run is scene-grouped while the first 384k
# positions stay exactly as the checkpoint saw them (the positional resume
# keeps one epoch).
#
# The nodes are reserved 00:30-09:00. Inside that window, and only there, the
# gate may TERM then KILL foreign NPU holder PIDs: never a container, and never
# a process whose OUT is one of our runs. Outside the window it signals nothing.
# It refuses to start an arm or an eval that cannot finish inside the window.
#
# Usage: bash queue_resume_8k_eval_20261209.sh <a51|a52>
set -uo pipefail
export TZ=Asia/Shanghai

NODE=${1:?usage: queue_resume_8k_eval_20261209.sh <a51|a52>}
TARGET_AT=${TARGET_AT:-2026-12-10T00:30}
WINDOW_END=${WINDOW_END:-2026-12-10T09:00}
RECLAIM=${RECLAIM:-1}
OWN_RUNS=/mnt/sfs_turbo/lmc/runs
TRAIN_BUDGET_MIN=${TRAIN_BUDGET_MIN:-175}
EVAL_BUDGET_MIN=${EVAL_BUDGET_MIN:-30}

ROOT=/mnt/sfs_turbo/lmc/DriveVLA-W0
OPS=/mnt/sfs_turbo/lmc/ops_grouped_resume_20261209
CONTAINER=zyc-w0
MODEL=/mnt/sfs_turbo/models/Qwen3-VL-2B-Instruct
RUNS=/mnt/sfs_turbo/lmc/runs
W=/mnt/sfs_turbo/zyc/drivevla-w0-zyc
LOG=$OPS/$NODE.queue.log

mkdir -p "$OPS"
case "$NODE" in
  a51) PORT=27841; HCCL=28600-28699; PLAN="cts:42 bf16:42" ;;
  a52) PORT=27842; HCCL=28800-28899; PLAN="cts:43 bf16:43" ;;
  *) echo "unsupported node: $NODE" >&2; exit 2 ;;
esac

say() {
  printf '[%s] [%s] %s\n' "$(date '+%F %T %Z')" "$NODE" "$*" | tee -a "$LOG"
}
die() {
  say "!! FAILED: $*"
  printf 'node=%s stage=%s time=%s\n%s\n' \
    "$NODE" "${STAGE:-startup}" "$(date '+%F %T %Z')" "$*" \
    >"$OPS/${NODE}_NEEDS_ATTENTION"
  exit 1
}
STAGE=startup

hbm_max() {
  npu-smi info 2>/dev/null | grep -oE '[0-9]+ +/ +98304' |
    awk '{if ($1+0 > m) m=$1+0} END {print m+0}'
}
occupied() {
  npu-smi info 2>/dev/null | grep -oE '[0-9]+ +/ +98304' |
    awk -v t="${FREE_HBM_MB:-8000}" '$1+0 > t {c++} END {print c+0}'
}
minutes_left() {
  local end now
  end=$(date -d "$WINDOW_END" +%s) || { echo 0; return; }
  now=$(date +%s)
  echo $(( (end - now) / 60 ))
}

npu_pids() {
  local i
  for i in $(seq 0 7); do
    npu-smi info -t proc-mem -i "$i" 2>/dev/null |
      grep -oE 'Process id:[0-9]+' | cut -d: -f2
  done | awk '$1 > 1' | sort -n -u
}

# Our trainer carries OUT=<run dir> in its environment; a tenant process does
# not. Anything holding an NPU without it is foreign.
own_pid() {
  tr '\0' '\n' < "/proc/$1/environ" 2>/dev/null | grep -q "^OUT=$OWN_RUNS/"
}

in_window() {
  local now start end
  now=$(date +%s)
  start=$(date -d "$TARGET_AT" +%s) || return 1
  end=$(date -d "$WINDOW_END" +%s) || return 1
  [ "$now" -ge "$start" ] && [ "$now" -lt "$end" ]
}

# TERM, then KILL survivors, by PID only: never a container, never a process
# whose OUT is one of our runs, and only inside the reserved window.
reclaim_foreign() {
  local pids p i
  pids=$(npu_pids | while read -r p; do own_pid "$p" || echo "$p"; done)
  if [ -z "$pids" ]; then say "reclaim: no foreign NPU holders"; return 0; fi
  say "reclaim: foreign NPU holders $(echo $pids | tr '\n' ' ')"
  for p in $pids; do
    printf '  pid=%s cmd=%s\n' "$p" \
      "$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | cut -c1-90)" | tee -a "$LOG"
  done
  for p in $pids; do kill -TERM "$p" 2>/dev/null; done
  for i in $(seq 1 20); do
    [ "$(occupied)" -eq 0 ] && break
    sleep 3
  done
  pids=$(npu_pids | while read -r p; do own_pid "$p" || echo "$p"; done)
  if [ -n "$pids" ]; then
    say "reclaim: KILL survivors $(echo $pids | tr '\n' ' ')"
    for p in $pids; do kill -KILL "$p" 2>/dev/null; done
    sleep 10
  fi
  say "reclaim: done, occupied=$(occupied) max_hbm=$(hbm_max) MB"
}

# Wait for idle cards. Never signals anything: the nodes are shared until the
# reservation starts and another tenant may still hold them after it ends.
wait_idle() {
  local n=0
  while [ "$(occupied)" -ne 0 ]; do
    n=$((n + 1))
    [ $((n % 10)) -eq 1 ] &&
      say "waiting for idle cards: $(occupied) busy, max HBM $(hbm_max) MB, $(minutes_left) min left"
    sleep 60
  done
}

gate() {
  local target_epoch now remaining
  target_epoch=$(date -d "$TARGET_AT" +%s) || die "invalid TARGET_AT=$TARGET_AT"
  say "armed for $(date -d "@$target_epoch" '+%F %T %Z') window_end=$WINDOW_END plan=$PLAN"
  while :; do
    now=$(date +%s)
    [ "$now" -ge "$target_epoch" ] && break
    remaining=$((target_epoch - now))
    if [ "$remaining" -gt 60 ]; then sleep 60; else sleep "$remaining"; fi
  done
  say "gate open, occupied=$(occupied) max_hbm=$(hbm_max) MB"
  if [ "$(occupied)" -ne 0 ]; then
    if [ "$RECLAIM" = "1" ] && in_window; then
      reclaim_foreign
    else
      say "reclaim disabled or outside the reserved window; waiting for idle"
    fi
  fi
  wait_idle
  [ "$(minutes_left)" -gt 0 ] || die "window closed before the first arm"
}

arm_dir() {
  case "$1:$2" in
    cts:42)  printf '%s/grouped6_20261209/pt_cts196_mb12_grouped_s42_o42_4000' "$RUNS" ;;
    bf16:42) printf '%s/grouped6_20261209/pt_bf16_mb12_grouped_s42_o42_4000' "$RUNS" ;;
    cts:43)  printf '%s/grouped_20261208/pt_cts196_mb12_grouped_s43_o43_4000' "$RUNS" ;;
    bf16:43) printf '%s/grouped_20261208/pt_bf16_mb12_grouped_s43_o43_4000' "$RUNS" ;;
    *) return 2 ;;
  esac
}
step_of() {
  grep -o '"global_step": *[0-9]*' "$1/trainer_state.json" 2>/dev/null |
    head -1 | tr -dc '0-9'
}

training_env() {
  local kind=$1 seed=$2 out=$3 hif8=""
  [ "$kind" = cts ] && hif8=cts
  printf '%s\n' \
    MODEL="$MODEL" GC=False NPROC=8 LOGSTEP=1 DATALOADER_PIN_MEMORY=False \
    SAVE_STRATEGY=steps SAVE_STEPS=2000 SAVE_TOTAL_LIMIT=3 \
    PAIR_SAMPLING=1 DATA_SEED=42 PAIR_SAMPLING_MODE=disjoint_2va \
    STEPS=8000 BS=12 GA=1 SEED="$seed" ORDER_SEED="$seed" \
    NUPLAN_PAIR_SAMPLES=768000 \
    HIF8="$hif8" HIF8_IGNORE=lm_head \
    PAIR_ORDER_MODE=grouped PAIR_ORDER_GROUP_PREFIX=384000 \
    PAIR_ORDER_BLOCK=12 PAIR_ORDER_GROUP_REMAINDER=1 \
    NUPLAN_HOLDOUT_VALIDATION=0 EVAL_STRATEGY=no \
    OUT="$out" PORT="$PORT" HCCL_RANGE="$HCCL"
}

# 0 = done/skipped, 3 = out of window, other = failure
run_arm() {
  local kind=$1 seed=$2 tag out run_pid rc ex samples ck left
  tag="${kind}_s${seed}"
  out=$(arm_dir "$kind" "$seed") || die "bad arm $tag"
  STAGE="run_$tag"

  [ -f "$out/checkpoint-4000/trainer_state.json" ] ||
    die "$tag has no checkpoint-4000: $out"
  [ "$(step_of "$out/checkpoint-4000")" = "4000" ] ||
    die "$tag checkpoint-4000 is not global_step 4000"

  if [ -f "$out/checkpoint-8000/trainer_state.json" ] &&
     [ "$(step_of "$out/checkpoint-8000")" = "8000" ] &&
     grep -aq 'TRAIN_EXIT=0' "$out/train.log" 2>/dev/null; then
    say "$tag already at checkpoint-8000; skipping training"
    return 0
  fi

  left=$(minutes_left)
  if [ "$left" -lt "$TRAIN_BUDGET_MIN" ]; then
    say "window: $left min left, $tag needs ~${TRAIN_BUDGET_MIN}; not starting"
    return 3
  fi

  if [ -f "$out/train.log" ] && [ ! -f "$out/train.log.4k" ]; then
    cp -p "$out/train.log" "$out/train.log.4k"
    say "$tag preserved the 4k log as train.log.4k"
  fi

  local -a envs=()
  mapfile -t envs < <(training_env "$kind" "$seed" "$out")
  say ">>> $tag resume checkpoint-4000 -> 8000  out=$out"
  docker exec -w "$ROOT" "$CONTAINER" env "${envs[@]}" \
    bash tools/zyc/run_stage1_pretrain_seed.sh \
    >"$OPS/$tag.run.out" 2>&1 &
  run_pid=$!
  say "$tag pid=$run_pid"

  local deadline=$(( $(date +%s) + 1800 ))
  until grep -aq 'Checkpoint found, resuming training' "$out/train.log" 2>/dev/null &&
        grep -aqE '(^|[^0-9])4001/8000' "$out/train.log" 2>/dev/null; do
    kill -0 "$run_pid" 2>/dev/null || die "$tag exited before reaching step 4001"
    [ "$(date +%s)" -lt "$deadline" ] || die "$tag did not reach step 4001 in 30 min"
    sleep 15
  done
  say "$tag START PASS: resumed at 4001/8000"

  wait "$run_pid"; rc=$?
  ex=$(grep -aoE 'TRAIN_EXIT=[0-9]+' "$out/train.log" | tail -1)
  samples=$(grep -aoE 'samples=[0-9]+' "$out/train.log" | head -1)
  ck=$(ls -d "$out"/checkpoint-* 2>/dev/null | sort -V | tail -1)
  say "$tag finished rc=$rc exit=${ex:-missing} ${samples:-samples=missing} latest=$(basename "${ck:-none}")"
  [ "$rc" -eq 0 ] || die "$tag rc=$rc"
  [ "$ex" = "TRAIN_EXIT=0" ] || die "$tag did not finish cleanly"
  [ "$samples" = "samples=768000" ] || die "$tag pair budget assertion failed"
  [ "$(step_of "$out/checkpoint-8000" 2>/dev/null)" = "8000" ] ||
    die "$tag missing checkpoint-8000 at global_step 8000"
  say "$tag PASS"
  return 0
}

run_eval() {
  local kind=$1 seed=$2 tag ckpt evtag left n csv
  tag="${kind}_s${seed}"
  evtag="zs8k_${kind}_s${seed}"
  ckpt=$(arm_dir "$kind" "$seed")/checkpoint-8000
  STAGE="eval_$tag"

  csv=$(find "$W/navsim_workspace/exp/eval_${evtag}_full" \
    -type f -name "*.csv" 2>/dev/null | sort | tail -1)
  if [ -n "$csv" ]; then
    say "$evtag already scored; skipping"
    return 0
  fi

  left=$(minutes_left)
  if [ "$left" -lt "$EVAL_BUDGET_MIN" ]; then
    say "window: $left min left, skipping eval $evtag"
    return 0
  fi

  # training just exited; give the driver a moment to release HBM
  n=0
  while [ "$(occupied)" -ne 0 ] && [ "$n" -lt 20 ]; do sleep 15; n=$((n + 1)); done
  [ "$(occupied)" -eq 0 ] || die "$tag still holds cards after training (max $(hbm_max) MB)"

  say ">>> eval $evtag on $ckpt (full navtest)"
  docker exec -w "$ROOT" "$CONTAINER" \
    bash tools/zyc/eval_ckpt.sh "$ckpt" "$evtag" full 8 \
    >"$OPS/eval_${evtag}.log" 2>&1
  csv=$(find "$W/navsim_workspace/exp/eval_${evtag}_full" \
    -type f -name "*.csv" 2>/dev/null | sort | tail -1)
  [ -n "$csv" ] || die "$evtag produced no score csv"
  say "$evtag PASS $(tail -1 "$csv" | awk -F, '{printf "PDMS=%s\n", $NF}')"
  return 0
}

gate
all_complete=1
for item in $PLAN; do
  kind=${item%%:*}; seed=${item##*:}
  run_arm "$kind" "$seed"; rc=$?
  if [ "$rc" -eq 3 ]; then
    all_complete=0
    say "window exhausted; stopping before ${kind}_s${seed}"
    break
  fi
  [ "$rc" -eq 0 ] || die "arm ${kind}_s${seed} failed"
  run_eval "$kind" "$seed" || die "eval ${kind}_s${seed} failed"
done
if [ "$all_complete" -eq 1 ]; then
  say "QUEUE_COMPLETE node=$NODE plan=$PLAN"
  printf 'node=%s time=%s\n' "$NODE" "$(date '+%F %T %Z')" >"$OPS/${NODE}_QUEUE_COMPLETE"
else
  say "QUEUE_INCOMPLETE node=$NODE plan=$PLAN"
  exit 3
fi
