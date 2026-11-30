#!/usr/bin/env bash
# One-time compatibility watchdog for workers started before refresh validation
# was corrected from "all refreshes are logged" to "first three are logged".
set -uo pipefail
export TZ=Asia/Shanghai

NODE=${1:?node a53 or a54 required}
DATE_TAG=20261129
W=/mnt/sfs_turbo/zyc/drivevla-w0-zyc
OPS=$W/ops
RUNS=$W/runs
PY=/mnt/sfs_turbo/zyc/miniconda3/envs/navsim/bin/python
CKCHECK=$W/ckcheck.py
STATE=$OPS/two_node_hif8_sweep_${DATE_TAG}
RUNNER=$OPS/worker_hif8_two_node_queue_20261129.sh
LOG=$OPS/two_node_refresh_watchdog_${NODE}_${DATE_TAG}.log
SESSION=codex-two-node-hif8-${NODE}-${DATE_TAG}

say() {
  printf '[%s] [watchdog:%s] %s\n' "$(date '+%F %T %Z')" "$NODE" "$*" |
    tee -a "$LOG"
}

die() {
  say "!! WATCHDOG FAILED: $*"
  exit 1
}

npu_pids() {
  npu-smi info 2>/dev/null |
    awk '/Process id/{f=1;next} f && /^\| [0-9]+ +\| +[0-9]+ +\|/ {print $4}' |
    grep -E '^[0-9]+$' |
    sort -n -u
}

validate_completed_pretrain() {
  local seed=$1 dir=$2 ex steps q i200 clock r1 r2 r3 f
  dir=$RUNS/pt_dts196_i200_disjoint2va_${DATE_TAG}_s${seed}
  [ -s "$dir/train.log" ] || return 1
  ex=$(grep -aoE 'TRAIN_EXIT=[0-9]+' "$dir/train.log" 2>/dev/null | tail -1 || true)
  steps=$(tr -d '\r' <"$dir/train.log" 2>/dev/null | grep -c learning_rate || true)
  q=$(grep -aoE '量化 196 个 Linear（未量化 301 个）' "$dir/train.log" 2>/dev/null | head -1 || true)
  i200=$(grep -aoE "'interval': 200" "$dir/train.log" 2>/dev/null | head -1 || true)
  clock=$(grep -aoE "'clock_src': 'trainer'" "$dir/train.log" 2>/dev/null | head -1 || true)
  r1=$(grep -aoE 'refresh #[0-9]+ at step=[0-9]+' "$dir/train.log" 2>/dev/null | sed -n '1p' || true)
  r2=$(grep -aoE 'refresh #[0-9]+ at step=[0-9]+' "$dir/train.log" 2>/dev/null | sed -n '2p' || true)
  r3=$(grep -aoE 'refresh #[0-9]+ at step=[0-9]+' "$dir/train.log" 2>/dev/null | sed -n '3p' || true)

  say "s$seed candidate exit=${ex:-missing} steps=$steps quant=${q:-missing} clock=${clock:-missing}"
  say "s$seed cadence: ${r1:-missing}; ${r2:-missing}; ${r3:-missing}"
  [ "$ex" = "TRAIN_EXIT=0" ] || return 1
  [ "$steps" = "8000" ] || return 1
  [ -n "$q" ] && [ -n "$i200" ] && [ -n "$clock" ] || return 1
  [ "$r1" = "refresh #1 at step=200" ] || return 1
  [ "$r2" = "refresh #2 at step=400" ] || return 1
  [ "$r3" = "refresh #3 at step=600" ] || return 1
  grep -q "mode=disjoint_2va" "$dir/train.log" || return 1
  grep -q "data_seed=42 model_seed=$seed samples=768000" "$dir/train.log" || return 1
  for f in config.json model.safetensors.index.json tokenizer.json \
           preprocessor_config.json video_preprocessor_config.json; do
    [ -s "$dir/$f" ] || return 1
  done
  "$PY" "$CKCHECK" "$dir" "watchdog_pretrain_s$seed" >>"$LOG" 2>&1 || return 1
  return 0
}

restart_worker() {
  local dead
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    dead=$(tmux display-message -p -t "$SESSION" '#{pane_dead}' 2>/dev/null || echo 1)
    [ "$dead" = "1" ] && tmux kill-session -t "$SESSION"
  fi
  tmux new-session -d -s "$SESSION" "bash $RUNNER $NODE"
  tmux set-option -t "$SESSION" remain-on-exit on
  say "restarted worker session $SESSION"
}

case "$NODE" in
  a53|a54) ;;
  *) echo "unsupported node: $NODE" >&2; exit 2 ;;
esac

say "watching for legacy refresh-count failure on $NODE"
while :; do
  dead=1
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    dead=$(tmux display-message -p -t "$SESSION" '#{pane_dead}' 2>/dev/null || echo 1)
  fi
  if [ "$dead" = "1" ]; then
    for seed in 42 43 44; do
      att=$OPS/dts196_i200_disjoint2va_${DATE_TAG}_s${seed}_${NODE}_NEEDS_ATTENTION
      [ -e "$att" ] || continue
      if grep -q "logged refreshes\|only 3 refreshes\|only .* refreshes" "$att" 2>/dev/null &&
         validate_completed_pretrain "$seed" "$RUNS/pt_dts196_i200_disjoint2va_${DATE_TAG}_s${seed}"; then
        touch "$STATE/done_P${seed}"
        rm -f "$STATE/running_P${seed}" "$STATE/failed_P${seed}" "$att"
        say "converted completed P${seed} to done and cleared legacy validation failure"
        restart_worker
        break
      fi
    done
  fi
  sleep 60
done
