#!/usr/bin/env bash
# 2026-12-09 13:00 — the two CTS grouped zero-shot evals omitted from the 18-tag
# chain: zs4k_cts196_s47_grouped and zs4k_cts196_s50_grouped (checkpoints from
# runs/grouped_20261208, TRAIN_EXIT=0, views already prepared).
#
# Runs inside tmux so a dropped ssh cannot kill it. If another tenant still holds
# the cards GRACE_MIN minutes after the gate, the holders are terminated by PID
# (the node is ours from 00:00 until our tasks finish); containers are never
# touched and our own processes are never matched.
set -uo pipefail
export TZ=Asia/Shanghai
export CONTAINER=zyc-w0

OPS=/mnt/sfs_turbo/lmc/ops_zeroshot4k_20261208
NODE=${NODE:-a54}
TARGET_AT=${TARGET_AT:-2026-12-09 13:00:00}
GRACE_MIN=${GRACE_MIN:-15}
LOG=$OPS/$NODE.two_cts.log
TAGS="zs4k_cts196_s47_grouped zs4k_cts196_s50_grouped"

say() {
  printf '[%s] [two-cts] %s\n' "$(date '+%F %T %Z')" "$*" | tee -a "$LOG"
}

busy_chips() {
  npu-smi info 2>/dev/null | grep -oE '[0-9]+ +/ +98304' |
    awk -v t=8000 '$1+0 > t {c++} END {print c+0}'
}

reclaim() {
  local p args
  local -a victims=()
  for p in $(for i in $(seq 0 7); do
      npu-smi info -t proc-mem -i "$i" 2>/dev/null |
        grep -oE 'Process id:[0-9]+' | cut -d: -f2
    done | sort -u); do
    args=$(ps -o args= -p "$p" 2>/dev/null)
    [ -n "$args" ] || continue
    case "$args" in
      *train_qwen_vla* | *inference_action_navsim* | *eval_concurrent* | \
        *queue_zeroshot4k* | *queue_grouped6* | *torchrun*) continue ;;
    esac
    victims+=("$p")
    say "holder pid=$p $(printf '%s' "$args" | cut -c1-110)"
  done
  if [ ${#victims[@]} -eq 0 ]; then
    say "no non-ours holders found"
    return 0
  fi
  say "TERM ${victims[*]}"
  kill -TERM "${victims[@]}" 2>/dev/null
  sleep 20
  local left=()
  for p in "${victims[@]}"; do [ -e "/proc/$p" ] && left+=("$p"); done
  if [ ${#left[@]} -gt 0 ]; then
    say "KILL survivors ${left[*]}"
    kill -KILL "${left[@]}" 2>/dev/null
    sleep 10
  fi
}

say "armed: gate=$TARGET_AT grace=${GRACE_MIN}m tags=$TAGS"
while [ "$(date +%s)" -lt "$(date -d "$TARGET_AT" +%s)" ]; do sleep 60; done
say "gate open; busy_chips=$(busy_chips)"

deadline=$(( $(date +%s) + GRACE_MIN * 60 ))
while [ "$(busy_chips)" -ne 0 ]; do
  if [ "$(date +%s)" -ge "$deadline" ]; then
    say "cards still held after ${GRACE_MIN}m; reclaiming by PID"
    reclaim
    break
  fi
  sleep 60
done
say "cards free ($(busy_chips) busy); starting evals"

unset TARGET_AT   # the gate is already handled above
for t in $TAGS; do
  say "eval start: $t"
  TAG=$t bash "$OPS/queue_zeroshot4k_20261208.sh" "$NODE" 2>&1 | tee -a "$LOG"
  say "eval rc=${PIPESTATUS[0]}: $t"
done
say "both evals done"
exec sleep 86400
