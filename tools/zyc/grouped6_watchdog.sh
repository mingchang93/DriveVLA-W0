#!/usr/bin/env bash
# Keep one grouped6 node chain alive and emit a 30-minute health/checkpoint line.
set -uo pipefail
export TZ=Asia/Shanghai

NODE=${1:?usage: grouped6_watchdog.sh <a51|a52|a53|a54>}
OPS=/mnt/sfs_turbo/lmc/ops_grouped6_20261209
RUNS=/mnt/sfs_turbo/lmc/runs/grouped6_20261209
CHAIN=$OPS/run_grouped6_node.sh
CHAIN_LOG=$OPS/$NODE.chain.log
WATCH_LOG=$OPS/$NODE.monitor.log
SESSION=grouped6-$NODE
TARGET_AT=${TARGET_AT:-"2026-12-09 00:00:00"}
TARGET_EPOCH=$(date -d "$TARGET_AT" +%s)
INTERVAL=${INTERVAL:-1800}
ONCE=${ONCE:-0}
DRY_RUN=${DRY_RUN:-0}
OUR_CONTAINER_ID=$(docker inspect -f '{{.Id}}' zyc-w0 2>/dev/null || true)

case "$NODE" in
  a51) TAGS=(pt_cts196_mb12_grouped_s42_o42_4000 pt_cts196_mb12_grouped_s44_o44_4000) ;;
  a52) TAGS=(pt_cts196_mb12_grouped_s45_o45_4000 pt_bf16_mb12_grouped_s42_o42_4000) ;;
  a53) TAGS=(pt_bf16_mb12_grouped_s44_o44_4000 pt_bf16_mb12_grouped_s45_o45_4000) ;;
  a54) TAGS=(pt_bf16_mb12_grouped_s47_o47_4000 pt_bf16_mb12_grouped_s50_o50_4000) ;;
  *) echo "unsupported node: $NODE" >&2; exit 2 ;;
esac

mkdir -p "$OPS"
say() {
  printf '[%s] [watch-%s] %s\n' "$(date '+%F %T %Z')" "$NODE" "$*" |
    tee -a "$WATCH_LOG"
}

npu_pids() {
  local i
  for i in $(seq 0 7); do
    npu-smi info -t proc-mem -i "$i" 2>/dev/null |
      grep -oE 'Process id:[0-9]+' | cut -d: -f2
  done | sort -n -u
}

hbm_max() {
  npu-smi info 2>/dev/null | grep -oE '[0-9]+ +/ +98304' |
    awk '{if ($1+0 > m) m=$1+0} END {print m+0}'
}

disk_avail_gb() {
  df -Pk /mnt/sfs_turbo 2>/dev/null |
    awk 'NR==2 {printf "%.0f", $4 / 1024 / 1024}'
}

descendants() {
  local root=$1 child
  printf '%s\n' "$root"
  for child in $(pgrep -P "$root" 2>/dev/null); do
    descendants "$child"
  done
}

session_pid() {
  tmux list-panes -t "$SESSION" -F '#{pane_pid}' 2>/dev/null | head -1
}

chain_alive() {
  pgrep -f "run_grouped6_node.sh $NODE" >/dev/null 2>&1
}

reclaim_reserved_npus() {
  [ "$(date +%s)" -ge "$TARGET_EPOCH" ] || return 0
  local pids ours root p term alive cgroup
  pids=$(npu_pids)
  [ -n "$pids" ] || return 0
  if [ -z "$OUR_CONTAINER_ID" ]; then
    say "ATTENTION cannot identify zyc-w0 container; refusing to reclaim NPU holders"
    return 0
  fi

  root=$(session_pid)
  ours=
  [ -n "$root" ] && ours=$(descendants "$root")

  term=
  for p in $pids; do
    if printf '%s\n' "$ours" | grep -qx "$p"; then
      continue
    fi
    cgroup=$(cat "/proc/$p/cgroup" 2>/dev/null)
    if printf '%s\n' "$cgroup" | grep -q "docker-${OUR_CONTAINER_ID}"; then
      continue
    fi
    say "reclaiming reserved NPU holder pid=$p cmd=$(ps -ww -o args= -p "$p" 2>/dev/null | head -c 240)"
    if [ "$DRY_RUN" = "1" ]; then
      continue
    fi
    kill -TERM "$p" 2>/dev/null && term="$term $p"
  done
  [ "$DRY_RUN" = "1" ] && return 0
  [ -n "$term" ] || return 0

  for _ in $(seq 1 15); do
    alive=
    for p in $term; do
      kill -0 "$p" 2>/dev/null && alive="$alive $p"
    done
    [ -z "$alive" ] && return 0
    sleep 1
  done
  for p in $alive; do
    say "force-killing reserved NPU holder pid=$p"
    kill -KILL "$p" 2>/dev/null || true
  done
  sleep 3
}

restart_chain() {
  local lock=$OPS/.$NODE.lock
  if ! chain_alive; then
    say "launcher missing before completion; restarting in tmux"
    tmux kill-session -t "$SESSION" 2>/dev/null || true
    # A lock is stale only when no launcher process owns it.
    rmdir "$lock" 2>/dev/null || true
    tmux new-session -d -s "$SESSION" \
      "TARGET_AT='$TARGET_AT' bash '$CHAIN' '$NODE'"
  fi
}

guard_sleep() {
  local now until_target ticks
  now=$(date +%s)
  if [ "$now" -lt "$TARGET_EPOCH" ]; then
    until_target=$((TARGET_EPOCH - now))
    if [ "$until_target" -le "$INTERVAL" ]; then
      sleep "$until_target"
    else
      sleep "$INTERVAL"
    fi
    return
  fi

  # Status stays on the 30-minute cadence, but reservation violations are
  # checked every minute so a late tenant cannot collide with a trainer.
  ticks=$((INTERVAL / 60))
  [ "$ticks" -ge 1 ] || ticks=1
  while [ "$ticks" -gt 0 ]; do
    sleep 60
    reclaim_reserved_npus
    ticks=$((ticks - 1))
  done
}

ckpt_line() {
  local tag=$1 out=$RUNS/$1 ck step age now mtime
  ck=$(ls -d "$out"/checkpoint-* 2>/dev/null | sort -V | tail -1)
  if [ -n "$ck" ]; then
    step=$(sed -n 's/.*"global_step": *\([0-9][0-9]*\).*/\1/p' \
      "$ck/trainer_state.json" 2>/dev/null | head -1)
    printf '%s=ckpt%s(%s)' "$tag" "${step:-?}" "$(basename "$ck")"
  else
    step=$(tail -c 32768 "$out/train.log" 2>/dev/null |
      tr '\r' '\n' | grep -oE '[0-9]+/8000' | tail -1 | cut -d/ -f1)
    if [ -n "$step" ]; then
      now=$(date +%s)
      mtime=$(stat -c %Y "$out/train.log" 2>/dev/null || echo "$now")
      age=$((now - mtime))
      printf '%s=step%s(log_age=%ss)' "$tag" "$step" "$age"
    else
      printf '%s=pending' "$tag"
    fi
  fi
}

say "watchdog start target=$TARGET_AT interval=${INTERVAL}s"
while :; do
  if grep -aq 'chain complete' "$CHAIN_LOG" 2>/dev/null; then
    say "chain complete; watchdog exiting"
    exit 0
  fi

  reclaim_reserved_npus
  restart_chain

  pid=$(session_pid)
  hp=$(hbm_max)
  disk=$(disk_avail_gb)
  holders=$(npu_pids | tr '\n' ',' | sed 's/,$//')
  last=$(tail -1 "$CHAIN_LOG" 2>/dev/null | tr '\n' ' ')
  ckpts=
  for tag in "${TAGS[@]}"; do
    ckpts="$ckpts $(ckpt_line "$tag")"
  done
  say "pane_pid=${pid:-missing} hbm_max=${hp}MB disk=${disk}GB holders=${holders:-none}${ckpts} last=$(printf '%s' "$last" | head -c 360)"

  if [ "${disk:-0}" -lt 100 ]; then
    say "ATTENTION SFS free=${disk}GB (<100GB)"
  fi

  for f in "$OPS/${NODE}_NEEDS_ATTENTION" "$OPS/${NODE}_NEEDS_ATTENTION_"*; do
    [ -f "$f" ] || continue
    say "ATTENTION $(basename "$f"): $(head -1 "$f" | head -c 360)"
  done

  [ "$ONCE" = "1" ] && exit 0
  guard_sleep
done
