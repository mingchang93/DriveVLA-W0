#!/usr/bin/env bash
# Node-local 30-minute training monitor. It survives SSH disconnects in tmux.
set -u
export TZ=Asia/Shanghai

NODE=${1:?usage: monitor_grouped_20261208.sh <a51|a52>}
OPS=/mnt/sfs_turbo/lmc/ops_grouped_20261208
RUNS=/mnt/sfs_turbo/lmc/runs/grouped_20261208
LOG=$OPS/$NODE.monitor.log
mkdir -p "$OPS"

say() {
  printf '[%s] [%s] %s\n' "$(date '+%F %T %Z')" "$NODE" "$*" |
    tee -a "$LOG"
}

npu_pids() {
  local i
  for i in $(seq 0 7); do
    npu-smi info -t proc-mem -i "$i" 2>/dev/null |
      grep -oE 'Process id:[0-9]+' | cut -d: -f2
  done | sort -n -u
}

snapshot() {
  local hbm pids queue rc active
  hbm=$(npu-smi info 2>/dev/null | grep -oE '[0-9]+ +/ +98304' |
    awk '{if ($1+0>m)m=$1+0} END{print m+0}')
  pids=$(npu_pids | tr '\n' ' ')
  queue=$(pgrep -af "queue_grouped_20261208.sh $NODE" | head -1)
  rc=$(ls -t "$RUNS"/*/train.log 2>/dev/null | head -1)
  active=$(grep -aE '^\{.*(loss|global_step)' "$rc" 2>/dev/null | tail -1)
  say "hbm_max=${hbm}MB npu_pids=[${pids% }] queue=[${queue:-none}]"
  say "latest_log=${rc:-none}"
  [ -n "$active" ] && say "train_tail=$active"
  say "tmux=$(tmux ls 2>/dev/null | grep -E "grouped-20261208|grouped-guard-20261208" | tr '\n' ';')"
  say "markers=$(find "$OPS" -maxdepth 1 -name "${NODE}_NEEDS_ATTENTION*" -printf '%f ' 2>/dev/null)"
  say "disk=$(df -h /mnt/sfs_turbo | awk 'NR==2 {print $4" free, "$5" used"}')"
}

say "monitor started; cadence=30 minutes"
while :; do
  STAGE=monitor snapshot
  sleep 1800
done
