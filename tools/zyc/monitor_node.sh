#!/usr/bin/env bash
# Node-side 30-minute status heartbeat; survives SSH loss because it runs in tmux.
set -uo pipefail
log=${1:?usage: monitor_node.sh <log>}
while :; do
  {
    echo "===== $(date '+%F %T %Z') $(hostname -s 2>/dev/null) ====="
    tmux ls 2>/dev/null
    npu-smi info 2>/dev/null | grep -oE '[0-9]+ +/ +98304' |
      awk '{if ($1+0>m) m=$1+0} END {print "hbm_max_mb", m+0}'
    ps -eo pid,ppid,etime,cmd |
      grep -E 'train_qwen_vla|torchrun' | grep -v grep | head -8
    ls -1 /mnt/sfs_turbo/lmc/ops_*/*NEEDS_ATTENTION* 2>/dev/null
  } >>"$log" 2>&1
  sleep 1800
done
