#!/usr/bin/env bash
# Keep the BF16 arm alive in tmux and retry up to three times.  The arm script
# resumes from the latest checkpoint, so a retry after a crash is safe.
set -uo pipefail
node=${1:?usage: run_bf16_retry.sh <a51|a52|a53> <log>}
log=${2:?}
for i in 1 2 3; do
  bash /mnt/sfs_turbo/lmc/DriveVLA-W0/tools/zyc/arm_bf16_mb12_20261203.sh "$node" >>"$log" 2>&1
  rc=$?
  [ "$rc" -eq 0 ] && break
  echo "[$(date '+%F %T %Z')] retry attempt $i rc=$rc" >>"$log"
  sleep 120
done
exec bash
