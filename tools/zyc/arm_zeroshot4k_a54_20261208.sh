#!/usr/bin/env bash
# Armed wrapper: hold the reservation gate until 11:00, then run the a54
# zero-shot arm (default tag zs4k_cts196_s43_ungrouped) inside container zyc-w0.
set -uo pipefail
export TZ=Asia/Shanghai
OPS=/mnt/sfs_turbo/lmc/ops_zeroshot4k_20261208
cd "$OPS" || exit 1
export TARGET_AT="2026-12-08 11:00:00"
export CONTAINER=zyc-w0
bash "$OPS/queue_zeroshot4k_20261208.sh" a54 2>&1 | tee -a "$OPS/a54.armed.log"
echo "[armed wrapper] queue exited rc=${PIPESTATUS[0]} at $(date '+%F %T %Z')"
exec sleep 86400
