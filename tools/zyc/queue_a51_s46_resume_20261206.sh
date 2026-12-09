#!/usr/bin/env bash
# Queue the two intentionally stopped s46/o46 cells behind a51's current arm.
# This is a fresh 4k run because no checkpoint-2000 exists.
set -uo pipefail
export TZ=Asia/Shanghai

ROOT=/mnt/sfs_turbo/lmc/DriveVLA-W0
OPS=/mnt/sfs_turbo/lmc/ops_cts_mb12_20261205
LOG=$OPS/a51_s46_resume_queue.log

say() { printf '[%s] [a51-resume-queue] %s\n' "$(date '+%F %T %Z')" "$*" | tee -a "$LOG"; }
hbm_max() {
  npu-smi info 2>/dev/null | grep -oE '[0-9]+ +/ +98304' |
    awk '{if ($1+0 > m) m=$1+0} END {print m+0}'
}

say "waiting for current a51 queue lock to clear"
while [ -d "$OPS/.a51.lock" ]; do
  sleep 30
done

say "waiting for NPUs to return to idle baseline"
until [ "$(hbm_max)" -le 8000 ]; do
  sleep 30
done

say "starting c:46:46 then b:46:46"
cd "$ROOT" || exit 1
PLAN_OVERRIDE="c:46:46 b:46:46" \
  bash tools/zyc/arm_mb12_spread_20261205.sh a51
rc=$?
say "queue exited rc=$rc"
exit "$rc"
