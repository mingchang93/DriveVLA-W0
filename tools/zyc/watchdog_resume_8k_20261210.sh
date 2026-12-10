#!/usr/bin/env bash
# Keep the a51/a52 grouped 8k queue alive through transient external preemption.
set -uo pipefail
export TZ=Asia/Shanghai

NODE=${1:?usage: watchdog_resume_8k_20261210.sh <a51|a52>}
case "$NODE" in
  a51|a52) ;;
  *) echo "unsupported node: $NODE" >&2; exit 2 ;;
esac

OPS=/mnt/sfs_turbo/lmc/ops_grouped_resume_20261209
QUEUE=/mnt/sfs_turbo/lmc/DriveVLA-W0/tools/zyc/queue_resume_8k_eval_20261209.sh
LOG=$OPS/$NODE.watchdog.log
END_AT=${END_AT:-2026-12-10T09:00}
RETRY_SECONDS=${RETRY_SECONDS:-60}
TRAIN_BUDGET_MIN=${TRAIN_BUDGET_MIN:-175}
EVAL_BUDGET_MIN=${EVAL_BUDGET_MIN:-30}
export TRAIN_BUDGET_MIN EVAL_BUDGET_MIN
mkdir -p "$OPS"

say() {
  printf '[%s] [%s] %s\n' "$(date '+%F %T %Z')" "$NODE" "$*" | tee -a "$LOG"
}

end_epoch=$(date -d "$END_AT" +%s) || exit 2
attempt=0
say "watchdog started; end=$END_AT retry=${RETRY_SECONDS}s train_budget=${TRAIN_BUDGET_MIN}m eval_budget=${EVAL_BUDGET_MIN}m"

while [ "$(date +%s)" -lt "$end_epoch" ]; do
  if [ -f "$OPS/${NODE}_QUEUE_COMPLETE" ]; then
    say "queue complete marker found"
    exit 0
  fi

  attempt=$((attempt + 1))
  attention=$OPS/${NODE}_NEEDS_ATTENTION
  if [ -f "$attention" ]; then
    mv "$attention" "$OPS/${NODE}_NEEDS_ATTENTION.watchdog$(date +%H%M%S)"
  fi

  say "attempt $attempt: launching queue"
  bash "$QUEUE" "$NODE"
  rc=$?

  if [ -f "$OPS/${NODE}_QUEUE_COMPLETE" ]; then
    say "attempt $attempt: queue complete"
    exit 0
  fi

  say "attempt $attempt: queue exited rc=$rc; retrying in ${RETRY_SECONDS}s"
  [ "$(date +%s)" -lt "$end_epoch" ] || break
  sleep "$RETRY_SECONDS"
done

say "watchdog stopped at or after deadline"
exit 1
