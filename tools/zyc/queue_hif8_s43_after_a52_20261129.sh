#!/bin/bash
# a53 was occupied by an unrelated container after the scheduled cleanup.
# Run the seed-43 SFT/eval chain on a52 after a52 completes seed 42.
set -uo pipefail
export TZ=Asia/Shanghai

W=/mnt/sfs_turbo/zyc/drivevla-w0-zyc
OPS=$W/ops
WAIT_SESSION=codex-pair-dts168-42-resume-20261129
RUN_SESSION=codex-pair-dts168-43-fallback-a52-20261129
LOG=$OPS/queue_hif8_s43_after_a52_20261129.log

say() {
  printf '[%s] [a52-s43-fallback] %s\n' "$(date '+%F %T %Z')" "$*" | tee -a "$LOG"
}

say "waiting for $WAIT_SESSION to finish before running seed 43 on a52"
while tmux has-session -t "$WAIT_SESSION" 2>/dev/null; do
  dead=$(tmux display-message -p -t "$WAIT_SESSION" '#{pane_dead}' 2>/dev/null || echo 1)
  [ "$dead" = "1" ] && break
  sleep 30
done

say "a52 seed-42 chain is no longer active; launching seed-43 SFT/eval"
exec env WAIT_FREE_ROUNDS=720 \
  bash "$OPS/resume_pair_hif8_sft_eval_20261129.sh" 43 a52
