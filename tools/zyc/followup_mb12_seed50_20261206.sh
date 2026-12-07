#!/usr/bin/env bash
# Queue seed 50 in tmux after the seed 48/49 pair exits on its reserved node.
set -u
export TZ=Asia/Shanghai

NODE=${1:?usage: followup_mb12_seed50_20261206.sh <a51|a52>}
case "$NODE" in
  a51)
    ITEM=c:50:50
    CTS_PRIOR=/mnt/sfs_turbo/lmc/runs/cts_mb12_20261205/pt_cts196_mb12_ds42_s48_o48
    BF16_PRIOR=/mnt/sfs_turbo/lmc/runs/bf16mb12_20261205/pt_bf16_mb12_2va_20261205_s48_o48
    ;;
  a52)
    ITEM=b:50:50
    CTS_PRIOR=/mnt/sfs_turbo/lmc/runs/cts_mb12_20261205/pt_cts196_mb12_ds42_s49_o49
    BF16_PRIOR=/mnt/sfs_turbo/lmc/runs/bf16mb12_20261205/pt_bf16_mb12_2va_20261205_s49_o49
    ;;
  *) echo "unsupported node: $NODE" >&2; exit 2 ;;
esac

OPS=/mnt/sfs_turbo/lmc/ops_cts_mb12_20261205
ROOT=/mnt/sfs_turbo/lmc/DriveVLA-W0
CURRENT=mb12-diag-$NODE
FOLLOWUP=mb12-seed50-$NODE
LOG=$OPS/$NODE.seed50.followup.log

say() {
  printf '[%s] [%s] %s\n' "$(date '+%F %T %Z')" "$NODE" "$*" |
    tee -a "$LOG"
}

prior_complete() {
  [ -f "$CTS_PRIOR/checkpoint-4000/trainer_state.json" ] &&
    [ -f "$BF16_PRIOR/checkpoint-4000/trainer_state.json" ] &&
    grep -aq 'TRAIN_EXIT=0' "$CTS_PRIOR/train.log" &&
    grep -aq 'TRAIN_EXIT=0' "$BF16_PRIOR/train.log"
}

say "waiting for prior CTS/BF16 checkpoints on $NODE"
while ! prior_complete; do
  sleep 30
done

# The interactive tmux shell remains after the launcher exits; gate on artifacts
# above, then require the launcher process itself to be gone.
while pgrep -af "arm_mb12_spread_20261205.sh $NODE" >/dev/null 2>&1; do
  sleep 10
done
sleep 5
rmdir "$OPS/.$NODE.lock" 2>/dev/null || true

if tmux has-session -t "$FOLLOWUP" 2>/dev/null; then
  say "$FOLLOWUP already exists; not launching a duplicate"
  exit 0
fi

NOW=$(date '+%F %T')
TLOG=$OPS/$NODE.seed50.tmux.log
tmux new-session -d -s "$FOLLOWUP"
tmux set-option -t "$FOLLOWUP" remain-on-exit on
tmux send-keys -t "$FOLLOWUP" \
  "cd $ROOT && TARGET_AT='$NOW' PLAN_OVERRIDE='$ITEM' bash tools/zyc/arm_mb12_spread_20261205.sh $NODE 2>&1 | tee $TLOG" \
  Enter
say "launched $FOLLOWUP plan=$ITEM target=$NOW"
