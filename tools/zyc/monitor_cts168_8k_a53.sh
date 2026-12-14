#!/bin/bash
# Read-only monitor for the CTS-168 band2 8k run on a53.
# Prints on checkpoint/trainer/eval state changes, plus a 30-minute heartbeat.
set -uo pipefail
export TZ=Asia/Shanghai

O=/mnt/sfs_turbo/lmc/ops_sft8k_20261211
BASE=/mnt/sfs_turbo/lmc/runs/precision_20261214/pt_cts168_mb12_band2_s43_o43
LOG=$O/cts168_8k_monitor.log
STATUS=$O/cts168_8k_monitor.status
PID=${TRAIN_PID:-3832163}

say() { printf '[%s] %s\n' "$(date '+%F %T %Z')" "$*" | tee -a "$LOG"; }
last_step() {
  tail -c 8000 "$BASE/train.log" 2>/dev/null |
    tr '\r' '\n' | grep -oE '[0-9]+/8000 \[[^]]*\]' | tail -1
}
last_loss() {
  tail -c 8000 "$BASE/train.log" 2>/dev/null |
    tr '\r' '\n' | grep -E "\{'loss'" | tail -1
}
ckpts() {
  ls -d "$BASE"/checkpoint-* 2>/dev/null | sed 's#.*/##' | tr '\n' ' '
}
pdms() { cat "$O/cts168_s43_band2_8k.pdms" 2>/dev/null; }

prev=""
last_beat=0
say "monitor started (train pid $PID)"
while true; do
  now=$(date +%s)
  alive=no
  kill -0 "$PID" 2>/dev/null && alive=yes
  step=$(last_step)
  loss=$(last_loss)
  ck=$(ckpts)
  p=$(pdms)
  state="alive=$alive ckpts=[$ck] pdms=${p:-none}"

  if [ "$state" != "$prev" ] || [ $((now - last_beat)) -ge 1800 ]; then
    say "alive=$alive step=${step:-none} ckpts=[$ck] pdms=${p:-none}"
    [ -n "$loss" ] && say "  $loss"
    printf '%s | alive=%s | step=%s | ckpts=[%s] | pdms=%s\n' \
      "$(date '+%F %T')" "$alive" "${step:-none}" "$ck" "${p:-none}" > "$STATUS"
    prev="$state"
    last_beat=$now
  fi

  if [ -n "$p" ]; then
    say "eval done: pdms=$p"
    exit 0
  fi
  sleep 120
done
