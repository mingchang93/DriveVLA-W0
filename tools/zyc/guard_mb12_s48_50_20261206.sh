#!/usr/bin/env bash
# Keep the 2026-12-06 s48-s50 diagonal runs on their reserved NPUs.
# Only NPU-holder PIDs are signalled; containers are never touched.
set -u
export TZ=Asia/Shanghai

NODE=${1:?usage: guard_mb12_s48_50_20261206.sh <a51|a52|a53|a54>}
OPS=/mnt/sfs_turbo/lmc/ops_cts_mb12_20261205
LOG=$OPS/$NODE.guard.log
CTS_ROOT=/mnt/sfs_turbo/lmc/runs/cts_mb12_20261205
BF16_ROOT=/mnt/sfs_turbo/lmc/runs/bf16mb12_20261205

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

say "guard started"
while :; do
  for pid in $(npu_pids); do
    args=$(ps -o args= -p "$pid" 2>/dev/null)
    [ -n "$args" ] || continue
    case "$args" in
      *"$CTS_ROOT/"*|*"$BF16_ROOT/"*) continue ;;
    esac
    say "TERM non-project NPU holder pid=$pid args=$args"
    kill -TERM "$pid" 2>/dev/null || true
  done

  sleep 30
  for pid in $(npu_pids); do
    args=$(ps -o args= -p "$pid" 2>/dev/null)
    [ -n "$args" ] || continue
    case "$args" in
      *"$CTS_ROOT/"*|*"$BF16_ROOT/"*) continue ;;
    esac
    if kill -0 "$pid" 2>/dev/null; then
      say "KILL surviving non-project NPU holder pid=$pid args=$args"
      kill -KILL "$pid" 2>/dev/null || true
    fi
  done
done
