#!/usr/bin/env bash
# Keep respawned VLLM NPU workers from stealing the a51/a52 reservation.
# Only processes that both hold an NPU and identify as VLLM are signalled.
set -uo pipefail
export TZ=Asia/Shanghai

NODE=${1:?usage: guard_foreign_vllm_20261210.sh <a51|a52>}
case "$NODE" in
  a51|a52) ;;
  *) echo "unsupported node: $NODE" >&2; exit 2 ;;
esac

OPS=/mnt/sfs_turbo/lmc/ops_grouped_resume_20261209
LOG=$OPS/$NODE.vllm_guard.log
END_AT=${END_AT:-2026-12-10T09:00}
mkdir -p "$OPS"

say() {
  printf '[%s] [%s] %s\n' "$(date '+%F %T %Z')" "$NODE" "$*" | tee -a "$LOG"
}

npu_vllm_pids() {
  local i
  for i in $(seq 0 7); do
    npu-smi info -t proc-mem -i "$i" 2>/dev/null |
      awk '/Process id:/ && /Process name:VLLM/ {
        match($0, /Process id:[0-9]+/)
        print substr($0, RSTART + 11, RLENGTH - 11)
      }'
  done | sort -n -u
}

end_epoch=$(date -d "$END_AT" +%s) || exit 2
say "started; end=$END_AT"

while [ "$(date +%s)" -lt "$end_epoch" ]; do
  pids=$(npu_vllm_pids)
  [ -n "$pids" ] || {
    sleep 15
    continue
  }

  for pid in $pids; do
    cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null) || continue
    case "$cmd" in
      *VLLM*) ;;
      *) continue ;;
    esac
    say "TERM pid=$pid cmd=$(printf '%s' "$cmd" | cut -c1-120)"
    kill -TERM "$pid" 2>/dev/null || true
  done

  sleep 5
  pids=$(npu_vllm_pids)
  for pid in $pids; do
    cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null) || continue
    case "$cmd" in
      *VLLM*)
        say "KILL pid=$pid cmd=$(printf '%s' "$cmd" | cut -c1-120)"
        kill -KILL "$pid" 2>/dev/null || true
        ;;
    esac
  done
  sleep 10
done

say "finished at deadline"
