#!/bin/bash
# Stop the BF16 lowdrop arm as soon as checkpoint-4000 is complete, then evaluate
# that checkpoint. Mirrors stop_lowdrop_4k_a52.sh so both 4k cells land together.
set -uo pipefail
export TZ=Asia/Shanghai

RUN=/mnt/sfs_turbo/lmc/runs/lowdrop_20261213/pt_bf16_mb12_lowdrop_s43_o43
ROOT=/mnt/sfs_turbo/lmc/DriveVLA-W0
O=/mnt/sfs_turbo/lmc/ops_sft8k_20261211
LOG=$O/lowdrop_bf16_stop4k.log
MARK=$O/bf16_s43_lowdrop_4k.pdms
ETAG=zs4k_bf16_s43_lowdrop
say() { printf '[%s] [a51/4k-stop] %s\n' "$(date '+%F %T %Z')" "$*" | tee -a "$LOG"; }
die() { say "!! FAILED: $*"; exit 1; }
occupied() {
  npu-smi info 2>/dev/null |
    awk '/Process id/{f=1;next} f && /^\| [0-9]+ +\| +[0-9]+ +\|/{c++} END{print c+0}'
}

say "===== armed: stop BF16 lowdrop after checkpoint-4000 ====="
for _ in $(seq 1 240); do
  step=$(grep -aoE "[0-9]+/8000 \[" "$RUN/train.log" 2>/dev/null | tail -1 | tr -d " [")
  if [ -d "$RUN/checkpoint-4000" ] && [ "${step:-0}" -ge 4100 ] \
     && [ -s "$RUN/checkpoint-4000/model.safetensors.index.json" ]; then
    break
  fi
  sleep 60
done
[ -d "$RUN/checkpoint-4000" ] || die "checkpoint-4000 never appeared"
say "checkpoint-4000 complete at step=${step:-unknown}; stopping the run"

CID=$(docker inspect -f '{{.Id}}' zyc-w0 2>/dev/null || true)
[ -n "$CID" ] || die "no zyc-w0 container"
pids=$(for i in 0 1 2 3 4 5 6 7; do
  npu-smi info -t proc-mem -i "$i" 2>/dev/null | grep -oE 'Process id:[0-9]+' | cut -d: -f2
done | sort -n -u)
targets=""
for pid in $pids; do
  args=$(ps -o args= -p "$pid" 2>/dev/null) || continue
  case "$args" in *pt_bf16_mb12_lowdrop_s43_o43*) ;; *) continue ;; esac
  cg=$(cat "/proc/$pid/cgroup" 2>/dev/null || true)
  case "$cg" in *"$CID"*) ;; *) continue ;; esac
  targets="$targets $pid"
done
[ -n "$targets" ] || die "no matching lowdrop PIDs"
for pid in $targets; do
  say "TERM $pid $(ps -o args= -p "$pid" 2>/dev/null | cut -c1-70)"
  kill -TERM "$pid" 2>/dev/null || true
done
for _ in $(seq 1 30); do
  [ "$(occupied)" -eq 0 ] && break
  sleep 5
done
if [ "$(occupied)" -ne 0 ]; then
  for pid in $targets; do
    kill -0 "$pid" 2>/dev/null && kill -KILL "$pid" 2>/dev/null || true
  done
  sleep 15
fi
say "NPUs free=$(npu-smi info 2>/dev/null | grep -c 'No running processes')"

say "evaluating $ETAG"
docker exec zyc-w0 bash "$ROOT/tools/zyc/eval_ckpt.sh" "$RUN/checkpoint-4000" "$ETAG" full 8 > "$O/lowdrop_bf16_4k_eval.out" 2>&1
pdms=$(grep -ahoE "Final average score of valid results: [0-9.]+" "$O/lowdrop_bf16_4k_eval.out" | tail -1 | grep -oE "[0-9.]+$")
succ=$(grep -ahoE "Number of successful scenarios: [0-9]+" "$O/lowdrop_bf16_4k_eval.out" | tail -1 | grep -oE "[0-9]+$")
say "eval succ=${succ:-none} pdms=${pdms:-none}"
if [ -z "$pdms" ] || [ "${succ:-0}" != "12146" ]; then
  docker exec zyc-w0 env SCORE_ONLY=1 SCORE_THREADS=64 bash "$ROOT/tools/zyc/eval_ckpt.sh" "$RUN/checkpoint-4000" "$ETAG" full 8 > "$O/lowdrop_bf16_4k_eval_retry.out" 2>&1
  pdms=$(grep -ahoE "Final average score of valid results: [0-9.]+" "$O/lowdrop_bf16_4k_eval_retry.out" | tail -1 | grep -oE "[0-9.]+$")
fi
[ -n "$pdms" ] && printf '%s\n' "$pdms" > "$MARK"
say "DONE 4k bf16 pdms=${pdms:-none}"
