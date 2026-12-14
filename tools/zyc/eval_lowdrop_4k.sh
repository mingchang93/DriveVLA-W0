#!/bin/bash
# Evaluate the lowdrop arms' checkpoint-4000 (4k horizon) after the 8k run finishes,
# so the 4k screen can be calibrated against the measured 8k result.
# usage: eval_lowdrop_4k.sh <bf16|cts>
set -uo pipefail
export TZ=Asia/Shanghai

PREC=${1:?bf16|cts}
case "$PREC" in
  bf16) RUN=/mnt/sfs_turbo/lmc/runs/lowdrop_20261213/pt_bf16_mb12_lowdrop_s43_o43;   ETAG=zs4k_bf16_s43_lowdrop ;;
  cts)  RUN=/mnt/sfs_turbo/lmc/runs/lowdrop_20261213/pt_cts196_mb12_lowdrop_s43_o43; ETAG=zs4k_cts196_s43_lowdrop ;;
  *) echo "unsupported precision $PREC" >&2; exit 2 ;;
esac

ROOT=/mnt/sfs_turbo/lmc/DriveVLA-W0
O=/mnt/sfs_turbo/lmc/ops_sft8k_20261211
LOG=$O/lowdrop_${PREC}_4k.log
MARK=$O/${PREC}_s43_lowdrop_4k.pdms
say() { printf '[%s] [4k/%s] %s\n' "$(date '+%F %T %Z')" "$PREC" "$*" | tee -a "$LOG"; }
die() { say "!! FAILED: $*"; exit 1; }

say "===== armed: 4k eval of $RUN/checkpoint-4000 ====="
for _ in $(seq 1 144); do
  grep -q "DONE $PREC lowdrop" "$O/lowdrop_$PREC.log" 2>/dev/null && break
  sleep 300
done
grep -q "DONE $PREC lowdrop" "$O/lowdrop_$PREC.log" 2>/dev/null || die "main arm never reached DONE"
[ -d "$RUN/checkpoint-4000" ] || die "no checkpoint-4000 (save_total_limit may have pruned it)"
say "main arm done; waiting for free NPUs"
for _ in $(seq 1 60); do
  occ=$(npu-smi info 2>/dev/null |
    awk '/Process id/{f=1;next} f && /^\| [0-9]+ +\| +[0-9]+ +\|/{c++} END{print c+0}')
  [ "$occ" -eq 0 ] && break
  sleep 30
done
say "evaluating $ETAG"
docker exec zyc-w0 bash "$ROOT/tools/zyc/eval_ckpt.sh" "$RUN/checkpoint-4000" "$ETAG" full 8 > "$O/lowdrop_${PREC}_4k_eval.out" 2>&1
pdms=$(grep -ahoE "Final average score of valid results: [0-9.]+" "$O/lowdrop_${PREC}_4k_eval.out" | tail -1 | grep -oE "[0-9.]+$")
succ=$(grep -ahoE "Number of successful scenarios: [0-9]+" "$O/lowdrop_${PREC}_4k_eval.out" | tail -1 | grep -oE "[0-9]+$")
say "eval succ=${succ:-none} pdms=${pdms:-none}"
if [ -z "$pdms" ] || [ "${succ:-0}" != "12146" ]; then
  docker exec zyc-w0 env SCORE_ONLY=1 SCORE_THREADS=64 bash "$ROOT/tools/zyc/eval_ckpt.sh" "$RUN/checkpoint-4000" "$ETAG" full 8 > "$O/lowdrop_${PREC}_4k_eval_retry.out" 2>&1
  pdms=$(grep -ahoE "Final average score of valid results: [0-9.]+" "$O/lowdrop_${PREC}_4k_eval_retry.out" | tail -1 | grep -oE "[0-9.]+$")
fi
[ -n "$pdms" ] && printf '%s\n' "$pdms" > "$MARK"
say "DONE 4k $PREC pdms=${pdms:-none}"
