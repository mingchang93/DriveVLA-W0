#!/bin/bash
# Eval-only: evaluate a lowdrop checkpoint-4000 that was already saved.
# usage: eval_lowdrop_ckpt4k.sh <bf16|cts>
set -uo pipefail
export TZ=Asia/Shanghai

PREC=${1:?bf16|cts}
case "$PREC" in
  bf16) RUN=/mnt/sfs_turbo/lmc/runs/lowdrop_20261213/pt_bf16_mb12_lowdrop_s43_o43
        ETAG=zs4k_bf16_s43_lowdrop; MARK=bf16_s43_lowdrop_4k.pdms ;;
  cts)  RUN=/mnt/sfs_turbo/lmc/runs/lowdrop_20261213/pt_cts196_mb12_lowdrop_s43_o43
        ETAG=zs4k_cts196_s43_lowdrop; MARK=cts_s43_lowdrop_4k.pdms ;;
  *) echo "unsupported precision $PREC" >&2; exit 2 ;;
esac
ROOT=/mnt/sfs_turbo/lmc/DriveVLA-W0
O=/mnt/sfs_turbo/lmc/ops_sft8k_20261211
LOG=$O/lowdrop_${PREC}_4k_evalonly.log
say() { printf '[%s] [%s/4k-eval] %s\n' "$(date '+%F %T %Z')" "$PREC" "$*" | tee -a "$LOG"; }
die() { say "!! FAILED: $*"; exit 1; }

[ -d "$RUN/checkpoint-4000" ] || die "no checkpoint-4000"
[ -s "$RUN/checkpoint-4000/preprocessor_config.json" ] || die "no preprocessor_config.json"
say "evaluating $ETAG"
docker exec zyc-w0 bash "$ROOT/tools/zyc/eval_ckpt.sh" "$RUN/checkpoint-4000" "$ETAG" full 8 > "$O/lowdrop_${PREC}_4k_eval.out" 2>&1
pdms=$(grep -ahoE "Final average score of valid results: [0-9.]+" "$O/lowdrop_${PREC}_4k_eval.out" | tail -1 | grep -oE "[0-9.]+$")
succ=$(grep -ahoE "Number of successful scenarios: [0-9]+" "$O/lowdrop_${PREC}_4k_eval.out" | tail -1 | grep -oE "[0-9]+$")
say "eval succ=${succ:-none} pdms=${pdms:-none}"
if [ -z "$pdms" ] || [ "${succ:-0}" != "12146" ]; then
  docker exec zyc-w0 env SCORE_ONLY=1 SCORE_THREADS=64 bash "$ROOT/tools/zyc/eval_ckpt.sh" "$RUN/checkpoint-4000" "$ETAG" full 8 > "$O/lowdrop_${PREC}_4k_eval_retry.out" 2>&1
  pdms=$(grep -ahoE "Final average score of valid results: [0-9.]+" "$O/lowdrop_${PREC}_4k_eval_retry.out" | tail -1 | grep -oE "[0-9.]+$")
fi
[ -n "$pdms" ] && printf '%s\n' "$pdms" > "$O/$MARK"
say "DONE 4k $PREC pdms=${pdms:-none}"
