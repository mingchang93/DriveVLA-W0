#!/bin/bash
# Aligned 4k references for the lowdrop pair: evaluate the band-0.001 8k runs'
# checkpoint-4000. Full evals are serialized globally, so this waits for both
# lowdrop 4k markers before entering the queue (the pair has the tighter deadline).
set -uo pipefail
export TZ=Asia/Shanghai

ROOT=/mnt/sfs_turbo/lmc/DriveVLA-W0
O=/mnt/sfs_turbo/lmc/ops_sft8k_20261211
B=/mnt/sfs_turbo/lmc/runs/bucket_20261213
LOG=$O/bucket8k_4k_refs_after_ld.log
say() { printf '[%s] [a53/refs4k] %s\n' "$(date '+%F %T %Z')" "$*" | tee -a "$LOG"; }
die() { say "!! FAILED: $*"; exit 1; }
occupied() {
  npu-smi info 2>/dev/null |
    awk '/Process id/{f=1;next} f && /^\| [0-9]+ +\| +[0-9]+ +\|/{c++} END{print c+0}'
}
one() {
  local prec=$1 run=$2 tag=$3 mark=$4
  say "evaluating $tag"
  docker exec zyc-w0 bash "$ROOT/tools/zyc/eval_ckpt.sh" "$run" "$tag" full 8 > "$O/bucket8k_${prec}_4k_eval.out" 2>&1
  local pdms succ
  pdms=$(grep -ahoE "Final average score of valid results: [0-9.]+" "$O/bucket8k_${prec}_4k_eval.out" | tail -1 | grep -oE "[0-9.]+$")
  succ=$(grep -ahoE "Number of successful scenarios: [0-9]+" "$O/bucket8k_${prec}_4k_eval.out" | tail -1 | grep -oE "[0-9]+$")
  say "$prec succ=${succ:-none} pdms=${pdms:-none}"
  if [ -z "$pdms" ] || [ "${succ:-0}" != "12146" ]; then
    docker exec zyc-w0 env SCORE_ONLY=1 SCORE_THREADS=64 bash "$ROOT/tools/zyc/eval_ckpt.sh" "$run" "$tag" full 8 > "$O/bucket8k_${prec}_4k_eval_retry.out" 2>&1
    pdms=$(grep -ahoE "Final average score of valid results: [0-9.]+" "$O/bucket8k_${prec}_4k_eval_retry.out" | tail -1 | grep -oE "[0-9.]+$")
  fi
  [ -n "$pdms" ] && printf '%s\n' "$pdms" > "$O/${mark}.pdms"
  say "DONE $prec 4k pdms=${pdms:-none}"
}

say "===== armed: refs after both lowdrop 4k markers ====="
for _ in $(seq 1 240); do
  if [ -s "$O/bf16_s43_lowdrop_4k.pdms" ] && [ -s "$O/cts_s43_lowdrop_4k.pdms" ]; then
    break
  fi
  sleep 60
done
if [ ! -s "$O/bf16_s43_lowdrop_4k.pdms" ] || [ ! -s "$O/cts_s43_lowdrop_4k.pdms" ]; then
  die "lowdrop 4k markers never both appeared"
fi
say "both lowdrop 4k markers seen; waiting for free NPUs"
for _ in $(seq 1 60); do
  [ "$(occupied)" -eq 0 ] && break
  sleep 30
done
[ "$(occupied)" -eq 0 ] || die "NPUs still occupied"

one bf16 "$B/pt_bf16_mb12_bucket_s43_o43/checkpoint-4000" zs4k_bf16_s43_bucket8k bf16_s43_bucket8k_4k
one cts "$B/pt_cts196_mb12_bucket_s43_o43/checkpoint-4000" zs4k_cts196_s43_bucket8k cts_s43_bucket8k_4k
say "ALL DONE"
