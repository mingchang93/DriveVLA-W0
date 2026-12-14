#!/bin/bash
# Aligned 4k references after the lowdrop pair: band-0.001 and band-2 checkpoint-4000 evals.
# Runs on a51; the full-eval lock serializes them with any other eval.
set -uo pipefail
export TZ=Asia/Shanghai

ROOT=/mnt/sfs_turbo/lmc/DriveVLA-W0
O=/mnt/sfs_turbo/lmc/ops_sft8k_20261211
B=/mnt/sfs_turbo/lmc/runs/bucket_20261213
D=/mnt/sfs_turbo/lmc/runs/band_20261213
BASE=/mnt/sfs_turbo/models/Qwen3-VL-2B-Instruct
LOG=$O/eval_4k_refs_queue.log
say() { printf '[%s] [refs4k] %s\n' "$(date '+%F %T %Z')" "$*" | tee -a "$LOG"; }
die() { say "!! FAILED: $*"; exit 1; }
hydrate() {
  local R=$1 f
  for f in preprocessor_config.json video_preprocessor_config.json configuration.json chat_template.json; do
    [ -e "$R/$f" ] || cp -p "$BASE/$f" "$R/$f"
  done
}
one() {
  local prec=$1 run=$2 tag=$3 mark=$4
  [ -d "$run" ] || die "missing $run"
  hydrate "$run"
  say "evaluating $tag"
  docker exec zyc-w0 bash "$ROOT/tools/zyc/eval_ckpt.sh" "$run" "$tag" full 8 > "$O/ref4k_${prec}_${mark}.out" 2>&1
  local pdms succ
  pdms=$(grep -ahoE "Final average score of valid results: [0-9.]+" "$O/ref4k_${prec}_${mark}.out" | tail -1 | grep -oE "[0-9.]+$")
  succ=$(grep -ahoE "Number of successful scenarios: [0-9]+" "$O/ref4k_${prec}_${mark}.out" | tail -1 | grep -oE "[0-9]+$")
  say "$prec succ=${succ:-none} pdms=${pdms:-none}"
  if [ -z "$pdms" ] || [ "${succ:-0}" != "12146" ]; then
    docker exec zyc-w0 env SCORE_ONLY=1 SCORE_THREADS=64 bash "$ROOT/tools/zyc/eval_ckpt.sh" "$run" "$tag" full 8 > "$O/ref4k_${prec}_${mark}_retry.out" 2>&1
    pdms=$(grep -ahoE "Final average score of valid results: [0-9.]+" "$O/ref4k_${prec}_${mark}_retry.out" | tail -1 | grep -oE "[0-9.]+$")
  fi
  [ -n "$pdms" ] && printf '%s\n' "$pdms" > "$O/${mark}.pdms"
  say "DONE $prec $mark pdms=${pdms:-none}"
}

say "===== armed: 4k reference queue ====="
for _ in $(seq 1 120); do
  [ -s "$O/bf16_s43_lowdrop_4k.pdms" ] && break
  sleep 60
done
[ -s "$O/bf16_s43_lowdrop_4k.pdms" ] || die "bf16 lowdrop marker never appeared"
say "lowdrop pair done; starting reference evals"
one bf16 "$B/pt_bf16_mb12_bucket_s43_o43/checkpoint-4000" zs4k_bf16_s43_bucket8k bf16_s43_bucket8k_4k
one cts  "$B/pt_cts196_mb12_bucket_s43_o43/checkpoint-4000" zs4k_cts196_s43_bucket8k cts_s43_bucket8k_4k
one bf16 "$D/pt_bf16_mb12_band2_s43_o43/checkpoint-4000" zs4k_bf16_s43_band2 bf16_s43_band2_4k
one cts  "$D/pt_cts196_mb12_band2_s43_o43/checkpoint-4000" zs4k_cts196_s43_band2 cts_s43_band2_4k
say "ALL DONE"
