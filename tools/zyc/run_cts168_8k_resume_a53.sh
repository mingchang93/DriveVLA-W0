#!/bin/bash
# CTS-168 band2: resume checkpoint-4000 -> 8000 on a53, gate 2026-12-14 11:00 CST.
# Resumes into the ORIGINAL run directory so train_qwen_vla.py's
# "checkpoint-* in output_dir" branch fires. Do not use a fresh OUT.
set -uo pipefail
export TZ=Asia/Shanghai

ROOT=/mnt/sfs_turbo/lmc/DriveVLA-W0
O=/mnt/sfs_turbo/lmc/ops_sft8k_20261211
X=/mnt/sfs_turbo/lmc/amaxscan_20261212
BASE=/mnt/sfs_turbo/lmc/runs/precision_20261214/pt_cts168_mb12_band2_s43_o43
ORDER=$X/order_band2_8k_s43.npy
LOG=$O/cts168_8k_resume_a53.log
ETAG=zs8k_cts168_s43_band2
GATE=${GATE:-2026-12-14 11:00:00}

say() { printf '[%s] [a53/cts168-8k] %s\n' "$(date '+%F %T %Z')" "$*" | tee -a "$LOG"; }
die() { say "!! FAILED: $*"; exit 1; }
occupied() {
  npu-smi info 2>/dev/null |
    awk '/Process id/{f=1;next} f && /^\| [0-9]+ +\| +[0-9]+ +\|/{c++} END{print c+0}'
}

[ -d "$BASE/checkpoint-4000" ] || die "no checkpoint-4000: $BASE"
[ -s "$ORDER" ] || die "no order: $ORDER"

say "===== armed: CTS-168 band2 resume 4k -> 8k on a53, gate $GATE ====="
while [ "$(date '+%s')" -lt "$(date -d "$GATE" '+%s')" ]; do sleep 30; done
say "gate reached"

for _ in $(seq 1 60); do
  [ "$(occupied)" -eq 0 ] && break
  sleep 15
done
[ "$(occupied)" -eq 0 ] || die "NPUs still occupied after 15 min"
say "8 NPUs free"

if [ -f "$BASE/train.log" ] && [ ! -f "$BASE/train.log.4k" ]; then
  cp "$BASE/train.log" "$BASE/train.log.4k"
  say "archived 4k train.log -> train.log.4k"
fi

say ">>> train: resume checkpoint-4000, OUT=$BASE"
docker exec -w "$ROOT" zyc-w0 env \
  MODEL=/mnt/sfs_turbo/models/Qwen3-VL-2B-Instruct \
  GC=False NPROC=8 LOGSTEP=1 DATALOADER_PIN_MEMORY=False \
  SAVE_STRATEGY=steps SAVE_STEPS=1000 \
  PAIR_SAMPLING=1 DATA_SEED=42 PAIR_SAMPLING_MODE=disjoint_2va \
  ORDER_SEED=43 SEED=43 NUPLAN_PAIR_SAMPLES=768000 \
  STEPS=8000 STOP_AT_STEP=8000 BS=12 GA=1 \
  HIF8=cts HIF8_IGNORE=lm_head,o_proj HIF8_INTERVAL=10 \
  PAIR_ORDER_MODE=bucket PAIR_ORDER_BUCKET_FILE="$ORDER" \
  RESUME="$BASE/checkpoint-4000" OUT="$BASE" PORT=26610 HCCL_RANGE=30000-30099 \
  bash tools/zyc/run_stage1_resume.sh > "$O/cts168_8k_resume_a53.out" 2>&1
rc=$?
say "<<< train rc=$rc"
[ "$rc" -eq 0 ] || die "trainer rc=$rc"
ls "$BASE"/model-*.safetensors >/dev/null 2>&1 || die "no root export"
say "export ok"

say ">>> eval $ETAG"
docker exec zyc-w0 bash "$ROOT/tools/zyc/eval_ckpt.sh" "$BASE" "$ETAG" full 8 \
  > "$O/cts168_8k_resume_a53_eval.out" 2>&1
pdms=$(grep -ahoE "Final average score of valid results: [0-9.]+" \
  "$O/cts168_8k_resume_a53_eval.out" | tail -1 | grep -oE "[0-9.]+$")
succ=$(grep -ahoE "Number of successful scenarios: [0-9]+" \
  "$O/cts168_8k_resume_a53_eval.out" | tail -1 | grep -oE "[0-9]+$")
say "eval succ=${succ:-none} pdms=${pdms:-none}"

if [ -z "$pdms" ] || [ "${succ:-0}" != "12146" ]; then
  docker exec zyc-w0 env SCORE_ONLY=1 SCORE_THREADS=64 \
    bash "$ROOT/tools/zyc/eval_ckpt.sh" "$BASE" "$ETAG" full 8 \
    > "$O/cts168_8k_resume_a53_eval_retry.out" 2>&1
  pdms=$(grep -ahoE "Final average score of valid results: [0-9.]+" \
    "$O/cts168_8k_resume_a53_eval_retry.out" | tail -1 | grep -oE "[0-9.]+$")
fi

[ -n "$pdms" ] && printf '%s\n' "$pdms" > "$O/cts168_s43_band2_8k.pdms"
say "DONE cts168 8k pdms=${pdms:-none}"
