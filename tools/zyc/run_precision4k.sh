#!/bin/bash
# cts168 at the 4k horizon on a51, after the 4k reference queue frees the node.
# Same band-2 order and 8k LR prefix (STEPS=8000, STOP_AT_STEP=4000); eval tag 4k.
set -uo pipefail
export TZ=Asia/Shanghai

ROOT=/mnt/sfs_turbo/lmc/DriveVLA-W0
O=/mnt/sfs_turbo/lmc/ops_sft8k_20261211
X=/mnt/sfs_turbo/lmc/amaxscan_20261212
ORDER=$X/order_band2_8k_s43.npy
RUN=/mnt/sfs_turbo/lmc/runs/precision_20261214/pt_cts168_mb12_band2_s43_o43
LOG=$O/precision_cts168_4k.log
ETAG=zs4k_cts168_s43_band2
say() { printf '[%s] [a51/cts168-4k] %s\n' "$(date '+%F %T %Z')" "$*" | tee -a "$LOG"; }
die() { say "!! FAILED: $*"; exit 1; }
occupied() {
  npu-smi info 2>/dev/null |
    awk '/Process id/{f=1;next} f && /^\| [0-9]+ +\| +[0-9]+ +\|/{c++} END{print c+0}'
}

say "===== armed: cts168 4k, waits for cts_s43_band2_4k.pdms ====="
for _ in $(seq 1 240); do
  [ -s "$O/cts_s43_band2_4k.pdms" ] && break
  sleep 60
done
[ -s "$O/cts_s43_band2_4k.pdms" ] || die "reference queue marker never appeared"
say "reference queue done; waiting for free NPUs"
for _ in $(seq 1 60); do
  [ "$(occupied)" -eq 0 ] && break
  sleep 15
done
[ "$(occupied)" -eq 0 ] || die "NPUs still occupied"
say "8 NPUs free"

mkdir -p "$RUN"
say ">>> train cts168 4k"
docker exec -w "$ROOT" zyc-w0 env \
  MODEL=/mnt/sfs_turbo/models/Qwen3-VL-2B-Instruct \
  GC=False NPROC=8 LOGSTEP=1 DATALOADER_PIN_MEMORY=False \
  SAVE_STRATEGY=steps SAVE_STEPS=1000 \
  PAIR_SAMPLING=1 DATA_SEED=42 PAIR_SAMPLING_MODE=disjoint_2va \
  ORDER_SEED=43 SEED=43 NUPLAN_PAIR_SAMPLES=768000 \
  STEPS=8000 STOP_AT_STEP=4000 BS=12 GA=1 \
  HIF8=cts HIF8_IGNORE=lm_head,o_proj HIF8_INTERVAL=10 \
  PAIR_ORDER_MODE=bucket PAIR_ORDER_BUCKET_FILE="$ORDER" \
  OUT="$RUN" PORT=26610 HCCL_RANGE=30000-30099 \
  bash tools/zyc/run_stage1_pretrain_seed.sh > "$O/precision_cts168_4k.out" 2>&1
rc=$?
say "<<< train rc=$rc quant_lines=$(grep -ac '量化 ' "$RUN/train.log" 2>/dev/null)"
[ "$rc" -eq 0 ] || die "trainer rc=$rc"
ls "$RUN"/model-*.safetensors >/dev/null 2>&1 || die "no root export"
say "export ok"

say ">>> eval $ETAG"
docker exec zyc-w0 bash "$ROOT/tools/zyc/eval_ckpt.sh" "$RUN" "$ETAG" full 8 > "$O/precision_cts168_4k_eval.out" 2>&1
pdms=$(grep -ahoE "Final average score of valid results: [0-9.]+" "$O/precision_cts168_4k_eval.out" | tail -1 | grep -oE "[0-9.]+$")
succ=$(grep -ahoE "Number of successful scenarios: [0-9]+" "$O/precision_cts168_4k_eval.out" | tail -1 | grep -oE "[0-9]+$")
say "eval succ=${succ:-none} pdms=${pdms:-none}"
if [ -z "$pdms" ] || [ "${succ:-0}" != "12146" ]; then
  docker exec zyc-w0 env SCORE_ONLY=1 SCORE_THREADS=64 bash "$ROOT/tools/zyc/eval_ckpt.sh" "$RUN" "$ETAG" full 8 > "$O/precision_cts168_4k_eval_retry.out" 2>&1
  pdms=$(grep -ahoE "Final average score of valid results: [0-9.]+" "$O/precision_cts168_4k_eval_retry.out" | tail -1 | grep -oE "[0-9.]+$")
fi
[ -n "$pdms" ] && printf '%s\n' "$pdms" > "$O/cts168_s43_band2_4k.pdms"
say "DONE cts168 4k pdms=${pdms:-none}"
