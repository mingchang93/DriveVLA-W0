#!/usr/bin/env bash
# Optional seeds 43/44 probes on a54 while a51/a52 train.
set -uo pipefail
export TZ=Asia/Shanghai

ROOT=/mnt/sfs_turbo/lmc/DriveVLA-W0
OPS=/mnt/sfs_turbo/lmc/ops_probe_20261203
RUNS=/mnt/sfs_turbo/lmc/runs/probe_20261203
DATA=/mnt/sfs_turbo/zyc/official_pretrain_meta/meta/nuplan_processed_data_ndarray.pkl
CTS43=/mnt/sfs_turbo/lmc/runs/cts_mb12_20261202/pt_cts196_mb12_ds42_s43_o43/checkpoint-4000
CTS44=/mnt/sfs_turbo/lmc/runs/cts_mb12_20261202/pt_cts196_mb12_ds42_s44_o44/checkpoint-4000
BF43=/mnt/sfs_turbo/lmc/runs/bf16mb12_20261203/pt_bf16_mb12_2va_20261203_s43_o43/checkpoint-4000
BF44=/mnt/sfs_turbo/lmc/runs/bf16mb12_20261203/pt_bf16_mb12_2va_20261203_s44_o44/checkpoint-4000
BASE=/mnt/sfs_turbo/models/Qwen3-VL-2B-Instruct
LOG=$OPS/optional.log

say() { printf '[%s] [optional] %s\n' "$(date '+%F %T %Z')" "$*" | tee -a "$LOG"; }
occupied() {
  npu-smi info 2>/dev/null | grep -oE '[0-9]+ +/ +98304' |
    awk -v t="${FREE_HBM_MB:-8000}" '$1+0 > t {c++} END {print c+0}'
}
settle() {
  local i
  for i in $(seq 1 120); do [ "$(occupied)" -eq 0 ] && break; sleep 2; done
  sleep 45
}
ensure_processor() {
  local ck=$1 f
  [ -d "$ck" ] || return 0
  for f in preprocessor_config.json video_preprocessor_config.json \
           chat_template.json configuration.json; do
    [ -e "$ck/$f" ] || cp "$BASE/$f" "$ck/$f" 2>/dev/null || true
  done
}
run_probe() {  # tag ck hccl port
  local tag=$1 ck=$2 hccl=$3 port=$4 out=$RUNS/$1 ex try
  ensure_processor "$ck"
  for try in 1 2; do
    settle
    mkdir -p "$out"
    say ">>> $tag try=$try"
    docker exec -w "$ROOT" zyc-w0 env \
      MODEL="$ck" DATA="$DATA" OUT="$out" PORT="$port" HCCL_RANGE="$hccl" \
      NPROC=4 GC=False LOGSTEP=1 DATALOADER_PIN_MEMORY=False \
      SAVE_STRATEGY=no PAIR_SAMPLING=1 DATA_SEED=42 \
      PAIR_SAMPLING_MODE=disjoint_2va \
      HIF8= HIF8_DTS_STATIC= HIF8_DTS_HISTORY= HIF8_DTS_ALGO= \
      HIF8_DTS_STAT= HIF8_DTS_STAT_N= HIF8_DTS_STAT_ROLES= \
      VLA_SHARED_SCALE_PROBE="$out/scale.csv" \
      VLA_SHARED_SCALE_STEPS=5 VLA_SHARED_SCALE_BATCH=12 \
      VLA_SHARED_SCALE_LAYERS=0,7,14,21,27 \
      STEPS=5 STOP_AT_STEP=0 BS=12 GA=1 SEED=42 ORDER_SEED=42 \
      NUPLAN_PAIR_SAMPLES=480 \
      bash tools/zyc/run_stage1_pretrain_seed.sh >"$OPS/$tag.out" 2>&1
    ex=$(grep -aoE 'TRAIN_EXIT=[0-9]+' "$out/train.log" 2>/dev/null | tail -1)
    say "$tag try=$try exit=$ex rows=$(($(wc -l <"$out/scale.csv" 2>/dev/null || echo 1) - 1))"
    [ "$ex" = "TRAIN_EXIT=0" ] && return 0
  done
  return 1
}

run_probe p2b_cts43_mixed "$CTS43" 29820-29829 26981 || true
run_probe p2b_cts44_mixed "$CTS44" 29830-29839 26982 || true

say "waiting for BF16 s43/s44 checkpoints"
for _ in $(seq 1 240); do
  [ -d "$BF43/global_step4000" ] && [ -d "$BF44/global_step4000" ] && break
  sleep 60
done
if [ -d "$BF43/global_step4000" ]; then
  run_probe p2b_bf16mb12_s43_mixed "$BF43" 29840-29849 26983 || true
fi
if [ -d "$BF44/global_step4000" ]; then
  run_probe p2b_bf16mb12_s44_mixed "$BF44" 29850-29859 26984 || true
fi
say "===== OPTIONAL COMPLETE ====="
