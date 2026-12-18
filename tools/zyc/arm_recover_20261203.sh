#!/usr/bin/env bash
# Recovery pass after the main a54 chain.  It exists because:
#   * p2_cts42_mixed died on a transient HcclBroadcast at DeepSpeed startup;
#   * the first same-segment pickle was twelve identical copies;
#   * the initial run_probe call forgot to pass DATA, so same-segment/same-log
#     silently used the original mixed pickle.
# New output dirs (p2b_*) keep the bad runs separate.
set -uo pipefail
export TZ=Asia/Shanghai

TARGET_AT=${TARGET_AT:-2026-12-03 02:40:00}
ROOT=/mnt/sfs_turbo/lmc/DriveVLA-W0
OPS=/mnt/sfs_turbo/lmc/ops_probe_20261203
RUNS=/mnt/sfs_turbo/lmc/runs/probe_20261203
DATA=/mnt/sfs_turbo/zyc/official_pretrain_meta/meta/nuplan_processed_data_ndarray.pkl
CTS=/mnt/sfs_turbo/lmc/runs/cts_mb12_20261202/pt_cts196_mb12_ds42_s42_o42/checkpoint-4000
DTS=/mnt/sfs_turbo/lmc/runs/night_20261130/pt_dts196_i200_abl_20261130_s42_o43/checkpoint-4000
BF16=/mnt/sfs_turbo/lmc/runs/bf16mb12_20261203/pt_bf16_mb12_2va_20261203_s42_o42/checkpoint-4000
PICK=/mnt/sfs_turbo/lmc/runs/probe_pickles_20261203
BASE=/mnt/sfs_turbo/models/Qwen3-VL-2B-Instruct
LOG=$OPS/recover.log

mkdir -p "$OPS" "$RUNS"
say() { printf '[%s] [recover] %s\n' "$(date '+%F %T %Z')" "$*" | tee -a "$LOG"; }

occupied() {
  npu-smi info 2>/dev/null | grep -oE '[0-9]+ +/ +98304' |
    awk -v t="${FREE_HBM_MB:-8000}" '$1+0 > t {c++} END {print c+0}'
}
settle() {
  local i
  for i in $(seq 1 120); do
    [ "$(occupied)" -eq 0 ] && break
    sleep 2
  done
  sleep "${SETTLE_SECS:-45}"
}
ensure_processor() {
  local ck=$1 f
  [ -d "$ck" ] || return 0
  for f in preprocessor_config.json video_preprocessor_config.json \
           chat_template.json configuration.json; do
    [ -e "$ck/$f" ] || cp "$BASE/$f" "$ck/$f" 2>/dev/null || true
  done
}

run_probe() {  # tag ck data pairs hccl port
  local tag=$1 ck=$2 data=$3 pairs=$4 hccl=$5 port=$6
  local out=$RUNS/$tag ex try
  ensure_processor "$ck"
  for try in 1 2; do
    settle
    mkdir -p "$out"
    say ">>> $tag try=$try data=$(basename "$data")"
    docker exec -w "$ROOT" zyc-w0 env \
      MODEL="$ck" DATA="$data" OUT="$out" PORT="$port" HCCL_RANGE="$hccl" \
      NPROC=4 GC=False LOGSTEP=1 DATALOADER_PIN_MEMORY=False \
      SAVE_STRATEGY=no PAIR_SAMPLING=1 DATA_SEED=42 \
      PAIR_SAMPLING_MODE=disjoint_2va \
      HIF8= HIF8_DTS_STATIC= HIF8_DTS_HISTORY= HIF8_DTS_ALGO= \
      HIF8_DTS_STAT= HIF8_DTS_STAT_N= HIF8_DTS_STAT_ROLES= \
      VLA_SHARED_SCALE_PROBE="$out/scale.csv" \
      VLA_SHARED_SCALE_STEPS=5 VLA_SHARED_SCALE_BATCH=12 \
      VLA_SHARED_SCALE_LAYERS=0,7,14,21,27 \
      STEPS=5 STOP_AT_STEP=0 BS=12 GA=1 SEED=42 ORDER_SEED=42 \
      NUPLAN_PAIR_SAMPLES="$pairs" \
      bash tools/zyc/run_stage1_pretrain_seed.sh >"$OPS/$tag.out" 2>&1
    ex=$(grep -aoE 'TRAIN_EXIT=[0-9]+' "$out/train.log" 2>/dev/null | tail -1)
    say "$tag try=$try exit=$ex rows=$(($(wc -l <"$out/scale.csv" 2>/dev/null || echo 1) - 1))"
    [ "$ex" = "TRAIN_EXIT=0" ] && return 0
    [ "$try" = "1" ] && say "$tag failed; retrying after settle"
  done
  return 1
}

run_dts() {
  local out=$RUNS/p1b_dts_s42_o43_200 ex try
  ensure_processor "$DTS"
  for try in 1 2; do
    settle
    mkdir -p "$out"
    [ -e "$out/checkpoint-4000" ] || ln -s "$DTS" "$out/checkpoint-4000"
    say ">>> p1b_dts try=$try"
    docker exec -w "$ROOT" zyc-w0 env \
      MODEL="$DTS" OUT="$out" PORT=26977 HCCL_RANGE=29830-29839 \
      NPROC=8 GC=False LOGSTEP=1 DATALOADER_PIN_MEMORY=False \
      SAVE_STRATEGY=no PAIR_SAMPLING=1 DATA_SEED=42 \
      PAIR_SAMPLING_MODE=disjoint_2va \
      HIF8=dts HIF8_INTERVAL=200 HIF8_IGNORE=lm_head \
      HIF8_PROBE="$out/probe.csv" HIF8_PROBE_EVERY=1 \
      HIF8_PROBE_MODULES=6 HIF8_PROBE_RANK=-1 \
      STEPS=8000 STOP_AT_STEP=4200 BS=12 GA=1 SEED=42 ORDER_SEED=43 \
      NUPLAN_PAIR_SAMPLES=768000 \
      bash tools/zyc/run_stage1_pretrain_seed.sh >"$OPS/p1b_dts.out" 2>&1
    ex=$(grep -aoE 'TRAIN_EXIT=[0-9]+' "$out/train.log" 2>/dev/null | tail -1)
    say "p1b_dts try=$try exit=$ex rows=$(($(wc -l <"$out/probe.csv" 2>/dev/null || echo 1) - 1))"
    [ "$ex" = "TRAIN_EXIT=0" ] && return 0
  done
  return 1
}

# Wait, then stop the main chain so it cannot race the recovery probes.
now=$(date +%s); target=$(date -d "$TARGET_AT" +%s)
say "armed for $(date -d "@$target" '+%F %T %Z')"
while [ "$(date +%s)" -lt "$target" ]; do
  r=$((target - $(date +%s)))
  if [ "$r" -gt 60 ]; then sleep 60; else sleep "$r"; fi
done
# Do not kill the priority training before checkpoint-4000 exists.
for _ in $(seq 1 60); do
  [ -d "$BF16/global_step4000" ] && break
  sleep 60
done
tmux kill-session -t codex-a54-probe-20261203 2>/dev/null || true
for _ in $(seq 1 6); do
  pids=$(ps -eo pid,cmd | grep -E 'train_qwen_vla.py|torchrun' |
         grep -v grep | awk '{print $1}' | tr '\n' ' ')
  [ -z "$pids" ] && break
  say "stopping main-chain PIDs: $pids"
  kill -TERM $pids 2>/dev/null || true
  sleep 5
done
sleep 30

run_probe p2b_cts42_mixed "$CTS" "$DATA" 480 29840-29849 26971
run_probe p2b_cts42_same_segment "$CTS" "$PICK/same_segment.pkl" 480 29850-29859 26972
run_probe p2b_cts42_same_log "$CTS" "$PICK/same_log.pkl" 480 29860-29869 26973
if [ -d "$BF16/global_step4000" ]; then
  run_probe p2b_bf16mb12_mixed "$BF16" "$DATA" 480 29870-29879 26974
  run_probe p2b_bf16mb12_same_segment "$BF16" "$PICK/same_segment.pkl" 480 29880-29889 26975
  run_probe p2b_bf16mb12_same_log "$BF16" "$PICK/same_log.pkl" 480 29890-29899 26976
else
  say "BF16 checkpoint missing; skipping BF16 recovery probes"
fi
run_dts || true
say "===== RECOVERY COMPLETE ====="
