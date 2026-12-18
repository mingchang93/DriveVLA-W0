#!/usr/bin/env bash
# a54 probe chain, armed for 2026-12-02 23:30 CST.
#
#   1. P1: 200 steps from CTS s42_o42 checkpoint-4000 with every rank writing
#      amax (HIF8_PROBE_RANK=-1), plus the per-batch sample identity sidecar.
#   2. P2: 20-step per-sample probes on the same CTS checkpoint, for mixed /
#      same-segment / same-log batches.
#   3. Wait for the BF16 mb12 step-4000 checkpoint from the a51-a53 queue, then
#      repeat the three P2 conditions on it.
#
# Every job runs inside the existing zyc-w0 container via docker exec.  NPU
# holder cleanup is host-side and kills PIDs only, never containers.
set -uo pipefail
export TZ=Asia/Shanghai

TARGET_AT=${TARGET_AT:-2026-12-02 23:30:00}
ROOT=/mnt/sfs_turbo/lmc/DriveVLA-W0
OPS=/mnt/sfs_turbo/lmc/ops_probe_20261203
RUNS=/mnt/sfs_turbo/lmc/runs/probe_20261203
LOG=$OPS/a54.log
DATA=/mnt/sfs_turbo/zyc/official_pretrain_meta/meta/nuplan_processed_data_ndarray.pkl
CTS=/mnt/sfs_turbo/lmc/runs/cts_mb12_20261202/pt_cts196_mb12_ds42_s42_o42/checkpoint-4000
CTS43=/mnt/sfs_turbo/lmc/runs/cts_mb12_20261202/pt_cts196_mb12_ds42_s43_o43/checkpoint-4000
CTS44=/mnt/sfs_turbo/lmc/runs/cts_mb12_20261202/pt_cts196_mb12_ds42_s44_o44/checkpoint-4000
DTS=/mnt/sfs_turbo/lmc/runs/night_20261130/pt_dts196_i200_abl_20261130_s42_o43/checkpoint-4000
BF16_MB1=/mnt/sfs_turbo/lmc/runs/bf16mb1_20261201/pt_bf16_mb1_2va_20261201_s42/checkpoint-4000
BF16_MB12=/mnt/sfs_turbo/lmc/runs/bf16mb12_20261203/pt_bf16_mb12_2va_20261203_s42_o42/checkpoint-4000
BF16_MB12_43=/mnt/sfs_turbo/lmc/runs/bf16mb12_20261203/pt_bf16_mb12_2va_20261203_s43_o43/checkpoint-4000
BF16_MB12_44=/mnt/sfs_turbo/lmc/runs/bf16mb12_20261203/pt_bf16_mb12_2va_20261203_s44_o44/checkpoint-4000
PICK=/mnt/sfs_turbo/lmc/runs/probe_pickles_20261203
BASE=/mnt/sfs_turbo/models/Qwen3-VL-2B-Instruct

mkdir -p "$OPS" "$RUNS"
say() { printf '[%s] [a54] %s\n' "$(date '+%F %T %Z')" "$*" | tee -a "$LOG"; }
die() { say "!! FAILED: $*"; printf '%s\n' "$*" >"$OPS/a54_NEEDS_ATTENTION"; exit 1; }

npu_pids() {
  local i
  for i in $(seq 0 7); do
    npu-smi info -t proc-mem -i "$i" 2>/dev/null |
      grep -oE 'Process id:[0-9]+' | cut -d: -f2
  done | sort -n -u
}
hbm_max() {
  npu-smi info 2>/dev/null | grep -oE '[0-9]+ +/ +98304' |
    awk '{if ($1+0 > m) m=$1+0} END {print m+0}'
}
occupied() {
  npu-smi info 2>/dev/null | grep -oE '[0-9]+ +/ +98304' |
    awk -v t="${FREE_HBM_MB:-8000}" '$1+0 > t {c++} END {print c+0}'
}
kill_npu_holders() {
  local round pids_raw i
  local -a pids=() rem=()
  for round in $(seq 1 12); do
    pids_raw=$(npu_pids)
    [ -z "$pids_raw" ] && { say "NPUs free"; return 0; }
    mapfile -t pids <<<"$pids_raw"
    say "cleanup round=$round TERM ${pids[*]}"
    ps -o pid,ppid,user,etime,args -p "$(IFS=,; echo "${pids[*]}")" | tee -a "$LOG" || true
    kill -TERM "${pids[@]}" 2>/dev/null || true
    sleep 5
    mapfile -t rem < <(npu_pids)
    [ "${#rem[@]}" -gt 0 ] && { say "KILL ${rem[*]}"; kill -KILL "${rem[@]}" 2>/dev/null || true; }
    for i in $(seq 1 20); do
      [ "$(occupied)" -eq 0 ] && { say "NPUs cleared"; return 0; }
      sleep 2
    done
  done
  die "NPU holders survived cleanup: $(npu_pids | tr '\n' ' ')"
}
wait_target() {
  local t now r
  t=$(date -d "$TARGET_AT" +%s) || die "bad TARGET_AT=$TARGET_AT"
  say "armed for $(date -d "@$t" '+%F %T %Z')"
  while :; do
    now=$(date +%s); [ "$now" -ge "$t" ] && break
    r=$((t - now)); if [ "$r" -gt 60 ]; then sleep 60; else sleep "$r"; fi
  done
}

ensure_processor() {  # checkpoints do not save the image processor; add it
  local ck=$1 f
  [ -d "$ck" ] || return 0
  for f in preprocessor_config.json video_preprocessor_config.json \
           chat_template.json configuration.json; do
    [ -e "$ck/$f" ] || cp "$BASE/$f" "$ck/$f" 2>/dev/null || true
  done
}

COMMON=(
  GC=False LOGSTEP=1 DATALOADER_PIN_MEMORY=False
  SAVE_STRATEGY=no
  PAIR_SAMPLING=1 DATA_SEED=42 PAIR_SAMPLING_MODE=disjoint_2va
  HIF8_DTS_STATIC= HIF8_DTS_HISTORY= HIF8_DTS_ALGO=
  HIF8_DTS_STAT= HIF8_DTS_STAT_N= HIF8_DTS_STAT_ROLES=
)

run_p1() {
  local out=$RUNS/p1_cts_s42_o42_200
  local ex
  ensure_processor "$CTS"
  mkdir -p "$out"
  [ -e "$out/checkpoint-4000" ] || ln -s "$CTS" "$out/checkpoint-4000"
  say ">>> P1 200 steps from $CTS"
  docker exec -w "$ROOT" zyc-w0 env \
    MODEL="$CTS" OUT="$out" PORT=26950 HCCL_RANGE=29800-29899 \
    NPROC=8 \
    HIF8=cts HIF8_IGNORE=lm_head \
    HIF8_PROBE="$out/probe.csv" HIF8_PROBE_EVERY=1 \
    HIF8_PROBE_MODULES=6 HIF8_PROBE_RANK=-1 \
    VLA_SAMPLE_LOG="$out/samples.jsonl" \
    STEPS=8000 STOP_AT_STEP=4200 BS=12 GA=1 SEED=42 ORDER_SEED=42 \
    NUPLAN_PAIR_SAMPLES=768000 \
    "${COMMON[@]}" \
    bash tools/zyc/run_stage1_pretrain_seed.sh >"$OPS/p1.out" 2>&1
  ex=$(grep -aoE 'TRAIN_EXIT=[0-9]+' "$out/train.log" 2>/dev/null | tail -1)
  say "P1 exit=$ex rows=$(($(wc -l <"$out/probe.csv" 2>/dev/null || echo 1) - 1))"
  [ "$ex" = "TRAIN_EXIT=0" ] || say "P1 FAILED; continuing to P2"
}

run_p1_dts() {
  local out=$RUNS/p1_dts_s42_o43_200
  local ex
  ensure_processor "$DTS"
  mkdir -p "$out"
  [ -e "$out/checkpoint-4000" ] || ln -s "$DTS" "$out/checkpoint-4000"
  say ">>> P1-DTS 200 steps from $DTS"
  docker exec -w "$ROOT" zyc-w0 env \
    MODEL="$DTS" OUT="$out" PORT=26952 HCCL_RANGE=29800-29899 \
    NPROC=8 \
    HIF8=dts HIF8_INTERVAL=200 HIF8_IGNORE=lm_head \
    HIF8_PROBE="$out/probe.csv" HIF8_PROBE_EVERY=1 \
    HIF8_PROBE_MODULES=6 HIF8_PROBE_RANK=-1 \
    STEPS=8000 STOP_AT_STEP=4200 BS=12 GA=1 SEED=42 ORDER_SEED=43 \
    NUPLAN_PAIR_SAMPLES=768000 \
    "${COMMON[@]}" \
    bash tools/zyc/run_stage1_pretrain_seed.sh >"$OPS/p1_dts.out" 2>&1
  ex=$(grep -aoE 'TRAIN_EXIT=[0-9]+' "$out/train.log" 2>/dev/null | tail -1)
  say "P1-DTS exit=$ex rows=$(($(wc -l <"$out/probe.csv" 2>/dev/null || echo 1) - 1))"
  [ "$ex" = "TRAIN_EXIT=0" ] || say "P1-DTS FAILED; continuing"
}

run_bf16_s42() {
  # Seed 42 is the priority.  a54 is free after the P1/P2 chain, so train the
  # matched BF16 mb12 4k here instead of waiting for a51 at 03:30.
  local out=/mnt/sfs_turbo/lmc/runs/bf16mb12_20261203/pt_bf16_mb12_2va_20261203_s42_o42
  local ex
  if [ -d "$out/checkpoint-4000/global_step4000" ]; then
    say "BF16 mb12 s42 already complete; skipping training"
    ensure_processor "$out/checkpoint-4000"
    return 0
  fi
  for _ in $(seq 1 90); do
    [ "$(occupied)" -eq 0 ] && break
    sleep 2
  done
  say ">>> BF16 mb12 s42 4k on a54 (priority pair)"
  docker exec -w "$ROOT" zyc-w0 env \
    MODEL="$BASE" OUT="$out" PORT=26953 HCCL_RANGE=29830-29899 \
    NPROC=8 GC=False LOGSTEP=1 DATALOADER_PIN_MEMORY=False \
    SAVE_STRATEGY=steps SAVE_STEPS=1000 \
    PAIR_SAMPLING=1 DATA_SEED=42 PAIR_SAMPLING_MODE=disjoint_2va \
    HIF8= HIF8_DTS_STATIC= HIF8_DTS_HISTORY= HIF8_DTS_ALGO= \
    HIF8_DTS_STAT= HIF8_DTS_STAT_N= HIF8_DTS_STAT_ROLES= \
    STEPS=8000 STOP_AT_STEP=4000 BS=12 GA=1 SEED=42 ORDER_SEED=42 \
    NUPLAN_PAIR_SAMPLES=768000 \
    bash tools/zyc/run_stage1_pretrain_seed.sh >"$OPS/bf16_s42.out" 2>&1
  ex=$(grep -aoE 'TRAIN_EXIT=[0-9]+' "$out/train.log" 2>/dev/null | tail -1)
  say "BF16 s42 exit=$ex latest=$(ls -d "$out"/checkpoint-* 2>/dev/null | sort -V | tail -1)"
  [ "$ex" = "TRAIN_EXIT=0" ] || say "BF16 s42 FAILED"
  ensure_processor "$out/checkpoint-4000"
}

run_probe() {  # $1=tag $2=model ckpt $3=data $4=pair samples
  local tag=$1 ck=$2 data=$3 pairs=$4 out=$RUNS/$1
  local ex
  ensure_processor "$ck"
  mkdir -p "$out"
  say ">>> $tag  model=$ck  data=$(basename "$data")"
  docker exec -w "$ROOT" zyc-w0 env \
    MODEL="$ck" OUT="$out" PORT=26951 HCCL_RANGE=29810-29899 \
    NPROC=4 \
    HIF8= \
    VLA_SHARED_SCALE_PROBE="$out/scale.csv" \
    VLA_SHARED_SCALE_STEPS=5 VLA_SHARED_SCALE_BATCH=12 \
    VLA_SHARED_SCALE_LAYERS=0,7,14,21,27 \
    STEPS=5 STOP_AT_STEP=0 BS=12 GA=1 SEED=42 ORDER_SEED=42 \
    NUPLAN_PAIR_SAMPLES="$pairs" \
    "${COMMON[@]}" \
    bash tools/zyc/run_stage1_pretrain_seed.sh >"$OPS/$tag.out" 2>&1
  ex=$(grep -aoE 'TRAIN_EXIT=[0-9]+' "$out/train.log" 2>/dev/null | tail -1)
  say "$tag exit=$ex rows=$(($(wc -l <"$out/scale.csv" 2>/dev/null || echo 1) - 1))"
  [ "$ex" = "TRAIN_EXIT=0" ] || say "$tag FAILED"
}

wait_target
kill_npu_holders
run_p1
run_p1_dts

# CTS step-4000: the three batch conditions
run_probe p2_cts42_mixed "$CTS" "$DATA" 480
run_probe p2_cts42_same_segment "$CTS" "$PICK/same_segment.pkl" 480
run_probe p2_cts42_same_log "$CTS" "$PICK/same_log.pkl" 480

# Matched BF16 mb12 step-4000, trained on a54.
run_bf16_s42
if [ -d "$BF16_MB12" ]; then
  run_probe p2_bf16mb12_mixed "$BF16_MB12" "$DATA" 480
  run_probe p2_bf16mb12_same_segment "$BF16_MB12" "$PICK/same_segment.pkl" 480
  run_probe p2_bf16mb12_same_log "$BF16_MB12" "$PICK/same_log.pkl" 480
else
  say "BF16 mb12 checkpoint missing; skipping matched BF16 probes"
fi

# Seed 42 is the priority.  Seeds 43/44 run only if there is still time before
# 07:00; they never sit in front of the s42 results.
if [ "$(date +%s)" -lt "$(date -d '2026-12-03 07:00:00' +%s)" ]; then
  # Auxiliary BF16 mb1 control, after the matched s42 pair is complete.
  if [ -d "$BF16_MB1" ]; then
    run_probe p2_bf16mb1_mixed "$BF16_MB1" "$DATA" 480
    run_probe p2_bf16mb1_same_segment "$BF16_MB1" "$PICK/same_segment.pkl" 480
    run_probe p2_bf16mb1_same_log "$BF16_MB1" "$PICK/same_log.pkl" 480
  fi
  [ -d "$CTS43" ] && run_probe p2_cts43_mixed "$CTS43" "$DATA" 480
  [ -d "$CTS44" ] && run_probe p2_cts44_mixed "$CTS44" "$DATA" 480
  [ -d "$BF16_MB12_43" ] && run_probe p2_bf16mb12_s43_mixed "$BF16_MB12_43" "$DATA" 480
  [ -d "$BF16_MB12_44" ] && run_probe p2_bf16mb12_s44_mixed "$BF16_MB12_44" "$DATA" 480
else
  say "07:00 cutoff reached; skipping seed 43/44 probes"
fi

say "===== A54 PROBE CHAIN COMPLETE ====="
