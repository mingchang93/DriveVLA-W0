#!/bin/bash
# NAVSIM SFT (4,000 steps) + full navtest (12,146 scenes) for one arm from its
# band-2 43/43 8k checkpoint, on a52 or a53, starting at 2026-12-16 02:00:00 CST.
#
# Usage: run_sft4k_band2_8k_node.sh <a52|a53> <bf16|cts168|cts196>
#   bf16   -> band_20261213/pt_bf16_mb12_band2_s43_o43        (8k export; bf16 SFT)
#   cts168 -> precision_20261214/pt_cts168_mb12_band2_s43_o43 (8k export; CTS-168 SFT)
#   cts196 -> band_20261213/pt_cts196_mb12_band2_s43_o43      (8k export; CTS-196 SFT)
#
# SFT recipe matches the 2026-12-11 batch: 4,000 steps, bs 6 x 8 = 48, ga 1,
# lr 1e-5, warmup 200, cosine, wd 0.001, GC=False, zero2, SEED=43, LOGSTEP=1.
set -uo pipefail
export TZ=Asia/Shanghai

NODE=${1:?usage: run_sft4k_band2_8k_node.sh <a52|a53> <bf16|cts168|cts196>}
ARM=${2:?usage: run_sft4k_band2_8k_node.sh <a52|a53> <bf16|cts168|cts196>}

case "$NODE" in
  a52) PORT=26352; HCCL=29510-29519 ;;
  a53) PORT=26353; HCCL=29520-29529 ;;
  *) echo "unsupported node: $NODE" >&2; exit 2 ;;
esac

case "$ARM" in
  bf16)
    PT_REL=band_20261213/pt_bf16_mb12_band2_s43_o43
    HIF8=; HIF8_IGNORE=lm_head,o_proj; HIF8_INTERVAL=10
    ;;
  cts168)
    PT_REL=precision_20261214/pt_cts168_mb12_band2_s43_o43
    HIF8=cts; HIF8_IGNORE=lm_head,o_proj; HIF8_INTERVAL=10
    ;;
  cts196)
    PT_REL=band_20261213/pt_cts196_mb12_band2_s43_o43
    HIF8=cts; HIF8_IGNORE=lm_head; HIF8_INTERVAL=200
    ;;
  *) echo "unsupported arm: $ARM" >&2; exit 2 ;;
esac

ROOT=/mnt/sfs_turbo/lmc/DriveVLA-W0
T=$ROOT/tools/zyc
W=/mnt/sfs_turbo/zyc/drivevla-w0-zyc
RUNS=$W/runs
NAVSIM=$W/navsim_workspace
OPS=/mnt/sfs_turbo/lmc/ops_sft8k_20261211
PRET=/mnt/sfs_turbo/lmc/runs
EVAL=$T/eval_concurrent_inference_serial_score.sh
PY=/mnt/sfs_turbo/zyc/miniconda3/envs/navsim/bin/python
CKCHECK=$W/ckcheck.py
TAG_PREFIX=sft_b2_8k
TAG=${TAG_PREFIX}_${ARM}
OUT=$RUNS/$TAG
LOG=$OPS/${TAG_PREFIX}_${NODE}.log
GUARD_LOG=$OPS/${TAG_PREFIX}_${NODE}.guard.log
PDMS_MARK=$OPS/${TAG}.pdms
NEEDS_MARK=$OPS/${TAG_PREFIX}_${NODE}_NEEDS_ATTENTION
SMOKE_MARK=$OPS/smoke_ok_${TAG_PREFIX}_${NODE}
GATE="2026-12-16 02:00:00"
SEED=43
STAGE=startup

mkdir -p "$OPS"

say() { printf '[%s] [%s/%s] %s\n' "$(date '+%F %T %Z')" "$NODE" "$ARM" "$*" | tee -a "$LOG"; }
die() {
  say "!! FAILED: $*"
  printf 'node=%s arm=%s stage=%s time=%s\n%s\n' "$NODE" "$ARM" "${STAGE:-startup}" \
    "$(date '+%F %T %Z')" "$*" > "$NEEDS_MARK"
  say "STATUS=${TAG_PREFIX}_${NODE}_FAILED"
  exit 1
}

npu_pids() {
  local i
  for i in 0 1 2 3 4 5 6 7; do
    npu-smi info -t proc-mem -i "$i" 2>/dev/null | grep -oE 'Process id:[0-9]+' | cut -d: -f2
  done | sort -n -u
}
occupied() {
  npu-smi info 2>/dev/null |
    awk '/Process id/{f=1;next} f && /^\| [0-9]+ +\| +[0-9]+ +\|/{c++} END{print c+0}'
}
guard() {
  local pid args cg
  while :; do
    for pid in $(npu_pids); do
      args=$(ps -o args= -p "$pid" 2>/dev/null) || continue
      [ -n "$args" ] || continue
      case "$args" in *sft_b2_8k*) continue ;; esac
      if tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -qx 'SFT4K_JOB=1'; then continue; fi
      cg=$(cat "/proc/$pid/cgroup" 2>/dev/null || true)
      if [ -n "$CID" ]; then case "$cg" in *"$CID"*) continue ;; esac; fi
      printf '[%s] [guard] TERM foreign npu pid=%s %s\n' "$(date '+%F %T')" "$pid" "$args" >> "$GUARD_LOG"
      kill -TERM "$pid" 2>/dev/null || true
    done
    sleep 20
    for pid in $(npu_pids); do
      args=$(ps -o args= -p "$pid" 2>/dev/null) || continue
      [ -n "$args" ] || continue
      case "$args" in *sft_b2_8k*) continue ;; esac
      if tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -qx 'SFT4K_JOB=1'; then continue; fi
      cg=$(cat "/proc/$pid/cgroup" 2>/dev/null || true)
      if [ -n "$CID" ]; then case "$cg" in *"$CID"*) continue ;; esac; fi
      if kill -0 "$pid" 2>/dev/null; then
        printf '[%s] [guard] KILL foreign npu pid=%s %s\n' "$(date '+%F %T')" "$pid" "$args" >> "$GUARD_LOG"
        kill -KILL "$pid" 2>/dev/null || true
      fi
    done
    sleep 20
  done
}

wait_gate() {
  STAGE=gate
  local target now left
  target=$(date -d "$GATE" +%s) || die "cannot parse gate time"
  say "waiting for gate $GATE"
  while :; do
    now=$(date +%s)
    [ "$now" -ge "$target" ] && break
    left=$((target - now))
    say "gate in ${left}s"
    if [ "$left" -gt 1800 ]; then sleep 1800; else sleep "$left"; fi
  done
  say "gate reached"
}

wait_free() {
  local i
  for i in $(seq 1 24); do
    [ "$(occupied)" -eq 0 ] && return 0
    sleep 5
  done
  return 1
}

check_ckpt() {
  local dir=$1 label=$2 f
  for f in config.json model.safetensors.index.json tokenizer.json \
           preprocessor_config.json video_preprocessor_config.json; do
    [ -s "$dir/$f" ] || die "$label missing $f"
  done
  "$PY" "$CKCHECK" "$dir" "$label" | tee -a "$LOG"
  return "${PIPESTATUS[0]}"
}

copy_processor_files() {
  local src=$1 dst=$2 f
  for f in video_preprocessor_config.json chat_template.json configuration.json preprocessor_config.json; do
    if [ ! -s "$dst/$f" ] && [ -s "$src/$f" ]; then
      cp "$src/$f" "$dst/$f"
      say "copied $f from $(basename "$src")"
    fi
  done
}

say "===== armed: single-arm SFT 4k + full navtest (8k init) on $NODE ====="
say "arm=$ARM init=$PT_REL hif8=${HIF8:-off} ignore=$HIF8_IGNORE gate=$GATE port=$PORT hccl=$HCCL sft_seed=$SEED"
STAGE=preflight
[ -d "$PRET/$PT_REL" ] || die "missing init $PRET/$PT_REL"
check_ckpt "$PRET/$PT_REL" "init_8k_${ARM}" || die "init validation failed"
say "init check OK"

wait_gate
STAGE=reclaim
CID=$(docker inspect -f '{{.Id}}' zyc-w0 2>/dev/null || true)
[ -n "$CID" ] || say "no zyc-w0 container here; guard uses env/cmdline match"
say "starting NPU guard (preserves zyc-w0 cgroup + SFT4K_JOB env)"
guard &
GUARD_PID=$!
trap 'kill -TERM "$GUARD_PID" 2>/dev/null' EXIT
sleep 45
for i in $(seq 1 60); do
  [ "$(occupied)" -eq 0 ] && break
  say "waiting for free NPUs holders=[$(npu_pids | tr '\n' ' ')]"
  sleep 10
done
[ "$(occupied)" -eq 0 ] || die "NPUs still occupied: $(npu_pids | tr '\n' ' ')"
say "8 NPUs free"

if [ ! -e "$SMOKE_MARK" ]; then
  STAGE=smoke
  say ">>> smoke: 20-step load test from $PT_REL"
  docker exec zyc-w0 env SFT4K_JOB=1 \
    MODEL="$PRET/$PT_REL" \
    STEPS=20 BS=6 GA=1 GC=False NPROC=8 LOGSTEP=1 SEED="$SEED" \
    DATALOADER_PIN_MEMORY=False \
    HIF8="$HIF8" HIF8_IGNORE="$HIF8_IGNORE" HIF8_INTERVAL="$HIF8_INTERVAL" \
    DS=scripts/sft/zero2.json \
    OUT="$OPS/smoke_${TAG_PREFIX}_${NODE}" PORT="$PORT" HCCL_RANGE="$HCCL" \
    bash "$T/run_sft_navsim.sh" > "$OPS/${NODE}_${TAG_PREFIX}_smoke.out" 2>&1
  grep -qa 'TRAIN_EXIT=0' "$OPS/smoke_${TAG_PREFIX}_${NODE}/train.log" 2>/dev/null || die "smoke failed; see $OPS/${NODE}_${TAG_PREFIX}_smoke.out"
  say "smoke OK"
  touch "$SMOKE_MARK"
  rm -rf "$OPS/smoke_${TAG_PREFIX}_${NODE}"
fi

if [ -s "$OUT/model.safetensors.index.json" ] && grep -qa 'TRAIN_EXIT=0' "$OUT/train.log" 2>/dev/null; then
  say "SFT already complete, skipping train"
else
  STAGE=sft
  if [ -e "$OUT" ]; then
    mv "$OUT" "$OUT.attempt-$(date +%Y%m%d_%H%M%S)"
    say "archived incomplete output"
  fi
  say ">>> SFT $TAG from $PT_REL"
  docker exec zyc-w0 env SFT4K_JOB=1 \
    MODEL="$PRET/$PT_REL" \
    STEPS=4000 BS=6 GA=1 GC=False NPROC=8 LOGSTEP=1 SEED="$SEED" \
    DATALOADER_PIN_MEMORY=False \
    HIF8="$HIF8" HIF8_IGNORE="$HIF8_IGNORE" HIF8_INTERVAL="$HIF8_INTERVAL" \
    DS=scripts/sft/zero2.json \
    OUT="$OUT" PORT="$PORT" HCCL_RANGE="$HCCL" \
    bash "$T/run_sft_navsim.sh" > "$OPS/${NODE}_${TAG}.out" 2>&1
  say "<<< SFT docker rc=$?"
fi

STAGE=validate
[ -s "$OUT/train.log" ] || die "missing $OUT/train.log"
ex=$(grep -aoE 'TRAIN_EXIT=[0-9]+' "$OUT/train.log" | tail -1)
steps=$(tr -d '\r' < "$OUT/train.log" | grep -c learning_rate)
q=$(grep -aoE '量化 [0-9]+ 个 Linear' "$OUT/train.log" | head -1)
say "SFT: exit=${ex:-missing} steps=$steps quant=${q:-none}"
[ "$ex" = "TRAIN_EXIT=0" ] || die "SFT exit ${ex:-missing}"
[ "$steps" = "4000" ] || die "SFT logged $steps steps, expected 4000"
case "$ARM" in
  bf16)   [ -z "$q" ] || die "bf16 unexpectedly quantised: $q" ;;
  cts168) [ "$q" = "量化 168 个 Linear" ] || die "cts168 quant ${q:-none}, expected 168" ;;
  cts196) [ "$q" = "量化 196 个 Linear" ] || die "cts196 quant ${q:-none}, expected 196" ;;
esac
copy_processor_files "$PRET/$PT_REL" "$OUT"
check_ckpt "$OUT" "SFT_${TAG}" || die "SFT checkpoint validation failed"

STAGE=eval
if [ -s "$PDMS_MARK" ]; then
  say "PDMS already recorded ($(cat "$PDMS_MARK")), skipping eval"
else
  wait_free || die "NPUs not free before eval: $(npu_pids | tr '\n' ' ')"
  say ">>> full eval $TAG"
  eval_out=$OPS/${NODE}_${TAG}_eval.out
  retry_out=$OPS/${NODE}_${TAG}_eval_retry.out
  docker exec zyc-w0 bash "$EVAL" "$OUT" "$TAG" full 8 > "$eval_out" 2>&1
  rc=$?
  jsons=$(find "$NAVSIM/eval_${TAG}_full/json_output" -maxdepth 1 -type f 2>/dev/null | wc -l)
  pdms=$(grep -ahoE "Final average score of valid results: [0-9.]+" "$eval_out" | tail -1 | grep -oE "[0-9.]+$")
  succ=$(grep -ahoE "Number of successful scenarios: [0-9]+" "$eval_out" | tail -1 | grep -oE "[0-9]+$")
  say "eval $TAG rc=$rc json=$jsons succ=${succ:-none} pdms=${pdms:-none}"
  if [ -z "$pdms" ] || [ "${succ:-0}" != "12146" ]; then
    say "scoring incomplete; retrying score-only with 64 workers"
    docker exec zyc-w0 env SFT4K_JOB=1 SCORE_ONLY=1 SCORE_THREADS=64 bash "$EVAL" "$OUT" "$TAG" full 8 > "$retry_out" 2>&1
    pdms=$(grep -ahoE "Final average score of valid results: [0-9.]+" "$retry_out" | tail -1 | grep -oE "[0-9.]+$")
    succ=$(grep -ahoE "Number of successful scenarios: [0-9]+" "$retry_out" | tail -1 | grep -oE "[0-9]+$")
    say "eval retry $TAG succ=${succ:-none} pdms=${pdms:-none}"
  fi
  [ "${succ:-0}" = "12146" ] || die "eval scored ${succ:-none} scenarios"
  [ -n "$pdms" ] || die "eval produced no PDMS"
  printf '%s\n' "$pdms" > "$PDMS_MARK"
  say "<<< eval OK $TAG PDMS=$pdms"
fi

touch "$OPS/${TAG}.done"
say "STATUS=${TAG_PREFIX}_${NODE}_DONE"
