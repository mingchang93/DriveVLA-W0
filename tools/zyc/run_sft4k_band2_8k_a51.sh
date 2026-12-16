#!/bin/bash
# NAVSIM SFT (4,000 steps) + full navtest (12,146 scenes) from the band-2 43/43
# 8k checkpoints, run sequentially on a51 starting at 2026-12-15 22:00:00 CST.
#
# Arms and 8k pretrain roots (under /mnt/sfs_turbo/lmc/runs):
#   bf16   -> band_20261213/pt_bf16_mb12_band2_s43_o43        (BF16 SFT, run 1)
#   cts168 -> precision_20261214/pt_cts168_mb12_band2_s43_o43 (CTS-168 SFT, run 2)
# cts196 is deferred so these two complete inside the limited node window.
#
# SFT recipe matches the 2026-12-11 batch: 4,000 steps, bs 6 x 8 = 48, ga 1,
# lr 1e-5, warmup 200, cosine, wd 0.001, GC=False, zero2, SEED=43, LOGSTEP=1.
set -uo pipefail
export TZ=Asia/Shanghai

NODE=a51
ARMS="bf16 cts168"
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
LOG=$OPS/sft_b2_8k_a51.log
GUARD_LOG=$OPS/sft_b2_8k_a51.guard.log
GATE="2026-12-15 22:00:00"
PORT=26351
HCCL=29500-29599
TAG_PREFIX=sft_b2_8k
SEED=43
STAGE=startup

mkdir -p "$OPS"

say() { printf '[%s] [%s] %s\n' "$(date '+%F %T %Z')" "$NODE" "$*" | tee -a "$LOG"; }
die() {
  say "!! FAILED: $*"
  printf 'node=%s stage=%s time=%s\n%s\n' "$NODE" "${STAGE:-startup}" \
    "$(date '+%F %T %Z')" "$*" > "$OPS/${TAG_PREFIX}_a51_NEEDS_ATTENTION"
  say "STATUS=${TAG_PREFIX}_a51_FAILED"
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

pretrain_for() {
  case "$1" in
    bf16)   echo band_20261213/pt_bf16_mb12_band2_s43_o43 ;;
    cts168) echo precision_20261214/pt_cts168_mb12_band2_s43_o43 ;;
    cts196) echo band_20261213/pt_cts196_mb12_band2_s43_o43 ;;
    *) echo "" ;;
  esac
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

run_one() {
  local arm=$1 pt=$2 port=$3 hccl=$4
  local out=$RUNS/${TAG_PREFIX}_$arm log=$OPS/${NODE}_${TAG_PREFIX}_${arm}.out rc
  STAGE="sft-$arm"
  if [ -s "$out/model.safetensors.index.json" ] && grep -qa 'TRAIN_EXIT=0' "$out/train.log" 2>/dev/null; then
    say "$arm: SFT already complete, skipping"
    return 0
  fi
  if [ -e "$out" ]; then
    mv "$out" "$out.attempt-$(date +%Y%m%d_%H%M%S)"
    say "$arm: archived incomplete output"
  fi
  case "$arm" in
    bf16)   HIF8=;    HIF8_IGNORE=lm_head,o_proj; HIF8_INTERVAL=10 ;;
    cts168) HIF8=cts; HIF8_IGNORE=lm_head,o_proj; HIF8_INTERVAL=10 ;;
    cts196) HIF8=cts; HIF8_IGNORE=lm_head;         HIF8_INTERVAL=200 ;;
  esac
  say ">>> SFT $arm from $pt (hif8=${HIF8:-off} ignore=$HIF8_IGNORE interval=$HIF8_INTERVAL seed=$SEED port=$port)"
  docker exec zyc-w0 env SFT4K_JOB=1 \
    MODEL="$PRET/$pt" \
    STEPS=4000 BS=6 GA=1 GC=False NPROC=8 LOGSTEP=1 SEED="$SEED" \
    DATALOADER_PIN_MEMORY=False \
    HIF8="$HIF8" HIF8_IGNORE="$HIF8_IGNORE" HIF8_INTERVAL="$HIF8_INTERVAL" \
    DS=scripts/sft/zero2.json \
    OUT="$out" PORT="$port" HCCL_RANGE="$hccl" \
    bash "$T/run_sft_navsim.sh" > "$log" 2>&1
  rc=$?
  say "<<< SFT $arm docker rc=$rc"
  return 0
}

validate_arm() {
  local arm=$1 dir=$2 ex steps q
  STAGE="validate-$arm"
  [ -s "$dir/train.log" ] || die "$arm has no train.log"
  ex=$(grep -aoE 'TRAIN_EXIT=[0-9]+' "$dir/train.log" | tail -1)
  steps=$(tr -d '\r' < "$dir/train.log" | grep -c learning_rate)
  q=$(grep -aoE '量化 [0-9]+ 个 Linear' "$dir/train.log" | head -1)
  say "SFT $arm: exit=${ex:-missing} steps=$steps quant=${q:-none}"
  [ "$ex" = "TRAIN_EXIT=0" ] || die "$arm exit ${ex:-missing}"
  [ "$steps" = "4000" ] || die "$arm logged $steps steps, expected 4000"
  case "$arm" in
    bf16)   [ -z "$q" ] || die "$arm unexpectedly quantised: $q" ;;
    cts168) [ "$q" = "量化 168 个 Linear" ] || die "$arm quant ${q:-none}, expected 168" ;;
    cts196) [ "$q" = "量化 196 个 Linear" ] || die "$arm quant ${q:-none}, expected 196" ;;
  esac
  copy_processor_files "$PRET/$(pretrain_for "$arm")" "$dir"
  check_ckpt "$dir" "SFT_${TAG_PREFIX}_$arm" || die "SFT $arm checkpoint validation failed"
}

run_eval() {
  local arm=$1 dir=$2 tag=${TAG_PREFIX}_$arm
  local out=$OPS/${NODE}_${tag}_eval.out retry=$OPS/${NODE}_${tag}_eval_retry.out
  local rc pdms succ jsons
  STAGE="eval-$arm"
  if [ -s "$OPS/${TAG_PREFIX}_${arm}.pdms" ]; then
    say "$arm: PDMS already recorded ($(cat "$OPS/${TAG_PREFIX}_${arm}.pdms")), skipping eval"
    return 0
  fi
  wait_free || die "$arm NPUs not free before eval: $(npu_pids | tr '\n' ' ')"
  say ">>> full eval $tag"
  docker exec zyc-w0 bash "$EVAL" "$dir" "$tag" full 8 > "$out" 2>&1
  rc=$?
  jsons=$(find "$NAVSIM/eval_${tag}_full/json_output" -maxdepth 1 -type f 2>/dev/null | wc -l)
  pdms=$(grep -ahoE "Final average score of valid results: [0-9.]+" "$out" | tail -1 | grep -oE "[0-9.]+$")
  succ=$(grep -ahoE "Number of successful scenarios: [0-9]+" "$out" | tail -1 | grep -oE "[0-9]+$")
  say "eval $tag rc=$rc json=$jsons succ=${succ:-none} pdms=${pdms:-none}"
  if [ -z "$pdms" ] || [ "${succ:-0}" != "12146" ]; then
    say "scoring incomplete; retrying score-only with 64 workers"
    docker exec zyc-w0 env SFT4K_JOB=1 SCORE_ONLY=1 SCORE_THREADS=64 bash "$EVAL" "$dir" "$tag" full 8 > "$retry" 2>&1
    pdms=$(grep -ahoE "Final average score of valid results: [0-9.]+" "$retry" | tail -1 | grep -oE "[0-9.]+$")
    succ=$(grep -ahoE "Number of successful scenarios: [0-9]+" "$retry" | tail -1 | grep -oE "[0-9]+$")
    say "eval retry $tag succ=${succ:-none} pdms=${pdms:-none}"
  fi
  [ "${succ:-0}" = "12146" ] || die "$arm eval scored ${succ:-none} scenarios"
  [ -n "$pdms" ] || die "$arm eval produced no PDMS"
  printf '%s\n' "$pdms" > "$OPS/${TAG_PREFIX}_${arm}.pdms"
  say "<<< eval OK $tag PDMS=$pdms"
}

say "===== armed: SFT 4k + full navtest from band-2 43/43 8k checkpoints (a51) ====="
say "arms=[$ARMS] gate=$GATE port=$PORT hccl=$HCCL sft_seed=$SEED"
STAGE=preflight
for arm in $ARMS; do
  pt=$(pretrain_for "$arm")
  [ -d "$PRET/$pt" ] || die "missing init $PRET/$pt"
  check_ckpt "$PRET/$pt" "init_8k_$arm" || die "init validation failed for $arm"
done
say "init checks OK"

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

if [ ! -e "$OPS/smoke_ok_${TAG_PREFIX}_a51" ]; then
  STAGE=smoke
  say ">>> smoke: 20-step load test from BF16 8k init"
  docker exec zyc-w0 env SFT4K_JOB=1 \
    MODEL="$PRET/$(pretrain_for bf16)" \
    STEPS=20 BS=6 GA=1 GC=False NPROC=8 LOGSTEP=1 SEED="$SEED" \
    DATALOADER_PIN_MEMORY=False \
    HIF8= HIF8_IGNORE=lm_head,o_proj HIF8_INTERVAL=10 \
    DS=scripts/sft/zero2.json \
    OUT="$OPS/smoke_${TAG_PREFIX}_a51" PORT="$PORT" HCCL_RANGE="$HCCL" \
    bash "$T/run_sft_navsim.sh" > "$OPS/${NODE}_${TAG_PREFIX}_smoke.out" 2>&1
  grep -qa 'TRAIN_EXIT=0' "$OPS/smoke_${TAG_PREFIX}_a51/train.log" 2>/dev/null || die "smoke failed; see $OPS/${NODE}_${TAG_PREFIX}_smoke.out"
  say "smoke OK"
  touch "$OPS/smoke_ok_${TAG_PREFIX}_a51"
  rm -rf "$OPS/smoke_${TAG_PREFIX}_a51"
fi

for arm in $ARMS; do
  run_one "$arm" "$(pretrain_for "$arm")" "$PORT" "$HCCL"
  validate_arm "$arm" "$RUNS/${TAG_PREFIX}_$arm"
  run_eval "$arm" "$RUNS/${TAG_PREFIX}_$arm"
  touch "$OPS/${TAG_PREFIX}_${arm}.done"
done

touch "$OPS/${TAG_PREFIX}_a51_DONE"
say "STATUS=${TAG_PREFIX}_a51_DONE"
