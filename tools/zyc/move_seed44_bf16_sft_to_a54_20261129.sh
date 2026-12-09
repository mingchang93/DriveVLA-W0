#!/bin/bash
# Move a51's seed-44 BF16 SFT + eval to a54 after the HiF8 eval recovery queue ends.
set -uo pipefail
export TZ=Asia/Shanghai

ROOT=/mnt/sfs_turbo/lmc/DriveVLA-W0
T=$ROOT/tools/zyc
W=/mnt/sfs_turbo/zyc/drivevla-w0-zyc
RUNS=$W/runs
NAVSIM=$W/navsim_workspace
OPS=$W/ops
EVAL=$OPS/eval_concurrent_inference_serial_score.sh
PY=/mnt/sfs_turbo/zyc/miniconda3/envs/navsim/bin/python
CKCHECK=$W/ckcheck.py
WAIT_SESSION=codex-pair-hif8-evals-a54-20261129
LOG=$OPS/move_seed44_bf16_sft_to_a54_20261129.log
LOCK=$OPS/.move_seed44_bf16_sft_to_a54_20261129.lockdir
TAG=bf16pt_bf16sft_disjoint2va_20261129_s44
PT=/mnt/sfs_turbo/lmc/runs/pt_bf16_holdout_20261128_s44
SFT=$RUNS/sft_${TAG}

say() {
  printf '[%s] [a54-seed44-bf16] %s\n' "$(date '+%F %T %Z')" "$*" | tee -a "$LOG"
}

die() {
  say "!! FAILED: $*"
  say "MOVE_S44_BF16_A54_FAILED"
  exit 1
}

occupied() {
  npu-smi info 2>/dev/null |
    awk '/Process id/{f=1;next} f && /^\| [0-9]+ +\| +[0-9]+/{c++} END{print c+0}'
}

wait_free() {
  local i
  for i in $(seq 1 720); do
    [ "$(occupied)" -eq 0 ] && return 0
    sleep 5
  done
  die "NPUs remain occupied"
}

check_ckpt() {
  local dir=$1 label=$2 f
  for f in config.json model.safetensors.index.json tokenizer.json \
           preprocessor_config.json video_preprocessor_config.json; do
    [ -s "$dir/$f" ] || die "$label missing $f"
  done
  "$PY" "$CKCHECK" "$dir" "$label" | tee -a "$LOG"
  [ "${PIPESTATUS[0]}" -eq 0 ] || die "$label checkpoint validation failed"
}

validate_bf16_sft() {
  local ex steps hif8 dts q
  ex=$(grep -aoE 'TRAIN_EXIT=[0-9]+' "$SFT/train.log" 2>/dev/null | tail -1 || true)
  steps=$(tr -d '\r' <"$SFT/train.log" 2>/dev/null | grep -c learning_rate || true)
  hif8=$(grep -am1 'hif8=off' "$SFT/train.log" 2>/dev/null || true)
  dts=$(grep -ac 'HiF8-DTS' "$SFT/train.log" 2>/dev/null || true)
  q=$(grep -aoE '量化 [0-9]+ 个 Linear' "$SFT/train.log" 2>/dev/null | head -1 || true)
  say "SFT: exit=${ex:-missing} steps=$steps hif8_off=${hif8:+yes} dts_lines=$dts quant=${q:-none}"
  [ "$ex" = "TRAIN_EXIT=0" ] || die "SFT failure"
  [ "$steps" = "4000" ] || die "SFT reached $steps, expected 4000"
  [ -n "$hif8" ] || die "SFT log does not confirm hif8=off"
  [ "$dts" -eq 0 ] || die "BF16 SFT contains HiF8-DTS entries"
  [ -z "$q" ] || die "BF16 SFT reports quantized layers"
}

copy_processor_files() {
  local f
  for f in video_preprocessor_config.json chat_template.json configuration.json preprocessor_config.json; do
    if [ ! -s "$SFT/$f" ] && [ -s "$PT/$f" ]; then
      cp "$PT/$f" "$SFT/$f"
      say "copied $f"
    fi
  done
}

score_value() {
  grep -ahoE "Final average score of valid results: [0-9.]+" "$1" 2>/dev/null |
    tail -1 | grep -oE "[0-9.]+$" || true
}

success_count() {
  grep -ahoE "Number of successful scenarios: [0-9]+" "$1" 2>/dev/null |
    tail -1 | grep -oE "[0-9]+$" || true
}

run_eval() {
  local out=/tmp/a54_bf16_seed44_eval.out
  local retry=/tmp/a54_bf16_seed44_eval_retry.out
  local rc pdms succ json_count

  wait_free
  check_ckpt "$SFT" "eval_$TAG"
  say ">>> full eval"
  rc=0
  docker exec zyc-w0 bash "$EVAL" "$SFT" "$TAG" full 8 >"$out" 2>&1 || rc=$?
  json_count=$(find "$NAVSIM/eval_${TAG}_full/json_output" -maxdepth 1 -type f 2>/dev/null | wc -l)
  pdms=$(score_value "$out")
  succ=$(success_count "$out")
  if [ "$json_count" -eq 0 ]; then
    tail -80 "$out" 2>/dev/null | tee -a "$LOG"
    die "inference produced no JSON output (exit=$rc)"
  fi
  if [ -z "$pdms" ] || [ "$succ" != "12146" ]; then
    say "scoring incomplete; retry with 64 workers"
    docker exec zyc-w0 env SCORE_ONLY=1 SCORE_THREADS=64 \
      bash "$EVAL" "$SFT" "$TAG" full 8 >"$retry" 2>&1
    pdms=$(score_value "$retry")
    succ=$(success_count "$retry")
  fi
  [ "$succ" = "12146" ] || die "scored ${succ:-no} scenarios"
  [ -n "$pdms" ] || die "produced no PDMS"
  say "<<< eval OK successful=12146 PDMS=$pdms"
  wait_free
}

say "waiting for $WAIT_SESSION to finish"
while tmux has-session -t "$WAIT_SESSION" 2>/dev/null; do
  dead=$(tmux display-message -p -t "$WAIT_SESSION" '#{pane_dead}' 2>/dev/null || echo 1)
  [ "$dead" = "1" ] && break
  sleep 30
done

say "a54 HiF8 eval recovery terminated; taking over a54"
if [ -e "$SFT/.moved-to-a54" ]; then
  rm -f "$SFT/.moved-to-a54"
  rmdir "$SFT" || die "unable to clear moved marker directory"
fi
[ ! -e "$SFT" ] || die "seed-44 SFT directory already exists"
check_ckpt "$PT" "BF16 source seed44"

mkdir "$LOCK" 2>/dev/null || die "move lock exists: $LOCK"
trap 'rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null' EXIT
printf 'host=%s pid=%s started=%s\n' "$(hostname -s)" "$$" "$(date '+%F %T %Z')" >"$LOCK/owner"

wait_free
say ">>> BF16 SFT seed=44"
docker exec zyc-w0 env \
  MODEL="$PT" \
  STEPS=4000 BS=6 GA=1 GC=False NPROC=8 LOGSTEP=1 SEED=44 \
  DATALOADER_PIN_MEMORY=False \
  HIF8= HIF8_IGNORE=lm_head,o_proj HIF8_INTERVAL=10 \
  DS=scripts/sft/zero2.json \
  OUT="$SFT" PORT=25854 HCCL_RANGE=28800-28899 \
  bash "$T/run_sft_navsim.sh" > /tmp/a54_bf16_seed44_sft.out 2>&1

validate_bf16_sft
copy_processor_files
check_ckpt "$SFT" "BF16_SFT_$TAG"
run_eval
say "MOVE_S44_BF16_A54_DONE"
