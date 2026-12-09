#!/usr/bin/env bash
# Run one 2026-11-29 HiF8 DTS-196 interval-200 disjoint-2VA seed arm.
#
# Usage: run_hif8_196_i200_disjoint2va_20261129.sh <seed> <a52|a53|a54>
#
# At 17:00 CST the selected node terminates NPU-holder PIDs only. Containers
# are never stopped or restarted. The chain then runs:
#   nuPlan pretrain 8,000 -> NAVSIM SFT 4,000 -> full navtest evaluation.
set -uo pipefail
export TZ=Asia/Shanghai

SEED=${1:?seed is required}
NODE=${2:?node is required}
DATE_TAG=20261129
TARGET_AT=${TARGET_AT:-2026-11-29 17:00:00}
DATA_SEED=42

ROOT=/mnt/sfs_turbo/lmc/DriveVLA-W0
T=$ROOT/tools/zyc
W=/mnt/sfs_turbo/zyc/drivevla-w0-zyc
RUNS=$W/runs
NAVSIM=$W/navsim_workspace
OPS=$W/ops
EVAL=$OPS/eval_concurrent_inference_serial_score.sh
PY=/mnt/sfs_turbo/zyc/miniconda3/envs/navsim/bin/python
CKCHECK=$W/ckcheck.py
TAG=dts196_i200_disjoint2va_${DATE_TAG}_s${SEED}
PT=$RUNS/pt_$TAG
SFT=$RUNS/sft_$TAG
EVAL_DIR=$NAVSIM/eval_${TAG}_full
LOG=$OPS/run_${TAG}_${NODE}.log
LOCK=$OPS/.run_${TAG}_${NODE}.lockdir
ATTENTION=$OPS/${TAG}_${NODE}_NEEDS_ATTENTION

case "$NODE" in
  a52) expected_host=liteserver-a5-00002; port_pt=26842; port_sft=26942; eval_port=29742; hccl_pt=29000-29099; hccl_sft=29100-29199 ;;
  a53) expected_host=liteserver-a5-00003; port_pt=26843; port_sft=26943; eval_port=29743; hccl_pt=29200-29299; hccl_sft=29300-29399 ;;
  a54) expected_host=liteserver-a5-00004; port_pt=26844; port_sft=26944; eval_port=29744; hccl_pt=29400-29499; hccl_sft=29500-29599 ;;
  *) echo "unsupported node: $NODE" >&2; exit 2 ;;
esac

mkdir -p "$OPS" "$RUNS" "$NAVSIM"

say() {
  printf '[%s] [%s] [%s] %s\n' "$(date '+%F %T %Z')" "$NODE" "$SEED" "$*" | tee -a "$LOG"
}

die() {
  say "!! FAILED: $*"
  printf 'node=%s seed=%s stage=%s time=%s\n%s\n' \
    "$NODE" "$SEED" "${CURRENT_STAGE:-startup}" "$(date '+%F %T %Z')" "$*" >"$ATTENTION"
  say "STATUS=${TAG}_${NODE}_FAILED"
  exit 1
}

CURRENT_STAGE=startup

npu_pids() {
  npu-smi info 2>/dev/null |
    awk '/Process id/{f=1;next} f && /^\| [0-9]+ +\| +[0-9]+ +\|/ {print $4}' |
    grep -E '^[0-9]+$' |
    sort -n -u
}

occupied() {
  npu-smi info 2>/dev/null |
    awk '/Process id/{f=1;next} f && /^\| [0-9]+ +\| +[0-9]+ +\| {c++} END{print c+0}'
}

ensure_target_time() {
  local target_epoch now remaining
  target_epoch=$(date -d "$TARGET_AT" +%s) || die "invalid TARGET_AT=$TARGET_AT"
  say "armed for $(date -d "@$target_epoch" '+%F %T %Z')"
  while :; do
    now=$(date +%s)
    [ "$now" -ge "$target_epoch" ] && break
    remaining=$((target_epoch - now))
    if [ "$remaining" -gt 60 ]; then
      sleep 60
    else
      sleep "$remaining"
    fi
  done
  say "target reached; starting NPU-holder cleanup"
}

kill_npu_holders() {
  local round pids_raw remaining i pid
  local -a pids=()

  CURRENT_STAGE=cleanup
  for round in $(seq 1 12); do
    pids_raw=$(npu_pids)
    if [ -z "$pids_raw" ]; then
      say "NPUs are free; no holder PIDs remain"
      return 0
    fi

    mapfile -t pids <<<"$pids_raw"
    say "cleanup round=$round TERM NPU-holder PIDs: ${pids[*]}"
    ps -o pid,ppid,user,etime,args -p "$(IFS=,; echo "${pids[*]}")" |
      tee -a "$LOG" || true
    kill -TERM "${pids[@]}" 2>/dev/null || true
    sleep 5

    mapfile -t remaining < <(npu_pids)
    if [ "${#remaining[@]}" -gt 0 ]; then
      say "cleanup round=$round KILL surviving NPU-holder PIDs: ${remaining[*]}"
      kill -KILL "${remaining[@]}" 2>/dev/null || true
    fi

    for i in $(seq 1 20); do
      [ "$(occupied)" -eq 0 ] && {
        say "NPUs cleared after cleanup round=$round"
        return 0
      }
      sleep 2
    done
  done

  die "NPU holders survived targeted TERM/KILL cleanup: $(npu_pids | tr '\n' ' ')"
}

check_file() {
  [ -s "$1" ] || die "missing file: $1"
}

check_dir() {
  [ -d "$1" ] || die "missing directory: $1"
}

check_ckpt() {
  local dir=$1 label=$2 f
  for f in config.json model.safetensors.index.json tokenizer.json \
           preprocessor_config.json video_preprocessor_config.json; do
    check_file "$dir/$f"
  done
  "$PY" "$CKCHECK" "$dir" "$label" | tee -a "$LOG"
  [ "${PIPESTATUS[0]}" -eq 0 ] || die "$label checkpoint validation failed: $dir"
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

validate_training() {
  local dir=$1 phase=$2 expected_steps=$3 expected_refreshes=$4
  local ex steps q interval clock refreshes

  ex=$(grep -aoE 'TRAIN_EXIT=[0-9]+' "$dir/train.log" 2>/dev/null | tail -1 || true)
  steps=$(tr -d '\r' <"$dir/train.log" 2>/dev/null | grep -c learning_rate || true)
  q=$(grep -aoE '量化 196 个 Linear（未量化 301 个）' "$dir/train.log" 2>/dev/null | head -1 || true)
  interval=$(grep -aoE "'interval': 200" "$dir/train.log" 2>/dev/null | head -1 || true)
  clock=$(grep -aoE "'clock_src': 'trainer'" "$dir/train.log" 2>/dev/null | head -1 || true)
  refreshes=$(grep -ac "points sampled" "$dir/train.log" 2>/dev/null || true)

  say "$phase exit=${ex:-missing} steps=$steps refreshes=$refreshes quant=${q:-missing} clock=${clock:-missing}"
  [ "$ex" = "TRAIN_EXIT=0" ] || die "$phase training failed: $dir/train.log"
  [ "$steps" = "$expected_steps" ] || die "$phase reached $steps steps, expected $expected_steps"
  [ -n "$q" ] || die "$phase did not quantize exactly 196 Linear layers"
  [ -n "$interval" ] || die "$phase did not record DTS interval 200"
  [ -n "$clock" ] || die "$phase did not use the trainer DTS clock"
  [ "$refreshes" -ge "$expected_refreshes" ] ||
    die "$phase recorded $refreshes DTS refreshes, expected at least $expected_refreshes"
}

validate_pretrain_sampling() {
  grep -q "nuplan_pair_sampling=True" "$PT/train.log" ||
    die "pretrain did not enable nuplan_pair_sampling"
  grep -q "mode=disjoint_2va" "$PT/train.log" ||
    die "pretrain did not use mode=disjoint_2va"
  grep -q "data_seed=$DATA_SEED model_seed=$SEED samples=768000" "$PT/train.log" ||
    die "pretrain data/model seed or sample budget mismatch"
  grep -q "hif8=dts ignore=lm_head interval=200 seed=$SEED" "$PT/train.log" ||
    die "pretrain HiF8 recipe header mismatch"
  say "pretrain sampling/config validated: data_seed=$DATA_SEED model_seed=$SEED disjoint_2va DTS-196 i200"
}

score_value() {
  grep -ahoE 'Final average score of valid results: [0-9.]+' "$1" 2>/dev/null |
    tail -1 | grep -oE '[0-9.]+$' || true
}

success_count() {
  grep -ahoE 'Number of successful scenarios: [0-9]+' "$1" 2>/dev/null |
    tail -1 | grep -oE '[0-9]+$' || true
}

run_full_eval() {
  local out=/tmp/eval_${TAG}_${NODE}.out
  local retry=/tmp/eval_retry_${TAG}_${NODE}.out
  local rc=0 pdms succ json_count

  CURRENT_STAGE=eval
  [ ! -e "$EVAL_DIR" ] || die "eval directory already exists: $EVAL_DIR"
  check_ckpt "$SFT" "eval_$TAG"
  say ">>> full navtest eval (12,146 scenes)"
  docker exec zyc-w0 env EVAL_PORT="$eval_port" \
    bash "$EVAL" "$SFT" "$TAG" full 8 >"$out" 2>&1 || rc=$?

  json_count=$(find "$EVAL_DIR/json_output" -maxdepth 1 -type f 2>/dev/null | wc -l)
  pdms=$(score_value "$out")
  succ=$(success_count "$out")
  if [ "$json_count" -eq 0 ]; then
    tail -80 "$out" 2>/dev/null | sed 's/^/      /' | tee -a "$LOG"
    die "inference produced no JSON output (exit=$rc)"
  fi
  if [ -z "$pdms" ] || [ "$succ" != "12146" ]; then
    say "first scoring pass incomplete (successful=${succ:-missing}); retrying score-only with 64 workers"
    docker exec zyc-w0 env SCORE_ONLY=1 SCORE_THREADS=64 EVAL_PORT="$eval_port" \
      bash "$EVAL" "$SFT" "$TAG" full 8 >"$retry" 2>&1
    pdms=$(score_value "$retry")
    succ=$(success_count "$retry")
  fi

  [ "$succ" = "12146" ] || die "full eval scored ${succ:-no} successful scenarios"
  [ -n "$pdms" ] || die "full eval produced no PDMS"
  say "<<< eval OK successful=12146 PDMS=$pdms"
}

preflight() {
  local current_host root_commit
  CURRENT_STAGE=preflight
  current_host=$(hostname -s)
  [ "$current_host" = "$expected_host" ] ||
    die "node mismatch: expected $expected_host for $NODE, got $current_host"
  docker ps --format '{{.Names}}' | grep -qx zyc-w0 ||
    die "container zyc-w0 is not running; containers must not be created or restarted"

  for f in "$T/run_stage1_pretrain_seed.sh" "$T/run_sft_navsim.sh" \
           "$EVAL" "$CKCHECK" \
           /mnt/sfs_turbo/models/Qwen3-VL-2B-Instruct/config.json \
           /mnt/sfs_turbo/zyc/official_pretrain_meta/meta/nuplan_processed_data_ndarray.pkl \
           /mnt/sfs_turbo/zjj/datasets/DriveVLA-W0/navsim_emu_vla_256_144_trainval_pre_1s.pkl; do
    check_file "$f"
  done
  for d in /mnt/sfs_turbo/datasets/nuplan-v1.1/images \
           /mnt/sfs_turbo/lmc/navsim_openscene/openscene-v1.1/sensor_blobs/trainval \
           "$RUNS" "$NAVSIM"; do
    check_dir "$d"
  done

  root_commit=$(git -C "$ROOT" rev-parse HEAD)
  [ "${root_commit:0:7}" = "2060607" ] ||
    die "unexpected source checkout $ROOT at $root_commit; expected 2060607"
  [ -z "$(git -C "$ROOT" status --porcelain --untracked-files=no)" ] ||
    die "source checkout has tracked modifications: $ROOT"

  [ ! -e "$PT" ] || die "pretrain directory already exists: $PT"
  [ ! -e "$SFT" ] || die "SFT directory already exists: $SFT"
  [ ! -e "$EVAL_DIR" ] || die "eval directory already exists: $EVAL_DIR"
  say "preflight OK; source commit=$root_commit"
}

run_pretrain() {
  local out=/tmp/pt_${TAG}_${NODE}.out
  CURRENT_STAGE=pretrain
  [ "$(occupied)" -eq 0 ] || die "NPUs are occupied before pretrain: $(npu_pids | tr '\n' ' ')"
  say ">>> HiF8 DTS-196 interval-200 nuPlan pretrain, 8,000 steps"

  docker exec zyc-w0 env \
    MODEL=/mnt/sfs_turbo/models/Qwen3-VL-2B-Instruct \
    STEPS=8000 BS=12 GA=1 GC=False NPROC=8 LOGSTEP=1 SEED="$SEED" \
    DATALOADER_PIN_MEMORY=False \
    PAIR_SAMPLING=1 DATA_SEED="$DATA_SEED" PAIR_SAMPLING_MODE=disjoint_2va \
    SAVE_STRATEGY=steps SAVE_STEPS=1000 \
    HIF8=dts HIF8_IGNORE=lm_head HIF8_INTERVAL=200 \
    HIF8_DTS_STATIC= HIF8_DTS_HISTORY= HIF8_DTS_ALGO= \
    HIF8_DTS_STAT= HIF8_DTS_STAT_N= HIF8_DTS_STAT_ROLES= \
    OUT="$PT" PORT="$port_pt" HCCL_RANGE="$hccl_pt" \
    bash "$T/run_stage1_pretrain_seed.sh" >"$out" 2>&1

  validate_training "$PT" pretrain 8000 40
  validate_pretrain_sampling
  check_ckpt "$PT" "pretrain_$TAG"
  [ "$(occupied)" -eq 0 ] || die "NPUs still occupied after pretrain"
}

run_sft_and_eval() {
  local out=/tmp/sft_${TAG}_${NODE}.out
  CURRENT_STAGE=sft
  [ "$(occupied)" -eq 0 ] || die "NPUs are occupied before SFT: $(npu_pids | tr '\n' ' ')"
  [ ! -e "$SFT" ] || die "SFT directory already exists: $SFT"
  check_ckpt "$PT" "SFT source $TAG"
  say ">>> HiF8 DTS-196 interval-200 NAVSIM SFT, 4,000 steps"

  docker exec zyc-w0 env \
    MODEL="$PT" \
    STEPS=4000 BS=6 GA=1 GC=False NPROC=8 LOGSTEP=1 SEED="$SEED" \
    DATALOADER_PIN_MEMORY=False \
    HIF8=dts HIF8_IGNORE=lm_head HIF8_INTERVAL=200 \
    HIF8_DTS_STATIC= HIF8_DTS_HISTORY= HIF8_DTS_ALGO= \
    HIF8_DTS_STAT= HIF8_DTS_STAT_N= HIF8_DTS_STAT_ROLES= \
    DS=scripts/sft/zero2.json \
    OUT="$SFT" PORT="$port_sft" HCCL_RANGE="$hccl_sft" \
    bash "$T/run_sft_navsim.sh" >"$out" 2>&1

  validate_training "$SFT" SFT 4000 20
  copy_processor_files "$PT" "$SFT"
  check_ckpt "$SFT" "SFT_$TAG"
  [ "$(occupied)" -eq 0 ] || die "NPUs still occupied after SFT"
  run_full_eval
}

mkdir "$LOCK" 2>/dev/null || die "launcher lock exists: $LOCK"
trap 'rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null' EXIT
printf 'host=%s node=%s seed=%s launcher_pid=%s started=%s\n' \
  "$(hostname -s)" "$NODE" "$SEED" "$$" "$(date '+%F %T %Z')" >"$LOCK/owner"
rm -f "$ATTENTION"

say "===== ARMED: full HiF8 DTS-196 i200 disjoint-2VA seed=$SEED node=$NODE tag=$TAG ====="
say "recipe: data_seed=$DATA_SEED model_seed=$SEED HIF8=dts ignore=lm_head interval=200"
ensure_target_time
kill_npu_holders
preflight
run_pretrain
run_sft_and_eval

CURRENT_STAGE=done
say "===== COMPLETE: pretrain 8000 + SFT 4000 + full eval 12,146 ====="
say "STATUS=${TAG}_${NODE}_DONE"
