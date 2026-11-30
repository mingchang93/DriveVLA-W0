#!/usr/bin/env bash
# Run one SFT + full navtest evaluation from a completed 196/i200 pretrain.
#
# Usage:
#   run_hif8_sft_eval_from_196pt_20261129.sh <seed> <a53|a54> <196|168>
#
# 196: HIF8 DTS-196, interval 200
# 168: HIF8 DTS-168, interval 10
set -uo pipefail
export TZ=Asia/Shanghai

SEED=${1:?seed is required}
NODE=${2:?node is required}
VARIANT=${3:?variant 196 or 168 is required}
DATE_TAG=20261129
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

PT_TAG=dts196_i200_disjoint2va_${DATE_TAG}_s${SEED}
PT=$RUNS/pt_$PT_TAG

case "$VARIANT" in
  196)
    TAG=dts196_i200_disjoint2va_${DATE_TAG}_s${SEED}
    HIF8_IGNORE=lm_head
    HIF8_INTERVAL=200
    EXPECTED_Q='量化 196 个 Linear（未量化 301 个）'
    EXPECTED_REFRESHES=3
    ;;
  168)
    TAG=dts196i200pt_dts168i10sft_disjoint2va_${DATE_TAG}_s${SEED}
    HIF8_IGNORE=lm_head,o_proj
    HIF8_INTERVAL=10
    EXPECTED_Q='量化 168 个 Linear（未量化 329 个）'
    EXPECTED_REFRESHES=3
    ;;
  *)
    echo "unsupported variant: $VARIANT" >&2
    exit 2
    ;;
esac

case "$NODE" in
  a53)
    expected_host=liteserver-a5-00003
    eval_port=29843
    if [ "$VARIANT" = "196" ]; then
      port_sft=26943
      hccl_sft=29300-29399
    else
      port_sft=27143
      hccl_sft=29700-29799
    fi
    ;;
  a54)
    expected_host=liteserver-a5-00004
    eval_port=29844
    if [ "$VARIANT" = "196" ]; then
      port_sft=26944
      hccl_sft=29500-29599
    else
      port_sft=27144
      hccl_sft=29800-29899
    fi
    ;;
  *)
    echo "unsupported node: $NODE" >&2
    exit 2
    ;;
esac

SFT=$RUNS/sft_$TAG
EVAL_DIR=$NAVSIM/eval_${TAG}_full
LOG=$OPS/run_${TAG}_${NODE}.log
LOCK=$OPS/.run_${TAG}_${NODE}.lockdir
ATTENTION=$OPS/${TAG}_${NODE}_NEEDS_ATTENTION

mkdir -p "$OPS" "$RUNS" "$NAVSIM"

say() {
  printf '[%s] [%s] [s%s/%s] %s\n' \
    "$(date '+%F %T %Z')" "$NODE" "$SEED" "$VARIANT" "$*" | tee -a "$LOG"
}

die() {
  say "!! FAILED: $*"
  printf 'node=%s seed=%s variant=%s stage=%s time=%s\n%s\n' \
    "$NODE" "$SEED" "$VARIANT" "${CURRENT_STAGE:-startup}" \
    "$(date '+%F %T %Z')" "$*" >"$ATTENTION"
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
    awk '/Process id/{f=1;next} f && /^\| [0-9]+ +\| +[0-9]+ +\|/{c++} END{print c+0}'
}

wait_free() {
  local rounds=${WAIT_FREE_ROUNDS:-360} i
  CURRENT_STAGE=wait-free
  for i in $(seq 1 "$rounds"); do
    [ "$(occupied)" -eq 0 ] && {
      say "NPUs are free"
      return 0
    }
    if [ $((i % 12)) -eq 1 ]; then
      say "waiting for free NPUs; holders: $(npu_pids | tr '\n' ' ')"
    fi
    sleep 5
  done
  die "NPUs remain occupied after waiting"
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

validate_source_pretrain() {
  local ex steps q interval clock refreshes
  ex=$(grep -aoE 'TRAIN_EXIT=[0-9]+' "$PT/train.log" 2>/dev/null | tail -1 || true)
  steps=$(tr -d '\r' <"$PT/train.log" 2>/dev/null | grep -c learning_rate || true)
  q=$(grep -aoE '量化 196 个 Linear（未量化 301 个）' "$PT/train.log" 2>/dev/null | head -1 || true)
  interval=$(grep -aoE "'interval': 200" "$PT/train.log" 2>/dev/null | head -1 || true)
  clock=$(grep -aoE "'clock_src': 'trainer'" "$PT/train.log" 2>/dev/null | head -1 || true)
  refreshes=$(grep -ac "points sampled" "$PT/train.log" 2>/dev/null || true)

  say "source PT exit=${ex:-missing} steps=$steps refreshes=$refreshes quant=${q:-missing} clock=${clock:-missing}"
  [ "$ex" = "TRAIN_EXIT=0" ] || die "source pretrain failed: $PT/train.log"
  [ "$steps" = "8000" ] || die "source pretrain reached $steps steps, expected 8000"
  [ -n "$q" ] || die "source pretrain is not DTS-196"
  [ -n "$interval" ] || die "source pretrain is not interval 200"
  [ -n "$clock" ] || die "source pretrain did not use trainer DTS clock"
  [ "$refreshes" -ge 3 ] || die "source pretrain has only $refreshes logged DTS refreshes"
  grep -q "nuplan_pair_sampling=True" "$PT/train.log" ||
    die "source pretrain did not use pair sampling"
  grep -q "mode=disjoint_2va" "$PT/train.log" ||
    die "source pretrain did not use disjoint_2va"
  grep -q "data_seed=$DATA_SEED model_seed=$SEED samples=768000" "$PT/train.log" ||
    die "source pretrain data/model seed or sample budget mismatch"
  check_ckpt "$PT" "source_pretrain_$PT_TAG"
}

validate_sft() {
  local ex steps q interval clock refreshes
  ex=$(grep -aoE 'TRAIN_EXIT=[0-9]+' "$SFT/train.log" 2>/dev/null | tail -1 || true)
  steps=$(tr -d '\r' <"$SFT/train.log" 2>/dev/null | grep -c learning_rate || true)
  q=$(grep -aoF "$EXPECTED_Q" "$SFT/train.log" 2>/dev/null | head -1 || true)
  interval=$(grep -aoE "'interval': $HIF8_INTERVAL" "$SFT/train.log" 2>/dev/null | head -1 || true)
  clock=$(grep -aoE "'clock_src': 'trainer'" "$SFT/train.log" 2>/dev/null | head -1 || true)
  refreshes=$(grep -ac "points sampled" "$SFT/train.log" 2>/dev/null || true)

  say "SFT exit=${ex:-missing} steps=$steps refreshes=$refreshes quant=${q:-missing} clock=${clock:-missing}"
  [ "$ex" = "TRAIN_EXIT=0" ] || die "SFT failed: $SFT/train.log"
  [ "$steps" = "4000" ] || die "SFT reached $steps steps, expected 4000"
  [ -n "$q" ] || die "SFT did not report the expected quantization scope"
  [ -n "$interval" ] || die "SFT did not record interval $HIF8_INTERVAL"
  [ -n "$clock" ] || die "SFT did not use trainer DTS clock"
  [ "$refreshes" -ge "$EXPECTED_REFRESHES" ] ||
    die "SFT has only $refreshes DTS refreshes, expected at least $EXPECTED_REFRESHES"
  grep -q "hif8=dts ignore=$HIF8_IGNORE interval=$HIF8_INTERVAL seed=$SEED" "$SFT/train.log" ||
    die "SFT HiF8 recipe header mismatch"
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

  for f in "$T/run_sft_navsim.sh" "$EVAL" "$CKCHECK" \
           /mnt/sfs_turbo/zjj/datasets/DriveVLA-W0/navsim_emu_vla_256_144_trainval_pre_1s.pkl; do
    check_file "$f"
  done
  for d in /mnt/sfs_turbo/lmc/navsim_openscene/openscene-v1.1/sensor_blobs/trainval \
           "$RUNS" "$NAVSIM"; do
    check_dir "$d"
  done

  root_commit=$(git -C "$ROOT" rev-parse HEAD)
  [ "${root_commit:0:7}" = "2060607" ] ||
    die "unexpected source checkout $ROOT at $root_commit; expected 2060607"
  [ -z "$(git -C "$ROOT" status --porcelain --untracked-files=no)" ] ||
    die "source checkout has tracked modifications: $ROOT"
  [ ! -e "$SFT" ] || die "SFT directory already exists: $SFT"
  [ ! -e "$EVAL_DIR" ] || die "eval directory already exists: $EVAL_DIR"
  validate_source_pretrain
  say "preflight OK; source commit=$root_commit"
}

run_sft() {
  local out=/tmp/sft_${TAG}_${NODE}.out
  CURRENT_STAGE=sft
  say ">>> HiF8 DTS-$VARIANT interval-$HIF8_INTERVAL NAVSIM SFT, 4,000 steps"
  say "source=$PT; data_seed=$DATA_SEED model_seed=$SEED"
  docker exec zyc-w0 env \
    MODEL="$PT" \
    STEPS=4000 BS=6 GA=1 GC=False NPROC=8 LOGSTEP=1 SEED="$SEED" \
    DATALOADER_PIN_MEMORY=False \
    HIF8=dts HIF8_IGNORE="$HIF8_IGNORE" HIF8_INTERVAL="$HIF8_INTERVAL" \
    HIF8_DTS_STATIC= HIF8_DTS_HISTORY= HIF8_DTS_ALGO= \
    HIF8_DTS_STAT= HIF8_DTS_STAT_N= HIF8_DTS_STAT_ROLES= \
    DS=scripts/sft/zero2.json \
    OUT="$SFT" PORT="$port_sft" HCCL_RANGE="$hccl_sft" \
    bash "$T/run_sft_navsim.sh" >"$out" 2>&1

  validate_sft
  copy_processor_files "$PT" "$SFT"
  check_ckpt "$SFT" "SFT_$TAG"
}

mkdir "$LOCK" 2>/dev/null || die "launcher lock exists: $LOCK"
trap 'rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null' EXIT
printf 'host=%s node=%s seed=%s variant=%s pid=%s started=%s\n' \
  "$(hostname -s)" "$NODE" "$SEED" "$VARIANT" "$$" \
  "$(date '+%F %T %Z')" >"$LOCK/owner"
rm -f "$ATTENTION"

say "===== START: ${TAG} ====="
wait_free
preflight
run_sft
wait_free
run_full_eval

CURRENT_STAGE=done
say "===== COMPLETE: SFT 4000 + full eval 12,146 ====="
say "STATUS=${TAG}_${NODE}_DONE"
