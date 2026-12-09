#!/bin/bash
# Schedule the 2026-11-29 01:00 CST disjoint-2VA jobs.
#
# Modes:
#   hif8 <seed> <a52|a53|a54>
#     HiF8 DTS-168 interval-10 nuPlan pretrain (8k)
#     -> HiF8 DTS-168 interval-10 NAVSIM SFT (4k)
#     -> full NAVSIM navtest eval
#
#   bf16_sft <unused> a51
#     For seeds 42/43/44, continue from the completed disjoint-2VA BF16
#     pretrain checkpoints and run HiF8 DTS-168 interval-10 SFT (4k)
#     -> full NAVSIM navtest eval, sequentially.
#
# At 01:00 CST the scheduler terminates every PID currently reported by
# npu-smi, repeating until the NPUs are free. It never stops/restarts a
# container. Training runs in zyc-w0 via docker exec.
set -uo pipefail
export TZ=Asia/Shanghai

MODE=${1:?usage: $0 hif8 <seed> <a52|a53|a54> | bf16_sft - a51}
SEED=${2:-}
NODE_LABEL=${3:?node label is required}
TARGET_HUMAN=${TARGET_AT:-2026-11-29 01:00:00}

ROOT=/mnt/sfs_turbo/lmc/DriveVLA-W0
T=$ROOT/tools/zyc
W=/mnt/sfs_turbo/zyc/drivevla-w0-zyc
RUNS=$W/runs
NAVSIM=$W/navsim_workspace
EVAL_SCRIPT=$W/ops/eval_concurrent_inference_serial_score.sh
PY=/mnt/sfs_turbo/zyc/miniconda3/envs/navsim/bin/python
CKCHECK=$W/ckcheck.py
OPS=$W/ops
LOCK=$OPS/.schedule_pair_dts168_i10_20261129_${NODE_LABEL}.lockdir
LOG=$OPS/schedule_pair_dts168_i10_20261129_${NODE_LABEL}.log
CONSOLE=$OPS/schedule_pair_dts168_i10_20261129_${NODE_LABEL}.console.log
MODEL=/mnt/sfs_turbo/models/Qwen3-VL-2B-Instruct
NUPLAN_PKL=/mnt/sfs_turbo/zyc/official_pretrain_meta/meta/nuplan_processed_data_ndarray.pkl
NUPLAN_IMAGES=/mnt/sfs_turbo/datasets/nuplan-v1.1/images
NAVSIM_PKL=/mnt/sfs_turbo/zjj/datasets/DriveVLA-W0/navsim_emu_vla_256_144_trainval_pre_1s.pkl
NAVSIM_IMAGES=/mnt/sfs_turbo/lmc/navsim_openscene/openscene-v1.1/sensor_blobs/trainval
DATE_TAG=20261129
DATA_SEED=42

mkdir -p "$OPS"

say() {
  printf '[%s] [%s] %s\n' "$(date '+%F %T %Z')" "$NODE_LABEL" "$*" | tee -a "$LOG"
}

die() {
  say "!! FAILED: $*"
  say "PAIR_DTS168_I10_${NODE_LABEL}_FAILED"
  exit 1
}

npu_pids() {
  npu-smi info 2>/dev/null |
    awk '/Process id/{f=1;next} f && /^\| [0-9]+ +\| +[0-9]+ +\|/ {print $4}' |
    sort -n -u
}

occupied() {
  npu-smi info 2>/dev/null |
    awk '/Process id/{f=1;next} f && /^\| [0-9]+ +\| +[0-9]+/{c++} END{print c+0}'
}

wait_free() {
  local label=${1:-operation}
  local i
  for i in $(seq 1 60); do
    [ "$(occupied)" -eq 0 ] && return 0
    sleep 5
  done
  die "$label left NPUs occupied: $(npu_pids | tr '\n' ' ')"
}

kill_npu_holders_at_one_am() {
  local round pids_raw pids remaining i
  say "===== 01:00 cleanup: terminating NPU-holder PIDs only ====="
  for round in $(seq 1 6); do
    pids_raw=$(npu_pids)
    if [ -z "$pids_raw" ]; then
      say "NPUs are free; no holder PIDs remain"
      return 0
    fi
    mapfile -t pids <<<"$pids_raw"
    say "round=$round TERM NPU-holder PIDs: ${pids[*]}"
    ps -o pid,ppid,user,etime,args -p "$(IFS=,; echo "${pids[*]}")" |
      tee -a "$LOG" || true
    kill -TERM "${pids[@]}" 2>/dev/null || true
    sleep 5

    mapfile -t remaining < <(npu_pids)
    if [ "${#remaining[@]}" -gt 0 ]; then
      say "round=$round KILL surviving NPU-holder PIDs: ${remaining[*]}"
      kill -KILL "${remaining[@]}" 2>/dev/null || true
    fi

    for i in $(seq 1 20); do
      [ "$(occupied)" -eq 0 ] && break
      sleep 2
    done
    if [ "$(occupied)" -eq 0 ]; then
      say "NPUs cleared after round=$round"
      return 0
    fi
  done
  die "NPU holders survived targeted TERM/KILL rounds: $(npu_pids | tr '\n' ' ')"
}

check_file() {
  [ -s "$1" ] || die "missing file: $1"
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

quantized_count() {
  tr -d '\r' < "$1/train.log" 2>/dev/null |
    grep -aoE '量化 [0-9]+ 个 Linear（未量化 [0-9]+ 个）' |
    head -1
}

dts_refreshes() {
  tr -d '\r' < "$1/train.log" 2>/dev/null |
    grep -ac "points sampled" || true
}

validate_dts_sampling() {
  local dir=$1 phase=$2 expected_seed=$3 pair_line clock refreshes q
  pair_line=$(grep -am1 "DataSampling\|NuPlan2VA pair sampling:" "$dir/train.log" 2>/dev/null || true)
  clock=$(grep -aoE "clock_src': 'trainer'" "$dir/train.log" 2>/dev/null | head -1 || true)
  refreshes=$(dts_refreshes "$dir")
  q=$(quantized_count "$dir")

  say "$phase sampling: ${pair_line:-missing}"
  say "$phase DTS: clock=${clock:-missing} refreshes=$refreshes quant=${q:-missing}"
  [ -n "$clock" ] || die "$phase did not report clock_src=trainer"
  [ "$refreshes" -gt 0 ] || die "$phase reported no DTS refreshes"
  [ -n "$q" ] || die "$phase did not report the quantized linear count"

  if [ "$phase" = "pretrain" ]; then
    grep -q "nuplan_pair_sampling=True" "$dir/train.log" ||
      die "pretrain did not enable nuplan_pair_sampling"
    grep -q "mode=disjoint_2va" "$dir/train.log" ||
      die "pretrain did not use disjoint_2va"
    grep -q "data_seed=$DATA_SEED model_seed=$expected_seed samples=768000" "$dir/train.log" ||
      die "pretrain seed/sample budget mismatch"
  fi
}

validate_training_exit() {
  local dir=$1 phase=$2 expected_steps=$3 ex steps
  ex=$(grep -aoE 'TRAIN_EXIT=[0-9]+' "$dir/train.log" 2>/dev/null | tail -1 || true)
  steps=$(tr -d '\r' < "$dir/train.log" 2>/dev/null | grep -c "learning_rate" || true)
  say "$phase exit=${ex:-missing} steps=$steps"
  [ "$ex" = "TRAIN_EXIT=0" ] || die "$phase training failed: $dir/train.log"
  [ "$steps" = "$expected_steps" ] || die "$phase reached $steps steps, expected $expected_steps"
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

score_value() {
  grep -ahoE "Final average score of valid results: [0-9.]+" "$1" 2>/dev/null |
    tail -1 | grep -oE "[0-9.]+$" || true
}

success_count() {
  grep -ahoE "Number of successful scenarios: [0-9]+" "$1" 2>/dev/null |
    tail -1 | grep -oE "[0-9]+$" || true
}

run_full_eval() {
  local ckpt=$1 tag=$2
  local eval_dir=$NAVSIM/eval_${tag}_full
  local out=/tmp/queue_eval_${tag}_${NODE_LABEL}.out
  local retry=/tmp/queue_eval_retry_${tag}_${NODE_LABEL}.out
  local pdms succ rc json_count

  [ ! -e "$eval_dir" ] || die "eval directory already exists: $eval_dir"
  wait_free "pre-eval"
  check_ckpt "$ckpt" "$tag"

  say ">>> full navtest eval: $tag"
  # Inference is tag-isolated and may run concurrently across nodes. The
  # helper acquires the shared eval lock only for PDMS scoring.
  rc=0
  docker exec zyc-w0 bash "$EVAL_SCRIPT" "$ckpt" "$tag" full 8 >"$out" 2>&1 || rc=$?
  json_count=$(find "$eval_dir/json_output" -maxdepth 1 -type f 2>/dev/null | wc -l)
  pdms=$(score_value "$out")
  succ=$(success_count "$out")

  if [ "$json_count" -eq 0 ]; then
    tail -40 "$out" 2>/dev/null | sed 's/^/      /' | tee -a "$LOG"
    die "$tag inference produced no JSON output (exit=$rc)"
  fi

  if [ -z "$pdms" ] || [ "$succ" != "12146" ]; then
    say "first scoring pass incomplete (successful=${succ:-missing}); retrying with 64 scoring workers"
    docker exec zyc-w0 env SCORE_ONLY=1 SCORE_THREADS=64 \
      bash "$EVAL_SCRIPT" "$ckpt" "$tag" full 8 >"$retry" 2>&1
    pdms=$(score_value "$retry")
    succ=$(success_count "$retry")
  fi

  [ "$succ" = "12146" ] || die "$tag scored ${succ:-no} successful scenarios"
  [ -n "$pdms" ] || die "$tag produced no PDMS"
  say "<<< eval OK: $tag successful=$succ PDMS=$pdms"
  wait_free "post-eval"
}

run_pretrain() {
  local seed=$1 tag=$2 pt=$3 port=$4 hccl=$5
  local out=/tmp/queue_pt_${tag}_${NODE_LABEL}.out

  [ ! -e "$pt" ] || die "pretrain directory already exists: $pt"
  wait_free "pre-pretrain"
  say ">>> HiF8 DTS-168 interval-10 pretrain: seed=$seed data_seed=$DATA_SEED mode=disjoint_2va tag=$tag"
  docker exec zyc-w0 env \
    MODEL="$MODEL" \
    STEPS=8000 BS=12 GA=1 GC=False NPROC=8 LOGSTEP=1 SEED="$seed" \
    DATALOADER_PIN_MEMORY=False \
    PAIR_SAMPLING=1 DATA_SEED="$DATA_SEED" PAIR_SAMPLING_MODE=disjoint_2va \
    SAVE_STRATEGY=steps SAVE_STEPS=1000 \
    HIF8=dts HIF8_IGNORE=lm_head,o_proj HIF8_INTERVAL=10 \
    HIF8_DTS_STATIC= HIF8_DTS_HISTORY= HIF8_DTS_ALGO= \
    HIF8_DTS_STAT= HIF8_DTS_STAT_N= HIF8_DTS_STAT_ROLES= \
    OUT="$pt" PORT="$port" HCCL_RANGE="$hccl" \
    bash "$T/run_stage1_pretrain_seed.sh" >"$out" 2>&1

  validate_training_exit "$pt" "pretrain" 8000
  validate_dts_sampling "$pt" "pretrain" "$seed"
  check_ckpt "$pt" "pretrain_$tag"
  wait_free "post-pretrain"
}

run_sft_and_eval() {
  local pt=$1 seed=$2 tag=$3 port=$4 hccl=$5
  local sft=$RUNS/sft_$tag
  local out=/tmp/queue_sft_${tag}_${NODE_LABEL}.out

  [ ! -e "$sft" ] || die "SFT directory already exists: $sft"
  [ ! -e "$NAVSIM/eval_${tag}_full" ] || die "eval directory already exists for $tag"
  wait_free "pre-SFT"
  check_ckpt "$pt" "SFT source $tag"

  say ">>> HiF8 DTS-168 interval-10 NAVSIM SFT: seed=$seed tag=$tag"
  docker exec zyc-w0 env \
    MODEL="$pt" \
    STEPS=4000 BS=6 GA=1 GC=False NPROC=8 LOGSTEP=1 SEED="$seed" \
    DATALOADER_PIN_MEMORY=False \
    HIF8=dts HIF8_IGNORE=lm_head,o_proj HIF8_INTERVAL=10 \
    HIF8_DTS_STATIC= HIF8_DTS_HISTORY= HIF8_DTS_ALGO= \
    HIF8_DTS_STAT= HIF8_DTS_STAT_N= HIF8_DTS_STAT_ROLES= \
    DS=scripts/sft/zero2.json \
    OUT="$sft" PORT="$port" HCCL_RANGE="$hccl" \
    bash "$T/run_sft_navsim.sh" >"$out" 2>&1

  validate_training_exit "$sft" "SFT" 4000
  validate_dts_sampling "$sft" "SFT" "$seed"
  copy_processor_files "$pt" "$sft"
  check_ckpt "$sft" "SFT_$tag"
  wait_free "post-SFT"
  run_full_eval "$sft" "$tag"
}

main_hif8() {
  local seed=$1 node=$2 tag pt port_pt port_sft hccl_pt hccl_sft
  tag=dts168_i10_disjoint2va_${DATE_TAG}_s${seed}
  case "$node" in
    a52) port_pt=25842; port_sft=25942; hccl_pt=28000-28099; hccl_sft=28100-28199 ;;
    a53) port_pt=25843; port_sft=25943; hccl_pt=28200-28299; hccl_sft=28300-28399 ;;
    a54) port_pt=25844; port_sft=25944; hccl_pt=28400-28499; hccl_sft=28500-28599 ;;
    *) die "unsupported HiF8 node: $node" ;;
  esac

  say "===== JOB full HiF8 chain seed=$seed node=$node tag=$tag ====="
  [ ! -e "$RUNS/pt_$tag" ] || die "pretrain directory already exists: $RUNS/pt_$tag"
  [ ! -e "$RUNS/sft_$tag" ] || die "SFT directory already exists: $RUNS/sft_$tag"
  [ ! -e "$NAVSIM/eval_${tag}_full" ] || die "eval directory already exists: $NAVSIM/eval_${tag}_full"

  pt=$RUNS/pt_$tag
  run_pretrain "$seed" "$tag" "$pt" "$port_pt" "$hccl_pt"
  run_sft_and_eval "$pt" "$seed" "$tag" "$port_sft" "$hccl_sft"
}

main_bf16_sft_queue() {
  local seed pt tag port hccl
  say "===== JOB a51 BF16-pretrain -> HiF8 SFT/eval queue ====="
  for seed in 42 43 44; do
    pt=/mnt/sfs_turbo/lmc/runs/pt_bf16_holdout_20261128_s${seed}
    tag=bf16pt_dts168_i10_disjoint2va_${DATE_TAG}_s${seed}
    case "$seed" in
      42) port=25852; hccl=28600-28699 ;;
      43) port=25853; hccl=28700-28799 ;;
      44) port=25854; hccl=28800-28899 ;;
    esac
    [ -d "$pt" ] || die "missing BF16 pretrain: $pt"
    [ ! -e "$RUNS/sft_$tag" ] || die "SFT directory already exists: $RUNS/sft_$tag"
    [ ! -e "$NAVSIM/eval_${tag}_full" ] || die "eval directory already exists: $NAVSIM/eval_${tag}_full"
    run_sft_and_eval "$pt" "$seed" "$tag" "$port" "$hccl"
  done
}

preflight() {
  local root_commit
  for f in "$T/run_stage1_pretrain_seed.sh" "$T/run_sft_navsim.sh" \
           "$EVAL_SCRIPT" "$ROOT/setenv_zyc.sh" "$CKCHECK" \
           "$MODEL/config.json" "$NUPLAN_PKL" "$NAVSIM_PKL"; do
    check_file "$f"
  done
  for d in "$NUPLAN_IMAGES" "$NAVSIM_IMAGES" "$RUNS" "$NAVSIM"; do
    [ -d "$d" ] || die "missing directory: $d"
  done
  root_commit=$(git -C "$ROOT" rev-parse HEAD)
  [ "${root_commit:0:7}" = "2060607" ] ||
    die "unexpected source checkout $ROOT at $root_commit; expected 2060607"
  [ -z "$(git -C "$ROOT" status --porcelain --untracked-files=no)" ] ||
    die "source checkout has tracked modifications: $ROOT"

  case "$MODE" in
    hif8)
      case "$SEED" in 42|43|44) ;; *) die "HiF8 seed must be 42, 43, or 44" ;; esac
      [ "$NODE_LABEL" != "a51" ] || die "HiF8 full-chain mode cannot run on a51"
      local tag=dts168_i10_disjoint2va_${DATE_TAG}_s${SEED}
      [ ! -e "$RUNS/pt_$tag" ] || die "pretrain directory already exists: $RUNS/pt_$tag"
      [ ! -e "$RUNS/sft_$tag" ] || die "SFT directory already exists: $RUNS/sft_$tag"
      [ ! -e "$NAVSIM/eval_${tag}_full" ] || die "eval directory already exists: $NAVSIM/eval_${tag}_full"
      ;;
    bf16_sft)
      [ "$NODE_LABEL" = "a51" ] || die "bf16_sft mode must run on a51"
      local seed pt tag
      for seed in 42 43 44; do
        pt=/mnt/sfs_turbo/lmc/runs/pt_bf16_holdout_20261128_s${seed}
        tag=bf16pt_dts168_i10_disjoint2va_${DATE_TAG}_s${seed}
        [ -d "$pt" ] || die "missing BF16 pretrain: $pt"
        check_ckpt "$pt" "bf16_pretrain_s${seed}"
        [ ! -e "$RUNS/sft_$tag" ] || die "SFT directory already exists: $RUNS/sft_$tag"
        [ ! -e "$NAVSIM/eval_${tag}_full" ] || die "eval directory already exists: $NAVSIM/eval_${tag}_full"
      done
      ;;
    *) die "unknown mode: $MODE" ;;
  esac
}

run_mode() {
  if [ "$MODE" = "hif8" ]; then
    main_hif8 "$SEED" "$NODE_LABEL"
  else
    main_bf16_sft_queue
  fi
}

actual_node() {
  case "$(hostname -s)" in
    liteserver-a5-00001) echo a51 ;;
    liteserver-a5-00002) echo a52 ;;
    liteserver-a5-00003) echo a53 ;;
    liteserver-a5-00004) echo a54 ;;
    *) hostname -s ;;
  esac
}

if [ "${DRY_RUN:-0}" = "1" ]; then
  say "DRY_RUN mode=$MODE seed=${SEED:-none} target=$TARGET_HUMAN actual_node=$(actual_node)"
  [ "$(actual_node)" = "$NODE_LABEL" ] || die "node mismatch: actual=$(actual_node) expected=$NODE_LABEL"
  preflight
  say "DRY_RUN preflight passed"
  exit 0
fi

mkdir "$LOCK" 2>/dev/null || die "scheduler lock already exists: $LOCK"
trap 'rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null' EXIT
printf 'host=%s actual_node=%s mode=%s seed=%s started=%s target=%s\n' \
  "$(hostname -s)" "$(actual_node)" "$MODE" "${SEED:-none}" \
  "$(date '+%F %T %Z')" "$TARGET_HUMAN" >"$LOCK/owner"

say "scheduler armed: mode=$MODE seed=${SEED:-none} target=$TARGET_HUMAN"
[ "$(actual_node)" = "$NODE_LABEL" ] || die "node mismatch: actual=$(actual_node) expected=$NODE_LABEL"
preflight

target_epoch=$(date -d "$TARGET_HUMAN" +%s) || die "bad target time: $TARGET_HUMAN"
now=$(date +%s)
[ "$now" -le $((target_epoch + 60)) ] || die "scheduler started too late: $(date '+%F %T %Z')"
while [ "$now" -lt "$target_epoch" ]; do
  sleep 0.2
  now=$(date +%s)
done

say "TARGET REACHED: starting cleanup and jobs"
kill_npu_holders_at_one_am
preflight
run_mode
say "===== JOB COMPLETE ====="
say "PAIR_DTS168_I10_${NODE_LABEL}_DONE"
