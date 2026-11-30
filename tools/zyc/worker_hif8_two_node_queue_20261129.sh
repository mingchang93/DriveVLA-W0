#!/usr/bin/env bash
# Dependency-aware worker for the strictly two-node a53/a54 HiF8 sweep.
#
# Jobs:
#   P42/P43/P44: new HiF8 DTS-196 interval-200 disjoint-2VA pretrains
#   S42A/S43A/S44A: 196/i200 SFT + full eval
#   S42B/S43B/S44B: 168/i10 SFT + full eval
#
# Scheduling:
#   1. a53 and a54 claim P42/P43 immediately.
#   2. The first worker to finish claims P44.
#   3. The other worker drains SFT/eval jobs whose pretrain is ready.
#   4. Both workers drain the remaining queue after P44.
set -uo pipefail
export TZ=Asia/Shanghai

NODE=${1:?node a53 or a54 is required}
DATE_TAG=20261129
DATA_SEED=42

ROOT=/mnt/sfs_turbo/lmc/DriveVLA-W0
T=$ROOT/tools/zyc
W=/mnt/sfs_turbo/zyc/drivevla-w0-zyc
RUNS=$W/runs
NAVSIM=$W/navsim_workspace
OPS=$W/ops
PY=/mnt/sfs_turbo/zyc/miniconda3/envs/navsim/bin/python
CKCHECK=$W/ckcheck.py
SFT_RUNNER=$OPS/run_hif8_sft_eval_from_196pt_20261129.sh

STATE=${TWO_NODE_STATE_DIR:-$OPS/two_node_hif8_sweep_${DATE_TAG}}
QUEUE_LOG=$OPS/two_node_hif8_queue_${DATE_TAG}.log
WORKER_LOG=$OPS/two_node_hif8_worker_${NODE}_${DATE_TAG}.log
ATTENTION=$OPS/two_node_hif8_worker_${NODE}_${DATE_TAG}_NEEDS_ATTENTION

case "$NODE" in
  a53)
    expected_host=liteserver-a5-00003
    port_pt=26843
    hccl_pt=29200-29299
    ;;
  a54)
    expected_host=liteserver-a5-00004
    port_pt=26844
    hccl_pt=29400-29499
    ;;
  *)
    echo "unsupported worker node: $NODE" >&2
    exit 2
    ;;
esac

mkdir -p "$OPS" "$RUNS" "$NAVSIM" "$STATE"

say() {
  printf '[%s] [%s] [worker:%s] %s\n' \
    "$(date '+%F %T %Z')" "$NODE" "$$" "$*" | tee -a "$WORKER_LOG" "$QUEUE_LOG"
}

die() {
  say "!! FAILED job=${CURRENT_JOB:-none} stage=${CURRENT_STAGE:-startup}: $*"
  printf 'node=%s pid=%s job=%s stage=%s time=%s\n%s\n' \
    "$NODE" "$$" "${CURRENT_JOB:-none}" "${CURRENT_STAGE:-startup}" \
    "$(date '+%F %T %Z')" "$*" >"$ATTENTION"
  if [ -n "${CURRENT_JOB:-}" ]; then
    touch "$STATE/failed_$CURRENT_JOB"
    rm -f "$STATE/running_$CURRENT_JOB"
  fi
  say "STATUS=TWO_NODE_QUEUE_${NODE}_FAILED"
  exit 1
}

CURRENT_JOB=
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

kill_initial_npu_holders() {
  local round pids_raw remaining i
  local -a pids=() remaining=()
  CURRENT_STAGE=initial-cleanup
  for round in $(seq 1 12); do
    pids_raw=$(npu_pids)
    if [ -z "$pids_raw" ]; then
      say "initial cleanup: NPUs already free"
      return 0
    fi
    mapfile -t pids <<<"$pids_raw"
    say "initial cleanup round=$round TERM NPU-holder PIDs: ${pids[*]}"
    ps -o pid,ppid,user,etime,args -p "$(IFS=,; echo "${pids[*]}")" |
      tee -a "$WORKER_LOG" || true
    kill -TERM "${pids[@]}" 2>/dev/null || true
    sleep 5
    mapfile -t remaining < <(npu_pids)
    if [ "${#remaining[@]}" -gt 0 ]; then
      say "initial cleanup round=$round KILL surviving NPU-holder PIDs: ${remaining[*]}"
      kill -KILL "${remaining[@]}" 2>/dev/null || true
    fi
    for i in $(seq 1 20); do
      [ "$(occupied)" -eq 0 ] && {
        say "initial cleanup: NPUs cleared"
        return 0
      }
      sleep 2
    done
  done
  die "NPU holders survived targeted PID cleanup: $(npu_pids | tr '\n' ' ')"
}

wait_free() {
  local rounds=${WAIT_FREE_ROUNDS:-360} i
  CURRENT_STAGE=wait-free
  for i in $(seq 1 "$rounds"); do
    [ "$(occupied)" -eq 0 ] && return 0
    if [ $((i % 12)) -eq 1 ]; then
      say "job=$CURRENT_JOB waiting for NPUs; holders=$(npu_pids | tr '\n' ' ')"
    fi
    sleep 5
  done
  die "NPUs remain occupied"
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
  "$PY" "$CKCHECK" "$dir" "$label" | tee -a "$WORKER_LOG"
  [ "${PIPESTATUS[0]}" -eq 0 ] || die "$label checkpoint validation failed: $dir"
}

job_seed() {
  case "$1" in
    P42|S42A|S42B) echo 42 ;;
    P43|S43A|S43B) echo 43 ;;
    P44|S44A|S44B) echo 44 ;;
    *) echo invalid ;;
  esac
}

job_eligible() {
  local job=$1 seed
  seed=$(job_seed "$job")
  case "$job" in
    P42|P43) return 0 ;;
    P44)
      [ -e "$STATE/done_P42" ] || [ -e "$STATE/done_P43" ]
      ;;
    S42A|S42B) [ -e "$STATE/done_P42" ] ;;
    S43A|S43B) [ -e "$STATE/done_P43" ] ;;
    S44A|S44B) [ -e "$STATE/done_P44" ] ;;
    *) return 1 ;;
  esac
}

claim_job() {
  local job
  exec 9>"$STATE/claim.lock"
  flock -x 9
  for job in P42 P43 P44 S42A S42B S43A S43B S44A S44B; do
    [ -e "$STATE/done_$job" ] && continue
    [ -e "$STATE/failed_$job" ] && continue
    [ -e "$STATE/running_$job" ] && continue
    job_eligible "$job" || continue
    printf 'node=%s pid=%s claimed=%s at=%s\n' \
      "$NODE" "$$" "$job" "$(date '+%F %T %Z')" >"$STATE/running_$job"
    printf '%s\n' "$job"
    flock -u 9
    exec 9>&-
    return 0
  done
  flock -u 9
  exec 9>&-
  return 1
}

all_done() {
  local job
  for job in P42 P43 P44 S42A S42B S43A S43B S44A S44B; do
    [ -e "$STATE/done_$job" ] || return 1
  done
  return 0
}

validate_pretrain() {
  local seed=$1 dir=$2 ex steps q interval clock refreshes
  CURRENT_STAGE=pretrain-validate
  ex=$(grep -aoE 'TRAIN_EXIT=[0-9]+' "$dir/train.log" 2>/dev/null | tail -1 || true)
  steps=$(tr -d '\r' <"$dir/train.log" 2>/dev/null | grep -c learning_rate || true)
  q=$(grep -aoE '量化 196 个 Linear（未量化 301 个）' "$dir/train.log" 2>/dev/null | head -1 || true)
  interval=$(grep -aoE "'interval': 200" "$dir/train.log" 2>/dev/null | head -1 || true)
  clock=$(grep -aoE "'clock_src': 'trainer'" "$dir/train.log" 2>/dev/null | head -1 || true)
  refreshes=$(grep -ac "points sampled" "$dir/train.log" 2>/dev/null || true)

  say "pretrain s$seed exit=${ex:-missing} steps=$steps refreshes=$refreshes quant=${q:-missing} clock=${clock:-missing}"
  [ "$ex" = "TRAIN_EXIT=0" ] || die "pretrain s$seed failed: $dir/train.log"
  [ "$steps" = "8000" ] || die "pretrain s$seed reached $steps steps"
  [ -n "$q" ] || die "pretrain s$seed did not quantize 196 Linear layers"
  [ -n "$interval" ] || die "pretrain s$seed interval is not 200"
  [ -n "$clock" ] || die "pretrain s$seed did not use trainer clock"
  [ "$refreshes" -ge 3 ] || die "pretrain s$seed has only $refreshes logged refreshes"
  grep -q "mode=disjoint_2va" "$dir/train.log" || die "pretrain s$seed is not disjoint_2va"
  grep -q "data_seed=$DATA_SEED model_seed=$seed samples=768000" "$dir/train.log" ||
    die "pretrain s$seed seed/sample mismatch"
  check_ckpt "$dir" "pretrain_s$seed"
}

run_pretrain_job() {
  local seed=$1 tag dir out
  tag=dts196_i200_disjoint2va_${DATE_TAG}_s${seed}
  dir=$RUNS/pt_$tag
  out=/tmp/pt_${tag}_${NODE}_${CURRENT_JOB}.out
  CURRENT_STAGE=pretrain
  wait_free
  [ ! -e "$dir" ] || die "pretrain output already exists: $dir"
  say ">>> pretrain s$seed DTS-196 i200 disjoint_2va"
  docker exec zyc-w0 env \
    MODEL=/mnt/sfs_turbo/models/Qwen3-VL-2B-Instruct \
    STEPS=8000 BS=12 GA=1 GC=False NPROC=8 LOGSTEP=1 SEED="$seed" \
    DATALOADER_PIN_MEMORY=False \
    PAIR_SAMPLING=1 DATA_SEED="$DATA_SEED" PAIR_SAMPLING_MODE=disjoint_2va \
    SAVE_STRATEGY=steps SAVE_STEPS=1000 \
    HIF8=dts HIF8_IGNORE=lm_head HIF8_INTERVAL=200 \
    HIF8_DTS_STATIC= HIF8_DTS_HISTORY= HIF8_DTS_ALGO= \
    HIF8_DTS_STAT= HIF8_DTS_STAT_N= HIF8_DTS_STAT_ROLES= \
    OUT="$dir" PORT="$port_pt" HCCL_RANGE="$hccl_pt" \
    bash "$T/run_stage1_pretrain_seed.sh" >"$out" 2>&1
  validate_pretrain "$seed" "$dir"
  [ "$(occupied)" -eq 0 ] || die "NPUs still occupied after pretrain s$seed"
}

run_sft_job() {
  local seed=$1 variant=$2 rc
  CURRENT_STAGE=sft-eval
  wait_free
  say ">>> SFT+eval s$seed variant=$variant"
  WAIT_FREE_ROUNDS=720 bash "$SFT_RUNNER" "$seed" "$NODE" "$variant"
  rc=$?
  [ "$rc" -eq 0 ] || die "SFT/eval runner s$seed/$variant exited rc=$rc"
  wait_free
}

run_job() {
  local job=$1 seed
  seed=$(job_seed "$job")
  CURRENT_JOB=$job
  say "claimed job=$job seed=$seed"
  case "$job" in
    P*) run_pretrain_job "$seed" ;;
    S42A|S43A|S44A) run_sft_job "$seed" 196 ;;
    S42B|S43B|S44B) run_sft_job "$seed" 168 ;;
    *) die "unknown job: $job" ;;
  esac
  touch "$STATE/done_$job"
  rm -f "$STATE/running_$job"
  say "completed job=$job"
  CURRENT_JOB=
}

ensure_state_dir() {
  local f
  exec 8>"$STATE/init.lock"
  flock -x 8
  if [ ! -e "$STATE/initialized" ]; then
    for f in "$STATE"/done_* "$STATE"/failed_* "$STATE"/running_* "$STATE/ALL_DONE"; do
      [ -e "$f" ] || continue
      # A new run uses a new date-tag-specific state directory.
      die "state directory was unexpectedly pre-populated: $f"
    done
    printf 'initialized=%s\n' "$(date '+%F %T %Z')" >"$STATE/initialized"
    printf 'schema=two-node-p42-p43-p44-six-sft-v1\n' >"$STATE/schema"
  fi
  flock -u 8
  exec 8>&-
}

wait_for_both_workers() {
  local i
  CURRENT_STAGE=startup-barrier
  touch "$STATE/worker_ready_$NODE"
  for i in $(seq 1 120); do
    if [ -e "$STATE/worker_ready_a53" ] && [ -e "$STATE/worker_ready_a54" ]; then
      say "both workers passed cleanup/preflight"
      return 0
    fi
    sleep 5
  done
  die "peer worker did not become ready"
}

preflight() {
  local current_host root_commit f
  CURRENT_STAGE=preflight
  current_host=$(hostname -s)
  [ "$current_host" = "$expected_host" ] ||
    die "node mismatch: expected $expected_host for $NODE, got $current_host"
  docker ps --format '{{.Names}}' | grep -qx zyc-w0 ||
    die "container zyc-w0 is not running; containers must not be created or restarted"
  for f in "$SFT_RUNNER" "$T/run_stage1_pretrain_seed.sh" "$CKCHECK" \
           /mnt/sfs_turbo/models/Qwen3-VL-2B-Instruct/config.json \
           /mnt/sfs_turbo/zyc/official_pretrain_meta/meta/nuplan_processed_data_ndarray.pkl; do
    check_file "$f"
  done
  root_commit=$(git -C "$ROOT" rev-parse HEAD)
  [ "${root_commit:0:7}" = "2060607" ] ||
    die "unexpected source checkout at $root_commit; expected 2060607"
  [ -z "$(git -C "$ROOT" status --porcelain --untracked-files=no)" ] ||
    die "source checkout has tracked modifications"
  say "preflight OK; source commit=$root_commit"
}

rm -f "$ATTENTION"
say "===== START two-node dependency-aware worker ====="
kill_initial_npu_holders
preflight
ensure_state_dir
wait_for_both_workers

while :; do
  if all_done; then
    touch "$STATE/ALL_DONE"
    say "all nine jobs are complete"
    say "STATUS=TWO_NODE_HIF8_QUEUE_${NODE}_DONE"
    exit 0
  fi
  if CURRENT_JOB=$(claim_job); then
    run_job "$CURRENT_JOB"
    continue
  fi
  CURRENT_STAGE=idle
  say "no eligible job; waiting for dependency or peer progress"
  sleep 60
done
