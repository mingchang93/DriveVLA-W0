#!/usr/bin/env bash
# 2026-12-04 nuPlan 8k continuation queue.
#
# Usage:
#   bash queue_nuplan_pretrain_8k_20261204.sh <a51|a52|a53>
#
# The launcher is intended to run inside tmux.  It never creates or removes
# containers.  When a node is occupied it reclaims only PIDs that npu-smi
# reports as NPU holders: TERM first, then KILL survivors.
set -uo pipefail
export TZ=Asia/Shanghai

NODE=${1:?usage: queue_nuplan_pretrain_8k_20261204.sh <a51|a52|a53>}
ROOT=/mnt/sfs_turbo/lmc/DriveVLA-W0
OPS=/mnt/sfs_turbo/lmc/ops_nuplan_pretrain_8k_20261204
CTS_RUNS=/mnt/sfs_turbo/lmc/runs/cts_mb12_20261202
BF16_RUNS=/mnt/sfs_turbo/lmc/runs/bf16mb12_20261203
HOLDOUT_RUNS=/mnt/sfs_turbo/lmc/runs/cts_mb12_holdout_20261204
MODEL=/mnt/sfs_turbo/models/Qwen3-VL-2B-Instruct
LOG=$OPS/$NODE.log
MANIFEST=$OPS/$NODE.recipe_manifest.md
CONTAINER=zyc-w0
SRC=scripts/sft/zero1.json

case "$NODE" in
  a51) EXPECT_HOST=liteserver-a5-00001.novalocal; PORT=26841; HCCL=29600-29699 ;;
  a52) EXPECT_HOST=liteserver-a5-00002.novalocal; PORT=26842; HCCL=29000-29099 ;;
  a53) EXPECT_HOST=liteserver-a5-00003.novalocal; PORT=26843; HCCL=29200-29299 ;;
  *) echo "unsupported node: $NODE" >&2; exit 2 ;;
esac

mkdir -p "$OPS"
say() {
  printf '[%s] [%s] %s\n' "$(date '+%F %T %Z')" "$NODE" "$*" |
    tee -a "$LOG"
}
attention() {
  local msg=$1
  say "!! NEEDS_ATTENTION: $msg"
  printf 'node=%s stage=%s time=%s\n%s\n' \
    "$NODE" "${STAGE:-startup}" "$(date '+%F %T %Z')" "$msg" \
    >"$OPS/${NODE}_NEEDS_ATTENTION"
}
die() {
  attention "$*"
  exit 1
}
STAGE=startup

[ "$(hostname)" = "$EXPECT_HOST" ] ||
  die "node mismatch: $NODE expected $EXPECT_HOST, got $(hostname)"

npu_pids() {
  local i
  for i in $(seq 0 7); do
    npu-smi info -t proc-mem -i "$i" 2>/dev/null |
      grep -oE 'Process id:[0-9]+' | cut -d: -f2
  done | awk '$1 > 1' | sort -n -u
}

hbm_max() {
  npu-smi info 2>/dev/null | grep -oE '[0-9]+ +/ +98304' |
    awk '{if ($1+0 > m) m=$1+0} END {print m+0}'
}

occupied_cards() {
  npu-smi info 2>/dev/null | grep -oE '[0-9]+ +/ +98304' |
    awk -v t="${FREE_HBM_MB:-8000}" '$1+0 > t {c++} END {print c+0}'
}

wait_idle() {
  local i
  for i in $(seq 1 120); do
    [ "$(occupied_cards)" -eq 0 ] && return 0
    sleep 2
  done
  return 1
}

reclaim_npu_holders() {
  local round raw
  local -a pids=() survivors=()
  STAGE=cleanup
  for round in $(seq 1 10); do
    raw=$(npu_pids)
    if [ -z "$raw" ] && [ "$(occupied_cards)" -eq 0 ]; then
      say "NPUs are idle; no holder PIDs"
      return 0
    fi
    if [ -n "$raw" ]; then
      mapfile -t pids <<<"$raw"
      say "cleanup round=$round TERM NPU-holder PIDs: ${pids[*]}"
      ps -o pid,ppid,user,etime,args -p "$(IFS=,; echo "${pids[*]}")" |
        tee -a "$LOG" || true
      kill -TERM "${pids[@]}" 2>/dev/null || true
      sleep 5
      raw=$(npu_pids)
      if [ -n "$raw" ]; then
        mapfile -t survivors <<<"$raw"
        say "cleanup round=$round KILL surviving NPU-holder PIDs: ${survivors[*]}"
        kill -KILL "${survivors[@]}" 2>/dev/null || true
      fi
    fi
    wait_idle && {
      say "NPUs idle after cleanup round=$round (max HBM $(hbm_max) MB)"
      return 0
    }
  done
  die "NPU holders did not clear (pids=$(npu_pids | tr '\n' ' '), max_hbm=$(hbm_max) MB)"
}

latest_ckpt() {
  find "$1" -maxdepth 1 -type d -name 'checkpoint-*' -print 2>/dev/null |
    sort -V | tail -1
}

ckpt_step() {
  tr '\n\r ' '   ' <"$1/trainer_state.json" 2>/dev/null |
    sed -n 's/.*"global_step"[ ]*:[ ]*\([0-9][0-9]*\).*/\1/p' |
    head -1
}

checkpoint_ok() {
  local out=$1 expected=$2 ck step
  ck=$(latest_ckpt "$out")
  [ -n "$ck" ] || return 1
  step=$(ckpt_step "$ck")
  [ "$step" = "$expected" ] || return 1
  [ -d "$ck/global_step$expected" ] || return 1
  [ -s "$ck/rng_state_0.pth" ] || return 1
  [ -s "$ck/scheduler.pt" ] || return 1
}

arm_dir() {
  local kind=$1 seed=$2 order=$3
  case "$kind" in
    cts) printf '%s/pt_cts196_mb12_ds42_s%s_o%s' "$CTS_RUNS" "$seed" "$order" ;;
    bf16) printf '%s/pt_bf16_mb12_2va_20261203_s%s_o%s' "$BF16_RUNS" "$seed" "$order" ;;
    holdout) printf '%s/pt_cts196_mb12_holdout_ds42_s%s_o%s' "$HOLDOUT_RUNS" "$seed" "$order" ;;
    *) return 2 ;;
  esac
}

job_label() {
  local kind=$1 seed=$2 order=$3
  printf '%s_s%s_o%s' "$kind" "$seed" "$order"
}

audit_existing_resume() {
  local kind=$1 seed=$2 order=$3 out=$4 pre=$5
  docker exec -w "$ROOT" "$CONTAINER" bash -lc '
    source /mnt/sfs_turbo/lmc/venv-hif8/bin/activate
    export PYTHONPATH=/mnt/sfs_turbo/lmc/DriveVLA-W0:/mnt/sfs_turbo/lmc/DriveVLA-W0/reference/Qwen2.5-VL/qwen-vl-finetune
    python - "$1" "$2" "$3" "$4" <<'"'"'PY'"'"'
import sys
import torch

pre, kind, seed, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
a = torch.load(pre, map_location="cpu", weights_only=False)
actual = vars(a)
checks = {
    "output_dir": out,
    "seed": seed,
    "data_seed": 42,
    "pair_order_seed": seed,
    "per_device_train_batch_size": 12,
    "gradient_accumulation_steps": 1,
    "learning_rate": 5e-5,
    "weight_decay": 0.1,
    "lr_scheduler_type": "cosine_with_min_lr",
    "lr_scheduler_kwargs": {"min_lr": 1e-6},
    "warmup_steps": 400,
    "max_steps": 8000,
    "bf16": True,
    "fp16": False,
    "tf32": False,
    "optim": "adamw_torch",
    "adam_beta1": 0.9,
    "adam_beta2": 0.95,
    "adam_epsilon": 1e-6,
    "max_grad_norm": 5.0,
    "save_strategy": "steps",
    "save_steps": 1000,
    "save_total_limit": 5,
    "eval_strategy": "no",
    "per_device_eval_batch_size": 6,
    "dataloader_num_workers": 12,
    "dataloader_pin_memory": False,
    "logging_steps": 1,
    "deepspeed": "scripts/sft/zero1.json",
}
bad = []
for key, want in checks.items():
    got = actual.get(key)
    if hasattr(got, "value"):
        got = got.value
    if isinstance(want, float):
        ok = got is not None and abs(float(got) - want) < 1e-15
    else:
        ok = got == want
    status = "OK" if ok else "MISMATCH"
    print(f"{key}: saved={got!r} expected={want!r} {status}")
    if not ok:
        bad.append(key)
status = "PASS" if not bad else "FAIL"
print(f"PRE_RESUME_STRUCTURAL_AUDIT={status} kind={kind} bad={bad}")
raise SystemExit(0 if not bad else 3)
PY
  ' _ "$pre" "$kind" "$seed" "$out"
}

compare_resume_args() {
  local tag=$1 pre=$2 cur=$3
  local report=$OPS/${tag}.args_compare.txt
  docker exec -w "$ROOT" "$CONTAINER" bash -lc '
    source /mnt/sfs_turbo/lmc/venv-hif8/bin/activate
    export PYTHONPATH=/mnt/sfs_turbo/lmc/DriveVLA-W0:/mnt/sfs_turbo/lmc/DriveVLA-W0/reference/Qwen2.5-VL/qwen-vl-finetune
    python - "$1" "$2" <<'"'"'PY'"'"'
import sys
import torch

pre_path, cur_path = sys.argv[1], sys.argv[2]
pre = vars(torch.load(pre_path, map_location="cpu", weights_only=False))
cur = vars(torch.load(cur_path, map_location="cpu", weights_only=False))
critical = [
    "output_dir", "seed", "data_seed", "pair_order_seed",
    "per_device_train_batch_size", "gradient_accumulation_steps",
    "learning_rate", "weight_decay", "lr_scheduler_type", "lr_scheduler_kwargs",
    "warmup_steps", "max_steps", "bf16", "fp16", "tf32", "optim",
    "adam_beta1", "adam_beta2", "adam_epsilon", "max_grad_norm",
    "save_strategy", "save_steps", "save_total_limit", "eval_strategy",
    "per_device_eval_batch_size", "dataloader_num_workers",
    "dataloader_pin_memory", "logging_steps", "deepspeed",
]
def norm(v):
    v = getattr(v, "value", v)
    if isinstance(v, float):
        return round(v, 16)
    return v
bad = []
for key in critical:
    a, b = norm(pre.get(key)), norm(cur.get(key))
    ok = a == b
    status = "OK" if ok else "MISMATCH"
    print(f"{key}: pre={a!r} post={b!r} {status}")
    if not ok:
        bad.append(key)
all_diffs = []
for key in sorted(set(pre) | set(cur)):
    if norm(pre.get(key)) != norm(cur.get(key)):
        all_diffs.append(key)
        print(f"NONCRITICAL_OR_OTHER_DIFF {key}: pre={norm(pre.get(key))!r} post={norm(cur.get(key))!r}")
status = "PASS" if not bad else "FAIL"
print(f"POST_RESUME_ARG_COMPARISON={status} critical_mismatches={bad}")
print(f"ALL_FIELD_DIFFS={all_diffs}")
raise SystemExit(0 if not bad else 4)
PY
  ' _ "$pre" "$cur" | tee -a "$report"

  {
    printf '\n### %s\n\n' "$tag"
    printf '```text\n'
    cat "$report"
    printf '```\n'
  } >>"$MANIFEST"
}

assert_resume_log_recipe() {
  local kind=$1 out=$2 seed=$3 expected_holdout=$4 log=$5
  grep -aq 'samples=768000' "$log" ||
    die "$(basename "$out") preflight: pair budget is not 768000 in $log"
  grep -aq "data_seed=42 model_seed=$seed" "$log" ||
    die "$(basename "$out") preflight: sampling seeds differ in $log"
  grep -aq "holdout_validation=$expected_holdout" "$log" ||
    die "$(basename "$out") preflight: holdout differs in $log"
  if [ "$kind" = cts ]; then
    grep -aq '量化 196 个 Linear' "$log" ||
      die "$(basename "$out") preflight: CTS did not quantize 196 Linears in $log"
  else
    grep -aq '未启用（bf16 基线臂）' "$log" ||
      die "$(basename "$out") preflight: BF16 baseline marker missing in $log"
  fi
}

preflight_resume() {
  local kind=$1 seed=$2 order=$3
  local out pre audit log
  out=$(arm_dir "$kind" "$seed" "$order")
  pre=$out/training_args.pre_resume.bin
  STAGE="preflight_$(job_label "$kind" "$seed" "$order")"

  [ -d "$out" ] || die "resume output missing: $out"
  checkpoint_ok "$out" 4000 ||
    die "structural checkpoint failure: $out is not checkpoint-4000 with optimizer/scheduler/rng"
  log=
  for candidate in "$out/train.log" "$out"/train.log.attempt-*; do
    [ -f "$candidate" ] || continue
    if grep -aq 'samples=768000' "$candidate" &&
       grep -aq "data_seed=42 model_seed=$seed" "$candidate" &&
       grep -aq 'holdout_validation=False' "$candidate"; then
      if { [ "$kind" = cts ] && grep -aq '量化 196 个 Linear' "$candidate"; } ||
         { [ "$kind" = bf16 ] && grep -aq '未启用（bf16 基线臂）' "$candidate"; }; then
        log=$candidate
        break
      fi
    fi
  done
  [ -n "$log" ] || die "no preserved log contains the saved $kind recipe for $out"
  assert_resume_log_recipe "$kind" "$out" "$seed" False "$log"
  say "$(basename "$out") saved recipe evidence: $log"

  if [ ! -s "$pre" ]; then
    cp -p "$out/training_args.bin" "$pre" ||
      die "could not back up $out/training_args.bin"
  fi
  audit=$OPS/$(job_label "$kind" "$seed" "$order").pre_resume_audit.txt
  audit_existing_resume "$kind" "$seed" "$order" "$out" "$pre" |
    tee "$audit"
  [ "${PIPESTATUS[0]}" -eq 0 ] ||
    die "pre-resume training_args structural audit failed for $out"
  sha256sum "$pre" "$out/training_args.bin" | tee -a "$audit"
}

prepare_resume() {
  local kind=$1 seed=$2 order=$3
  local out stamp
  out=$(arm_dir "$kind" "$seed" "$order")
  preflight_resume "$kind" "$seed" "$order"
  stamp="$out/train.log.attempt-$(date '+%Y%m%d_%H%M%S')"
  [ ! -f "$out/train.log" ] || mv "$out/train.log" "$stamp"
  say "preserved prior attempt log: $stamp"
}

training_env() {
  local kind=$1 seed=$2 order=$3 out=$4
  local eval_strategy=no eval_bs=6 holdout=0 hif8=cts ignore=lm_head
  if [ "$kind" = bf16 ]; then
    hif8=
  fi
  if [ "$kind" = holdout ]; then
    holdout=1
    eval_strategy=steps
    eval_bs=1
  fi
  printf '%s\n' \
    MODEL="$MODEL" GC=False NPROC=8 LOGSTEP=1 DATALOADER_PIN_MEMORY=False \
    SAVE_STRATEGY=steps SAVE_STEPS=1000 SAVE_TOTAL_LIMIT=5 \
    PAIR_SAMPLING=1 DATA_SEED=42 PAIR_SAMPLING_MODE=disjoint_2va \
    STEPS=8000 BS=12 GA=1 SEED="$seed" ORDER_SEED="$order" \
    NUPLAN_PAIR_SAMPLES=768000 \
    HIF8="$hif8" HIF8_IGNORE="$ignore" \
    HIF8_DTS_STATIC= HIF8_DTS_HISTORY= HIF8_DTS_ALGO= \
    HIF8_DTS_STAT= HIF8_DTS_STAT_N= HIF8_DTS_STAT_ROLES= \
    NUPLAN_HOLDOUT_VALIDATION="$holdout" \
    NUPLAN_VALIDATION_LOG_FRACTION=0.05 \
    NUPLAN_VALIDATION_SEED=20261127 \
    NUPLAN_VALIDATION_PAIRS=4096 \
    EVAL_STRATEGY="$eval_strategy" EVAL_BS="$eval_bs" EVAL_STEPS=500 \
    OUT="$out" PORT="$PORT" HCCL_RANGE="$HCCL"
}

start_check() {
  local kind=$1 seed=$2 order=$3 out=$4 run_pid=$5
  local tag deadline
  tag=$(job_label "$kind" "$seed" "$order")
  deadline=$(( $(date +%s) + 5400 ))
  STAGE="start_check_$tag"
  while [ "$(date +%s)" -lt "$deadline" ]; do
    if ! kill -0 "$run_pid" 2>/dev/null; then
      say "$tag process exited before start check completed"
      return 1
    fi
    if [ "$kind" = holdout ]; then
      if grep -aq 'Starting training from scratch...' "$out/train.log" 2>/dev/null &&
         grep -aqE '(^|[^0-9])1/8000' "$out/train.log" 2>/dev/null &&
         grep -aq 'samples=768000' "$out/train.log" 2>/dev/null &&
         grep -aq '量化 196 个 Linear' "$out/train.log" 2>/dev/null; then
        printf 'node=%s job=%s stage=step_1_of_8000 time=%s\n' \
          "$NODE" "$tag" "$(date '+%F %T %Z')" >"$OPS/${NODE}_START_OK"
        say "$tag START PASS: scratch, step 1/8000, CTS-196, samples=768000"
        return 0
      fi
    else
      if grep -aq 'Checkpoint found, resuming training...' "$out/train.log" 2>/dev/null &&
         grep -aqE '(^|[^0-9])4001/8000' "$out/train.log" 2>/dev/null; then
        printf 'node=%s job=%s stage=step_4001_of_8000 time=%s\n' \
          "$NODE" "$tag" "$(date '+%F %T %Z')" >"$OPS/${NODE}_START_OK"
        say "$tag START PASS: checkpoint found, step 4001/8000"
        compare_resume_args "$tag" \
          "$out/training_args.pre_resume.bin" "$out/training_args.bin" ||
          die "$tag post-resume training_args comparison failed"
        say "$tag post-resume training_args comparison PASS"
        return 0
      fi
    fi
    sleep 10
  done
  return 1
}

run_job() {
  local kind=$1 seed=$2 order=$3
  local tag out ex samples ck run_pid rc precision
  tag=$(job_label "$kind" "$seed" "$order")
  out=$(arm_dir "$kind" "$seed" "$order")
  STAGE="run_$tag"

  if checkpoint_ok "$out" 8000; then
    ex=$(grep -aoE 'TRAIN_EXIT=[0-9]+' "$out/train.log" 2>/dev/null | tail -1)
    if [ "$ex" = TRAIN_EXIT=0 ]; then
      say "$tag already complete at checkpoint-8000; skipping"
      return 0
    fi
  fi

  if [ "$kind" = holdout ]; then
    if [ -e "$out" ] && [ -n "$(latest_ckpt "$out")" ]; then
      prepare_resume "$kind" "$seed" "$order"
    elif [ -e "$out" ]; then
      die "holdout output exists without checkpoint: $out"
    fi
    [ "$(occupied_cards)" -eq 0 ] || reclaim_npu_holders
    say ">>> $tag fresh holdout-ON CTS-196, 8000 steps"
  else
    prepare_resume "$kind" "$seed" "$order"
    [ "$(occupied_cards)" -eq 0 ] || reclaim_npu_holders
    say ">>> $tag RESUME checkpoint-4000 -> 8000"
  fi

  local -a envs=()
  mapfile -t envs < <(training_env "$kind" "$seed" "$order" "$out")
  docker exec -w "$ROOT" "$CONTAINER" env "${envs[@]}" \
    bash tools/zyc/run_stage1_pretrain_seed.sh \
    >"$OPS/$tag.run.out" 2>&1 &
  run_pid=$!
  say "$tag detached trainer process pid=$run_pid; train.log=$out/train.log"

  start_check "$kind" "$seed" "$order" "$out" "$run_pid" ||
    die "$tag did not pass start checks; trainer pid=$run_pid was left intact"

  wait "$run_pid"
  rc=$?
  ex=$(grep -aoE 'TRAIN_EXIT=[0-9]+' "$out/train.log" 2>/dev/null | tail -1)
  samples=$(grep -aoE 'samples=[0-9]+' "$out/train.log" 2>/dev/null | head -1)
  ck=$(latest_ckpt "$out")
  say "$tag finished rc=$rc exit=${ex:-missing} ${samples:-samples=missing} latest=$(basename "${ck:-none}")"
  [ "$rc" -eq 0 ] || die "$tag trainer rc=$rc"
  [ "$ex" = TRAIN_EXIT=0 ] || die "$tag did not finish cleanly"
  [ "$samples" = samples=768000 ] || die "$tag pair budget assertion failed"
  checkpoint_ok "$out" 8000 || die "$tag did not leave checkpoint-8000"
  if [ "$kind" = cts ] || [ "$kind" = holdout ]; then
    precision=$(grep -ac '量化 196 个 Linear' "$out/train.log" 2>/dev/null || true)
    [ "$precision" -ge 1 ] || die "$tag did not log CTS-196"
  else
    precision=$(grep -ac '未启用（bf16 基线臂）' "$out/train.log" 2>/dev/null || true)
    [ "$precision" -ge 1 ] || die "$tag did not log BF16 baseline"
  fi
  if [ "$kind" = holdout ]; then
    grep -aq 'holdout_validation=True.*val_pairs=4096' "$out/train.log" ||
      die "$tag did not enable holdout validation with 4096 pairs"
  fi
  wait_idle || say "warning: NPUs still busy after $tag"
  say "$tag COMPLETE: checkpoint-8000, recipe assertions PASS"
}

defer_a52_bf16_if_needed() {
  local cutoff_epoch now
  cutoff_epoch=$(date -d '2026-12-05 05:40:00' +%s)
  now=$(date +%s)
  if [ "$now" -le "$cutoff_epoch" ] && [ "$(occupied_cards)" -eq 0 ]; then
    say "a52 holdout finished before 05:40 and NPUs are idle; starting BF16 s44"
    run_job bf16 44 44
  else
    {
      printf 'node=a52 time=%s reason=a52_bf16_s44_deferred\n' "$(date '+%F %T %Z')"
      printf 'holdout_finished=%s npus_idle=%s cutoff=2026-12-05_05:40_CST\n' \
        "$(date '+%F %T %Z')" "$(occupied_cards)"
      printf 'append_to=a51_after_assigned_jobs\n'
    } >"$OPS/a52_DEFERRED_BF16_S44"
    say "a52 BF16 s44 DEFERRED; marker written for a51 append"
  fi
}

rm -f "$OPS/${NODE}_NEEDS_ATTENTION" "$OPS/${NODE}_START_OK"
printf '# Resume recipe comparison manifest - %s\n\n' "$NODE" >"$MANIFEST"
say "===== QUEUE START node=$NODE port=$PORT hccl=$HCCL ====="
say "guard=only NPU-holder PIDs may be reclaimed; containers are never touched"
say "initial max HBM=$(hbm_max) MB, occupied_cards=$(occupied_cards)"

if [ "${PREFLIGHT_ALL:-0}" = 1 ]; then
  say "===== PREFLIGHT ALL SIX RESUMES (no cleanup, no trainer) ====="
  for seed in 42 43 44; do
    preflight_resume cts "$seed" "$seed"
    preflight_resume bf16 "$seed" "$seed"
  done
  say "===== PREFLIGHT ALL SIX RESUMES PASS ====="
  exit 0
fi

case "$NODE" in
  a52)
    say "plan: holdout s44/o44 -> [BF16 s44/o44 iff finish by 05:40]"
    run_job holdout 44 44
    defer_a52_bf16_if_needed
    ;;
  a53)
    say "plan: CTS resume s42/o42 -> BF16 resume s42/o42 -> holdout s42/o42 -> BF16 resume s43/o43"
    run_job cts 42 42
    run_job bf16 42 42
    run_job holdout 42 42
    run_job bf16 43 43
    ;;
  a51)
    say "plan: CTS resume s43/o43 -> holdout s43/o43 -> CTS resume s44/o44 -> [BF16 s44/o44 iff a52 deferred]"
    run_job cts 43 43
    run_job holdout 43 43
    run_job cts 44 44
    if [ -e "$OPS/a52_DEFERRED_BF16_S44" ]; then
      say "a52 defer marker found; appending BF16 s44/o44 to a51"
      run_job bf16 44 44
    else
      say "no a52 defer marker; BF16 s44 remains assigned to a52"
    fi
    ;;
esac

STAGE=done
say "===== QUEUE COMPLETE node=$NODE ====="
printf 'node=%s queue=COMPLETE time=%s\n' "$NODE" "$(date '+%F %T %Z')" \
  >"$OPS/${NODE}_QUEUE_COMPLETE"
