#!/usr/bin/env bash
# Queue all three HiF8 DTS-168 interval-10 SFT + full-eval arms on a51.
#
# At 17:00 CST, terminate NPU-holder PIDs only. Containers are untouched.
# For seeds 42/43/44, wait until that seed's new HiF8 DTS-196 interval-200
# disjoint-2VA nuPlan pretrain lands, then run:
#   SFT 4,000 from that checkpoint -> full navtest evaluation.
set -uo pipefail
export TZ=Asia/Shanghai

TARGET_AT=${TARGET_AT:-2026-11-29 17:00:00}
DATE_TAG=20261129
DATA_SEED=42
NODE=a51

W=/mnt/sfs_turbo/zyc/drivevla-w0-zyc
OPS=$W/ops
RUNS=$W/runs
LOG=$OPS/queue_dts196i200pt_dts168i10sft_a51_${DATE_TAG}.log
ATTENTION=$OPS/queue_dts196i200pt_dts168i10sft_a51_${DATE_TAG}_NEEDS_ATTENTION
LOCKDIR=$OPS/.queue_dts196i200pt_dts168i10sft_a51_${DATE_TAG}.lockdir
RUNNER=$OPS/run_hif8_168_i10_from_196pt_disjoint2va_20261129.sh

mkdir -p "$OPS" "$RUNS"

say() {
  printf '[%s] [%s] %s\n' "$(date '+%F %T %Z')" "$NODE" "$*" | tee -a "$LOG"
}

die() {
  say "!! FAILED: $*"
  printf 'node=%s stage=%s time=%s\n%s\n' \
    "$NODE" "${CURRENT_STAGE:-startup}" "$(date '+%F %T %Z')" "$*" >"$ATTENTION"
  say "STATUS=A51_DTS168_I10_FROM_196PT_FAILED"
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
  say "target reached; starting a51 NPU-holder cleanup"
}

kill_npu_holders() {
  local round pids_raw remaining i
  local -a pids=() remaining=()

  CURRENT_STAGE=cleanup
  for round in $(seq 1 12); do
    pids_raw=$(npu_pids)
    if [ -z "$pids_raw" ]; then
      say "a51 NPUs are free; no holder PIDs remain"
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
        say "a51 NPUs cleared after cleanup round=$round"
        return 0
      }
      sleep 2
    done
  done

  die "a51 NPU holders survived targeted TERM/KILL cleanup: $(npu_pids | tr '\n' ' ')"
}

pretrain_dir() {
  printf '%s/pt_dts196_i200_disjoint2va_%s_s%s\n' "$RUNS" "$DATE_TAG" "$1"
}

source_attention() {
  case "$1" in
    42) printf '%s/%s_a52_NEEDS_ATTENTION\n' "$OPS" "dts196_i200_disjoint2va_${DATE_TAG}_s42" ;;
    43) printf '%s/%s_a53_NEEDS_ATTENTION\n' "$OPS" "dts196_i200_disjoint2va_${DATE_TAG}_s43" ;;
    44) printf '%s/%s_a54_NEEDS_ATTENTION\n' "$OPS" "dts196_i200_disjoint2va_${DATE_TAG}_s44" ;;
  esac
}

pretrain_state() {
  local seed=$1 pt log ex steps
  pt=$(pretrain_dir "$seed")
  log=$pt/train.log
  [ -s "$log" ] || {
    echo missing
    return
  }
  ex=$(grep -aoE 'TRAIN_EXIT=[0-9]+' "$log" 2>/dev/null | tail -1 || true)
  steps=$(tr -d '\r' <"$log" 2>/dev/null | grep -c learning_rate || true)
  if [ "$ex" = "TRAIN_EXIT=0" ] && [ "$steps" = "8000" ]; then
    echo done
  elif [ -n "$ex" ]; then
    echo failed
  else
    echo "running:$steps"
  fi
}

wait_for_pretrain() {
  local seed=$1 pt state tick=0 attention
  pt=$(pretrain_dir "$seed")
  attention=$(source_attention "$seed")
  CURRENT_STAGE="wait-pretrain-s$seed"
  say "waiting for completed 196/i200 pretrain: $pt"
  while :; do
    if [ -e "$attention" ]; then
      tail -n 20 "$attention" 2>/dev/null | tee -a "$LOG"
      die "source pretrain s$seed needs attention: $attention"
    fi
    state=$(pretrain_state "$seed")
    case "$state" in
      done)
        say "source pretrain s$seed is complete"
        return 0
        ;;
      failed)
        tail -n 40 "$pt/train.log" 2>/dev/null | sed 's/^/      /' | tee -a "$LOG"
        die "source pretrain s$seed exited unsuccessfully"
        ;;
    esac
    tick=$((tick + 1))
    if [ $((tick % 30)) -eq 1 ]; then
      say "source pretrain s$seed state=$state"
    fi
    sleep 60
  done
}

preflight_static() {
  local current_host root_commit f
  CURRENT_STAGE=preflight
  current_host=$(hostname -s)
  [ "$current_host" = "liteserver-a5-00001" ] ||
    die "node mismatch: expected a51 host liteserver-a5-00001, got $current_host"
  for f in "$RUNNER" \
           /mnt/sfs_turbo/zyc/drivevla-w0-zyc/ckcheck.py \
           /mnt/sfs_turbo/lmc/DriveVLA-W0/tools/zyc/run_sft_navsim.sh \
           /mnt/sfs_turbo/zjj/datasets/DriveVLA-W0/navsim_emu_vla_256_144_trainval_pre_1s.pkl; do
    [ -s "$f" ] || die "missing file: $f"
  done
  docker ps --format '{{.Names}}' | grep -qx zyc-w0 ||
    die "container zyc-w0 is not running; containers must not be created or restarted"
  root_commit=$(git -C /mnt/sfs_turbo/lmc/DriveVLA-W0 rev-parse HEAD)
  [ "${root_commit:0:7}" = "2060607" ] ||
    die "unexpected source checkout at $root_commit; expected 2060607"
  [ -z "$(git -C /mnt/sfs_turbo/lmc/DriveVLA-W0 status --porcelain --untracked-files=no)" ] ||
    die "source checkout has tracked modifications"
  say "preflight OK; source commit=$root_commit"
}

mkdir "$LOCKDIR" 2>/dev/null || die "queue lock exists: $LOCKDIR"
trap 'rm -f "$LOCKDIR/owner"; rmdir "$LOCKDIR" 2>/dev/null' EXIT
printf 'host=%s node=%s launcher_pid=%s started=%s\n' \
  "$(hostname -s)" "$NODE" "$$" "$(date '+%F %T %Z')" >"$LOCKDIR/owner"
rm -f "$ATTENTION"

say "===== ARMED: a51 sequential HiF8 DTS-168 i10 SFT/eval queue from three new 196/i200 pretrains ====="
ensure_target_time
kill_npu_holders
preflight_static

for seed in 42 43 44; do
  wait_for_pretrain "$seed"
  CURRENT_STAGE="sft-eval-s$seed"
  say ">>> starting DTS-168 i10 SFT + full eval for data_seed=$DATA_SEED model_seed=$seed"
  WAIT_FREE_ROUNDS=720 bash "$RUNNER" "$seed" "$NODE"
  rc=$?
  [ "$rc" -eq 0 ] || die "s$seed SFT/eval launcher exited rc=$rc; inspect its log and attention marker"
  say "<<< completed DTS-168 i10 SFT + full eval for seed=$seed"
done

CURRENT_STAGE=done
say "===== COMPLETE: all three a51 DTS-168 i10 SFT and 12,146-scene full evals ====="
say "STATUS=A51_DTS168_I10_FROM_196PT_QUEUE_DONE"
