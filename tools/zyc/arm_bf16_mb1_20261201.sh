#!/usr/bin/env bash
# 2026-12-01 midday queue: BF16 at mb 1 x 8 (gbs 8), the missing control for the
# MBS1 CTS arms. Pretrain only.
#
#   bash arm_bf16_mb1_20261201.sh <a53|a54>
#
# Armed at TARGET_AT (default 2026-12-01 12:10 CST). At that instant it kills the
# PIDs holding NPUs (TERM, then KILL survivors) and never touches a container.
#
# Recipe is the CTS arms' recipe with HiF8 switched off, so the two families are
# comparable step for step: disjoint_2va, data_seed=42, mb 1 x 8 = gbs 8,
# STEPS=8000 + STOP_AT_STEP=4000 (4,000 steps on the 8k LR schedule), pair
# budget 64,000, checkpoints every 1,000.
set -uo pipefail
export TZ=Asia/Shanghai

NODE=${1:?usage: arm_bf16_mb1_20261201.sh <a53|a54>}
TARGET_AT=${TARGET_AT:-2026-12-01 12:10:00}
TAGDATE=20261201

ROOT=/mnt/sfs_turbo/lmc/DriveVLA-W0
OPS=/mnt/sfs_turbo/lmc/ops_bf16mb1_${TAGDATE}
RUNS=/mnt/sfs_turbo/lmc/runs/bf16mb1_${TAGDATE}
LOG=$OPS/$NODE.log
MODEL=/mnt/sfs_turbo/models/Qwen3-VL-2B-Instruct

case "$NODE" in
  a53) PORT=26843; HCCL=29200-29299 ;;
  a54) PORT=26844; HCCL=29400-29499 ;;
  *) echo "unsupported node: $NODE" >&2; exit 2 ;;
esac

mkdir -p "$OPS" "$RUNS"

say() { printf '[%s] [%s] %s\n' "$(date '+%F %T %Z')" "$NODE" "$*" | tee -a "$LOG"; }
die() {
  say "!! FAILED: $*"
  printf 'node=%s stage=%s time=%s\n%s\n' "$NODE" "${STAGE:-startup}" \
    "$(date '+%F %T %Z')" "$*" >"$OPS/${NODE}_NEEDS_ATTENTION"
  exit 1
}
STAGE=startup

npu_pids() {
  # 这版驱动的主表不列进程，只在 -t proc-mem 里列（2026-11-30 实测）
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

ensure_target_time() {
  local target_epoch now remaining
  target_epoch=$(date -d "$TARGET_AT" +%s) || die "invalid TARGET_AT=$TARGET_AT"
  say "armed for $(date -d "@$target_epoch" '+%F %T %Z')"
  while :; do
    now=$(date +%s)
    [ "$now" -ge "$target_epoch" ] && break
    remaining=$((target_epoch - now))
    if [ "$remaining" -gt 60 ]; then sleep 60; else sleep "$remaining"; fi
  done
  say "target reached; starting NPU-holder cleanup"
}

kill_npu_holders() {
  local round pids_raw i
  local -a pids=() remaining=()
  STAGE=cleanup
  for round in $(seq 1 12); do
    pids_raw=$(npu_pids)
    if [ -z "$pids_raw" ]; then say "NPUs are free; no holder PIDs remain"; return 0; fi
    mapfile -t pids <<<"$pids_raw"
    say "cleanup round=$round TERM NPU-holder PIDs: ${pids[*]}"
    ps -o pid,ppid,user,etime,args -p "$(IFS=,; echo "${pids[*]}")" | tee -a "$LOG" || true
    kill -TERM "${pids[@]}" 2>/dev/null || true
    sleep 5
    mapfile -t remaining < <(npu_pids)
    if [ "${#remaining[@]}" -gt 0 ]; then
      say "cleanup round=$round KILL survivors: ${remaining[*]}"
      kill -KILL "${remaining[@]}" 2>/dev/null || true
    fi
    for i in $(seq 1 20); do
      [ "$(occupied)" -eq 0 ] && { say "NPUs cleared after round=$round"; return 0; }
      sleep 2
    done
  done
  die "NPU holders survived cleanup: $(npu_pids | tr '\n' ' ')"
}

pretrain() {   # $1=tag $2=expect_steps $3=expect_samples, then KEY=VALUE...
  local tag=$1 expect_steps=$2 expect_samples=$3; shift 3
  local out=$RUNS/pt_$tag
  local ex steps
  local -a e=(
    MODEL="$MODEL" GC=False NPROC=8 LOGSTEP=1 DATALOADER_PIN_MEMORY=False
    SAVE_STRATEGY=steps SAVE_STEPS=1000
    PAIR_SAMPLING=1 DATA_SEED=42 PAIR_SAMPLING_MODE=disjoint_2va
    HIF8= HIF8_DTS_STATIC= HIF8_DTS_HISTORY= HIF8_DTS_ALGO=
    HIF8_DTS_STAT= HIF8_DTS_STAT_N= HIF8_DTS_STAT_ROLES=
    OUT="$out" PORT="$PORT" HCCL_RANGE="$HCCL"
  )
  e+=("$@")

  STAGE="pt_$tag"
  if [ -e "$out" ]; then
    ex=$(grep -aoE 'TRAIN_EXIT=[0-9]+' "$out/train.log" 2>/dev/null | tail -1 || true)
    steps=$(tr -d '\r' <"$out/train.log" 2>/dev/null | grep -c learning_rate || true)
    if [ "$ex" = "TRAIN_EXIT=0" ] && [ "$steps" = "$expect_steps" ]; then
      say "$tag already completed ($steps steps); skipping"
      return 0
    fi
    if compgen -G "$out/checkpoint-*" >/dev/null; then
      [ ! -f "$out/train.log" ] ||
        mv "$out/train.log" "$out/train.log.attempt-$(date '+%Y%m%d_%H%M%S')"
      say "$tag resuming from latest checkpoint in $out"
    else
      die "output exists without a resumable checkpoint: $out"
    fi
  fi
  [ "$(occupied)" -eq 0 ] || die "NPUs occupied before $tag: $(npu_pids | tr '\n' ' ')"
  say ">>> $tag  ($*)"
  docker exec -w "$ROOT" zyc-w0 env "${e[@]}" \
    bash tools/zyc/run_stage1_pretrain_seed.sh >"$OPS/$tag.out" 2>&1
  local rc=$?

  local samples quant bf16
  ex=$(grep -aoE 'TRAIN_EXIT=[0-9]+' "$out/train.log" | tail -1)
  steps=$(grep -ac learning_rate "$out/train.log")
  samples=$(grep -aoE "samples=[0-9]+" "$out/train.log" | head -1)
  quant=$(grep -ac '\[HiF8\] 模式' "$out/train.log" || true)
  bf16=$(grep -ac '未启用（bf16 基线臂）' "$out/train.log" || true)
  say "$tag exit=$ex steps=$steps $samples hif8_lines=$quant bf16_line=$bf16"
  [ "$rc" -eq 0 ] || die "$tag trainer rc=$rc"
  [ "$ex" = "TRAIN_EXIT=0" ] || die "$tag training failed"
  [ "$steps" = "$expect_steps" ] || die "$tag reached $steps steps, expected $expect_steps"
  [ "$samples" = "samples=$expect_samples" ] ||
    die "$tag pair budget $samples, expected samples=$expect_samples"
  [ "$quant" -eq 0 ] || die "$tag unexpectedly logged a HiF8 mode"
  [ "$bf16" -ge 1 ] || die "$tag did not log the bf16 baseline line"
  for _ in $(seq 1 60); do
    [ "$(occupied)" -eq 0 ] && break
    sleep 2
  done
  [ "$(occupied)" -eq 0 ] || die "NPUs still occupied after $tag"
}

arm_bf16() {   # $1=seed ; bf16, mb1 x 8, first 4k steps of the 8k schedule
  local s=$1
  pretrain "bf16_mb1_2va_${TAGDATE}_s$s" 4000 64000 \
    STEPS=8000 STOP_AT_STEP=4000 BS=1 GA=1 SEED="$s"
}

case "$NODE" in
  a53) plan=(42 43) ;;
  a54) plan=(44) ;;
esac

mkdir "$OPS/.$NODE.lock" 2>/dev/null || die "already armed: $OPS/.$NODE.lock"
trap 'rmdir "$OPS/.$NODE.lock" 2>/dev/null' EXIT
rm -f "$OPS/${NODE}_NEEDS_ATTENTION"

say "===== ARMED node=$NODE target=$TARGET_AT ====="
say "plan: bf16_mb1 seed(s) ${plan[*]}"
say "HBM used max now: $(hbm_max) MB (threshold ${FREE_HBM_MB:-8000})"
ensure_target_time
kill_npu_holders

for s in "${plan[@]}"; do arm_bf16 "$s"; done

STAGE=done
say "===== COMPLETE node=$NODE ====="
