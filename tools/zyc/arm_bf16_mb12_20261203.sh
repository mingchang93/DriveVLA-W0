#!/usr/bin/env bash
# 2026-12-03 night queue: BF16 mb 12 x 8 = gbs 96, first 4k steps of the 8k
# cosine.  One arm per node, matched to the CTS mb12 cells s42_o42 / s43_o43 /
# s44_o44 so P2 has a BF16 step-4000 checkpoint for every CTS checkpoint.
#
#   bash arm_bf16_mb12_20261203.sh <a51|a52|a53>
#
# Armed at TARGET_AT (default 2026-12-03 01:30 CST).  The 30 min delay is the
# tenant buffer requested on 2026-12-02.  At TARGET_AT it kills the PIDs holding
# NPUs (TERM then KILL) and never touches a container.
set -uo pipefail
export TZ=Asia/Shanghai

NODE=${1:?usage: arm_bf16_mb12_20261203.sh <a51|a52|a53>}
TARGET_AT=${TARGET_AT:-2026-12-03 03:30:00}
TAGDATE=20261203

ROOT=/mnt/sfs_turbo/lmc/DriveVLA-W0
OPS=/mnt/sfs_turbo/lmc/ops_bf16mb12_${TAGDATE}
RUNS=/mnt/sfs_turbo/lmc/runs/bf16mb12_${TAGDATE}
LOG=$OPS/$NODE.log
MODEL=/mnt/sfs_turbo/models/Qwen3-VL-2B-Instruct
BASE=/mnt/sfs_turbo/models/Qwen3-VL-2B-Instruct

case "$NODE" in
  a51) PORT=26851; HCCL=29700-29799 ;;
  a52) PORT=26852; HCCL=29100-29199 ;;
  a53) PORT=26853; HCCL=29300-29399 ;;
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

latest_ckpt() { ls -d "$1"/checkpoint-* 2>/dev/null | sort -V | tail -1; }

ckpt_step() {
  sed -n 's/.*"global_step": *\([0-9][0-9]*\).*/\1/p' \
    "$1/trainer_state.json" 2>/dev/null | head -1
}

arm_ok() {
  local out=$1 c step
  c=$(latest_ckpt "$out")
  [ -n "$c" ] || return 1
  step=$(ckpt_step "$c")
  [ "$step" = "4000" ] || return 1
  [ -d "$c/global_step4000" ] || return 1
  [ -s "$c/rng_state_0.pth" ] || return 1
  return 0
}

run_arm() {  # $1=model seed $2=order seed
  local s=$1
  local o=$2
  local tag="bf16_mb12_2va_${TAGDATE}_s${s}_o${o}"
  local out=$RUNS/pt_$tag
  local ex samples bf16
  STAGE="pt_$tag"

  if [ -e "$out" ]; then
    if arm_ok "$out"; then
      ex=$(grep -aoE 'TRAIN_EXIT=[0-9]+' "$out/train.log" 2>/dev/null | tail -1)
      if [ "$ex" = "TRAIN_EXIT=0" ]; then
        say "$tag already complete; skipping"
        return 0
      fi
      say "$tag checkpoint-4000 complete, root export missing; keeping checkpoint"
      return 0
    fi
    if compgen -G "$out/checkpoint-*" >/dev/null; then
      [ ! -f "$out/train.log" ] ||
        mv "$out/train.log" "$out/train.log.attempt-$(date '+%Y%m%d_%H%M%S')"
      say "$tag incomplete; resuming from $(basename "$(latest_ckpt "$out")")"
    else
      die "output exists without checkpoint: $out"
    fi
  fi

  [ "$(occupied)" -eq 0 ] || { say "NPUs occupied; reclaiming"; kill_npu_holders; }
  say ">>> $tag  SEED=$s ORDER_SEED=$o  mb12 gbs96 first 4k of 8k"
  docker exec -w "$ROOT" zyc-w0 env \
    MODEL="$MODEL" GC=False NPROC=8 LOGSTEP=1 DATALOADER_PIN_MEMORY=False \
    SAVE_STRATEGY=steps SAVE_STEPS=1000 \
    PAIR_SAMPLING=1 DATA_SEED=42 PAIR_SAMPLING_MODE=disjoint_2va \
    HIF8= HIF8_DTS_STATIC= HIF8_DTS_HISTORY= HIF8_DTS_ALGO= \
    HIF8_DTS_STAT= HIF8_DTS_STAT_N= HIF8_DTS_STAT_ROLES= \
    STEPS=8000 STOP_AT_STEP=4000 BS=12 GA=1 SEED="$s" ORDER_SEED="$o" \
    NUPLAN_PAIR_SAMPLES=768000 \
    OUT="$out" PORT="$PORT" HCCL_RANGE="$HCCL" \
    bash tools/zyc/run_stage1_pretrain_seed.sh >"$OPS/$tag.out" 2>&1
  local rc=$?

  ex=$(grep -aoE 'TRAIN_EXIT=[0-9]+' "$out/train.log" 2>/dev/null | tail -1)
  samples=$(grep -aoE "samples=[0-9]+" "$out/train.log" 2>/dev/null | head -1)
  bf16=$(grep -ac '未启用（bf16 基线臂）' "$out/train.log" 2>/dev/null || true)
  say "$tag exit=$ex $samples bf16_lines=$bf16 latest=$(basename "$(latest_ckpt "$out")" 2>/dev/null)"
  [ "$rc" -eq 0 ] || die "$tag trainer rc=$rc"
  [ "$ex" = "TRAIN_EXIT=0" ] || die "$tag training failed ($ex)"
  [ "$samples" = "samples=768000" ] ||
    die "$tag pair budget $samples, expected samples=768000"
  [ "$bf16" -ge 1 ] || die "$tag did not log the bf16 baseline"
  arm_ok "$out" || die "$tag missing complete checkpoint-4000"
  for f in preprocessor_config.json video_preprocessor_config.json \
           chat_template.json configuration.json; do
    [ -e "$out/checkpoint-4000/$f" ] ||
      cp "$BASE/$f" "$out/checkpoint-4000/$f" 2>/dev/null || true
  done
  for _ in $(seq 1 60); do
    [ "$(occupied)" -eq 0 ] && break
    sleep 2
  done
  [ "$(occupied)" -eq 0 ] || say "warning: NPUs still busy after $tag"
  say "$tag complete; checkpoint-4000 at $out/checkpoint-4000"
}

case "$NODE" in
  # Seed 42 gets the free node (a53); the two occupied nodes carry 43/44 and
  # may spend time in cleanup without delaying the priority pair.
  a51) SEED=43; ORDER=43 ;;
  a52) SEED=44; ORDER=44 ;;
  a53) SEED=42; ORDER=42 ;;
  *) die "no BF16 arm for $NODE" ;;
esac

mkdir "$OPS/.$NODE.lock" 2>/dev/null || die "already armed: $OPS/.$NODE.lock"
trap 'rmdir "$OPS/.$NODE.lock" 2>/dev/null' EXIT
rm -f "$OPS/${NODE}_NEEDS_ATTENTION"

say "===== ARMED node=$NODE target=$TARGET_AT ====="
say "plan: bf16 mb12 s${SEED}_o${ORDER}"
say "HBM used max now: $(hbm_max) MB (threshold ${FREE_HBM_MB:-8000})"
ensure_target_time
kill_npu_holders
run_arm "$SEED" "$ORDER"
STAGE=done
say "===== COMPLETE node=$NODE ====="
