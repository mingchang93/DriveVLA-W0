#!/usr/bin/env bash
# Grouped-order 6-seed matrix, 2026-12-09 (a51, a52, a54).
#
# a51: CTS s42, CTS s44          a52: CTS s45, BF16 s42
# a53: BF16 s44, BF16 s45       a54: BF16 s47, BF16 s50
#
# 8 arms x (2h51 CTS / 2h46 BF16) = 22h23 of node time, 2 arms per node. Each
# node then scores its share of the 18 zero-shot evals (run_grouped6_node.sh).
#
# Completes the grouped side of the 42/44/45 (good) and 47/50 (bad) seed pairs;
# s43 is already done in grouped_20261208. These nodes are NOT reserved, so the
# queue waits for idle cards and never kills an NPU holder.
#
# Every arm uses the same 768,000-window disjoint-2VA pool and data_seed=42.
# The first 384,000 windows are scene-grouped into 12-window micro-batches with
# at most two scenes per block. The rest of the fixed order is unchanged.
set -uo pipefail
export TZ=Asia/Shanghai

NODE=${1:?usage: queue_grouped6_20261209.sh <a51|a52|a53|a54>}
TARGET_AT=${TARGET_AT:-}

ROOT=/mnt/sfs_turbo/lmc/DriveVLA-W0
OPS=/mnt/sfs_turbo/lmc/ops_grouped6_20261209
RUNS=/mnt/sfs_turbo/lmc/runs/grouped6_20261209
MODEL=/mnt/sfs_turbo/models/Qwen3-VL-2B-Instruct
LOG=$OPS/$NODE.queue.log

mkdir -p "$OPS" "$RUNS"
case "$NODE" in
  a51) PORT=27841; HCCL=28600-28699 ;;
  a52) PORT=27842; HCCL=28800-28899 ;;
  a53) PORT=27844; HCCL=29000-29099 ;;
  a54) PORT=27843; HCCL=28900-28999 ;;
  *) echo "unsupported node: $NODE" >&2; exit 2 ;;
esac

say() {
  printf '[%s] [%s] %s\n' "$(date '+%F %T %Z')" "$NODE" "$*" |
    tee -a "$LOG"
}

die() {
  say "!! FAILED: $*"
  printf 'node=%s stage=%s time=%s\n%s\n' \
    "$NODE" "${STAGE:-startup}" "$(date '+%F %T %Z')" "$*" \
    >"$OPS/${NODE}_NEEDS_ATTENTION"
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

latest_ckpt() {
  ls -d "$1"/checkpoint-* 2>/dev/null | sort -V | tail -1
}

ckpt_step() {
  sed -n 's/.*"global_step": *\([0-9][0-9]*\).*/\1/p' \
    "$1/trainer_state.json" 2>/dev/null | head -1
}

arm_ckpt_ok() {
  local c step
  c=$(latest_ckpt "$1")
  [ -n "$c" ] || return 1
  step=$(ckpt_step "$c")
  [ "$step" = "$2" ] || return 1
  [ -d "$c/global_step$2" ] || return 1
  [ -s "$c/rng_state_0.pth" ] || return 1
}

ensure_target_time() {
  local target_epoch now remaining
  [ -n "$TARGET_AT" ] || return 0
  target_epoch=$(date -d "$TARGET_AT" +%s) || die "invalid TARGET_AT=$TARGET_AT"
  say "armed for $(date -d "@$target_epoch" '+%F %T %Z')"
  while :; do
    now=$(date +%s)
    [ "$now" -ge "$target_epoch" ] && break
    remaining=$((target_epoch - now))
    if [ "$remaining" -gt 60 ]; then sleep 60; else sleep "$remaining"; fi
  done
}

# Wait for idle cards; never kill a holder. Nothing on these nodes is ours to
# reclaim unless we started it, and the queue is not reserving the node.
wait_for_idle_npus() {
  local n=0
  while [ "$(occupied)" -ne 0 ]; do
    n=$((n + 1))
    [ $((n % 30)) -eq 1 ] &&
      say "waiting for NPUs: $(occupied) busy, max HBM $(hbm_max) MB"
    sleep 60
  done
  say "NPUs free (max HBM $(hbm_max) MB)"
}
pretrain() {
  local tag=$1 expect_steps=$2 expect_quant=$3 probe_every=$4 layer_every=$5
  shift 5
  local out="$RUNS/$tag"
  local ex ck quant samples pairmode grouped probe_files
  local -a e=(
    MODEL="$MODEL" GC=False NPROC=8 LOGSTEP=1 DATALOADER_PIN_MEMORY=False
    STEPS=8000 STOP_AT_STEP="$expect_steps"
    SAVE_STRATEGY=steps SAVE_STEPS="$expect_steps"
    PAIR_SAMPLING=1 DATA_SEED=42 PAIR_SAMPLING_MODE=disjoint_2va
    NUPLAN_PAIR_SAMPLES=768000
    PAIR_ORDER_MODE=grouped PAIR_ORDER_GROUP_PREFIX=384000 PAIR_ORDER_BLOCK=12
    OUT="$out" PORT="$PORT" HCCL_RANGE="$HCCL"
    VLA_SAMPLE_LOG="$out/samples.jsonl"
    HIF8_DTS_STATIC= HIF8_DTS_HISTORY= HIF8_DTS_ALGO=
    HIF8_DTS_STAT= HIF8_DTS_STAT_N= HIF8_DTS_STAT_ROLES=
  )
  e+=("$@")

  STAGE="$tag"
  if [ -e "$out" ]; then
    if arm_ckpt_ok "$out" "$expect_steps"; then
      ex=$(grep -aoE 'TRAIN_EXIT=[0-9]+' "$out/train.log" 2>/dev/null | tail -1)
      if [ "$ex" = "TRAIN_EXIT=0" ]; then
        say "$tag already complete; skipping"
        return 0
      fi
      say "$tag checkpoint is complete but root export is absent; accepting checkpoint"
      return 0
    fi
    ck=$(latest_ckpt "$out")
    if [ -n "$ck" ]; then
      [ ! -f "$out/train.log" ] ||
        mv "$out/train.log" "$out/train.log.attempt-$(date '+%Y%m%d_%H%M%S')"
      say "$tag incomplete (latest $(basename "$ck")); resuming"
    else
      say "$tag has no resumable checkpoint; moving it aside"
      mv "$out" "$out.no-resume-$(date '+%Y%m%d_%H%M%S')"
    fi
  fi

  if [ "$(occupied)" -ne 0 ]; then
    say "NPUs occupied before $tag (max $(hbm_max) MB); waiting for them"
    wait_for_idle_npus
  fi
  say ">>> $tag steps=$expect_steps repair=$REPAIR"
  docker exec -w "$ROOT" zyc-w0 env "${e[@]}" \
    bash tools/zyc/run_stage1_pretrain_seed.sh >"$OPS/$tag.out" 2>&1
  local rc=$?

  ex=$(grep -aoE 'TRAIN_EXIT=[0-9]+' "$out/train.log" 2>/dev/null | tail -1)
  quant=$(grep -aoE '量化 [0-9]+ 个 Linear' "$out/train.log" 2>/dev/null |
    tail -1 | grep -oE '[0-9]+' | head -1)
  quant=${quant:-0}
  samples=$(grep -aoE 'samples=[0-9]+' "$out/train.log" 2>/dev/null | head -1)
  say "$tag exit=$ex quant=$quant $samples latest=$(basename "$(latest_ckpt "$out")")"

  [ "$rc" -eq 0 ] || { say "$tag trainer rc=$rc"; return 1; }
  [ "$ex" = "TRAIN_EXIT=0" ] || { say "$tag training failed ($ex)"; return 1; }
  arm_ckpt_ok "$out" "$expect_steps" ||
    { say "$tag has no complete checkpoint-$expect_steps"; return 1; }
  [ "$quant" -eq "$expect_quant" ] ||
    { say "$tag quantized $quant Linears, expected $expect_quant"; return 1; }
  [ "$samples" = "samples=768000" ] ||
    { say "$tag pair budget is $samples, expected samples=768000"; return 1; }
  pairmode=$(grep -aF \
    'nuplan_pair_sampling=True mode=disjoint_2va data_seed=42' \
    "$out/train.log" | head -1)
  [ -n "$pairmode" ] || { say "$tag did not use disjoint_2va data_seed=42"; return 1; }
  grouped=$(grep -aF '[GroupedOrder] role=train prefix=384000 block=12' \
    "$out/train.log" | head -1)
  [ -n "$grouped" ] || { say "$tag did not log grouped order"; return 1; }
  pure=$(printf '%s\n' "$grouped" | sed -n 's/.*pure=\([0-9.]*\).*/\1/p')
  mean_scenes=$(printf '%s\n' "$grouped" |
    sed -n 's/.*block_scenes(median=[0-9.]* mean=\([0-9.]*\).*/\1/p')
  p90=$(printf '%s\n' "$grouped" |
    sed -n 's/.*block_scenes([^)]*p90=\([0-9.]*\) max=\([0-9]*\)).*/\1/p')
  max_scenes=$(printf '%s\n' "$grouped" |
    sed -n 's/.*block_scenes([^)]*max=\([0-9]*\)).*/\1/p')
  awk -v p="$pure" -v m="$mean_scenes" -v q="$p90" -v x="$max_scenes" \
    'BEGIN { exit !(p >= 0.70 && m <= 1.5 && q <= 2.0 && x == 2) }' ||
    { say "$tag grouped metrics failed: pure=$pure mean=$mean_scenes p90=$p90 max=$max_scenes"; return 1; }

  if [ "$expect_quant" -gt 0 ]; then
    probe_files=$(find "$out" -maxdepth 1 -name 'probe_rank*.csv' | wc -l)
    [ "$probe_files" -eq 8 ] ||
      { say "$tag has $probe_files probe rank files, expected 8"; return 1; }
    python3 tools/zyc/validate_grouped_probe.py "$out" \
      --expect-ranks 8 --expect-layer-roles x,g,w ||
      { say "$tag probe validation failed"; return 1; }
  fi

  for _ in $(seq 1 60); do
    [ "$(occupied)" -eq 0 ] && break
    sleep 2
  done
  [ "$(occupied)" -eq 0 ] || say "warning: NPUs still busy after $tag"
  return 0
}

arm_cts() {
  local seed=$1 order=$2 steps=$3 probe_every=$4 layer_every=$5
  local tag="pt_cts196_mb12_grouped_s${seed}_o${order}_${steps}"
  local tries=0
  while [ "$tries" -lt 3 ]; do
    tries=$((tries + 1))
    REPAIR="cts-$tag-$tries"
    local out="$RUNS/$tag"
    pretrain "$tag" "$steps" 196 "$probe_every" "$layer_every" \
      SEED="$seed" ORDER_SEED="$order" BS=12 GA=1 \
      HIF8=cts HIF8_IGNORE=lm_head \
      HIF8_LAYER="$out/layer.csv" HIF8_LAYER_FROM=0 \
      HIF8_LAYER_EVERY="$layer_every" HIF8_LAYER_WIN=0 \
      HIF8_LAYER_ROLES=x,g,w \
      "HIF8_PROBE=$out/probe_rank{rank}.csv" \
      HIF8_PROBE_EVERY="$probe_every" HIF8_PROBE_MODULES=21 \
      HIF8_PROBE_LABELS='layers\.(0|14|27)\.' HIF8_PROBE_RANK=-1 && return 0
    say "$tag attempt $tries/3 failed"
    sleep 60
  done
  printf 'node=%s arm=%s failed\n' "$NODE" "$tag" \
    >"$OPS/${NODE}_NEEDS_ATTENTION_$tag"
  return 1
}

arm_bf16() {
  local seed=$1 order=$2 steps=$3 probe_every=$4 layer_every=$5
  local tag="pt_bf16_mb12_grouped_s${seed}_o${order}_${steps}"
  local tries=0
  while [ "$tries" -lt 3 ]; do
    tries=$((tries + 1))
    REPAIR="bf16-$tag-$tries"
    pretrain "$tag" "$steps" 0 "$probe_every" "$layer_every" \
      SEED="$seed" ORDER_SEED="$order" BS=12 GA=1 \
      HIF8= HIF8_IGNORE=lm_head && return 0
    say "$tag attempt $tries/3 failed"
    sleep 60
  done
  printf 'node=%s arm=%s failed\n' "$NODE" "$tag" \
    >"$OPS/${NODE}_NEEDS_ATTENTION_$tag"
  return 1
}

mkdir "$OPS/.$NODE.lock" 2>/dev/null || die "queue already armed on $NODE"
trap 'rmdir "$OPS/.$NODE.lock" 2>/dev/null' EXIT
rm -f "$OPS/${NODE}_NEEDS_ATTENTION"

case "$NODE" in
  a51) plan=(c:42:42:4000 c:44:44:4000) ;;
  a52) plan=(c:45:45:4000 b:42:42:4000) ;;
  a53) plan=(b:44:44:4000 b:45:45:4000) ;;
  a54) plan=(b:47:47:4000 b:50:50:4000) ;;
esac

say "===== ARMED node=$NODE target=$TARGET_AT plan=${plan[*]} ====="
say "HBM max now=$(hbm_max) MB; disk=$(df -h /mnt/sfs_turbo | awk 'NR==2 {print $4}') free"
ensure_target_time
wait_for_idle_npus

FAILED=()
for item in "${plan[@]}"; do
  IFS=: read -r kind seed order steps <<<"$item"
  if [ "$steps" = "4000" ]; then probe_every=25; layer_every=25
  else probe_every=1; layer_every=25; fi
  case "$kind" in
    c) arm_cts "$seed" "$order" "$steps" "$probe_every" "$layer_every" ||
         FAILED+=("$item") ;;
    b) arm_bf16 "$seed" "$order" "$steps" "$probe_every" "$layer_every" ||
         FAILED+=("$item") ;;
    *) say "unknown item: $item"; FAILED+=("$item") ;;
  esac
done

STAGE=done
if [ "${#FAILED[@]}" -eq 0 ]; then
  say "===== COMPLETE node=$NODE (all arms) ====="
else
  say "===== COMPLETE node=$NODE with failures: ${FAILED[*]} ====="
  printf 'node=%s failed arms: %s\n' "$NODE" "${FAILED[*]}" \
    >"$OPS/${NODE}_NEEDS_ATTENTION"
fi
