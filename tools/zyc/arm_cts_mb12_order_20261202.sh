#!/usr/bin/env bash
# 2026-12-02 night queue: CTS mb 12 x 8 = gbs 96, 4k steps, disjoint_2va pair
# ORDER ablation (data_seed fixed at 42, model seed x order seed).
#
#   bash arm_cts_mb12_order_20261202.sh <a51|a52|a53|a54>
#
# Armed at TARGET_AT (default 2026-12-02 01:00 CST). At that instant it kills the
# PIDs holding NPUs (TERM, then KILL survivors) and never touches a container.
#
# Recipe is arm_B of arm_night_20261130.sh with HiF8 switched to cts, so the CTS
# cells are a 1:1 precision control of the DTS-196 i200 grid:
#   disjoint_2va, DATA_SEED=42 (same pair set for all 7), SEED x ORDER_SEED,
#   mb 12 x 8 = gbs 96, STEPS=8000 + STOP_AT_STEP=4000 (4k on the 8k LR curve),
#   pair budget pinned to 768,000 (a 4k arm consumes 384,000 = the first half),
#   HIF8=cts ignore=lm_head -> 196 Linear.
#
# Checkpointing is explicit: save every 1,000 steps, save_total_limit 5 (the
# launcher's value), full DeepSpeed optimizer state + rng_state + scheduler in
# each checkpoint. utils/train_qwen_vla.py already calls
# trainer.train(resume_from_checkpoint=True) when output_dir has checkpoint-*,
# so a relaunch resumes from the latest checkpoint instead of restarting.
# CTS carries no scale state across steps (unlike DTS), so a resume is exact.
#
# All 7 arms run with every probe writer on (same set as arm_C).
set -uo pipefail
export TZ=Asia/Shanghai

NODE=${1:?usage: arm_cts_mb12_order_20261202.sh <a51|a52|a53|a54>}
TARGET_AT=${TARGET_AT:-2026-12-02 01:00:00}
TAGDATE=20261202

ROOT=/mnt/sfs_turbo/lmc/DriveVLA-W0
OPS=/mnt/sfs_turbo/lmc/ops_cts_mb12_${TAGDATE}
RUNS=/mnt/sfs_turbo/lmc/runs/cts_mb12_${TAGDATE}
LOG=$OPS/$NODE.log
MODEL=/mnt/sfs_turbo/models/Qwen3-VL-2B-Instruct

case "$NODE" in
  a51) PORT=26841; HCCL=29600-29699 ;;
  a52) PORT=26842; HCCL=29000-29099 ;;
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
  # 这版驱动（npu-smi 25.1.rc3.1）的主表不列进程，只在 -t proc-mem 里列。
  # 照抄 11-29 launcher 的解析（从主表 awk）会得到空集合：杀不到人，然后
  # occupied() 也说空闲，臂就带着别人的 86 GB 启动、直接 OOM。实测 2026-11-30。
  local i
  for i in $(seq 0 7); do
    npu-smi info -t proc-mem -i "$i" 2>/dev/null |
      grep -oE 'Process id:[0-9]+' | cut -d: -f2
  done | sort -n -u
}

hbm_max() {   # 8 张卡里最大的已用 HBM(MB)；空闲基线约 4.8 GB
  npu-smi info 2>/dev/null | grep -oE '[0-9]+ +/ +98304' |
    awk '{if ($1+0 > m) m=$1+0} END {print m+0}'
}

occupied() {  # 有卡的 HBM 超过阈值就算被占。进程表不可靠，HBM 才可靠。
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

ckpt_step() {  # $1 = checkpoint dir
  sed -n 's/.*"global_step": *\([0-9][0-9]*\).*/\1/p' \
    "$1/trainer_state.json" 2>/dev/null | head -1
}

arm_ckpt_ok() {  # $1=out $2=expect steps ; true when the final optimizer ckpt is on disk
  local c step
  c=$(latest_ckpt "$1")
  [ -n "$c" ] || return 1
  step=$(ckpt_step "$c")
  [ "$step" = "$2" ] || return 1
  [ -d "$c/global_step$2" ] || return 1
  [ -s "$c/rng_state_0.pth" ] || return 1
  return 0
}

# env 基础项 + 调用方追加的 KEY=VALUE，全部走 docker exec env，不碰容器本身
pretrain() {
  local tag=$1 expect_steps=$2 expect_samples=$3; shift 3
  local out=$RUNS/pt_$tag
  local ex ck quant samples note
  local -a e=(
    MODEL="$MODEL" GC=False NPROC=8 LOGSTEP=1 DATALOADER_PIN_MEMORY=False
    SAVE_STRATEGY=steps SAVE_STEPS=1000
    PAIR_SAMPLING=1 DATA_SEED=42 PAIR_SAMPLING_MODE=disjoint_2va
    HIF8_DTS_STATIC= HIF8_DTS_HISTORY= HIF8_DTS_ALGO=
    HIF8_DTS_STAT= HIF8_DTS_STAT_N= HIF8_DTS_STAT_ROLES=
    OUT="$out" PORT="$PORT" HCCL_RANGE="$HCCL"
  )
  e+=("$@")

  STAGE="pt_$tag"
  if [ -e "$out" ]; then
    if arm_ckpt_ok "$out" "$expect_steps"; then
      ex=$(grep -aoE 'TRAIN_EXIT=[0-9]+' "$out/train.log" 2>/dev/null | tail -1)
      if [ "$ex" = "TRAIN_EXIT=0" ]; then
        say "$tag already complete (checkpoint-$expect_steps); skipping"
        return 0
      fi
      # Training reached the stop step and the optimizer ckpt is on disk, but
      # the root export (safe_save_model_for_hf_trainer) did not finish. Do not
      # rerun: a resume at global_step == stop would execute one extra step and
      # break the exact-prefix property. The ckpt is the deliverable here.
      note="$out/FINALIZE_ROOT_MODEL_MISSING"
      printf 'checkpoint-%s is complete but TRAIN_EXIT=0 is absent; root model export skipped\n' \
        "$expect_steps" >"$note"
      say "$tag training complete at checkpoint-$expect_steps; root export missing (see $note)"
      return 0
    fi
    ck=$(latest_ckpt "$out")
    if [ -n "$ck" ]; then
      [ ! -f "$out/train.log" ] ||
        mv "$out/train.log" "$out/train.log.attempt-$(date '+%Y%m%d_%H%M%S')"
      say "$tag incomplete (latest $(basename "$ck"), step $(ckpt_step "$ck")); resuming"
    else
      say "$tag output exists without a resumable checkpoint: $out"
      return 1
    fi
  fi
  if [ "$(occupied)" -ne 0 ]; then
    # Nodes are reserved for this study until it finishes; another tenant can
    # grab a card between arms, so reclaim it the same way as at TARGET_AT.
    say "NPUs occupied before $tag (max $(hbm_max) MB); reclaiming holders"
    kill_npu_holders
  fi
  say ">>> $tag  ($*)"
  docker exec -w "$ROOT" zyc-w0 env "${e[@]}" \
    bash tools/zyc/run_stage1_pretrain_seed.sh >"$OPS/$tag.out" 2>&1
  local rc=$?

  ex=$(grep -aoE 'TRAIN_EXIT=[0-9]+' "$out/train.log" | tail -1)
  quant=$(grep -ac '量化 196 个 Linear' "$out/train.log")
  samples=$(grep -aoE "samples=[0-9]+" "$out/train.log" | head -1)
  say "$tag exit=$ex quant196=$quant $samples latest=$(basename "$(latest_ckpt "$out")" 2>/dev/null)"
  [ "$rc" -eq 0 ] || { say "$tag trainer rc=$rc"; return 1; }
  [ "$ex" = "TRAIN_EXIT=0" ] || { say "$tag training failed ($ex)"; return 1; }
  # A resumed attempt logs only its remainder, so the step count comes from the
  # checkpoint's trainer_state.json, not from the current log's line count.
  arm_ckpt_ok "$out" "$expect_steps" ||
    { say "$tag did not leave a complete checkpoint-$expect_steps with optimizer state"; return 1; }
  [ "$quant" -ge 1 ] || { say "$tag did not quantize 196 Linear layers"; return 1; }
  [ "$samples" = "samples=$expect_samples" ] ||
    { say "$tag pair budget $samples, expected samples=$expect_samples"; return 1; }
  [ -s "$out/probe.csv" ] || { say "$tag wrote no probe.csv"; return 1; }
  say "$tag probe rows: $(($(wc -l <"$out/probe.csv") - 1))"
  # Device teardown can lag trainer exit by a few seconds after the final
  # checkpoint/model write. Wait for the driver to report the idle baseline.
  for _ in $(seq 1 60); do
    [ "$(occupied)" -eq 0 ] && break
    sleep 2
  done
  [ "$(occupied)" -eq 0 ] || say "warning: NPUs still busy after $tag"
  return 0
}

# —— 本 study 的唯一臂型：CTS-196, mb12, 4k of 8k, probes on ——
arm_cts() {  # $1=model seed $2=order seed
  local s=$1 o=$2 tag="cts196_mb12_ds42_s${s}_o${o}"
  local out="$RUNS/pt_$tag"
  local tries=0
  while [ "$tries" -lt 3 ]; do
    tries=$((tries + 1))
    pretrain "$tag" 4000 768000 \
      STEPS=8000 STOP_AT_STEP=4000 BS=12 GA=1 SEED="$s" ORDER_SEED="$o" \
      SAVE_STRATEGY=steps SAVE_STEPS=1000 \
      NUPLAN_PAIR_SAMPLES=768000 \
      HIF8=cts HIF8_IGNORE=lm_head \
      HIF8_LAYER="$out/layer.csv" HIF8_LAYER_FROM=2000 HIF8_LAYER_EVERY=25 \
      HIF8_LAYER_WIN=200 HIF8_LAYER_ROLES=g,w \
      HIF8_PROBE="$out/probe.csv" HIF8_PROBE_EVERY=25 HIF8_PROBE_MODULES=6 HIF8_PROBE_RANK=0 \
      HIF8_DW="$out/dw.csv" \
      HIF8_ELEM="$out/elem.csv" HIF8_ELEM_EVERY=10 HIF8_ELEM_ROLES=g HIF8_ELEM_MODULES=4 \
      HIF8_STRUCT="$out/struct.csv" HIF8_STRUCT_EVERY=50 HIF8_STRUCT_ROLES=g HIF8_STRUCT_MODULES=8 \
      HIF8_COH="$out/coh.csv" HIF8_COH_EVERY=10 && return 0
    say "$tag attempt $tries/3 failed; will resume from its latest checkpoint"
    sleep 60
  done
  say "!! $tag FAILED after 3 attempts; continuing with the remaining arms"
  printf 'node=%s arm=%s failed after 3 attempts at %s\n' \
    "$NODE" "$tag" "$(date '+%F %T %Z')" >"$OPS/${NODE}_NEEDS_ATTENTION_$tag"
  return 1
}

# 7 cells, data_seed fixed at 42. 2/2/2/1 is the flattest split of 7 over the
# four nodes; every arm is the same length so the makespan is two arms.
#
# 跑单是唯一真值：执行和日志都从这一份 plan 来，避免「plan 打印的字」和
# 实际跑的东西两处漂移。
case "$NODE" in
  a51) plan=(42:42 42:43) ;;
  a52) plan=(42:44 43:42) ;;
  a53) plan=(43:43 44:42) ;;
  a54) plan=(44:44) ;;
esac

# Guard against a typo silently dropping or duplicating a cell.
EXPECTED="42:42 42:43 42:44 43:42 43:43 44:42 44:44"
ALL_PLANNED=""
for n in a51 a52 a53 a54; do
  case "$n" in
    a51) p=(42:42 42:43) ;;
    a52) p=(42:44 43:42) ;;
    a53) p=(43:43 44:42) ;;
    a54) p=(44:44) ;;
  esac
  ALL_PLANNED="$ALL_PLANNED ${p[*]}"
done
ALL_PLANNED=$(printf '%s\n' $ALL_PLANNED | sort | tr '\n' ' ')
if [ "$ALL_PLANNED" != "$(printf '%s\n' $EXPECTED | sort | tr '\n' ' ')" ]; then
  die "plan does not cover the 7 cells exactly once: [$ALL_PLANNED]"
fi

mkdir "$OPS/.$NODE.lock" 2>/dev/null || die "already armed: $OPS/.$NODE.lock"
trap 'rmdir "$OPS/.$NODE.lock" 2>/dev/null' EXIT
rm -f "$OPS/${NODE}_NEEDS_ATTENTION"

say "===== ARMED node=$NODE target=$TARGET_AT ====="
say "plan: ${plan[*]:-<none>}"
say "HBM used max now: $(hbm_max) MB (threshold ${FREE_HBM_MB:-8000})"
[ "${#plan[@]}" -eq 0 ] && { say "no arms scheduled on $NODE; exiting"; exit 0; }
ensure_target_time
kill_npu_holders

FAILED=()
for item in "${plan[@]}"; do
  IFS=: read -r s o <<<"$item"
  arm_cts "$s" "$o" || FAILED+=("$s:$o")
done

STAGE=done
if [ "${#FAILED[@]}" -eq 0 ]; then
  say "===== COMPLETE node=$NODE (all arms) ====="
else
  say "===== COMPLETE node=$NODE with failures: ${FAILED[*]} ====="
  printf 'node=%s failed arms: %s at %s\n' "$NODE" "${FAILED[*]}" \
    "$(date '+%F %T %Z')" >"$OPS/${NODE}_NEEDS_ATTENTION"
fi
