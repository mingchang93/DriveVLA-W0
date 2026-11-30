#!/usr/bin/env bash
# 2026-11-30 night queue: nuPlan 2VA pretraining only, one node per invocation.
#
#   bash arm_night_20261130.sh <a51|a52|a53|a54>
#
# Armed at TARGET_AT (default 2026-12-01 01:00 CST). At that instant it kills the
# PIDs holding NPUs (TERM, then KILL survivors) and never touches a container,
# then runs its node's list sequentially, validating each arm before the next.
#
# arms:
#   A  CTS, mb 1 x 8 = gbs 8, disjoint_2va, 4k steps, ignore lm_head
#   B  DTS-196 i200, mb 12 x 8 = gbs 96, order/weights ablation, 4k steps
#   C  DTS-196 i200, 4k steps, the first half of the 11-29 s43/s44 arms, with
#      every probe writer on. Reproduced by pinning the pair budget to 768,000:
#      without the pin a 4k arm draws 384,000 pairs and reshuffles the stream.
set -uo pipefail
export TZ=Asia/Shanghai

NODE=${1:?usage: arm_night_20261130.sh <a51|a52|a53|a54>}
TARGET_AT=${TARGET_AT:-2026-12-01 01:00:00}
TAGDATE=20261130

ROOT=/mnt/sfs_turbo/lmc/DriveVLA-W0
OPS=/mnt/sfs_turbo/lmc/ops_night_${TAGDATE}
RUNS=/mnt/sfs_turbo/lmc/runs/night_${TAGDATE}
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
  npu-smi info 2>/dev/null |
    awk '/Process id/{f=1;next} f && /^\| [0-9]+ +\| +[0-9]+ +\|/ {print $4}' |
    grep -E '^[0-9]+$' | sort -n -u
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
    if [ "$remaining" -gt 60 ]; then sleep 60; else sleep "$remaining"; fi
  done
  say "target reached; starting NPU-holder cleanup"
}

kill_npu_holders() {
  local round pids_raw i pid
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

# env 基础项 + 调用方追加的 KEY=VALUE，全部走 docker exec env，不碰容器本身
pretrain() {
  local tag=$1 expect_steps=$2 expect_samples=$3; shift 3
  local out=$RUNS/pt_$tag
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
  [ -e "$out" ] && die "output already exists: $out"
  [ "$(occupied)" -eq 0 ] || die "NPUs occupied before $tag: $(npu_pids | tr '\n' ' ')"
  say ">>> $tag  ($*)"
  docker exec -w "$ROOT" zyc-w0 env "${e[@]}" \
    bash tools/zyc/run_stage1_pretrain_seed.sh >"$OPS/$tag.out" 2>&1
  local rc=$?

  local ex steps quant samples clock
  ex=$(grep -aoE 'TRAIN_EXIT=[0-9]+' "$out/train.log" | tail -1)
  steps=$(grep -ac learning_rate "$out/train.log")
  quant=$(grep -ac '量化 196 个 Linear' "$out/train.log")
  samples=$(grep -aoE "samples=[0-9]+" "$out/train.log" | head -1)
  say "$tag exit=$ex steps=$steps quant196=$quant $samples"
  [ "$rc" -eq 0 ] || die "$tag trainer rc=$rc"
  [ "$ex" = "TRAIN_EXIT=0" ] || die "$tag training failed"
  [ "$steps" = "$expect_steps" ] || die "$tag reached $steps steps, expected $expect_steps"
  [ "$quant" -ge 1 ] || die "$tag did not quantize 196 Linear layers"
  [ "$samples" = "samples=$expect_samples" ] ||
    die "$tag pair budget $samples, expected samples=$expect_samples"
  if [ -n "${EXPECT_PROBE:-}" ]; then
    clock=$(grep -ac 'HiF8-Probe] 时钟回调已挂' "$out/train.log")
    [ "$clock" -ge 1 ] || die "$tag probe clock callback missing"
    [ -s "$out/layer.csv" ] || die "$tag wrote no layer.csv"
    say "$tag probe rows: $(($(wc -l <"$out/layer.csv") - 1))"
  fi
  [ "$(occupied)" -eq 0 ] || die "NPUs still occupied after $tag"
}

# ── 本 node 的跑单 ────────────────────────────────────────────────────────────
arm_A() {   # $1=model seed ; CTS, mb1 x 8, 4k
  local s=$1
  pretrain "cts_mb1_2va_${TAGDATE}_s$s" 4000 32000 \
    STEPS=4000 BS=1 GA=1 SEED="$s" HIF8=cts HIF8_IGNORE=lm_head
}

arm_B() {   # $1=model seed $2=order seed ; DTS-196 i200, 4k, budget pinned to 768k
  local s=$1 o=$2
  pretrain "dts196_i200_abl_${TAGDATE}_s${s}_o${o}" 4000 768000 \
    STEPS=4000 BS=12 GA=1 SEED="$s" ORDER_SEED="$o" NUPLAN_PAIR_SAMPLES=768000 \
    HIF8=dts HIF8_IGNORE=lm_head HIF8_INTERVAL=200
}

arm_C() {   # $1=seed ; first 4k steps of the 11-29 arm, every probe on
  local s=$1 tag="dts196_i200_probe_${TAGDATE}_s$s" out=$RUNS/pt_$tag
  EXPECT_PROBE=1 pretrain "$tag" 4000 768000 \
    STEPS=4000 BS=12 GA=1 SEED="$s" ORDER_SEED="$s" NUPLAN_PAIR_SAMPLES=768000 \
    HIF8=dts HIF8_IGNORE=lm_head HIF8_INTERVAL=200 \
    HIF8_LAYER="$out/layer.csv" HIF8_LAYER_FROM=2000 HIF8_LAYER_EVERY=25 \
    HIF8_LAYER_WIN=200 HIF8_LAYER_ROLES=g,w \
    HIF8_PROBE="$out/probe.csv" HIF8_PROBE_EVERY=25 HIF8_PROBE_MODULES=6 HIF8_PROBE_RANK=0 \
    HIF8_DW="$out/dw.csv" \
    HIF8_ELEM="$out/elem.csv" HIF8_ELEM_EVERY=10 HIF8_ELEM_ROLES=g HIF8_ELEM_MODULES=4 \
    HIF8_STRUCT="$out/struct.csv" HIF8_STRUCT_EVERY=50 HIF8_STRUCT_ROLES=g HIF8_STRUCT_MODULES=8 \
    HIF8_COH="$out/coh.csv" HIF8_COH_EVERY=10
  EXPECT_PROBE=
}

# 跑单是唯一真值：执行和日志都从这一份 plan 来，避免「plan 打印的字」和
# 「实际跑的东西」两处漂移。语法 A:seed / B:seed:order / C:seed
case "$NODE" in
  a51) plan=(A:42 A:43 B:43:42) ;;
  a52) plan=(A:44 B:44:42) ;;
  a53) plan=(C:43 B:42:43) ;;
  a54) plan=(C:44 B:42:44) ;;
esac

mkdir "$OPS/.$NODE.lock" 2>/dev/null || die "already armed: $OPS/.$NODE.lock"
trap 'rmdir "$OPS/.$NODE.lock" 2>/dev/null' EXIT
rm -f "$OPS/${NODE}_NEEDS_ATTENTION"

say "===== ARMED node=$NODE target=$TARGET_AT ====="
say "plan: ${plan[*]}"
ensure_target_time
kill_npu_holders

for item in "${plan[@]}"; do
  IFS=: read -r kind p1 p2 <<<"$item"
  case "$kind" in
    A) arm_A "$p1" ;;
    B) arm_B "$p1" "$p2" ;;
    C) arm_C "$p1" ;;
    *) die "bad plan item: $item" ;;
  esac
done

STAGE=done
say "===== COMPLETE node=$NODE ====="
