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
  # 这版驱动（npu-smi 25.1.rc3.1）的主表**不列进程**，只在 `-t proc-mem` 里列。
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
  local ex steps quant samples clock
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
  # Device teardown can lag trainer exit by a few seconds after the final
  # checkpoint/model write. Wait for the driver to report the idle baseline
  # instead of failing a successful arm immediately.
  for _ in $(seq 1 60); do
    [ "$(occupied)" -eq 0 ] && break
    sleep 2
  done
  [ "$(occupied)" -eq 0 ] || die "NPUs still occupied after $tag"
}

# ── 本 node 的跑单 ────────────────────────────────────────────────────────────
arm_A() {   # $1=model seed ; CTS, mb1 x 8, 前 4k 步（max_steps=8000 + STOP_AT_STEP）
  local s=$1
  pretrain "cts_mb1_2va_${TAGDATE}_s$s" 4000 64000 \
    STEPS=8000 STOP_AT_STEP=4000 BS=1 GA=1 SEED="$s" \
    HIF8=cts HIF8_IGNORE=lm_head
}

arm_B() {   # $1=model seed $2=order seed ; DTS-196 i200, 4k, budget pinned to 768k
  local s=$1 o=$2
  pretrain "dts196_i200_abl_${TAGDATE}_s${s}_o${o}" 4000 768000 \
    STEPS=8000 STOP_AT_STEP=4000 BS=12 GA=1 SEED="$s" ORDER_SEED="$o" \
    NUPLAN_PAIR_SAMPLES=768000 \
    HIF8=dts HIF8_IGNORE=lm_head HIF8_INTERVAL=200
}

arm_C() {   # $1=seed ; first 4k steps of the 11-29 arm, every probe on
  local s=$1
  local tag="dts196_i200_probe_${TAGDATE}_s$s"
  local out="$RUNS/pt_$tag"
  EXPECT_PROBE=1 pretrain "$tag" 4000 768000 \
    STEPS=8000 STOP_AT_STEP=4000 BS=12 GA=1 SEED="$s" ORDER_SEED="$s" \
    NUPLAN_PAIR_SAMPLES=768000 \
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
#
# 2026-11-30 用户改回四机：每臂保留一次，按 B/C 重臂各两把、
# A 轻臂分摊到 a53/a54，平衡四台机的预计完成时间。
case "$NODE" in
  a51) plan=(B:43:42 B:42:43) ;;
  a52) plan=(B:44:42 B:42:44) ;;
  a53) plan=(A:42 A:43 C:43) ;;
  a54) plan=(A:44 C:44) ;;
esac

mkdir "$OPS/.$NODE.lock" 2>/dev/null || die "already armed: $OPS/.$NODE.lock"
trap 'rmdir "$OPS/.$NODE.lock" 2>/dev/null' EXIT
rm -f "$OPS/${NODE}_NEEDS_ATTENTION"

say "===== ARMED node=$NODE target=$TARGET_AT ====="
say "plan: ${plan[*]:-<none>}"
say "HBM used max now: $(hbm_max) MB (threshold ${FREE_HBM_MB:-8000})"
[ "${#plan[@]}" -eq 0 ] && { say "no arms scheduled on $NODE; exiting"; exit 0; }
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
