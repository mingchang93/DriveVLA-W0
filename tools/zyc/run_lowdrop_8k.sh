#!/bin/bash
# 8k nuPlan pretrain: band-0.001 order with the low group (frozen amax key < -2.43)
# removed, then zero-shot navtest. Pairs with the band-0.001 arm (0.514406 BF16 /
# 0.504180 CTS) and isolates the dead-step share from the within-batch spread.
# usage: run_lowdrop_8k.sh <cts|bf16> <a51|a52|a53>
#   a51/a52 start immediately; a53 waits for O/cts_s43_band2.pdms (band-2 eval marker).
set -uo pipefail
export TZ=Asia/Shanghai

PREC=${1:?cts|bf16}
NODE=${2:?a51|a53}
case "$NODE" in
  a51) PORT=26610; HCCL=30000-30099 ;;
  a52) PORT=26620; HCCL=30100-30199 ;;
  a53) PORT=26630; HCCL=30200-30299 ;;
  *) echo "unsupported node $NODE" >&2; exit 2 ;;
esac
case "$PREC" in
  cts)  HIF8=cts; IGN=lm_head;        TAG=cts196; OUTNAME=pt_cts196_mb12_lowdrop_s43_o43; ETAG=zs8k_cts196_s43_lowdrop ;;
  bf16) HIF8=;    IGN=lm_head,o_proj; TAG=bf16;   OUTNAME=pt_bf16_mb12_lowdrop_s43_o43;   ETAG=zs8k_bf16_s43_lowdrop ;;
  *) echo "unsupported precision $PREC" >&2; exit 2 ;;
esac

ROOT=/mnt/sfs_turbo/lmc/DriveVLA-W0
O=/mnt/sfs_turbo/lmc/ops_sft8k_20261211
X=/mnt/sfs_turbo/lmc/amaxscan_20261212
ORDER=$X/order_lowdrop_8k_s43.npy
KEYS=$X/keys_s43.npy
RUN=/mnt/sfs_turbo/lmc/runs/lowdrop_20261213/$OUTNAME
LOG=$O/lowdrop_$PREC.log
MARKER=$O/${PREC}_s43_lowdrop.pdms
say() { printf '[%s] [%s/%s] %s\n' "$(date '+%F %T %Z')" "$NODE" "$PREC" "$*" | tee -a "$LOG"; }
die() { say "!! FAILED: $*"; printf 'node=%s prec=%s %s\n' "$NODE" "$PREC" "$*" > "$O/${NODE}_${PREC}_NEEDS_ATTENTION"; exit 1; }

npu_pids() {
  local i
  for i in 0 1 2 3 4 5 6 7; do
    npu-smi info -t proc-mem -i "$i" 2>/dev/null | grep -oE 'Process id:[0-9]+' | cut -d: -f2
  done | sort -n -u
}
occupied() {
  npu-smi info 2>/dev/null |
    awk '/Process id/{f=1;next} f && /^\| [0-9]+ +\| +[0-9]+ +\|/{c++} END{print c+0}'
}
reclaim() {
  local pid args cg
  for pid in $(npu_pids); do
    args=$(ps -o args= -p "$pid" 2>/dev/null) || continue
    [ -n "$args" ] || continue
    case "$args" in *lowdrop*|*band*|*bucket*) continue ;; esac
    cg=$(cat "/proc/$pid/cgroup" 2>/dev/null || true)
    if [ -n "$CID" ]; then case "$cg" in *"$CID"*) continue ;; esac; fi
    say "reclaim TERM $pid ${args:0:60}"
    kill -TERM "$pid" 2>/dev/null || true
  done
  sleep 15
  for pid in $(npu_pids); do
    args=$(ps -o args= -p "$pid" 2>/dev/null) || continue
    case "$args" in *lowdrop*|*band*|*bucket*) continue ;; esac
    cg=$(cat "/proc/$pid/cgroup" 2>/dev/null || true)
    if [ -n "$CID" ]; then case "$cg" in *"$CID"*) continue ;; esac; fi
    kill -0 "$pid" 2>/dev/null && kill -KILL "$pid" 2>/dev/null || true
  done
}

[ -s "$ORDER" ] || die "order file missing: $ORDER"
[ -s "$KEYS" ] || die "keys file missing: $KEYS"
say "===== armed: $PREC lowdrop 8k (band 0.001 minus key < -2.43) ====="
if [ "$NODE" = "a53" ]; then
  while [ ! -s "$O/cts_s43_band2.pdms" ]; do sleep 60; done
  say "band-2 eval marker seen; taking the node"
fi
CID=$(docker inspect -f '{{.Id}}' zyc-w0 2>/dev/null || true)
[ -n "$CID" ] || die "no zyc-w0 container"
for i in $(seq 1 60); do
  [ "$(occupied)" -eq 0 ] && break
  reclaim
  [ "$(occupied)" -eq 0 ] && break
  sleep 15
done
[ "$(occupied)" -eq 0 ] || die "NPUs still occupied"
say "8 NPUs free"

mkdir -p "$RUN"
say ">>> train $OUTNAME"
docker exec -w "$ROOT" zyc-w0 env \
  MODEL=/mnt/sfs_turbo/models/Qwen3-VL-2B-Instruct \
  GC=False NPROC=8 LOGSTEP=1 DATALOADER_PIN_MEMORY=False \
  SAVE_STRATEGY=no SAVE_STEPS=1000 \
  PAIR_SAMPLING=1 DATA_SEED=42 PAIR_SAMPLING_MODE=disjoint_2va \
  ORDER_SEED=43 SEED=43 NUPLAN_PAIR_SAMPLES=768000 \
  STEPS=8000 STOP_AT_STEP=8000 BS=12 GA=1 \
  HIF8="$HIF8" HIF8_IGNORE="$IGN" HIF8_INTERVAL=10 \
  PAIR_ORDER_MODE=bucket PAIR_ORDER_BUCKET_FILE="$ORDER" \
  PAIR_ORDER_DROP_BELOW=-2.43 PAIR_ORDER_KEYS_FILE="$KEYS" \
  OUT="$RUN" PORT="$PORT" HCCL_RANGE="$HCCL" \
  bash tools/zyc/run_stage1_pretrain_seed.sh > "$O/lowdrop_${PREC}.out" 2>&1
rc=$?
say "<<< train rc=$rc quant_lines=$(grep -ac '量化 196 个 Linear' "$RUN/train.log" 2>/dev/null)"
[ "$rc" -eq 0 ] || die "trainer rc=$rc"
if [ "$PREC" = "cts" ]; then
  [ "$(grep -ac '量化 196 个 Linear' "$RUN/train.log" 2>/dev/null)" -ge 1 ] || die "196 Linears not quantised"
fi
ls "$RUN"/model-*.safetensors >/dev/null 2>&1 || die "no root export"
say "export ok"

say ">>> eval $ETAG"
docker exec zyc-w0 bash "$ROOT/tools/zyc/eval_ckpt.sh" "$RUN" "$ETAG" full 8 > "$O/lowdrop_${PREC}_eval.out" 2>&1
pdms=$(grep -ahoE "Final average score of valid results: [0-9.]+" "$O/lowdrop_${PREC}_eval.out" | tail -1 | grep -oE "[0-9.]+$")
succ=$(grep -ahoE "Number of successful scenarios: [0-9]+" "$O/lowdrop_${PREC}_eval.out" | tail -1 | grep -oE "[0-9]+$")
say "eval succ=${succ:-none} pdms=${pdms:-none}"
if [ -z "$pdms" ] || [ "${succ:-0}" != "12146" ]; then
  docker exec zyc-w0 env SCORE_ONLY=1 SCORE_THREADS=64 bash "$ROOT/tools/zyc/eval_ckpt.sh" "$RUN" "$ETAG" full 8 > "$O/lowdrop_${PREC}_eval_retry.out" 2>&1
  pdms=$(grep -ahoE "Final average score of valid results: [0-9.]+" "$O/lowdrop_${PREC}_eval_retry.out" | tail -1 | grep -oE "[0-9.]+$")
fi
[ -n "$pdms" ] && printf '%s\n' "$pdms" > "$MARKER"
say "DONE $PREC lowdrop pdms=${pdms:-none}"
