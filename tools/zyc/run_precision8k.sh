#!/bin/bash
# Precision-side screens on the band-2 order (the order where BF16 reaches 0.6387):
#   cts168 = CTS with o_proj excluded (196 -> 168 quantised Linears, customer spec)
#   dts    = delayed/scaled HiF8 with a 16-point amax history (scale decoupled from batch amax)
# usage: run_precision8k.sh <cts168|dts> <a52|a54>
set -uo pipefail
export TZ=Asia/Shanghai

PREC=${1:?cts168|dts}
NODE=${2:?a52|a54}
case "$NODE" in
  a52) PORT=26620; HCCL=30100-30199 ;;
  a54) PORT=26660; HCCL=30500-30599 ;;
  *) echo "unsupported node $NODE" >&2; exit 2 ;;
esac
case "$PREC" in
  cts168) HIF8=cts; IGN=lm_head,o_proj; INTERVAL=10; EXTRA=""
          OUTNAME=pt_cts168_mb12_band2_s43_o43; ETAG=zs8k_cts168_s43_band2 ;;
  dts)    HIF8=dts; IGN=lm_head;          INTERVAL=10; EXTRA="HIF8_DTS_HISTORY=16 HIF8_DTS_ALGO=max"
          OUTNAME=pt_dts_mb12_band2_s43_o43;   ETAG=zs8k_dts_s43_band2 ;;
  *) echo "unsupported precision $PREC" >&2; exit 2 ;;
esac

ROOT=/mnt/sfs_turbo/lmc/DriveVLA-W0
O=/mnt/sfs_turbo/lmc/ops_sft8k_20261211
X=/mnt/sfs_turbo/lmc/amaxscan_20261212
RUN=/mnt/sfs_turbo/lmc/runs/precision_20261214/$OUTNAME
LOG=$O/precision_$PREC.log
ORDER=$X/order_band2_8k_s43.npy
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
    case "$args" in *precision*|*band*|*lowdrop*|*bucket*) continue ;; esac
    cg=$(cat "/proc/$pid/cgroup" 2>/dev/null || true)
    if [ -n "$CID" ]; then case "$cg" in *"$CID"*) continue ;; esac; fi
    say "reclaim TERM $pid ${args:0:60}"
    kill -TERM "$pid" 2>/dev/null || true
  done
  sleep 15
}

[ -s "$ORDER" ] || die "order file missing: $ORDER"
say "===== armed: $PREC on band2 order ====="
CID=$(docker inspect -f '{{.Id}}' zyc-w0 2>/dev/null || true)
[ -n "$CID" ] || die "no zyc-w0 container"
for i in $(seq 1 40); do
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
  SAVE_STRATEGY=steps SAVE_STEPS=1000 \
  PAIR_SAMPLING=1 DATA_SEED=42 PAIR_SAMPLING_MODE=disjoint_2va \
  ORDER_SEED=43 SEED=43 NUPLAN_PAIR_SAMPLES=768000 \
  STEPS=8000 STOP_AT_STEP=8000 BS=12 GA=1 \
  HIF8="$HIF8" HIF8_IGNORE="$IGN" HIF8_INTERVAL="$INTERVAL" $EXTRA \
  PAIR_ORDER_MODE=bucket PAIR_ORDER_BUCKET_FILE="$ORDER" \
  OUT="$RUN" PORT="$PORT" HCCL_RANGE="$HCCL" \
  bash tools/zyc/run_stage1_pretrain_seed.sh > "$O/precision_${PREC}.out" 2>&1
rc=$?
say "<<< train rc=$rc quant_lines=$(grep -ac '量化 ' "$RUN/train.log" 2>/dev/null)"
[ "$rc" -eq 0 ] || die "trainer rc=$rc"
ls "$RUN"/model-*.safetensors >/dev/null 2>&1 || die "no root export"
say "export ok"

say ">>> eval $ETAG"
docker exec zyc-w0 bash "$ROOT/tools/zyc/eval_ckpt.sh" "$RUN" "$ETAG" full 8 > "$O/precision_${PREC}_eval.out" 2>&1
pdms=$(grep -ahoE "Final average score of valid results: [0-9.]+" "$O/precision_${PREC}_eval.out" | tail -1 | grep -oE "[0-9.]+$")
succ=$(grep -ahoE "Number of successful scenarios: [0-9]+" "$O/precision_${PREC}_eval.out" | tail -1 | grep -oE "[0-9]+$")
say "eval succ=${succ:-none} pdms=${pdms:-none}"
if [ -z "$pdms" ] || [ "${succ:-0}" != "12146" ]; then
  docker exec zyc-w0 env SCORE_ONLY=1 SCORE_THREADS=64 bash "$ROOT/tools/zyc/eval_ckpt.sh" "$RUN" "$ETAG" full 8 > "$O/precision_${PREC}_eval_retry.out" 2>&1
  pdms=$(grep -ahoE "Final average score of valid results: [0-9.]+" "$O/precision_${PREC}_eval_retry.out" | tail -1 | grep -oE "[0-9.]+$")
fi
[ -n "$pdms" ] && printf '%s\n' "$pdms" > "$O/${PREC}_s43_band2.pdms"
say "DONE $PREC pdms=${pdms:-none}"
