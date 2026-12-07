#!/usr/bin/env bash
# Five-step grouped-order/probe smoke; runs inside node-local tmux.
set -uo pipefail
export TZ=Asia/Shanghai

ROOT=/mnt/sfs_turbo/lmc/DriveVLA-W0
OPS=/mnt/sfs_turbo/lmc/ops_grouped_20261208
OUT=/mnt/sfs_turbo/lmc/runs/grouped_20261208/smoke_grouped_s43
MODEL=/mnt/sfs_turbo/models/Qwen3-VL-2B-Instruct
mkdir -p "$OPS"
rm -rf "$OUT"
mkdir -p "$OUT"

cd "$ROOT"
docker exec -w "$ROOT" zyc-w0 env \
  MODEL="$MODEL" GC=False NPROC=8 LOGSTEP=1 DATALOADER_PIN_MEMORY=False \
  STEPS=8000 STOP_AT_STEP=5 SAVE_STRATEGY=no SAVE_STEPS=5 \
  MODEL_CKPT_SEEDS=none \
  PAIR_SAMPLING=1 DATA_SEED=42 PAIR_SAMPLING_MODE=disjoint_2va \
  NUPLAN_PAIR_SAMPLES=768000 \
  PAIR_ORDER_MODE=grouped PAIR_ORDER_GROUP_PREFIX=384000 PAIR_ORDER_BLOCK=12 \
  SEED=43 ORDER_SEED=43 BS=12 GA=1 \
  OUT="$OUT" PORT=27841 HCCL_RANGE=28600-28699 \
  VLA_SAMPLE_LOG="$OUT/samples.jsonl" \
  HIF8=cts HIF8_IGNORE=lm_head \
  HIF8_LAYER="$OUT/layer.csv" HIF8_LAYER_FROM=0 HIF8_LAYER_EVERY=1 \
  HIF8_LAYER_WIN=0 HIF8_LAYER_ROLES=x,g,w \
  "HIF8_PROBE=$OUT/probe_rank{rank}.csv" \
  HIF8_PROBE_EVERY=1 HIF8_PROBE_MODULES=21 \
  HIF8_PROBE_LABELS='layers\.(0|14|27)\.' HIF8_PROBE_RANK=-1 \
  HIF8_DTS_STATIC= HIF8_DTS_HISTORY= HIF8_DTS_ALGO= \
  HIF8_DTS_STAT= HIF8_DTS_STAT_N= HIF8_DTS_STAT_ROLES= \
  bash tools/zyc/run_stage1_pretrain_seed.sh >"$OPS/smoke_grouped.out" 2>&1
rc=$?
printf 'SMOKE_EXIT=%d\n' "$rc" | tee -a "$OUT/train.log"
if [ "$rc" -eq 0 ]; then
  python3 tools/zyc/validate_grouped_probe.py "$OUT" \
    --expect-ranks 8 --expect-layer-roles x,g,w \
    >"$OPS/smoke_probe_validation.log" 2>&1
  printf 'SMOKE_VALIDATE_EXIT=%d\n' "$?" |
    tee -a "$OPS/smoke_probe_validation.log"
fi
exit "$rc"
