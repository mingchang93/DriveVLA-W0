#!/usr/bin/env bash
# HIF8_LAYER 探针的端到端冒烟：Qwen3-VL-2B + HiF8-DTS，默认 4 步。
#
# 只是给 run_stage1_pretrain_seed.sh 上面套一层探针环境变量，不复制它的参数 ——
# 参数只能有一处，两处必然漂移（已经因为 --attn_type 漂过一次）。
#
# 验证三件事：
#   1) 只开 HIF8_LAYER、不开 HIF8_PROBE，量化器仍会调 record()（probe.ON）
#   2) on_step_begin -> set_step(global_step+1) 的步号与 train.log 对得上
#   3) CSV 里真有 g/w 的逐层行，同一 (step,role) 的行数 = 量化层数
#
# interval=2 让 4 步里出现两次 scale 刷新，ratio 才有东西可看。
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/../.." || exit 1

STEPS=${STEPS:-4}
OUT=${OUT:-/mnt/sfs_turbo/lmc/runs/smoke_hif8_layer}
export HIF8_LAYER="$OUT/layer.csv"
export HIF8_LAYER_FROM=${HIF8_LAYER_FROM:-1}
export HIF8_LAYER_EVERY=${HIF8_LAYER_EVERY:-1}
export HIF8_LAYER_ROLES=${HIF8_LAYER_ROLES:-g,w}
mkdir -p "$OUT"
rm -f "$HIF8_LAYER"

STEPS=$STEPS BS=${BS:-2} HIF8=${HIF8:-dts} HIF8_INTERVAL=${HIF8_INTERVAL:-2} \
  OUT=$OUT EVAL_STRATEGY=no \
  bash tools/zyc/run_stage1_pretrain_seed.sh

echo "=== layer.csv ==="
wc -l "$HIF8_LAYER" 2>/dev/null || echo "没有 csv"
head -3 "$HIF8_LAYER" 2>/dev/null
echo "=== 每步每角色的行数 ==="
awk -F, 'NR>1 {c[$1" "$2]++} END {for (k in c) print k, c[k]}' "$HIF8_LAYER" 2>/dev/null | sort -n | head -20
