#!/usr/bin/env bash
# 2026-12-08 — zero-shot navtest eval views for the four seed-43 4k pretrain checkpoints.
#
# Why a view instead of the checkpoint directory: the inference runner builds its
# image processor with AutoImageProcessor.from_pretrained(<hub>), i.e. the pixel
# budget comes from the checkpoint's preprocessor_config.json, and the runner's
# own --max_pixels/--min_pixels flags are parsed but never applied.
#
# The four checkpoints disagree on that file:
#   grouped  : checkpoint-4000 has no preprocessor_config.json at all; the run's
#              top-level export carries max_pixels=147456 / min_pixels=12544.
#   ungrouped: checkpoint-4000 carries the base-model defaults
#              (longest_edge=16777216 / shortest_edge=65536), while the same run's
#              top-level export carries 147456 / 12544. The training code applied
#              147456/12544 in both recipes (utils/train_qwen_vla.py:480-490).
#
# Scoring the four arms at different pixel budgets would change the visual token
# count and invalidate the comparison, so every arm gets the same canonical
# processor config here. Weights and tokenizer stay symlinks into checkpoint-4000;
# nothing under /mnt/sfs_turbo/lmc/runs is written.
set -uo pipefail
export TZ=Asia/Shanghai

RUNS=${RUNS:-/mnt/sfs_turbo/lmc/runs}
VIEWS=${VIEWS:-/mnt/sfs_turbo/lmc/eval_views/zeroshot4k_20261208}
MAX_PIXELS=${MAX_PIXELS:-147456}
MIN_PIXELS=${MIN_PIXELS:-12544}

ARMS=(
  "zs4k_cts196_s42_grouped|grouped6_20261209/pt_cts196_mb12_grouped_s42_o42_4000"
  "zs4k_cts196_s44_grouped|grouped6_20261209/pt_cts196_mb12_grouped_s44_o44_4000"
  "zs4k_cts196_s45_grouped|grouped6_20261209/pt_cts196_mb12_grouped_s45_o45_4000"
  "zs4k_bf16_s42_grouped|grouped6_20261209/pt_bf16_mb12_grouped_s42_o42_4000"
  "zs4k_bf16_s44_grouped|grouped6_20261209/pt_bf16_mb12_grouped_s44_o44_4000"
  "zs4k_bf16_s45_grouped|grouped6_20261209/pt_bf16_mb12_grouped_s45_o45_4000"
  "zs4k_bf16_s47_grouped|grouped6_20261209/pt_bf16_mb12_grouped_s47_o47_4000"
  "zs4k_bf16_s50_grouped|grouped6_20261209/pt_bf16_mb12_grouped_s50_o50_4000"
  "zs4k_bf16_s43_grouped|grouped_20261208/pt_bf16_mb12_grouped_s43_o43_4000"
  "zs4k_cts196_s43_grouped|grouped_20261208/pt_cts196_mb12_grouped_s43_o43_4000"
  "zs4k_cts196_s47_grouped|grouped_20261208/pt_cts196_mb12_grouped_s47_o47_4000"
  "zs4k_cts196_s50_grouped|grouped_20261208/pt_cts196_mb12_grouped_s50_o50_4000"
  "zs4k_cts196_s42_ungrouped|cts_mb12_20261202/pt_cts196_mb12_ds42_s42_o42"
  "zs4k_cts196_s44_ungrouped|cts_mb12_20261202/pt_cts196_mb12_ds42_s44_o44"
  "zs4k_cts196_s45_ungrouped|cts_mb12_20261205/pt_cts196_mb12_ds42_s45_o45"
  "zs4k_cts196_s47_ungrouped|cts_mb12_20261205/pt_cts196_mb12_ds42_s47_o47"
  "zs4k_cts196_s50_ungrouped|cts_mb12_20261205/pt_cts196_mb12_ds42_s50_o50"
  "zs4k_bf16_s42_ungrouped|bf16mb12_20261203/pt_bf16_mb12_2va_20261203_s42_o42"
  "zs4k_bf16_s44_ungrouped|bf16mb12_20261203/pt_bf16_mb12_2va_20261203_s44_o44"
  "zs4k_bf16_s45_ungrouped|bf16mb12_20261205/pt_bf16_mb12_2va_20261205_s45_o45"
  "zs4k_bf16_s47_ungrouped|bf16mb12_20261205/pt_bf16_mb12_2va_20261205_s47_o47"
  "zs4k_bf16_s50_ungrouped|bf16mb12_20261205/pt_bf16_mb12_2va_20261205_s50_o50"
)

REQUIRED=(
  config.json generation_config.json
  model-00001-of-00002.safetensors model-00002-of-00002.safetensors
  model.safetensors.index.json tokenizer.json tokenizer_config.json
  special_tokens_map.json vocab.json merges.txt added_tokens.json
  chat_template.jinja global_step4000
)

fail=0
note() { printf '%-28s %s\n' "$1" "$2"; }

for entry in "${ARMS[@]}"; do
  tag=${entry%%|*}
  src=$RUNS/${entry#*|}/checkpoint-4000
  view=$VIEWS/$tag

  missing=()
  for f in "${REQUIRED[@]}"; do
    [ -e "$src/$f" ] || missing+=("$f")
  done
  if [ ${#missing[@]} -gt 0 ]; then
    note "$tag" "FAIL missing in $src: ${missing[*]}"
    fail=1
    continue
  fi

  mkdir -p "$view"
  # Symlink everything the checkpoint has, so tokenizer/config changes propagate.
  for f in "$src"/*; do
    ln -sfn "$f" "$view/$(basename "$f")"
  done
  # Replace (or supply) the image-processor config with the training-time clamp.
  rm -f "$view/preprocessor_config.json"
  cat >"$view/preprocessor_config.json" <<JSON
{
  "do_convert_rgb": true,
  "do_normalize": true,
  "do_rescale": true,
  "do_resize": true,
  "image_mean": [0.5, 0.5, 0.5],
  "image_processor_type": "Qwen2VLImageProcessorFast",
  "image_std": [0.5, 0.5, 0.5],
  "max_pixels": $MAX_PIXELS,
  "merge_size": 2,
  "min_pixels": $MIN_PIXELS,
  "patch_size": 16,
  "processor_class": "Qwen3VLProcessor",
  "resample": 3,
  "rescale_factor": 0.00392156862745098,
  "size": {"longest_edge": $MAX_PIXELS, "shortest_edge": $MIN_PIXELS},
  "temporal_patch_size": 2
}
JSON

  # Verify what the runner will actually load.
  got=$(python3 - "$view/preprocessor_config.json" "$MAX_PIXELS" "$MIN_PIXELS" <<'PY'
import json, sys
p, mx, mn = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
d = json.load(open(p))
ok = d.get("max_pixels") == mx and d.get("min_pixels") == mn \
     and d.get("size") == {"longest_edge": mx, "shortest_edge": mn}
print("ok" if ok else f"MISMATCH max={d.get('max_pixels')} min={d.get('min_pixels')} size={d.get('size')}")
PY
)
  shards=$(ls "$view"/model-*-of-*.safetensors 2>/dev/null | wc -l)
  if [ "$got" != "ok" ] || [ "$shards" -ne 2 ]; then
    note "$tag" "FAIL processor=$got shards=$shards"
    fail=1
    continue
  fi
  note "$tag" "OK view=$view (max_pixels=$MAX_PIXELS min_pixels=$MIN_PIXELS, $shards shards)"
done

echo
if [ "$fail" -ne 0 ]; then
  echo "PREP: FAILED — fix the lines above before queueing an eval"
  exit 1
fi
echo "PREP: $(ls -d "$VIEWS"/*/ 2>/dev/null | wc -l) views ready under $VIEWS"
