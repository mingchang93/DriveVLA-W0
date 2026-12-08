#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-drivevla-ross-qwen3vl:20261208}"
HOST_MODEL_PATH="${HOST_MODEL_PATH:-/models/Qwen3-VL-8B-Instruct}"
HOST_SD_PATH="${HOST_SD_PATH:-/models/stable-diffusion-v1-5}"
HOST_OUTPUT_PATH="${HOST_OUTPUT_PATH:-${PWD}/results}"
NPROC="${NPROC:-8}"
BATCH_SIZE="${BATCH_SIZE:-24}"
STEPS="${STEPS:-50}"
ATTN="${ATTN:-fa2}"

if (( NPROC < 1 || NPROC > 8 )); then
    echo "NPROC must be between 1 and 8" >&2
    exit 1
fi
if [[ ! -d "$HOST_MODEL_PATH" ]]; then
    echo "model directory not found: $HOST_MODEL_PATH" >&2
    exit 1
fi
if [[ ! -d "$HOST_SD_PATH" ]]; then
    echo "Stable Diffusion directory not found: $HOST_SD_PATH" >&2
    exit 1
fi

mkdir -p "$HOST_OUTPUT_PATH"

devices=(
    --device=/dev/davinci_manager
    --device=/dev/hisi_hdc
    --device=/dev/hisi_soc_cache_mgmt
    --device=/dev/ummu
    --device=/dev/uburma
)
visible=()
for ((i = 0; i < NPROC; i++)); do
    devices+=("--device=/dev/davinci${i}")
    visible+=("$i")
done
visible_csv="$(IFS=,; echo "${visible[*]}")"

tty_args=()
if [[ -t 1 ]]; then
    tty_args=(-t)
fi

exec docker run --rm -i "${tty_args[@]}" \
    --runtime=ascend \
    --ipc=host \
    --net=host \
    --ulimit memlock=-1:-1 \
    -e "ASCEND_VISIBLE_DEVICES=${visible_csv}" \
    "${devices[@]}" \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
    -v /usr/local/dcmi:/usr/local/dcmi \
    -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi \
    -v /usr/bin/hccn_tool:/usr/bin/hccn_tool \
    -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
    -v "${HOST_MODEL_PATH}:/models/Qwen3-VL-8B-Instruct:ro" \
    -v "${HOST_SD_PATH}:/models/stable-diffusion-v1-5:ro" \
    -v "${HOST_OUTPUT_PATH}:/outputs" \
    -e "NPROC=${NPROC}" \
    -e "BATCH_SIZE=${BATCH_SIZE}" \
    -e "STEPS=${STEPS}" \
    -e "ATTN=${ATTN}" \
    "$IMAGE" \
    "$@"
