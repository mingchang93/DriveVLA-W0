#!/usr/bin/env bash
# 目标机器上的启动模板：换掉三个 *_ROOT，其余照原样走。
set -euo pipefail

IMAGE=${IMAGE:-drivevla-w0-hif8:qwen-hif8-6ccc0c1}
NAME=${NAME:-drivevla-w0-hif8}

MODEL_ROOT=${MODEL_ROOT:?含 Qwen3-VL-2B-Instruct 和 stable-diffusion-v1-5 的目录}
DATA_ROOT=${DATA_ROOT:?含 nuPlan pickle / 相机图 或 NAVSIM 数据的目录}
RUNS_ROOT=${RUNS_ROOT:?存 checkpoint 和 train.log 的目录}

docker run -d --name "$NAME" \
  --privileged --ipc=host --network=host --shm-size=64g \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/bin/hccn_tool:/usr/bin/hccn_tool \
  -v "$MODEL_ROOT":/data/models:ro \
  -v "$DATA_ROOT":/data/data:ro \
  -v "$RUNS_ROOT":/data/runs \
  "$IMAGE" sleep infinity

cat <<MSG
容器 $NAME 已启动。预训练示例（路径按实际填）：

docker exec $NAME env STEPS=8000 BS=12 GA=1 GC=False NPROC=8 \\
  HIF8=dts HIF8_IGNORE=lm_head HIF8_INTERVAL=10 \\
  MODEL=/data/models/Qwen3-VL-2B-Instruct \\
  SD_MODEL=/data/models/stable-diffusion-v1-5/unet \\
  DATA=/data/data/<nuplan pickle> CAM=/data/data/<相机图根> OUT=/data/runs/<arm> \\
  bash /opt/DriveVLA-W0/tools/zyc/run_stage1_pretrain.sh
MSG
