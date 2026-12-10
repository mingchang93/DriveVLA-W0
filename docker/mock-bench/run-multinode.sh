#!/usr/bin/env bash
# Launch the prepped ROSS image across N 8-NPU hosts as one torchrun job.
#
#   NODES="10.0.16.75 10.0.16.12" ./run-multinode.sh start
#   ./run-multinode.sh logs      # follow rank 0
#   ./run-multinode.sh stop
#
# The first entry is rank 0 (torchrun master). Each entry is host=ip where ip
# is the address the other nodes use to reach it (also exported as HCCL_IF_IP).
# Assumes: passwordless ssh to every host, the image loaded everywhere, and the
# checkpoints visible at the same paths on every host.
set -euo pipefail

IMAGE="${IMAGE:-drivevla-ross-qwen3vl:20261208}"
NODES="${NODES:-}"   # space-separated host=ip or bare ip; first entry is rank 0
NPROC="${NPROC:-8}"
PORT="${PORT:-23458}"
MODEL="${MODEL:-/mnt/sfs_turbo/models/Qwen3-VL-8B-Instruct}"
SD_MODEL="${SD_MODEL:-/mnt/sfs_turbo/models/stable-diffusion-v1-5}"
OUT_ROOT="${OUT_ROOT:-/mnt/sfs_turbo/lmc/ross-multinode}"
NAME="${NAME:-ross}"
TRAIN_SCRIPT="${TRAIN_SCRIPT:-}"   # host path mounted over the in-image launcher
STEPS="${STEPS:-50}"
BATCH_SIZE="${BATCH_SIZE:-24}"

[[ -n "$NODES" ]] || { echo "set NODES=\"host=ip ...\" (or bare ip entries)" >&2; exit 2; }
read -ra SPECS <<< "$NODES"
NNODES=${#SPECS[@]}
[[ $NNODES -ge 1 ]] || { echo "NODES needs at least one entry" >&2; exit 2; }
MASTER_HOST="${SPECS[0]%%=*}"
MASTER_IP="${SPECS[0]#*=}"
[[ -n "$MASTER_HOST" && -n "$MASTER_IP" ]] || { echo "bad NODES entry '${SPECS[0]}'" >&2; exit 2; }

device_args() {
    # One of the tested hosts only exposed its NPUs to privileged containers;
    # the narrower --runtime=ascend / --device list is not portable, so this
    # uses privileged everywhere.
    printf '%s ' --privileged=true --ipc=host --net=host --ulimit memlock=-1:-1 \
        -e ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
        -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
        -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware \
        -v /usr/local/dcmi:/usr/local/dcmi \
        -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi \
        -v /usr/bin/hccn_tool:/usr/bin/hccn_tool \
        -v /etc/ascend_install.info:/etc/ascend_install.info:ro
}

start_node() {
    local host=$1 rank=$2 ip=$3
    local extra=""
    [[ -n "$TRAIN_SCRIPT" ]] && extra="-v $TRAIN_SCRIPT:/opt/drivevla/scripts/scripts_train/train_qwen_vla_navsim.sh:ro"
    local cmd="docker rm -f $NAME >/dev/null 2>&1 || true
docker run -d --name $NAME $(device_args) \
  -e NPROC=$NPROC -e NNODES=$NNODES -e NODE_RANK=$rank \
  -e MASTER_ADDR=$MASTER_IP -e MASTER_PORT=$PORT \
  -e HCCL_IF_IP=$ip -e HCCL_CONNECT_TIMEOUT=600 \
  -e BATCH_SIZE=$BATCH_SIZE -e STEPS=$STEPS \
  -v $MODEL:/models/Qwen3-VL-8B-Instruct:ro \
  -v $SD_MODEL:/models/stable-diffusion-v1-5:ro \
  -v $OUT_ROOT/node$rank:/outputs \
  $extra \
  $IMAGE"
    echo "== rank $rank on $host ($ip)"
    ssh "$host" "$cmd"
}

case "${1:-start}" in
    start)
        echo "world size: $((NNODES * NPROC)) ranks across $NNODES nodes; master $MASTER_IP:$PORT"
        # Workers first: every rank retries the rendezvous until rank 0 listens.
        for ((i = NNODES - 1; i >= 1; i--)); do
            start_node "${SPECS[i]%%=*}" "$i" "${SPECS[i]#*=}"
        done
        start_node "$MASTER_HOST" 0 "$MASTER_IP"
        echo "started; follow with: $0 logs"
        ;;
    logs)
        ssh "$MASTER_HOST" "docker logs -f $NAME"
        ;;
    stop)
        for spec in "${SPECS[@]}"; do
            ssh "${spec%%=*}" "docker rm -f $NAME" >/dev/null 2>&1 || true
        done
        echo "stopped"
        ;;
    *)
        echo "usage: $0 {start|logs|stop}   (set NODES=\"host=ip ...\")" >&2
        exit 2
        ;;
esac
