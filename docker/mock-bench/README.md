# Self-contained DriveVLA-W0 Qwen3-VL-8B ROSS image

The image contains:

- Ascend 950 / CANN 9.2 runtime
- the tested Python 3.12 environment with `torch` 2.11 and `torch_npu` 2.11
- vendored Transformers 4.56 with the Qwen3-VL implementation
- the native DriveVLA-W0 ROSS trainer, `qwenvl`, and FAST action tokenizer
- a 64-sample two-image ROSS-format mock dataset (2500 image tokens total)

Two checkpoint mounts are required:

- `/models/Qwen3-VL-8B-Instruct`
- `/models/stable-diffusion-v1-5` (`unet/`, `vae/`, `scheduler/`)

## Build and export

Run from the repository root:

```bash
mkdir -p docker/mock-bench/runtime
cp -a /path/to/tested/venv-hif8 docker/mock-bench/runtime/venv

docker build \
  -f docker/mock-bench/Dockerfile \
  -t drivevla-ross-qwen3vl:20261208 .

docker save \
  drivevla-ross-qwen3vl:20261208 \
  | gzip -1 > drivevla-ross-qwen3vl-20261208.tar.gz

rm -rf docker/mock-bench/runtime
```

The `runtime/venv` staging directory is intentionally ignored by Git. It is
copied into the image and makes the resulting image independent of the
originating host's virtualenv and shared filesystem.

## Load and run on another host

```bash
gunzip -c drivevla-ross-qwen3vl-20261208.tar.gz | docker load
```

Mount the two checkpoints and result directory as application data. The Ascend
driver and device nodes are host hardware interfaces and must be passed through:

```bash
mkdir -p results

NPROC=8
NPU_ARGS=(
  --runtime=ascend
  --ipc=host
  --net=host
  --ulimit memlock=-1:-1
  -e "ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7"
  --device=/dev/davinci0 --device=/dev/davinci1
  --device=/dev/davinci2 --device=/dev/davinci3
  --device=/dev/davinci4 --device=/dev/davinci5
  --device=/dev/davinci6 --device=/dev/davinci7
  --device=/dev/davinci_manager
  --device=/dev/hisi_hdc
  --device=/dev/hisi_soc_cache_mgmt
  --device=/dev/ummu
  --device=/dev/uburma
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware
  -v /usr/local/dcmi:/usr/local/dcmi
  -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi
  -v /usr/bin/hccn_tool:/usr/bin/hccn_tool
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro
)

docker run --rm -it "${NPU_ARGS[@]}" \
  -e NPROC="$NPROC" \
  -v /path/to/Qwen3-VL-8B-Instruct:/models/Qwen3-VL-8B-Instruct:ro \
  -v /path/to/stable-diffusion-v1-5:/models/stable-diffusion-v1-5:ro \
  -v "$PWD/results:/outputs" \
  drivevla-ross-qwen3vl:20261208
```

Defaults are 8 ranks, micro-batch size 24 per rank, 50 steps, and MFU
measurement over steps 21–50. MBS=24 is the highest successful tested point
(88.6 GB peak HBM); MBS=32 OOMs. Override the controls with environment
variables:

```bash
docker run --rm -it \
  "${NPU_ARGS[@]}" \
  -e BATCH_SIZE=20 -e STEPS=20 \
  -v /path/to/Qwen3-VL-8B-Instruct:/models/Qwen3-VL-8B-Instruct:ro \
  -v /path/to/stable-diffusion-v1-5:/models/stable-diffusion-v1-5:ro \
  -v "$PWD/results:/outputs" \
  drivevla-ross-qwen3vl:20261208
```

Check the image and mounted model without starting training:

```bash
docker run --rm --runtime=ascend \
  "${NPU_ARGS[@]:1}" \
  -v /path/to/Qwen3-VL-8B-Instruct:/models/Qwen3-VL-8B-Instruct:ro \
  -v /path/to/stable-diffusion-v1-5:/models/stable-diffusion-v1-5:ro \
  drivevla-ross-qwen3vl:20261208 --check
```

The stock backbone reference measurement on `ott9-a52` was 0.796 s per
rank-step, 10.05 samples/s, and 30.15k tokens/s over eight ranks. ROSS adds the
Stable Diffusion UNet/VAE branch and is measured separately by the trainer.

The final image was validated on eight NPUs with one real ROSS optimizer step:
2,500 image tokens, 489 prompt/action/template tokens, 46.0 GB peak HBM, and
4.62 s for the first step. The run reported `action_loss=15.2150`,
`ross_loss=0.8012`, and total `loss=16.6459`.
