# Self-contained Qwen3-VL-8B benchmark image

The image contains:

- Ascend 950 / CANN 9.2 runtime
- the tested Python 3.12 environment with `torch` 2.11 and `torch_npu` 2.11
- vendored Transformers 4.56 with the Qwen3-VL implementation
- the throughput harness and a reference result
- the complete 64-sample `2500 image + 500 text` mock dataset

The only external application input is the model checkpoint. Mount it at
`/models/Qwen3-VL-8B-Instruct`.

## Build and export

Run from the repository root:

```bash
mkdir -p docker/mock-bench/runtime
cp -a /path/to/tested/venv-hif8 docker/mock-bench/runtime/venv

docker build \
  -f docker/mock-bench/Dockerfile \
  -t drivevla-qwen3vl-bench:20261208 .

docker save \
  drivevla-qwen3vl-bench:20261208 \
  | gzip -1 > drivevla-qwen3vl-bench-20261208.tar.gz

rm -rf docker/mock-bench/runtime
```

The `runtime/venv` staging directory is intentionally ignored by Git. It is
copied into the image and makes the resulting image independent of the
originating host's virtualenv and shared filesystem.

## Load and run on another host

```bash
gunzip -c drivevla-qwen3vl-bench-20261208.tar.gz | docker load

docker run --rm -it \
  --runtime=ascend \
  --ipc=host \
  --net=host \
  -e ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -v /path/to/Qwen3-VL-8B-Instruct:/models/Qwen3-VL-8B-Instruct:ro \
  -v "$PWD/results:/outputs" \
  drivevla-qwen3vl-bench:20261208
```

Defaults are 8 ranks, batch size 1 per rank, 50 steps, and MFU measurement over
steps 21–50. Override them with environment variables or harness arguments:

```bash
docker run --rm -it \
  --runtime=ascend --ipc=host --net=host \
  -e ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  -e BATCH_SIZE=1 -e STEPS=20 -e WARMUP=10 \
  -v /path/to/Qwen3-VL-8B-Instruct:/models/Qwen3-VL-8B-Instruct:ro \
  -v "$PWD/results:/outputs" \
  drivevla-qwen3vl-bench:20261208
```

Check the image and mounted model without starting training:

```bash
docker run --rm --runtime=ascend \
  -v /path/to/Qwen3-VL-8B-Instruct:/models/Qwen3-VL-8B-Instruct:ro \
  drivevla-qwen3vl-bench:20261208 --check
```

The reference measurement on `ott9-a52` was 0.796 s per rank-step, 10.05
samples/s, and 30.15k tokens/s over eight ranks. Useful MFU was 57.76%;
executed MFU including gradient-checkpoint recomputation was 74.56%.
