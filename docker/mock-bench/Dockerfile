# Self-contained DriveVLA-W0 Qwen3-VL-8B ROSS training image.
#
# The only application data mounted at runtime are model checkpoints:
#   -v /path/to/Qwen3-VL-8B-Instruct:/models/Qwen3-VL-8B-Instruct:ro
#   -v /path/to/stable-diffusion-v1-5:/models/stable-diffusion-v1-5:ro
#
# CANN, the Python environment, training code, action tokenizer, and synthetic
# two-image dataset are all contained in this image.
FROM swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.2.0-950-openeuler24.03-py3.12

LABEL org.opencontainers.image.title="DriveVLA-W0 Qwen3-VL mock benchmark"
LABEL org.opencontainers.image.description="Self-contained Ascend NPU Qwen3-VL-8B backbone throughput probe"
LABEL org.opencontainers.image.source="https://github.com/mingchang93/DriveVLA-W0"

ENV VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/opt/drivevla:/opt/drivevla/reference/Qwen2.5-VL/qwen-vl-finetune:/opt/drivevla/reference/transformers/src \
    CPU_AFFINITY_CONF=1 \
    PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
    ASCEND_LAUNCH_BLOCKING=0 \
    HCCL_CONNECT_TIMEOUT=120 \
    NPROC=8 \
    BATCH_SIZE=1 \
    STEPS=50 \
    ATTN=fa2 \
    OUTPUT_PATH=/outputs/result.json

WORKDIR /opt/drivevla

# This is the exact tested Python environment (torch 2.11, torch_npu 2.11,
# Transformers dependencies, DeepSpeed, and image-processing packages). The
# build context is prepared with docker/mock-bench/prepare-context.sh.
COPY docker/mock-bench/runtime/venv /opt/venv
COPY reference/transformers/src /opt/drivevla/reference/transformers/src
COPY reference/Qwen2.5-VL/qwen-vl-finetune /opt/drivevla/reference/Qwen2.5-VL/qwen-vl-finetune
COPY configs /opt/drivevla/configs
COPY scripts /opt/drivevla/scripts
COPY utils /opt/drivevla/utils
COPY tools /opt/drivevla/tools
COPY tools/mock_backbone_bench.py /opt/drivevla/mock_backbone_bench.py
COPY tools/mock_backbone_result_20261208.json /opt/drivevla/reference-result.json
COPY docker/mock_data /opt/drivevla/data/mock_2500img_500txt
COPY docker/mock-bench/run-mock-bench.sh /usr/local/bin/run-mock-bench
COPY docker/mock-bench/run-ross-train.sh /usr/local/bin/run-ross-train

RUN rm -f /opt/venv/bin/python3.12 \
    && ln -s /usr/local/python3.12.15/bin/python3.12 /opt/venv/bin/python3.12 \
    && sed -i 's#^home = .*#home = /usr/local/python3.12.15/bin#' /opt/venv/pyvenv.cfg \
    && sed -i '1s|.*|#!/opt/venv/bin/python3|' /opt/venv/bin/torchrun \
    && chmod 0755 /usr/local/bin/run-mock-bench \
    && chmod 0755 /usr/local/bin/run-ross-train \
    && mkdir -p /models /outputs \
    && python tools/synth/synth_ross_from_mock.py \
        --source_image /opt/drivevla/data/mock_2500img_500txt/test_pic_h1600_w1600.jpg \
        --out_root /opt/drivevla/data/ross_mock \
        --num_scenes 64 \
        --prompt_repeats 25 \
    && TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -c 'import importlib.metadata as m, os; import torch, transformers; assert os.path.isfile("/opt/drivevla/reference/transformers/src/transformers/models/qwen3_vl/modeling_qwen3_vl_ross.py"); assert os.path.isfile("/opt/drivevla/configs/fast/tokenizer.json"); print(torch.__version__, m.version("torch-npu"), transformers.__version__, "ross=present")'

VOLUME ["/models", "/outputs"]
ENTRYPOINT ["/usr/local/bin/run-ross-train"]
