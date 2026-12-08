# Self-contained Qwen3-VL-8B backbone benchmark image for Ascend 950/CANN 9.2.
#
# The only application data mounted at runtime is the model checkpoint:
#   -v /path/to/Qwen3-VL-8B-Instruct:/models/Qwen3-VL-8B-Instruct:ro
#
# The model files, torch/CANN runtime, vendored Transformers, benchmark code,
# and mock dataset are all provided by this image or that model mount.
FROM swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.2.0-950-openeuler24.03-py3.12

LABEL org.opencontainers.image.title="DriveVLA-W0 Qwen3-VL mock benchmark"
LABEL org.opencontainers.image.description="Self-contained Ascend NPU Qwen3-VL-8B backbone throughput probe"
LABEL org.opencontainers.image.source="https://github.com/mingchang93/DriveVLA-W0"

ENV VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/opt/drivevla/vendor/transformers/src \
    CPU_AFFINITY_CONF=1 \
    PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
    ASCEND_LAUNCH_BLOCKING=0 \
    HCCL_CONNECT_TIMEOUT=120 \
    NPROC=8 \
    BATCH_SIZE=1 \
    STEPS=50 \
    WARMUP=20 \
    ATTN=sdpa \
    OUTPUT_PATH=/outputs/result.json

WORKDIR /opt/drivevla

# This is the exact tested Python environment (torch 2.11, torch_npu 2.11,
# Transformers dependencies, DeepSpeed, and image-processing packages). The
# build context is prepared with docker/mock-bench/prepare-context.sh.
COPY docker/mock-bench/runtime/venv /opt/venv
COPY reference/transformers/src /opt/drivevla/vendor/transformers/src
COPY tools/mock_backbone_bench.py /opt/drivevla/mock_backbone_bench.py
COPY tools/mock_backbone_result_20261208.json /opt/drivevla/reference-result.json
COPY docker/mock_data /opt/drivevla/data/mock_2500img_500txt
COPY docker/mock-bench/run-mock-bench.sh /usr/local/bin/run-mock-bench

RUN rm -f /opt/venv/bin/python3.12 \
    && ln -s /usr/local/python3.12.15/bin/python3.12 /opt/venv/bin/python3.12 \
    && sed -i 's#^home = .*#home = /usr/local/python3.12.15/bin#' /opt/venv/pyvenv.cfg \
    && chmod 0755 /usr/local/bin/run-mock-bench \
    && mkdir -p /models /outputs \
    && TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -c 'import importlib.metadata as m, os; import torch, transformers; assert os.path.isfile("/opt/drivevla/vendor/transformers/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py"); print(torch.__version__, m.version("torch-npu"), transformers.__version__, "qwen3_vl=present")'

VOLUME ["/models", "/outputs"]
ENTRYPOINT ["/usr/local/bin/run-mock-bench"]
