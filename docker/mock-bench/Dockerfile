# Self-contained Qwen3-VL-8B backbone benchmark image for Ascend 950/CANN 9.2.
#
# The only application data mounted at runtime is the model checkpoint:
#   -v /path/to/Qwen3-VL-8B-Instruct:/models/Qwen3-VL-8B-Instruct:ro
#
# The model files, torch/CANN runtime, vendored Transformers, benchmark code,
# and mock dataset are all provided by this image or that model mount.
FROM drivervla-torch-npu2.14.0-cann9.2.0-950-openeuler24.03-py3.12:v1

LABEL org.opencontainers.image.title="DriveVLA-W0 Qwen3-VL mock benchmark"
LABEL org.opencontainers.image.description="Self-contained Ascend NPU Qwen3-VL-8B backbone throughput probe"
LABEL org.opencontainers.image.source="https://github.com/mingchang93/DriveVLA-W0"

ENV PYTHONUNBUFFERED=1 \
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

COPY reference/transformers/src /opt/drivevla/vendor/transformers/src
COPY tools/mock_backbone_bench.py /opt/drivevla/mock_backbone_bench.py
COPY tools/mock_backbone_result_20261208.json /opt/drivevla/reference-result.json
COPY docker/mock_data /opt/drivevla/data/mock_2500img_500txt
COPY docker/mock-bench/run-mock-bench.sh /usr/local/bin/run-mock-bench

RUN chmod 0755 /usr/local/bin/run-mock-bench \
    && mkdir -p /models /outputs \
    && python - <<'PY'
import torch
import torch_npu
import transformers
from transformers import Qwen3VLForConditionalGeneration

print("torch", torch.__version__)
print("torch_npu", torch_npu.__version__)
print("transformers", transformers.__version__)
print("qwen3vl", Qwen3VLForConditionalGeneration.__name__)
PY

VOLUME ["/models", "/outputs"]
ENTRYPOINT ["/usr/local/bin/run-mock-bench"]
