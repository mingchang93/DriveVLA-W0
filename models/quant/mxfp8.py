# -*- coding: utf-8 -*-
"""MXFP8 量化线性层：直接导入 FSDPTurbo 包里的实现。

参考：reference-packages/FSDPTurbo/fsdp_turbo/quantization/
  - mxfp8_config.py       MXFP8LinearConfig（E4M3 / HYBRID）
  - mx_formats/mx_linear.py  MXLinear、mx_mm
  - mx_formats/mx_tensor.py  MXTensor（dual-axis 块共享指数量化）

本文件只做 HF Trainer + DeepSpeed 这条线上的接线：把符合范围的 nn.Linear
原地换成 FSDPTurbo 的 MXLinear，apply / ignore / min_features 的口径与
hif8_cts.py 的 convert_to_hif8_cts 完全一致。

与 FSDPTurbo 训练路径唯一的差别：关掉 enable_fsdp_low_precision_all_gather。
该开关默认开启时，MXLinear.from_float 会把 weight Parameter 换成
PreQuantWeight（只由 FSDP 的 all-gather 钩子消费）；本仓库是 DeepSpeed ZeRO，
Parameter 必须保持普通 bf16 张量，分片、优化器状态和 ckpt 才照旧。关掉后
from_float 只改 __class__ 和配置属性，weight / bias 仍是原来的 Parameter 对象。
"""
import torch.nn as nn

DEFAULT_APPLY = ("model.language_model.layers.",)
DEFAULT_IGNORE = ("lm_head", "o_proj")
SMALL_LINEAR_DIM = 64   # 对应 FSDPTurbo 的 _SMALL_LINEAR_DIM / _SMALL_LINEAR_DIM

# 与 FSDPTurbo Format 枚举里的 MX 两种格式对应（E4M3 / HYBRID）。
# HIF8 不走 MX 路径（dual-axis kernel 拒绝 hifloat8），W4A8 不是 MXFP8。
FORMATS = ("e4m3", "hybrid")
BACKENDS = ("npu", "deepgemm")


def _load():
    from fsdp_turbo.quantization.mxfp8_config import MXFP8LinearConfig
    from fsdp_turbo.quantization.mx_formats.mx_linear import MXLinear
    return MXFP8LinearConfig, MXLinear


def mxfp8_available() -> bool:
    """FSDPTurbo 包与 torch_npu 的 MXFP8 原语都可用时返回 True。"""
    try:
        _load()
        import torch_npu
        from fsdp_turbo.ops.registry import _OPERATOR_REGISTRY
    except Exception:
        return False
    if not all(
        hasattr(torch_npu, name)
        for name in (
            "npu_dynamic_mx_quant_with_dual_axis",
            "npu_quant_matmul",
            "float8_e8m0fnu",
        )
    ):
        return False
    # fsdp_turbo/ops/__init__.py 用 try/except ImportError 吞掉 npu 包导入失败；
    # 一旦 npu 算子没注册，dispatch 会静默回退到 CPU 实现。这里显式确认两个
    # MX 算子确实注册在 'npu' 设备上。
    return all(
        "npu" in _OPERATOR_REGISTRY.get(op, {})
        for op in ("dynamic_mx_quant_with_dual_axis", "mx_quant_matmul")
    )


def convert_to_mxfp8(
    model: nn.Module,
    apply=DEFAULT_APPLY,
    ignore=DEFAULT_IGNORE,
    quant_format="e4m3",
    min_features: int = SMALL_LINEAR_DIM,
    backend: str = "npu",
):
    """把符合范围的 nn.Linear 原地换成 FSDPTurbo 的 MXLinear。

    apply:         fqn 里含这些子串之一才量化（空元组表示不限制）
    ignore:        fqn 里含这些子串之一就排除，优先级高于 apply
    quant_format:  e4m3 = 激活/权重/梯度全 e4m3；hybrid = 梯度 e5m2
    min_features:  in/out 任一小于它就跳过（口径同 hif8）
    backend:       npu = 原 torch_npu.npu_quant_matmul 路径（默认）；
                   deepgemm = 仅把 MXLinear 的矩乘切到 DeepGEMM-Ascend
    返回 (换掉的 fqn 列表, 被排除的 Linear fqn 列表)
    """
    fmt = str(quant_format or "").strip().lower()
    if fmt not in FORMATS:
        raise ValueError("--mxfp8 只支持 %s，收到 %r" % (" / ".join(FORMATS), quant_format))
    backend = str(backend or "npu").strip().lower()
    if backend not in BACKENDS:
        raise ValueError("--mxfp8_backend 只支持 %s，收到 %r" % (" / ".join(BACKENDS), backend))
    if backend == "deepgemm":
        from models.quant.deepgemm_mx import install_deepgemm_backend
        install_deepgemm_backend()
    if not mxfp8_available():
        raise RuntimeError(
            "MXFP8 不可用：需要可导入的 fsdp_turbo 包（其 ops.npu 需成功导入并注册 "
            "npu 版 dynamic_mx_quant_with_dual_axis / mx_quant_matmul）以及 torch_npu 原语")
    MXFP8LinearConfig, MXLinear = _load()
    config = MXFP8LinearConfig(
        quant_format=fmt.upper(),
        block_size=32,
        enable_fsdp_low_precision_all_gather=False,
        mxfp8_apply_modules=list(apply),
        mxfp8_ignored_modules=list(ignore),
        fsdp_world_size=1,
    )

    converted, skipped = [], []

    def _walk(mod, prefix):
        for name, child in list(mod.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear):
                if any(p in full for p in ignore):
                    skipped.append(full)
                elif apply and not any(p in full for p in apply):
                    skipped.append(full)
                elif min(child.in_features, child.out_features) < min_features:
                    skipped.append(full)
                else:
                    setattr(mod, name, MXLinear.from_float(child, config=config))
                    converted.append(full)
            else:
                _walk(child, full)

    _walk(model, "")
    return converted, skipped
