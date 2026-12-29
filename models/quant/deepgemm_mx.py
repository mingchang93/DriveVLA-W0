# -*- coding: utf-8 -*-
"""Opt-in DeepGEMM-Ascend matmul backend for FSDPTurbo MXFP8 Linear layers.

The quantization itself stays on torch_npu/FSDPTurbo (E4M3 data + E8M0
block-32 scales); only the quantized matmul is swapped to DeepGEMM's dense
FP8 kernel. Default backend remains ``npu`` (torch_npu.npu_quant_matmul).
"""
import torch

_RECIPE = (1, 1, 32)


def deepgemm_available() -> bool:
    """DeepGEMM-Ascend importable and exposes the dense FP8 GEMM binding."""
    try:
        import deep_gemm
    except Exception:
        return False
    return hasattr(deep_gemm, "fp8_gemm_nn") and hasattr(deep_gemm, "fp8_gemm_nt")


def _e8m0_to_fp32(scale):
    """uint8(UE8M0) or float8_e8m0 -> float32 exponent-bit scales.

    DeepGEMM accepts float32 scale factors whose 23 mantissa bits are zero and
    only the 8-bit exponent is used. 56/64-bit packing is handled by DeepGEMM's
    transform_sf_into_required_layout.
    """
    if scale.dtype != torch.uint8:
        if scale.element_size() != 1:
            raise TypeError("unsupported MX scale dtype: %s" % (scale.dtype,))
        scale = scale.contiguous().view(torch.uint8)
    scale = scale.contiguous()
    return (scale.to(torch.int32) << 23).view(torch.float32)


def _scale_a_to_fp32(scale, m, k):
    """per-token scale: [M, ceil(K/64), 2] (or [M, ceil(K/32)]) -> [M, K/32] fp32."""
    kblocks = (k + 31) // 32
    if scale.dim() == 3 and scale.shape[-1] == 2:
        if scale.shape[0] != m:
            raise ValueError("pertoken scale M mismatch: %s vs %d" % (tuple(scale.shape), m))
        pairs = scale.shape[1]
        if pairs * 2 < kblocks:
            raise ValueError("pertoken scale K mismatch: %s vs K=%d" % (tuple(scale.shape), k))
        u8 = scale.reshape(m, pairs * 2)[:, :kblocks]
    elif scale.dim() == 2 and scale.shape == (m, kblocks):
        u8 = scale
    else:
        raise ValueError("unexpected pertoken scale shape %s for M=%d K=%d"
                         % (tuple(scale.shape), m, k))
    return _e8m0_to_fp32(u8)


def _scale_b_to_fp32(scale, n, k):
    """weight scale: [ceil(K/64), N, 2] (or [ceil(K/32), N] / [N, ceil(K/32)]) -> [K/32, N] fp32."""
    kblocks = (k + 31) // 32
    if scale.dim() == 3 and scale.shape[-1] == 2:
        pairs, n_s = scale.shape[0], scale.shape[1]
        if n_s != n or pairs * 2 < kblocks:
            raise ValueError("weight scale shape mismatch: %s for N=%d K=%d"
                             % (tuple(scale.shape), n, k))
        # [pairs, N, 2] -> [pairs, 2, N] -> [kblocks, N]
        u8 = scale.permute(0, 2, 1).reshape(pairs * 2, n)[:kblocks, :]
    elif scale.dim() == 2 and scale.shape == (kblocks, n):
        u8 = scale
    elif scale.dim() == 2 and scale.shape == (n, kblocks):
        u8 = scale.t()
    else:
        raise ValueError("unexpected weight scale shape %s for N=%d K=%d"
                         % (tuple(scale.shape), n, k))
    return _e8m0_to_fp32(u8)


def mx_quant_matmul_deepgemm(
    input_tensor,
    weight,
    scale,
    pertoken_scale=None,
    output_dtype=None,
    scale_dtype=None,
    pertoken_scale_dtype=None,
    group_sizes=None,
):
    """Drop-in replacement for FSDPTurbo's ``mx_quant_matmul`` (group_sizes=[1,1,32]).

    Semantics: output = input_tensor[M,K] @ weight[K,N], both FP8 E4M3 with
    block-32 E8M0 scales; input/weight scales follow the torch_npu
    dual-axis packed layouts. Maps to DeepGEMM ``fp8_gemm_nn`` with
    ``recipe=(1, 1, 32)``.
    """
    if group_sizes is not None and tuple(group_sizes) != (1, 1, 32):
        raise ValueError("DeepGEMM backend only supports group_sizes=[1,1,32], got %r"
                         % (group_sizes,))
    if pertoken_scale is None or scale is None:
        raise ValueError("DeepGEMM backend requires both pertoken_scale and weight scale")
    if input_tensor.dim() != 2 or weight.dim() != 2:
        raise ValueError("DeepGEMM backend expects 2D operands, got %s x %s"
                         % (tuple(input_tensor.shape), tuple(weight.shape)))
    m, k = input_tensor.shape
    kb, n = weight.shape
    if kb != k:
        raise ValueError("matmul K mismatch: input %s vs weight %s"
                         % (tuple(input_tensor.shape), tuple(weight.shape)))
    out_dtype = output_dtype or torch.bfloat16
    if out_dtype not in (torch.bfloat16, torch.float32):
        raise TypeError("DeepGEMM backend only supports bf16/fp32 output, got %s" % (out_dtype,))

    import deep_gemm

    sfa = _scale_a_to_fp32(pertoken_scale, m, k)
    sfb = _scale_b_to_fp32(scale, n, k)
    out = torch.empty((m, n), dtype=out_dtype, device=input_tensor.device)
    deep_gemm.fp8_gemm_nn((input_tensor, sfa), (weight, sfb), out, recipe=_RECIPE)
    return out


def install_deepgemm_backend():
    """Route FSDPTurbo's MXLinear matmuls to DeepGEMM (process-local, opt-in)."""
    if not deepgemm_available():
        raise RuntimeError(
            "DeepGEMM backend requested but deep_gemm is not importable; "
            "check PYTHONPATH / DeepGEMM-Ascend build")
    from fsdp_turbo.quantization.mx_formats import mx_linear
    mx_linear.mx_quant_matmul = mx_quant_matmul_deepgemm
    return True
