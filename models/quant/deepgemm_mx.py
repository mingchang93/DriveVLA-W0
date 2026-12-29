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


def _as_packed_int16(scale):
    """View paired UE8M0 bytes [..., pairs, 2] as packed int16 [..., pairs].

    torch_npu dual-axis MX scales are uint8 pairs along the last dim; DeepGEMM
    consumes the same pair as one int16.  View-only (no device arithmetic).
    """
    if scale.dtype == torch.int16:
        return scale
    if scale.element_size() != 1:
        raise TypeError("unsupported MX scale dtype: %s" % (scale.dtype,))
    if scale.shape[-1] != 2:
        raise ValueError("expected packed UE8M0 scale pairs, got shape %s" % (tuple(scale.shape),))
    return scale.contiguous().view(torch.int16).squeeze(-1)


def _scale_a(scale, m, k):
    """per-token scale: [M, ceil(K/64), 2] -> packed int16 [M, ceil(K/64)]."""
    pairs = ((k + 31) // 32 + 1) // 2
    if scale.dim() == 3 and scale.shape[-1] == 2:
        if scale.shape[0] != m or scale.shape[1] < pairs:
            raise ValueError("pertoken scale shape mismatch: %s for M=%d K=%d"
                             % (tuple(scale.shape), m, k))
        return _as_packed_int16(scale)[:, :pairs]
    if scale.dim() == 2 and scale.dtype == torch.int16 and scale.shape[0] == m:
        return scale[:, :pairs]
    raise ValueError("unexpected pertoken scale shape %s for M=%d K=%d"
                     % (tuple(scale.shape), m, k))


def _scale_b(scale, n, k):
    """weight scale: [ceil(K/64), N, 2] -> packed int16 [ceil(K/64), N]."""
    pairs = ((k + 31) // 32 + 1) // 2
    if scale.dim() == 3 and scale.shape[-1] == 2:
        if scale.shape[1] != n or scale.shape[0] < pairs:
            raise ValueError("weight scale shape mismatch: %s for N=%d K=%d"
                             % (tuple(scale.shape), n, k))
        return _as_packed_int16(scale)[:pairs, :]
    if scale.dim() == 2 and scale.dtype == torch.int16 and scale.shape[0] == n:
        # already transposed form [N, pairs] from an external caller
        return scale[:, :pairs].t()
    if scale.dim() == 2 and scale.dtype == torch.int16 and scale.shape[1] == n:
        return scale[:pairs, :]
    raise ValueError("unexpected weight scale shape %s for N=%d K=%d"
                     % (tuple(scale.shape), n, k))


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

    sfa = _scale_a(pertoken_scale, m, k)
    sfb = _scale_b(scale, n, k)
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
