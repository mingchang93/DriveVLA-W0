# -*- coding: utf-8 -*-
"""MXFP8 线性层的数值自检：接进训练之前先确认前向/反向都对。

参照 tools/zyc/test_hif8_cts.py；量化实现直接导入 FSDPTurbo 包
（fsdp_turbo.quantization.mx_formats.mx_linear.MXLinear）。需要 NPU。

用法（容器里，PYTHONPATH 含 FSDPTurbo 与仓库根）：
    python tools/zyc/test_mxfp8.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
try:
    import fsdp_turbo  # noqa: F401
except ImportError:
    sys.path.insert(0, os.environ.get("FSDP_TURBO_PATH", "/mnt/sfs_turbo/lmc/FSDPTurbo"))

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.quant.mxfp8 import convert_to_mxfp8, mxfp8_available

DEV = "npu:0"
torch.manual_seed(42)
torch.npu.manual_seed_all(42)

print("mxfp8 可用:", mxfp8_available())
if not mxfp8_available():
    raise SystemExit("环境缺 fsdp_turbo 包或 torch_npu 的 MXFP8 原语，退出")

from fsdp_turbo.quantization.core.pre_quant_weight import PreQuantWeight  # noqa: E402
from fsdp_turbo.quantization.mx_formats.mx_linear import MXLinear  # noqa: E402


def rel(a, b):
    """a 相对 b 的相对误差（按 L2 范数）。"""
    a = a.float()
    b = b.float()
    return (a - b).norm().item() / max(b.norm().item(), 1e-12)


def run_case(shape, K, M, fmt, tag):
    x_f32 = torch.randn(*shape, K, device=DEV, dtype=torch.float32)
    w_f32 = torch.randn(M, K, device=DEV, dtype=torch.float32) * (K ** -0.5)
    g_f32 = torch.randn(*shape, M, device=DEV, dtype=torch.float32)

    print("\n===== [%s] %s  x=%s  K=%d M=%d ====="
          % (fmt, tag, tuple(shape) + (K,), K, M))

    # --- fp32 真值 ---
    xf = x_f32.clone().requires_grad_(True)
    wf = w_f32.clone().requires_grad_(True)
    yf = F.linear(xf, wf)
    yf.backward(g_f32)

    # --- bf16 普通矩阵乘（基线）---
    xb = x_f32.bfloat16().clone().requires_grad_(True)
    wb = w_f32.bfloat16().clone().requires_grad_(True)
    yb = F.linear(xb, wb)
    yb.backward(g_f32.bfloat16())

    # --- MXFP8 ---
    holder = nn.Sequential(nn.Linear(K, M, bias=False)).to(DEV).bfloat16()
    w_before = holder[0].weight
    with torch.no_grad():
        holder[0].weight.copy_(w_f32.bfloat16())
    conv, skip = convert_to_mxfp8(holder, apply=(), ignore=(), quant_format=fmt)
    assert len(conv) == 1 and not skip, (conv, skip)
    qlin = holder[0]
    assert isinstance(qlin, MXLinear), type(qlin)
    assert qlin.weight is w_before, "权重 Parameter 对象被换掉了"
    assert not isinstance(qlin.weight, PreQuantWeight), "权重被包成了 PreQuantWeight"

    xh = x_f32.bfloat16().clone().requires_grad_(True)
    yh = qlin(xh)
    yh.backward(g_f32.bfloat16())

    print("  前向  bf16 vs fp32 : %.4e" % rel(yb, yf))
    print("  前向  mxfp8 vs fp32: %.4e" % rel(yh, yf))
    print("  前向  mxfp8 vs bf16: %.4e" % rel(yh, yb))
    print("  dx    bf16 vs fp32 : %.4e" % rel(xb.grad, xf.grad))
    print("  dx    mxfp8 vs fp32: %.4e" % rel(xh.grad, xf.grad))
    print("  dw    bf16 vs fp32 : %.4e" % rel(wb.grad, wf.grad))
    print("  dw    mxfp8 vs fp32: %.4e" % rel(qlin.weight.grad, wf.grad))
    print("  形状  y=%s dx=%s dw=%s" % (
        tuple(yh.shape), tuple(xh.grad.shape), tuple(qlin.weight.grad.shape)))
    assert yh.shape == yb.shape, "前向形状不符"
    assert xh.grad.shape == xb.grad.shape, "dx 形状不符"
    assert qlin.weight.grad.shape == wb.grad.shape, "dw 形状不符"
    assert torch.isfinite(yh).all(), "前向出现 NaN/Inf"
    assert torch.isfinite(xh.grad).all(), "dx 出现 NaN/Inf"
    assert torch.isfinite(qlin.weight.grad).all(), "dw 出现 NaN/Inf"


for fmt in ("e4m3", "hybrid"):
    # 二维 / 三维（transformer 里就是 [B, L, C]）/ 非方阵
    run_case((4096,), 2048, 2048, fmt, "二维")
    run_case((6, 1400), 2048, 2048, fmt, "三维 贴近真实 2VA 形状")
    run_case((6, 1400), 2048, 6144, fmt, "三维 非方阵")

# --- 非 32 倍数的 token 数（真实 batch 里常见）---
run_case((17,), 256, 128, "e4m3", "非 32 倍数行")

# --- bias 路径 ---
print("\n===== bias 路径 =====")
holder = nn.Sequential(nn.Linear(512, 512, bias=True)).to(DEV).bfloat16()
convert_to_mxfp8(holder, apply=(), ignore=(), quant_format="e4m3")
q = holder[0]
x = torch.randn(8, 512, device=DEV, dtype=torch.bfloat16, requires_grad=True)
y = q(x)
y.sum().backward()
print("  bias.grad 形状 %s  有限 %s" % (tuple(q.bias.grad.shape), bool(torch.isfinite(q.bias.grad).all())))
assert q.bias.grad is not None, "bias 没有梯度"
assert torch.isfinite(y).all(), "bias 前向出现 NaN/Inf"

# --- 整模替换 + apply/ignore/min_features 口径 ---
print("\n===== 模块替换 =====")
m = nn.Module()
m.model = nn.Module()
m.model.language_model = nn.Module()
m.model.language_model.layers = nn.ModuleList([
    nn.Linear(128, 128),
    nn.Linear(128, 128),
])
m.lm_head = nn.Linear(128, 64)
m.o_proj = nn.Linear(128, 128)
m.small = nn.Linear(32, 32)
m = m.to(DEV).bfloat16()
conv, skip = convert_to_mxfp8(m, quant_format="e4m3")
print("  默认口径: converted=%d skipped=%d" % (len(conv), len(skip)))
print("  converted:", conv)
print("  skipped  :", skip)
assert set(conv) == {"model.language_model.layers.0", "model.language_model.layers.1"}, conv
assert "lm_head" in skip and "o_proj" in skip, skip
n_q = sum(1 for _ in m.modules() if isinstance(_, MXLinear))
assert n_q == 2, "实际 MXLinear 数量 %d != 2" % n_q
assert isinstance(m.small, nn.Linear) and not isinstance(m.small, MXLinear), "小矩阵不该量化"

out = m.model.language_model.layers[0](
    torch.randn(4, 128, device=DEV, dtype=torch.bfloat16))
print("  前向通过，输出形状", tuple(out.shape))

for bad in ("hif8", "w4a8", ""):
    try:
        convert_to_mxfp8(m, quant_format=bad)
    except ValueError:
        pass
    else:
        raise AssertionError("非法格式 %r 未被拒绝" % (bad,))

print("\n全部通过")
