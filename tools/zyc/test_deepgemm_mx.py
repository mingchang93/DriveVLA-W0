# -*- coding: utf-8 -*-
"""MXFP8 DeepGEMM 后端自检：同一 Linear/输入，torch_npu 路径 vs DeepGEMM 路径。

用法（容器里，PYTHONPATH 含 DeepGEMM-Ascend、FSDPTurbo 与仓库根）：
    python tools/zyc/test_deepgemm_mx.py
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

from models.quant.deepgemm_mx import deepgemm_available
from models.quant.mxfp8 import convert_to_mxfp8, mxfp8_available

DEV = "npu:0"
torch.manual_seed(42)
torch.npu.manual_seed_all(42)

assert mxfp8_available(), "torch_npu MXFP8 primitives unavailable"
assert deepgemm_available(), "deep_gemm unavailable in PYTHONPATH"


def rel(a, b):
    a = a.float()
    b = b.float()
    return (a - b).norm().item() / max(b.norm().item(), 1e-12)


def run_case(shape, K, M, fmt="e4m3"):
    x = torch.randn(*shape, K, device=DEV, dtype=torch.bfloat16)
    w = torch.randn(M, K, device=DEV, dtype=torch.bfloat16) * (K ** -0.5)
    g = torch.randn(*shape, M, device=DEV, dtype=torch.bfloat16)

    results = {}
    for backend in ("npu", "deepgemm"):
        holder = nn.Sequential(nn.Linear(K, M, bias=False)).to(DEV).bfloat16()
        with torch.no_grad():
            holder[0].weight.copy_(w)
        w_obj = holder[0].weight
        conv, skipped = convert_to_mxfp8(holder, apply=(), ignore=(), quant_format=fmt, backend=backend)
        assert len(conv) == 1 and not skipped, (conv, skipped)
        assert holder[0].weight is w_obj, "weight Parameter object was replaced"
        xh = x.clone().requires_grad_(True)
        y = holder[0](xh)
        y.backward(g)
        results[backend] = (y.detach().clone(), xh.grad.detach().clone(), holder[0].weight.grad.detach().clone())
        assert torch.isfinite(y).all() and torch.isfinite(xh.grad).all() and torch.isfinite(holder[0].weight.grad).all()

    yn, dxn, dwn = results["npu"]
    yd, dxd, dwd = results["deepgemm"]
    print("%s x=%s K=%d M=%d: fwd_rel=%.3e dx_rel=%.3e dw_rel=%.3e exact=%s"
          % (fmt, tuple(shape) + (K,), K, M,
             rel(yd, yn), rel(dxd, dxn), rel(dwd, dwn),
             (torch.equal(yd, yn), torch.equal(dxd, dxn), torch.equal(dwd, dwn))))
    assert yd.shape == yn.shape and dxd.shape == dxn.shape and dwd.shape == dwn.shape
    # DeepGEMM's FP8 kernel is expected to match the torch_npu MXFP8 path closely.
    for name, a, b in (("fwd", yd, yn), ("dx", dxd, dxn), ("dw", dwd, dwn)):
        assert rel(a, b) < 1e-2, (name, rel(a, b))


# 2D / 3D / non-32-multiple rows / language-layer-like shapes
run_case((17,), 256, 128)
run_case((2, 33), 1024, 512)
run_case((64,), 2048, 2048)

try:
    nn_l = nn.Sequential(nn.Linear(64, 64, bias=False)).to(DEV).bfloat16()
    convert_to_mxfp8(nn_l, apply=(), ignore=(), quant_format="e4m3", backend="bad")
except ValueError:
    pass
else:
    raise AssertionError("invalid backend was not rejected")

print("ALL PASS")
