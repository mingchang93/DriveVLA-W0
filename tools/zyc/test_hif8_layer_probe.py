# -*- coding: utf-8 -*-
"""CPU 自检：HIF8_LAYER 的门控与列口径。不需要 NPU，也不需要 torch_npu。

    python tools/zyc/test_hif8_layer_probe.py

覆盖：时钟未注入不写、FROM 之前不写、EVERY 整除才写、WIN 段内每步都写、
角色过滤、以及 used/real/ratio/gnorm/zero_frac/zero_rows/ovr 的数值口径。
"""
import os
import sys
import tempfile

CSV = os.path.join(tempfile.mkdtemp(), "layer.csv")
os.environ["HIF8_LAYER"] = CSV
os.environ["HIF8_LAYER_FROM"] = "2000"
os.environ["HIF8_LAYER_EVERY"] = "10"
os.environ["HIF8_LAYER_ROLES"] = "g,w"
sys.path.insert(0, os.getcwd())

import torch
from models.quant import hif8_probe as P


def rows():
    if not os.path.exists(CSV):
        return []
    with open(CSV) as f:
        return [ln.strip().split(",") for ln in f if ln.strip()][1:]


# g: [[0,0,3],[0,0,0]] -> 6 元素、5 个零、1 整行为零、amax=3、‖g‖=3
g = torch.tensor([[0.0, 0.0, 3.0], [0.0, 0.0, 0.0]])
used = 2.0 / 224.0        # 举例：stale scale
dst = 224.0

assert P.ON, "HIF8_LAYER 开了就必须让量化器调 record()"
assert P.ENABLED is False, "HIF8_PROBE 没开，宽表不该跟着开"

# 1) 时钟没注入 -> 一行不写（宁可不写，也不写错的步号）
P.record("g", "L.g", g, used, dst)
assert rows() == [], rows()

# 2) FROM 之前不写
P.set_step(1999)
P.record("g", "L.g", g, used, dst)
assert rows() == [], rows()

# 3) FROM 那一步、EVERY=10 整除 -> 写
P.set_step(2000)
P.record("g", "L.g", g, used, dst)
r = rows()
assert len(r) == 1, r
step, role, label, numel, u, real, ratio, gn, zf, zr, ovr = r[0]
assert (step, role, label, numel) == ("2000", "g", "L.g", "6"), r[0]
# csv 是 %.6e/%.6f，往返后只剩 7 位有效数字，容差按此定
assert abs(float(u) - used) < 1e-6, u
assert abs(float(real) - 3.0 / 224.0) < 1e-6, real
assert abs(float(ratio) - 2.0 / 3.0) < 1e-4, ratio     # used/real
assert abs(float(gn) - 3.0) < 1e-4, gn                   # 未做 mean/normalize
assert abs(float(zf) - 5.0 / 6.0) < 1e-5, zf
assert abs(float(zr) - 0.5) < 1e-5, zr
# used*dst_max = 2.0，只有 3.0 那个元素越界；ovr 是 %.3e，容差 1e-4
assert abs(float(ovr) - 1.0 / 6.0) < 1e-4, ovr

# 4) 非整除步不写
P.set_step(2001)
P.record("g", "L.g", g, used, dst)
assert len(rows()) == 1, rows()

# 5) 角色过滤：x 不在 g,w 里
P.set_step(2010)
P.record("x", "L.x", g, used, 15.0)
assert len(rows()) == 1, rows()
P.record("w", "L.w", g, used, 15.0)
assert len(rows()) == 2, rows()

# 6) WIN 段内每步都写（2011 不整除 10，但在 [2000,2000+WIN) 里）
P.LAYER_WIN = 20
P.set_step(2011)
P.record("g", "L.g", g, used, dst)
assert len(rows()) == 3, rows()
P.LAYER_WIN = 0
P.set_step(2012)
P.record("g", "L.g", g, used, dst)
assert len(rows()) == 3, rows()

# 7) 全零张量不写（amax=0，ratio 无意义）
P.set_step(2020)
P.record("g", "L.zero", torch.zeros(4, 4), used, dst)
assert len(rows()) == 3, rows()

print("OK  %s  %d 行" % (CSV, len(rows())))
