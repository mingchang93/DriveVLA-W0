# -*- coding: utf-8 -*-
"""Per-sample HiF8 shared-scale probe.

Attach to a bf16 model before the Trainer wraps it.  For a few steps it
captures the input (role=x) and output gradient (role=g) of selected linear
layers and writes per-sample amax + quantization error under three recipes:

  shared    one scale for the whole microbatch (CTS as deployed)
  sample    one scale per sample
  token     one scale per row

The per-sample split is the microbatch layout the model actually sees:
[B, L, H] (or [B*L, H], reshaped with VLA_SHARED_SCALE_BATCH).  Padded rows
are reported separately from valid rows using the model's attention mask.

Env:
  VLA_SHARED_SCALE_PROBE=/path/out.csv
  VLA_SHARED_SCALE_STEPS=20
  VLA_SHARED_SCALE_LAYERS=0,7,14,21,27
  VLA_SHARED_SCALE_BATCH=12
  VLA_SHARED_SCALE_MAXTOK=256     output-space error token subsample
  VLA_SHARED_SCALE_FWD=15         forward dst_type_max
  VLA_SHARED_SCALE_BWD=224        backward dst_type_max
"""

import os
import re

import torch

try:
    import torch_npu
    _HIF8 = getattr(torch_npu, "hifloat8", None)
except Exception:
    torch_npu = None
    _HIF8 = None

PATH = os.environ.get("VLA_SHARED_SCALE_PROBE", "")
STEPS = int(os.environ.get("VLA_SHARED_SCALE_STEPS", "20") or 20)
BATCH = int(os.environ.get("VLA_SHARED_SCALE_BATCH", "12") or 12)
LAYERS = tuple(int(x) for x in
               os.environ.get("VLA_SHARED_SCALE_LAYERS", "0,7,14,21,27").split(",")
               if x.strip())
MAXTOK = int(os.environ.get("VLA_SHARED_SCALE_MAXTOK", "256") or 256)
FWD_MAX = float(os.environ.get("VLA_SHARED_SCALE_FWD", "15") or 15)
BWD_MAX = float(os.environ.get("VLA_SHARED_SCALE_BWD", "224") or 224)

_HEADER = ("step,rank,role,layer,module,recipe,sample,n_tokens,n_valid,"
           "amax_all,amax_valid,Ab,R,top1,e_input,e_output\n")
_fh = {"f": None}


def _rank():
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank()
    except Exception:
        pass
    return 0


def _out():
    if _fh["f"] is None:
        try:
            path = PATH.format(rank=_rank())
        except Exception:
            path = PATH
        f = open(path, "a", encoding="utf-8", newline="\n")
        if f.tell() == 0:
            f.write(_HEADER)
        _fh["f"] = f
    return _fh["f"]


def _one(device):
    return torch.ones(1, dtype=torch.float32, device=device)


def _dequant(q, scale):
    """Exact dequant: anti_quant(q, 1) then multiply in float32."""
    v = torch_npu.npu_anti_quant(q, _one(q.device))
    return v.to(torch.float32) * scale.to(torch.float32)


def _qd(t, scale, axis, dst_max):
    """Quantize/dequantize t (N,H) with scale, return float32."""
    if torch_npu is None or _HIF8 is None:
        return t.to(torch.float32)
    # npu_quantize requires a 1-D scale.  axis=0 is per-row (N,), axis=-1 is
    # per-tensor (1,).  The dequant multiply uses (N,1) or (1,).
    sc = scale.reshape(-1).contiguous()
    q = torch_npu.npu_quantize(t, sc, None, _HIF8, int(axis), True)
    v = _dequant(q, torch.ones(1, dtype=torch.float32, device=t.device))
    if int(axis) == 0:
        return v * sc.to(torch.float32).reshape(-1, 1)
    return v * sc.to(torch.float32).reshape(1)


def _sample_tensor(t):
    """Return [B, L, H] float32 from [B,L,H] or [B*L,H]."""
    if t.dim() == 3:
        b, l, h = t.shape
        if b != BATCH:
            return None
        return t.float()
    if t.dim() == 2:
        n, h = t.shape
        if n % BATCH:
            return None
        return t.reshape(BATCH, n // BATCH, h).float()
    return None


def _row_amax(x):
    return x.abs().amax(dim=-1, keepdim=True)  # [B,L,1]


def _err_input(x, dq, valid):
    """||dq-x||/||x|| per sample; valid is [B,L] bool."""
    e = []
    for i in range(x.shape[0]):
        vi = valid[i]
        xi = x[i][vi]
        di = dq[i][vi]
        den = torch.linalg.vector_norm(xi)
        num = torch.linalg.vector_norm(di - xi)
        e.append(float(num / den) if float(den) > 0 else 0.0)
    return e


def _err_output(x, dq, wf, valid, role):
    """||W(q-x)||/||Wx|| per sample on a token subsample."""
    e = []
    if wf is None:
        return [0.0] * x.shape[0]
    for i in range(x.shape[0]):
        vi = valid[i]
        xi = x[i][vi]
        di = dq[i][vi]
        if xi.shape[0] > MAXTOK:
            xi = xi[:MAXTOK]
            di = di[:MAXTOK]
        if role == "x":
            yi = xi @ wf.t()
            dyi = (di - xi) @ wf.t()
        else:
            yi = xi @ wf
            dyi = (di - xi) @ wf
        den = torch.linalg.vector_norm(yi)
        num = torch.linalg.vector_norm(dyi)
        e.append(float(num / den) if float(den) > 0 else 0.0)
    return e


class _State:
    def __init__(self):
        self.step = 0
        self.first = None
        self.mask = None
        self.x = {}
        self.wf = {}
        self.modules = {}


def _valid_mask(state, b, l, device):
    m = state.mask
    if m is None:
        return torch.ones((b, l), dtype=torch.bool, device=device)
    m = m.to(device)
    if m.dim() == 1:
        m = m.unsqueeze(0)
    if m.shape[0] == 1 and b > 1:
        m = m.expand(b, -1)
    if m.shape[1] < l:
        pad = torch.zeros((b, l - m.shape[1]), dtype=m.dtype, device=device)
        m = torch.cat([m, pad], dim=1)
    return m[:, :l].bool()


def _emit(state, mod, layer, name, role, t, w):
    if _rank() != 0:
        return
    x = _sample_tensor(t.detach())
    if x is None or state.step > STEPS:
        return
    b, l, _ = x.shape
    valid = _valid_mask(state, b, l, x.device)
    nvalid = valid.sum(dim=1).clamp(min=1)
    amax_all = x.abs().amax(dim=(1, 2))
    amax_valid = torch.stack([
        x[i][valid[i]].abs().max() if bool(valid[i].any()) else x.new_tensor(0.0)
        for i in range(b)
    ])
    ab = amax_all.max()
    dst_max = FWD_MAX if role == "x" else BWD_MAX
    x2 = x.reshape(-1, x.shape[-1])
    arow = _row_amax(x).reshape(-1, 1)

    recipes = {}
    # shared: one scalar for the whole microbatch
    s_shared = torch.clamp(ab / dst_max, min=1e-12).reshape(1)
    recipes["shared"] = _qd(x2, s_shared, -1, dst_max).reshape(b, l, -1)
    # per-sample: one scalar per sample, expanded to its L rows
    s_samp = torch.clamp(amax_all / dst_max, min=1e-12).reshape(b, 1)
    s_samp_rows = s_samp.expand(b, l).reshape(-1, 1).contiguous()
    recipes["sample"] = _qd(x2, s_samp_rows, 0, dst_max).reshape(b, l, -1)
    # per-token: one scalar per row
    s_row = torch.clamp(arow / dst_max, min=1e-12).contiguous()
    recipes["token"] = _qd(x2, s_row, 0, dst_max).reshape(b, l, -1)

    for recipe, dq in recipes.items():
        e_in = _err_input(x, dq, valid)
        wf = state.wf.get(id(mod))
        if wf is None:
            wf = w.detach().float() if w is not None else None
            state.wf[id(mod)] = wf
        e_out = _err_output(x, dq, wf, valid, role)
        for i in range(b):
            xi = x[i][valid[i]]
            top1 = 0.0
            if xi.numel():
                en = (xi * xi).sum()
                if float(en) > 0:
                    top1 = float((xi * xi).max() / en)
            _out().write(
                "%d,%d,%s,%d,%s,%s,%d,%d,%d,%.6e,%.6e,%.6e,%.4f,%.6f,%.6e,%.6e\n"
                % (state.step, _rank(), role, layer, name, recipe, i,
                   l, int(nvalid[i]), float(amax_all[i]), float(amax_valid[i]),
                   float(ab), float(ab / max(float(amax_all[i]), 1e-30)),
                   top1, e_in[i], e_out[i]))
        _out().flush()


def _hook_fwd(state, layer, name):
    def hook(module, args, kwargs=None):
        if _rank() != 0 or state.step > STEPS:
            return
        if module is state.first:
            state.step += 1
        t = args[0] if args else (kwargs or {}).get("input")
        if torch.is_tensor(t):
            state.x[id(module)] = t.detach()
            _emit(state, module, layer, name, "x", t,
                  getattr(module, "weight", None))
    return hook


def _hook_bwd(state, layer, name, role):
    def hook(module, grad_input, grad_output):
        if _rank() != 0 or state.step > STEPS:
            return
        g = grad_output[0] if grad_output else None
        if not torch.is_tensor(g):
            return
        w = getattr(module, "weight", None)
        _emit(state, module, layer, name, role, g, w)
        state.x.pop(id(module), None)
    return hook


def _hook_input(state):
    def hook(module, args, kwargs):
        m = (kwargs or {}).get("attention_mask")
        if m is None:
            for a in args[1:]:
                if (torch.is_tensor(a) and a.dim() == 2
                        and a.dtype in (torch.bool, torch.long)):
                    m = a
                    break
        if torch.is_tensor(m):
            state.mask = m.detach().to("cpu")
    return hook


def attach(model):
    if not PATH:
        return 0
    if _rank() != 0:
        return 0
    state = _State()
    pat = re.compile(
        r"(?:^|\.)language_model\.layers\.(\d+)\.(self_attn\.q_proj|"
        r"self_attn\.o_proj|mlp\.down_proj)$")
    found = 0
    first_mod = None
    for name, mod in model.named_modules():
        m = pat.search(name)
        if not m:
            continue
        layer = int(m.group(1))
        if layer not in LAYERS:
            continue
        if not isinstance(mod, torch.nn.Linear):
            continue
        if first_mod is None:
            first_mod = mod
        state.modules[id(mod)] = (layer, name)
        if state.first is None and layer == min(LAYERS) and "q_proj" in name:
            state.first = mod
        mod.register_forward_pre_hook(_hook_fwd(state, layer, name), with_kwargs=True)
        # x is captured in forward; the backward hook emits both roles.
        mod.register_full_backward_hook(_hook_bwd(state, layer, name, "g"))
        found += 1
    if state.first is None:
        state.first = first_mod
    if found == 0:
        names = [n for n, _ in model.named_modules() if "q_proj" in n][:8]
        print("[shared-scale-probe] no layer matched; q_proj names: %r" % (names,))
    model.register_forward_pre_hook(_hook_input(state), with_kwargs=True)
    print("[shared-scale-probe] attached %d layers, path=%s steps=%d B=%d"
          % (found, PATH, STEPS, BATCH))
    return found
