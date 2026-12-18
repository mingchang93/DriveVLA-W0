#!/usr/bin/env python3
"""
Unified training script for Qwen-VL VLA model
Combines Qwen-VL's multimodal capabilities with VLA action prediction
"""
import os
import sys
import logging
import pathlib
import pickle
from pathlib import Path
import torch

try:  # registers the "npu" backend on Ascend; ImportError on CUDA-only hosts
    import torch_npu  # noqa: F401
except ImportError:
    pass
import transformers
from typing import Dict
from collections import defaultdict

# Add paths to import Qwen-VL components
qwen_vl_path = Path(__file__).parent.parent / "reference" / "Qwen2.5-VL" / "qwen-vl-finetune"
sys.path.append(str(qwen_vl_path))

# Ensure trainer monkey patches (optimizer grouping, print helpers) are applied
import qwenvl.train.trainer  # noqa: F401

# Optional utilities from trainer
from qwenvl.train.trainer import replace_qwen2_vl_attention_class  # noqa: F401

# Import Qwen-VL components
from transformers import (
    Qwen2VLForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
    Qwen2_5_VLConfig,
    AutoTokenizer,
    AutoProcessor,

)

from reference.transformers.src.transformers.models.qwen2_5_vl.modeling_qwen2_5_vl_ross import (
    Qwen2_5_VLConfigROSS, 
    Qwen2_5_VLForConditionalGenerationROSS,
)

from reference.transformers.src.transformers.trainer import Trainer



from qwenvl.dataset.data_qwen_vla import (
    make_supervised_data_module_navsim2_vla_ross,
    make_supervised_data_module_nuplan2_vla_ross
)
from qwenvl.train.argument import (
    ModelArguments,
    DataArguments,
    TrainingArguments,
)

# Import VLA-specific components
sys.path.append(str(qwen_vl_path / "qwenvl" / "utils"))
from token_utils import smart_load_model_and_tokenizer, prepare_action_tokenizer_mapping, check_and_add_vla_tokens

local_rank = None


# 数据集无条件产出的 ROSS 专用键。阶段二用普通 Qwen3VL 类，它的 forward 把
# 未知键塞进 **kwargs 再往下传，会在 decoder 层炸，所以必须显式剥掉。
_ROSS_ONLY_KEYS = (
    "raw_pixel_values_vae",
    "image_token_masks",
    "action_future_masks",
    "frame_image_counts",
)


class RossTrainer(Trainer):

    def __init__(self, *args, **kwargs):
        self._strip_ross_keys = bool(kwargs.pop("strip_ross_keys", False))
        super().__init__(*args, **kwargs)
        self._acc_sum = defaultdict(float)
        self._acc_n = 0
        self._micro_in_accum = 0  # 当前累积里的 micro-step 计数

    def _get_train_sampler(self, train_dataset=None):
        dataset = train_dataset if train_dataset is not None else self.train_dataset
        if getattr(dataset, "fixed_pair_order", False):
            # NuPlan pair mode has already selected and seeded the exact order.
            return torch.utils.data.SequentialSampler(dataset)
        return super()._get_train_sampler(train_dataset)

    def compute_loss(self, model, inputs, return_outputs=False, **kw):
        if self._strip_ross_keys:
            for k in _ROSS_ONLY_KEYS:
                inputs.pop(k, None)
        _ps = os.environ.get("PS_LOSS_CSV")
        if not _ps:
            return super().compute_loss(model, inputs, return_outputs=return_outputs, **kw)
        loss, outputs = super().compute_loss(model, inputs, return_outputs=True, **kw)
        try:
            import csv as _csv
            import torch as _t
            import torch.nn.functional as _F
            labels = inputs.get("labels")
            logits = getattr(outputs, "logits", None)
            if labels is not None and logits is not None and logits.dim() == 3:
                b, l, v = logits.shape
                flat = logits.reshape(b * l, v)
                lab = labels.reshape(b * l)
                per = []
                cnts = []
                for bi in range(b):
                    start_i = bi * l
                    logit_rows = flat[start_i:start_i + l - 1]
                    lab_rows = lab[start_i + 1:start_i + l]
                    acc = 0.0
                    cnt = 0
                    for j in range(0, l - 1, 512):
                        ce = _F.cross_entropy(
                            logit_rows[j:j + 512].float(),
                            lab_rows[j:j + 512],
                            ignore_index=-100, reduction="none")
                        m = lab_rows[j:j + 512].ne(-100)
                        acc += float(ce[m].sum())
                        cnt += int(m.sum())
                    per.append(acc / cnt if cnt else float("nan"))
                    cnts.append(cnt)
                step = int(os.environ.get("PS_STEP", "0"))
                rank = int(os.environ.get("RANK", "0"))
                with open(_ps, "a", newline="") as f:
                    w = _csv.writer(f)
                    for i, val in enumerate(per):
                        w.writerow([(step + 1) * 100 + rank, i, "%.6f" % val, cnts[i]])
                os.environ["PS_STEP"] = str(step + 1)
        except Exception as e:
            print("[ps_loss] dump failed: %r" % (e,))
        return (loss, outputs) if return_outputs else loss

    def _log_mean_and_reset(self):
        if self._acc_n == 0:
            return
        mean_logs = {k: (s / float(self._acc_n)) for k, s in self._acc_sum.items()}

        # 仅主进程写
        acc = getattr(self, "accelerator", None)
        is_main = acc.is_main_process if acc is not None else self.is_world_process_zero()
        if is_main:
            self.log(mean_logs)

        self._acc_sum.clear()
        self._acc_n = 0

    def training_step(self, model, inputs, num_items_in_batch=None):
        loss = super().training_step(model, inputs, num_items_in_batch)

        # 累积 forward 写入的 _last_logs
        logs = getattr(model, "_last_logs", None)
        if logs:
            for k, v in logs.items():
                try:
                    self._acc_sum[k] += float(v)
                except Exception:
                    pass
            self._acc_n += 1

        # 统计当前累积内的 micro-step，并在到达 optimizer step 时输出
        self._micro_in_accum += 1
        gas = max(1, int(self.args.gradient_accumulation_steps))
        if self._micro_in_accum % gas == 0:
            self._log_mean_and_reset()

        return loss
    
def rank0_print(*args):
    if local_rank == 0:
        print(*args)

# ===================== 确定性与固定种子 =====================
# HiF8 精度对比要求两条臂只差量化这一个变量。`--seed` 只让 HF Trainer 设
# python/numpy/torch 的 RNG，不保证算子级数值可复现（NPU 的 reduction 顺序、
# 原子加、非确定性 kernel 都会引入逐步差异）。下面这套照搬 zjj 在 Emu3 路径上
# 验证过的实现，不依赖 msprobe（venv-hif8 未安装）。
import random as _random
import numpy as _np

try:
    import torch_npu as _torch_npu  # noqa: F401
    _DEV_TYPE = "npu" if torch.npu.is_available() else "cpu"
except Exception:
    _DEV_TYPE = "cuda" if torch.cuda.is_available() else "cpu"


def _device_manual_seed_all(seed: int):
    if _DEV_TYPE == "npu":
        torch.npu.manual_seed_all(seed)
    elif _DEV_TYPE == "cuda":
        torch.cuda.manual_seed_all(seed)


def set_reproducibility(seed: int, deterministic: bool = True):
    """固定种子 + 开确定性。返回 seed 便于调用方串联。

    注意 PYTHONHASHSEED 必须在任何 dict/set 操作之前生效；在进程内 setdefault
    只能影响后续 fork 出来的子进程（dataloader worker），主进程的 hash 种子
    已经定了。要完全严格，得在 launcher 里 export。这里仍然设，因为
    dataloader_num_workers>0 时 worker 会继承。
    """
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    _random.seed(seed)
    _np.random.seed(seed)
    torch.manual_seed(seed)
    _device_manual_seed_all(seed)

    if deterministic:
        # warn_only=True：遇到没有确定性实现的算子时告警而不是抛错，
        # 否则 Qwen3-VL / SD UNet 里个别算子会直接把训练打断。
        torch.use_deterministic_algorithms(True, warn_only=True)
        if _DEV_TYPE == "cuda":
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            torch.backends.cuda.matmul.allow_tf32 = False
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            os.environ.setdefault("NCCL_DETERMINISTIC", "TRUE")
        # 关掉 Ascend 的 HF32：conv 的 allow_hf32 默认是 True，matmul 默认 False。
        # HF32 截断尾数并在 Cube 单元里分块累加，归约顺序不再由程序顺序唯一决定。
        # SD-1.5 UNet 全是 conv2d，整个扩散头都跑在这个模式下——实测证据链
        # （摘掉扩散头 / lr=0 / 冻住扩散头 三种情况都逐位一致，只有扩散头参与
        #  更新时才分歧）指向卷积反向的累加。
        if _DEV_TYPE == "npu":
            try:
                torch.npu.conv.allow_hf32 = False
                torch.npu.matmul.allow_hf32 = False
            except Exception as _e:
                rank0_print("[Reproducibility] 关 HF32 失败（忽略）: %r" % (_e,))
        # HCCL 确定性通信（NPU）
        os.environ.setdefault("HCCL_DETERMINISTIC", "TRUE")
        # 非饱和模式：溢出产生 Inf/NaN 而不是饱和到最大值，与 GPU 行为一致。
        # 这一条对 FP8 尤其重要——饱和模式会把溢出静默吃掉，掩盖量化问题。
        os.environ.setdefault("INF_NAN_MODE_ENABLE", "1")
    return seed


def disable_model_dropout(model: torch.nn.Module) -> None:
    """把所有 Dropout 的 p 置 0。

    Qwen3-VL 的 config 里 attention_dropout=0.1，SD UNet 里也有 dropout。
    两条臂即使同种子，dropout mask 也可能因算子调度不同而发散，所以显式关掉。
    等价于 msprobe.pytorch.seed_all(rm_dropout=True)。
    """
    n = 0
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.modules.dropout._DropoutNd):
            if module.p != 0.0:
                module.p = 0.0
                n += 1
    rank0_print(f"[Reproducibility] 关掉 {n} 个 Dropout")
# ===================== 确定性设置结束 =====================


def safe_save_model_for_hf_trainer(trainer: transformers.Trainer, output_dir: str):
    """Collects the state dict and dump to disk."""
    if trainer.deepspeed:
        if hasattr(torch, "npu") and torch.npu.is_available():
            torch.npu.synchronize()
        elif torch.cuda.is_available():
            torch.cuda.synchronize()
        trainer.save_model(output_dir)
        return

    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {key: value.cpu() for key, value in state_dict.items()}
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)

def setup_vla_model_and_tokenizer(model_args, training_args):
    """
    Complete VLA model setup: load model, configure training parameters, and set up tokenizer
    """
    
    import json as _json
    _cfg_path = os.path.join(model_args.model_name_or_path, "config.json")
    _family = "qwen25"
    if os.path.exists(_cfg_path):
        with open(_cfg_path) as _cfg_f:
            if _json.load(_cfg_f).get("model_type") == "qwen3_vl":
                _family = "qwen3vl"
    model_type = "qwen3vl_ross" if _family == "qwen3vl" else "qwen2.5vl_ross"
    # 阶段开关:True=阶段一(联合损失,带世界模型);False=阶段二(只动作损失)
    _wm = bool(getattr(model_args, "enable_world_model", True))
    rank0_print(f"[model] backbone family: {_family}  world_model: {_wm}")

    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path)

    if _family == "qwen3vl":
        from reference.transformers.src.transformers.models.qwen3_vl.configuration_qwen3_vl import (
            Qwen3VLConfig,
        )
        from reference.transformers.src.transformers.models.qwen3_vl.modeling_qwen3_vl_ross import (
            Qwen3VLConfigROSS,
            Qwen3VLForConditionalGenerationROSS,
        )
        from reference.transformers.src.transformers.models.qwen3_vl.processing_qwen3_vl import (
            Qwen3VLProcessor,
        )

        base_cfg = Qwen3VLConfig.from_pretrained(
                model_args.model_name_or_path, trust_remote_code=True
        )
        if not _wm:
            # 阶段二:普通因果 LM 类。ROSS 的 forward 无条件走 denoiser 分支,
            # 且 assert image_hidden.shape[1] == 2,没有 masks 时必然失败,
            # 所以这里换类而不是给 ROSS 类加开关(评测 runner 用的也是这个类)。
            from reference.transformers.src.transformers.models.qwen3_vl.modeling_qwen3_vl import (
                Qwen3VLForConditionalGeneration,
            )
            model_class = Qwen3VLForConditionalGeneration
            ross_cfg = base_cfg
        else:
            model_class = Qwen3VLForConditionalGenerationROSS
            cfg_kwargs = base_cfg.to_dict()
            if "enable_ross" in cfg_kwargs:
                ross_cfg = Qwen3VLConfigROSS(**cfg_kwargs)
            else:
                ross_cfg = Qwen3VLConfigROSS(
                    **cfg_kwargs,
                    enable_ross=True,
                    extract_image_hidden=True,
                    extract_action_hidden=True,
                    sd_model_path=model_args.sd_model_path,
                )
        # The vendored NPU FA2 path is wired to Qwen2.5-VL's attention classes.
        attn_impl = "sdpa"
    else:
        model_class = Qwen2_5_VLForConditionalGenerationROSS
        base_cfg = Qwen2_5_VLConfig.from_pretrained(
                model_args.model_name_or_path, trust_remote_code=True
        )
        if "enable_ross" in base_cfg.to_dict().keys():
            ross_cfg = Qwen2_5_VLConfigROSS(
                    **base_cfg.to_dict(),
            )
        else:
            ross_cfg = Qwen2_5_VLConfigROSS(
                    **base_cfg.to_dict(),
                    enable_ross=True,
                    extract_image_hidden=True,
                    extract_action_hidden=True,
                    sd_model_path=model_args.sd_model_path,
                )
        attn_impl = "flash_attention_2"
    model = model_class.from_pretrained(
            model_args.model_name_or_path,
            config=ross_cfg,
            cache_dir=training_args.cache_dir,
            attn_implementation=attn_impl,
            torch_dtype=(torch.bfloat16 if training_args.bf16 else None),
            trust_remote_code=True,
    )
    if _wm:
        from diffusers import AutoencoderKL
        from reference.transformers.src.transformers.models.qwen2_5_vl.modeling_ross.unet_2d_condition import UNet2DConditionModel
        model.vae = AutoencoderKL.from_pretrained(model_args.sd_model_path.replace("/unet", "/vae"), torch_dtype=model.dtype)
        model.vae.eval()
        model.vae.requires_grad_(False)
        model.denoiser.unet = UNet2DConditionModel.from_pretrained(model_args.sd_model_path, torch_dtype=model.dtype)
        model.denoiser.unet.train()
        model.denoiser.unet.requires_grad_(True)
    else:
        rank0_print("World model: DISABLED (阶段二,只动作损失;不实例化 denoiser/vae)")

    tokenizer, model, _ = check_and_add_vla_tokens(tokenizer, model)


    # 确定性：固定种子 + 关 dropout（HiF8 对比的前置条件）
    _det = bool(getattr(model_args, "deterministic", True))
    set_reproducibility(int(getattr(training_args, "seed", 42)), deterministic=_det)
    rank0_print(f"[Reproducibility] seed={training_args.seed} deterministic={_det} device={_DEV_TYPE}")
    if bool(getattr(model_args, "remove_dropout", True)):
        disable_model_dropout(model)

    # ── HiF8 量化（HiF8 vs bf16 对比的那条臂）──
    # 放在这里的理由：模型已建好、requires_grad 已设完，而 Trainer/DeepSpeed
    # 还没包装模型。替换只改 nn.Linear 的 forward 走法，Parameter 对象不变，
    # 所以分片、优化器参数组、ckpt 保存都照旧。
    _hif8 = str(getattr(model_args, "hif8", "") or "").lower()
    if _hif8:
        if _hif8 not in ("cts", "dts"):
            raise ValueError("--hif8 只支持 cts / dts，收到 %r" % _hif8)
        _interval = int(getattr(model_args, "hif8_interval", 10))
        if _hif8 == "dts":
            from models.quant.hif8_dts import (
                convert_to_hif8_dts as _convert, hif8_available,
                state as _dts_state,
            )
        else:
            from models.quant.hif8_cts import convert_to_hif8_cts as _convert, hif8_available
            _dts_state = None
        if not hif8_available():
            raise RuntimeError("torch_npu 缺 hifloat8 / npu_dynamic_quant / npu_quant_matmul")
        def _csv(v):
            return tuple(x.strip() for x in str(v).split(",") if x.strip())
        _apply = _csv(getattr(model_args, "hif8_apply", "model.language_model.layers."))
        _ignore = _csv(getattr(model_args, "hif8_ignore", "lm_head,o_proj"))
        if _hif8 == "dts":
            _conv, _skipped = _convert(model, apply=_apply, ignore=_ignore, interval=_interval)
        else:
            _conv, _skipped = _convert(model, apply=_apply, ignore=_ignore)
        rank0_print("[HiF8] 模式 " + _hif8 + ("（间隔 %d 步）" % _interval if _hif8 == "dts" else "") + "：量化 %d 个 Linear（未量化 %d 个）"
                    % (len(_conv), len(_skipped)))
        rank0_print("[HiF8] 范围 apply=%s ignore=%s" % (list(_apply), list(_ignore)))
        # 量化数量自检：语言模型 28 层 × 7 类 = 196 个 Linear，
        # ignore 决定剩下多少。数量对不上要立刻看见，别悄悄跑偏。
        _expect = {("lm_head",): 196,
                   ("lm_head", "o_proj"): 168,
                   ("lm_head", "down_proj"): 168,
                   ("lm_head", "o_proj", "down_proj"): 140}.get(tuple(_ignore))
        if _expect is not None and len(_conv) != _expect:
            rank0_print("[HiF8] 注意：量化层数 %d != 预期 %d，请核对范围"
                        % (len(_conv), _expect))
        elif _expect is not None:
            rank0_print("[HiF8] 数量自检通过：%d 个（符合该 ignore 组合的预期）" % _expect)
        if _conv:
            rank0_print("[HiF8] 首/末: %s | %s" % (_conv[0], _conv[-1]))
        if _hif8 == "dts" and _dts_state is not None:
            # 把延迟缩放的实际档位记进日志：interval / 采样步数 / 历史长度 /
            # 取值方式 / 量化点数（每个 Linear 三个点：x、w、grad）
            rank0_print("[HiF8-DTS] %s" % _dts_state())
    else:
        rank0_print("[HiF8] 未启用（bf16 基线臂）")
    
    rank0_print(f"Loaded {model_class.__name__} from {model_args.model_name_or_path}")

    if _family == "qwen3vl":
        image_processor = Qwen3VLProcessor.from_pretrained(
            model_args.model_name_or_path
        ).image_processor
    else:
        image_processor = AutoProcessor.from_pretrained(model_args.model_name_or_path).image_processor

    tokenizer.model_max_length = training_args.model_max_length
    tokenizer.padding_side = "right"
    
    model.config.use_cache = False
    if training_args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:
            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)
            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)
    
    # Configure which parts of the model to train
    # Vision encoder
    if getattr(model_args, 'tune_mm_vision', True):
        for n, p in model.visual.named_parameters():
            p.requires_grad = True
        rank0_print("Vision encoder: TRAINABLE")
    else:
        for n, p in model.visual.named_parameters():
            p.requires_grad = False
        rank0_print("Vision encoder: FROZEN")
    
    # Vision-language connector (merger)
    if getattr(model_args, 'tune_mm_mlp', True):
        for n, p in model.visual.merger.named_parameters():
            p.requires_grad = True
        rank0_print("Vision-language merger: TRAINABLE")
    else:
        for n, p in model.visual.merger.named_parameters():
            p.requires_grad = False
        rank0_print("Vision-language merger: FROZEN")
    
    # Language model
    if getattr(model_args, 'tune_mm_llm', True):
        for n, p in model.model.named_parameters():
            p.requires_grad = True
        model.lm_head.requires_grad = True
        rank0_print("Language model: TRAINABLE")
    else:
        for n, p in model.model.named_parameters():
            p.requires_grad = False
        model.lm_head.requires_grad = False
        rank0_print("Language model: FROZEN")
    
    # Denoiser / VAE 只在阶段一存在
    if _wm:
        for n, p in model.denoiser.named_parameters():
            p.requires_grad = True
        rank0_print("Denoiser: TRAINABLE")

        for n, p in model.vae.named_parameters():
            p.requires_grad = False
        rank0_print("VAE: FROZEN")
    
    def count(m):
        tot = sum(p.numel() for p in m.parameters())
        trn = sum(p.numel() for p in m.parameters() if p.requires_grad)
        return tot, trn

    tot, trn = count(model)
    if local_rank in (0, None):
        print(f"[PARAM] total={tot/1e6:.1f}M, trainable={trn/1e6:.1f}M")

    # 粗估初始化上界（单卡、ZeRO-3 之前）
    bytes_per_param = 2   # bf16 权重
    adam_state = 16       # Adam m,v 各 8B
    master_fp32 = 4       # FP32 master
    rough = trn*(bytes_per_param+adam_state+master_fp32)/(1024**3)
    print(f"[EST] optimizer+master upper bound ~= {rough:.1f} GiB")

    return model, tokenizer, image_processor, model_type

def setup_vla_data_args(data_args, image_processor, model_type):
    """Setup data arguments for VLA training"""
    # Standard Qwen-VL data args
    data_args.image_processor = image_processor
    data_args.model_type = model_type
    if hasattr(data_args, 'max_pixels'):
        data_args.image_processor.max_pixels = getattr(data_args, 'max_pixels', 1280*28*28)
    if hasattr(data_args, 'min_pixels'):
        data_args.image_processor.min_pixels = getattr(data_args, 'min_pixels', 256*28*28)
        
    data_args.image_processor.size = {
        "longest_edge": data_args.max_pixels,
        "shortest_edge": data_args.min_pixels
    }
    
    # VLA-specific args (with defaults)
    data_args.use_actions = getattr(data_args, 'use_actions', True)
    data_args.actions_format = getattr(data_args, 'actions_format', 'fast')
    data_args.action_tokenizer_path = getattr(data_args, 'action_tokenizer_path', None)
    data_args.action_dim = getattr(data_args, 'action_dim', 3)  # steering, acceleration, braking
    
    # Driving-specific args
    data_args.use_previous_actions = getattr(data_args, 'use_previous_actions', False)
    data_args.cur_frame_idx = getattr(data_args, 'cur_frame_idx', 3)
    
    rank0_print(f"VLA Data Config:")
    rank0_print(f"  - use_actions: {data_args.use_actions}")
    rank0_print(f"  - actions_format: {data_args.actions_format}")
    rank0_print(f"  - action_tokenizer_path: {data_args.action_tokenizer_path}")
    rank0_print(f"  - action_dim: {data_args.action_dim}")
    
    return data_args

def train():
    global local_rank
    
    # Parse arguments
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    
    local_rank = training_args.local_rank
    os.makedirs(training_args.output_dir, exist_ok=True)

    # 固定种子必须在建模之前。denoiser 的 mlp / mlp_a / ln_pre / pos_embed 不在
    # Qwen 的 checkpoint 里，是随机初始化的；原来 set_reproducibility 在建模之后
    # 才调用，那时 torch 默认生成器还没播种（它首次使用时从系统熵取种），
    # 导致两把同配置跑的扩散头权重不同——这是 loss 逐位不一致的真正根因。
    # 这里只播种，不开确定性算法 / 不动 HF32：实测把整套 set_reproducibility
    # 提到建模之前会让 ross_loss 变成 nan，所以只把「播种」这一件提前，
    # 确定性开关仍留在建模之后（第 404 行那次）。
    set_reproducibility(
        int(getattr(training_args, "seed", 42)),
        deterministic=False,
    )
    rank0_print("[Reproducibility] 建模前已播种 seed=%s" % training_args.seed)
    
    rank0_print("="*50)
    rank0_print("Qwen-VL VLA Training Setup")
    rank0_print("="*50)
    
    # Setup model and tokenizer (includes all training configuration)
    model, tokenizer, image_processor, model_type = setup_vla_model_and_tokenizer(model_args, training_args)

    # Per-sample shared-scale probe (P2). Hooks only; no model surgery, so it
    # works for both bf16 and HiF8 checkpoints. Enabled by VLA_SHARED_SCALE_PROBE.
    if os.environ.get("VLA_SHARED_SCALE_PROBE"):
        try:
            from models.quant.shared_scale_probe import attach as _attach_shared_scale
            _attach_shared_scale(model)
        except Exception as _e:
            rank0_print("[shared-scale-probe] attach failed: %r" % (_e,))
    
    # Setup data
    data_args = setup_vla_data_args(data_args, image_processor, model_type)
    if data_args.dataset_type == "nuplan2va_ross":
        if data_args.nuplan_pair_sampling and training_args.data_seed is None:
            raise ValueError("--nuplan_pair_sampling requires an explicit --data_seed")
        if data_args.nuplan_pair_sampling and training_args.group_by_length:
            raise ValueError("--nuplan_pair_sampling does not support --group_by_length")
        # Dataset-side randomness must not inherit the model seed. Without an
        # explicit data seed, retain the historical nuPlan anchor seed of 42.
        data_args.seed = int(training_args.data_seed if training_args.data_seed is not None else 42)
        # Pair order is separately ablatable; leaving it unset keeps --seed as the order seed.
        data_args.model_seed = int(
            training_args.seed
            if training_args.pair_order_seed is None
            else training_args.pair_order_seed
        )
        if data_args.nuplan_pair_sampling:
            if training_args.max_steps <= 0:
                raise ValueError("--nuplan_pair_sampling requires a fixed positive --max_steps")
            world_size = int(os.environ.get("WORLD_SIZE", "1"))
            global_batch = (
                int(training_args.per_device_train_batch_size)
                * world_size
                * int(training_args.gradient_accumulation_steps)
            )
            _budget = int(training_args.max_steps) * global_batch
            _pin = os.environ.get("NUPLAN_PAIR_SAMPLES", "").strip()
            if _pin:
                # 钉住 pair 预算，让 4k 步的臂等于 8k 臂的前 4k 步。不钉的话预算随
                # max_steps 变，而顺序是 randperm(num_pair_samples)，长度一变整条
                # 重排 —— 实测 4k 与 8k 只共享第 1 个样本（2026-11-30）。
                data_args.nuplan_pair_sample_count = int(_pin)
                rank0_print(
                    "[DataSampling] pair budget PINNED by NUPLAN_PAIR_SAMPLES=%d "
                    "(max_steps x gbs would give %d)" % (int(_pin), _budget))
            else:
                data_args.nuplan_pair_sample_count = _budget
        rank0_print(
            "[DataSampling] nuplan_pair_sampling=%s mode=%s data_seed=%d "
            "model_seed=%d samples=%s holdout_validation=%s val_pairs=%s"
            % (
                data_args.nuplan_pair_sampling,
                getattr(data_args, "nuplan_pair_sampling_mode", None),
                data_args.seed,
                data_args.model_seed,
                getattr(data_args, "nuplan_pair_sample_count", None),
                getattr(data_args, "nuplan_holdout_validation", False),
                getattr(data_args, "nuplan_validation_pair_count", None),
            )
        )
    
    if data_args.dataset_type == "navsim2va_ross":
        data_module = make_supervised_data_module_navsim2_vla_ross(tokenizer=tokenizer, data_args=data_args)
    elif data_args.dataset_type == "nuplan2va_ross":
        data_module = make_supervised_data_module_nuplan2_vla_ross(tokenizer=tokenizer, data_args=data_args)
    else:
        raise ValueError(f"Unsupported dataset type: {data_args.dataset_type}")
    rank0_print("Using standard VLA data format")
    
        
    # Create trainer
    trainer = RossTrainer(
        model=model,
        processing_class=tokenizer,
        args=training_args,
        strip_ross_keys=not bool(getattr(model_args, "enable_world_model", True)),
        **data_module
    )

    # 把 epoch 告诉 dataset：抽帧是 (base_seed, epoch, i) 的纯函数（见
    # data_qwen_vla.py 的 _get_item），HF 只对 sampler 调 set_epoch、不管 dataset，
    # 所以在这里补上。persistent_workers 未设，worker 每个 epoch 重新 fork，
    # 因此写进 dataset 的值能传到 worker。
    from transformers import TrainerCallback as _EpochTCB

    class _DatasetEpochCallback(_EpochTCB):
        def on_epoch_begin(self, args, state, control, **kwargs):
            ds = kwargs.get("train_dataloader")
            ds = getattr(ds, "dataset", None)
            if ds is None:
                ds = data_module.get("train_dataset")
            if ds is not None and hasattr(ds, "epoch"):
                ds.epoch = int(state.epoch or 0)

    trainer.add_callback(_DatasetEpochCallback())

    # ── DTS 的时钟：每训练步恰好推进一次 ──
    # 不能用 register_optimizer_step_post_hook：实测在这条 HF Trainer + DeepSpeed
    # 线上，同一个 AdamW 每训练步触发它**两次**，于是 _DelayedScaler.step 恒为
    # 偶数；而 sample_last=1 让采样条件等价于 pos == interval-1，偶数取模偶数永远
    # 得偶数，所以偶数 interval 下采样条件永不成立 —— amax 一次都没采到，scale
    # 冻结在冷启动值，整段训练退化成静态缩放（实测同一量化点 119 条记录只有 1 个
    # scale 取值，interval=2 与 interval=10 的 loss 逐位相同）。
    # on_step_end 每步恰好一次，位置也相同（optimizer step 之后）。
    try:
        from models.quant import hif8_dts as _dts_clock
    except Exception:
        _dts_clock = None          # bf16 臂没有 torch_npu 也不该在这里挂
    if _dts_clock is not None and _dts_clock.enabled():
        from transformers import TrainerCallback as _ClkTCB

        class _Hif8DtsClockCallback(_ClkTCB):
            def on_step_end(self, args, state, control, **kwargs):
                _dts_clock.tick()

        trainer.add_callback(_Hif8DtsClockCallback())
        rank0_print("[HiF8-DTS] 时钟回调已挂：on_step_end -> hif8_dts.tick()")
        rank0_print("[HiF8-DTS] %s" % _dts_clock.state())

    # ── 早停：max_steps 用长臂的 8000（余弦分母才是长臂那个），到 STOP_AT_STEP 停 ──
    # 只改 max_steps 不停，步数就变了；只改步数不改 max_steps，LR 曲线被压缩成一半
    # （实测 4k 臂在 step 3000 的 LR 只有 8k 臂的 0.26 倍，全程均值 0.63 倍）。
    # 两者必须分开设，4k 臂才是 8k 臂的真正前缀。
    _stop_at = int(os.environ.get("STOP_AT_STEP", "0") or 0)
    if _stop_at > 0:
        from transformers import TrainerCallback as _StopTCB

        class _StopAtStepCallback(_StopTCB):
            def on_step_end(self, args, state, control, **kwargs):
                if state.global_step >= _stop_at:
                    control.should_training_stop = True

        trainer.add_callback(_StopAtStepCallback())
        rank0_print("[StopAt] 第 %d 步后停（max_steps=%d，调度器分母仍用它）"
                    % (_stop_at, training_args.max_steps))

    # ── 探针的时钟：HIF8_LAYER 要用 global_step，call 计数不是步数 ──
    # on_step_begin 在每优化步的 forward 之前触发一次（GA>1 时也是每步一次），
    # 所以这里注入 global_step+1 正好是该步自己的编号。
    try:
        from models.quant import hif8_probe as _probe_clock
    except Exception:
        _probe_clock = None
    if _probe_clock is not None and _probe_clock.LAYER_PATH:
        from transformers import TrainerCallback as _ProbeTCB

        class _Hif8ProbeStepCallback(_ProbeTCB):
            def on_step_begin(self, args, state, control, **kwargs):
                _probe_clock.set_step(int(state.global_step) + 1)

        trainer.add_callback(_Hif8ProbeStepCallback())
        rank0_print("[HiF8-Probe] 时钟回调已挂：on_step_begin -> set_step(global_step+1)")

    
    # ── 可选：NPU profiler（HIF8_PROFILE=1 时才开，默认路径不受影响）──
    # 配置照搬 di-qwen-mot 的 make_profiler（那边的配置有单测钉住）：
    # torch.profiler 看不到 NPU kernel，所以用 torch_npu 的；CANN 层信息只在
    # 它的 experimental config 里，故 Level1。
    # active 从参考里的 1 改成 3：HANDOFF.md 记录「第一个被采样的 step 是伪影
    # （profiler 启动开销）必须丢掉」，active=1 时唯一那一步就是伪影。
    if os.environ.get("HIF8_PROFILE") == "1":
        import torch_npu as _tnpu
        from transformers import TrainerCallback as _TCB

        _pdir = os.environ.get("HIF8_PROFILE_DIR",
                               os.path.join(training_args.output_dir, "profile"))
        _rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0

        class _NpuProfileCallback(_TCB):
            """只在 rank0 采：算子级耗时各 rank 同构，8 份 trace 只是体积 x8。"""

            def __init__(self):
                self.prof = None
                if _rank != 0:
                    return
                _pf = _tnpu.profiler
                os.makedirs(_pdir, exist_ok=True)
                self.prof = _pf.profile(
                    activities=[_pf.ProfilerActivity.CPU, _pf.ProfilerActivity.NPU],
                    schedule=_pf.schedule(wait=1, warmup=1, active=3, repeat=1,
                                          skip_first=20),
                    on_trace_ready=_pf.tensorboard_trace_handler(
                        _pdir, worker_name="rank%d" % _rank),
                    record_shapes=True,
                    with_stack=False,
                    profile_memory=False,
                    experimental_config=_pf._ExperimentalConfig(
                        profiler_level=_pf.ProfilerLevel.Level1),
                )

            def on_train_begin(self, args, state, control, **kwargs):
                if self.prof is not None:
                    self.prof.start()
                    print("[profile] 已启动，trace 写到 %s（skip20/wait1/warmup1/active3）"
                          % _pdir, flush=True)

            def on_step_end(self, args, state, control, **kwargs):
                if self.prof is not None:
                    self.prof.step()

            def on_train_end(self, args, state, control, **kwargs):
                if self.prof is not None:
                    self.prof.stop()
                    print("[profile] 已停止，trace 在 %s" % _pdir, flush=True)

        trainer.add_callback(_NpuProfileCallback())
        rank0_print("[profile] NPU profiler 已挂上（仅 rank0），输出 %s" % _pdir)

    # Print dataloader len
    if torch.distributed.get_rank() == 0:
        rank0_print(f"dataloader len:")
        rank0_print(f"{len(trainer.get_train_dataloader())}")
        rank0_print(f"{training_args.gradient_accumulation_steps}")
        print("len(train_dataset) =", len(data_module["train_dataset"]))
        if data_module.get("eval_dataset") is not None:
            print("len(eval_dataset) =", len(data_module["eval_dataset"]))
        print("per_device_train_batch_size =", training_args.per_device_train_batch_size)
        print("TrainingArguments.world_size =", training_args.world_size)
        print("torch.distributed.get_world_size() =", torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1)
    
    # Start training
    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        rank0_print("Checkpoint found, resuming training...")
        trainer.train(resume_from_checkpoint=True)
    else:
        rank0_print("Starting training from scratch...")
        trainer.train()
    
    # Save final model
    trainer.save_state()
    
    # Save image processor
    if hasattr(data_args, 'image_processor'):
        data_args.image_processor.save_pretrained(training_args.output_dir)
    
    # Save tokenizer (with new VLA tokens)
    tokenizer.save_pretrained(training_args.output_dir)
    
    model.config.use_cache = True
    safe_save_model_for_hf_trainer(trainer=trainer, output_dir=training_args.output_dir)
    
    rank0_print("="*50)
    rank0_print("Training completed successfully!")
    rank0_print(f"Model saved to: {training_args.output_dir}")
    rank0_print("="*50)

if __name__ == "__main__":
    train()
