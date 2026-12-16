# 全量 amax key 重扫 —— 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 768,000 个训练 slot 上各采一个 per-sample 梯度 amax，聚合成 zyc 口径的 `key` 与二分组的 `group`，供后续「按 key 排序 micro-batch」的因果实验使用。

**Architecture:** 窄表探针 `HIF8_LAYER` 已经每 call 写一行整张量统计；给它加一条 per-sample 分支（按 `HIF8_LAYER_BS` 把 `[B*L, H]` 按样本切块求 amax）、一个 label 正则、一个 `{rank}` 展开。然后用现成的 `run_stage1_pretrain_seed.sh` 以 `LR=1e-12`、`BS=12 GA=1` 冻结跑一个 epoch（8000 步），最后用一个新的两遍流式脚本聚合成 `keys.csv`。

**Tech Stack:** PyTorch + torch_npu（只在盒子上有，CPU 自检不依赖它）、bash、单文件 CSV。

**Spec:** `docs/superpowers/specs/2026-12-10-amax-key-full-rescan-design.md`

## Global Constraints

- 所有命令**在盒子上的 repo 根目录**执行；`HIF8_LAYER` 系列 env 在 `import models.quant.hif8_probe` **之前**设好（模块导入时读 env）。
- 探针是只读诊断：不得改动 `models/quant/hif8_cts.py` 的任何量化路径。
- 量化口径固定 `HIF8_IGNORE=lm_head`（196 个 Linear），与 R-CTS / R-BF16 对照臂一致。
- 采样固定 `PAIR_SAMPLING=1 PAIR_SAMPLING_MODE=disjoint_2va DATA_SEED=42 ORDER_SEED=42 NUPLAN_PAIR_SAMPLES=768000 BS=12 GA=1 NPROC=8 STEPS=8000`。
- `LR=1e-12`，不许传 0（`cosine_with_min_lr` 会除零）。
- 追加列的 CSV 约定：旧 11 列 + `samples,sample`；`samples=0, sample=-1` 表示「整张量一行」（未开 per-sample 或切不开时的回退）。
- 每个 commit 步骤：**先问 lmc 同意**，并且只 `git add` 该任务列出的路径（这棵树常年有无关的未跟踪文件）。
- 聚合公式必须与 `seg_assign.py` 一致，包括它 `int(.9*n)` 的取整写法——否则 G1 的差异会被口径吃掉。

## Review Focus

1. **缺数据的 slot**：`__getitem__` 连失败 3 次后改取 `i+1`（`data_qwen_vla.py:1707`），该 slot 的 key 会变成邻居的。`aggregate` 必须报出 `dataset_idx` 的重复与缺号，而不是安静地写出 768k 行。
2. **切不开的 batch**：`n_all % HIF8_LAYER_BS != 0` 时按样本切块会错位。必须退回整张量一行 + 一次告警。
3. **amax 为 0 的样本**：loss 掩码让某些样本/层全零（zyc 测到 layer 27 `zero_rows` 0.97）。这类样本不能进 `log2`，要在 per-sample 层就丢掉，聚合时计入 `n_labels` 而不是写成 `-inf`。
4. **短的 rank 文件**：某个 rank 崩过或提前退出会少几百步。`check` 与 `aggregate` 都要报「每个 rank 的 (step, sample) 覆盖数」，不能只写文件存在与否。
5. **`used <= 0`**：`_layer_record` 已经有 `not used > 0` 就 return 的保护；per-sample 分支必须保留它，否则 `real` 变成 inf。

---

### Task 1: 窄表 label 过滤 + `{rank}` 展开

**Files:**
- Modify: `models/quant/hif8_probe.py`（`LAYER_*` 常量区 ~333-338；`_layer_record` 门控 ~360-375；`_layer_out` ~351-358）
- Test: `tools/zyc/test_hif8_layer_filter.py`（新建）

**Interfaces:**
- Consumes: 现有 `record(role, label, x, scale, dst_max)`，`set_step(n)`。
- Produces: env `HIF8_LAYER_LABELS`（正则，空=不过滤）；`HIF8_LAYER` 路径支持 `{rank}` 占位符，写成 `layer_{rank}.csv` 时 rank0 得到 `layer_0.csv`。

- [ ] **Step 1: 写失败的测试**

```python
# tools/zyc/test_hif8_layer_filter.py
# 用法（repo 根目录）：python tools/zyc/test_hif8_layer_filter.py
import os, sys, tempfile
D = tempfile.mkdtemp()
os.environ["HIF8_LAYER"] = os.path.join(D, "layer_{rank}.csv")
os.environ["HIF8_LAYER_FROM"] = "0"
os.environ["HIF8_LAYER_EVERY"] = "1"
os.environ["HIF8_LAYER_ROLES"] = "g"
os.environ["HIF8_LAYER_LABELS"] = r"layers\.(0|7)\."
sys.path.insert(0, os.getcwd())
import torch
from models.quant import hif8_probe as P

g = torch.tensor([[0.0, 2.0], [0.0, 0.0]])
P.set_step(1)
P.record("g", "model.language_model.layers.0.self_attn.q_proj", g, 2.0 / 224.0, 224.0)
P.record("g", "model.language_model.layers.3.self_attn.q_proj", g, 2.0 / 224.0, 224.0)
P.record("g", "model.language_model.layers.7.mlp.down_proj", g, 2.0 / 224.0, 224.0)

path = os.path.join(D, "layer_0.csv")
assert os.path.exists(path), "HIF8_LAYER 的 {rank} 没有展开，目录里是 %s" % os.listdir(D)
lines = [l for l in open(path).read().splitlines() if l.strip()][1:]
labels = [l.split(",")[2] for l in lines]
assert labels == ["model.language_model.layers.0.self_attn.q_proj",
                  "model.language_model.layers.7.mlp.down_proj"], labels
print("OK", path, len(lines), "行")
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `python tools/zyc/test_hif8_layer_filter.py`
Expected: `ModuleNotFoundError` 之后的 `AssertionError: HIF8_LAYER 的 {rank} 没有展开`，或者 `labels` 里多出 layers.3（过滤没生效）。

- [ ] **Step 3: 实现**

在常量区加（紧跟 `LABEL_FILTER` 的写法）：

```python
LAYER_LABELS = os.environ.get("HIF8_LAYER_LABELS", "").strip()
LAYER_LABEL_FILTER = re.compile(LAYER_LABELS) if LAYER_LABELS else None
```

`_layer_out()` 里把 `.replace("{rank}", str(_rank()))` 用在 `LAYER_PATH` 上；`_layer_record()` 的门控里加一条：

```python
    if LAYER_LABEL_FILTER is not None and not LAYER_LABEL_FILTER.search(label):
        return
```

放在 role/step 门控之后、`every` 判断之前（被过滤的 label 不该消耗任何扫描）。

- [ ] **Step 4: 跑测试，确认通过**

Run: `python tools/zyc/test_hif8_layer_filter.py`
Expected: `OK .../layer_0.csv 2 行`

- [ ] **Step 5: 回归既有自检**

Run: `python tools/zyc/test_hif8_layer_probe.py`
Expected: `OK  .../layer.csv 3 行`（该文件不设新 env，行为不变）

- [ ] **Step 6: 提交（先问 lmc）**

```bash
git add models/quant/hif8_probe.py tools/zyc/test_hif8_layer_filter.py
git commit -m "feat(hif8): label filter and per-rank paths for the layer probe"
```

---

### Task 2: per-sample 行（`HIF8_LAYER_BS`）

**Files:**
- Modify: `models/quant/hif8_probe.py`（`_layer_record` 主体，约 376-412）
- Test: `tools/zyc/test_hif8_layer_sample.py`（新建）

**Interfaces:**
- Consumes: Task 1 的 `LAYER_LABEL_FILTER`、`{rank}` 展开。
- Produces: env `HIF8_LAYER_BS`（int，默认 0=关）。开时每个量化点写 `B` 行，列追加 `samples,sample`；`numel` 是 per-sample 的 `L*H`，`used` 仍是整批 scale，`real = amax_i/dst_max`。切不开（`n_all % bs`）时写一行 `samples=0,sample=-1`。

- [ ] **Step 1: 写失败的测试**

```python
# tools/zyc/test_hif8_layer_sample.py
import os, sys, tempfile
D = tempfile.mkdtemp()
os.environ["HIF8_LAYER"] = os.path.join(D, "layer.csv")
os.environ["HIF8_LAYER_FROM"] = "0"
os.environ["HIF8_LAYER_EVERY"] = "1"
os.environ["HIF8_LAYER_ROLES"] = "g"
os.environ["HIF8_LAYER_BS"] = "2"
sys.path.insert(0, os.getcwd())
import torch
from models.quant import hif8_probe as P

def tail():
    lines = [l for l in open(os.environ["HIF8_LAYER"]).read().splitlines() if l.strip()]
    return lines[0], lines[1:]

# 2 个样本 x L=2 行 x H=3：样本0 amax=1，样本1 amax=4
x = torch.tensor([[1.0, 0.0, 0.0],
                  [0.0, 0.0, 0.0],
                  [0.0, 0.0, -4.0],
                  [0.0, 2.0, 0.0]])
used = 4.0 / 224.0
P.set_step(1)
P.record("g", "L.g", x, used, 224.0)
head, rows = tail()
assert head.split(",")[-2:] == ["samples", "sample"], head
assert len(rows) == 2, rows
r0, r1 = [r.split(",") for r in rows]
assert (r0[-2], r0[-1]) == ("2", "0") and (r1[-2], r1[-1]) == ("2", "1"), rows
assert float(r0[3]) == 6 and float(r1[3]) == 6, rows          # numel = L*H
assert abs(float(r0[5]) - 1.0 / 224.0) < 1e-6, r0            # real = amax_i/dst_max
assert abs(float(r1[5]) - 4.0 / 224.0) < 1e-6, r1
assert abs(float(r0[4]) - used) < 1e-6, r0                   # used = 整批 scale
# 切不开：3 行 x 3 列 = 9 元素，9 % 2 = 1
P.record("g", "L.g2", x[:3], used, 224.0)
_, rows2 = tail()
assert len(rows2) == 3, rows2                                   # 2 行 per-sample + 1 行回退
assert (rows2[-1].split(",")[-2], rows2[-1].split(",")[-1]) == ("0", "-1"), rows2[-1]
# 单个样本全零：样本0 全零被丢，样本1 amax=5 照写
z = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0],
                  [0.0, 0.0, 5.0], [0.0, 0.0, 0.0]])
P.record("g", "L.half", z, used, 224.0)
_, rows3 = tail()
assert len(rows3) == 4, rows3                                   # 只多了 sample=1 那一行
assert rows3[-1].split(",")[-1] == "1", rows3[-1]
print("OK", len(rows3), "行")
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `python tools/zyc/test_hif8_layer_sample.py`
Expected: `AssertionError` 在表头那一行（没有 `samples,sample`）。

- [ ] **Step 3: 实现**

常量区加 `_LAYER_BS = int(os.environ.get("HIF8_LAYER_BS", "0") or 0)`，表头改为

```python
_LAYER_HEAD = ("step,role,label,numel,used,real,ratio,gnorm,"
               "zero_frac,zero_rows,ovr,samples,sample")
```

`_layer_record` 里保留现有整张量统计与一次 host 同步的写法；在写行之前分叉：

- `bs = _LAYER_BS`；`if bs > 0 and t.dim() >= 2 and n_all % bs == 0:` 走 per-sample。
  用 `a = t.abs().reshape(bs, -1)`，`amax_i = a.amax(1)`（一次设备内归约），
  再把 `amax_i.to(torch.float32).cpu().tolist()` 取回；丢弃 `amax_i == 0` 的样本。
  每个样本写一行：`numel = n_all // bs`、`real = amax_i/dst_max`、`used`=整批 scale、
  `gnorm/zero_frac/zero_rows/ovr` 置 0、`samples=bs`、`sample=i`。
- 否则一行 `samples=0,sample=-1`，其余列沿用现有整张量口径；切不开时打一次
  `print("[HiF8-Layer] HIF8_LAYER_BS=%d 不整除 n_all=%d，退回整张量行" % (bs, n_all))`。

`used <= 0` 的早退必须在分叉之前。

- [ ] **Step 4: 跑测试，确认通过**

Run: `python tools/zyc/test_hif8_layer_sample.py`
Expected: `OK 4 行`

- [ ] **Step 5: 两个既有自检仍过**

Run: `python tools/zyc/test_hif8_layer_probe.py && python tools/zyc/test_hif8_layer_filter.py`
Expected: 各自的 `OK` 行

- [ ] **Step 6: 提交（先问 lmc）**

```bash
git add models/quant/hif8_probe.py tools/zyc/test_hif8_layer_sample.py
git commit -m "feat(hif8): per-sample rows in the layer probe behind HIF8_LAYER_BS"
```

---

### Task 3: `LR` 参数化 + rescan 启动器

**Files:**
- Modify: `tools/zyc/run_stage1_pretrain_seed.sh:56`（`STEPS` 附近加 `LR`）、`:175`（`--learning_rate`）
- Create: `tools/zyc/rescan_amax_key_20261210.sh`
- Test: `tools/zyc/test_rescan_launcher.sh`

**Interfaces:**
- Consumes: 启动器已有的 `MODEL/OUT/NPROC/BS/GA/GC/SAVE_STRATEGY/STEPS/PAIR_SAMPLING/PAIR_SAMPLING_MODE/DATA_SEED/ORDER_SEED/HIF8/HIF8_IGNORE`。
- Produces: `LR` env（默认 `5e-5`，保持旧行为）；`rescan_amax_key_20261210.sh <model_dir> <out_dir>` 一条命令跑完一次扫描。

- [ ] **Step 1: 写失败的测试**

```bash
# tools/zyc/test_rescan_launcher.sh  —— DRY_RUN 只打印不执行
#!/usr/bin/env bash
set -u
export DRY_RUN=1
OUT=$(bash tools/zyc/rescan_amax_key_20261210.sh /mnt/sfs_turbo/models/Qwen3-VL-2B-Instruct /tmp/rescan_dry 2>&1)
echo "$OUT" | grep -q -- "--learning_rate 1e-12" || { echo "FAIL: LR 没被覆盖"; exit 1; }
echo "$OUT" | grep -q -- "--max_steps 8000"      || { echo "FAIL: STEPS"; exit 1; }
echo "$OUT" | grep -q -- "--hif8_ignore lm_head" || { echo "FAIL: 口径不是 196"; exit 1; }
echo "$OUT" | grep -q -- "--per_device_train_batch_size 12" || { echo "FAIL: BS"; exit 1; }
echo "$OUT" | grep -q -- "--gradient_accumulation_steps 1"  || { echo "FAIL: GA"; exit 1; }
echo "$OUT" | grep -q "HIF8_LAYER_BS=12" || { echo "FAIL: 探针开关"; exit 1; }
echo "OK  rescan launcher"
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `bash tools/zyc/test_rescan_launcher.sh`
Expected: `No such file or directory`（启动器还不存在）。

- [ ] **Step 3: 实现**

`run_stage1_pretrain_seed.sh`：在 `STEPS=${STEPS:-8000}` 旁加

```bash
LR=${LR:-5e-5}          # 只有 rescan 会覆盖成 1e-12；默认值与历史行为一致
```

并把 `--learning_rate 5e-5` 改成 `--learning_rate "$LR"`；把上面那段「lr 不做参数」的注释改成「默认值不变，`LR` 仅供冻结式重扫覆盖」。

新建 `tools/zyc/rescan_amax_key_20261210.sh`：

```bash
#!/usr/bin/env bash
# 冻结式全量重扫：一个 epoch 的 per-sample 梯度 amax。
# 用法：bash tools/zyc/rescan_amax_key_20261210.sh <model_dir> <out_dir>
set -u
MODEL=${1:?usage: rescan_amax_key_20261210.sh <model_dir> <out_dir>}
OUT=${2:?usage: rescan_amax_key_20261210.sh <model_dir> <out_dir>}
mkdir -p "$OUT"
export MODEL OUT
export NPROC=8 BS=12 GA=1 GC=False SAVE_STRATEGY=no STEPS=8000 LR=1e-12
export PAIR_SAMPLING=1 PAIR_SAMPLING_MODE=disjoint_2va
export DATA_SEED=42 ORDER_SEED=42 SEED=42 NUPLAN_PAIR_SAMPLES=768000
export HIF8=cts HIF8_IGNORE=lm_head
export HIF8_LAYER="$OUT/layer_{rank}.csv" HIF8_LAYER_FROM=0 HIF8_LAYER_EVERY=1
export HIF8_LAYER_WIN=0 HIF8_LAYER_ROLES=g HIF8_LAYER_BS=12
export HIF8_LAYER_LABELS='layers\.(0|7|14|21|27)\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)'
export HIF8_PROBE_RANK=-1 DATALOADER_PIN_MEMORY=False
echo "HIF8_LAYER_BS=$HIF8_LAYER_BS labels=$HIF8_LAYER_LABELS"
if [ "${DRY_RUN:-0}" = "1" ]; then
  # 打印启动器将要用的参数，不真跑
  bash tools/zyc/run_stage1_pretrain_seed.sh --dry-run 2>&1 \
    | sed -n 's/^/&/p' ; exit 0
fi
bash tools/zyc/run_stage1_pretrain_seed.sh
```

启动器本身还没有 dry-run 能力，所以它也需要一个最小改动：在 `torchrun` 之前加

```bash
if [ "${DRY_RUN:-0}" = "1" ]; then
  echo "DRY_RUN torchrun --nproc_per_node=$NPROC ... --learning_rate $LR --max_steps $STEPS"
  echo "DRY_RUN --per_device_train_batch_size $BS --gradient_accumulation_steps $GA ..."
  exit 0
fi
```

（`--max_steps`、`--hif8_ignore` 等要真的打印出来，测试 grep 的就是这些字面量。）

- [ ] **Step 4: 跑测试，确认通过**

Run: `bash tools/zyc/test_rescan_launcher.sh`
Expected: `OK  rescan launcher`

- [ ] **Step 5: 提交（先问 lmc）**

```bash
git add tools/zyc/run_stage1_pretrain_seed.sh tools/zyc/rescan_amax_key_20261210.sh tools/zyc/test_rescan_launcher.sh
git commit -m "feat(zyc): frozen full-dataset amax rescan launcher"
```

---

### Task 4: `rescan_key.py check`（G0 身份与自洽校验）

**Files:**
- Create: `tools/zyc/rescan_key.py`
- Test: `tools/zyc/test_rescan_key.py`

**Interfaces:**
- Consumes: Task 1/2 的 CSV（13 列，`samples,sample` 在末尾）；`VLA_SAMPLE_LOG` 的 JSONL `{rank, batch_counter, samples:[{dataset_idx, pair_idx, ...}]}`。
- Produces: `python tools/zyc/rescan_key.py check --layers '<glob>' [--sidecar J] [--dst-max 224] [--nproc 8] [--bs 12]`，逐项检查并 `exit 1`（有任何失败）；通过时打印各检查的一行摘要。后面 Task 5 复用它的 `read_rows()`。

- [ ] **Step 1: 写失败的测试**

```python
# tools/zyc/test_rescan_key.py
import os, sys, tempfile, json
D = tempfile.mkdtemp()
sys.path.insert(0, os.getcwd())
from tools.zyc.rescan_key import check_layers, key_of  # noqa: E402

# 2 个 rank、2 步、BS=2，标签 2 个，值可预测
hdr = ("step,role,label,numel,used,real,ratio,gnorm,zero_frac,zero_rows,ovr,"
       "samples,sample\n")
def write(rank, rows):
    with open(os.path.join(D, "layer_%d.csv" % rank), "w") as f:
        f.write(hdr)
        for r in rows:
            f.write(",".join(str(v) for v in r) + "\n")

used = 4.0 / 224.0
rows = []
for step in (1, 2):
    for sample in range(2):
        for lab, v in (("L.a", 1.0), ("L.b", 4.0)):
            rows.append([step, "g", lab, 6, "%.6e" % used, "%.6e" % (v / 224.0),
                         1.0, 0.0, 0.0, 0.0, 0.0, 2, sample])
write(0, rows); write(1, rows)

ok, problems = check_layers(os.path.join(D, "layer_*.csv"), nproc=8, bs=12, dst_max=224.0)
assert not ok, problems                       # 每步只有 2 个样本，应为 12 -> 必须报错
assert any("12" in p for p in problems), problems

# 公式：dataset_idx = 12*(8*(step-1)+rank) + sample
assert key_of(step=2, rank=3, sample=5, nproc=8, bs=12) == 12 * (8 * 1 + 3) + 5
print("OK  rescan_key check")
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `python tools/zyc/test_rescan_key.py`
Expected: `ModuleNotFoundError: No module named 'tools.zyc.rescan_key'`

- [ ] **Step 3: 实现**

在 `tools/zyc/rescan_key.py` 里：

```python
def key_of(step, rank, sample, nproc=8, bs=12):
    return bs * (nproc * (step - 1) + rank) + sample

def read_rows(paths):
    """流式 yield dict，缺 samples/sample 列的老文件按 samples=0,sample=-1 处理。"""
```

`check_layers(glob_pattern, nproc, bs, dst_max, sidecar=None) -> (ok, problems)`：

1. 用 `glob` 找文件；按 `rank` 从文件名取（`layer_3.csv` → 3），取不到就报错。
2. 每个 `(rank, step, label)` 的 `sample` 集合必须是 `{0..bs-1}`，否则记一条 problem
   （覆盖 Review Focus 4：先报出每个 rank 的 `(step,label)` 数，再报缺口）。
3. 自洽：每个 `(rank, step, label)` 的 `max_i(real_i) * dst_max` 与 `used` 的相对误差 < 1e-3。
4. 有 sidecar 时：按 `dataset_idx // bs` 归批，每批的 `dataset_idx` 集合必须等于
   `{key_of(step, rank, s) for s in range(bs)}`，且 `pair_idx` 与 sidecar 一致。
5. 时序 RAM：按 `(rank, step, label)` 排序（CSV 本来就是 step 递增写入的，逐块处理即可），
   不要把 2700 万行读进内存。

`argparse` 子命令 `check`，`--layers` 必填。

- [ ] **Step 4: 跑测试，确认通过**

Run: `python tools/zyc/test_rescan_key.py`
Expected: `OK  rescan_key check`

- [ ] **Step 5: 提交（先问 lmc）**

```bash
git add tools/zyc/rescan_key.py tools/zyc/test_rescan_key.py
git commit -m "feat(zyc): rescan identity/consistency checker"
```

---

### Task 5: `rescan_key.py aggregate`

**Files:**
- Modify: `tools/zyc/rescan_key.py`
- Test: `tools/zyc/test_rescan_key.py`（追加）

**Interfaces:**
- Consumes: Task 4 的 `read_rows` / `key_of`。
- Produces: `python tools/zyc/rescan_key.py aggregate --layers '<glob>' --out keys.csv [--thr -2.43] [--drop-layer REGEX] [--drop-label REGEX]`，输出
  `dataset_idx,pair_idx,key_binade,spread_p90p10,n_labels,group`，按 `dataset_idx` 升序。

- [ ] **Step 1: 写失败的测试（追加到 `tools/zyc/test_rescan_key.py`）**

```python
from tools.zyc.rescan_key import aggregate  # noqa: E402
import csv

# 3 个样本 x 2 个 label；逐层中位由全体样本决定
D2 = tempfile.mkdtemp()
hdr2 = hdr
with open(os.path.join(D2, "layer_0.csv"), "w") as f:
    f.write(hdr2)
    for sample, (va, vb) in enumerate([(1.0, 1.0), (16.0, 16.0), (256.0, 256.0)]):
        for lab, v in (("L.a", va), ("L.b", vb)):
            f.write("%d,g,%s,6,%.6e,%.6e,1,0,0,0,0,2,%d\n"
                    % (1, lab, 0.01, v / 224.0, sample))
out = os.path.join(D2, "keys.csv")
aggregate(os.path.join(D2, "layer_*.csv"), out, thr=-2.43, nproc=8, bs=12)
rows = list(csv.DictReader(open(out)))
assert [r["dataset_idx"] for r in rows] == ["0", "1", "2"], rows
# 3 个样本：1 / 16 / 256 -> 逐层中位 = 16 -> key = -4 / 0 / +4
assert abs(float(rows[0]["key_binade"]) + 4.0) < 1e-3, rows[0]
assert abs(float(rows[1]["key_binade"])) < 1e-3, rows[1]
assert abs(float(rows[2]["key_binade"]) - 4.0) < 1e-3, rows[2]
assert [r["group"] for r in rows] == ["2", "1", "1"], rows
assert rows[0]["n_labels"] == "2", rows[0]
assert abs(float(rows[0]["spread_p90p10"])) < 1e-9, rows[0]     # 两层 d 完全相同
print("OK  aggregate")
```

- [ ] **Step 2: 跑测试，确认失败**

Run: `python tools/zyc/test_rescan_key.py`
Expected: `ImportError: cannot import name 'aggregate'`

- [ ] **Step 3: 实现**

`aggregate(layer_glob, out_path, thr, nproc, bs, drop_layer=None, drop_label=None)`：

第一遍：逐 label 收集 `log2(real)` 并算中位（`statistics.median`）。为省内存按 label 累加
到 `array('d')` 或临时文件；27 个点 × 768k = 2,700 万个 double = 216 MB，可以直接留内存。
第二遍：`d = [log2(real_i,l) - median_l for l in labels]`，`key = median(d)`，
`spread = sorted(d)[int(.9*len(d))] - sorted(d)[int(.1*len(d))]`（**与 `seg_assign.py:35` 同一写法**），
`group = 2 if key < thr else 1`，`n_labels = len(d)`。
跳过 `real <= 0`（Review Focus 3）。`--drop-layer` / `--drop-label` 用 `re.search` 排除。
写 CSV 时同时打印：行数、两个组的占比、`n_labels` 的直方图、`dataset_idx` 的重复数与缺号数
（Review Focus 1）。

- [ ] **Step 4: 跑测试，确认通过**

Run: `python tools/zyc/test_rescan_key.py`
Expected: `OK  rescan_key check` 然后 `OK  aggregate`

- [ ] **Step 5: 提交（先问 lmc）**

```bash
git add tools/zyc/rescan_key.py tools/zyc/test_rescan_key.py
git commit -m "feat(zyc): aggregate per-sample amax into the zyc key and groups"
```

---

### Task 6: 跑 S1 / S2 并过 G1 / G2

**Files:**
- 无代码改动；产物在 `/mnt/sfs_turbo/lmc/runs/rescan_20261210/{s1,s2}/`

**Interfaces:**
- Consumes: Task 3 的启动器、Task 4/5 的 `rescan_key.py`。
- Produces: `s1/keys.csv`（排序用的 key）、`s2/keys.csv`（复现 + 漂移）、一份 `REPORT.md`。

- [ ] **Step 1: 查盘与查卡（不进容器，宿主机执行）**

```bash
df -h /mnt/sfs_turbo | tail -1        # 预期可用 > 30 GB（两次扫描各约 2.3 GB CSV + 6.8 GB 权重）
npu-smi info | grep -c "No running processes"   # 8 = 空闲
```

- [ ] **Step 2: G0 冒烟（2 步）**

```bash
OUT=/mnt/sfs_turbo/lmc/runs/rescan_20261210/smoke
VLA_SAMPLE_LOG=$OUT/samples.jsonl STEPS=2 bash tools/zyc/rescan_amax_key_20261210.sh \
  /mnt/sfs_turbo/models/Qwen3-VL-2B-Instruct "$OUT"
python tools/zyc/rescan_key.py check --layers "$OUT/layer_*.csv" \
  --sidecar "$OUT/samples.jsonl" --nproc 8 --bs 12 --dst-max 224
```

Expected: `check` 打印全部 OK。任一项失败就停——按 spec §5.4 回退到 sidecar 全量建映射。

- [ ] **Step 3: S1 全量（8000 步，约 2 h）**

```bash
bash tools/zyc/rescan_amax_key_20261210.sh /mnt/sfs_turbo/models/Qwen3-VL-2B-Instruct \
  /mnt/sfs_turbo/lmc/runs/rescan_20261210/s1 2>&1 | tee /mnt/sfs_turbo/lmc/runs/rescan_20261210/s1.driver.log
```

Expected: 日志末行 `TRAIN_EXIT=0`；`layer_*.csv` 共约 2,700 万行；每个 rank 8000 步。
扫完删掉启动器额外写出的权重目录（`s1/*.safetensors`、`s1/checkpoint-*`），只留 CSV 与 log。

- [ ] **Step 4: S1 聚合 + 分布摘要**

```bash
python tools/zyc/rescan_key.py aggregate --layers '/mnt/sfs_turbo/lmc/runs/rescan_20261210/s1/layer_*.csv' \
  --out /mnt/sfs_turbo/lmc/runs/rescan_20261210/s1/keys.csv --thr -2.43 --drop-layer 'layers\.27\.'
```

Expected: 768,000 行；`n_labels` 直方图的众数是 30（去掉 layer 27 的 5 个点）；组占比打印出来
（S1 在起步模型上，与 zyc 的 72.5/27.5 不必相同）。

- [ ] **Step 5: S2 全量（同命令，换 ckpt）**

把 Step 3 的两个路径换成 `pt_dts196_i200_disjoint2va_20261129_s42` 的目录与 `.../s2`。
若该 ckpt 不在盘上，跳过 S2，G1/G2 在报告里写「无可复现基线」。

- [ ] **Step 6: G1 复现 zyc**

```bash
python tools/zyc/rescan_key.py aggregate --layers '.../s2/layer_*.csv' --out .../s2/keys.csv \
  --thr -2.43          # 含 o_proj、含 layer 27，与 zyc 的 196 层同源
```

把 zyc 的 `groups.csv` 的每一行 `(step, k)` 按 `96*(step-1) + 8*k` 换成 `dataset_idx`，
与 `keys.csv` 的 `group` 逐样本比对。
Expected: 一致率 ≥ 99%；组占比 72.5/27.5 ±1 个点；边界样本（`|key+2.43| < 0.5`）~1.3%。
不一致就说明口径或身份有问题，**不要**继续排臂。

- [ ] **Step 7: G2 漂移**

```bash
python - <<'EOF'
import csv
a = {int(r["dataset_idx"]): float(r["key_binade"]) for r in csv.DictReader(open(".../s1/keys.csv"))}
b = {int(r["dataset_idx"]): float(r["key_binade"]) for r in csv.DictReader(open(".../s2/keys.csv"))}
d = sorted(abs(a[i] - b[i]) for i in a if i in b)
n = len(d)
print(n, "slots; median", d[n // 2], "p90", d[int(.9 * n)])
EOF
```

Expected: 中位差 < 1 binade。否则报告里写明「固定分组在 4k 步内会退化」。

- [ ] **Step 8: 写 REPORT.md 并提交（先问 lmc）**

报告含：G0/G1/G2 三个数字、组占比、`p90-p10` 中位、S1 的 ckpt 路径与
`pair_set_sha256` / `pair_order_sha256`（从 `s1.driver.log` 里抄）、以及「低梯度组只占
0.02% 梯度能量」这条反目标的判读建议。

```bash
git add docs/superpowers/plans/2026-12-10-amax-key-full-rescan.md   # 本计划
git commit -m "docs(zyc): amax key rescan plan"
```

---

## 自检记录

- 覆盖 spec：§5.1 → Task 1/2；§5.2/§5.3 → Task 3；§5.4 → Task 4；§5.5 → Task 5；
  §5.6 → Task 4 + Task 6 Step 2/6/7；§5.7 → Task 6。§6 与 §7 不是本计划的范围。
- 类型/名字一致：`key_of`、`read_rows`、`check_layers`、`aggregate` 四个名字在 Task 4/5/6 里一致；
  列名 `samples,sample` 与 `dataset_idx,pair_idx,key_binade,spread_p90p10,n_labels,group` 一致。
- Review Focus 五条各自落在：1→Task 5 Step 3 + Task 4 Step 3.4；2→Task 2 Step 1 的 `L.g2` 用例；
  3→Task 2 Step 1 的 `L.zero` 用例 + Task 5 的 `real <= 0` 跳过；4→Task 4 Step 3.2；
  5→Task 2 Step 3 的「早退在分叉之前」。
