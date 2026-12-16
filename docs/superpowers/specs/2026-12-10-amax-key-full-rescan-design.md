# 全量样本 amax key 重扫 —— 设计

2026-12-10。状态：设计待批准，未实现。

## 1. 目的

给 768,000 个训练样本（pair slot）各算一个 `key`（zyc 的 per-sample amax 指标），
供后续「按 key 分桶排序 micro-batch」的**因果实验**使用：同一数据顺序下比 CTS 与 BF16，
隔离「per-tensor 共享 scale 是否解释 CTS-vs-BF16 的 ~7%」。
本设计只覆盖 key 的**生产**，不覆盖排序模式与实验臂本身。

zyc 的交接件：`/mnt/sfs_turbo/zyc/drivevla-w0-zyc/for-lmc-amax-grouping/`
（`HANDOFF-amax-grouping.md`、`groups.csv`、`layer.csv`、`seg_assign.py`）。
他们只测了 2,400 / 768,000 个样本，且样本身份是**推断**的。

他们那次扫描的条件（交接件环境变量块，逐项抄录，G1 复现的前提）：
冻结（`LR=1e-12`）、`HIF8=cts HIF8_IGNORE=lm_head`（196 个 Linear）、`ROLES=g`、
**196 层全测**、`BS=1 GA=12`、`DATA_SEED=42 ORDER_SEED=42`、`NUPLAN_PAIR_SAMPLES=768000`、
模型是训完 8000 步的 `pt_dts196_i200_disjoint2va_20261129_s42`、只跑了前 200 步
（200 × 12 = 2,400 行，`RANK=0`）。即：**离线冻结采样，不是训练中在线采样**。

## 2. 已确认的现状（不要重新论证）

- CTS 每 call 一个 per-tensor scale，`HIF8_CTS_SYNC` 默认 0 = 各 rank 自算
  （`models/quant/hif8_cts.py:74`）。所以**量化单位 = 一个 rank 的一个 micro-batch = 12 个连续样本**。
- 窄表探针 `HIF8_LAYER` 已存在（`models/quant/hif8_probe.py:333`），列
  `step,role,label,numel,used,real,ratio,gnorm,zero_frac,zero_rows,ovr`；`real = amax/dst_max`。
- 步号由训练侧注入：`set_step(global_step+1)`，`utils/train_qwen_vla.py:676`。
- 配对模式下 `fixed_pair_order=True`（`data_qwen_vla.py:1035`），`RossTrainer._get_train_sampler`
  因此返回 `SequentialSampler`（`utils/train_qwen_vla.py:87`）——顺序就是 `pair_indices` 的顺序，
  `--dataloader_shuffle` 在 pair 模式下不起作用，不需要动。
- 样本身份 sidecar 已实现：`VLA_SAMPLE_LOG` 每次 micro-batch 写一行
  `{rank, batch_counter, samples:[{dataset_idx, pair_idx, segment_id, ...}]}`
  （`data_qwen_vla.py:1863`、`:1998`）。不需要新写。
- 宽的 `HIF8_PROBE` 表每 call 只有**一个** amax（整张张量），`HIF8_PROBE_LABELS` 过滤只对它生效；
  窄表**没有** label 过滤（`_layer_record` 只按 step/role/rank 过滤）。
- 梯度在 loss 里被除一个 token 计数（`num_items_in_batch`，`utils/train_qwen_vla.py:114`）。
  无论这个计数是「整步全局平均」还是「每 rank 自己平均」，**两边都是 96 个样本一步**
  （zyc：BS=1 × GA=12 × 8 rank；本次：BS=12 × GA=1 × 8 rank），所以两边的偏移分布相同，
  G1 对比时自然抵消。而且这个因子**不从 key 里除掉**：key 定义在量化器实际看到的那个张量上，
  除掉就换了度量。（这也说明 `BS` 与 `GA` 可以互换而不改 key 的分布，只要「每步样本数」一致 ——
  我们选 GA=1 是为身份，不是为数值。）
- 阈值 `-2.43` 是 `seg_assign.py` 里的**常数**（`THR = -2.43`），不是分位数；交接件也写了
  「阈值在 -2~-3 间任挪」，所以保持常数，G1 的「72.5% ±1 个点」才是真检验而不是同义反复。

## 3. 目标 / 非目标

目标：
- 768,000 个 slot 全覆盖，每 slot 一行 `(dataset_idx, key, group)`，key 与 zyc 同口径。
- 样本身份**精确**，不靠推断。
- 顺手用两次扫描回答 zyc 未决的两件事：key 是否随模型状态漂移、同一个 scene 的多个 window 是否同组。

非目标：
- 不改量化路径（per-tensor 保持不变；探针只读）。
- 不实现排序模式（`PAIR_ORDER_MODE=amax_grouped` 是下一份设计）。
- 不重测 196 层；用 5 层的 35 个点（zyc 实测层间 Spearman 中位 0.876）。
- 不跑 BF16 对照臂。

反目标（做了也算失败）：
- key 在跑分组臂之后才产出 —— 排序必须在训练开始前就固定。
- 用训练后的 8k ckpt 当排序 key，而实验臂从 root 起步 —— 见 §5.2 的 S1/S2。

## 4. 方案对比

**A. 原样重放 BS=1 / GA=12（zyc 的做法，零代码）**
每个 micro-batch 就是一个样本，现有 `amax` 天然是 per-sample。
成本：他们 2,400 window / 24 min（8 卡）线性外推 = 768k 约 **128 h ≈ 5.3 天**；且身份仍是推断。

**B. 给窄表加 per-sample 列，用真实 batch size（选定）**
探针拿到的张量是 `[B*L, H]`，`L` 在批内恒定（`_as_2d`，`hif8_cts.py:102`；
collator 的 `pad_sequence` 补齐），所以 per-sample amax 就是
`a.reshape(B, -1).amax(1)` —— 复用它已经算过的 `abs()`，一次 host 同步不变。
吞吐回到训练态，成本约 **2 h 一次扫**（35 个 label）。

选 B。A 的唯一优点是零代码，但 5 天与半天（S1+S2 加聚合）的差别已经足够，且 A 不解决身份。

## 5. 设计

### 5.1 产品代码改动（一个文件）

`models/quant/hif8_probe.py`，三处：

1. **`HIF8_LAYER_LABELS`**（正则，默认空 = 不过滤）。窄表现在没有 label 过滤，
   不加以 196 层 × 768k = 1.5 亿行（~25 GB）。过滤后 **35 个点**（5 层 × 7 个投影）
   是 2,700 万行（~2.3 GB）。
   为什么是 35 而不是 zyc 的 15（`q_proj|o_proj|down_proj`）：客户规格里 `o_proj` 是
   **不量化**的（168 个 Linear，`hif8_cts.py:249`），而现有对照臂用 `HIF8_IGNORE=lm_head`
   （196 个）。两种口径的前途都还开着，多测 20 个 label 只多 ~30 min，却能事后按任意
   子集重算 key，不必重扫。同理 `role=g` 已经够（zyc 实测激活侧没有可分组结构）。
2. **`{rank}` 展开**。`LAYER_PATH` 直接 `io.open`（`:353`），8 个进程会写同一个文件；
   改成 `.replace("{rank}", str(_rank()))`，与 `HIF8_PROBE` 的约定一致。
3. **`HIF8_LAYER_BS`**（默认 0 = 关）。`>0` 时每个量化点写 `B` 行，在现有列**末尾追加**
   `samples,sample`；只把 key 需要的列填真值，其余置 0：

   ```
   step,role,label,numel,used,real,samples,sample
   812,g,model.language_model.layers.14.mlp.down_proj,704512,3.1e-03,1.3e-04,12,7
   ```

   `numel` 用 per-sample 的 `L*H`，`real = amax_i / dst_max`，`used` 仍是**整批**的 scale。
   自洽检查因此不需要额外的聚合行：`max_i amax_i / used ≈ dst_max`。

向后兼容：`seg_assign.py` 这类消费者用 `csv.DictReader` 按列名取值，追加列不影响。

### 5.2 两次扫描，同一份 pair set

两次都是**冻结**跑（`LR=1e-12`，`SHUFFLE` 在 pair 模式下本就不生效），唯一区别是 ckpt：

- **S1 = 实验臂的起点 ckpt = `/mnt/sfs_turbo/models/Qwen3-VL-2B-Instruct`**
  （`arm_cts_mb12_order_20261202.sh:36` 里那个 `MODEL`）。排序用的就是它。这是唯一正确的选择：
  key 必须在臂开始训练的那个模型状态上测。
- **S2 = zyc 用的 8k ckpt**（`pt_dts196_i200_disjoint2va_20261129_s42`）。两个用途：
  复现他们的 72.5/27.5 与阈值门禁；与 S1 在同一批 slot 上比 key —— 直接回答 zyc §6 的漂移问题。

`LR` 不能传 0（`cosine_with_min_lr` 会除零），传 `1e-12`。

除探针外还要一个**启动器**：`run_stage1_pretrain_seed.sh:175` 把 `--learning_rate 5e-5`
写死了，也没有透传 `HIF8_LAYER*`（env 自动继承，只有 LR 需要改）。所以加一行
`LR=${LR:-5e-5}` 并让那一行用 `$LR`，或在 `tools/zyc/` 下放一个新的 rescan 包装脚本。
这是启动器改动，不是产品代码。

### 5.3 跑法

```
NPROC=8 BS=12 GA=1 GC=False SAVE_STRATEGY=no STEPS=8000
LR=1e-12
MODEL=/mnt/sfs_turbo/models/Qwen3-VL-2B-Instruct      # S1；S2 换 8k ckpt 目录
PAIR_SAMPLING=1 PAIR_SAMPLING_MODE=disjoint_2va
DATA_SEED=42 ORDER_SEED=42 SEED=42 NUPLAN_PAIR_SAMPLES=768000
HIF8=cts HIF8_IGNORE=lm_head
HIF8_LAYER=<out>/layer_{rank}.csv HIF8_LAYER_FROM=0 HIF8_LAYER_EVERY=1 HIF8_LAYER_WIN=0
HIF8_LAYER_ROLES=g HIF8_LAYER_BS=12
HIF8_LAYER_LABELS='layers\.(0|7|14|21|27)\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)'
HIF8_PROBE_RANK=-1
DATALOADER_PIN_MEMORY=False
```

`GA=1` 不是为速度，是为身份：一个量化点每步每 rank 恰好一次 call，步号即 batch 号。
8000 步 × 96 = 768,000，恰好一个 epoch，`pair_indices` 的顺序与 4k 臂完全一致。

### 5.4 身份映射

`SequentialSampler` + accelerate 的 batch 轮转分片 + 8 rank、12/批、64000 批整除 8：

```
dataset_idx = 12 * (8 * (step-1) + rank) + sample
```

S1/S2 各 8000 步、每 rank 每步 12 个 `dataset_idx`，并集恰好是 `0..767999` 各一次。
这是**推断**，必须由 G0 验证，不靠推理上生产。

两个实现细节：

- G0 用 sidecar 校验时**不要按 `batch_counter` 对批**：启动器固定
  `--dataloader_num_workers 12`，collator 跑在 12 个 worker 里，`batch_counter` 每个
  worker 各自从 0 起、文件行序也乱。按 `dataset_idx // 12` 归批即可恢复。
- `__getitem__` 在 i 连失败 3 次后会改取 `min(i+1, N-1)`（`data_qwen_vla.py:1707`），
  于是该 slot 的探针行装的是邻居的内容。全失败会直接抛异常（可见），所以只会出现
  「偶发 I/O 抖动」和「数据真缺」两种。聚合时统计 `dataset_idx` 的重复与缺号并报告：
  训练时同样的文件会让同一次替换重现，key 仍然对得上；真缺数据的 slot 要单独列出。
  G0 只验公式，验不出这个，所以放在聚合的门禁里。

### 5.5 离线聚合（一个新脚本）

`tools/zyc/rescan_key.py`，两遍：

1. 逐层算 `median_over_samples(log2 real)`（每个 label 各自一个常数；35 个）。
2. 每 slot：`key = median_over_labels[ log2 real_i - layer_median ]`（`real` 与 `amax` 只差
   一个常数 `dst_max`，在减逐层中位时精确抵消，全流程统一用 `real`），
   `group = 2 if key < -2.43 else 1`；另出「去掉 layer 27」和「196 口径（含 o_proj）/
   168 口径（不含 o_proj）」的几版 —— 因为存的是逐 label 原始行，这些只是聚合期的子集选择。

输出 `keys.csv`：`dataset_idx, pair_idx, segment_id, log, key_binade, spread_p90p10, n_labels, group`。
`spread_p90p10` 用来标记归组不确定的样本（zyc 的中位 1.33 binade）。

### 5.6 门禁

- **G0（2 步冒烟，~5 min）**
  - 8 个 `layer_{rank}.csv` 都存在，每 label 每步 12 行，`sample` 0..11 齐全。
  - `VLA_SAMPLE_LOG` 打开跑 2 步；按 `dataset_idx // 12` 归批（见 §5.4），
    每个批的 `dataset_idx` 必须落在 §5.4 公式给出的区间内，且 `dataset_idx → pair_indices[i]`
    与 sidecar 的 `pair_idx` 一致。
  - `max_i(amax_i) ≈ used * dst_max`（反向 224），相对误差 < 1e-3。
  - 公式若不符（比如 accelerate 改成连续切片），**停**，用 sidecar 全量建映射（多 ~2 h）。
- **G1（S2 对 zyc 复现）**
  用 §5.4 把 zyc 的 2400 行 `(step, micro_batch)` 换算成 `dataset_idx`：
  他们 BS=1、`RANK=0`，一步 96 个 batch，rank0 拿 `96*(s-1) + 8k`（k=0..11）。
  取这些 slot 的 key，**用同一个 −2.43 常数、不重标定**，逐样本比 group：
  一致性应 ≥ 99%（差异只应来自 `key_spread_p90p10` 大的边界样本）。组占比 72.5/27.5 ±1 个点，
  边界样本 ~1.3%。比较时用「含 o_proj、去掉 layer 27」的 196 口径子集，与 zyc 的 196 层同源。
- **G2（漂移）** S1 与 S2 同 slot 的 key 差分布。中位差 < 1 binade 视为排序在 4k 步内稳定；
  否则分组臂的「同桶」会随时间退化，需在报告里写明，或在臂里加一次中途重排。

### 5.7 成本

| 项 | 量 |
|---|---|
| 代码 | `hif8_probe.py` ~30 行 + 启动器 1 行（`LR` 参数化） |
| 冒烟 | 2 步，~5 min |
| S1 / S2 各一次（35 label） | 8000 步，估 1.5–2 h（12-05 实测 2.64 s / 1152 样本；探针开销按 call 计，12 样本摊一次） |
| 聚合 | ~1 h |
| 产物 | 每个 ckpt 约 2.3 GB CSV |
| 合计 | 一个节点约 5–6 h 挂钟 |

## 6. 与因果实验的衔接（下一份设计）

框架已经够：`keys.csv` 是 `dataset_idx` 索引的，排序只需要一个新模式
（`PAIR_ORDER_MODE=amax_grouped`），把 12 个同 group 的 slot 排进一个 micro-batch，
沿用 `_scene_grouped_pair_order` 的 block 机制（`data_qwen_vla.py:1069`）。
实验臂至少 4 个：G-CTS、G-BF16、以及已有的随机序 R-CTS / R-BF16（12-02/12-03）。
归因用差中差：`(G-CTS − G-BF16) − (R-CTS − R-BF16)`；顺序效应本身由
`queue_grouped_20261208.sh` 的 scene-grouped 臂给出量级参考。

口径必须两边一致：R-CTS / R-BF16 是 `HIF8_IGNORE=lm_head`（196 个 Linear），所以 G 臂也用 196
（**已定，2026-12-10**：与 R 臂对齐优先于客户 168 规格）；扫出来的 CSV 里含逐 label 原始行，
将来切到客户 168 口径（`o_proj` 不量化）只需重算 key 并同时换臂，不需要重扫。

## 7. 风险与未决

1. **掉在 0.02% 那边**。zyc 的数据说低梯度组只占梯度能量 0.02%，而它正是被压的那组。
   分组可能改了 loss 的 3-4 位小数。这不是重扫的问题，是实验能不能出信号的问题；
   G1/G2 之后先做 §6 的 DiD 判读，别先生成 arm。
2. **S1 的 ckpt 必须钉死**。key 与模型状态绑定，臂换了起点 key 就作废。启动前把
   root ckpt 路径与 `pair_set_sha256` / `pair_order_sha256` 记进实验日志。
3. **5 层 / 35 个点，zyc 是 196 层**。Spearman 0.876 是**中位**，p10 是 0.808；
   少量样本可能因此换组，S1/S2 与 G1 的差异都有一部分来自这里，不是漂移。
   `keys.csv` 带 `spread_p90p10`，分组臂里可把这批样本单独记。
4. **`L*H` 的整除假设**。`HIF8_LAYER_BS` 与真实 batch 不符时 `reshape` 会抛错或写错行；
   探针里加一条 `n_all % bs == 0` 的判断，不符就只写整批行并打一次告警。
5. **`real` 不是 amax**（backward `dst_max=224`）。聚合全程用 `real`；它和 `amax` 只差常数，
   但混用两列会在逐层中位那一减去错。

## 8. 交给实施者的自由

- 探针三处改动的落点（一个函数内还是拆开）、CSV 列顺序、`rescan_key.py` 的文件布局与
  是否复用 `seg_assign.py`，都由实施者定。
- S2 是否真跑，取决于 8k ckpt 是否还在盘上；不在就只跑 S1，G1/G2 降级为「无可复现基线」。
