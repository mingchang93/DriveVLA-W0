# HiF8 shared-scale study — execution plan

Status: plan only, nothing implemented. Date 2026-12-02.
Scope: CTS-196 mb12 vs its BF16 counterpart, and DTS-196 i200 vs the same BF16
counterpart, on the disjoint-2VA nuPlan pretrain batch.

## 1. The gap to explain

Same weights schedule, same 768k pair set, same 4k steps on the 8k cosine;
mb 12 x 8 = gbs 96. EMA alpha 0.99, `E_1 = L_1`, last-500 window.

| seed | BF16 | CTS | CTS rel-of-EMA | CTS d nats | DTS | DTS rel-of-EMA | DTS d nats |
|---|---:|---:|---:|---:|---:|---:|---:|
| 42/42 | 1.3984 | 1.5012 | +7.35 % | +0.0952 | 1.4093 | +0.78 % | +0.0060 |
| 43/43 | 1.4016 | 1.5077 | +7.57 % | +0.1001 | 1.4986 | +6.92 % | +0.0930 |
| 44/44 | 1.4235 | 1.5078 | +5.92 % | +0.0906 | 1.5085 | +5.97 % | +0.0915 |

The question is whether one per-tensor scale shared by 12 samples explains the
CTS column. DTS is the second comparison: same sign as CTS at 43/44, ~0 at 42.

Three operational questions this plan must answer, with sample identity linked
back to the pickle:

- **Q1.** Within one segment, are the per-sample amax of different windows
  close?
- **Q2.** Across different segments and logs, is the per-sample amax spread
  large?
- **Q3.** When samples from different scenes share one batch scale, does the
  quantization error rise materially for the low-amax samples?

## 2. What is already established (do not redo)

- CTS quantises matmul **inputs** with one scale per tensor per call:
  `npu_dynamic_quant(..., quant_mode="pertensor")`, `dst_type_max=15` forward,
  `224` backward. Rank-local: `HIF8_CTS_SYNC=0` means 8 scales per global step,
  not one.
- DTS quantises the same tensors but syncs amax across ranks and refreshes every
  200 steps. CTS vs DTS therefore mixes *local vs synced* with *current vs stale*.
- `hif8_probe` already writes `amax, p50, p99, r50, r99, bin3, bin2, bin1, uf,
  ovr, sat, top1` per `(role, label)`; `HIF8_ELEM` (the elem sub-probe inside
  `hif8_probe.py`, rank-0 only) already computes parallel/perpendicular error.
  The missing pieces are the per-sample split and the sample identity.
- Dataset: 18,191 segments, 1,310 logs, 1,253,074 disjoint windows. For a
  uniformly drawn 12-sample microbatch, P(same segment) = 5.54e-5 (0.0037 pairs
  per step, one every ~270 steps) and P(same log) = 2.04e-3 (0.135 pairs per
  step, one every ~7.4 steps).
- One pickle entry is a **segment**: `segment_id = "<log>_seg_<NNN>"` and
  `log = nuplan_log_id(scene)` is the prefix before `_seg_`
  (`data_qwen_vla.py:698`). `scene_idx` from `_pair_to_scene_anchor` is local to
  the role split; the original pickle index is
  `self.source_scene_indices[scene_idx]` (`data_qwen_vla.py:824`). Log both.
- CTS mb12 `checkpoint-4000` exists for seeds 42/43/44. BF16 **mb1**
  `checkpoint-4000` also exists (`bf16mb1_20261201`), but the BF16 **mb12**
  checkpoint was not saved (the 11-28 BF16 arms ran to 8000 with
  `save_strategy=no`). The 2026-12-03 queue re-runs BF16 mb12 to 4k for
  s42/43/44; those new checkpoints are the matched reference. The BF16 mb1
  checkpoint is only an early auxiliary.
- `hif8_grid.json` is absent on a51-a54. Not needed: all three recipes below use
  the real hifloat8 cast.

## 3. Hypotheses and the discriminating prediction

- **H1 (mechanism).** Within a mixed microbatch the per-sample amax spread is
  large (`R_i = amax_batch / amax_i > 2`, i.e. > 1 binade) and small samples lose
  one or two mantissa bits.
- **H2 (direction).** The cost is larger in backward: `dst_type_max=224` puts the
  gradient body in the 2-bit band, so a shared scale should hurt `role=g` more
  than `role=x`.
- **H3 (granularity).** Per-token scaling recovers most of the error and
  per-sample adds little over per-token.
- **H4 (null).** `R_i < 1.3` and the error is flat in `R_i`; the shared scale is
  not the mechanism and the probe stops.

Prediction that separates H1 from H4: `e_i^shared` grows roughly 2x per binade
of `R_i` (3.6 % -> 7.2 % -> 14.4 % tail rounding), while `e_i^own` stays flat.
A flat `e_i^shared` kills H1.

## 4. Three recipes, all using the hardware hifloat8 cast

1. **per-tensor (deployed, CTS as-is):** `npu_dynamic_quant(t, dst_type=HIF8,
   quant_mode="pertensor", dst_type_max=15)` — one scalar.
2. **per-token (deployable):** `npu_quantize(t, scales=(N,1), axis=0,
   div_mode=True)` with `scales_i = row_amax_i / 15`. The op is documented as
   per-token dynamic quantisation; CTS explicitly selects `pertensor` instead.
3. **per-sample (diagnostic upper bound):** same op, but the `L` rows of sample
   *i* share `scales = sample_amax_i / 15`.

Backward runs the same three at `dst_type_max=224`.

For the diagnostic, if `npu_quant_matmul` cannot express a per-row scale on the
weight operand, cast with `npu_quantize`, dequantise, and do the matmul in bf16.
The cast is still the hardware op; only the accumulate path changes.

## 5. Phases

### P0 — sample identity sidecar (~4 h, no maths)

- `data_qwen_vla.py`, nuplan `__getitem__`: it already computes
  `scene_idx, cur_idx = self._pair_to_scene_anchor(pair_idx)`; add
  `data_dict["sample_meta"] = {dataset_idx, pair_idx, source_scene_idx,
  segment_id, log, cur_idx, pre_idx, n_valid, n_visual, n_text}`.
  `dataset_idx` is the `i` passed to `__getitem__` (it indexes `pair_indices`
  under pair sampling), recorded as the index actually fetched including the
  retry path; `source_scene_idx` round-trips to the original pickle. Derive
  `n_visual` from the image-pad token count if `image_token_masks` is absent.
- `DataCollatorForSupervisedVLADataset.__call__`: when `VLA_SAMPLE_LOG` is set,
  append one JSONL line per batch: `rank, batch_counter, [sample_meta, ...]`.
  GA=1 makes `batch_counter` equal to the step.
- Gate: 2-step smoke writes 12 metas per rank per step (8 JSONL lines per step
  when all ranks log) and the log names match the pickle's segments;
  `source_scene_idx` maps back to the same `segment_id` in the source pickle.

### P1 — cross-rank amax spread (~4 h + 2 x 10 min on one node)

- Small patch to `hif8_probe`: expand `{rank}` in `HIF8_PROBE` and add a `rank`
  column (8 processes currently append to one file with no rank field).
- Run CTS s42_o42 for 200 steps with `HIF8_PROBE_RANK=-1`; same for DTS s42_o42.
- Metric: for each `(label, role)`, `max/min` amax across the 8 ranks at the
  same step, and the distribution of `log2` ratio.
- Gate G1: spread < 0.3 binade means the cross-rank half of the story is dead;
  continue only with the within-rank per-sample question.

### P2 — offline per-sample probe (~10 h code, ~1 h runs on 6 cards)

New script `tools/zyc/probe_shared_scale.py`, one process per checkpoint on one
NPU, `GC=False`:

- Checkpoints: BF16 mb12 step-4000 and CTS mb12 step-4000 for seeds 42/43/44
  (6 total). The BF16 mb1 step-4000 checkpoint is an extra auxiliary until the
  matched mb12 arms finish.
  For each, run quant off (reference), per-tensor, per-token, per-sample. The
  BF16-4000 quant-off run is the primary bf16 reference; CTS-4000 quant-off
  separates weight state from quantisation. The step-8000 root model is an
  optional extra, no longer needed for the matched comparison. Run one process
  per checkpoint, six cards in parallel.
- Batches of 12, 20 each, built from the real dataset:
  - `same-segment` — 12 distinct windows, one `segment_id` (Q1).
  - `same-log` — 12 windows from one log but **12 distinct segments** (separates
    log from segment; 18,191/1,310 ~ 14 segments per log, so select logs with
    enough segments).
  - `mixed` — 12 distinct logs (worst case for Q2).
  - `real` — replay actual CTS training batches from the P0 sidecar
    (`dataset_idx`/`pair_idx`), one rank's 12-sample microbatch at a time; the
    real sampler occasionally puts two windows from one log in a batch.
  - `single` — 12 repeats of one window (quantization-error baseline with no
    sample variation).
- Hooks on layers 0/7/14/21/27 x `{q_proj, o_proj, down_proj}`; capture the
  layer input (`role=x`) and `grad_out` (`role=g`) from one bf16 forward+backward.
- `pad_sequence` gives `[B, L]` (`data_qwen_vla.py:1488`), so sample *i* is rows
  `[i*L, (i+1)*L)`. `_as_2d` flattens all rows, so padded positions are part of
  the real op; report amax both on all `L` rows and on valid rows only.
- Per sample *i* (`a_i = max|t_i|`, `A_b = max_i a_i`, `R_i = A_b/a_i`):
  - `a_i, p99, bin3/2/1, top1 share, n_valid, n_visual, n_text`.
  - Per-recipe error, not just the batch aggregate:
    `e_i^shared = ||W Q(t_i; A_b/dst_max) - W t_i|| / ||W t_i||`;
    `e_i^own` with `a_i`; `Delta_i = e_i^shared - e_i^own`.
  - Parallel/perpendicular split of the output-space error.
  - `role=g`: `grad_out` rows are sample-separable; `dw = sum_i g_i^T x_i` is
    not. Per-sample `dw` needs 12 backward passes and is out of scope unless
    Q3 is explicitly about `dw`.
- Max-statistic null: amax over more tokens is larger even under an identical
  distribution. Report `a_i` on a fixed `k`-token subsample and a within-sample
  bootstrap (split tokens in half, `log2 max(h1)/max(h2)`, ~100 draws). Compare
  between-segment spread to this null before calling it a scene effect.
- Link to the 0.09-0.10 nat gap, not only output-space error:
  - Forward loss at fixed weights: `L_bf16` vs `L_per-tensor` vs `L_per-token`
    on N fixed batches; mean Delta in nats and `exp(Delta)-1`.
  - Update error: `||dW_q - dW_bf16|| / ||dW_bf16||` and cosine on the same
    batch. Cosine alone hides magnitude.
  - Optional causal test: 500-1000 steps of per-token vs CTS, seed 42, same data
    order. Only this can establish that the shared scale causes the 4k-step gap;
    the one-batch probe establishes the mechanism and local magnitude.
- Operational-question mapping: Q1 = spread of `log2 a_i` in `same-segment` vs
  the bootstrap null; Q2 = between-segment variance / ICC, `mixed` vs
  `same-log`; Q3 = distribution of `Delta_i` and its slope against
  `log2 R_i`, including the worst-decile samples.
- Gate G2: `R_i < 1.3` in `mixed` and flat `Delta_i` -> stop and report the null
  (H4). `R_i > 2`, `Delta_i` growing ~1 binade per `log2 R_i`, and low-amax
  samples dominating -> continue. If per-token recovers most of `Delta_i`, H3.

### P3 — dose-response (optional, ~2 x 3 h on two nodes)

`mb1 x ga12` vs `mb12 x ga1`, gbs 96, 4k steps, seed 42 only, probes on. Only if
P2 shows a signal and we want to know whether the cost scales with B. This is
not needed to explain the measured CTS-vs-BF16 gap.

### P4 — write-up (~4 h)

Numbers and mechanism (or the explicit null) into `HANDOFF.md`; no PDMS claim.

## 6. Cost

P0 4 h, P1 4 h + 2 x 10 min, P2 10 h + ~1 h runs, P4 4 h: about 23 h, i.e.
~3 eight-hour days. (The earlier "1.5 days" assumed ~14 h days.) Adding P3
(~2 x 3 h on two nodes, ~3 h wall-clock in parallel): ~29 h, ~3.7 eight-hour
days.

The 2026-12-03 execution adds the BF16 mb12 4k re-run: three arms in parallel
on a51/a52/a53, ~3 h wall (4k steps on the 8k cosine), before the matched BF16
P2 probes can start.

Resources: P1 needs one 8-rank node for its two 200-step probes; P2 is six
independent one-card processes (BF16-42/43/44, CTS-42/43/44) run on six cards;
P0's 2-step smoke can run on either; P3 two nodes.

Dependencies: P0, P1 and P2's code are independent and can run in parallel.
P2's runs need P0's mapping; P3 starts only after P2's gate; P4 last.

## 7. Prerequisites and risks

- `npu_quantize(..., axis=0)` must accept an `(N,1)` scale; if it does not,
  fall back to per-sample only (block the tensor by `L` rows) and drop the
  per-token recipe.
- `npu_quant_matmul`'s `pertoken_scale` applies to `x1`; a per-row scale on the
  weight operand may not be expressible. For the diagnostic, quantize/dequantize
  and do a bf16 matmul; deployability of per-token weights is a separate check.
- `full_backward_hook` may not fire on the custom autograd Function; fallback is
  to wrap the layer call and capture `grad_out` via `torch.autograd.grad`.
- If `top1` share is large (amax set by one element), per-sample differences are
  about that outlier, not the scene; report it before interpreting `R_i`.
- BF16 and CTS step-4000 checkpoints exist for 42/43/44; use matched step. Do
  not use CTS weights with quantisation off as the bf16 reference; keep that as
  a second, weight-state control only.

## 8. Not claimed

No SFT, no PDMS, no "accuracy" from training loss; cross-tree comparisons
(11-28 BF16, 11-29/30 DTS, 12-02 CTS) are flagged wherever they appear.
Output-space quantization error alone does not establish that the shared scale
causes the 4k-step gap: that needs the fixed-weight loss/update delta and, if
run, the per-token training A/B.
