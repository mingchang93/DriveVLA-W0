# Qwen3-VL Ascend Accelerations Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add opt-in Ascend FA2 and valid-token CE to the Qwen3-VL-2B ROSS training path and verify correctness plus throughput on Qwen3-VL.

**Architecture:** Keep the existing SDPA and full-logit loss paths as fallbacks. Add a Qwen3-compatible NPU FA2 adapter using the existing `npu_flash_attention` integration, and add C1a in the Qwen3 causal-LM forward path. Gate each optimization explicitly; use the successful run environment as the benchmark baseline.

**Tech Stack:** Python, PyTorch, Transformers 4.56.0, torch_npu 2.11.0, Ascend 950DT / CANN 9.2, DeepSpeed.

**Spec:** `docs/superpowers/specs/2026-11-23-ascend-qwen3-accelerations-design.md`

## Global Constraints

- Target model is Qwen3-VL-2B; do not port Qwen2.5-specific modules wholesale.
- Keep CUDA behavior unchanged and preserve SDPA/full-loss fallbacks.
- Runtime environment for box runs: `INF_NAN_MODE_ENABLE=1`, `ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`, `HCCL_DETERMINISTIC=TRUE`, `ASCEND_LAUNCH_BLOCKING=0`.
- Do not call source-branch performance environment variables proven neutral as wins; any additional tuning variable requires a same-workload Qwen3 A/B.
- All throughput results in this migration must be measured on Qwen3-VL-2B and report workload, batch, devices, and timing window.
- Defer MFU calculation until the user provides the Qwen3-VL FLOPs-counting script; do not estimate or substitute another model's count.
- No remote file copying. Any code needed on the box must follow the approved local commit → push → git landing flow.

## Review Focus

- `labels` are all ignored: retain the exact full-logit fallback and return the same zero-loss behavior.
- Labels with only some supervised positions: shifted token selection and CE reduction must match the existing causal loss, including gradient accumulation normalization.
- `logits_to_keep` or supplied loss kwargs are unsupported by C1a: fall back without changing output shape or semantics.
- FA2 sequence lengths exceed 2048: grow the causal mask while retaining the minimum size required by the tested NPU tiler.
- CUDA or CPU run with either env flag enabled: do not import or invoke NPU-only operators; retain the original path.
- Generated Qwen3-VL model classes must retain `_can_record_outputs`; otherwise nested `check_model_inputs` wrappers fail before the loss path.

---

### Task 1: Valid-token CE for Qwen3-VL

**Files:**
- Modify: `reference/transformers/src/transformers/models/qwen3_vl/modular_qwen3_vl.py` (`Qwen3VLForConditionalGeneration.forward`)
- Generate: Qwen3-VL `modeling_qwen3_vl.py` and `processing_qwen3_vl.py` from the modular source
- Test: `tools/ascend_parity/check_qwen3_valid_token_ce.py`

**Interfaces:**
- Consumes: existing model forward arguments `labels`, `logits_to_keep`, and `kwargs`.
- Produces: `ROSS_VALID_CE=1` selects only non-ignored shifted label positions for `lm_head`; unsupported/empty cases use the original loss path.

- [ ] **Step 1: Add parity checks** for non-empty, partially ignored, all-ignored, and unsupported-argument cases. Compare loss and gradients against the unmodified full-logit path.
- [ ] **Step 2: Run the checks** on CPU with a small Qwen3-VL config and confirm they fail because C1a is not implemented.
- [ ] **Step 3: Implement the gated C1a path** in `Qwen3VLForConditionalGeneration.forward`, preserving the existing output fields and fallback behavior.
- [ ] **Step 4: Run the parity checks** and require matching loss/gradients within the test tolerance.

### Task 2: Qwen3-compatible NPU FA2

**Files:**
- Modify: `reference/transformers/src/transformers/integrations/npu_flash_attention.py`
- Modify: `reference/transformers/src/transformers/models/qwen3_vl/modular_qwen3_vl.py` only if required to route the Qwen3 attention interface through the NPU adapter
- Generate: Qwen3-VL `modeling_qwen3_vl.py` and `processing_qwen3_vl.py` from the modular source
- Modify: `utils/train_qwen_vla.py` to select FA2 only when explicitly enabled and available
- Test: `tools/ascend_parity/check_qwen3_npu_fa2.py`

**Interfaces:**
- Consumes: Qwen3's `ALL_ATTENTION_FUNCTIONS` dispatch and the existing `npu_flash_attn_func` / `npu_flash_attn_varlen_func`.
- Produces: `ROSS_NPU_FA2=1` routes NPU Qwen3 attention to the Ascend adapter; otherwise retain SDPA. The causal mask cache is keyed by device and sufficient sequence length, with a 2048 minimum for the documented tiling constraint.

- [ ] **Step 1: Add adapter tests** for causal/non-causal calls and sequence lengths below, at, and above 2048; verify CUDA bypasses NPU imports.
- [ ] **Step 2: Run the tests** and confirm the Qwen3 adapter/mask behavior is not wired yet.
- [ ] **Step 3: Wire the adapter** into Qwen3's attention dispatch and add the explicit opt-in selection/fallback in `utils/train_qwen_vla.py`.
- [ ] **Step 4: Run local tests and static checks**; require the existing SDPA behavior to remain selected when the flag is absent.
- [ ] **Step 5: On the box, compare FA2 against SDPA** for forward/backward outputs on the same Qwen3-VL input before training.

### Task 3: Qwen3-VL box validation and measurements

**Files:**
- Modify: none unless a failure requires a local fix
- Evidence: run logs in the existing ignored `logs/` area; summarize results in the handoff

**Interfaces:**
- Uses: `ROSS_NPU_FA2=1` and `ROSS_VALID_CE=1` as independent toggles.
- Produces: same-config baseline, per-feature, and combined throughput measurements on Qwen3-VL-2B; final report includes samples/s, step time, workload and timing details. MFU is deferred.

- [ ] **Step 1: Confirm the box is idle and identify the live environment** through the user's tmux pane; use the known 8× Ascend 950DT / CANN 9.2 / torch_npu 2.11.0 environment.
- [ ] **Step 2: Run the NAVSIM training smoke** with the known-good runtime environment and existing Qwen3-VL-2B data/model.
- [ ] **Step 3: Run paired same-config Qwen3-VL throughput measurements** for SDPA/full CE, FA2/full CE, SDPA/C1a, and FA2/C1a. Use the same seed, data order, batch and schedule; drop the first 5 steps and report the steady-state median.
- [ ] **Step 4: Run a nuPlan training smoke** with the selected passing configuration to confirm the second dataset path remains functional.
- [ ] **Step 5: Report target results separately from source-branch evidence.** Keep a feature opt-in if correctness fails or its Qwen3-VL gain is not repeatable; note MFU is deferred pending the user's FLOPs-counting script.

## Plan self-review

- Spec coverage: FA2 adapter, C1a, runtime environment, CUDA fallback, Qwen3-only throughput, deferred MFU, and box validation are assigned to Tasks 1–3.
- Review-focus cases map to Tasks 1–2 parity tests and Task 3's real NPU checks.
- MFU is explicitly deferred at the user's direction until the Qwen3-VL FLOPs-counting script is provided.
- No broad profiler, fused-op set, environment tuning sweep, or unrelated Qwen2.5 training changes are included.
