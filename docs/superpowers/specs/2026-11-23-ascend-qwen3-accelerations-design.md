# Qwen3-VL Ascend acceleration port

## Intent

Port the two Qwen2.5-VL NPU training optimizations with documented positive results to `drivingsdk-port`'s Qwen3-VL-2B path: Ascend FlashAttention-2 and valid-token cross-entropy (C1a). Carry forward the NPU runtime environment settings used by the successful source runs, and measure throughput on Qwen3-VL. Defer MFU computation until the user provides the FLOPs-counting script.

## Goals and non-goals

- Preserve the current SDPA and full-logit loss behavior as fallbacks.
- Validate numerical behavior and run paired throughput measurements on the Ascend box before treating either optimization as a win on Qwen3-VL.
- Keep runtime/correctness environment settings distinct from environment variables being tested as performance tunables.
- Do not port the leaf RMSNorm/SwiGLU/RoPE fusions (no measured benefit), Step 18 fusions (backward unsupported on the tested torch_npu build), profiling-only instrumentation, or unrelated Qwen2.5 training changes.

## Approaches

1. **Selective adaptation (chosen):** adapt only FA2 and C1a to Qwen3-VL, retaining fallback paths and enabling them explicitly for validation. This minimizes architecture-specific changes and limits scope to features with positive source-branch evidence.
2. **Broad parity port:** also bring over experimental fusions and profiling infrastructure. Rejected because the source notes show no benefit or missing backward support for those fusions, and profiling does not accelerate training.

## Design

- Qwen3-VL attention already dispatches through Transformers' attention interface. Route the NPU FA2 selection through the existing Ascend attention implementation, including sequence-length-aware causal masks; retain SDPA as the default/fallback until the Qwen3 NPU check passes.
- Add valid-token CE to the Qwen3-VL causal-LM forward path. Project only positions with non-ignored shifted labels; preserve the existing loss path for unsupported argument combinations or empty valid-label sets. Keep activation explicit until target measurements justify changing defaults.
- Retain the source runner's operational NPU settings (`INF_NAN_MODE_ENABLE=1`, `ASCEND_RT_VISIBLE_DEVICES`, `HCCL_DETERMINISTIC=TRUE`, and `ASCEND_LAUNCH_BLOCKING=0`) in the target run recipe. Evaluate any performance-tuning env vars separately on Qwen3-VL; the source `npu-port.md` reports no repeatable gain for its Step 16 matrix, so those are candidates, not established wins here.
- Keep CUDA behavior unchanged.

The source branch reports an FA2 improvement (its same-batch table values imply about 72.6% at batch 24) and a 2.6% C1a gain at batch 40. These are Qwen2.5-VL measurements, not expected Qwen3-VL results.

## Validation

- Compare SDPA and FA2 forward/backward results on the same Qwen3-VL input.
- Compare full-logit and valid-token CE loss and gradients for supported labels; cover ignored/empty labels and fallback cases.
- Run a short training smoke and paired same-config throughput runs on the existing Ascend box, using Qwen3-VL-2B for every measurement. Report the measured window, batch, sequence/image workload and device count. Defer MFU until the user supplies the Qwen3-VL FLOPs-counting script.
- Keep a feature opt-in if its target result is unsupported, incorrect, or has no repeatable gain.
