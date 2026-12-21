# Explore Track 1: Compression (`explore/compression`)

**Physical Lever 1**: Reduce bits moved per parameter / KV token ($\text{Bytes}_{\text{weight}} \downarrow$, $\text{Bytes}_{\text{KV}} \downarrow$, $\text{Bytes}_{\text{state}} \downarrow$) beyond standard 8-bit hygiene once kernels hit modal memory-bandwidth ceilings.

## Governing Principles

1. **Residual-Stream Topology Sensitivity Law**:
   - Quantization sensitivity follows **residual-stream write topology**, not tensor size.
   - Projections writing directly into the residual stream (attention output proj,
     shared expert down-proj, linear-attention output proj) typically drive the
     majority of sub-8-bit KL drift. Protecting that ~20%–30% in higher precision
     (e.g., `FP6` / `Q8_0`) while packing the remaining ~70%–80% to group-64 `INT4`
     / `FP4` routinely beats uniform 4-bit on BOTH KL and real speculative throughput
     (because preserved logit fidelity preserves draft acceptance length!).
2. **Immutable On-Disk Checkpoints**:
   - Perform all packing in startup `derive` programs; never mutate HF `.safetensors`.
   - Always ship `--compression none` restoring exact `M0` output (`Δmean_KL == 0.0`).
   - Always measure KL / regret against the **original uncompressed `.kaze/anchor/`**.

## Phase 1: Cheap Falsification (Before Writing Packed Kernels)

1. **Offline Weight & Entropy Audit**: Compute per-tensor kurtosis, channel outliers,
   and group-wise SQNR across candidate formats (`INT4` G32/G64/G128, `FP6`, `NVFP4`,
   `MXFP4`, `K8V4`). Flag outlier/residual protect-list tensors early.
2. **Bit-Exact Fake-Quant Probe**: Build one runtime-parameterized fake-quant probe
   and assert `mode=0` passthrough yields `|Δmean_KL| == 0.0`.
3. **Incremental KL/MiB Screening**: Rank each projection family by `Δmean_KL per MiB saved`
   across multi-domain prompts; prune all `NO-GO` recipes into `attempts.jsonl`.

## Phase 2: Packed Kernels, Pareto Matrix & Long-Context Validation

1. Implement 2–3 Pareto points (conservative / balanced / aggressive) behind a
   declarative recipe flag, ensuring zero prefill compute regression (keep compute-bound
   large-batch prefill on native Tensor Core dtypes when beneficial).
2. Gate through G0–G4 (`--screen-first`) + G5/G6, including **long-context paired
   evaluation** (e.g., retrieval / reasoning up to target context) and real speculative
   `mean_accept_len` check (compression MUST NOT silently collapse draft acceptance!).
