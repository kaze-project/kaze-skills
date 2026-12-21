# Unified Multi-Engine & 4-Modal Roofline Math

## 1. Unified Multi-Engine Step Floor

Both `kaze-core` and `kaze-edge` obey the same multi-engine physical floor
(on `kaze-core` pure-GPU workloads, $T_{\text{PCIe}} = T_{\text{CPU}} = T_{\text{NVMe}} = 0$):

$$T_{\text{floor}} = \max\Big(T_{\text{VRAM}} + T_{\text{launch}},\; T_{\text{compute}} + T_{\text{launch}},\; T_{\text{PCIe}},\; T_{\text{CPU}},\; T_{\text{DRAM\_joint}},\; T_{\text{NVMe}}\Big)$$

Where:
- **R/W-interpolated VRAM bandwidth**:
  $$B_{\text{VRAM}}(r) = r \cdot B_{\text{read}} + (1 - r) \cdot B_{\text{write}}, \quad r = \frac{\text{Bytes}_R}{\text{Bytes}_R + \text{Bytes}_W}$$
- **Shared Host Memory Controller Contention** (`kaze-edge` concurrent PCIe + CPU):
  $$B_{\text{PCIe\_ov}} + B_{\text{CPU\_ov}} \le B_{\text{DRAM\_total}} \implies T_{\text{DRAM\_joint}} = \frac{\text{Bytes}_{\text{PCIe}} + \text{Bytes}_{\text{CPU}}}{B_{\text{DRAM\_total}}}$$
  Never sum solo PCIe + solo CPU ceilings independently.
- **Sync Bubble**:
  $$T_{\text{bubble}} = \max\big(0,\; T_{\text{step\_wall}} - \sum T_{\text{active\_ops}}\big)$$
  If $T_{\text{bubble}} / T_{\text{step\_wall}} \ge 10\%$, diagnose with `nsys` before tuning individual kernels.

## 2. Four Operator Modalities

Every entry in `op_specs.json` declares its physical `modality`:

1. **`streaming`**: Contiguous VRAM/DRAM/PCIe read/write kernels. `CLOSED` at **$\ge 90\%$** of calibrated R/W-interpolated ceiling (or gap `< 0.05 ms`).
2. **`small_m_tc`**: Tensor Core GEMM/MoE kernels at small `M` (`M = 1..128`). Denominator MUST be the host's calibrated `cuBLASLt`/`CUTLASS` TFLOPS at that exact `(M, N, K)` and dtype—never datasheet dense peak. If the dtype lacks calibration data, `kaze-kit roofline` emits `NEEDS_CALIBRATION` instead of guessing a fake peak. `CLOSED` at **$\ge 85\%\text{–}90\%$**.
3. **`constrained`**: Ops bounded by non-streaming physics (`access_pattern: "random_gather"`, `max_parallelism < sm_count`, `nvme_access: "random_4k"`, or `dram_joint`). Scale ceiling by the calibrated regime limit (`random_gather_gbps`, `max_parallelism / sm_count`, `nvme_random_4k_gbps`, `dram_gbps`). `CLOSED` at **$\ge 85\%$** (or `>= 90%` on `dram_joint`).
4. **`fuse_only`**: Saturated glue ops (`is_fusable_glue: true`). Banned from standalone tuning; eliminate via fusion into adjacent heavy ops.

## 3. Amdahl Priority Queue & Stage Convergence

$$\Delta_{\text{recoverable}, i} = \text{share}_i \times \max\left(0,\; 1 - \frac{T_{\text{regime\_floor}, i}}{T_{\text{actual}, i}}\right)$$

- Always work on the open op with the **largest $\Delta_{\text{recoverable}, i}$** (not lowest raw `%SOL`).
- Skip standalone tuning if $\Delta_{\text{recoverable}, i} < 1.0\%$, while still counting non-`CLOSED` / non-`FUSE-ONLY` residuals in the total convergence sum (prevents fast sub-ms decode graphs from false-converging).
- Under concurrent multi-engine overlap ($\sum T_{\text{op}} > T_{\text{step\_wall}}$), total recoverable percentage is capped at `<= 100%` and flagged with `multi_engine_overlap_detected`.
- Trigger **Solo-First** if the top open op has $\text{share}_i > 50\%$.
- Declare `kaze-optimize` converged and pivot to **`kaze-explore`** when $\sum_{i \notin \{\text{CLOSED},\,\text{FUSE-ONLY}\}} \Delta_{\text{recoverable}, i} < 5.0\%$, fusable glue share `< 10%`, and sync bubble `< 10%` (with zero `NEEDS_CALIBRATION` ops), OR 3 consecutive NCU-guided attempts yield `< 0.5%` gain.
