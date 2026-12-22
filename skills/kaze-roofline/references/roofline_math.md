# Unified Multi-Engine & 4-Modal Roofline Math

## 1. Unified Multi-Engine Step Floor

Both `kaze-core` and `kaze-edge` obey the same multi-engine physical floor
(on `kaze-core` pure-GPU workloads, $T_{\text{PCIe}} = T_{\text{CPU}} = T_{\text{NVMe}} = 0$):

$$
T_{\text{floor}} = \max\Big(T_{\text{VRAM}} + T_{\text{launch}},\; T_{\text{compute}} + T_{\text{launch}},\; T_{\text{PCIe}},\; T_{\text{CPU}},\; T_{\text{DRAM-joint}},\; T_{\text{NVMe}}\Big)
$$

Where:
- **R/W-interpolated VRAM bandwidth**:

  $$
  B_{\text{VRAM}}(r) = r \cdot B_{\text{read}} + (1 - r) \cdot B_{\text{write}}, \quad r = \frac{\text{Bytes}_R}{\text{Bytes}_R + \text{Bytes}_W}
  $$
- **Shared Host Memory Controller Contention** (`kaze-edge` discrete concurrent PCIe + CPU):

  $$
  B_{\text{PCIe-ov}} + B_{\text{CPU-ov}} \le B_{\text{DRAM-local}} \implies T_{\text{DRAM-joint}} = \frac{\text{Bytes}_{\text{PCIe}} + \text{Bytes}_{\text{CPU}}}{B_{\text{DRAM-local}}}
  $$
  Uses `dram_gpu_local_gbps` by default (`dram_all_numa_gbps` only for explicit `numa: "numa_tp"`). Never sum solo PCIe + solo CPU ceilings independently.
- **Unified Memory (UMA) Single-Bus Contention** (`integrated: true` SoCs):
  GPU and CPU share one physical memory controller ($B_{\text{UMA}}$). With `uma_fold: true`, PCIe H2D traffic is zero; without `uma_fold`, a host copy consumes $2 \times \text{Bytes}_{\text{PCIe}}$ on the unified bus. Whenever $\ge 2$ unified streams (`GPU VRAM`, `CPU DRAM`, `uma_copy`) run concurrently:

  $$
  T_{\text{UMA-joint}} = \frac{\text{Bytes}_{\text{GPU-UMA}} + \text{Bytes}_{\text{CPU}} + \text{Bytes}_{\text{UMA-copy}}}{B_{\text{UMA}}}
  $$
  (`uma_joint` closes at $\ge 90\%$ SOL; prefer keeping routed work on GPU with `uma_fold: true`).
- **Sync Bubble**:

  $$
  T_{\text{bubble}} = \max\big(0,\; T_{\text{step-wall}} - T_{\text{active-ref}}\big)
  $$
  Uses exact NSYS `gpu_union_active_ms` when present (avoiding `top_k` truncation bias), falling back to $\sum T_{\text{active-ops}}$. If $T_{\text{bubble}} / T_{\text{step-wall}} \ge 10\%$, diagnose with `nsys` before tuning individual kernels.

## 2. Four Operator Modalities

Every entry in `op_specs.json` declares its physical `modality`:

1. **`streaming`**: Contiguous VRAM/DRAM/PCIe read/write kernels. `CLOSED` at **$\ge 90\%$** of calibrated R/W-interpolated ceiling (or gap `< 0.05 ms`).
2. **`small_m_tc`**: Tensor Core GEMM/MoE kernels at small `M` (`M = 1..128`). Denominator MUST be the host's calibrated `cuBLASLt`/`CUTLASS` TFLOPS at that exact `(M, N, K)` and dtype—never datasheet dense peak. If the dtype lacks calibration data, `kaze-kit roofline` emits `NEEDS_CALIBRATION` instead of guessing a fake peak. `CLOSED` at **$\ge 85\%\text{–}90\%$**.
3. **`constrained`**: Ops bounded by non-streaming physics (`access_pattern: "random_gather"`, `max_parallelism < sm_count`, `nvme_access: "random_4k"`, or `dram_joint`). Scale ceiling by the calibrated regime limit (`random_gather_gbps`, `max_parallelism / sm_count`, `nvme_random_4k_gbps`, `dram_gbps`). `CLOSED` at **$\ge 85\%$** (or `>= 90%` on `dram_joint`).
4. **`fuse_only`**: Saturated glue ops (`is_fusable_glue: true`). Banned from standalone tuning; eliminate via fusion into adjacent heavy ops.

## 3. Amdahl Priority Queue & Stage Convergence

$$
\Delta_{\text{recoverable}, i} = \text{share}_i \times \max\left(0,\; 1 - \frac{T_{\text{regime-floor}, i}}{T_{\text{actual}, i}}\right)
$$

- Always work on the open op with the **largest $\Delta_{\text{recoverable}, i}$** (not lowest raw `%SOL`).
- Skip standalone tuning if $\Delta_{\text{recoverable}, i} < 1.0\%$, while still counting non-`CLOSED` / non-`FUSE-ONLY` residuals in the total convergence sum (prevents fast sub-ms decode graphs from false-converging).
- Under concurrent multi-engine overlap ($\sum T_{\text{op}} > T_{\text{step-wall}}$), total recoverable percentage is capped at `<= 100%` and flagged with `multi_engine_overlap_detected`.
- Trigger **Solo-First** if the top open op has $\text{share}_i > 50\%$.
- Declare `kaze-optimize` converged and pivot to **`kaze-explore`** when $\sum_{i \notin \{\text{CLOSED},\,\text{FUSE-ONLY}\}} \Delta_{\text{recoverable}, i} < 5.0\%$, fusable glue share `< 10%`, and sync bubble `< 10%` (with zero `NEEDS_CALIBRATION` ops), OR 3 consecutive NCU-guided attempts yield `< 0.5%` gain.
