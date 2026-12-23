# `kaze-edge` Schema `edge-1` Contract Reference

Load this file **only** when `kaze-kit detect` reports `runtime = "kaze-edge"`.
Always query `kaze-edge contract --json` first for live schema version, builtins, and ABI size.

## Device selection and replay

- Use the same ordered `--gpu` list and `--machine` on edge build, manifest generation, release checks and runtime execution. The first SM selects the bundle directory. Pin each additional distinct SM in `modules.*.arch_sources` and the release lockfile. `--gpu-arch` accepts an ordered list for cross-compilation.
- A development check requires a generated manifest. Use `--no-verify` for explicit pre-build source checks. G0 performs its own binary verification.
- For speculative traces `kaze-edge workload` defaults to `forced` replay using exact counts. Set `rows` to the verification width K including the seed. Only `natural` replay needs `--spec-tokens <ids.json>` with shareable IDs covering `max(context - K, 1)` positions. Use natural acceptance for algorithm changes. Keep `raw_verify` out of gates.
- For vision, use full placeholder spans and patch-major embeddings for dense placeholders that cross chunks. Compare cold and cached logits for repeated images, changed attachments and a following text-only turn.

## Five-Tier Physical Memory Model

| Tier | Backing | Role |
| --- | --- | --- |
| `vram_static` | Fixed GPU VRAM | Dense weights, routers, shared experts, scratch (supports per-arena `device` & `uma_fold`) |
| `vram_vmm` | Elastic CUDA VMM | Invariant virtual base for `KV`, `expert_cache`, and `transient_vmm_states` without graph recapture |
| `host_pinned` | NUMA-bound pinned DRAM | Single-copy GPU-native weights (`Pin-After-Fill`) shared across GPUs/CPU under `--ram-budget` |
| `host_mapped` | Coherent shared DRAM | 64B cache-line isolated mailboxes for lock-free `memop` `_v2` GPU/CPU doorbells |
| `nvme_direct` | 4096B-aligned `O_DIRECT` NVMe | Cold lookup tables, `.kew` caches, `SpillCost`-gated cold sessions, low-RAM overflow |

## Hard `edge-1` Invariants

1. **Packed Kernel Struct ABI (`pack`)**:
   - `pack` fields referencing `constant`/`var`/`expr` default to **4 bytes (`uint32_t`)**. Every 64-bit byte offset or stride MUST declare `"width": 8` and match `static_assert(sizeof(...))` in `.cu`.
   - Run `kaze-edge verify <manifest> --kernels artifacts/kernels/<target> --check-abi --json` (`kaze-kit gate g0`) to catch all CUDA `.cubin` and CPU `.so` ABI mismatches in one offline pass.
2. **Doorbells, Constants & Carry State**:
   - Every watched/signaled `host_mapped` mailbox doorbell (referenced by `workers.*.watch`/`signal`) MUST declare `"reset_before_exec": 0` and `"align": 64` (never `"alignment"`); ordinary non-doorbell `host_mapped` data buffers may omit `reset_before_exec`.
   - `constants` and `calib` keys MUST be `UPPER_SNAKE_CASE` (`E01_CONST_NAME`); `modules` declare `"target": "cubin" | "cpu_cabi"` (never `"backend"`). Every declared constant, var, state, buffer, module, op, and worker MUST be referenced (`E01_UNUSED_DECL`).
   - Persistent cache metadata carry buffers MUST set `"preserve_on_reset": true`.
   - Every dynamic variable declares explicit `vars.<name>.role` and `graph_mode` (`bucket` requires strictly ascending `buckets` | `dynamic` | `update_node`).
3. **VMM, Pinning & Graph Boundaries**:
   - Primary `expert_cache` `BytePool.min_bytes` MUST be `>= 67108864` (64 MiB, `AUTO_SIZE_THRESHOLD_BYTES`) and expose `fill: "state_capacity"` + `fill: "offload_policy"` for elastic resize so `I5` VMM elasticity never skips. Transient VMM states (e.g., vision encoders) legitimately use `min_bytes: 0` so idle buffers reclaim to 0.
   - `workloads/{serve,guard}.toml` MUST declare plural **`[[scenarios]]`** tables ordered by **monotonically non-decreasing `context * seqs`** to eliminate mid-pass VMM shrink -> cold-expert-cache regrow churn. Keep `preserve_expert_cache = false` as default unless real-text `serve` A/B proves otherwise (defer dynamic eviction tuning to `kaze-explore/topology`). Once real serving traces exist (`kaze-edge serve --trace --trace-dir <dir>`), generate production-weighted `workloads/serve.toml` via `kaze-edge workload --manifest <m> --trace <dir> --out workloads/serve.toml --json` (auto-sorted by `context * seqs` with `fidelity_pct` check) before launching `kaze-optimize`. Retain separate weighted guards for long context and the largest feasible concurrent batch.
   - Use `"pin_strategy": "pin_after_fill"` on GPU DMA/UVA `host_pinned` arenas (bypasses Linux `ulimit -l`), and `"pin_strategy": "none"` + `"overflow_arena"` (`FileMmapReadOnly`) on pure-CPU cold tables (GPU/DMA forbidden from touching `pin_strategy: "none"`).
   - Set `graph: false` on variable-length `prefill` and `graph: true` on `decode` / `spec_decode`. Prefer in-graph device sampling (`Fill::OutputTokens`), and clamp sensitive prefill `cuBLASLt` GEMM rows to `M = max(tokens, 8)` when small-`M` SIMT/HMMA chunk invariance matters.
4. **Selective `.kew` Packing**:
   - Raw `.safetensors` tensors are not 4096B aligned (`EINVAL` under `O_DIRECT`). Pack `nvme_direct` tiers with `scripts/pack.py --only-tier nvme_direct` into scratch storage (`$KAZE_EDGE_SPILL_DIR`).
5. **Dual-Target `DType` Spellings**:
   - Use canonical `edge-1` spellings only: `bf16`, `f16`, `f32`, `fp8e4m3`, `fp8e5m2`, `fp8e8m0`, `fp4e2m1`, `i4`, `u4`, `i8`, `u8`, `i32`, `u32`, `i64`, `u64`.
