# `kaze-edge` CPU C-ABI (`cpu_cabi`) Reference

Load this file **only** when `kaze-kit detect` reports `runtime = "kaze-edge"`.

## Frozen 112-Byte `KazeCpuCtx` Contract (ABI v1, LP64)

Matches live `<kaze_edge_cpu_abi.h>` byte-for-byte (`sizeof(KazeCpuCtx) == 112`,
`offsetof(KazeCpuCtx, worker_numa_node) == 96`):

1. **Header, Entry Signature & Required Exports**:
   - `#include <kaze_edge_cpu_abi.h>` (resolved from `$KAZE_EDGE_INCLUDE` or sibling runtime repo; use `#if defined(__has_include)` fallback for pure-CPU CI).
   - Export `uint32_t kaze_edge_cpu_abi_version(void)` returning `KAZE_EDGE_CPU_ABI_VERSION` (`1`).
   - Export `uint32_t <entry>__abi_args_size(void)` returning `sizeof(ArgsStruct)` for offline `kaze-edge verify --check-abi --json` validation.
   - Standard entry signature (`kaze_cpu_op_fn_t`):
     ```c
     int32_t my_op(const uint8_t* args_pack, uint32_t args_size, const KazeCpuCtx* ctx);
     ```
     Fail closed unless `args_pack != NULL`, `ctx != NULL`, `args_size >= sizeof(ArgsStruct)`, `ctx->abi_version == 1u`, and `ctx->struct_size >= sizeof(KazeCpuCtx)`.
2. **Thread Pool & Per-Worker Scratch (`ctx->pool_handle`)**:
   - Task callback signature: `void task(uint32_t worker_idx, uint32_t chunk_id, void* user_ctx)`.
   - Dispatch uniform work via `ctx->parallel_for(ctx->pool_handle, total_chunks, task, user_ctx)`, skewed MoE work via `ctx->parallel_steal(...)`, and NUMA-pinned work via `ctx->parallel_for_numa(ctx->pool_handle, node, total_chunks, task, user_ctx)`.
   - Request 64B-aligned L1/L2-hot scratch via `void* s = ctx->thread_scratch(ctx->pool_handle, worker_idx, &bytes)` and query worker affinity via `ctx->worker_numa_node(ctx->pool_handle, worker_idx)`.
   - Treat `ctx->step_id` as diagnostics only; never let thread scheduling order change FP reduction order.
3. **Zero-Allocation, Zero-Thread-Spawn Discipline**:
   - **Single-copy weights**: Read GPU-native weights directly from `host_pinned`; never repack duplicate weight copies in host RAM.
   - **Never call** `malloc`/`calloc`/`realloc`/`free`/`posix_memalign`/`operator new`/`pthread_create`/OpenMP inside hot kernels (flagged by `kaze-kit profile static-audit --cpu-so <path.so> --cpu-isa <isa>`).
4. **Compilation, Lint & Lock Hygiene**:
   - Compile with `-O3 -shared -fPIC -Wall -Wextra -Werror` plus exact target ISA flags from `kernels.toml` (`[cpu_flags.isa]`).
   - Guard SIMD intrinsics (`#if defined(__AVX512F__) || defined(__AVX2__) || defined(__ARM_NEON)`), pass `scripts/check.py --mode dev --strict-lint`, and verify `.so` with zero GPU lease:
     ```bash
     kaze-kit profile static-audit --cpu-so artifacts/kernels/<target>/<kernel>.so --cpu-isa <isa>
     ```
   - For the baseline build, `--cpu-isa scalar` checks the ABI export, disassembly and forbidden symbols without requiring a vector opcode. Pass `--forbid-isa` for any additional instruction restrictions.
   - Functional `--cpu-only` unit tests run lock-free (`CpuAbiRunner` in `tests/unit/harness.py`); timed CPU GEMM/bandwidth microbenchmarks MUST hold `kaze-kit lock --gpu 0 --host-bench`.
