# `op_specs.json` & `--measured` Schema Reference

`kaze-kit roofline` combines calibrated hardware ceilings (`.kaze/hw_profile.json`
and/or `.kaze/machine.toml`), analytical op budgets (`op_specs.json`), and measured
per-op timings (`--measured`).

## 1. `op_specs.json` Format

`ops` may be either a list of op objects (emitted by `scripts/emit_op_specs.py`)
or a dict mapping `op_name -> spec`:

```json
{
  "schema_version": 1,
  "runtime": "kaze-core",
  "ops": [
    {
      "name": "moe_ffn",
      "modality": "small_m_tc",
      "dtype": "bf16",
      "gemm_m": 32,
      "vram_read_bytes": 41943040,
      "vram_write_bytes": 1048576,
      "flops": 2684354560
    },
    {
      "name": "sparse_attn",
      "modality": "constrained",
      "access_pattern": "random_gather",
      "vram_read_bytes": 16777216
    },
    {
      "name": "rms_norm",
      "modality": "fuse_only",
      "is_fusable_glue": true,
      "vram_read_bytes": 16384,
      "vram_write_bytes": 8192
    }
  ]
}
```

### Supported Fields

| Field | Aliases | Meaning |
| --- | --- | --- |
| `modality` | — | `streaming` (default), `small_m_tc`, `constrained`, or `fuse_only` |
| `engine` | — | Optional explicit engine hint (`cpu_dram`, `pcie`, `nvme`, `gpu_vram`, `gpu_compute`); keeps pure non-GPU ops from inheriting GPU launch overhead |
| `vram_read_bytes` | `vram_bytes_read`, `bytes_read` | Minimum algorithmic GPU VRAM read bytes per step/call |
| `vram_write_bytes` | `vram_bytes_write`, `bytes_write` | Minimum algorithmic GPU VRAM write bytes (kept separate for R/W interpolation) |
| `l2_resident` | — | Set `true` when working set fits L2 to price reads against calibrated `l2_read_gbps` |
| `flops` | — | Algorithmic GPU FLOPs (`2 * M * N * K` for GEMM) |
| `dtype` | — | Lookup key in `hw_profile.json` `gemm_sol_tflops` (`bf16`, `fp16`, `int8`, `fp8`, `nvfp4`) |
| `gemm_m` | `mma_m` | Effective Tensor Core `M` dimension for small-`M` `gemm_sol_tflops` interpolation |
| `calibrated_tflops` | — | Optional explicit TFLOPS override for custom quantized GEMM shapes |
| `access_pattern` | — | Set `"random_gather"` under `constrained` to price against `gather_vram_effective_gbps` |
| `max_parallelism` | — | Active CTA/head parallelism `< sm_count` for occupancy-capped scaling |
| `pcie_bytes` | — | Host-to-device DMA/UVA bytes (`kaze-edge`); priced as `2x` unified bus copy on UMA unless `uma_fold: true` |
| `uma_fold` | — | Set `true` for zero-copy UMA-folded arenas (`kaze-edge` on `integrated: true` SoCs) so `pcie_bytes` is skipped |
| `cpu_dram_bytes` | — | Host DRAM bytes streamed by `cpu_cabi` workers (`kaze-edge`; uses `dram_gpu_local_gbps` unless `numa: "numa_tp"`) |
| `numa` | — | Optional NUMA placement mode (`"gpu_local"` default vs `"numa_tp"` for all-NUMA DRAM ceiling) |
| `nvme_bytes` | — | NVMe `O_DIRECT` bytes read (`nvme_access: "sequential" | "random_4k"`) |
| `nvme_write_bytes` | — | Optional NVMe `O_DIRECT` bytes written (priced against `nvme.seq_write_gbps`) |
| `kernel_symbols` | `kernel` | Optional list of CUDA/CPU kernel symbol names mapped to this op when piping `profile nsys` `top_kernels` directly |
| `is_fusable_glue` | — | Marks standalone glue ops (`FUSE-ONLY`; reported under `fusable_glue_share_pct`) |
| `graph` | — | `true` (default, uses `graph_node_overhead_us`) or `false` (eager launch, uses `launch_overhead_us`) |
| `num_launches` | — | Integer multiplier (`>= 1`, default `1`) when one spec aggregates multiple per-layer launches |
| `launch_overhead_ms` | — | Optional per-launch floor override (multiplied by `num_launches`) |

## 2. `--measured` Input Format

Use a flat map of operator names to milliseconds or the complete output of `kaze-kit profile nsys`.
The `ops` map contains all measured kernel durations per step. `top_kernels` is a display ranking.
Legacy rankings require a matching total duration. Regenerate a truncated export before scoring.
The following valid export displays one of two measured kernels.

```json
{
  "step_wall_ms": 12.40,
  "gpu_kernel_ms": 10.90,
  "kernel_count": 2,
  "ops": {"projection": 7.80, "attention": 3.10},
  "top_kernels": [{"kernel": "projection", "per_step_ms": 7.80}]
}
```

Missing active bandwidth, launch overhead or a compatible compute ceiling produces
`NEEDS_CALIBRATION`. Treat a null floor, efficiency or recoverable time as unknown.
