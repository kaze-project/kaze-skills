# Unified NCU 2026.x Capture, Per-Line Stalls & Signal -> Fix Playbook

> Unified NCU capture, A/B comparison, and per-line source stall workflow
> integrated directly into `kaze-kit profile`.

## 1. Safe NCU Capture Rules (Zero Friction)

- **Always wrap with `kaze-kit lock --gpu 0 --`** and capture ONLY the target
  kernel regex (`-k regex:<name> -c 3 --launch-skip 1`) to avoid 20-minute full-model captures.
- **Never wrap `uv run` inside `ncu`**; invoke `.venv/bin/python` or `<bin>` directly.
- **Clock hygiene**: Pass `--clock-control none` when comparing against unlocked
  wall-clock ABBA, or `--clock-control base` when isolating pure microarchitectural diffs.
- **Export machine-readable CSV/JSON** for `kaze-kit profile ncu-compare`:
  ```bash
  kaze-kit lock --gpu 0 -- ncu --csv --log-file .kaze/roofline/profiles/cand.csv \
    --metrics gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_wait_per_warp_active.pct,smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct,l1tex__t_sector_hit_rate.pct,lts__t_sector_hit_rate.pct \
    -k regex:<kernel_regex> -c 2 --launch-skip 1 <cmd>
  ```
  *(On integrated UMA SoCs where `dram__throughput` is unavailable, `kaze-kit profile ncu-compare` automatically falls back to `gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`.)*
- For **per-line source stall hotspots**, compile with `-lineinfo` (default in
  `kernels.toml`), capture `--set full --import-source yes -o cand.ncu-rep`,
  export source counters (`ncu -i cand.ncu-rep --page source --csv > cand_source.csv`),
  and extract the top culprit source lines deterministically with:
  ```bash
  kaze-kit profile ncu-stalls --source-export cand_source.csv --top 10
  ```

## 2. Signal -> Root Cause -> Concrete Fix Table

| Dominant NCU Signal | Physical Root Cause | First-Principles Fix |
| --- | --- | --- |
| `stall_long_scoreboard` (> 35%) + low DRAM %SOL | Uncoalesced global loads, narrow `< 128b` loads, or insufficient memory-level parallelism (MLP) | Vectorize to `uint4` (`128b`), align strides, prefetch next K-tile (`cp.async` / TMA), increase active warps or unroll loads |
| `stall_long_scoreboard` + high DRAM %SOL (`>= 90%`) | True memory-bandwidth saturation (`CLOSED`) | Stop micro-tuning; fuse adjacent glue ops or move to `kaze-explore` (`compression` / `speculation`) |
| `stall_short_scoreboard` / `stall_wait` (> 25%) | Back-to-back dependent ALU/MMA/SFU instructions or bank conflicts on SMEM | Interleave independent K-fragments / accumulators, swizzle SMEM layout (`xor` swizzle), replace slow `expf`/div with `__fmaf_rn` / rcp where KL-safe |
| `stall_mio_throttle` (> 20%) | Saturated SMEM / SFU / constant-cache / `LDGSTS` issue queue | Widen SMEM loads (`ldmatrix` / `128b`), reduce redundant SMEM reads, hoist invariant loads to registers |
| `stall_barrier` (> 20%) | Load imbalance across warps inside CTA or excessive `__syncthreads()` | Balance work per warp, use warp-level `__shfl_xor_sync` before single cross-warp sync, overlap producer/consumer warps |
| `SASS_LOCAL_SPILL` (`stack > 0` / `LDL`/`STL`) | Runtime-indexed thread-local arrays or over-tight `__launch_bounds__` | Replace dynamic local arrays with `__shared__` or statically unrolled registers; move LUTs to `__constant__`; relax `launch_bounds` |
| Low achieved occupancy (`< 25%`) + low SM & DRAM %SOL | Excessive registers/thread or giant SMEM/CTA limiting blocks/SM | Trim live register range, shrink SMEM double-buffer footprint, split-K / grid-stride across SMs |
| High L2 sectors vs theoretical bytes (`> 1.3x`) | Cache-line thrashing or redundant global reads across CTAs | Tile in L2-friendly swizzle order, fuse epilogue ops to eliminate intermediate VRAM write+read |
