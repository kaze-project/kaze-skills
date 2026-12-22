# Verified Hardware Architecture Cheat-Sheet (SM & CPU SIMD)

Check calibrated GPU SM (`.kaze/hw_profile.json` / `.kaze/machine.toml`) and
`[host].isa` BEFORE choosing PTX/SIMD idioms. Never emit instructions unsupported
by the target SM or CPU ISA.

## NVIDIA GPU SM Families

| SM Family | Supported MMA / Async Idioms | Strictly Forbidden | Practical Tuning Notes |
| --- | --- | --- | --- |
| **`sm_80` / `sm_86` / `sm_89`** (Ampere / Ada workstation) | `mma.sync.aligned.m16n8k16` (BF16/FP16), `m16n8k32` (INT8/FP8 on `sm_89`), `cp.async` (`LDGSTS`), `ldmatrix` | `WGMMA`, `UTMALDG`/`UTMASTG` (TMA), `UTCMMA`, `TCGEN05`, `TMEM`, `CLC`, multicast | No native FP4 TC on `sm_89` -> use fast register `W4A16` dequant (`PRMT` / bit-extract) into BF16 `mma.sync`. Watch `cuBLASLt` `M < 8` SIMT vs `M >= 8` HMMA switch. |
| **`sm_90a`** (Hopper datacenter) | `wgmma.mma_async` (warp-group 128T), TMA (`cp.async.bulk.tensor`), warp specialization, cluster multicast | `TCGEN05`, `UTCMMA`, `TMEM`, `CLC` | Use 1–2 producer warps (TMA) + 1–2 consumer warp-groups (`wgmma`); watch register reallocation (`setmaxnreg`). |
| **`sm_100a` / `sm_103a`** (Blackwell datacenter) | `tcgen05.mma` (UMMA, 1-CTA & 2-CTA), `TMEM`, TMA, `CLC` dynamic scheduling, native `NVFP4`/`MXFP4` block-scaled MMA | Non-aligned TMEM/cluster assumptions | Accumulate in `TMEM` via 1-CTA or 2-CTA `tcgen05.mma`, pair TMA multicast with `CLC` dynamic persistent tile scheduling, and verify TMEM/cluster alignment. |
| **`sm_120a` / `sm_121a`** (Blackwell workstation / UMA SoC) | Warp-level `mma.sync` incl. **block-scaled `NVFP4`/`MXFP4` (`mxf4`/`nvf4`)** (requires `-arch=sm_120a`/`sm_121a`), TMA, `ldmatrix`, PDL | **`tcgen05` / `UTCMMA` / `TMEM` / `CLC` / `wgmma` / multicast** | No TMEM! Max opt-in SMEM is 99 KiB/block (`cudaFuncAttributeMaxDynamicSharedMemorySize`). Use register-resident warp `mma.sync` with `m16n8k64` FP4 or `m16n8k16` BF16; on UMA SoCs (`sm_121a`), L2 collapses past ~24 MiB -> bound `max_chunk <= 4096` and keep 2 MiB THP clean. |

## Host CPU SIMD (`kaze-edge` `cpu_cabi`)

- **x86-64**: Match exact `[host].isa` (`avx2`, `avx_vnni`, `avx512`, `avx512_vnni`, `avx512_bf16`, `amx`). Never emit `vdpbf16ps` on `avx512_vnni`-only CPUs (`SIGILL`). Tile decode GEMV to L1/L2 cache lines (64B) with software prefetch and NUMA-local `ctx->parallel_for_numa`.
- **aarch64**: Match `neon` / `dotprod` / `bf16` / `i8mm` / `sve` / `sve2`; align buffers to 64B and use `ctx->thread_scratch`.
