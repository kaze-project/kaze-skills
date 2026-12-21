# Practical Hardware Ceiling Sanity Checks

Datasheet peaks routinely overstate sustained throughput by 15%–45%. Always
trust `.kaze/hw_profile.json` (measured by `kaze-kit calibrate` via `bw_bench.cu`,
`gemm_bench.cu`, and `microarch_bench.cu`) paired with `.kaze/machine.toml` on
`kaze-edge` (`kaze-edge calibrate`), and sanity-check:

1. **GPU VRAM / UMA Memory**:
   - Discrete GDDR6X/GDDR7/HBM cold-L2 streaming read: ~80%–92% of pin spec; pure writes are 15%–35% lower.
   - Unified-memory LPDDR5X SoCs: ~75%–88% of nominal BW; watch Linux `/proc/buddyinfo` 2 MiB contiguous blocks on large KV pools (`> 40 GiB` degrades 3x–15x if fragmented into 4 KiB pages).
   - Random DRAM gather (e.g., scattered sparse-attention blocks) can drop to **5%–15%** of sequential BW — always calibrate `random_gather_gbps`.
   - Large L2 caches (24–96 MiB) can make small decode kernels appear `> 100%` of cold-VRAM floor; mark `l2_resident: true` only after NCU confirms high L2 hit rate.
2. **Small-`M` Tensor Cores & SKU Throttling**:
   - Consumer GPUs often run FP8/FP16-with-FP32-acc at `0.5x` of datacenter SKUs, and small routed MoE `M = 16..64` achieves only a fraction of large-`M` peak. Calibrate exact `M`-sweeps on the target host.
3. **PCIe & Host DRAM Contention (`kaze-edge`)**:
   - Pinned DMA H2D practical ceiling: ~80%–85% of wire rate (`Gen4 x16` ~24–27 GB/s; `Gen5 x16` ~50–56 GB/s). `< 50%` indicates pageable bounce copy, cross-NUMA hop, or degraded link width.
   - Dual-channel DDR5 practical streaming read: ~55–85 GB/s; 8–12 channel server DDR5: ~220–420 GB/s. Under concurrent PCIe + CPU offload, `B_PCIe_ov + B_CPU_ov <= B_DRAM_total`.
4. **NVMe `O_DIRECT`**:
   - Sequential Gen4 x4: ~4.5–6.8 GB/s; Gen5 x4: ~9.5–13.5 GB/s.
   - Random 4 KiB reads drop to **0.4–1.0 GB/s** (100K–250K IOPS) — promote cold lookup tables to host RAM (`FileMmapReadOnly` + `overflow_arena`) whenever RAM headroom allows.
