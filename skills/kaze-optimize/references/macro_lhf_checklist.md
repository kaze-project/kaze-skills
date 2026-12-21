# Phase 1 Macro Low-Hanging Fruits Checklist (`kaze-core` & `kaze-edge`)

Execute this checklist **before** tuning micro-kernels. A manifest sitting on a
BF16 KV/VRAM/NVMe cliff can look `CLOSED` on per-op SOL while hiding **2x–5x**
system-level wins. Every Macro change runs **single-lane** and is gated by
18-second **G2 `logits_first`** against `.kaze/anchor/` + G3/G4 ABBA.

## 1. Memory Residency & Storage Cliffs
- **Cold lookup tables (`kaze-edge`)**: Never leave large scattered lookup tables
  on random-4K NVMe when host RAM has headroom. Promote to `host_pinned`
  (`FileMmapReadOnly`) + `overflow_arena` (or pack 4096B-aligned `.kew` via
  `scripts/pack.py --only-tier nvme_direct` to cut host RSS and satisfy `O_DIRECT`).
- **VRAM Residency & Static Trimming (`kaze-edge`)**: Measure `gap_vram = total_offloaded_weights - expert_cache_max`.
  Every MiB shaved from static VRAM expands elastic `vram_vmm` without evicting
  experts. Keep default `preserve_expert_cache = false` during Phase 1/2
  (defer dynamic eviction and multi-stream overlap tuning to `kaze-explore/topology`).
- **UMA 2 MiB Page Hygiene (`kaze-core` / UMA)**: Check `kaze-kit doctor` 2 MiB
  contiguous memory warning before long-context sweeps.

## 2. Standard Near-Lossless 8-Bit Hygiene (Gated by Golden Anchor!)
- **Main KV Cache (`kaze-core` & `kaze-edge`)**: Never leave `bf16` KV in
  production unless 8-bit fails frozen KL. Prefer per-group `q8_0` (7-bit
  mantissa) or per-head `fp8e4m3` (greatly shrinks long-context KV and clears
  VRAM / 2 MiB TLB cliffs). Keep recurrent/SSM/linear-attention states strictly
  in **`f32`**.
- **Sparse-Attention Indexer Cache (100% VRAM Redline)**: Quantize to `fp8e4m3`
  so the full-context index table fits 100% inside VRAM (zero PCIe/DRAM scan).
- **Target-Lossless Speculative Draft Quantization**: Quantize draft weights via
  load-time `derive` to `fp8e4m3` or `q8_0` (`0.0` target KL drift because target
  verification guarantees exact distribution!). Slice draft vocab heads directly
  from target `lm_head` for 0 B extra static VRAM.
- **Dense Weight `derive` (When VRAM- or Bandwidth-Cliffed)**: Incrementally test
  sensitivity-ordered `q8_0_b128` (with `bf16`/`f16` block scales) on dense /
  shared / residual / `lm_head` projections. Leave RMSNorm, QK-norm, and MoE
  routers in `bf16`/`f32`. Fast-fail any unstable format in 18s via `logits_first`
  and verify L2 accuracy parity.

## 3. Macro Audit Sign-Off & MECE Boundary
- Keep Phase 1 focused on memory residency, static VRAM cliffs, and near-lossless
  8-bit quantization. Defer multi-stream concurrency (`Call.lane`/`Call.after`,
  `memop _v2` overlap) and dynamic VMM eviction (`--preserve-expert-cache`) to
  **`kaze-explore` Track 4 (`topology`)** so Phase 2 serial per-op Roofline
  attributions stay clean and unconfounded.
- Submit Macro candidates via `kaze-kit campaign submit --lane <name> --sha <sha> --summary "<why>" --logits-first --skip-span`
  when topology or dtype changed, and record completion via:
  `kaze-kit campaign macro-audit --summary "<completed macro levers>"`.
