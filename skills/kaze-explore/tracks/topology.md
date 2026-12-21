# Explore Track 4: Execution Topology & Structural Reuse (`explore/topology`)

**Physical Lever 4**: Turn serialized $\max(A, B)$ bottlenecks into parallel
overlap, cut inter-device communication $T_{\text{comm}}$, and raise cross-turn
prefix/state reuse $h_{\text{prefix}} \uparrow$.

## High-ROI Topology Directions

1. **Single-Graph Multi-Stream Concurrency**:
   - On `kaze-core`: overlap data-independent branches inside one CUDA Graph via
     `Call.lane` and `Call.after` (e.g., Shared Expert vs Routed MoE, Attention vs
     auxiliary projections, AllReduce vs independent compute).
   - On `kaze-edge`: overlap PCIe DMA, CPU `cpu_cabi` SIMD, NVMe `O_DIRECT`
     prefetch, and GPU streams via lock-free `host_mapped` `memop` `_v2` doorbells.
   - Always verify real overlap gain via `nsys` (`kaze-kit profile nsys`) AND ABBA
     (multi-stream overlap can regress if both branches saturate the exact same bus).
2. **Multi-GPU Parallelism Topology Search (`kaze-core` / Multi-GPU `kaze-edge`)**:
   - Evaluate `TP` vs `EP` vs `DP-Attention + EP-MoE` vs `PP` to minimize
     $T_{\text{comm}}$ + load-imbalance bubbles for the target batch/context regime.
3. **State & Prefix Reuse Policies**:
   - Tune periodic recurrent prefix checkpoints (`--recurrent-checkpoint-interval`
     on KDA/GDN/Mamba/SSM models) for multi-turn / few-shot TTFT without blowing
     state slot VRAM.
   - Tune VMM eviction / `--preserve-expert-cache` transition thresholds across
     short vs ultra-long contexts on `kaze-edge`.

## Phase 1 -> Phase 2 Workflow

1. Capture baseline `nsys` timeline and communication/prefix-hit breakdown to
   quantify exact theoretical overlap ceiling before restructuring `scripts/gen/`.
2. Ship behind a reversible switch (e.g., `--enable-lanes` / `--topology default`)
   so A/B coupling ablation is one flag flip away.
3. Verify zero race conditions (`synccheck`/`racecheck` + `kaze-core verify`
   static lane hazard checks), G3/G4 ABBA across BOTH `serve` and `guard`, and
   L3 live `serve` multi-turn TTFT + concurrency stability.
