# Explore Track 3: Sparsity (`explore/sparsity`)

**Physical Lever 3**: Reduce the number of active elements fetched or computed
at fixed bitwidth ($\text{Bytes}_{\text{active}} \downarrow$, $\text{FLOPs}_{\text{active}} \downarrow$)
by skipping near-zero contributors inside the single CUDA Graph.

## High-ROI Sparsity Directions

1. **Adaptive MoE Top-K Expert Pruning**:
   - In 128–512 expert MoEs, trailing routed experts (e.g. rank 7–8 of Top-8) often
     carry normalized router probabilities `< 0.02`.
   - Dynamically masking near-zero experts (cumulative mass threshold or relative
     ratio cutoff inside the router kernel) cuts unique MoE DRAM bytes by 15%–30%
     with zero static-graph recapture when paired with dynamic active-count indexing.
2. **Dynamic Long-Context KV Block/Page Sparsity**:
   - On non-sparse-attention models at 64K–1M contexts, page-level max/min key
     summaries enable Top-K KV block selection (preserving attention sinks + local
     window + top-scoring middle pages) to turn $O(L)$ KV reads into $O(K_{\text{pages}})$.
3. **Low-Entropy / Draft Vocabulary Tail Pruning**:
   - Dynamically restrict `lm_head` evaluation on draft steps or high-confidence
     tokens to frequency-ordered active vocabulary subsets.

## Phase 1: Offline Sensitivity & Distribution Falsification

1. Collect real router-weight CDFs, page-attention mass distributions, and tail
   vocab hit rates on multi-domain checkpoints (code, math, reasoning, long-context).
2. Run fake-mask probes against the original immutable `.kaze/anchor/` to plot
   exact `active_bytes_saved %` vs `Δmean_KL` and `max_regret`.
3. Immediately prune thresholds that fail `max_regret` or collapse long-context
   retrieval into `attempts.jsonl` as `NO-GO`.

## Phase 2: Dynamic In-Graph Kernels & Pareto Verification

1. Ship behind reversible `--sparsity none` rollback flag.
2. Verify zero memory/race hazards under variable active counts (`memcheck` +
   `synccheck`), G2 fast logits, G3/G4 `--screen-first` ABBA (`serve` + long-context
   `guard`), and L2 accuracy + long-context needle/retrieval benchmarks.
