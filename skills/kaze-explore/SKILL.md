---
name: kaze-explore
description: >-
  Move the Roofline via isolated-branch algorithmic exploration (`explore/<topic>`)
  and multi-track integration (`integrate/<combo>`) once `kaze-optimize` reaches
  modal hardware ceilings. Covers the 4 complete physical levers (`compression`,
  `speculation`, `sparsity`, `topology`), enforces Phase 1 offline falsification
  before engineering, preserves the immutable golden anchor, and audits cross-feature
  coupling (`1 + 1 >= 2`) before human-approved promotion to `main`.
---

# kaze-explore

Break past physical hardware ceilings by changing the governing inference equation
itself—strictly off `main`, falsified cheaply before full-stack builds, and
verified on multi-dimensional Pareto frontiers.

> **Branch & Anchor Iron Laws**:
> - **NEVER touch `main` directly.** Single-track work lives strictly on
>   `explore/<topic>` mounted at `.kaze/explore/<topic>/worktree/`; multi-track
>   integration lives strictly on `integrate/<combo>` at `.kaze/integrate/<combo>/worktree/`.
> - **Immutable Golden Anchor**: Always evaluate KL / regret against the original
>   uncompressed `.kaze/anchor/` recorded at Bringup—never overwrite it.
> - **Reversible Feature Flag**: Every track must ship a `--<feature> none|off`
>   flag producing output identical to baseline `main` (`M0`).

## Governing Equation & Complete 4-Track Basis

$$
\text{TPS} = \frac{B \cdot \text{AL}}{\max\left(\dfrac{\text{Bytes}_{\text{weight}} + \text{Bytes}_{\text{KV}} + \text{Bytes}_{\text{state}}}{B_{\text{mem}}},\;\dfrac{\text{Active FLOPs}}{F_{\text{comp}}},\;T_{\text{comm}} + T_{\text{sync}} - T_{\text{overlap}}\right)}
$$

Load ONLY the track playbook(s) relevant to the campaign:
1. **`compression`** ([tracks/compression.md](./tracks/compression.md)) — Lever 1
   (Bits/element $\downarrow$): residual-topology mixed precision (`FP6`/`INT4`),
   asymmetric KV/state compression (`k8v4`, sink protection).
2. **`speculation`** ([tracks/speculation.md](./tracks/speculation.md)) — Lever 2
   (Tokens/step $\uparrow$): fixed-budget dynamic trees, causal adaptive cutoff
   `d_active_k`, Top-16 residual rejection sampling, draft-free self-speculation.
3. **`sparsity`** ([tracks/sparsity.md](./tracks/sparsity.md)) — Lever 3 (Active
   elements $\downarrow$): MoE adaptive Top-K expert pruning, dynamic long-context
   KV page sparsity, vocab tail pruning.
4. **`topology`** ([tracks/topology.md](./tracks/topology.md)) — Lever 4 (Overlap
   & reuse $\uparrow$): single-graph multi-stream overlap (`Call.lane/after`),
   multi-GPU TP/EP/PP communication hiding, periodic recurrent prefix checkpoints.
5. **Stage 2 · `integrate`** ([tracks/integrate.md](./tracks/integrate.md)) — Combine
   2+ verified `explore/<topic>` branches onto `integrate/<combo>` while keeping
   all individual track branches preserved.

---

## Stage 1: Parallel Track Exploration (`explore/<topic>`)

### Phase 0: Ceiling Proof & Isolation Setup

1. Run `kaze-kit doctor --gpu 0` and confirm `kaze-roofline` shows modal ceiling
   saturation on baseline `main` (`M0`).
2. Create isolated branch `explore/<topic>` from `M0` via:
   ```bash
   kaze-kit explore init --topic <topic> --master-baseline-kl <kl>
   ```
   (mounts `.kaze/explore/<topic>/worktree/`, locks `M0` SHA, golden anchor path,
   and `master_baseline_kl` in `state.json` without touching `main`).

### Phase 1: Cheap Scientific Falsification (Prune ~70% `NO-GO` First)

Never write full production manifests before proving the math on real checkpoint data:
- Run offline probes/simulations (e.g., bit-exact `mode=0`-verified fake-quant
  sensitivity sweep, real-routing speculative tree simulator, expert router weight
  tail distribution audit) and cold-DRAM microbenchmarks of core primitives.
- Log every rejected hypothesis deterministically to `.kaze/explore/<topic>/attempts.jsonl`:
  ```bash
  kaze-kit explore record-attempt --topic <topic> --hypothesis "<h>" --outcome no-go --reason "<r>"
  ```
- **Phase 1 -> Phase 2 Gate**: Advance ONLY hypotheses showing clear positive net
  TPS / memory win on real telemetry.

### Phase 2: Candidate Matrix & Pareto Verification

1. Implement 2–3 Pareto points (conservative / balanced / aggressive) behind a
   clean reversible CLI/profile switch.
2. Gate each candidate through the unified Fail-Fast funnel via `kaze-kit gate`
   (worktree invocations resolve `.kaze/anchor/` and `.venv/` from the main repo):
   - `kaze-kit gate g0` (static `verify` + ABI) -> `kaze-kit gate g1` (L0 + $\chi^2$;
     also run `compute-sanitizer --tool memcheck`, `--tool synccheck`, `--tool racecheck`
     on new CUDA kernels)
   - `kaze-kit gate g2` (`test span` + fast `logits` relative to `master_baseline_kl`)
   - `kaze-kit gate g4` (`bench --compare` on `serve` + `guard`)
   - `kaze-kit gate g5` (full L1 + full golden anchor) -> G6 (L2 accuracy + long-context retrieval).
3. Commit compact receipts on `explore/<topic>` under
   `results/explore/<topic>/{pareto.json, bench.json, eval.json, report.md}`,
   emit `.kaze/explore/<topic>/{pareto.md, report.md, pitfalls.md, trace.{md,json}}`,
   and verify deliverables:
   ```bash
   kaze-kit trace --mode explore --check-deliverables .kaze/explore/<topic>
   ```

---

## Stage 2: Multi-Track Integration (`integrate/<combo>`)

Follow [tracks/integrate.md](./tracks/integrate.md):
1. Create `integrate/<combo>` from shared base `M0` via:
   ```bash
   kaze-kit explore integrate-init --combo <combo> --master-baseline-kl <kl>
   ```
   (mounts `.kaze/integrate/<combo>/worktree/`; never use ad-hoc `feat/*` names).
2. Replay verified atomic commits in physical dependency order:
   **storage/compression -> speculation/control-flow -> sparsity -> topology/lanes**.
3. **Cross-Feature Coupling Audit & 4-Way Ablation** (`M0` vs `A` vs `B` vs `A+B`):
   compute edge `mean_accept_len` as total `spec_accepted_tokens` divided by total
   `spec_decode_steps`. With missing counts, collect fresh samples before judging acceptance.
   Verify compression preserves `mean_accept_len`, check multi-stream overlap under
   reduced GEMM traffic, confirm `1 + 1 >= 2` compounding, and verify rollback
   flags restore exact `M0` behavior.
4. Pass full combined G0–G6 gates, commit `results/integrate/<combo>/{ablation.json, bench.json, eval.json, report.md}`,
   verify deliverables with `kaze-kit trace --mode integrate --check-deliverables .kaze/integrate/<combo>`,
   and hand `integrate/<combo>` to the user for PR promotion into `main`.

> After human promotion (`main @ M1`), if new kernels or formats open `>= 5%`
> recoverable SOL headroom, pivot back into **`kaze-optimize`** (Roofline Spiral).
