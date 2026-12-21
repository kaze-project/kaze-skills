# Explore Stage 2: Multi-Track Integration (`integrate/<combo>`)

Run Stage 2 once two or more parallel `explore/<topic>` branches have independently
passed verification against shared baseline `main` (`M0`). All individual
`explore/<topic>` branches remain preserved alongside the combined `integrate/<combo>` branch.

> **Branch Naming Rule**: Always create **`integrate/<combo>`** (e.g.,
> `integrate/compression-speculation`), NEVER ad-hoc `feat/*` branch names.
> Workspace lives at `.kaze/integrate/<combo>/` (worktree at `worktree/`);
> committed receipts live at `results/integrate/<combo>/`.

## Step 1: Dependency-Ordered Clean Replay

1. Branch `integrate/<combo>` from shared baseline `M0` inside
   `.kaze/integrate/<combo>/worktree/` (leaving primary repo clean on `main`).
2. Replay verified atomic commits in physical dependency order:
   1. **Storage / Compression** (`explore/compression`)
   2. **Speculation / Control Flow** (`explore/speculation`)
   3. **Sparsity** (`explore/sparsity`)
   4. **Execution Topology / Multi-Stream Overlap** (`explore/topology`)
3. Verify `--<feature> none` rollback switches compose cleanly and reproduce `M0`.

## Step 2: Cross-Feature Coupling Audit (Why Integration != `git merge`)

Explicitly measure physical and mathematical interactions that neither single
track could observe alone:
- **Compression <-> Speculation**: Does quantized target drift degrade draft
  `mean_accept_len` across `T = 0` and `T > 0`?
- **Compression <-> Topology (`lanes`)**: Does shrinking dense GEMMs relieve
  memory-bus contention and amplify (or invert) multi-stream overlap gains?
- **Sparsity <-> Speculation**: Does adaptive expert pruning interact safely
  with dynamic tree sibling expert sharing?

## Step 3: 4-Way Ablation & Combined G0–G6 Sign-Off

1. Run full G0 (`kaze-kit gate g0`), G1 (`kaze-kit gate g1` plus separate
   `compute-sanitizer --tool memcheck`, `--tool synccheck`, `--tool racecheck`),
   G5 (built-in L1 `I1–I5` + full golden `.kaze/anchor/` for BOTH rollback-off
   and integrated default), G4 (`serve` + `guard` ABBA vs `M0`), and G6 (L2
   accuracy + real `mean_accept_len` + long-context retrieval + live `serve`).
2. Emit a 4-way ablation table (`M0` vs `A` vs `B` vs `A+B`) proving genuine
   compounding (`1 + 1 >= 2`, or quantifying exact trade-offs).
3. Commit compact receipts under `results/integrate/<combo>/{ablation.json, bench.json, eval.json, report.md}`,
   emit `.kaze/integrate/<combo>/{report.md, pitfalls.md, trace.{md,json}}`, run
   `kaze-kit trace --mode integrate --check-deliverables .kaze/integrate/<combo>`,
   and present `integrate/<combo>` for human PR promotion to `main`.
