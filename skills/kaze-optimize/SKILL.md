---
name: kaze-optimize
description: >-
  Hit the hardware Roofline via monotonic `ff-only` improvements on `main` across
  `kaze-core` and `kaze-edge`. Executes Phase 1 Macro LHF (memory tiering, 8-bit
  KV, FP8 indexer, target-lossless draft quant, `q8_0` dense `derive` gated by
  18s `logits_first`) followed by Phase 2 Micro Kernels (Solo-First + async
  background `land` -> bounded `2 GPU + 1 CPU` when `T_land <= 4m`), durable
  `.kaze/optimize/runs/<id>/` ledgers, and outer Ralph Epoch handoff.
---

# kaze-optimize

Drive a verified Kaze model package monotonically (`ff-only` on `main`) to its
modal hardware ceilings under strict anti-Goodhart verification and bounded
context-window epochs.

> **Core Discipline**:
> - Never edit or overwrite `.kaze/anchor/` (the immutable golden baseline).
> - Never use multiline `python -c` with nested quotes; use `python3 - <<'PY'`.
> - Log raw findings to `.kaze/optimize/current/pitfalls_inbox.md`; every rejected
>   hypothesis is recorded deterministically in `attempts.jsonl` so future Epochs
>   never repeat dead ends.

## Step 0: Doctor & State Check (Start vs. Resume)

Always run FIRST on every invocation or Ralph Epoch:

```bash
kaze-kit doctor --gpu 0
kaze-kit campaign status
```

- **Production-Weighted Workload Refresh (before `campaign init`)**: If real
  serving traces exist (`<bin> serve --trace --trace-dir <dir>`), compile
  production-weighted `workloads/serve.toml` via `<bin> workload --manifest <m> --trace <dir> --out workloads/serve.toml --json`
  (verify `fidelity_pct`), commit on `main`, and keep `workloads/guard.toml` locked.
  Without traces, start from the Bringup synthetic `workloads/{serve,guard}.toml`.
  For edge speculation read [the replay protocol](references/speculative-benchmarks.md).
  Use `forced` for controlled system tuning and `natural` with `--spec-objective algorithm`
  for algorithm changes. Keep positive-weight long-context and batch guards pinned.
- If no active run exists -> run `kaze-kit campaign init --gpu 0 --hours <H> --weights <w>`
  (creates `.kaze/optimize/runs/<run-id>/` + `current` pointer; never clobbers prior runs).
- Campaign weight paths resolve from the primary package directory. Keep the ordered GPU
  list stable across lanes. When `wal_pending_recovery` appears, run `campaign status`
  and check the bundle pointer and verified revision before submitting another change.
- If an active run exists -> read `.kaze/optimize/current/handoff.md` and
  `attempts.jsonl` (Dead-Ends Ledger), inspect any `wip/*.patch`, and follow `next_action`.

## Phase 1: Macro Low-Hanging Fruits (Mandatory Before Micro Tuning)

Walk [references/macro_lhf_checklist.md](./references/macro_lhf_checklist.md) on
BOTH `kaze-core` and `kaze-edge` before tuning micro-kernels:

1. **Memory & Residency Cliffs**: RAM-first cold tables (`FileMmapReadOnly` +
   `overflow_arena`), 4096B `.kew` packing, static VRAM trimming to expand
   `vram_vmm`, and UMA 2 MiB hugepage clearance (defer multi-stream overlap and
   dynamic `--preserve-expert-cache` eviction policies to `kaze-explore/topology`).
2. **Standard Near-Lossless 8-bit Hygiene**: `q8_0` / `fp8` KV cache, `fp8` sparse
   indexer (100% VRAM redline), target-lossless `fp8`/`q8_0` draft `derive` +
   sliced draft head, and (when VRAM-cliffed) sensitivity-ordered `q8_0_b128`
   (`bf16` scale) dense `derive`.
3. Every Macro candidate is **strictly single-lane**, submitted with
   `--logits-first` (and `--skip-span` when topology/dtype changed), and gated by
   18s G2 `logits_first` against `.kaze/anchor/` + G3/G4 ABBA.
4. Once Macro LHF is complete, record it:
   ```bash
   kaze-kit campaign macro-audit --summary "<completed macro levers>"
   ```

## Phase 2: Roofline-Driven Micro Optimization (Dynamic Concurrency)

Consult `kaze-roofline` and [references/dispatch_and_concurrency.md](./references/dispatch_and_concurrency.md):

1. **Dynamic Concurrency Law** (enforced by `kaze-kit campaign prepare-lane`):
   - **Single GPU (`G = 1`), `#1 op >= 30%` OR `T_land > 4m`**: Strict **Solo-First (1 GPU)**
     (and `#1 op > 50%` also flags `SOLO_FIRST_DOMINANT_OP` in `kaze-kit roofline`).
     Hide GPU idle time via **Async Background Land (`kaze-kit campaign land --bg`)**:
     while Commit $k$ runs G3–G4 in scratch `land_tmp/`, read NCU reports and draft
     Hypothesis $k+1$ read-only; apply edits once `land` finishes.
   - **Single GPU (`G = 1`), orthogonal Micro ops (`< 30%` each) AND `T_land <= 4m`**:
     Up to **`2` GPU lanes + `1` pure-CPU lane** (`prepare-lane --own <f1> --own <f2>`
     enforces disjoint `kernels/*` + modular `scripts/gen/ops_*.py`; workers use
     `kaze-kit lock --peek` and never run redundant full `e2e-logits`).
   - **Multi-GPU (`G >= 2`)**: Scale linearly up to `G` lanes (each pinned to a GPU).
2. **Lane Lifecycle & Fail-Fast Landing**:
   ```bash
   kaze-kit campaign prepare-lane --lane <name> --own <f1> --own <f2>
   # After committing inside the lane clone (add --logits-first --skip-span for Macro):
   kaze-kit campaign submit --lane <name> --sha <sha> --summary "<why>"
   kaze-kit campaign land
   kaze-kit campaign sync-lane --lane <name>
   kaze-kit campaign record-attempt --op <op> --hypothesis "<h>" --outcome rejected --reason "<r>"
   kaze-kit campaign close-lane --lane <name>
   ```
   Use `kaze-kit campaign land --bg` for async background landing and
   `kaze-kit campaign retire --lane <name>` to retire a saturated lane.
   `land` enforces Trusted-Main isolation (`workloads/`, `scripts/{check,_common,build,gen}.py`,
   `tests/`, `.kaze/anchor/` SHA-256 verification) + `static-audit` through
   **G0 -> G2 -> G3 -> G4**. Run **G5** (`kaze-kit gate g5`) every 3–5 landings
   and on every Macro or `gen/` structural change.

## Session-Epoch Lifecycle & Outer Ralph Loop

Follow [references/ralph_epoch_guide.md](./references/ralph_epoch_guide.md):
- Keep each Epoch bounded: **1–3 lands, `<= 1,500` steps, `<= 3–4` compactions**,
  or stop at a phase boundary / before `> 10m` full eval / overnight.
- Close all native subagents inside the Epoch, then run (landed count is computed
  automatically from `epoch_start_landed_count`):
  ```bash
  kaze-kit campaign handoff --next-plan "<concise next step>"
  ```
- Outer Ralph Loop checks `should_continue_ralph` (auto-halts on convergence,
  2 consecutive empty epochs circuit breaker, `budget_hours`, or `paused_quota`;
  after quota recovers, run `kaze-kit campaign resume`).

## Phase 3: Convergence, Final Sign-Off & Deliverables

Stop `kaze-optimize` and pivot to **`kaze-explore`** when `kaze-roofline` reports
`sum(recoverable_e2e_pct) < 5.0%` OR 3 consecutive NCU-guided attempts gain `< 0.5%`:

1. Mark the run converged (`kaze-kit campaign stop --converged`), update release
   pins (`scripts/build.py --lock`), and run `scripts/check.py --mode release`.
2. Pass full **G5** (`kaze-kit gate g5`: L1 invariants I1–I5 + full golden anchor,
   plus L0 + sanitizers) and **G6** (fresh full L2 `run_eval.py` + L3 live `<bin> serve`).
3. Commit compact receipts to `results/optimized/{bench.json,eval.json,serve_smoke.json,roofline.json,roofline.md,summary.md}`
   and update `README.md`.
4. Emit `.kaze/optimize/current/{report.md,pitfalls.md,trace.md,trace.json}`
   (`kaze-kit trace --mode optimize --transcript <jsonl> --events .kaze/optimize/current/events.jsonl --out-dir .kaze/optimize/current`,
   optionally `--web-export`) and verify:
   ```bash
   kaze-kit trace --mode optimize --check-deliverables .kaze/optimize/current
   ```

## References

- [references/macro_lhf_checklist.md](./references/macro_lhf_checklist.md)
- [references/dispatch_and_concurrency.md](./references/dispatch_and_concurrency.md)
- [references/ralph_epoch_guide.md](./references/ralph_epoch_guide.md)
