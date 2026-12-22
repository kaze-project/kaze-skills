---
name: kaze-bringup
description: >-
  Light up a new model package (0 -> 1) on either `kaze-core` (schema v7) or
  `kaze-edge` (schema edge-1) from `kaze-core-template` or `kaze-edge-template`.
  Auto-detects the runtime from `model.toml`, enforces Zero-Vendor pure-source
  kernels, runs `block0` -> modular `scripts/gen/` -> L0 + built-in L1 (I1-I5)
  -> span-verified Icebreaker -> immutable golden anchor -> tiered L2/L3 sign-off,
  and emits committed `results/baseline/` receipts plus `.kaze/bringup/` audits.
---

# kaze-bringup

Bring a Kaze model package from template skeleton to a mathematically verified,
zero-JIT baseline on `main`, ready for `kaze-optimize` and `kaze-explore`.

> **Workspace & Hygiene Rules**:
> - Run inside the target model repository. Never commit `.kaze/`, `artifacts/`,
>   `build/`, or machine-local `kaze-*.toml`.
> - **Zero-Vendor**: Write pure self-contained `.cu` (and `.c` on `kaze-edge`)
>   kernels plus runtime `extern:` builtins. Never create `prebuilt/`,
>   `third_party/`, or `upstreams.json`.
> - **No multiline `python -c` quoting**: Always use `python3 - <<'PY'` heredocs.
> - Append raw bugs immediately to `.kaze/bringup/pitfalls_inbox.md`.

## Phase 0: Clean Start, Contract & Empirical Probes (< 10 min)

1. **Minimal User Inputs & Clean Git Start**:
   Expect only minimal facts from the user: **target weights path** (plus optional
   **draft weights path**), **runtime** (`kaze-core` or `kaze-edge`, already encoded
   in `model.toml` from the chosen template), and **offline L2 eval dataset path**
   (e.g., local GSM8K/MMLU), plus any optional deployment/topology constraints.
   Verify the template starts from a clean initial git commit (`git status` clean);
   derive everything else (geometry, math quirks, profile bounds, and workloads)
   autonomously from `config.json`, safetensors headers, and hardware calibration.
2. Run detection and pre-flight check FIRST:
   ```bash
   kaze-kit detect
   kaze-kit doctor --gpu 0
   ```
   Read **only** the runtime-specific references listed in `required_refs`:
   - `kaze-core`: [references/kaze_core_schema_v7.md](./references/kaze_core_schema_v7.md)
   - `kaze-edge`: [references/kaze_edge_schema_v1.md](./references/kaze_edge_schema_v1.md) and [references/cpu_cabi.md](./references/cpu_cabi.md)
3. **Zero-Archaeology Contract Rule**: Query `<bin> contract --json` (and read
   the runtime's single-page `docs/CONTRACT.md`) instead of scanning Rust source
   files or web-searching private repositories.
4. **Calibrate once**: Measure practical 4-modal GPU ceilings into `.kaze/hw_profile.json`
   (and on `kaze-edge`, host/PCIe/NVMe tiers into `.kaze/machine.toml`) under lock:
   ```bash
   kaze-kit lock --gpu 0 -- kaze-kit calibrate --gpu 0 --out .kaze/hw_profile.json
   # kaze-edge only (host/PCIe/NVMe/CPU-SIMD/VMM tiers):
   kaze-kit lock --gpu 0 -- kaze-edge calibrate --out .kaze/machine.toml --json
   ```
   For an NVMe tier, add `--nvme-dir <scratch_dir>` to edge calibration. Keep the same
   ordered `--gpu` selection across calibration, build, generation, verification and runtime.
5. **10-Second Empirical Probe Rule**: Inspect `config.json`, any bundled
   `modeling_*.py` / architecture reference, and every `*.safetensors` header via a
   heredoc script (exact tensor names, shapes, dtypes, 0- vs 1-indexed layers), then
   run 10-second empirical probes on real weights to lock any ambiguity (`1+w` vs
   `w` norms, RoPE variant, nibble/scale layout, MoE router math, speculative tap point).
6. Populate `model.toml`, `precision.toml`, and `kernels.toml` (build recipes only —
   zero SHA pins), choosing realistic `max_context`/`max_seqs`/`max_chunk` from
   calibrated memory budgets before freezing the golden anchor.

## Phase 1: `block0` Prototype & Pure-Source Kernels

1. Implement operators in `kernels/cuda/*.cu` (and `kernels/cpu/*.c` on
   `kaze-edge`), using `extern:` builtins first for dense GEMM / collectives.
2. Build and pass **L0** per operator (`tests/unit/` against FP32/FP64 NumPy +
   separate `compute-sanitizer --tool memcheck`, `--tool synccheck`, and
   `--tool racecheck` runs + `kaze-kit profile static-audit` with 0 local stack
   spills and 0 forbidden SASS/ISA).
3. Emit a single-block **`block0`** manifest first using modular `scripts/gen/`
   (on `kaze-edge`, `scripts/build.py` and `scripts/gen.py` auto-read
   `.kaze/machine.toml` when present, or accept `--machine <path>`):
   ```bash
   .venv/bin/python scripts/build.py
   .venv/bin/python scripts/gen.py --block0
   kaze-kit gate g0 --manifest artifacts/manifests/<target>/block0.json --kernels artifacts/kernels/<target>
   ```
   `verify --check-abi --json` reports **all** `.cubin`/`.so` ABI mismatches in 1 offline pass.

## Phase 2: Full Modular `scripts/gen/`, L1 Invariants & Icebreaker

1. Implement full-model generation across modular `scripts/gen/{memory,ops_core,ops_attn,ops_moe,ops_draft,programs}.py`
   and author first-principles `workloads/{serve,guard}.toml` (starting from
   `scripts/gen.py --write-workloads` and tailoring to actual serving physics:
   on `kaze-edge`, cover prefill + small-batch concurrent decode ordered by
   non-decreasing `context * seqs` and guard full `max_context` / VMM elasticity;
   on `kaze-core`, match the deployment role across concurrency ladders,
   heterogeneous batches, and prefill/decode op-mix regimes with dual max-context
   + max-concurrency guards).
2. Pass **G0** (`kaze-kit gate g0`), **G1** (`kaze-kit gate g1`),
   3-second coherent `run` smoke, and built-in **L1 Invariants (I1–I5)** (pass
   `--machine .kaze/machine.toml` on `kaze-edge`):
   ```bash
   kaze-kit lock --gpu 0 -- <bin> test invariants --manifest <manifest> --kernels artifacts/kernels/<target> --weights <w> --json
   ```
3. **Span-Verified Icebreaker Rule** (never run heavy anchor/L2 on a slow scalar kernel!):
   - Measure 10-second prefill/decode throughput.
   - If prefill `< 300 tok/s` or a single op takes `> 50%` time at `< 15%` SOL:
     land a minimal vectorized/MMA/RAM-placement fix, prove equivalence via
     **`<bin> test span`** against the L1-verified scalar manifest (~30s), and
     re-verify L0 + L1 before proceeding.

## Phase 3: Immutable Golden Anchor & Tiered L2 / L3 Sign-Off

1. Record the **immutable golden logits anchor** ONCE into `.kaze/anchor/`
   (never overwrite across future Optimize/Explore spirals) and write its SHA-256
   provenance to `results/baseline/anchor.meta.json` (pass `--questions <jsonl>`
   when calibrating on a fixed prompt set):
   ```bash
   kaze-kit gate record-anchor --manifest <manifest> --kernels artifacts/kernels/<target> --weights <w> --gpu 0 --meta-out results/baseline/anchor.meta.json
   ```
2. **Tiered L2 Evaluation** (`tests/e2e/run_eval.py`, reasoning models default
   `--num-fewshot 0`; check live progress ONLY via `--score-only`):
   - **If bringing up Stage 2 speculative drafter**: stop Stage 1 L2 at
     `--limit 200`, bring up Stage 2 (verifying `decode == round` greedy parity
     and locking optimal `spec_tokens`), then run **ONE** fresh full `--limit 0`
     evaluation on fast Stage 2 gating accuracy + `mean_accept_len` + `effective_tok_s`.
   - **Otherwise**: run `--limit 200` smoke, then full `--limit 0` once.
   - **Session Hygiene**: If full L2 exceeds 10 min, checkpoint `.kaze/bringup/handoff.md`
     and finish in a fresh lightweight session to avoid prompt-cache TTL busting.
3. Run **L3 live `<bin> serve` smoke** (`load_ms`, `VmRSS`/`VmHWM`, streaming
   `usage`, `max_context` HTTP 400, `T > 0` sampling, prefix/checkpoint reuse).
4. Invoke **`kaze-roofline`** to emit `results/baseline/roofline.{json,md}`.

## Phase 4: Release Lock, Closing Audits & Clean Handoff

1. Lock release hashes into `kernels.lock.json` (`scripts/build.py --lock`) and
   verify `scripts/check.py --mode release` + pure-CPU `tests/scripts/` pass.
2. Commit tracked sources, `kernels.lock.json`, `README.md`, and compact
   `results/baseline/{bench.json,eval.json,roofline.json,roofline.md,anchor.meta.json}`
   (remove template starter example files). Ensure `git status` is clean.
3. Generate closing audits under `.kaze/bringup/` (`report.md`, `pitfalls.md`,
   `trace.{md,json}` via `kaze-kit trace --mode bringup --transcript <jsonl> --out-dir .kaze/bringup`)
   and verify with:
   ```bash
   kaze-kit trace --mode bringup --check-deliverables .kaze/bringup
   ```

## References

- [references/verification_gates.md](./references/verification_gates.md)
- [references/closing_docs.md](./references/closing_docs.md)
- Runtime-specific (load conditionally): [kaze_core_schema_v7.md](./references/kaze_core_schema_v7.md) · [kaze_edge_schema_v1.md](./references/kaze_edge_schema_v1.md) · [cpu_cabi.md](./references/cpu_cabi.md)
