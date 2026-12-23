# Verification Gates Reference (G0–G6 & L0–L3)

## Fail-Fast Verification Pyramid (G0–G6)

Order every check strictly by ascending `Cost / P(catch)`:

1. **G0 · Static & Complete ABI (1–5s, 0 GPU)**:
   - `scripts/build.py` (reproducible two-stage PTX strip -> cubin + optional `cpu_cabi` `.so`)
   - `scripts/check.py --mode dev` (or `--mode release` at final sign-off)
   - `<bin> verify <manifest> --kernels artifacts/kernels/<target> --check-abi --json` (collects ALL CUDA & CPU ABI mismatches in 1 offline pass)
   - `kaze-kit profile static-audit` (0 local stack spills, 0 forbidden SASS/ISA, 0 CPU heap/thread leaks)
2. **G1 · L0 Operator Math & Sanitizers (10–30s)**:
   - Pin the L0 build with `kaze-kit gate g1 --gpu <ids> --kernels <target_dir>`. Inside the tests, index the restricted device list from zero. Use `--cpu-only` to run just the CPU checks.
   - `tests/unit/` vs pure FP32/FP64 NumPy references (cast quantization scales to FP32 when matching kernel FP32 math; test active slots separately from `line == 0` null slots).
   - Mandatory `compute-sanitizer --tool memcheck`, `--tool synccheck` (catches SMEM WAR races missed by math tests!), and `--tool racecheck` (0 errors).
   - Speculative stochastic sampling kernels must pass Monte Carlo TVD / $\chi^2$ equivalence tests.
3. **G2 · Fast Functional & Logits Gate (15–45s)**:
   - `<bin> test span --ref A --cand B ... --json`
   - `<bin> test logits check --max-prompts 4 --ref .kaze/anchor ... --json` (kills precision regressions 40x faster than full ABBA!). Record `.kaze/anchor/` once via `kaze-kit gate record-anchor`.
4. **G3 · Single-Round Early-Stop Screen (30–90s)**:
   - `<bin> bench --compare <cand> --workload workloads/serve.toml --screen-first --fail-on-dropped --json`
   - Rejects clear losers after Round 1; passes reuse Round 1 seamlessly into G4 with 0 wasted overhead.
5. **G4 · Authoritative ABBA + Guard (2–5 min)**:
   - G4 requires `workloads/guard.toml` by default. Pass `--guard <path>` for a different pinned regression workload. Missing guard data fails the gate. Edge checks every positive-weight guard against the regression limit, including batched and long-context cases. Edge algorithm comparisons require `--spec-objective algorithm` and a positive-weight natural speculative scenario in the serving workload.
   - Single-process `serve.toml` (2 rounds) + `guard.toml` (1 round) with Anti-Goodhart assertions (`dropped == 0`, `effective_context == ref`, `effective_seqs == ref`, `vram_static_mib`, isolated `rss_mib`, `load_ms`; fail-closed on missing or non-finite JSON fields).
6. **G5 · Full Golden Anchor & Built-In L1 Invariants I1–I5 (3–8 min)**:
   - Full `<bin> test logits check` (all anchor prompts) + `<bin> test invariants --json`:
     - `I1` Chunk invariance (`2C` vs `C + C`, `C >= max(page_size, 16)`, Logits KL/Cosine)
     - `I2` Program equivalence (`prefill == decode`, plus `decode == round/spec_decode`)
     - `I3` Graph equivalence (`eager == cuda_graph` on all `graph: true` programs)
     - `I4` Batch isolation (`B=1 == mixed B>1`, `not_applicable` when `max_seqs == 1`)
     - `I5` VMM elasticity (`kaze-edge` `BytePool` shrink/expand, `not_applicable` when absent)
7. **G6 · Real-World L2 Accuracy & L3 Live Serve Sign-Off (10–25 min)**:
   - **L2**: Fresh `tests/e2e/run_eval.py` (no stale `--resume` on final sign-off; reasoning models default `--num-fewshot 0`; check running progress ONLY via `--score-only`). Gate accuracy AND real `mean_accept_len` + `effective_tok_s`.
   - **L3**: Live `<bin> serve` smoke verifying cold `load_ms`, `VmRSS` vs `VmHWM`, cold short-prompt TTFT, streaming `include_usage`, `max_context` HTTP `400`, `T > 0` sampling, and prefix/checkpoint reuse.
