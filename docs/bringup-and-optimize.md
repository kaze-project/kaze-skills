# Bringup, 4-Modal Roofline & Optimize Workflows

![Fail-Fast Verification Pyramid and Dynamic Concurrency](./assets/optimize_pipeline.svg)

This guide details how **`kaze-bringup`**, **`kaze-roofline`**, and **`kaze-optimize`** take a model package from an empty template to its physical hardware ceiling with deterministic, fail-closed verification.

---

## 1. `kaze-bringup` (0 -> 1 · Light It Up)

Goal: produce a mathematically verified, zero-JIT baseline on `main` (`M0`) and freeze the immutable golden logits anchor (`.kaze/anchor/`) once for all downstream optimization and exploration spirals.

![kaze-bringup Five-Phase Workflow](./assets/bringup_phases.svg)

### Key Engineering Rules
- **Clean Template Start & Minimal Inputs**: Initialize the new model repo from a clean template commit (`rm -rf .git && git init && git add -A && git commit`). The user supplies only minimal facts—**target weights** (plus optional **draft weights**), **runtime** (`kaze-core` or `kaze-edge`), and **offline L2 eval dataset** (e.g., GSM8K/MMLU); the agent autonomously derives model geometry, architecture math, hardware-bounded `max_context`/`max_seqs`, and first-principles `workloads/{serve,guard}.toml`.
- **10-Second Empirical Probe Rule**: Never guess checkpoint quirks (`1+w` vs `w` RMSNorm, RoPE layout, nibble/scale packing, speculative tap point). Inspect `.safetensors` headers and probe real weights in 10 seconds before writing kernels.
- **`block0` Before Full Model**: Prove single-block compilation, L0 unit math, memory/sync/race sanitizers, and offline `verify --check-abi --json` before wiring all layers across modular `scripts/gen/{memory,ops_core,ops_attn,ops_moe,ops_draft,programs}.py`.
- **Span-Verified Icebreaker Rule**: Never run multi-minute anchor recording or L2 accuracy evaluations on a slow scalar kernel. If prefill `< 300 tok/s` or one op takes `> 50%` time at `< 15%` SOL, land a minimal vectorized/MMA/RAM fix, prove equivalence in ~30s via `<bin> test span`, and then record the golden anchor.
- **Immutable Golden Anchor**: Recorded once via `kaze-kit gate record-anchor` after `max_seqs`/`max_context` are finalized, with SHA-256 provenance committed to `results/baseline/anchor.meta.json`. Future optimization and exploration campaigns **never overwrite** `.kaze/anchor/`.

---

## 2. `kaze-roofline` (Read-Only · Measure the Wall)

Never judge kernel efficiency against datasheet peaks or an arbitrary global `85%` threshold. `kaze-roofline` calibrates physical ceilings on the target machine once (`.kaze/hw_profile.json` via `kaze_kit/microbench/*.cu` + `.kaze/machine.toml` on `kaze-edge`) and classifies every operator into one of **4 physical modalities**:

| Modality | Denominator Ceiling | Closing Rule | Action When Open |
| --- | --- | --- | --- |
| **`streaming`** | R/W-interpolated VRAM / Host DRAM / PCIe BW + launch floor | `>= 90%` SOL (or `< 0.05 ms` gap) | Vectorize loads, widen MLP, improve L2 reuse |
| **`small_m_tc`** | Measured `cuBLASLt` / `CUTLASS` TFLOPS at exact `(M, N, K)` & dtype | `>= 85%–90%` of measured TC | Tune tile/split-K/epilogue; emit `NEEDS_CALIBRATION` if uncalibrated |
| **`constrained`** | Calibrated `random_gather`, `occupancy`, `nvme_random_4k`, or `dram_joint` wall | `>= 85%` (`>= 90%` joint DRAM) | Coalesce / promote cold tables / respect shared controller wall |
| **`fuse_only`** | Bandwidth-saturated glue operator | Banned from standalone tuning | Fuse into adjacent heavy producer/consumer |

### Amdahl Priority Queue & Stage Convergence
Open operators are ranked strictly by **Amdahl Recoverable End-to-End Gain**:

$$
\Delta_{\text{recoverable}, i} = \text{share}_i \times \max\left(0,\; 1 - \frac{T_{\text{regime-floor}, i}}{T_{\text{actual}, i}}\right)
$$

- Standalone tuning skips ops with $\Delta_{\text{recoverable}, i} < 1.0\%$, while still counting all non-`CLOSED` / non-`FUSE-ONLY` residuals toward convergence (preventing fast sub-ms decode graphs from false-converging).
- **`CONVERGED_PIVOT_TO_EXPLORE`** fires only when total recoverable residual `< 5.0%`, fusable glue share `< 10%`, sync bubble `< 10%`, and zero ops need calibration.
- Root-cause diagnosis always escalates cheapest-first: **Zero-GPU `static-audit` -> `nsys` SQLite interval-union timeline -> `ncu-compare` & per-line `ncu-stalls` -> `arch_cheatsheet.md`**.

---

The profiler emits a complete `ops` map per step. A Top-K view changes only display order and length. For exact overlap and NVTX filtering, use the SQLite export. If an active engine lacks a measured ceiling, the report returns `NEEDS_CALIBRATION` and leaves its quantitative estimate unset. Pass `--nvme-dir <scratch_dir>` to edge calibration for NVMe workloads.

## 3. `kaze-optimize` (Hit the Wall · Monotonic `ff-only` Climb)

### Two-Stage Workload Calibration: Synthetic Grid -> Production Trace
Offline benchmarks must track real serving cost without Goodhart drift:

| Stage | `kaze-core` (Datacenter · High-Concurrency / PD) | `kaze-edge` (Single-Host 5-Tier · VRAM/VMM/DRAM/NVMe) |
| --- | --- | --- |
| **Phase A · Bringup (Synthetic)** | Role-aware `[[sweep]]` grid in `workloads/serve.toml` (Unified: `groups` ladder + heterogeneous `context = [[...]]` + `chunk` mix; PD Prefill-only: `chunk` × multi-context; PD Decode-only: high-`groups` + speculative `rows`). Dual-boundary `guard.toml` (`max_context` AND `max_seqs`/heterogeneous). | Use `[[scenarios]]` ordered by non-decreasing `context * seqs`. Include single and batched decode where supported. Guard the longest context, largest batch and their feasible combination under page and token budgets. |
| **Phase B · Optimize (Trace-Derived)** | Capture live Parquet traces (`kaze-core serve --trace --trace-dir <dir>`), compile real-weighted `serve.toml` via `kaze-core workload --manifest <m> --trace <dir>/rank=0 --out workloads/serve.toml --json`, verify `fidelity_pct`, and lock on `main` prior to `campaign init`. | Capture zero-privilege live traces (`kaze-edge serve --trace --trace-dir <dir>` incl. 5-tier VMM/expert-cache/PCIe/NVMe metrics), compile `context * seqs`-sorted real-weighted `serve.toml` via `kaze-edge workload --manifest <m> --trace <dir> --out workloads/serve.toml --json`, and lock on `main`. |

### Choosing a speculative benchmark

For edge system tuning, compile a trace directly. With exact acceptance counts the default `forced` replay needs no token IDs. A calibrated mean or distribution controls the number of tokens advanced per sequence. Compare `simulated_tok_s` under the same schedule and check held-out traffic before claiming a serving gain.

For a draft or acceptance algorithm change, add `--spec-tokens <ids.json>` to the workload command and `--spec-objective algorithm` to `campaign init` or standalone `gate g4`. This requires a positive-weight `natural` speculative scenario in the serving workload. Only natural replay needs representative prompts. `raw_verify` is diagnostic and cannot pass the gate. See [the replay protocol](../skills/kaze-optimize/references/speculative-benchmarks.md).

G4 requires both workloads. On edge, each positive-weight guard scenario must stay inside the regression limit even if the aggregate improves. Preserve the batch and long-context guards when replacing the serving objective with production traces.

### Campaign state and recovery

Relative weight paths are anchored at campaign initialization against the primary repository. The GPU list preserves the submitted device order. Locks are taken in a canonical order even when the runtime mapping is reversed. Pass the chosen build directory to `kaze-kit gate g1 --kernels <target_dir>`.

If a landing is interrupted, `kaze-kit campaign status` reconciles the pending commit with HEAD. It publishes a complete staged bundle, repairs both the `current` link and `CURRENT_BUNDLE` marker, and records the landing once. Preserve the pending record and artifacts if the bundle is incomplete or HEAD matches neither revision.

Each `kaze-kit campaign init` opens a fresh `.kaze/optimize/runs/<run-id>/` ledger against the current `HEAD` without overwriting prior runs, so you can launch successive campaigns after Bringup, after switching to trace-derived `serve.toml`, across deployment profiles, or after an `explore`/`integrate` PR raises the Roofline—while always gating KL against the same immutable `.kaze/anchor/`.

### Two Mandatory Phases
1. **Phase 1 · Macro Low-Hanging Fruits (Strictly Single-Lane)**:
   Eliminate system-level cliffs before touching micro-kernels: RAM-first cold tables (`FileMmapReadOnly` + `overflow_arena`), 4096B `.kew` packing, static VRAM trimming for elastic `vram_vmm`, UMA 2 MiB hugepage clearance, 8-bit KV (`q8_0`/`fp8e4m3`), `fp8e4m3` sparse indexer (100% VRAM redline), target-lossless draft quantization, and sensitivity-ordered `q8_0_b128` dense `derive`. Every Macro candidate is gated in ~18s via G2 `--logits-first` against `.kaze/anchor/`.
   *(Multi-stream concurrency and dynamic VMM eviction tuning are deferred to `kaze-explore` Track 4 `topology` so Phase 2 serial per-op Roofline attribution stays clean.)*
2. **Phase 2 · Roofline-Driven Micro Optimization**:
   Work down the Amdahl queue using isolated `git clone --shared` lanes enforcing strict file disjointness (`--own <f1> --own <f2>`).

### Fail-Fast Pyramid (G0–G6, Figure 2a) & Trusted-Main Transactional Landing (Figure 2c)
Every `kaze-kit campaign land` executes inside an isolated scratch tree with strict security and crash safety:
1. **Pre-Build Ownership & Protected-Path Audit**: Rejects commits touching protected paths (`workloads/`, `scripts/{check,_common,build,gen}.py`, `tests/`, `.gitignore`), editing outside `owned_files`, adding symlinks, or tampering with `model.toml`/`precision.toml` during `micro_sol`.
2. **Pre-Build Commit + Separate Build Scratch**: Commits candidate edits *before* executing `build.py`/`gen.py` inside a separate ephemeral `build_tmp`, verifies `.kaze/anchor/` SHA-256 hashes, and runs `static-audit` + Trusted-Main `check.py`.
3. **Fail-Fast Gates (`G0 -> G2 -> G3 -> G4`)**: All JSON parsers fail closed on `NaN`, `Inf`, boolean coercion, missing fields, dropped scenarios, clamped context/seqs, or multi-JSON stdout injection.
4. **WAL-Protected `ff-only` Merge**: Writes `pending_land` WAL before `git merge --ff-only`; short-held `state.lock` protects concurrent `state.json` RMW; any crash mid-merge self-heals on the next `kaze-kit campaign status`.

### Queueing-Theory Dynamic Concurrency (Figure 2b) & Outer Ralph Epochs (Figure 2c)
- **Why not spawn 8 parallel workers on 1 GPU?** When serialized GPU queue wait exceeds Prompt Cache TTL (5–15 min), waking workers trigger 200K–400K uncached input cache-bust avalanches. Optimal single-GPU concurrency obeys:

  $$
  N_{\text{opt}} \approx 1 + \frac{T_{\text{think}}}{T_{\text{gpu}}}
  $$
  - Macro phase, `#1 op >= 30%`, or $T_{\text{land}} > 4\text{m}$: strict **Solo-First (1 GPU)** + async `kaze-kit campaign land --bg`.
  - Disjoint Micro ops (`< 30%` each) and $T_{\text{land}} \le 4\text{m}$: bounded **Max 2 GPU + 1 pure-CPU** lanes.
  - Multi-GPU ($G \ge 2$): scale linearly up to $G$ pinned GPU lanes.
- **Outer Ralph Epochs**: Keep every session bounded (`1–3` lands, `<= 1,500` steps). `kaze-kit campaign handoff` writes a `< 2 KB` `handoff.md` embedding the deterministic `attempts.jsonl` dead-ends ledger and saves staged+unstaged `wip/*.patch` files; `2` consecutive empty epochs automatically trip the circuit breaker.
- **Agent Roofline Telemetry**: Every mutating skill (`bringup`, `optimize`, `explore`, `integrate`) emits `{report.md, pitfalls.md, trace.md, trace.json}` via `kaze-kit trace --mode <mode> --transcript <jsonl> --out-dir <dir>` (plus `--events <events.jsonl>` for `optimize`, verified by `--check-deliverables`), computing the 6 Agent Roofline Redline metrics (`Active Coding Ratio`, `Lock Wait %`, `Reject Land Time %`, `Cache-Bust Tax %`, `Compaction Count`, `P99 Turn Output/Latency`) and optional `--web-export` visualization JSON.
