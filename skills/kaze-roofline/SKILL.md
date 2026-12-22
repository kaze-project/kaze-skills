---
name: kaze-roofline
description: >-
  Read-only hardware ceiling calibration, unified multi-engine + 4-modal System
  Roofline analysis, Amdahl recoverable gain ranking, and zero-guesswork GPU/CPU
  root-cause profiling (`static-audit`, `nsys`, `ncu-compare` with per-line stall
  hotspots). Works identically on `kaze-core` and `kaze-edge` with zero edits to
  model source code.
---

# kaze-roofline

Measure physical hardware limits, diagnose the true bottleneck across all active
engines, and produce a mathematically ranked optimization queue without modifying
a single line of model code.

> **Read-Only Contract**: This skill NEVER edits `kernels/`, `scripts/`, or git
> branches. It reads `.kaze/hw_profile.json` (plus optional `.kaze/machine.toml`),
> `op_specs.json`, and `bench.json`, and writes diagnostic artifacts to
> `.kaze/roofline/` (or `--out-dir` when called by `kaze-bringup`, `kaze-optimize`,
> or `kaze-explore`).

## Step 1: Calibrate Physical Ceilings Once

Never plug datasheet numbers into a roofline. Calibrate on the exact target host
once and share across all 4 skills:

```bash
kaze-kit detect
# All runtimes (4-modal GPU R:W VRAM BW, small-M cuBLASLt TC, graph overhead, random gather):
kaze-kit lock --gpu 0 -- kaze-kit calibrate --gpu 0 --out .kaze/hw_profile.json
# kaze-edge only (adds Host DRAM, PCIe overlap, CPU SIMD, NVMe O_DIRECT tiers):
kaze-kit lock --gpu 0 -- kaze-edge calibrate --out .kaze/machine.toml --json
```

For NVMe measurements pass `--nvme-dir <scratch_dir>` to edge calibration.
An active resource without a valid ceiling yields `NEEDS_CALIBRATION` and blocks convergence.

Verify calibrated ceilings against [references/practical_ceilings.md](./references/practical_ceilings.md)
(streaming read/write asymmetry, small-`M` `cuBLASLt` TC curve, random DRAM gather
rate, PCIe/Host DRAM joint contention wall, CPU SIMD, and NVMe random-4K vs seq).

## Step 2: Emit Op Specs & Run Unified 4-Modal Roofline

```bash
.venv/bin/python scripts/emit_op_specs.py --out .kaze/roofline/op_specs.json
# Produce measured per-op timings from an nsys capture (or emit {step_wall_ms, ops: {name: ms}}):
kaze-kit profile nsys --rep .kaze/roofline/profiles/step.nsys-rep --step-wall-ms <ms> > .kaze/roofline/bench_ops.json
# On kaze-edge, also pass `--machine .kaze/machine.toml`:
kaze-kit roofline --hw-profile .kaze/hw_profile.json --op-specs .kaze/roofline/op_specs.json --measured .kaze/roofline/bench_ops.json --out-dir .kaze/roofline --markdown
```

Use the full `ops` map in the profiler output. `--top-k` controls only the displayed ranking.
For an exact interval union and range filtering, export SQLite and pass `--rep <capture.sqlite>`
with the appropriate `--steps` and optional `--nvtx-range`.

### 4-Modal Closing Rules & Amdahl Priority Queue

Do **NOT** use a flat global `85%` cutoff. Classify each op by its physical regime
(details in [references/roofline_math.md](./references/roofline_math.md)):

| Modality | Denominator Ceiling | `CLOSED` Threshold |
| --- | --- | --- |
| **`streaming`** | R/W-interpolated VRAM/DRAM/PCIe BW + launch floor | `>= 90%` SOL or `< 0.05 ms` gap |
| **`small_m_tc`** | Calibrated `cuBLASLt`/`CUTLASS` at exact `(M,N,K)` & dtype | `>= 85%–90%` of measured TC |
| **`constrained`** | Calibrated `random_gather` / `occupancy` / `nvme_random_4k` / `dram_joint` | `>= 85%` (or `>= 90%` joint DRAM) |
| **`fuse_only`** | Bandwidth-saturated glue op | Ban standalone tuning; fuse only |

Rank all remaining `OPEN` ops strictly by **Amdahl Recoverable E2E Gain**:

$$
\Delta_{\text{recoverable}, i} = \text{share}_i \times \left(1 - \frac{T_{\text{regime-floor}, i}}{T_{\text{actual}, i}}\right)
$$

- Skip standalone tuning whenever $\Delta_{\text{recoverable}, i} < 1.0\%$.
- Recommend **Solo-First** whenever the top open op accounts for `> 50%` of step time.
- Declare `CONVERGED_PIVOT_TO_EXPLORE` when $\sum \Delta_{\text{recoverable}, i} < 5.0\%$,
  fusable glue share `< 10%`, and sync bubble `< 10%` (any uncalibrated GEMM dtype
  emits `NEEDS_CALIBRATION` instead of falling back to a fake peak).

## Step 3: Cheap-to-Expensive Root-Cause Diagnosis

Always escalate from cheapest (0 GPU lease) to most expensive:

1. **Zero-GPU Static Audit** (fails closed on local stack spills, forbidden SASS,
   or `cpu_cabi` heap/thread leaks & missing/illegal SIMD; pass `--base-family`
   for FP32/auto-vectorized kernels so `sve2`/`avx512_vnni` audit base vector width):
   ```bash
   kaze-kit profile static-audit --ptxas-log build/<target>/<kernel>.ptxas.log --sass build/<target>/<kernel>.sass --forbid-sass <regex>
   kaze-kit profile static-audit --cpu-so artifacts/kernels/<target>/<kernel>.so --cpu-isa <isa>
   ```
2. **Timeline & Bubble Audit (`SYNC_BUBBLE >= 10%`)**:
   Capture a minimal single-scenario `nsys profile` trace (optionally passing
   `--nvtx-range <name>` on `.sqlite` exports) and run:
   ```bash
   kaze-kit profile nsys --rep .kaze/roofline/profiles/step.nsys-rep --step-wall-ms <ms>
   ```
3. **Unified NCU Capture, A/B Compare & Per-Line Stall Hotspots**:
   Follow [references/ncu_playbook.md](./references/ncu_playbook.md) (absorbs
   NCU 2026.x metric extraction, source-line stall attribution, and Signal -> Fix
   diagnosis). Compare base vs candidate with:
   ```bash
   kaze-kit profile ncu-compare --base base.csv --cand cand.csv --markdown
   ```
4. **Architecture Idiom Lookup**:
   Check [references/arch_cheatsheet.md](./references/arch_cheatsheet.md) for
   verified `sm_80/86/89`, `sm_90`, `sm_100/103`, `sm_120/121`, and CPU SIMD
   idioms matching the calibrated SM (`hw_profile.json` / `machine.toml`). Never
   apply `tcgen05`/`wgmma` idioms on `sm_89` or `sm_120`/`sm_121`.

## Outputs

- Standalone: `.kaze/roofline/{op_specs.json, roofline.json, roofline.md, profiles/}`
- Invoked by another skill: writes `roofline.{json,md}` to `--out-dir` (e.g., `results/baseline/`, `results/optimized/`).

## References

- [references/roofline_math.md](./references/roofline_math.md)
- [references/op_specs_schema.md](./references/op_specs_schema.md)
- [references/practical_ceilings.md](./references/practical_ceilings.md)
- [references/ncu_playbook.md](./references/ncu_playbook.md)
- [references/arch_cheatsheet.md](./references/arch_cheatsheet.md)
