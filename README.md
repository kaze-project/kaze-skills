# kaze-skills

Official agent skills and deterministic engineering harness (`kaze-kit`) for the **Kaze** ecosystem (`kaze-core` and `kaze-edge`).

![Kaze Engineering Loop — The Roofline Spiral](./docs/assets/roofline_spiral.svg)

> **Zero-submodule, zero-third-party-dep, runtime-agnostic**: one repository installs across Claude Code, Codex CLI, and Antigravity CLI, automatically routing between `kaze-core` (schema `v7`) and `kaze-edge` (schema `edge-1`) from each model repository's `model.toml`.

## Architecture

- **4 Unified Agent Skills (`skills/`)** — concise (`<= 200` lines each), progressive-disclosure playbooks for AI agents:
  1. **`kaze-bringup`** — Light it up (`0 -> 1`): `block0`, L0 + built-in L1 (`I1–I5`), span-verified Icebreaker, immutable golden logits anchor, tiered L2/L3 sign-off.
  2. **`kaze-roofline`** — Measure the Roofline (read-only): practical GPU 4-modal microbenchmark calibration (`bw_bench.cu`, `gemm_bench.cu`, `microarch_bench.cu`) paired with multi-engine ceilings, Amdahl recoverable ranking, `static-audit`, `nsys`, and unified `ncu-compare` + `ncu-stalls`.
  3. **`kaze-optimize`** — Hit the Roofline: optional production-trace workload calibration (`serve --trace` -> `workload --trace`), Phase 1 Macro LHF (memory tiering, 8-bit KV, FP8 indexer, target-lossless draft quant, `q8_0` dense `derive` gated by 18s `logits_first`) -> Phase 2 Micro Kernels (Solo-First + async background `land` -> bounded `2 GPU + 1 CPU` when `T_land <= 4m`), multi-campaign `.kaze/optimize/runs/<id>/` ledgers, and outer Ralph Epoch handoff (`attempts.jsonl` + `handoff.md` + `wip/`).
  4. **`kaze-explore`** — Move the Roofline: parallel isolated `explore/<topic>` tracks (`compression`, `speculation`, `sparsity`, `topology`) with Phase 1 offline falsification before builds, followed by dependency-ordered multi-track `integrate/<combo>` coupling audit and 4-way ablation (preserving all individual track branches and the combined integration branch).
- **1 Deterministic Stdlib CLI (`kaze_kit/` -> `kaze-kit`)** — Python `>= 3.11` standard library only, plus bundled pure-CUDA calibration probes (`kaze_kit/microbench/*.cu`):
  - `kaze-kit detect` / `doctor` / `calibrate` / `lock` / `gate` / `campaign` / `explore` / `roofline` / `profile` / `trace`
  - Thin runtime adapters (`kaze_kit/adapters/kaze_core.py`, `kaze_kit/adapters/kaze_edge.py`) targeting the unified 6-Verb JSON Control Plane.

## Running edge gates

Use one ordered `--gpu` selection for build, generation, G0 and execution. Indices refer to the devices visible to the parent process. G1 runs inside its own lease and restricts CUDA visibility to that selection. Use `kaze-kit gate g1 --gpu 0 --kernels <target_dir>` to select a particular build or `--cpu-only` for CPU tests.

Edge campaigns require both serving and guard workloads. For traces containing speculative rounds, pass `--spec-tokens <ids.json>` to `kaze-edge workload`. Use shareable token IDs because the compiler embeds them in the generated TOML. See [the gate and recovery guide](docs/bringup-and-optimize.md).

## Visual Documentation & Guides (`docs/`)

Human-facing architecture guides and vector diagrams (kept outside `skills/` so agent runs incur zero extra context tokens):

- [**Architecture & Branch Topology**](./docs/architecture.md) — Roofline Spiral philosophy, dual-runtime routing (`kaze-core` vs. `kaze-edge`), and complete branch / worktree / artifact map.
- [**Bringup, 4-Modal Roofline & Optimize Workflows**](./docs/bringup-and-optimize.md) — `0 -> 1` Bringup flow, 4-Modal Roofline math, Fail-Fast Pyramid (`G0–G6`), Trusted-Main WAL landing, Queueing-Theory Dynamic Concurrency, and Outer Ralph Epochs.
- [**Algorithmic Exploration & Coupled Integration (`kaze-explore`)**](./docs/explore.md) — Motivation, First-Principles 4-Lever Governing Equation, parallel `explore/*` tracks, Phase 1 falsification, and `integrate/<combo>` 4-way coupling ablation (`1 + 1 >= 2`).

## Install

```bash
git clone https://github.com/kaze-project/kaze-skills.git ~/kaze-skills
cd ~/kaze-skills
./install.sh
```

`install.sh` symlinks all 4 skills into `~/.claude/skills`, `~/.agents/skills`, and `~/.gemini/config/skills`, then installs `kaze-kit` in editable mode (`uv tool install -e .` or an isolated `~/.local/share/kaze-skills/venv` linked into `~/.local/bin/kaze-kit`, safe on PEP 668 hosts).

## Verification

```bash
python3 -B -m unittest discover -s tests -v
```
