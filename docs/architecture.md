# Kaze Skills Architecture

![Kaze Engineering Loop — The Roofline Spiral](./assets/roofline_spiral.svg)

`kaze-skills` is the unified agent-skill suite and zero-dependency engineering harness (`kaze_kit` -> `kaze-kit`) for bringing up, optimizing, and algorithmically extending model packages on both **`kaze-core`** (schema `v7`, datacenter / UMA / multi-GPU) and **`kaze-edge`** (schema `edge-1`, single-machine VRAM/DRAM/NVMe + CPU C-ABI).

---

## 1. First-Principles Design Philosophy

1. **The Roofline Spiral (`Bringup M0 -> Optimize M0* -> Explore -> Integrate -> Optimize M1*`, Figure 1a–b)**:
   - **`kaze-bringup`** establishes a mathematically verified, zero-JIT baseline on `main` (`M0`) and freezes the immutable golden logits anchor (`.kaze/anchor/`).
   - **`kaze-roofline`** (strictly read-only) calibrates physical hardware ceilings on the exact host and ranks remaining bottlenecks by **Amdahl recoverable end-to-end gain**.
   - **`kaze-optimize`** climbs monotonically (`ff-only` on `main`) at fixed algorithm until residual recoverable gain drops below `5%` (`M0*`). Each `kaze-kit campaign init` opens a fresh `.kaze/optimize/runs/<id>/` ledger without overwriting history, supporting successive campaigns across evolving `main` bases, trace refreshes, or profiles.
   - **`kaze-explore`** breaks past `M0*` by changing the governing inference equation on isolated parallel track branches (`explore/<topic>`), integrates winning tracks onto `integrate/<combo>` with cross-feature coupling audits (`1 + 1 >= 2`), and hands a clean PR to humans for promotion to `main` (`M1`). Whenever `M1` opens new hardware headroom (`>= 5%`), the loop spirals back into a fresh `kaze-optimize` campaign toward `M1*`.
2. **Strict Separation of Agent Playbooks vs. Human Documentation**:
   - `skills/<name>/SKILL.md` and `references/` are written strictly for AI agents (concise `<= 200` lines, progressive disclosure, zero images, zero narrative overhead).
   - `README.md` and `docs/` are written for human engineers and future website publishing, adding **0 extra tokens** to agent runs.
3. **Model-Agnostic & Hardware-Agnostic (Iron Law)**:
   - Zero hardcoded model names, layer counts, head dimensions, or GPU/CPU assumptions anywhere in `kaze-skills`. Every hardware ceiling comes from `.kaze/hw_profile.json` / `.kaze/machine.toml`, and every model parameter comes from `model.toml`, `manifest.json`, and `op_specs.json`.
4. **Zero-Vendor, Pure Stdlib, Unified 6-Verb Control Plane**:
   - `kaze_kit` depends strictly on the Python `>= 3.11` standard library (`dependencies = []`) plus 3 self-contained CUDA calibration probes (`kaze_kit/microbench/*.cu`).
   - Both `kaze-core` and `kaze-edge` expose the same 6-Verb JSON Agent Control Plane (`contract`, `calibrate`, `verify --check-abi`, `test {invariants|span|logits}`, `bench --compare --screen-first`, `serve --trace`/`workload --trace`), allowing one skill set to drive both runtimes transparently via `kaze-kit detect`.

---

## 2. Dual-Runtime Routing (`kaze-core` vs. `kaze-edge`)

```mermaid
flowchart LR
    M["model.toml<br/>runtime = kaze-core | kaze-edge"] --> D["kaze-kit detect"]
    D -->|kaze-core · schema v7| C["KazeCoreAdapter<br/>CUDA .cubin · extern:cublaslt/nccl<br/>Call.lane/after · I1–I4"]
    D -->|kaze-edge · schema edge-1| E["KazeEdgeAdapter<br/>CUDA .cubin + CPU cpu_cabi .so (112B)<br/>5-Tier VRAM/VMM/DRAM/NVMe · I1–I5"]
    C --> K["Shared kaze-kit Engine<br/>lock · calibrate · roofline · gate · campaign · explore · profile · trace"]
    E --> K
```

---

## 3. Complete Branch, Worktree & Artifact Topology

Every skill obeys a strict contract for which git branch it touches, where it executes, what gets committed to git, and what stays gitignored under `.kaze/`:

| Skill | Branch | Working Directory | Mutation Policy on `main` | Committed Receipts (Git) | Ephemeral State (`.kaze/`, gitignored) |
| --- | --- | --- | --- | --- | --- |
| **`kaze-bringup`** | `main` | Primary repo | Builds initial verified baseline `M0` | `kernels/`, `scripts/`, `workloads/`, `kernels.lock.json`, `results/baseline/` | `.kaze/{hw_profile.json,machine.toml,anchor/}`, `.kaze/bringup/{report.md,pitfalls.md,trace.{md,json}}` |
| **`kaze-roofline`** | *(read-only)* | Primary repo or any worktree | **0 source mutations** | Only `--out-dir` when invoked by another skill | `.kaze/roofline/{op_specs.json,roofline.{json,md},profiles/}` |
| **`kaze-optimize`** | `main` (`ff-only`) | `.kaze/optimize/runs/<id>/lanes/*` (`git clone --shared`) | Monotonic Trusted-Main `land` (`G0 -> G4`, WAL-backed `ff-only`) -> `M0*` / `M1*` | `kernels/`, `scripts/`, `results/optimized/` | `.kaze/optimize/runs/<id>/{state.json,HISTORY.md,attempts.jsonl,handoff.md,wip/,events.jsonl,report.md,pitfalls.md,trace.{md,json}}` |
| **`kaze-explore` (Stage 1)** | `explore/<topic>` (from `M0*`) | `.kaze/explore/<topic>/worktree/` | **Never touches `main`**; branch preserved independently | `results/explore/<topic>/{pareto.json,bench.json,eval.json,report.md}` on branch | `.kaze/explore/<topic>/{state.json,attempts.jsonl,pareto.md,report.md,pitfalls.md,trace.{md,json}}` |
| **`kaze-explore` (Stage 2)** | `integrate/<combo>` (from `M0*`) | `.kaze/integrate/<combo>/worktree/` | **Human PR** after coupling audit & 4-way ablation -> `main @ M1` | `results/integrate/<combo>/{ablation.json,bench.json,eval.json,report.md}` on branch | `.kaze/integrate/<combo>/{state.json,report.md,pitfalls.md,trace.{md,json}}` |

> **Key Distinction — `lanes` vs. `tracks`**:
> - Inside **`kaze-optimize`**, **lanes** are temporary local `git clone --shared` sandboxes editing disjoint files that all converge `ff-only` directly onto `main` at fixed algorithm.
> - Inside **`kaze-explore`**, **tracks** (`explore/<topic>`) are durable git branches mounted in isolated worktrees. Every track branch stays preserved as clean single-lever evidence alongside the final combined **`integrate/<combo>`** branch.

---

## 4. Deeper Guides

- [Bringup, 4-Modal Roofline & Optimize Workflows](./bringup-and-optimize.md) — Phase-by-phase Bringup (`0 -> 1`), 4-Modal Roofline math, Fail-Fast Pyramid (`G0–G6`), Queueing-Theory Dynamic Concurrency, and Bounded Outer Ralph Epochs.
- [Algorithmic Exploration & Coupled Integration](./explore.md) — Motivation, First-Principles 4-Lever Governing Equation, Parallel Exploration Tracks (`explore/*`), and why Stage 2 `integrate/<combo>` requires dependency-ordered replay and 4-way ablation.
