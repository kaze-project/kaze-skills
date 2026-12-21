# AGENTS.md — Contributing to `kaze-skills`

Official agent skills and deterministic engineering harness (`kaze-kit`) for the
**Kaze** ecosystem (`kaze-core` and `kaze-edge`).

## Iron Law

**Every skill and CLI module in `kaze-skills` is strictly model-agnostic and hardware-agnostic.**
Never hardcode model names, layer counts, head dimensions, special token IDs,
quantization layouts, specific GPU/CPU model assumptions, hostnames, IP addresses,
or user-specific absolute paths anywhere in `kaze_kit/`, `skills/`, `docs/`, or `tests/`.
All hardware ceilings come from `.kaze/hw_profile.json` and/or `.kaze/machine.toml`;
all model parameters come from `model.toml`, `manifest.json`, and `op_specs.json`.
Automated CI hygiene tests enforce this fail-closed.

## Repository Layout

- `kaze_kit/` — single-source pure-stdlib Python (`>= 3.11`) CLI (`kaze-kit`) and
  runtime adapters (`kaze_kit/adapters/{kaze_core,kaze_edge}.py`).
- `kaze_kit/microbench/` — self-contained GPU hardware calibration probes
  (`bw_bench.cu`, `gemm_bench.cu`, `microarch_bench.cu`) invoked by `kaze-kit calibrate`.
- `skills/` — 4 unified progressive-disclosure skills: `kaze-bringup`,
  `kaze-roofline`, `kaze-optimize`, and `kaze-explore` (for AI agents).
- `docs/` — human-facing visual architecture guides and vector SVG diagrams
  (`docs/assets/*.svg`), kept separate from `skills/` for zero agent token overhead.
- `tests/` — pure-CPU offline unit tests and Iron Law / packaging hygiene checks.

## Skills & Engineering Invariants

- **Directory & Frontmatter Parity**: Every `<skill-name>/SKILL.md` directory name
  must exactly match its YAML frontmatter `name`.
- **Single Source of Truth**: Never duplicate Python scripts across `skills/*/`.
  All executable logic lives in `kaze_kit/` and is invoked via `kaze-kit <subcommand>`.
- **Pure Python `>= 3.11` Standard Library**: `kaze_kit/` must have zero third-party
  PyPI dependencies (`tomllib`, `json`, `csv`, `subprocess`, `fcntl`, `pathlib`,
  `dataclasses`, `unittest`) so it runs cleanly on any Linux `x86_64` or `aarch64` host.
- **Context Economy**: Keep entrypoint `SKILL.md` files concise (`<= 200` lines
  for mutating skills; `<= 180` lines for `kaze-roofline`). Runtime-specific
  schema details live in `references/` and are loaded conditionally via `kaze-kit detect`.
- **Zero Git Submodules**: Keep `kaze-skills` fully self-contained and fast to clone.
- **Zero-Vendor Model Packages**: Skills guide agents to write clean, self-contained
  `.cu`/`.c` kernels and rely on runtime `extern:` builtins — never `prebuilt/`,
  `third_party/`, or `upstreams.json`.
- **Self-Contained Cleanliness**: Never commit build outputs, virtualenvs,
  compiled artifacts (`.cubin`, `.so`, `.ptx`), profiler captures (`.ncu-rep`,
  `.nsys-rep`, `.sqlite`), or caches.
- **Documentation Sync**: Adding, removing, or renaming a skill or CLI subcommand
  must update `README.md` and `docs/` in the same commit.

## Commits

- Use Conventional Commits: `<type>(<scope>): <summary>` or `<type>: <summary>`
  (`feat`, `fix`, `refactor`, `perf`, `test`, `docs`, `chore`, `ci`).
- **Single-line subject only**: no commit body, no trailers, and no `Co-Authored-By:` lines.
- Lowercase imperative subject, no trailing period, `<= 72` characters, one logical
  change per commit.
- Branches inside target model packages follow strictly: `main`, `explore/<topic>`,
  `integrate/<combo>`.

Examples:
- `feat(kaze-roofline): add 4-modal hardware calibration and scorer`
- `fix(kaze_kit): handle RFC-4180 templated kernel names in NCU CSV parser`
- `docs(kaze-bringup): align schema reference links`

## Installation & Verification

- Installs are user-level (`~/.claude/skills`, `~/.agents/skills`,
  `~/.gemini/config/skills`); see `README.md`. This repository is the source of
  truth: always edit skills here, never an installed copy.
- Always run the full offline test suite before finishing changes:
  ```bash
  python3 -B -m unittest discover -s tests -v
  ```
