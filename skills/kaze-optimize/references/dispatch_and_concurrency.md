# Dynamic Concurrency, Async Land & File-Disjointness Guide

## 1. Queueing-Theory Concurrency Law

For a worker with non-GPU work $T_{\text{think}}$ (LLM reasoning, NCU review,
editing, compiling, `static-audit`) and serialized GPU work $T_{\text{gpu}}$
(local test + amortized `land`), optimal single-GPU concurrency is:

$$
N_{\text{opt}} \approx 1 + \frac{T_{\text{think}}}{T_{\text{gpu}}}
$$

Exceeding $N_{\text{opt}}$ causes queue wait to exceed Prompt Cache TTL (5–15m),
triggering 200K–400K uncached input cache-bust avalanches on every wakeup.

| Regime | Allowed Lanes | Rule |
| --- | --- | --- |
| **`G = 1` · Macro / `#1 op >= 30%` / `T_land > 4m`** | **`1` GPU** (+ max `1` pure-CPU) | Strict **Solo-First** (`kaze-kit campaign prepare-lane` enforces `top_op_share >= 30%` or `median_land_min > 4m`; `roofline` flags `#1 op > 50%` as `SOLO_FIRST_DOMINANT_OP`). Use **`kaze-kit campaign land --bg`** to overlap GPU G3–G4 landing with read-only planning of Hypothesis $k+1$. |
| **`G = 1` · Disjoint Micro (`< 30%` each) & `T_land <= 4m`** | **Max `2` GPU + `1` pure-CPU** | Each lane runs in its own `prepare-lane` shared clone with `kaze-kit lock --peek`. Lock wait stays `< 3m < Cache TTL`. |
| **`G >= 2` (Multi-GPU)** | **Up to `G` GPU lanes** | Pin each lane to a distinct physical GPU (`G-1` worker GPUs + `1` dedicated land GPU, or `G` shared when `T_land <= 3m`). |

## 2. Strict File Disjointness & Modular `scripts/gen/`

- Concurrent lanes MUST NEVER own overlapping files (`prepare-lane --own <f1> --own <f2>`
  repeats `--own` per path and fails closed on overlap; `land` re-verifies ownership).
- After a landing or rejection on `main`, synchronize the lane cleanly with
  `kaze-kit campaign sync-lane --lane <name>` before starting the next commit so
  rebased or rejected commits are never replayed.
- Because templates split manifest generation into modular `scripts/gen/ops_*.py`,
  each lane owns ONLY its `kernels/<mod>` + `scripts/gen/ops_<mod>.py` (~300L
  instead of a 4,500L monolith -> -85% onboarding tokens & near-zero merge conflicts).
- Never touch `kernels.lock.json` during active optimization (`check.py --mode dev`).
- Workers NEVER run redundant full `e2e-logits` or full `guard` sweeps locally:
  run fast L0 + `static-audit` + 1-pair local check, submit, and let authoritative
  `kaze-kit campaign land` execute G0 -> G2 -> G3/G4 once.
- On `kaze-edge` and UMA hosts, timed CPU microbenchmarks MUST hold
  `kaze-kit lock --gpu 0 --host-bench` to avoid polluting concurrent GPU ABBA.
