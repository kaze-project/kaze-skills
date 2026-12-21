# Algorithmic Exploration & Coupled Integration (`kaze-explore`)

![kaze-explore Governing Equation, 4 Parallel Tracks, and Coupled Integration](./assets/explore_topology.svg)

Once `kaze-optimize` saturates the hardware Roofline under a fixed algorithm (residual recoverable gain `< 5%`), better kernel micro-optimizations yield diminishing returns. To push throughput further, **`kaze-explore`** changes the governing inference equation itself—safely off `main`, with fast scientific falsification and rigorous cross-feature integration.

---

## 1. Motivation: Why Explore Must Be Separate from Optimize

| Dimension | `kaze-optimize` (`main`) | `kaze-explore` (`explore/*` -> `integrate/*`) |
| --- | --- | --- |
| **Objective** | Single-axis monotonic speedup at fixed algorithm & precision | Multi-dimensional **Pareto frontier** (TPS vs. KL/Accuracy vs. Memory vs. `mean_accept_len`) |
| **Success Rate** | High (~60–80% of NCU-guided micro edits improve speed) | High attrition (**~70% of algorithmic ideas should die cheaply in Phase 1**) |
| **Git Policy** | Monotonic `ff-only` directly onto `main` | **Zero direct edits to `main`**; isolated parallel track branches + dedicated integration branch |
| **Reversibility** | Clean atomic git commits | Mandatory runtime/CLI rollback switch (`--<feature> none`) reproducing exact `M0` output |
| **Truth Anchor** | Frozen `.kaze/anchor/` from Bringup | Same immutable `.kaze/anchor/` (prevents compounding silent accuracy drift) |

Separating `kaze-explore` from `kaze-optimize` keeps `main` permanently clean, fast, and reproducible while giving agents freedom to test bold algorithmic ideas in parallel.

---

## 2. First-Principles Insight: Why Exactly 4 Orthogonal Tracks?

Every autoregressive or speculative inference step is governed by one physical equation (Figure 3a):

$$\text{TPS} = \frac{B \cdot \text{AL}}{\max\left(\dfrac{\text{Bytes}_{\text{weight}} + \text{Bytes}_{\text{KV}} + \text{Bytes}_{\text{state}}}{B_{\text{mem}}},\;\dfrac{\text{Active FLOPs}}{F_{\text{comp}}},\;T_{\text{comm}} + T_{\text{sync}} - T_{\text{overlap}}\right)}$$

With hardware limits ($B_{\text{mem}}, F_{\text{comp}}$) already saturated by `kaze-optimize`, **there are mathematically only 4 orthogonal physical levers** that move the Roofline:

| Track Branch | Physical Lever | Term Moved | Representative Directions |
| --- | --- | --- | --- |
| **`explore/compression`** | **Bits / element $\downarrow$** | Shrinks $\text{Bytes}_{\text{weight}}, \text{Bytes}_{\text{KV}}, \text{Bytes}_{\text{state}}$ | Residual-topology mixed precision (`FP6`/`INT4` with critical layers preserved), asymmetric KV (`k8v4`, sink protection) |
| **`explore/speculation`** | **Tokens / step $\uparrow$** | Raises numerator $\text{AL}$ at fixed step budget | Fixed-budget dynamic speculative trees, causal adaptive cutoff `d_active_k`, Top-16 residual rejection sampling, draft-free self-speculation |
| **`explore/sparsity`** | **Active elements $\downarrow$** | Cuts active $\text{Bytes}$ and $\text{Active FLOPs}$ | Adaptive MoE Top-K expert pruning, dynamic long-context KV page sparsity, vocab tail pruning |
| **`explore/topology`** | **Overlap & reuse $\uparrow$** | Maximizes $T_{\text{overlap}}$ & shrinks $T_{\text{comm}} + T_{\text{sync}}$ | Single-graph multi-stream overlap (`Call.lane`/`Call.after`, `memop _v2`), TP/EP/PP topology search, periodic recurrent prefix checkpoints, dynamic VMM eviction policies |

Every algorithmic idea maps cleanly onto one of these 4 tracks—zero overlap, zero blind spots.

---

## 3. Two-Stage Workflow: Parallel Tracks -> Coupled Integration

The natural lifecycle of `kaze-explore` has two sequential stages (Figure 3b), branching from the Roofline-saturated baseline on `main` (`M0*`, shown as `M0` in Figure 3 for brevity) and preserving **both** every individual `explore/<topic>` branch **and** the combined `integrate/<combo>` branch:

```mermaid
flowchart LR
    M0["main @ M0*<br/>Saturated Baseline + .kaze/anchor/"]
    M0 --> T1["explore/compression<br/>Ph1 Falsify -> Ph2 Pareto"]
    M0 --> T2["explore/speculation<br/>Ph1 Falsify -> Ph2 Pareto"]
    M0 --> T3["explore/sparsity<br/>Ph1 Falsify -> Ph2 Pareto"]
    M0 --> T4["explore/topology<br/>Ph1 Falsify -> Ph2 Pareto"]

    T1 -->|preserved branch| T1P["results/explore/compression/"]
    T2 -->|preserved branch| T2P["results/explore/speculation/"]
    T3 -->|preserved branch| T3P["results/explore/sparsity/"]
    T4 -->|preserved branch| T4P["results/explore/topology/"]

    T1 -->|replay #1| INT["integrate/&lt;combo&gt;<br/>4-Way Ablation (M0 / A / B / A+B)<br/>Coupling Audit · Full G0–G6"]
    T2 -->|replay #2| INT
    T3 -.->|replay #3| INT
    T4 -.->|replay #4| INT

    INT -->|Human PR| M1["main @ M1<br/>New Ceiling -> Re-enter kaze-optimize"]
```

### Stage 1: Parallel Track Exploration (`explore/<topic>`)

1. **Isolation Setup**: Create 1 to 4 independent track branches from shared saturated baseline `main @ M0*`:
   ```bash
   kaze-kit explore init --topic compression --master-baseline-kl 0.0002
   kaze-kit explore init --topic speculation --master-baseline-kl 0.0002
   ```
   Each track gets its own git worktree at `.kaze/explore/<topic>/worktree/`, leaving `main` completely untouched.
2. **Phase 1 — Cheap Scientific Falsification (Prune ~70% `NO-GO` Early)**:
   Never write full production manifests before proving the math on real checkpoint data:
   - Run fast offline probes (bit-exact `mode=0`-verified fake-quant sensitivity sweeps, real-routing speculative tree simulators, router tail distribution audits, `nsys` overlap ceiling estimates) and cold-DRAM primitive microbenchmarks.
   - Log every falsified hypothesis deterministically via `kaze-kit explore record-attempt --topic <topic> --hypothesis "<h>" --outcome no-go --reason "<r>"`.
3. **Phase 2 — Candidate Matrix & Pareto Verification**:
   - Implement 2–3 Pareto operating points (conservative / balanced / aggressive) behind a reversible switch (`--<feature> none|off` reproducing exact `M0`).
   - Run the full G0–G6 verification funnel (`kaze-kit gate` `g0` / `g1` / `g2` / `g4` / `g5` + L2/L3) against the original `.kaze/anchor/`.
   - Commit compact receipts on `explore/<topic>` under `results/explore/<topic>/{pareto.json,bench.json,eval.json,report.md}` and verify deliverables via `kaze-kit trace --mode explore --check-deliverables .kaze/explore/<topic>`. **Keep every `explore/<topic>` branch intact** as clean single-lever evidence.

### Stage 2: Coupled Multi-Track Integration (`integrate/<combo>`)

Once 2+ parallel `explore/<topic>` branches succeed independently against `M0`, combine the winners onto a dedicated integration branch—**keeping all individual `explore/<topic>` branches AND the combined `integrate/<combo>` branch preserved**:

```bash
kaze-kit explore integrate-init --combo compression-speculation --master-baseline-kl 0.0002
```

#### Why Integration Is NOT a Naive `git merge`
Independent algorithmic wins interact physically when combined:
- **Compression <-> Speculation**: Aggressive low-bit target quantization can slightly shift output logits and reduce draft `mean_accept_len` (potentially wiping out the bandwidth speedup!).
- **Compression <-> Topology**: Shrinking dense GEMM memory traffic changes bus contention and can amplify—or invert—multi-stream overlap gains.
- **Sparsity <-> Speculation**: Adaptive expert pruning changes expert activation patterns across speculative tree sibling tokens.

Therefore Stage 2 enforces three mandatory safeguards on `integrate/<combo>`:
1. **Dependency-Ordered Clean Replay from `M0`**: Replay atomic commits in physical dependency order:
   **1. Compression (storage/bits) -> 2. Speculation (control flow) -> 3. Sparsity (active subset) -> 4. Topology (streams/lanes)**.
2. **Mandatory 4-Way Coupling Ablation (`M0` vs. `A` vs. `B` vs. `A+B`)**: Prove genuine compounding (`1 + 1 >= 2`, or quantify exact trade-offs) across TPS, KL vs. original `.kaze/anchor/`, L2 accuracy, `mean_accept_len`, and memory footprint—and verify that flipping all `--<feature> none` flags reproduces exact `M0`.
3. **Human PR Promotion & Spiral Closure**: Commit `results/integrate/<combo>/{ablation.json,bench.json,eval.json,report.md}`, verify closing deliverables via `kaze-kit trace --mode integrate --check-deliverables .kaze/integrate/<combo>`, and present `integrate/<combo>` for human PR review into `main` (`M1`). Once merged, if the new algorithmic baseline opens `>= 5%` hardware SOL headroom, spiral back into **`kaze-optimize`**.
