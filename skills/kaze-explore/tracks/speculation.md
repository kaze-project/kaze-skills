# Explore Track 2: Speculation (`explore/speculation`)

**Physical Lever 2**: Increase accepted tokens per forward pass ($\text{AL} \uparrow$) without inflating active weight reads ($\text{Bytes}_{\text{weight}}$) or `T_round`.

## Governing Equation & MoE Verification Physics

$$
\text{TPS} = \frac{\text{AL}}{T_{\text{draft}} + T_{\text{verify}}(M)}
$$

- On **dense** models, widening verification width $M$ amortizes streamed weights cheaply.
- On **fine-grained sparse MoEs** ($E$ experts, top-$k$), verifying $m$ tokens activates

  $$
  E_{\text{active}}(m) \approx E \left(1 - \left(\frac{E - k}{E}\right)^m\right)
  $$
  unique experts per layer—naively widening $M$ often slows net TPS!
- **Lock the Verification Budget, Branch & Prune Inside It**:
  1. Reassign low-confidence linear tail slots into shallow sibling forks within
     a fixed single-CUDA-Graph budget `M` (siblings share prefix hidden states
     and activate *fewer* unique experts -> double win: $\text{AL} \uparrow$ AND $E_{\text{active}} \downarrow$!).
  2. **Causal Adaptive Cutoff (`d_active_k`)**: Compute optimal verify length
     $m^* \in \{1..M\}$ directly on GPU inside the same CUDA Graph with zero host
     sync; under $T > 0$, enforce a strictly causal stopping rule (never peeking
     at sampled token $d_l$) so rejection sampling stays mathematically lossless.
  3. **Top-16 Residual Rejection Sampling**: Under stochastic sampling ($T > 0$),
     upgrade from Exact-Match to standard Leviathan/SpecInfer residual rejection
     sampling (verifying `Fill::Seed` mixed with logical position `P + depth[i]`
     and Monte Carlo TVD / $\chi^2$ parity).
  4. **Draft-Free Speculation**: When no trained draft weights exist, evaluate
     n-gram / prompt-lookup / self-speculative drafting for structured & code traffic.

## Phase 1: Real-Checkpoint Telemetry Simulation (Falsify First)

1. Log real trajectories across `T = 0.0`, `0.6`, `0.8`, `1.0` (draft Top-K probs,
   target distributions, authentic MoE expert routing sets).
2. Simulate exact `AL`, unique active experts $E_{\text{active}}$, and net TPS across
   candidate widths, tree shapes, and causal cutoff thresholds; prune every losing
   configuration to `attempts.jsonl` as `NO-GO` before writing verify kernels.

## Phase 2: Production Round Kernels & Lossless Verification

1. Keep a reversible baseline program or manifest. On edge, use `--spec-objective algorithm` for `gate g4` or `campaign init`. Require `natural` acceptance on held-out prompts, compare `effective_tok_s` and check real trajectories. Forced lengths hold acceptance constant and cannot measure this track's gain. Exclude `raw_verify` from both workloads.
2. Verify L0 rollback + null-slot isolation + $\chi^2$ / TVD stochastic parity,
   `<bin> test logits check --rows R`, `--screen-first` ABBA, and real L2
   `mean_accept_len` + `effective_tok_s` across both `T = 0` and `T > 0`.
