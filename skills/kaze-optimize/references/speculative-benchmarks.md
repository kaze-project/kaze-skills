# Speculative benchmarks for `kaze-edge`

Use the same ordered GPUs, manifest and calibrated machine inventory that produced
the trace. Keep the trace-derived serving objective and the regression guard fixed
throughout a campaign. Inspect `dropped`, `fidelity_pct` and the emitted scenarios.

## System tuning

For kernel, memory and runtime changes, use `--spec-objective system` (default).
Compile exact traces directly, without collecting prompts.

```bash
kaze-edge workload --manifest <m> --machine <machine> --trace <dir> --out workloads/serve.toml --json
```

- `rows = K` counts verification positions including the seed. Forced replay
  advances each sequence by 1 through K tokens. The trace supplies a distribution
  when all lengths are available, otherwise a sequence-weighted mean from exact totals.
- For a controlled experiment or an older batched trace with only a truncated
  mean, use `--mean-accept-length <n>` or `--accept-length-probs <p1,...,pK>`.
  An integer mean fixes the length. A fractional mean mixes adjacent lengths.
  Probabilities are ordered from 1 through K and sum to one. Choose one option
  that fits every speculative bucket. `--acceptance-seed <u32>` defaults to zero.
- For hand-written TOML use `acceptance = "forced"`, explicit `rows`, and one of
  `mean_accept_length` or `accept_length_probs`. Omit prompts. Match
  `acceptance_seed` and check realized `mean_forced_tokens` on both ABBA sides.
- Compare `simulated_tok_s` within `timing_scope = "draft_verify"`. State and
  prefix restoration happen outside the timer. Synthetic inputs may change
  routing and cache reuse. Validate actual serving separately on held-out traffic.

## Algorithm changes

For draft selection, verification policy or acceptance changes, use
`--spec-objective algorithm` with `campaign init` or standalone `gate g4`.
The serving workload needs a positive-weight natural speculative scenario.
Use only natural or non-speculative scenarios in the guard.

```bash
kaze-edge workload --manifest <m> --machine <machine> --trace <dir> --spec-tokens <ids.json> --out workloads/serve.toml --json
```

The compiler embeds a prefix of the shareable unsigned ID array. Only natural
replay needs `max(context - K, 1)` IDs per bucket. For hand-written scenarios use
`acceptance = "natural"` with `tokens` or `prompt`. Do not supply a calibration.
Vary representative prompts across scenarios and reserve independent prompts for
evaluation. Compare `effective_tok_s` and measured `mean_accepted_tokens`.
Check live acceptance as total accepted tokens divided by total speculative
rounds. A fixed-prefix microbenchmark alone cannot establish production quality.

## Guard and diagnostics

Pin positive weights for long context, maximum feasible batch and their combination
when supported. Each weighted edge guard must meet the regression limit, in addition
to the aggregate. The gate checks the scenario set, geometry, weights and both sides'
speculative metrics. Inspect `guard_regressions` for per-scenario deltas, spread
and coefficients of variation. If identical builds also exceed the threshold,
stabilize the measurement setup and re-establish a baseline before tuning.
A new objective requires a new campaign.

`--spec-acceptance raw_verify` reports `verify_tok_s` only. Use this to isolate
verification cost outside the campaign. G4 rejects `raw_verify` in either workload.
