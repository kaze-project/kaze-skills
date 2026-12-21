# Session-Epoch Lifecycle & Outer Ralph Loop Guide

## Why Ralph Loop Lives on the OUTSIDE (Not Inside the Campaign Runner)

- Keeping one session alive for 6,000+ steps triggers ~19 compactions, heavy
  re-reads, and `edit_file` target mismatches.
- Suspending multiple 300K-context subagents overnight causes 30%–55% Cache-Bust
  token collapse on simultaneous wakeup.
- Placing the Ralph Loop on the **outside** turns every unattended iteration
  into a fresh, crisp **Bounded Epoch** reading `< 2 KB` of disk state.

## Optimal Epoch Granularity

End the current Epoch cleanly and run `kaze-kit campaign handoff` whenever ANY
of these triggers fires:
1. **Logical milestone completed**: 1–3 landed commits (~400–1,200 steps, 45–120m);
2. **Phase boundary**: Macro LHF -> Micro SOL, Decode CLOSED -> Prefill, Serve -> Batch1;
3. **Pre-long-GPU barrier**: before any `> 10m` unattended evaluation (full GSM8K / 1M sweep);
4. **Context ceiling**: `>= 1,500` steps or `>= 3–4` compactions;
5. **Overnight / idle boundary**: close ALL subagents inside the Epoch before sleeping.

## Anti-Amnesia & Three Safety Valves

1. **Deterministic Dead-Ends Ledger (`attempts.jsonl`)**: `kaze-kit campaign land`
   and `record-attempt` automatically log every rejected or falsified hypothesis.
   `kaze-kit campaign handoff` embeds the ledger + `scripts/gen/*.py` line counts
   directly into `handoff.md` so the next Epoch never retries failed ideas.
2. **WIP Patch Preservation (`wip/epoch_NNN.patch`)**: Uncommitted and staged
   edits (`git diff --binary HEAD`) are saved automatically at handoff so no
   coding progress is lost on step-cap or 429 stop.
3. **Circuit Breaker, Budget & Quota Hygiene**:
   - `kaze-kit campaign handoff` computes each epoch's landed commit count
     deterministically from `epoch_start_landed_count` (no manual `--epoch-landed`
     needed). `2` consecutive Epochs with `0` landed commits set
     `status = stopped_circuit_breaker` (`should_continue_ralph = false`).
   - Exceeding `budget_hours` sets `status = stopped_budget`.
   - HTTP 429 / auth exhaustion (`kaze-kit campaign handoff --quota-paused`) sets
     `status = paused_quota` cleanly; once quota recovers, resume with
     `kaze-kit campaign resume`.

## Minimal Outer Ralph Loop Invocation (Optional Headless Mode)

```bash
# Each outer Ralph turn starts a fresh session with one concise prompt:
# "Use kaze-optimize in this repo. Run `kaze-kit doctor && kaze-kit campaign status`,
#  read `.kaze/optimize/current/handoff.md`, execute 1 bounded Epoch (1-3 lands),
#  close all subagents, and finish with `kaze-kit campaign handoff`."
# Stop condition: `kaze-kit campaign status` reports `should_continue_ralph == false`.
```
