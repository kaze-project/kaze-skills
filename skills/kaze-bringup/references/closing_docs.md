# Closing Deliverables & Pitfall Taxonomy

Every mutating skill (`kaze-bringup`, `kaze-optimize`, `kaze-explore`) writes an
identical operational skeleton under `.kaze/<skill>/` (gitignored) and commits
only lightweight verified receipts under `results/`.

## Anti-Fabrication Rules

- Every latency, throughput, token count, KL, and accuracy number MUST come from
  a saved JSON receipt or `kaze-kit trace` output — zero estimated or rounded-up claims.
- Zero unfilled `<placeholder>`, `TODO`, or `TBD` tokens (enforced by
  `kaze-kit trace --mode <mode> --check-deliverables <dir>`).

## Mandatory Closing Files (under `.kaze/<skill>/`)

1. **`report.md`**: Concise executive table (baseline vs final metrics, key
   architectural choices, exact commands to reproduce, links to `results/*.json`).
2. **`pitfalls.md`**: Triaged from `pitfalls_inbox.md` with unified owner taxonomy:
   - `Runtime` (`kaze-core` / `kaze-edge` upstream PR candidate)
   - `Skills` (`kaze-skills` / `kaze-kit` rule or CLI gap)
   - `Template` (`kaze-core-template` / `kaze-edge-template` scaffold gap)
   - `Hardware-OS` (driver, SM ISA, NUMA, THP/buddyinfo, PCIe/NVMe quirk)
   - `Model-Eval` (checkpoint dtype/norm/RoPE/tap-point/dataset specifics)
3. **`trace.md` & `trace.json`**: Generated deterministically via `kaze-kit trace`
   reporting the 6 Agent Roofline Redline Metrics (`Active Coding Ratio`,
   `Lock Wait %`, `Reject Land Time %`, `Cache-Bust Tax %`, `Compaction Count`,
   `P99 Turn Output/Latency`). Pass `--web-export` to emit web-visualization JSON.
   Default harness transcript locations for `--transcript`:
   - Antigravity: `~/.gemini/antigravity/brain/<conversation-id>/.system_generated/logs/transcript.jsonl` (or `~/.gemini/antigravity-cli/brain/<conversation-id>/.system_generated/logs/transcript.jsonl` for CLI)
   - Claude Code: `~/.claude/projects/<project-slug>/<session-id>.jsonl`
   - Codex CLI: `~/.codex/sessions/<year>/<month>/<day>/rollout-*.jsonl`
4. *(Explore only)* **`pareto.md`**: Multi-dimensional trade-off matrix
   (speedup vs KL vs memory vs `mean_accept_len`) including all falsified `NO-GO`
   entries from `attempts.jsonl`.
