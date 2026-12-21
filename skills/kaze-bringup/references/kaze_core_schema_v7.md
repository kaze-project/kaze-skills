# `kaze-core` Schema v7 Contract Reference

Load this file **only** when `kaze-kit detect` reports `runtime = "kaze-core"`.
Always query `kaze-core contract --json` first for live schema version and builtins.

## Hard Runtime Invariants

1. **Manifest Topology**:
   - `buffers` kinds: `input`, `output`, `weight` (safetensors bindings), `source`, `workspace` (transient scratch), and `carry` (cross-step state).
   - **KV Page Table (`block_table`)**: MUST NOT set `"fill": "blocks"` (`"blocks"` is reserved for multi-rank batch prefix sums `i32[members+1]`).
   - **Static Hygiene**: Every declared buffer/state/op/kernel must be referenced, and buffers must be written before being read (`verify` fails closed on unused decls or read-before-write).
   - `states`: `bytes_per_token` (paged KV) and `bytes_per_seq` (recurrent/SSM/conv state slots).
   - `programs`: `derive` (startup weight prep), `prefill`, `decode`, and optional speculative `round`.
   - Single CUDA Graph multi-stream concurrency: use `Call.lane` (stream index) and `Call.after` (dependency lanes); verified statically for buffer hazard freedom by `verify`.
2. **Stateful Slot Contract (`line_table`)**:
   - Column stride is fixed at static **`max_seqs`** (NOT dynamic `seqs`): index as `line_table[layer * max_seqs + seq]`.
   - Slot **`0`** is permanently reserved as the null padding slot: every stateful write kernel MUST guard `if (line <= 0) return;`.
3. **Call Arguments & Expressions**:
   - Arithmetic expressions in `grid` may be written directly (`{"mul": ["tokens", 32]}`), while inside `call.args` they MUST be wrapped as `{"expr": {"mul": ["tokens", 32]}}`.
   - Concatenating `N` 0-D safetensors scalars yields shape `[N, 1]`.
4. **Logits Buffer & Sampling**:
   - Reserve `logits` strictly for the `[seqs, vocab]` primary output buffer (name auxiliary router/indexer/draft score buffers `*_scores`) and pass `--logits-buffer` when unambiguous selection is desired.
   - `Fill::Seed` is constant across decode steps: mix `seed` with logical token position (`Philox(seed, pos)`) inside sampling kernels for step independence and `rows = 1` vs `rows = R` equivalence.
   - Fixed round graph budget (`--rows R`): dynamic speculative trees allocate depth vs breadth inside static `R` slots.
5. **Memory, Determinism & Serving Hygiene**:
   - Always compile pure-source `.cu` via `scripts/build.py` (two-stage `-ptx` with `-Xcicc --orig_src_path_name,<relpath>` -> strip `.file` prefix -> `-cubin`) and verify offline via `kaze-core verify --check-abi --json` (`kaze-kit gate g0`).
   - Workload `[[sweep]]` tables accept only `groups`, `rows`, `chunk`, `context`, `weight` (never `seed`, `samples`, `iters`, `name`, or `program`; `Sweep` uses `deny_unknown_fields`). Set top-level `samples` (`12..=256`) and `seed`.
   - **Two-Stage Workload Calibration**: In Bringup (before production traffic), tailor `workloads/serve.toml` to the deployment role (Unified Serving: `groups` ladder + heterogeneous batch `context = [[...]]` + `chunk` grid; PD Prefill-only: `chunk` × multi-context grid; PD Decode-only: high-`groups` + speculative `rows` grid) and lock dual boundaries in `workloads/guard.toml` (max-context AND max-concurrency/heterogeneous limits). Once live traffic exists (`kaze-core serve --trace --trace-dir <dir>`), compile production-weighted `workloads/serve.toml` via `kaze-core workload --manifest <m> --trace <dir>/rank=0 --out workloads/serve.toml --json` (verifying `fidelity_pct`) before starting `kaze-optimize`.
   - Use `extern:cublaslt_*` and `extern:nccl_*` builtins before writing custom dense GEMM or collective kernels.
   - Never map `max_context` linearly into static `grid.y` (use SM-proportional grid-stride loops for 128K–1M contexts).
   - **Strict pre-image replay determinism**: `kaze-core bench` rejects any kernel whose parallel reduction/compaction order varies across replays (e.g., nondeterministic multi-warp `atomicAdd` compaction feeding float sums).
   - **Lock `max_seqs` before recording `.kaze/anchor/`**: Changing `max_seqs` later alters `cuBLASLt` tile selection and introduces a fixed non-zero KL floor across steps; finalize serving `max_seqs`/`max_context` before freezing the golden anchor.
