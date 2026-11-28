# DB0 feasibility probes

Run from the repository root with a compiler built from this worktree:

```text
cargo build -p faber
python3 workloads/db-hardening/probes/run.py --faber target/debug/faber
```

The verifier runs native ownership and scheduler tests, the strict current
language/generated-Rust baseline, and runner cursor/sentinel checks. Each
subprocess has a timeout. Expected feature refusals must match a named
identity; a parse error, timeout or unrelated failure does not pass.

- `resource-owner/`: safe SQLite ownership, incremental owned rows, cleanup,
  prepared reuse/rollback and separate WAL reader/writer. Rust-only prototype.
- `parallel-window/`: the existing CPU worker pool, bounded submissions,
  worker-count equivalence and actual overlap. Rust-only row transforms.
- `language/`: current Faber cursor behavior, typed-row and host/kernel lane
  gaps, plus generated native source inspection.
- `report.json`: aggregate command receipt, source revision and compiler hash.

See the per-probe receipts for known limits. These are feasibility proofs,
not Faber database support, parallel Faber record execution, crash recovery,
large-run RSS bounds, GPU support or performance acceptance. Product code is
unchanged. Native statement/guard lifetime and language scope cleanup must be
connected by DB1/DB2/DB5; DB6 must execute actual compiled Faber transforms.
