# DB0 language and lane probes

These probes are source-only feasibility evidence for DB0. They do not add a
database API or change compiler/runtime behavior. Run them with the `faber`
binary built from this worktree; an installed binary is not evidence.

The cursor probes establish the current lazy-generator surface and the places
where failable iteration, early exit, imports, and methods need a provider
cursor to survive. The lane probes establish the current device-lane boundary:
the accepted pure tensor case, and the records/text/nullable/decimal/effectful
shapes that must be measured rather than assumed to work.

`run.py` declares the expected exit and diagnostic identities for every case.
It exits nonzero if a red case succeeds, a green case fails, a timeout occurs,
or a required identity is absent. This prevents parse failures from being
mistaken for target-feature findings.

## Commands

```text
python3 workloads/db-hardening/probes/language/run.py \
  --faber target/debug/faber

python3 workloads/db-hardening/probes/language/run.py \
  --faber target/debug/faber --rust

python3 workloads/db-hardening/probes/language/run.py \
  --faber target/debug/faber --run --rust
```

The default runner invokes only `faber check` and, for the pure lane case,
`faber check --lower`. `--rust` adds generated-Rust builds and executable runs
under the local `rust-runs/` directory, with a 60-second build timeout and a
30-second run timeout. `--run` adds exact runner-output checks for direct,
method, imported and stored-local failable cursors. It writes `report.json`
beside this file. It does not contact a database. Keep generated build products
out of commits.

## Probe map

| Probe | Purpose |
| --- | --- |
| `cursor_direct.fab` | Direct synchronous generator iteration with a host `break`. |
| `cursor_return.fab` | Early function return from a host cursor walk. |
| `cursor_failable.fab` | Failable synchronous generator and mid-stream error handling. |
| `cursor_failable_method.fab` | Failable generator returned by a class method. |
| `cursor_failable_imported/` | Failable generator across a module import. |
| `cursor_failable_local.fab` | Failable generator converted to a stored `iterator<int>`. |
| `cursor_method.fab` | Generator returned by a class method. |
| `cursor_local.fab` | Explicit local `cursor<int>` storage before iteration. |
| `cursor_sentinel.fab` | Producer/consumer print ordering proves first item arrives before exhaustion. |
| `cursor_imported/` | Cursor producer in one module, consumer in another module. |
| `series_typed.fab` | Current `series<S>` / `census<S>` type boundary. |
| `lane_pure.fab` | Accepted source-shaped CPU/device lane loop over numeric tensors. |
| `lane_row.fab` | Database-like row value with text, nullable text and `d64`. |
| `lane_effect.fab` | Effectful kernel body and host capture shape. |
| `lane_host_numeric.fab` | Ordinary host function using `thread lane` over `list<int>`. |
| `lane_host_row.fab` | Ordinary host function using `thread lane` over `list<Row>`. |
| `lane_host_tensor.fab` | Ordinary host function using `thread lane` over a tensor. |

The lane probes intentionally do not claim that `thread lane` means CPU
parallelism. Lowering is a separate receipt: a source loop can be admitted and
still run through a serial reference or a device dispatcher. The DB0 contract
must therefore add an execution-overlap proof before promising record lanes.
