# DB0 language probe receipt

**Source:** `radix` worktree `spike/db-hardening`, commit
`5c8600b2e63c1b153cbffc24af29e6d920462cdb` (delivery-spec commit), 2026-10-30.
**Binary:** `/home/user/work/faberlang/worktrees/db-hardening/target/debug/faber`,
built from this worktree. The parent cold build finished in 61.21 seconds.
**Scope:** language/cursor/lane feasibility only. No database provider or
production source was changed.

## Commands and results

`python3 workloads/db-hardening/probes/language/run.py --faber
target/debug/faber` ran ten checks, each with a 30-second timeout. The runner
record is [report.json](report.json). Individual checks completed in 0.044–0.113
seconds.

| Case | Result | Observed identity or evidence |
| --- | --- | --- |
| Direct generator walk | check 0; run 0, output `3` | A synchronous host cursor can be consumed and stopped with `break`. |
| Early function return | check 0; run 0, output `3` | Returning from a host cursor consumer is accepted. |
| Failable generator | check 0; run 0, output `0`, `1`, `2`, `injected-row-error` | A failable synchronous generator propagates a mid-stream error through `do/catch`; no post-error yield occurs. |
| Failable generator method | check 0; run 0, output `0`, `1`, `2`, `method-row-error` | A failable method generator propagates its mid-stream error on the runner. |
| Failable imported generator | package check 0; run 0, output `0`, `1`, `2` | The imported failable generator stops after the prefix but does not deliver `imported-row-error` on the runner; this is an observed import/error-channel gap. |
| Failable stored local | check 0; run 0, output `0`, `1`, `2` | Conversion to stored `iterator<int>` stops at the prefix without delivering `local-row-error`; this is an observed materialization/error-channel gap. |
| Generator method | check 0; run 0, output `6` | A generator returned by a class method is accepted and consumed. |
| Imported generator | package check 0; run 0, output `10` | A cursor producer can cross a module import boundary. |
| `series<Movement>` / `census<Movement>` | check 65 | `SEM008:series_params`; `SEM008:missing_resolved_type_alias`; `SEM008:type_name_not_type`. Bare `series` is the only current SQL-row type; parameterized row/results are not implemented. The latter two are an internal-diagnostic quality finding in the census-shaped follow-on. |
| Pure numeric lane | check 0; `check --lower` 0 | `@ kernel` plus `for from tensor at [...] thread lane` is accepted and lowers for the numeric tensor shape. |
| Row lane | check 65 | `SEM008:nucleum_host_type` for a `Row` carrying `string`/nullable text, plus `SEM008:nucleum_trapping_store` for the `i32` output. The source row also carries `d64`; the row lane fails at the host-heap field boundary before it can be a supported lane value. |
| Effectful lane | check 65 | `SEM008:nucleum_host_effect` at `print`: kernel bodies cannot perform console/host effects. |
| Host list lane | check 65 | Both `list<int>` and `list<Row>` ordinary host functions using the same `thread lane` syntax fail with `SEM010:filum_independence_unproven` / `unknown_storage_identity`. The existing independence proof does not identify list storage, including a list of database-like rows. |
| Host tensor lane | check 0; generated Rust build 6.84 s; run 0, output `[2.0, 4.0, 6.0, 8.0]` | The same `thread lane` syntax is accepted over a tensor in an ordinary host function, but emitted Rust is still a serial range loop with no worker spawn or parallel iterator. |

For the pure lane, `faber build -t rust -o
workloads/db-hardening/probes/language/rust-out-1 .../lane_pure.fab` completed
in 7.04 seconds. Generated Rust contains a normal serial range loop:

```text
for l_i in 0i64..d0[0] {
    let l_value = t0.index_get(&[l_i]);
    (*p_dst).index_set(&[(l_i) as i64], l_value * 2.0);
}
```

The generated source contains no worker spawn, parallel iterator, or lane
dispatcher. Running the generated binary printed `[2.0, 4.0, 6.0, 8.0]`.
This proves source admission and generated-Rust correctness for a numeric
lane, not CPU parallel execution. The generated build pulled the standalone
runtime from the configured Faber cache; this is a compiler output receipt, not
a change to that runtime.

## Generated Rust cursor paths

`python3 .../run.py --faber target/debug/faber --rust` is reproducible and
verifies all expected outcomes. The successful generated-Rust cases are:

| Case | Build/run | Generated path |
| --- | --- | --- |
| Direct generator | build and run; `3` | Direct loop calls `numbers__faber_lazy()` and pulls a `faber::Gen`. |
| Method generator | build and run; `6` | The class has `rows__faber_lazy()` plus a materializing `rows()` wrapper; the direct loop uses the lazy method. |
| Imported generator | build and run; `10` | The imported module emits a lazy `rows__faber_lazy()` and a materializing wrapper; the direct loop uses the lazy path. |
| Local iterator | build and run; `10` | `let iterator<int> stream ← numbers(5) ↦ iterator<int>` materializes `numbers(5)` to `Vec<i64>` before the local loop. This is the concrete stored-cursor materialization boundary. |
| Sentinel | build and run; `producer-0`, `consumer-0` | `producer-1` is absent after `break`, proving the direct loop pulls one item before exhaustion. |
| Failable generator | build rejected in codegen | `CODEGEN001:rust_failable_generator_unsupported`: a failable sync generator cannot yet lower to a lazy Rust iterator. This is an actual target limitation, not a parse failure. |
| Failable method/imported/stored variants | build rejected in codegen | Each independently reports `CODEGEN001:rust_failable_generator_unsupported` at codegen (method `rows`, imported `rows`, stored-local `numbers`). The rejection is consistent across call shape. |

The successful generated builds took about 11.1 seconds each on the first
parallel run (incremental reruns are about 0.1 seconds); the standalone Rust
lane build took 6.84 seconds. The generated Rust output directories are local
build products and are not part of the source receipt.

## Contract consequences

1. **Cursor surface:** direct and method-produced failable generators deliver
   mid-stream errors on the runner. Imported and stored-local failable variants
   are accepted by semantic checking but stop after the yielded prefix without
   delivering their error. Generated Rust rejects all failable sync generator
   variants at `CODEGEN001:rust_failable_generator_unsupported` in codegen.
   DB5 can reuse the direct consumer shape, but the provider must add an owning
   statement/connection resource and an error identity. These probes cannot
   observe destructor/statement cleanup because no database resource exists
   yet; cleanup remains a DB1/DB2 proof obligation.
2. **Typed rows:** `series<S>` and `census<S>` are not current runtime types.
   The typed relational path must add them before a database cursor can expose
   schema-admitted rows. Preserve bare dynamic `series` as a separate
   compatibility type while adding the typed path.
3. **Parallel records:** the ordinary host `thread lane` syntax is parsed, but
   `list<int>` and `list<Row>` fail the existing independence proof with
   `unknown_storage_identity`; tensor lanes are accepted but emit serial Rust.
   Kernel rows additionally reject text/nullable fields as host types. The
   first parallel database transform should therefore extend the existing
   independence/storage proof and CPU worker scheduling for bounded owned host
   batches, while keeping DB handles and effects out of worker closures. It
   should reuse the source loop shape if possible, but must not call this
   `thread lane` support until an execution-overlap proof exists.
   The current proof and lowering seams are
   `crates/radix-semantic/src/passes/filum_independence.rs` and
   `crates/radix-hir-rust/src/expr/control/iteration.rs`; they are the first
   implementation seams to inspect for a bounded host-row extension.
4. **Error/order semantics:** the failable cursor’s consumer already stops at
   the first thrown row. A parallel adapter must retain the lowest input-row
   failure and ordered combination semantics rather than choosing whichever
   worker reports first.
5. **No cleanup inference:** neither `break` nor early return provides evidence
   that a native cursor closes. DB2 needs an explicit resource carrier/close
   contract and lifecycle tests for normal exhaustion, early break, return,
   and error.

## Limits

These checks do not establish database ABI, native SQLite ownership,
typed-row admission, CPU overlap, or memory bounds. The generated `rust-out-*`
and `rust-runs/` directories are local build output and are intentionally
outside the receipt's source scope; stage only the probe sources, runner,
report and this receipt.
