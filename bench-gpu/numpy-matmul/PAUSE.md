# Performance checkpoint — operator-requested pause

Paused at the operator's request on 2026-11-01 Eastern Time. This is a saved
implementation checkpoint, not completion of the performance audit or benchmark
suite. Development and measurements stop after this checkpoint is pushed.
No release, version bump or publication is included.

## Saved implementation

- Application trapping range aliases and the WARN033 proof-consumer correction
  were committed in `a84c066390` (diagnostic consistency is not a runtime speedup).
- Rust tensor layout admission no longer allocates a stride vector. Dense
  multiplication admits buffers once and walks rows with checked chunks/zips,
  preserving ascending-k accumulation and separate multiplication/addition.
  Ordinary dense reads avoid duplicate logical bounds checks while retaining
  physical bounds, offset checks and custom-view behavior.
- Tensor `.get` uses stack coordinates only for provably safe nonnegative i64
  literals and satisfied array-length contracts. Other expressions retain their
  existing numeric-store and failure behavior.
- Ranged integer aliases are recognized as numeric during explicit conversion.
  Proven widening avoids redundant conversion checks; unsafe or unknown
  narrowing and wide intermediate expressions remain checked.
- Conversion range proofs now include reachable recovery values. Previously
  `source ↦ u8 ⊥ 200`, stored into `trapping<u8, 0 … 127>`, could print `200`
  instead of trapping. The compiled release reproducer changed from exit 0 and
  stdout `200` to exit 70 and empty stdout with the required outer-store trap.
  The fixture is `proof-probes/recovered_range_store.fab`; binary hashes and
  before/after outputs are saved in the receipts.
- A separate CPU-device/MIR parallel benchmark exercises existing @kernel,
  thread-lane and partition features. It checks the full last timed output,
  validates actual worker/workgroup coverage in a separate instrumented run,
  and leaves instrumentation out of timed runs.

These are application, diagnostic, backend and runtime implementations of
existing features. No grammar, arithmetic policy or Faber language change was
made. The earlier operator-review issue for optional BLAS/conformance changes
remains https://github.com/faberlang/radix/issues/23.

## Validation and known failures

Focused checks passed: 187 runtime tensor tests, 43 exact-range proof tests,
12 narrowing-conversion tests, 9 tensor-get emission tests, the outer-store
recovery regression, 16 warning tests, 40 flow-proof tests and 36 Python tests.
Formatting passed. The release compiler rebuild passed in 30.70 seconds.
Native proof output was `6`, `99`, `37` as expected.

The broader exact-integer emission group had 67 passes and one inherited
failure: `division_by_a_tensor_load_divisor_keeps_the_checked_store` expects a
`store::<i32>` spelling but receives the still-checking `fit::<i32>` spelling.
The same failure was reproduced by temporarily overlaying only the frozen
`5e294cccf6` numeric-emitter production files (`convert.rs` and
`exact_int_range.rs`), then restoring the owned edits. This was not a complete
checkout/build of the frozen branch. The assertion was not weakened.

Strict lint remains red: semantic 105 errors, Rust backend 15, runtime 117.
No primary error span intersects an added/modified line in the final diff
against the frozen baseline. This is a location-based scope check, not proof
that every lint diagnostic is independent of the change. Out-of-scope lint
cleanup was left untouched as requested. The full integration/release suites
were not rerun; this checkpoint makes no fully-green-tree claim.

Command results, selected logs, diagnostic locations and preliminary benchmark
records are under `receipts/pause-2026-11-01/`. Paths within those historical
records refer to the original worktree and target directory. They are not
portable artifact links. Benchmark source hashes describe the measured revision;
subsequent formatting and harness validation changes are not retroactively
claimed as measured.

## Preliminary parallel evidence

All measurements used the **release Faber host**, `target/release/faber`.
Native Rust application performance uses release application builds. The
secondary CPU-device route executes MIR kernels and is a different execution
path; these results must not be pooled with native Rust timings.

For the exploratory 64×16×64 case, one fresh process per configuration produced
approximately 38.15 ms (1 worker/1 partition), 19.95 ms (2/1), 10.54 ms (4/1)
and 10.71 ms (4/4). Each checked all 4,096 result elements. Power snapshots
recorded **AC before and after every diagnostic and measured process**. No
reserved quiet-host window was used. These preliminary samples do not satisfy
the planned repeated/interleaved benchmark pass.

A private-local cluster probe admitted six partitions/eighteen threads but
refused execution with `private_partition_facts_unproven` before any launch.
It produced zero completed logical calls and no matrix result. This is a
capability refusal, not a timing result. No remote workers or GPU slabs were
benchmarked. Reassigning a generic tensor return also exposed an existing MIR
destination-type mismatch; the working benchmark instead uses fresh bindings
and consumes the actual final timed tensor without recomputation.

## Resume frontier

1. Refresh and integrate `origin/main`, then revalidate affected code.
2. Run the native release worker-budget sweep (1, 2, 4, 8, 16) with full-output
   checks, AC/battery snapshots and recorded competing load.
3. Repeat/interleave the secondary CPU-device configurations with the required
   fresh-process sample count; keep execution paths and timing boundaries apart.
4. Resolve or route the generic-return/private-partition limitations before
   making cluster/slab performance claims. Preserve proof requirements.
5. Reconcile measured results and remaining audit findings before declaring
   the performance scope complete. Any proposed language change goes through
   an operator-review issue rather than implementation here.
