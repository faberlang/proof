# Row-start hoist candidate

The package is `candidates/hoist/`, named `integer-dot-hoist-candidate`. Its
Faber source is copied from the original scenario package. The only computation
change binds `let int row_start ← length + row * length` once per row and indexes
`values[row_start + col]`. The original per-element `(i32 ↦ i64) * (i32 ↦ i64)`
expression and int64 accumulator/output behavior are unchanged. The fixture has
positive dimensions and in-range row/column binders, so the index expression is
equivalent without relaxing numeric or bounds semantics.

## Check and build

Integrated hub source: `569b9ab67f`.

Compiler: `target/release/faber`, version `1.18.1`, SHA256
`ecccb33a64c2f581dde283210e999c9f99ce6f61ccaafe1d4052d920db87630e`.

- `target/release/faber check bench-gpu/numba-integer-dot/candidates/hoist --target rust` — pass.
- The pinned Python `build-rust` command passed with the helper's 180-second build cap.
- Build receipt: `target/performance/numba-integer-dot/rust-build/1793574333768362000/receipt.json`.
- Artifact: `target/performance/numba-integer-dot/rust-build/1793574333768362000/source/target/release/integer-dot-hoist-candidate`.
- Artifact SHA256: `3ecf4e81c4107ff9c546569c80f9e592feebd272e0c91e6891a2aa957befd530`.

Exact build command from the checkout root:

```sh
target/performance/numba-integer-dot/venv/bin/python bench-gpu/numba-integer-dot/build-rust --package bench-gpu/numba-integer-dot/candidates/hoist
```

The build helper recorded compiler SHA, source tree SHA, generated Rust hashes,
and artifact SHA in its receipt.

## Smoke correctness

One smoke execution used `windows=0`; no workload timing samples or benchmarks
were collected. The independent arbitrary-precision oracle accepted all four
outputs.

```sh
timeout 30 target/performance/numba-integer-dot/rust-build/1793574333768362000/source/target/release/integer-dot-hoist-candidate /home/user/work/faberlang/worktrees/perf-numba-integer-dot/bench-gpu/numba-integer-dot/evidence/2026-11-01-smoke/input.txt 0 > target/performance/numba-integer-dot/rust-build/1793574333768362000/hoist-smoke.stdout 2> target/performance/numba-integer-dot/rust-build/1793574333768362000/hoist-smoke.stderr
PYTHONDONTWRITEBYTECODE=1 target/performance/numba-integer-dot/venv/bin/python -c 'import sys; sys.path.insert(0,"bench-gpu/numba-integer-dot"); from check import check; print(check("bench-gpu/numba-integer-dot/evidence/2026-11-01-smoke/input.txt", "target/performance/numba-integer-dot/rust-build/1793574333768362000/hoist-smoke.stdout"))'
```

The oracle command printed `4`.

Parent selection trial (AC throughout): two Rust processes, three warm windows
each, independent complete output validation. Median 214,771 ns at medium. The
original source's Rust trial was faster, so this candidate is retained and rejected,
not copied into the primary package. See PROFILING.md and retained trial receipts.
