# Counted list-fill microbenchmark

`case.toml` (`[perf]`) compares a release Faber counted append loop with a native Rust
bulk-zero-fill baseline. Both return every element so the output checker can
verify the complete all-zero result. This focused comparison is distinct from
the historical `bench.rs` timing study and is not a production Python workload.

Run from the repository root:

```sh
faber perf bench-gpu/list-fill --size smoke
```

The manifest uses smoke=256, medium=65,536 and large=1,000,000 values. The
baseline is built by the idempotent setup adapter into the runner's TMPDIR
scratch; no generated binary is kept in the worktree.
