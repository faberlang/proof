# Heat2d bulk output candidate

This candidate copies `faber-flat/` and changes only final-field materialization:
it explicitly converts the full `list<i32>` field to `list<int>`, then joins
that list onto the result with `extend`. The field recurrence, fused step sums,
CLI, allocation/reset, output order and timing boundary stay the same. The
conversion and list extension are inside the existing timed solve.

The candidate checks whether bulk conversion and list joining give the compiler
room to widen and append more efficiently than one checked indexed read and one
append per field cell. No speedup is claimed until a later measurement.

The current generated Rust consumes the field into a mapped `Vec<i64>` for the
conversion. `extend` then lowers through `widened.iter().cloned().collect()`
before extending the output vector. That extra collection is visible in this
build; generated code inspection does not establish whether optimization removes
its cost.

The source follows the live English `extende` exemplar (`extend`) and the
collection conversion surface. Run from the checkout root:

```sh
mkdir -p target/heat2d/bulk-package/src
cp bench-gpu/numba-heat2d/faber-bulk/faber.toml target/heat2d/bulk-package/faber.toml
cp bench-gpu/numba-heat2d/faber-bulk/src/main.fab target/heat2d/bulk-package/src/main.fab
XDG_CACHE_HOME="$PWD/target/heat2d/cache" target/debug/faber check target/heat2d/bulk-package
XDG_CACHE_HOME="$PWD/target/heat2d/cache" target/debug/faber build target/heat2d/bulk-package --target rust --release
target/heat2d/bulk-package/target/release/heat2d-faber-bulk 9 13 3 0
```

Use the same `rows cols steps [samples]` interface as the flat candidate; a
zero sample count prints the complete result once. This candidate is a
diagnostic experiment, not a benchmark result.
