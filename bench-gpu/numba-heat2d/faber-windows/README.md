# Row-window heat2d candidate

This candidate keeps the flat `list<i32>` ping-pong buffers and the scenario's
initial formula, fixed zero boundary, exact four-neighbor floor average, every
step's interior sum, and complete row-major result. It changes only the read
shape inside the fused advance: each output row copies three contiguous source
windows (north, center, south), then reads neighbors with row-local column
indexes. Destination writes retain the flat global index.

The timed CLI and output protocol are copied from `faber-flat`: `rows cols
steps [samples]`, with allocation, initialization/reset, every update and sum,
and full output materialization inside each timed solve. Output printing and
buffer destruction stay outside the timer. The candidate keeps exactly two
persistent field buffers; the three row lists are temporary per output row and
are included in solve time.

## Existing-feature basis and costs

`corpus/lista/methodi-copiae.fab` verifies the existing failable
`list.slice(lo, hi)` API; its contract is a shallow copied list, not a view.
The package uses `source.slice(lo, hi)` inside `do`/`catch`; a violated
row-bound invariant panics with the original bounds error instead of substituting
data. The row loop proves valid bounds for every normal input. For every
interior row and step, it allocates three row lists and copies `3 * cols`
`i32` elements.
It trades that allocation and copy traffic for local neighbor indexes and less
per-neighbor global row arithmetic. The source windows are fully in bounds by
the row loop: the final `south` end is at most `rows * cols`.

Generated Rust inspection for this candidate: the read-only `ref list<i32>` parameter emits `&Vec<i32>`, so calls do not clone the full source field. Each `slice` checks its bounds and copies only the selected row with `to_vec()`. Local neighbor reads still emit checked `.get(...).cloned()` calls, and exact-index helper calls remain around dynamic expressions. The source hypothesis therefore does not achieve bounds-check elimination; the only structural change is row-local addressing, paid for with three row copies/allocations per interior row and step. No performance claim is made until measured against flat on the same boundary.

## Commands

From the scenario worktree root, stage this package at
`target/heat2d/windows-package`, then run the existing compiler:

```sh
mkdir -p target/heat2d/windows-package/src
cp bench-gpu/numba-heat2d/faber-windows/faber.toml target/heat2d/windows-package/faber.toml
cp bench-gpu/numba-heat2d/faber-windows/src/main.fab target/heat2d/windows-package/src/main.fab
XDG_CACHE_HOME="$PWD/target/heat2d/cache" target/debug/faber check bench-gpu/numba-heat2d/faber-windows
XDG_CACHE_HOME="$PWD/target/heat2d/cache" target/debug/faber build target/heat2d/windows-package --target rust --release
```

The native executable is under `target/heat2d/windows-package/target/release/`.
The small correctness proof compares its complete outputs with the independent
scenario oracle for the smoke, zero-step, 3x5, and 5x3 cases. No benchmark was
run for this candidate.
