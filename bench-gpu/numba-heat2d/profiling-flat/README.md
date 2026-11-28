# Flat heat2d phase probe

This diagnostic copy follows `faber-flat/` and keeps its deterministic `i32`
field, two fresh flat buffers per solve, `i64` neighbor temporary, numeric
`⇒ 2` floor shift, fused update/interior sum, and complete sum-plus-field
output. It does not edit the benchmark package.

Run the native executable as `rows cols steps repeats`; repeats must be 1–1000.
Every repeat allocates and initializes both buffers, advances all steps, and
materializes the complete result. The last result is printed once. A checksum
consumes every repeated result outside the phase timers. Retaining the last
output may share the list storage and is outside the measured phases.

Output begins with `PROFILE_PHASE_NS init fused_advance_sum reduction
materialize checksum`, then five integer lines and the final complete scenario
output (step sums followed by row-major cells). The counters are aggregated
across repeats. The four phase slots keep the existing diagnostic protocol;
`reduction` is explicitly zero because each stencil pass computes its sum in
the same interior loop. `init` covers buffer allocation and deterministic
initialization; `fused_advance_sum` covers every update and its fused sum;
`materialize` covers construction of the complete output. The per-step sum
list allocation, checksum, final-output retention, timer bookkeeping and
printing are outside those phase totals.

This probe is for locating work, not for benchmark comparisons. It has no
warmup, phase timers add overhead, and no CPU profiling or performance
collection is included here.

From the checkout root, stage and build with the existing compiler:

```sh
mkdir -p target/heat2d/flat-probe/package/src
cp bench-gpu/numba-heat2d/profiling-flat/faber.toml target/heat2d/flat-probe/package/faber.toml
cp bench-gpu/numba-heat2d/profiling-flat/src/main.fab target/heat2d/flat-probe/package/src/main.fab
XDG_CACHE_HOME="$PWD/target/heat2d/cache" target/debug/faber check target/heat2d/flat-probe/package
XDG_CACHE_HOME="$PWD/target/heat2d/cache" target/debug/faber build target/heat2d/flat-probe/package --target rust --release
target/heat2d/flat-probe/package/target/release/heat2d-flat-probe 9 13 3 2
```
