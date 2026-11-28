# Heat2d phase probe

This is a diagnostic copy of the host-lane heat2d application. It keeps the
scenario's deterministic input, exact four-neighbor floor recurrence, host lane
advance, per-step tensor sums, and complete row-major output. It does not change
the benchmark package or its verifier.

Run the native executable with `rows cols steps repeats`. Each repetition
allocates and initializes both fields, performs every timestep and reduction,
and materializes the complete result. The last repetition's full output is
printed once after all timed work; a checksum consumes every repeated result
outside the phase timers. There is no separate warmup, so use the results only
to locate application work, not as a replacement for paired benchmark samples.

Output starts with `PROFILE_PHASE_NS init advance reduction materialize
checksum`, followed by five integer lines in that order, then the complete
scenario output: one exact sum per timestep and every final cell in row-major
order. The four phase values are aggregate nanoseconds across all repetitions.
Divide by `repeats` for a rough per-solve view. The checksum is the sum of all
output values from every repetition and is not part of the scenario output.

Phase boundaries:

- `init`: allocation of both tensors and deterministic initialization of the
  first tensor.
- `advance`: the existing host-lane stencil update for every timestep.
- `reduction`: each full-tensor `.sum()`, conversion to `int`, and recording
  that step's sum.
- `materialize`: allocation and construction of the complete sum-plus-field
  result list for every repetition.

The temporary per-step sum list is allocated outside the timers. Appending
each reduced sum counts in `reduction`, and copying those sums into the full
result counts in `materialize`.

Timer calls and phase bookkeeping make this a diagnostic instrument. The
checksum and printing are outside phase timers. Retaining the last full
result for output and independent checking also requires one list clone outside
these totals; it happens once, not once per repeat. The probe intentionally
does not add profiling output to the primary benchmark's timed boundary.

Build and run from the checkout root. The existing checkout compiler builds a
release native executable under the ignored `target/` tree; its embedded runtime
cache stays under `target/heat2d/cache`:

```sh
cargo build -p faber --locked
mkdir -p target/heat2d/phase-probe/package/src
cp bench-gpu/numba-heat2d/profiling/faber.toml target/heat2d/phase-probe/package/faber.toml
cp bench-gpu/numba-heat2d/profiling/src/main.fab target/heat2d/phase-probe/package/src/main.fab
XDG_CACHE_HOME="$PWD/target/heat2d/cache" target/debug/faber check target/heat2d/phase-probe/package
XDG_CACHE_HOME="$PWD/target/heat2d/cache" target/debug/faber build target/heat2d/phase-probe/package --target rust --release
target/heat2d/phase-probe/package/target/release/heat2d-phase-probe 9 13 3 2
```
