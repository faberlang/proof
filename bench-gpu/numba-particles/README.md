# Fusion orbit integration against Numba

**Status:** the exact total-steps fix is implemented and smoke, medium and large measured on studio. R1's integer lane reduction was refused by `faber check` with `SEM010:reducta_body_effect` for the required `↦ i32 via floor ⊥ 0` conversion term, so this scenario uses R2: after orbit integration, a host `itera` loop converts each integer-valued `f32` step count and accumulates into `i64`. The generated-Rust and CPU-threaded variants pass the checker at smoke, medium and large. The compiler fix that lowers the lane kernels for Metal without binary64 is merged, but the Metal row is incomplete: compiler fix merged, awaiting studio measurement. Receipts and power metadata: `receipts/perf-smoke-20261123T170843266752Z.jsonl` + `.meta.json`, `receipts/perf-medium-20261124T072425281273Z.jsonl` + `.meta.json`, `receipts/perf-large-20261124T072554007259Z.jsonl` + `.meta.json`; the regenerated `REPORT.md` is built from the committed receipts only, and their named incomplete rows record the earlier `float64` refusal.

## Question and workload

How does the identical prescribed-field Boris orbit integration workload behave against
an expert Numba implementation using one `prange` lane per particle? The scenario ports
the fusion-containment simulation's `magna.fab` / `orbita.fab` path and its primary
Numba `prange` baseline. The integration step is `dt = 0.05`, capped at 1,000 steps per
particle, with a deterministic 33×33×3 toroidal field table and absorbing-wall classes
0–4. Inputs are particle count, number of batches and first global particle ID; the
scenario uses one batch and the fixture's first ID 0. The admitted input range in the
Faber package is 256 through 1,048,576 particles per batch.

The emitted result is one summary line per batch (all five wall-class counts, maximum
energy drift and total steps), followed by eight deterministic particle rows containing
wall, step count, position, velocity and energy error. Aggregate results cover every
particle; sample rows use indices `floor(q*(particles-1)/7)` for q=0..7. The complete
summary and all eight rows are checked; output is not silently reduced to a checksum.

### Numerical and resource rules

Both competitors use binary32 state and field values. The field nodes are computed in
binary64 and rounded once into binary32. Numba is `@njit(parallel=True, nogil=True,
error_model="numpy")`, uses one `prange` iteration per particle, disables `fastmath`,
and defaults to 18 threads for the recorded baseline. Faber's default kernel tier may
contract FMA. The independently implemented oracle uses Python scalar binary64 and the
analytic field prescription, not NumPy, Numba, Faber or the fixture generator.

The checker requires exact particle identity and wall-class population counts; total
steps within 1e-6 relative; maximum energy drift within 1e-4 absolute; sample step counts
within one; exact sample wall class at equal step counts; and position/velocity within
5e-4 absolute and energy-error within 1e-4 absolute at equal step counts. A one-step
boundary flip is reported by allowing that sample's different-time state to bypass the
position comparison; it is not hidden as a same-time match. A planted wall-count
corruption is rejected in the focused tests and every scenario run.

The exact total-steps path is R2. The preferred integer lane reduction was not legal:
`faber check bench-gpu/numba-particles/faber` refused
`redde g ↦ i32 via floor ⊥ 0` inside the reduction body with
`SEM010:reducta_body_effect`. Rather than weaken the required fallback conversion or
alter language/compiler rules, callers sum `gradus_ultimi` on the host in a `numerus`
loop, converting each step count to `i64` before addition. The individual orbit step
counts are integral `f32` values in range, so the conversion and integer accumulation
are exact.


The oracle's deterministic binary64 implementation is intentionally a correctness
reference, not a third performance competitor. The smoke run checks all 256 particles
through the aggregate output and checks all eight emitted state rows. The baseline's
pinned environment keeps Python, NumPy, Numba and llvmlite fixed; the receipt captures
NumPy's native-library configuration, LLVM version, Numba threading layer and actual
thread count. Environment, build, input and source identities are retained with every
run. All generated builds, cache files and virtual environments belong under the
repository's ignored `target/` tree.

## Files and entry point

- `faber/`: a real Latin-locale Faber package copied from the simulation's orbit entry
  and orbit kernel modules; built and run with this checkout's compiler.
- `baseline/orbit_baseline.py`: the simulation lane's expert Numba/NumPy implementations;
  Numba `prange` is primary, serial Numba and NumPy are secondary comparison modes.
- `baseline/compare_baseline.py` and `baseline/bench_routes.py`: the lane's transcript
  comparator and interleaved route harness, adapted only for this scenario's local paths.
- `baseline/requirements.lock`: hash-pinned CPython 3.12.8 environment for NumPy 2.2.6,
  Numba 0.61.2 and llvmlite 0.44.0.
- `oracle.py` and `checker.py`: independent scalar binary64 oracle and full declared-output
  checker; neither imports or calls either competitor.
- `scenario.py`: retains the smoke verification route and adds shared-runner measurement,
  interpreter context and report commands; performance receipts include the runner JSONL
  and environment/device metadata.
- `fixtures/magna-256.args` and `fixtures/magna-256.expected`: deterministic fixture
  input and retained simulation transcript.
- `receipts/verification.json`: reproducible command output, complete per-run samples,
  failures/check verdicts, source/build/environment identities and timings.
- `REPORT.md`: current results, caveats and remaining work.

## Exact commands

Run from the repository root. `uv` supplies the pinned Python environment; baseline
setup is invoked by `faber perf` and all generated state is kept under `target/`.

Build the local compiler with the Rust target required by `faber-rust`; then use the
measurement harness and focused tests:

```sh
# The perf manifest's faber-rust variant requires the HIR Rust target.
cargo build -p faber --features hir-rust
FABER="${CARGO_TARGET_DIR:-target}/debug/faber"
"$FABER" perf bench-gpu/numba-particles --size smoke
python3 -m unittest discover -s bench-gpu/numba-particles -p 'test_*.py'
FABER_BIN="$FABER" python3 bench-gpu/numba-particles/scenario.py measure --size smoke --reps 3
FABER_BIN="$FABER" python3 bench-gpu/numba-particles/scenario.py measure --size medium --reps 3
FABER_BIN="$FABER" python3 bench-gpu/numba-particles/scenario.py measure --size large --reps 3
python3 bench-gpu/numba-particles/scenario.py report
```

The `measure` command runs `faber perf --json` once per declared variant, retaining
explicitly named incomplete rows when a backend refuses or is unavailable. It also makes
one untimed `faber run --stats-file` call for Metal and each CPU thread count. Receipts
include power source, starting load, compiler hash, version and `faber targets` output,
manifest hash, the pinned baseline environment probe, and host core counts.

The interpreter is context only and is never a performance variant. Build a separate
compiler with the interpreter feature, then run:

```sh
CARGO_TARGET_DIR=target/numba-particles/interpreter cargo build -p faber --features interpreter
FABER_INTERP=target/numba-particles/interpreter/debug/faber \
  python3 bench-gpu/numba-particles/scenario.py context
```

This executes the interpreter at 256 particles, checks the full output against the
independent oracle, and writes a receipt labelled `interpreter context, not a performance
number`. The default `faber` binary used for performance measurements must be built with
`--features hir-rust`; the interpreter binary must be built with `--features interpreter`.

## Performance interpretation and limitations

Smoke, medium and large receipts are recorded from the studio host (AC power and starting load
recorded in each receipt's metadata). The committed 2026-11-23 17:08 smoke and 2026-11-24 07:24
medium and 07:25 large receipts pass `faber-rust` and all CPU-threaded variants. They predate the
compiler fix that lowers the lane kernels for Metal without binary64, so their `faber-metal` rows
are incomplete: compiler fix merged, awaiting studio measurement. Process-wall timings include
`faber run` compilation, Numba JIT and warm-up; device time and launch counts come from one
separate untimed stats-file execution per Metal/CPU variant.
The interpreter is reported separately as context (256 particles, correctness only), never as a
timing competitor. Ratios are evidence, never gates. `scenario.py report` regenerates `REPORT.md`
from the committed receipts, so every row in it can be checked in the repository.


The imported simulation workload is a prescribed-field integration demonstration,
not a plasma equilibrium solve or a prediction of fusion-device performance. Faber's
CPU device engine is not the compiler-optimized native route; the source simulation's
historical Metal and CPU figures are provenance only and are not measurements of this
scenario revision. The 256-particle fixture reproduces the simulation's scope and
numerical contract, but its pre-existing transcript is evidence only after the
independent oracle also accepts it.

## Phase ledger

| Phase | Status | Evidence |
| --- | --- | --- |
| Contract and package | done | `case.toml`, `faber/`, copied source provenance and fixture |
| Pinned Numba baseline | done | `baseline/requirements.lock`, setup script, recorded native backend configuration |
| Deterministic input and independent oracle | done | `fixtures/`, `oracle.py`, checker fixture test |
| Incorrect-result and invalid-measurement rejection | done | focused tests reject a planted wall-count error, non-finite boundary-flip samples, and invalid timing samples; scenario checks a deliberately corrupted result |
| Local entry point, receipt and report | done | `scenario.py measure` JSONL + metadata receipts for smoke/medium/large; `scenario.py report` regenerates `REPORT.md` with named incomplete results |
| Interpreter context | done | `receipts/context-interpreter.json`: 256 particles, oracle check PASS, no step-boundary flips, labelled context only |
| Medium/large performance measurements | incomplete: compiler fix merged, awaiting studio measurement | `receipts/perf-smoke-20261123T170843266752Z*`, `receipts/perf-medium-20261124T072425281273Z*`, `receipts/perf-large-20261124T072554007259Z*` from studio on AC power; `faber-rust` and all CPU-threaded variants pass; the Metal row awaits a studio run on the merged compiler fix |
