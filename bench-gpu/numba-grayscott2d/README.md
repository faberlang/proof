# Numba Gray–Scott 2D latency scenario

**Question.** For the frozen, deterministic coupled Gray–Scott workload, what is
Faber's complete CPU-process latency relative to an expert serial Numba `@njit`
implementation? This is a latency-class workload, not a throughput or scaling
study: the largest input performs only 1,155,000 cell-steps and fits in cache.
The promoted simulation report records serial Numba at 1.67 ms versus NumPy at
32.7 ms for the 33×35, 1,000-step case; this scenario carries Numba forward as
the primary baseline. It does not compare NumPy or change `numba-diffusion1d`.

The Faber program mirrors the chemical-diffusion lane's fused coupled kernel,
single-physics dispatch, and CLI. The existing REPORT and performance receipts
record the pre-fusion implementation and require regeneration for new timings. Its existing lane agreement study covers the
33×35 `coupled 1000 0.1 medium` model against the Numba binary64 baseline at
the published tolerance. Source provenance and the full equations are in
[`simulations/chemical-diffusion/SCIENTIFIC_MODEL.md`](../../simulations/chemical-diffusion/SCIENTIFIC_MODEL.md)
and its `reference/agree.py`; the performance-scenario checker below remains
independent of both implementations.

## Workload and input/output contract

One invocation solves only `coupled`: the deterministic two-seed initial field,
periodic rectangular boundaries, frozen Gray–Scott parameters
`Du=0.16`, `Dv=0.08`, `F=0.04`, `k=0.06`, reaction then diffusion Lie splitting,
and forward Euler in each stage. The full f64 mathematical contract and
stability/physical limitations are documented in `SCIENTIFIC_MODEL.md`.
There is no RNG, adaptive time step, clipping, worker pool, BLAS, or alternative
algorithm. Numba uses a serial `@njit` loop; Faber uses one-writer-per-cell lane
kernels. The baseline is f64 and Faber's frozen package computes f32; results
are checked against an independent f64 oracle using the existing per-value
agreement bound `2e-5 + 2e-5 × abs(reference)`. Every output value must also be
finite and at least `-1e-7`.

| Size | Frozen input | Cell-steps | Meaning |
| --- | --- | ---: | --- |
| smoke | 17×19, 4 steps, `dt=0.1` | 1,292 | small correctness/control case |
| medium | 33×35, 40 steps, `dt=0.1` | 46,200 | default physical solve (`T=4`) |
| large | 33×35, 1,000 steps, `dt=0.1` | 1,155,000 | latency ceiling / promoted comparison |

Inputs are the committed, deterministic token fixtures in `inputs/`; the seed
field is specified by the model, not loaded as a binary array. The complete
output is one CSV header and one row per grid coordinate:
`case,row,col,u,v`. Allocation, seed construction, both stages, all steps,
concentration validation, CSV materialization, process startup and process exit
are included in fresh-process wall time. The Faber release build, Python
package setup, one-time Numba compilation/cache priming, oracle generation and
all output checks are untimed. This measures a cache-primed Numba process, not
first-ever JIT compilation latency; the distinction is explicit rather than
quietly mixing compile time into warm workload latency.

## Implementations and oracle

- `faber/` is a real `faber.toml` package copied from the already checked
  chemical-diffusion simulation (`src/main.fab` and `src/kernels.fab`). The
  package's exact Faber route is built as Rust release AOT by `faber perf`.
- `baseline/chem_baseline.py` reuses the chemical-diffusion lane's expert
  binary64 implementation. The only benchmarking adaptation moves its Numba
  kernel out of the closure and enables `cache=True`, because Numba cannot
  persist a locally defined dispatcher; the arithmetic, stages and data path
  remain the lane's solver. `worker.py` is only an input/output adapter around
  `chemistry.simulator("numba")`: explicit nested loops, preallocated ping-pong
  and reaction buffers, periodic neighbors, no `parallel=True`, `prange`, BLAS
  or NumPy field-vectorization. Numba's signature is compiled once in setup and
  loaded by later fresh benchmark processes. Python 3.12.8, NumPy 2.2.6, Numba
  0.61.2 and llvmlite 0.44.0 are pinned; `requirements.lock` has hashes. Setup
  records NumPy's native-library configuration, CPU/platform, Numba/LLVM
  versions, thread settings and cache location in ignored `target/` state. Both
  timed implementations have an explicit one-worker budget: the Faber package
  pins `[device] device = "cpu", threads = 1`, while setup pins Numba and
  BLAS/OpenMP thread variables to one.
- `checker.py` is the independent oracle: it uses coordinate-keyed Python
  dictionaries and explicitly follows the published reaction and periodic
  stencil equations. It shares no code with the NumPy/Numba competitor or the
  Faber kernels. It validates every expected coordinate, all output columns,
  finiteness, lower bounds, and the f64 tolerance. It validates both the
  candidate and baseline against the oracle and checks candidate/baseline
  agreement. An input- and checker-source-addressed oracle cache lives under
  ignored `target/` so full checking does not recompute 1,000 oracle steps for
  every sample.
- `test_checker.py` proves that a deliberately altered concentration, a missing
  cell, duplicate coordinate, NaN, and an unsupported fixture are rejected.

## Entry point and exact commands

From the repository root:

```sh
bash bench-gpu/numba-grayscott2d/baseline/setup.sh
python3 -m unittest discover -s bench-gpu/numba-grayscott2d -p 'test_*.py'
python3 bench-gpu/numba-grayscott2d/scenario.py verify
FABER_BIN=target/debug/faber python3 bench-gpu/numba-grayscott2d/scenario.py measure --size smoke
FABER_BIN=target/debug/faber python3 bench-gpu/numba-grayscott2d/scenario.py measure --size medium
FABER_BIN=target/debug/faber python3 bench-gpu/numba-grayscott2d/scenario.py measure --size large
python3 bench-gpu/numba-grayscott2d/scenario.py report
```

`scenario.py verify` runs the test suite, executes the pinned Numba program for
all three inputs, checks complete results with the independent oracle, corrupts
a result deliberately, and records `receipts/verification.json`. `measure`
delegates release builds, checked warm-ups, fresh-process timing, interleaving,
JSONL receipts, commit/host identity and load-average capture to the checkout's
manifest-backed `faber perf`. Every timestamped
`receipts/perf-<size>-<UTC>.jsonl` contains all baseline and Faber samples; the
adjacent `.meta.json` records command, compiler binary hash, manifest/input
hashes, environment, stdout and failures. `report`
regenerates `REPORT.md` from the receipts without inventing missing samples.

`case.toml` holds both the stable workload identity and the strict `[perf]`
manifest consumed by the shared runner. The three JSONL dimensions do not add
new scenarios.

## Measurement caveats and limitations

The two processes pay different language-runtime startup costs; those costs are
intentionally included because this is a complete fresh-process latency
question. Numba's one-time compile is intentionally excluded after a recorded
setup/cache-priming step, and Faber's release build is outside timing. The
Faber f32 / Numba f64 precision difference is covered by the frozen agreement
threshold, not by bitwise equality. These inputs are small; do not infer large-
grid throughput, GPU performance, scaling, or a claim about physical chemical
accuracy. Shared runner samples are exploratory until repeated in a quiet
reserved host window. The lane's pre-existing agreement evidence is provenance,
not a substitute for a receipt from the performance scenario itself.

The scenario-local Faber package and runner/checker infrastructure are present.
The measured smoke, medium and large runs used the main-lane binary with the
Rust target enabled; their compiler identity, samples and host are recorded in
`receipts/perf-*.jsonl` and `REPORT.md`. These shared-host samples are
exploratory, not a quiet-window performance conclusion.

## Phase ledger

| Phase | Status | Evidence |
| --- | --- | --- |
| Contract / package | present | `case.toml`, real package under `faber/` |
| Baseline / pinned environment | present | `baseline/requirements.lock`, `setup.sh`, `worker.py`, recorded environment in `receipts/verification.json` after verification |
| Deterministic inputs / independent oracle | implemented; baseline verification recorded | `inputs/`, `checker.py`, `test_checker.py`, `receipts/verification.json` |
| Faber compiler / full comparison | measured; all checks pass | `receipts/perf-{smoke,medium,large}-*.jsonl`, `REPORT.md` |
| Timing / final report | measured on studio; exploratory shared-host samples | `scenario.py report`; ratios are evidence, never gates |
