# Numba batched bisection: launch latency in drone-mission mode 1

**Status:** admitted scenario; full route correctness and calibrated Studio
measurements are recorded. The source-built Faber executable passed CPU routes
at 1/4/18 threads and Metal against the independent scalar oracle and
`sweep_compare.py`; the checker rejects a deliberately wrong answer. The Studio
receipt retains every timed/calibration sample, compiler and baseline identity,
environment, failures, and reproduction command. Historical operator aggregates
remain separate exploratory provenance.

## Question and workload

How much of the latency for a complete host-controlled batch of 12 divergent
searches is fixed kernel-dispatch cost, and how much is lane work, on the expert
Numba baseline and Faber CPU/Metal routes? This is the drone-mission simulation
`src/sweep.fab`, mode 1, not a synthetic new search problem. The Faber package
under `faber/` is the source port of the simulation's mode-1 implementation.

The mode runs exactly 12 payload/range searches (three each for quad and octo).
The `scenario.toml` sizes repeat this same workload 1, 16, or 64 times per
sample; they do not change the search set or add a fused/persistent-kernel path.
Search bounds, aircraft, mission, resolution and rule inputs are deterministic
constants embedded in the program and scenario tables. Search state (`lo`,
`hi`, `mid`) is host `f64`; flight-probe kernels and their inputs are `f32`.
The independent answer contract is exact on the 0.5 kg payload / 50 m range
grid. There are 12 answers, in stable aircraft/search order. The first launch
probes both endpoints for each task (24 lane probes); seven shared midpoint
rounds each probe all 12 task lanes. Thus each complete solve is **8 launches
and 108 lane probes**. The divergent searches intentionally share the host
round loop: no persistent kernel, fused all-search kernel, or batching rewrite
is permitted for this measurement.

The primary baseline is `baseline/sweep_numba.py`, the simulation's Numba
`njit(parallel=True)` / `prange` implementation. It keeps the same host loop and
float32 probe kernel; the Numba environment is Python 3.12.8, NumPy 2.2.6,
Numba 0.61.2, llvmlite 0.44.0, pinned with hashes in `baseline/requirements.lock`.
The Faber route matrix is `--device cpu --threads 1/4/18` and `--device metal`.
The interpreter's roughly 3.58 s diagnostic number is not a timed route or
acceptance baseline; interpreter timing is forbidden by the corpus contract.

## Correctness and independent oracle

`checker.py` computes every answer by exhaustive discrete search against the
scalar float64 `drone.py` mission model in `oracle/`; it shares neither the
Numba bisection, Faber bisection nor their kernel. It parses all 12 output rows,
checks search identity and input tuple, and requires exact numeric answer
agreement (no tolerance). `test_checker.py` proves correct output passes and a
wrong answer, as well as an incomplete answer set, is rejected. `test_measure.py`
rejects nonpositive/nonfinite samples and an invalid fixed-cost calibration.
`verify.py` checks the Numba output by default and additionally checks the built
Faber CPU/Metal routes with `--faber ... --routes`; it records each route's
oracle and `sweep_compare.py` result in a durable receipt.

## Fixed launch cost versus lane work

`measure.py` measures complete mode-1 solves after warmup, checks every answer
outside the timed interval, then calibrates each route with repeated probe
launches at widths 1 and 12. It fits wall time against launch count; the width-1
slope is the per-launch fixed-cost proxy, and the width difference estimates
incremental probe cost per lane. Faber probe batches use 256/512/1024 launches so
the slope is distinguishable from per-process startup, which remains the fit
intercept. Nonpositive fixed-cost fits and invalid timed samples are rejected as
route failures. The report subtracts eight fixed proxies from solve time and
divides the residual by the exact 108 workload lane probes. This is a proxy
decomposition, not a claim that the probe is an identical kernel; raw fits and
all timed samples are retained, and no timing or ratio is a gate. The report
separately lists full solve latency, fixed ms/launch, and residual µs/lane-probe
for Numba `prange`, CPU at 1/4/18, and Metal.

The focused checker and measurement validation tests, Faber build, full route
verification, and Studio measurement were run on this checkout. Reproduce the
source build and checks with:

```sh
bench-gpu/numba-batched-bisection/baseline/setup.sh
cargo build -p faber
cd bench-gpu/numba-batched-bisection
../../target/batched-bisection/venv/bin/python -m unittest test_checker test_measure -v
../../target/batched-bisection/venv/bin/python verify.py --faber "$CARGO_TARGET_DIR/debug/faber" --routes --receipt receipts/studio/verification.json
../../target/batched-bisection/venv/bin/python measure.py --faber "$CARGO_TARGET_DIR/debug/faber" --python ../../target/batched-bisection/venv/bin/python --samples 7 --calibration-repeats 2 --size smoke
```

The verification receipt is `receipts/studio/verification.json`; the calibration
receipt and human report are `receipts/studio/latest.json` and
`receipts/studio/REPORT.md`. The calibrated run is a Studio observation, not a
ratio gate. Every route must remain an explicit failure if unavailable; the
receipt preserves failures instead of inventing values. Historical operator
aggregates remain in `receipts/studio/operator-supplied.json`, separate from the
fresh measurements.

## Studio measurements (exploratory; receipts recorded 2026-11-22)

Built with this checkout's compiler and measured on Studio `Apple M5 Max`, macOS
27.2.1 ARM64, on AC power. Each row is one complete 12-search solve: 8 launches
and 108 lane probes. Fixed cost is a calibrated width-1 probe-launch slope;
residual per-lane work is `(solve median − 8 × fixed proxy) / 108`. Faber
calibration uses 256/512/1024 launches to separate the slope from per-process
startup; Numba uses its baseline probe's 8/16/32 launch counts. This is a
low-work proxy, and residual work includes host bisection and larger-kernel
work. The host load average at measurement start was 4.45 on an 18-core host;
these are exploratory observations, not a quiet-window claim or gate.

| Route | Median solve | Launches | Lane probes | Fixed proxy / launch | Residual lane work / probe |
|---|---:|---:|---:|---:|---:|
| Numba `prange` (18 threads) | 4.365 ms | 8 | 108 | 0.1689 ms | 27.910 µs |
| Faber CPU (1 thread) | 23.224 ms | 8 | 108 | 0.0012 ms | 214.952 µs |
| Faber CPU (4 threads) | 10.065 ms | 8 | 108 | 0.0044 ms | 92.870 µs |
| Faber CPU (18 threads) | 8.236 ms | 8 | 108 | 0.0451 ms | 72.921 µs |
| Faber Metal | 53.833 ms | 8 | 108 | 0.0027 ms | 498.255 µs |

`receipts/studio/latest.json` retains all seven timed samples per route, every
calibration series, failures (none), Faber binary/package/scenario hashes,
baseline/runtime versions, source identity, host/load/power metadata and the
reproduction command. `receipts/studio/REPORT.md` is the human-readable current
report. `receipts/studio/verification.json` records the five-route oracle and
`sweep_compare.py` verification, including the deliberate wrong-answer check.
The operator-supplied aggregate remains preserved separately and is not mixed
with these fresh samples. Ratios are evidence, never gates.

The exact scenario commands are:

```sh
bench-gpu/numba-batched-bisection/baseline/setup.sh
cargo build -p faber
cd bench-gpu/numba-batched-bisection
../../target/batched-bisection/venv/bin/python -m unittest test_checker test_measure -v
../../target/batched-bisection/venv/bin/python verify.py --faber "$CARGO_TARGET_DIR/debug/faber" --routes --receipt receipts/studio/verification.json
../../target/batched-bisection/venv/bin/python measure.py --faber "$CARGO_TARGET_DIR/debug/faber" --python ../../target/batched-bisection/venv/bin/python --samples 7 --calibration-repeats 2 --size smoke
```

## Phase ledger and limitations

| Phase | Status | Evidence |
|---|---|---|
| Admission | done | `bench-gpu/README.md`, operator-approved 2026-11-05, scope 21 |
| Workload/package | source-built and verified | `cargo build -p faber`; five-route `verification.json` |
| Baseline/oracle | done | pinned `baseline/`; independent scalar exhaustive checker; `sweep_compare.py` passes on each route |
| Incorrect-answer/measurement checks | done | wrong answer and incomplete set rejected; `test_measure.py` rejects invalid samples/fits |
| Studio timing | done; exploratory receipt, no gate | `receipts/studio/latest.json` and `REPORT.md`; five routes, no route failures |

The current receipts are from a seven-sample smoke run on AC power; the host's
start load average was 4.45 on an 18-core host, so this is not represented as a quiet-window claim.
The fixed-cost calibration is a launch-probe proxy and residual lane work also
includes host bisection and larger-kernel work. Historical operator aggregates
remain labelled separately in `operator-supplied.json`; ratios are evidence,
never gates.
