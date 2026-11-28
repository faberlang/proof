# Quasi-1D nozzle-flow simulation against serial Numba

**Status:** independent correctness and short-horizon smoke checks pass. The earlier 100% event-step dt mismatch was traced to f32 event clipping rounding down and leaving a spurious near-zero follow-up step; the controller now services the clipped cadence event at the accepted state without accumulating a second step. The long-horizon agreement and required Rust-release study are still incomplete, so the scenario must not close.

## Question and scope

For the same deterministic p89 case and selected 128-cell medium mesh, what is the cost of the complete quasi-1D (q1D) segment in the Faber package compared with expert serial Numba? The primary baseline is the serial `@njit` controller in `baseline/nozzle_q1d.py`; the NumPy implementation in that module is retained as secondary reference code, not the primary baseline. This scenario includes the p89 case load, geometry/normalization, state initialization, SSP-RK2 + MUSCL/minmod + HLLE-Einfeldt updates, adaptive CFL/event-clock controller, and complete q1D trace report. A segment is limited by accepted steps and does not claim a converged or complete nozzle solution.

Faber evolves f32 device state; Numba retains f64. This is a stated-tolerance, same-useful-result comparison, never bit identity. The prior rocket-nozzle lane reports medium (128 cells, 1000 steps) per-step values of about 4.8 µs for Numba and 1.1 ms for the Rust route, with CPU-device and Metal routes launch/synchronization bound. Those numbers are provenance, not measurements from this scenario tip. Launch-bound and host-sync-bound gaps remain separate work.

## Input, output, numerical rules

`fixtures/p89.json` is the copied, deterministic canonical p89 case. The measured q1D levels are `coarse` (64 axial cells) and `medium` (128 axial cells); every reported segment declares its accepted-step horizon. The retained smoke contract is 4 steps, and the study driver uses 4, 256, and 1000 steps to fit fixed invocation cost plus a per-step slope. The large 5000-step contract remains in `scenario.toml`. No random input or runtime input generator is used.

The Faber package is the actual q1D production package source copied into `faber/src/`, not a hand-written performance stub. It writes the versioned CSV-like `q1d_trace` report, including complete geometry and start/end profiles, time history, stocks, diagnostics, and conservation budgets. Baseline solver state is checked in all cells. The independent checker does not import either implementation: it checks full profile coverage, finiteness and positivity, ideal-gas equation of state, momentum/velocity identity, strictly increasing positive time steps, positive ordered geometry, validity of conservation-budget rows, and independently integrated mass/momentum/energy stocks. It rejects a deliberately corrupted negative density; unit tests also cover negative pressure and NaN. The Numba/Faber smoke state is additionally compared over every cell and conserved quantity with a 0.3% relative-RMS tolerance (f64 baseline versus f32 device state).

Agreement is never described as f32/f64 bit identity. Geometry is required bit-exact; per-step dt is checked to 0.3% relative, and diagnostics at matched event times are checked to 3e-5 relative in time and 0.3% in values. Full conserved state is checked at 0.3% relative RMS. Intermediate cumulative step-clock error is retained as an observation, not confused with event-time agreement. The CPU JIT probe exposed the cause of the former 100% dt mismatch: an event-clipped f32 dt rounded down from the f64 event remainder, leaving a tiny second step before the event. The controller now marks that cadence event pending and services it at the accepted state while keeping the scheduled cadence; it does not take a spurious sub-ULP step. The full long-horizon agreement is not yet validated, and no release timings are valid until it passes. Failed, rejected, or blocked runs raise an error and write no receipt; only successful, fully checked runs are recorded.

## Baseline and environment

`baseline/nozzle_q1d.py` is the serial `@njit(cache=False, error_model="numpy")` baseline from the rocket-nozzle-flow simulation lane. It keeps the expert full-controller implementation; the lane's NumPy implementation is available in the same source. Environment is pinned to CPython 3.12.8, NumPy 2.2.6, Numba 0.61.2, and llvmlite 0.44.0 using the hash-locked `baseline/requirements.lock`. `baseline/setup.sh` creates the environment and all virtualenv/cache state beneath ignored root `target/nozzle-flow/`.

## Exact commands (checkout root)

```sh
cargo build -p faber
bench-gpu/numba-nozzle-flow/baseline/setup.sh
target/nozzle-flow/venv/bin/python bench-gpu/numba-nozzle-flow/run.py verify --steps 4 --route cpu
target/nozzle-flow/venv/bin/python -m unittest discover -s bench-gpu/numba-nozzle-flow -p 'test_*.py'
target/nozzle-flow/venv/bin/python bench-gpu/numba-nozzle-flow/run.py measure --steps 1000 --reps 3 --route cpu
target/nozzle-flow/venv/bin/python bench-gpu/numba-nozzle-flow/run.py report
```

Use `--route reference` for the interpreter correctness oracle only; never time it. The CPU route is the scenario's actual Faber execution route. `run.py verify` checks the package using the checkout-built compiler, checks both complete outputs, validates the independent physical oracle, applies the deliberate negative-density control, and writes a durable JSON receipt. `run.py measure` checks every sample outside its timer and records all samples; it intentionally labels the different cold-process versus warm-solve boundaries and does not claim their ratio. `run.py report` rebuilds `REPORT.md` from committed receipts. The compiler must first be built once from this checkout with `cargo build -p faber`.

## Resource boundary and limitations

Run the correctness tests and two-mesh smoke checks with:

```sh
target/nozzle-flow/venv/bin/python -m unittest discover -s bench-gpu/numba-nozzle-flow -p 'test_*.py'
target/nozzle-flow/venv/bin/python bench-gpu/numba-nozzle-flow/run.py verify --cells 64 --steps 4 --route cpu
target/nozzle-flow/venv/bin/python bench-gpu/numba-nozzle-flow/run.py verify --cells 128 --steps 4 --route metal
```

The required study entry point is `target/nozzle-flow/venv/bin/python bench-gpu/numba-nozzle-flow/run.py study --backend rust --reps 2`. It builds per-route `--target rust --release` packages with CPU worker budgets 1/2/4 and Metal, then interleaves 4/256/1000-step windows at both meshes, checking every result before fitting fixed-invocation and per-step costs. `--backend jit` is explicitly non-release exploratory context only. Rust target availability must be established on the measurement host; an unavailable target produces an error only and no tracked receipt. The coarse level is reachable only through `run.py`; `perf.toml` wires the smoke, medium and large sizes on the canonical medium fixture. The event-clipping fix has not yet been validated over the required 1000-step medium horizon. Do not report ratios or close this scenario until that independent agreement check passes and the multi-backend Rust-release study is complete.

The Numba baseline is serial `@njit`; its first-call compile is outside the measured solve. The study fits medians against accepted-step horizons. Faber's fixed process intercept includes CLI startup and full report output; Numba's warmed in-process intercept excludes process startup/JIT, so only per-step slopes are a useful comparison. Receipts retain raw samples, binary/compiler/input hashes, output checks, host/load and power context. Ratios are evidence, never gates.

The inherited simulation model is an inviscid, adiabatic, calorically perfect gas in a fixed nozzle; it does not model viscosity, turbulence, heat transfer, separation, combustion, dissociation, multiphase exhaust, or rarefied flow. Segment-limit output is not a steady/converged solution.

## Phase ledger

| Item | Status | Evidence |
|---|---|---|
| Scenario contract, package, pinned Numba environment, deterministic p89 case | complete | `scenario.toml`, `faber/`, `baseline/`, `fixtures/p89.json` |
| Independent oracle, checker, and deliberately wrong-result controls | complete | `checker.py`, `test_checker.py`, verification receipts |
| Coarse/medium smoke correctness and event agreement | smoke plus event-clock fix | `verification-cpu-64-4.json`, `verification-metal-128-4.json`; long-horizon proof required after the event-clipping fix |
| Multi-backend release measurement driver and slope reporting | implemented, study incomplete | `run.py study`; no Rust-release study receipt and no ratio claimed |
| Warm paired release study and large-horizon validation | not complete | run on a Rust-release-capable host after 1000-step agreement passes |
