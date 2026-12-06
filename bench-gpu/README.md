# Faber performance corpus

**Status:** active — scope and four scenario contracts initialized; implementations,
measurements and branch quality gates remain open.
**Created:** 2026-11-01
**Initial integration base:** `main` at `3ff80d5a91059c20f03d4e0dbb32e5c8860f1233`.

## Purpose and completion contract

Measure how efficiently a Faber application delivers a specified result against
one named production tool. Each directory owns one scenario and one primary
baseline. Small/medium/large inputs, thread budgets and CPU/Metal/CUDA execution
are dimensions of that scenario, with separate results, not additional scenarios.

This README is the scope and operating contract for every performance branch,
including spike branches contributing implementations or compiler improvements.
The 21 scenarios below are the full corpus scope. All remain required through
implementation, verification and reproducible measurement. Dispatching four
initial skeletons sequences this work; it does not remove the other seventeen.
Changing admitted scope requires an explicit operator-approved amendment here.
**Operator-approved scope amendment (2026-11-05):** add the permanent
`numba-batched-bisection` scenario to measure the drone-mission mode-1 workload
and kernel-launch latency; this raises the corpus from 20 to 21 scenarios.
**Operator-approved scope amendment (2026-12-06):** add the permanent
`10-lora-sft` scenario to benchmark and verify stateful multi-step frozen-base
LoRA SFT fine-tuning (prompt-masked cross-entropy + chained AdamW adapter
updates) against MLX (idiomatic and compiled) and PyTorch MPS with an
independent NumPy `f64` oracle; this raises the manifest count to 23 scenarios.
The suite remains incomplete until every scenario and shared deliverable is
finished. Documents describe intended behavior; code and receipts establish it.

`acceptance/` scenarios remain capability and correctness evidence. Performance
projects live here beside them and may reuse reviewed in-repository fixtures.
Historical spike timings are provenance, not measurements of a new branch tip.

## One-command scenarios (`faber perf`)

A scenario directory may carry a strict, versioned `perf.toml`; `faber perf <dir>` reads and validates it,
builds each selected Faber package as a release executable, runs baseline setup once, creates the
selected input, and measures fresh baseline/variant processes in a rotating interleaved order.
Warm-up runs are checked but discarded. Every baseline and variant output (including warm-ups) is
checked outside the timed interval. `faber perf bench-gpu/` discovers every nested `perf.toml`
using deterministic traversal. The output table gives each Faber variant's median, linearly
interpolated p10/p90, ratio to the baseline median, and check verdict. The header states that
ratio above 1 means Faber is slower. Checks, not timings, determine success. `--size` selects
`smoke`, `medium`, or `large` (default `medium`); `--variant` selects a manifest variant by name;
`--reps` overrides repetitions; `--json <file>` writes JSON Lines with every sample, summaries,
commit, host, and starting load average. `--require-host <label>` preflights every selected
scenario before any scenario runs — AC power, 1-minute load average within `--max-load`, a
release compiler profile, a clean Git tree, and, when a selected variant declares
`device = "metal"`, Metal availability (probed by running the smallest selected package through
`faber run --device metal`, where `E_DEVICE_UNAVAILABLE` or exit status 2 means unavailable) — and
on the first failing cause writes one `not-attempted` row per selected scenario to `--json` and
exits nonzero; without the flag, behavior is unchanged. `--report <files...>` reads schema 2 and
not-attempted receipt rows and renders a Markdown gap report (to stdout, or `-o <file>`): one
row per case x tier (baseline plus each twin) x host with ratio = Faber median / tier median,
bands (<=1.25 parity, <=2 near, <=5 gap, >5 far), and the dominant term (cold excess = first rep
minus median window; launch-bound share = per-rep time at or below the device-launch-latency
floor, omitted without window receipts; throughput = the rest). Rows sort by dominant seconds,
`09-placement` reports each variant over p1, `08-a2-full` always prints as blocked, not-attempted
rows are carried through, and the report exits 0 whatever the ratios are, exiting nonzero only
when a row carries check=fail or verdict=not-attempted (see `receipts/README.md`). The runner
copies Faber packages and places generated build work under `$TMPDIR`.

The manifest keys are deliberately small and closed: unknown keys are errors. `version = 1` and
`cases_dir` follow `corpus.toml`'s versioned suite and cases-root conventions; `cases_dir` is the
relative root for package directories and fixed input files.

```toml
version = 1
cases_dir = "."

[baseline]
setup = "..." # required; one idempotent setup command, run once per scenario
run = "..."   # required; shell command that writes {output}

[[variant]]
name = "scalar"               # required; unique selector/table label
directory = "faber"               # required; Faber package directory, relative to scenario
device = "cpu"                   # required; cpu or gpu metadata
build_flags = ["--deny-warnings"] # optional extra `faber build` arguments

[[twin]]                        # optional timed reference tier, zero or more entries
name = "torch_mps"              # required; unique among variants, twins and `baseline`
run = "..."                     # required; shell command that writes {output}

[input]
command = "..."                # exactly one of command or file; generator writes {output}
# file = "fixtures/input.dat"  # alternatively, fixed file copied to a temporary input

[sizes.smoke]
parameters = "9 13 3"         # required; {size} and Faber argv tokens
[sizes.medium]
parameters = "127 193 12"
[sizes.large]
parameters = "512 512 10"

[check]
command = "..."                # required; checks {output} against {reference} for {input}

[timing]
warmups = 1                    # required; checked process runs discarded
repetitions = 3               # required positive count; --reps overrides it
```

`baseline.setup` and `baseline.run` are required shell command strings. `setup` runs once per scenario;
`run` writes normalized output to `{output}`. A `[[variant]]` entry has a unique `name`, a Faber package
`directory` relative to `cases_dir`, and a `device` label (`cpu` or `gpu`); `build_flags` is an optional
array of extra `faber build` arguments. `[input]` requires exactly one of generator `command` or fixed
`file`; a command writes `{output}`, and a file is copied unchanged. `[sizes.smoke]`, `[sizes.medium]`,
and `[sizes.large]` are required tables with `parameters` strings exposed as `{size}` and split into
Faber executable arguments. `[check].command` compares candidate `{output}` to `{reference}` and may use
`{input}` and `{size}`. `[timing]` requires nonnegative `warmups` and positive `repetitions`; `--reps`
overrides the latter.

A `[[perf.twin]]` entry (`[[twin]]` in the example above) declares an optional timed reference
implementation, such as one Python/Metal
tier, beside the primary baseline. Twin names must be unique and must not reuse `baseline` or a
variant name. Twins join the same rotating interleaved order as the baseline and variants, run
through the same window rules (`protocol = "window_ns"` requires window lines from each twin), and
every twin output is checked against the same reference, so a twin mismatch fails the scenario.
Each Faber variant row in the table and JSONL carries `ratios` (variant median / twin median)
beside `ratio_to_baseline`, and each twin appears as its own row or `twins` entry with its raw
samples, windows and first-rep values.

The available command substitutions are `{input}`, `{output}`, `{reference}` (checker), `{size}` (the
size's `parameters` string), `{size_name}`, `{scratch}`, and `{root}`. Paths are shell-quoted by the
runner. Shell commands receive `FABER_BIN` pointing at the running compiler and `CARGO_TARGET_DIR`
pointing at scenario scratch, so setup can build a baseline Faber package without finding a separate
compiler. Each variant's `directory` must contain `faber.toml`; the runner adds `--release` and
`--target rust` to its build. `device` is recorded as CPU/GPU intent and does not override a Faber
program's device routing. Process steps use the same bounded process-group runner as `faber corpus`.
Setup and input generation are outside timings. With `protocol = "wall"`, each timing is external wall
time around a fresh process; checks run outside that interval. With `protocol = "window_ns"`, each
process sample is the median of its reported `gpu-perf: window_ns` values. Raw per-process windows
are retained in `windows_seconds` and `baseline_windows_seconds`, and optional cold
`first_rep_ns` values in `first_rep_seconds`. A Faber variant or timed baseline with no window receipt
fails; an initial baseline with no windows is untimed (`baseline_timed: false`), has no samples, and
produces no ratio. Window mode never falls back to wall time. JSONL schema 2 keeps all existing
fields and adds the raw receipts, `compiler: {path, sha256, profile}`, `git: {head, dirty}`, and
`power` (`ac`, `battery`, or `unknown`). Compiler SHA-256 hashes the running executable; profile is
`release` or `debug`; power is `unknown` off macOS or when `pmset -g batt` cannot identify the source.
Checks, not timings, determine success.

The shared manifests cover every scenario directory with a `README.md`: `list-append`,
`list-fill`, `metal-counted-lane-loops`, `numba-diffusion1d`, `numba-grayscott2d`,
`numba-heat2d`, `numba-integer-dot`, `numba-nozzle-flow`, `numba-particles`, `numpy-array-add`,
`numpy-float-dot`, `numpy-matmul`, and `scipy-fft`. Scenario adapters normalize baseline
worker protocols where needed; the original baseline programs remain intact. The Metal scenario
compares a release-built hand-unrolled Faber package with the counted-range package on the strict
Metal route. Its sizes select 4, 24, or 96 launches of the fixed 2,048-row, 64-value probe; they
are repetition scales, not different tensor shapes. The nozzle and particle adapters retain their
scenario-specific baseline and output checks while exposing the same manifest-driven runner.
Scenario-local benchmark tools remain available as specialist tools, but `faber perf` is the shared
entry point for these directories. The prior smoke table below records only the manifests exercised
when those measurements were taken; adding a manifest does not assert that its scenario has been
run or measured.

### Adding a scenario

Create one directory with its baseline, checker, and one or more Faber packages. Add a strict
`perf.toml` using the example above: make `baseline.setup` prepare dependencies once and
`baseline.run` write `{output}`; make `[input]` generate or copy the input; set each `[[variant]]`
package directory and `device`; provide `smoke`, `medium`, and `large` argument strings; and make
`[check].command` validate the complete baseline and variant outputs against `{reference}`. Use a
small scenario adapter when existing baseline/checker formats differ rather than replacing the
production baseline. Then run `faber perf bench-gpu/<name> --size smoke` and retain the JSONL with
`--json`; use `faber perf bench-gpu/<name>` for the medium default or `faber perf bench-gpu/`
to run all discovered scenarios. The runner handles release builds, warm-ups, interleaving, and
reporting for every directory in the same way. Add `--on cloud-gpu` to use one `dc-l40s` pod or
`--on droplet` to use a CPU-only DigitalOcean `s-4vcpu-8gb` droplet with Ubuntu 24.04 (not the AMD
MI300X lane); remote mode checks out the current commit, builds Faber, runs this same comparison
with a ten-minute cap, returns the table and JSONL, and tears down the machine.

### Smoke run (shared studio load)

Captured with `faber perf bench-gpu/ --size smoke`; timings are host-load-sensitive and exploratory.

| Scenario / variant | Median (s) | p10 (s) | p90 (s) | Ratio | Check |
| --- | ---: | ---: | ---: | ---: | :---: |
| list-append/counted | 0.003266 | 0.003223 | 0.003282 | 0.208 | PASS |
| list-fill/counted-push | 0.003566 | 0.003448 | 0.005658 | 0.149 | PASS |
| numba-diffusion1d/views | 0.004397 | 0.004384 | 0.015802 | 0.003 | PASS |
| numba-diffusion1d/flat | 0.004435 | 0.003687 | 0.029177 | 0.003 | PASS |
| numba-heat2d/scalar | 0.003385 | 0.003196 | 0.003391 | 0.002 | PASS |
| numba-integer-dot/serial | 0.006879 | 0.004178 | 0.007055 | 0.016 | PASS |
| numpy-array-add/tensor | 0.003416 | 0.003353 | 0.005851 | 0.035 | PASS |
| numpy-float-dot/loop | 0.003462 | 0.003354 | 0.004082 | 0.034 | PASS |
| numpy-float-dot/tensor | 0.003364 | 0.003321 | 0.003666 | 0.033 | PASS |
| numpy-matmul/release | 0.003339 | 0.003330 | 0.003371 | 0.045 | PASS |
| scipy-fft/release | 0.003387 | 0.003358 | 0.003821 | 0.022 | PASS |

### Metal GPU sweep (Apple M5 Max, `faber-edge 9bf148f61c`)

Captured with `faber perf bench-gpu/<case> --size medium|large` (`protocol = "window_ns"`, 3 interleaved fresh-process repetitions × 5 timed windows after 2 warmup windows) on **Apple M5 Max** (`AC Power`, `powermode 2`), **Faber `edge` (`9bf148f61c`)**, **MLX `0.32.4`**, **PyTorch `2.8.0` (MPS)**, **NumPy `2.5.4`**. Ratio = Faber Metal median / baseline median (below 1.00 means Faber is faster).

#### Medium size

| Case | Faber Metal | MLX idiomatic | MLX compiled | MLX Metal kernel | PyTorch MPS | Ratio vs MLX | Ratio vs MPS | Oracle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `01-saxpy` (`n=1,048,576`, 5,000 reps) | **91.38 ms** | 122.02 ms | 109.87 ms | 117.35 ms | 170.57 ms | **0.75×** | **0.54×** | PASS |
| `02-grid-reduce` | **146.78 ms** | 128.29 ms | — | — | 306.28 ms | 1.14× | **0.48×** | PASS |
| `03-scan` | **29.07 ms** | 110.82 ms | — | — | 16.71 ms | **0.26×** | 1.74× | PASS |
| `04-gemm` (`256×256×256`, 5,000 reps) | **110.43 ms** | 102.87 ms | — | — | 122.98 ms | 1.07× | **0.90×** | PASS |
| `05-gemv` (`960×960`, 2,000 reps)¹ | **7.45 ms** | 28.75 ms | — | — | 66.58 ms | **0.26×** | **0.11×** | PASS |
| `06-rows` (`[1, 960]`, 800 reps) | **6.64 ms** | 18.77 ms | — | — | 25.85 ms | **0.35×** | **0.26×** | PASS |
| `07-a2-microsim` (1,000 steps) | **60.01 ms** | 716.82 ms | 456.70 ms | — | — | **0.08×** | — | See note² |
| `09-placement` (`n=16,777,216`, 200 reps) | `p1`: 98.97 ms / `p8`: 103.82 ms / `p32`: 111.85 ms / `p128`: 154.74 ms | — | — | — | — | — | — | PASS (exact f32) |
| `metal-counted-lane-loops` | **5.25 ms** (`counted-range`) | — | — | — | — | **0.155×** vs unrolled | — | PASS |

#### Large size

| Case | Faber Metal | MLX idiomatic | MLX compiled | MLX Metal kernel | PyTorch MPS | Ratio vs MLX | Ratio vs MPS | Oracle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `01-saxpy` (`n=67,108,864`, 125 reps) | **183.16 ms** | 309.74 ms | 184.76 ms | 186.44 ms | 315.97 ms | **0.59×** | **0.58×** | PASS |
| `02-grid-reduce` | **120.47 ms** | 110.61 ms | — | — | 133.98 ms | 1.09× | **0.90×** | PASS |
| `03-scan` | **66.87 ms** | 144.53 ms | — | — | 16.38 ms | **0.46×** | 4.08× | PASS |
| `04-gemm` (`2048×2048×2048`, 10 reps) | **13.53 ms** | 4.44 ms | — | — | 12.47 ms | 3.05× | 1.08× | PASS |
| `05-gemv` (`49,152×960`, 200 reps)¹ | **64.98 ms** | 76.90 ms | — | — | 71.62 ms | **0.84×** | **0.91×** | PASS |
| `06-rows` (`[2048, 960]`, 500 reps) | **26.32 ms** | 19.73 ms | — | — | 33.42 ms | 1.33× | **0.79×** | PASS |
| `07-a2-microsim` (1,000 steps) | **98.06 ms** | 555.36 ms | 344.61 ms | — | — | **0.18×** | — | See note² |
| `09-placement` (`n=16,777,216`, 200 reps) | `p1`: 98.73 ms / `p8`: 101.40 ms / `p32`: 110.79 ms / `p128`: 150.36 ms | — | — | — | — | — | — | PASS (exact f32) |

¹ `05-gemv` was previously refused by KIR (`PKG001:E_DEVICE_UNSUPPORTED`: `a run-time product with a vector operand`) on `faber 1.26.0` and `faber-edge 9bf148f61c`; lowered through KIR direct GEMV classes in `faberlang/radix` (`27aea32cdb`, PR `#5753` / `#5736`) and measured on the same Apple M5 Max host (`AC Power`, `powermode 2`, `mlx 0.32.4`, `torch 2.8.0 MPS`). Smoke (`531×407`, ragged `.gemv` fallback): **0.249 ms** (**0.76×** MLX, PASS). On `medium` (`960×960`, 3.69 MB cache-resident, 2,000 reps), `mlx_idiomatic.py` pays per-step Python `mx.async_eval` dispatch overhead (28.75 ms vs 6.15 ms when batching 20 ops per `async_eval`); on `large` (`49,152×960`, 188.7 MB DRAM-bound, 200 reps), Faber reaches **581 GB/s** vs MLX **538 GB/s** batched (**491 GB/s** idiomatic) and PyTorch MPS **527 GB/s**. Full audit in [`05-gemv/NOTES.md`](05-gemv/NOTES.md).
² `07-a2-microsim` passes `smoke` (`20×36, S=16`) within `allclose(1e-6, 1e-6)`; at the 1,000-step `medium`/`large` perf sizes, all three `f32` implementations (Faber Metal, MLX idiomatic, and MLX compiled) agree with each other (`0.468744844`) and exceed the `1e-6` `f64`-oracle policy by `1.55e-6`, matching the documented note in [`tolerances.toml`](tolerances.toml).

### Metal GPU sweep (Apple M5 Max, `faber 1.28.0`, 2026-12-02)

Commands run sequentially on `proof` `30df04c` (`macOS 27.2.1`, **Apple M5 Max**, `AC Power`, `powermode 2`, **`faber 1.28.0`**, **`Python 3.12.15`**, **`MLX 0.32.4`**, **`PyTorch 2.8.0` (MPS)**, **`NumPy 2.5.4`**):

```bash
./scripta/check-smoke --device cpu
./scripta/check-smoke --device metal
for case in 01-saxpy 02-grid-reduce 03-scan 04-gemm 05-gemv 06-rows 07-a2-microsim 09-placement metal-counted-lane-loops; do
  "$FABER_BIN" perf "bench-gpu/$case" --size medium || true
  "$FABER_BIN" perf "bench-gpu/$case" --size large || true
done
```

Smoke summary: `[bench-gpu/cpu]` `22 case(s): 19 passed, 2 refused (0 designed, 1 not-yet, 1 never), failed: 1`; `[bench-gpu/metal]` `22 case(s): 20 passed, 1 refused (0 designed, 1 not-yet, 0 never), failed: 1`. Perf summary (`protocol = "window_ns"`): **8 / 9 scenarios PASS** on both `medium` and `large` (16 / 18 runs PASS); `07-a2-microsim` fails the strict `1e-6` `f64`-oracle check at 1,000 steps on both `metal` and `mlx_compiled` (`tolerance exceeded at index 50: |0.46874484419822693 - 0.46874329135579057| > 1e-06 + 1e-06*|0.46874329135579057|`, matching note² above). Ratio = Faber Metal median / baseline median (below `1.00×` means Faber is faster).

#### Medium size

| Case | Faber Metal | MLX idiomatic | MLX compiled | MLX Metal kernel | PyTorch MPS | Ratio vs MLX | Ratio vs MPS | Oracle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `01-saxpy` (`n=1,048,576`, 5,000 reps) | **127.32 ms** | 115.37 ms | 78.01 ms | 79.01 ms | 167.23 ms | 1.10× | **0.76×** | PASS |
| `02-grid-reduce` | **104.10 ms** | 78.68 ms | — | — | 209.01 ms | 1.32× | **0.50×** | PASS |
| `03-scan` | **39.70 ms** | 111.44 ms | — | — | 13.50 ms | **0.36×** | 2.94× | PASS |
| `04-gemm` (`256×256×256`, 5,000 reps) | **107.40 ms** | 72.64 ms | — | — | 95.29 ms | 1.48× | 1.13× | PASS |
| `05-gemv` (`960×960`, 2,000 reps) | **7.42 ms** | 29.04 ms | — | — | 65.02 ms | **0.26×** | **0.11×** | PASS |
| `06-rows` (`[1, 960]`, 800 reps) | **6.61 ms** | 14.23 ms | — | — | 15.09 ms | **0.46×** | **0.44×** | PASS |
| `07-a2-microsim` (1,000 steps) | **50.35 ms** | 381.44 ms | 238.32 ms | — | — | **0.13×** | — | FAIL (`1.55e-6` vs `f64`, note²) |
| `09-placement` (`n=16,777,216`, 200 reps) | `p1`: 97.08 ms / `p8`: 100.08 ms / `p32`: 105.74 ms / `p128`: 148.10 ms | — | — | — | — | — | — | PASS (exact f32) |
| `metal-counted-lane-loops` (24 launches) | **5.24 ms** (`counted-range`) | 30.96 ms *(unrolled)* | — | — | — | **0.169×** vs unrolled | — | PASS |

#### Large size

| Case | Faber Metal | MLX idiomatic | MLX compiled | MLX Metal kernel | PyTorch MPS | Ratio vs MLX | Ratio vs MPS | Oracle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `01-saxpy` (`n=67,108,864`, 125 reps) | **182.85 ms** | 302.49 ms | 182.55 ms | 182.35 ms | 312.12 ms | **0.60×** (`1.00×` compiled) | **0.59×** | PASS |
| `02-grid-reduce` | **118.82 ms** | 108.18 ms | — | — | 133.09 ms | 1.10× | **0.89×** | PASS |
| `03-scan` | **64.06 ms** | 144.85 ms | — | — | 16.60 ms | **0.44×** | 3.86× | PASS |
| `04-gemm` (`2048×2048×2048`, 10 reps) | **13.37 ms** | 4.60 ms | — | — | 12.09 ms | 2.91× | 1.11× | PASS |
| `05-gemv` (`49,152×960`, 200 reps) | **65.68 ms** | 75.18 ms | — | — | 72.72 ms | **0.87×** | **0.90×** | PASS |
| `06-rows` (`[2048, 960]`, 500 reps) | **23.26 ms** | 19.59 ms | — | — | 30.50 ms | 1.19× | **0.76×** | PASS |
| `07-a2-microsim` (1,000 steps) | **85.50 ms** | 558.78 ms | 359.24 ms | — | — | **0.15×** | — | FAIL (`1.55e-6` vs `f64`, note²) |
| `09-placement` (`n=16,777,216`, 200 reps) | `p1`: 96.59 ms / `p8`: 99.79 ms / `p32`: 105.04 ms / `p128`: 149.47 ms | — | — | — | — | — | — | PASS (exact f32) |
| `metal-counted-lane-loops` (96 launches) | **7.78 ms** (`counted-range`) | 98.23 ms *(unrolled)* | — | — | — | **0.079×** vs unrolled | — | PASS |

- **Movements vs. `faber-edge 9bf148f61c`:** Official `faber 1.28.0` now ships the KIR direct GEMV support for `05-gemv` (`7.42 ms` medium / `0.26×` MLX; `65.68 ms` large / `0.87×` MLX, `0.90×` MPS), improves `02-grid-reduce` medium (`146.78 → 104.10 ms`, 1.41× faster), `06-rows` large (`26.32 → 23.26 ms`, 1.13× faster), and `07-a2-microsim` (`60.01 → 50.35 ms` medium, `98.06 → 85.50 ms` large), and matches custom Metal/compiled MLX `1.00×` on `01-saxpy` large (`182.85 ms` vs. `182.55 ms` / `182.35 ms`).

| Directory | Primary production baseline | Required scenario | Initial state |
| --- | --- | --- | --- |
| `numpy-array-add` | NumPy | Large contiguous array addition | case.toml converted; smoke checks pass; runner retired |
| `numpy-matmul` | NumPy `matmul`, installed BLAS recorded | Dense matrix multiplication | fixed smoke package converted; smoke checks pass |
| `numpy-float-dot` | NumPy `dot` | Floating-point dot product | case.toml converted; smoke checks pass; runner retired |
| `numexpr-fused-expression` | NumExpr | Fused elementwise arithmetic expression | planned |
| `numba-integer-dot` | Numba | Repeated exact integer dot products | case.toml converted; smoke checks pass; runner retired |
| `numba-diffusion1d` | Numba | Complete 1D diffusion solve | case.toml converted; smoke checks pass; runner retired |
| `numba-grayscott2d` | Numba | Latency-class 2D Gray–Scott reaction–diffusion solve | measured on studio; smoke/medium/large checks pass; JSONL receipts and report recorded |
| `numba-heat2d` | Numba | Complete 2D five-point heat solve | case.toml converted; smoke checks pass; runner retired |
| `numba-particles` | Numba | Particle trajectory integration | implemented; smoke/medium/large measured on studio; JSONL receipts and report recorded |
| `numba-batched-bisection` | Numba `prange` | Drone-mission mode-1: 12 payload/range searches as a host loop of small divergent-lane launches | admitted by operator amendment 2026-11-05; correctness and performance receipts in scenario directory |
| `numba-hysteresis` | Numba | Stateful hysteresis event detection | planned |
| `numba-nozzle-flow` | Numba | Quasi-1D nozzle-flow simulation | implemented package, independent oracle, and paired CPU/Metal Rust-release study driver; required Rust-release receipts and long-horizon agreement remain outstanding |
| `scipy-fft` | SciPy FFT | Batched one-dimensional FFT | case.toml converted; smoke checks pass |
| `scipy-convolution` | SciPy `signal.fftconvolve` | Signal convolution | planned |
| `scipy-sparse-matvec` | SciPy sparse | Sparse matrix-vector multiplication | planned |
| `scipy-poisson-cg` | SciPy `sparse.linalg.cg` | Poisson solve to a declared residual | planned |
| `mlx-softmax` | Compiled MLX | Row-wise softmax | planned |
| `pytorch-attention` | PyTorch | Scaled dot-product attention | planned |
| `parasail-alignment` | Parasail | Batched pairwise sequence alignment | planned |
| `openmm-molecular-dynamics` | OpenMM | Molecular dynamics timesteps | planned |
| `clipper2-intersection` | Clipper2 | Polygon intersection | planned |
| `x264-encoding` | x264 | H.264 encoding at declared output quality | planned |

Specialist projects must match the actual contract: alignment scoring and
traceback requirements; molecular force models, cutoffs, precision and neighbor
updates; polygon fill/coordinate rules; codec quality, bitrate and supported
features. A simpler Faber program cannot claim parity with a richer application.

## Harder workloads (candidate ideas, not admitted scope)

The working loop (operator, 2026-11-05): make Faber as fast as it reasonably
can be on the current scenarios and simulations, then pick a harder workload
that exposes the next weakness. A workload is done when Faber's best real
route matches or beats the fastest same-scope Python version, or when every
remaining gap has a named language or engineering cause filed as a need.

The ideas below are candidates for that next step. They are not part of the
21-scenario completion contract; admitting one needs an operator
amendment to the inventory above. Each stresses a shape no current scenario
or simulation covers well.

| Idea | What it stresses | Overlap with the inventory |
| --- | --- | --- |
| Neighbor search over a structure rebuilt every step (SPH, or molecular dynamics at scale with cell or Verlet lists) | irregular memory access; building a data structure on the device | `openmm-molecular-dynamics` covers neighbor updates against OpenMM; this asks for the rebuild cost against Numba at scale |
| Sparse irregular solves on an unstructured mesh (CG or multigrid) | indirect indexing; many reductions per iteration | `scipy-sparse-matvec` and `scipy-poisson-cg` cover structured cases |
| Scans and stream compaction (particle-in-cell deposit and sort) | prefix sums; atomics or their absence; data-dependent output sizes | none |
| FFT-heavy spectral solvers | FFT throughput and thread scaling inside a full solve | `scipy-fft` covers batched 1D FFT alone |

## Required contents of every scenario

1. `README.md`: question, primary baseline, input/output contract, numerical or
   quality rules, resource budgets, exact commands, limitations and phase ledger.
2. `case.toml`: stable scenario identity, corpus configuration, and `[perf]`
   baseline, variants, input sizes, check command, and timing rules.
3. A real Faber package under `faber/`, built with this checkout's compiler.
4. An idiomatic, expert baseline under `baseline/`, with a pinned, reproducible
   dependency environment and recorded native library/backend configuration.
5. Deterministic shared inputs and an independent correctness oracle/checker.
   Do not derive the oracle by copying either competitor's implementation.
6. An executable scenario-local entry point for verification, measurement and
   report generation. Document only commands that actually exist and work.
7. Focused checks for incorrect outputs and invalid measurements, including a
   deliberately wrong result that the checker rejects.
8. Durable receipts and a human-readable report: all samples, failures, build
   identity, environment, timings and limitations, with a reproduction command.

Keep generated builds, virtual environments and scratch output under the
worktree's ignored `target/` tree. Commit compact fixtures and evidence, not
caches or giant process logs. A missing baseline, unavailable backend or compiler
limitation is a named incomplete result; it must never become a passing stub.

Shared corpus work includes an inventory command, consistent receipt fields,
cross-scenario reporting and documented reproducible execution. Establish the
pattern in the four initial projects before extracting a shared harness. One
session owns changes to shared infrastructure; scenario sessions do not race on
this README, shared manifests, Cargo files or corpus-suite generators.

## Measurement rules

- Name the question: same-algorithm execution efficiency, or time to the same
  useful result. Record the permitted algorithm differences explicitly.
- Use expert production paths. Do not force NumPy into Python scalar loops,
  disable BLAS, omit useful compilation, or suppress baseline parallelism to win.
  Bound any tuning search before collecting final samples; record its outcomes.
- Use equivalent input values, precision, arithmetic semantics, outputs and
  resource budgets. Faber's store-boundary numeric rules remain intact. Integer
  fixtures must avoid accidental cross-language overflow differences.
- Check complete outputs outside timing, including at performance sizes. Use
  exact integer/bit checks and justified scenario-specific float/quality bounds.
  No universal float tolerance or sample-only checking stands in for correctness.
- Primary timing covers the declared complete workload and usable results. Name
  allocation, reset, conversion, transfer, readback and I/O inclusions/exclusions.
  Keep cold first-result latency, warm workload time and optional resident-kernel
  time separate. All competitors use the same boundary for a given ratio.
- Compile and warm up before warm measurement. Consume results and wait for
  asynchronous device work. Reset mutable state consistently between solves.
- `faber run` refuses every landing on the MIR interpreter or the interpreted
  lane engine (`ENGINE001`/`ENGINE002`, exit 69), so a timed run never
  produces an interpreter number. Never time the MIR runner or `--device
  reference`; they are correctness oracles only (`PATTERNS.md` A2, P9).
- A GPU claim times a real device path (`--device metal|cuda` on a device
  host). CPU, FMIR, runner and compiler-microbench numbers are never GPU
  evidence, whatever their labels say. Inference and training are separate
  claims: decode tokens/s says nothing about training step time.
- Interleave competitors on the same host, use multiple fresh processes and
  repeated windows, and retain distributions. Record AC/battery, CPU/GPU model,
  OS, load, process/thread counts, thread pools, priority/QoS and peak memory.
  Contended or battery runs are exploratory and cannot support final claims.
- Record exact scenario, compiler, runtime, executable and dependency identities,
  including generated-artifact hashes, backend, flags, input hashes and seed.
- Report per-scenario same-host ratios and absolute units. Never combine
  different hosts, cold/warm boundaries, precisions or source tips into one ratio.
  Preserve slow results. Ratios do not gate success; invalid measurements and
  incorrect outputs do. There is no overall language-performance score.
- Parallel sessions may implement concurrently. Final measurements on a shared
  host require a quiet reserved window; do not benchmark four branches at once.

## Keeping branches current

Each scenario has its own worktree and branch, initially based on the committed
`perf/corpus` bootstrap descended from the integration base above. Record the
actual branch name and start commit in the scenario ledger. The integration
reference is `upstream main` initially; if the integration owner deliberately
switches to `main`, record the remote/ref and reason. Do not silently alternate.

Fetch and merge the selected integration ref at session start/resume, before a
new implementation phase, at least once per working day during active work, and
immediately before phase-completion checks or final measurement. First commit
coherent local work or resolve dirt ownership; never overwrite foreign work,
stash another session's files, reset, force-update or rebase published branches.

For the initial upstream, from the scenario's own checkout:

```sh
git fetch origin main
git merge --no-edit upstream main
```

This merges integration into the scenario branch; it does not pull a scenario
into integration. Resolve conflicts in the owning branch. Record the old/new
integration commits, merge commit and verification in its ledger. Read the
updated `AGENTS.md` and live `scripta/test` after every sync: the validation
ladder and compiler are moving targets. Do not keep using copied old commands.

Compiler/runtime performance improvements are developed as focused commits
with semantic regression proof and clean gates. The integration owner selects
and merges these into `main` periodically; workers report candidate hashes
and do not update integration themselves. Other scenario branches receive them
through the same regular upstream merges. Report which improvements are present.
After a sync, rebuild artifacts and rerun correctness and measurements; old
receipts stay immutable and labelled with their original source identities.

## Cleanliness and phase-completion gate

**A performance branch is not phase-complete until formatting, normal Clippy,
strict pedantic Clippy and the declared scenario checks all pass on its current
integrated source state.** Lint cleanup belongs to the implementing branch,
before handoff. It must not be left for an integration agent.

Run narrow checks throughout implementation. At every phase closeout, from the
worktree root, run and record these separate gates using the current ladder:

```sh
cargo fmt --all -- --check
./scripta/test --stage 1
./scripta/test --stage 2
./scripta/test --pedantic
```

At initialization, stage 2 explicitly allows `clippy::pedantic`; passing it is
not a pedantic pass. The separate pedantic lane is mandatory. There is no
separate `cargo pedantic` subcommand. If Rust changes touch products, runtimes,
tests or feature configurations outside those lanes, additionally run strict
Clippy over the affected packages/targets/features with `-D warnings -D
clippy::pedantic`, plus the relevant focused tests. Record exact coverage.

Do not add lint allowances, weaken budgets, suppress warnings, skip code or
change tests to manufacture green. Fix phase-introduced findings in that branch.
For inherited failures, identify the upstream cause and owner and preserve logs;
the phase remains incomplete until the required gates pass. Integration policy
may permit a known-red commit or merge, but that never means phase-complete.
A timeout or unrun check is incomplete, not a pass. An explicit operator ruling
is required to amend this completion gate.

Before potentially long commands, use the repo's measured baselines, state an
estimate, enforce a timeout near three times that estimate and capture elapsed
time. No single command may run beyond five minutes. Split large checks into
documented package/feature batches with equivalent coverage when needed; do
not silently reduce coverage or rerun an unchanged timed-out command.

Inspect the final diff for complexity, ownership boundaries, accidental files
and generated-source quality. Keep formatter changes intentional and scoped;
stop and report unrelated formatter churn. Use path-limited staging/commits and
report each commit's hash and subject. Preserve other sessions' work. Serialize
Git operations taking locks against this repository, even across worktrees;
coordinate their timing. Each branch owns its own build target and dependencies.

Every completion receipt names: scenario/phase, branch and commit, integrated
upstream commit, exact successful commands and elapsed times, logs, checked
features/backends, output-validation evidence, measurements (or not measured),
remaining work, and clean/dirty Git disposition. Shared status changes belong
to the coordinating session after it verifies the receipts.

## Stages and current frontier

| Stage | Required outcome | Status | Next action |
| --- | --- | --- | --- |
| Bootstrap | Scope, branch rules and four scenario contracts committed | active | Coordinator commits this foundation and launches four sibling sessions |
| Initial skeletons | Four real Faber/baseline pairs with independent checkers and runnable small verification | planned | One isolated session per initialized directory; scoped implementation |
| Measurement pattern | Four reproducible benchmark/report paths; common receipt and inventory conventions | planned | Verify the first implementations, then extract only demonstrated shared needs |
| Corpus expansion | Remaining seventeen scenarios implemented and measured | planned | Lower each full scenario contract into scoped work; batch only disjoint work |
| Optimization cycles | Measured gaps investigated; semantic-safe improvements integrated and remeasured across affected scenarios | planned | Route focused compiler/runtime changes separately from scenario-only work |
| Closeout | All twenty-one scenarios, shared deliverables and current phase gates verified and committed | planned | Audit inventory and receipts against live code; no omissions |

The immediate dispatch authorizes initial skeletons only. It does not authorize
each worker to redesign the compiler, change language semantics, run the entire
suite, start recurring automation or merge into integration. Record genuine
compiler blockers with a minimal reproduction and candidate follow-up scope.

## Source evidence and references

Existing sources to inspect rather than blindly copy: `workloads/numpy-bench/`,
`scripta/gpu-perf/`, and, on `spike/kernel-clusters`,
`scripta/kernel-clusters-bench/` and its `sidestudy/`. Some spike-only paths are
absent from the integration base. Read them via Git or a reference checkout;
do not make new tools depend on sibling worktrees or bulk-merge spike history.

- [Numba performance guidance](https://numba.readthedocs.io/en/stable/user/performance-tips.html)
- [NumPy matmul](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html)
- [SciPy FFT](https://docs.scipy.org/doc/scipy/reference/fft.html)
- [MLX compilation](https://ml-explore.github.io/mlx/build/html/usage/compile.html)
- [PyTorch benchmark tools](https://docs.pytorch.org/docs/main/utils/benchmark.html)

Open decisions for later lowering: specialist fixtures and quality targets,
available GPU verification hosts, the final common receipt schema and measured
thread/size grids. None prevents the four CPU skeletons from starting.
