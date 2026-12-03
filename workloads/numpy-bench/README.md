# numpy-bench

A range of NumPy-style test cases, some expected to favour Faber and some not, run against honest
Python baselines, to find improvement opportunities in Faber (operator spike, 2026-10-28). Each case
has natural NumPy (`ref.py`), the expert Python route (`expert.py`), and Faber variants.

## Layout

```text
nbcommon.py          deterministic input generator, sample set, tolerance, warm timing
bench.py             the driver: inputs, Python variants, Faber builds and runs, checks, results JSON
check.py             output verification (also: re-verify a stored results file)
report.py            results JSON -> the markdown tables below
cases/<name>/
  ref.py             inputs, natural NumPy, float64 reference, case constants
  expert.py          the expert route(s) and which variants are the baselines
  faber/             Faber package: file input, tensors, `@ kernel` (rust target, runner, cpu and metal devices)
  faber-clif/        Faber package for the Cranelift target: list<f32> and scalar loops, in-program input generation
results/<date>.json  raw numbers (all repeats, samples, environment)
```

## Method

* **Where it runs.** Everything on the studio (Apple M5 Max, 18 cores, 36 GB unified memory), never
  the laptop: `scripta/studio-exec <worktree> -- bash -c '~/venvs/numpy-bench/bin/python
  workloads/numpy-bench/bench.py ...'`. The studio is shared by about ten agents, so the load
  average is recorded beside every case (it was well above the core count during the first
  runs). Read every time as an upper-noise number; the ratios between variants measured in the same
  minute are the more reliable thing.
* **Python environment.** `~/venvs/numpy-bench` on the studio, from CPython 3.12 (the interpreter
  `~/venvs/stt-spike` was built from): numpy, numba, numexpr, scipy (versions in the results JSON).
  NumPy's BLAS here is Apple Accelerate.
* **Inputs.** Seeded and identical for every variant: element `i` of stream `s` is the lowbias32
  hash of `i xor salt(s)`, turned into an exact f32 (`nbcommon.uniform`), written identically in
  numpy and in Faber (`hash32`). The Python side writes them to raw little-endian f32 files
  (`~/numpy-bench-data`); Faber variants that can read files decode them with the bulk
  `list<b8> ↦ tensor<f32, [..]> via le`. The Cranelift variants have no fs leaf and no tensors,
  so they generate the same values in the program (the IO column for them is that generation).
  A wrong generator shows up as a wrong output, which `check.py` catches.
* **Timing.** Python: one untimed warm-up call, then N timed calls (min / median / max). Faber: the
  program times the compute alone with its own monotonic clock after the inputs are loaded; the
  first repeat is reported as `first` (process, device-session and JIT start-up land there) and
  the rest are the warm sample. Faber variants are built first (build wall time recorded) and only
  the run is timed. IO is reported separately and is not in any timed region. `faber run --device
  metal|cpu` interprets the host code on the MIR runner and launches the kernels on the device; the
  timed region is the kernel call as the host sees it (including whatever transfer the device
  session does). The plain MIR runner is not used: correctness is checked on the device
  routes against the float64 NumPy reference below (operator ruling: the interpreter is not run).
* **Correctness.** Float outputs against a float64 NumPy reference with the repo tolerance
  (atol 1e-6, rtol 1e-6), with the max absolute error printed. Python variants are checked on the
  whole output; Faber variants on the samples they print (8 head, 8 tail, 63 strided, 64 hashed
  positions). Integer outputs would be compared exactly (none in these cases).
* **Failures** are recorded by name in the table and in the gap list, not worked around in the
  compiler.
* **Per-case tolerance and integer outputs (unit B).** A case may set `TOL` in `ref.py` (none does;
  all use the repo tolerance). An integer reference array is compared exactly, sample by sample
  (`hysteresis`: the event count, the sum of the start indices, and sampled start indices). A case may
  name the reference key of each timing group (`GROUP_KEYS`) and label the second group
  (`GROUP_LABELS`): `sum-reduce` times an f32 form (group main) and an f64-accumulator form (second
  group, labelled `f64acc`), each checked against its own printed value (`per_key` in the results).
* **`particles` reference.** The reference is the f32 recurrence itself (a Numba scalar loop with
  the same operations in the same order), not float64. The wall-bounce decisions make the trajectory
  sensitive to the last bit of rounding: the float64 version of the same recurrence disagrees with the
  f32 one by up to 0.31 on 10^5 steps (18 of 128 particles by more than 1e-3, 73 by more than 1e-5),
  and that is true of NumPy itself, so a float64 yardstick would fail every f32 variant, including
  the natural NumPy. Variants that do the same f32 operations in the same order agree bitwise (NumPy,
  Numba serial and parallel, Faber on rust and Metal print identical values for all 128 particles).
* **Unit C additions.** `rust-list` is the list-based package (`faber-clif`, in-program input
  generation) built for the **rust** target instead of clif; it exists because tensors on the rust
  target are slow (gap 21) and a list program is what a user would write for the host. A case may
  define `custom_check` (`knn`: a row is correct if its neighbour set equals the float64 brute-force
  reference or its returned neighbours have the same float64 distances, so a tie broken the other way
  is not a failure; `max_abs` in the tables is then the number of wrong rows and `max_rel` the number of
  rows that differ as sets) and `sanity_source` (`fft`: the Faber program is generated text with the
  stage sizes spelled as literals, `cases/fft/gen.py`, and the sanity run regenerates it at 2^12).
  `stencil-branch` and `particles` use the f32 recurrence as the reference (a float64 one flips
  threshold branches). `fft` has a documented bound (`TOL.atol` = 8.4e-3 = 1e-5 of the rms output
  magnitude, `rtol` 1e-6): no f32 FFT of 2^20 points meets the elementwise 1e-6 tolerance.
* **`device-cpu` is not run in unit B or C.** It was 5x to 15x unstable and 100x to 10^4x off the compiled
  targets in unit A (gap 7), and carries no information here. Unit B's Faber variants are rust,
  clif and Metal.

## Cases

| case | expectation | what |
|---|---|---|
| `big-add` | not Faber | `a + b` over 10^8 f32; NumPy is the expert |
| `matmul` | not Faber on CPU | 2048 x 2048 f32 matmul; expert is the BLAS NumPy calls (Accelerate) |
| `fused-expr` | Faber | `a*b + c*d - e*f` over 10^7 f32; expert numexpr (and Numba) |
| `ema-reset` | Faber | EMA (alpha 1/8) over 10^7 samples, restarting at the sample when `abs(x) > 2`; natural NumPy needs a Python loop; experts Numba, and `scipy.signal.lfilter` for the no-reset variant only |
| `where-branch` | Faber | `np.where(x > 0, sin(x)*exp(-x), cos(x)*x*x)` over 10^7 f32 in [-2, 2); NumPy evaluates both branches; experts numexpr, Numba, and the masked smart-NumPy form |
| `particles` | Faber | 128 particles, 10^5 velocity-Verlet steps with a wall bounce (small arrays in a Python loop of NumPy calls); expert Numba (serial and parallel); Faber: one lane per particle with the time loop inside the lane |
| `hysteresis` | Faber | event detector with hysteresis (on above 0.9, off below -0.9) over 10^7 f32: count and start indices (integers, compared exactly); expert Numba, and a vectorised NumPy form (`numpy-ffill`) |
| `sum-reduce` | not Faber on CPU | sum of 10^8 f32; NumPy's pairwise `sum` is the expert, `math.fsum` the exact reference; error against it recorded per variant |
| `stencil-branch` | Faber | 2048 x 2048 periodic f32 diffusion step with a per-cell branch on the neighbourhood average, 100 steps; natural NumPy `roll` + `where`; experts Numba (serial, parallel), `scipy.ndimage`; Faber: a lane per cell on Metal, the time loop on the host |
| `sort` | not Faber | sort 10^7 f32; `np.sort` is the expert; Faber: list `sort()` on rust and clif, and whether any device sort exists |
| `fft` | not Faber | forward FFT of 2^20 complex64; `np.fft` (pocketfft) is the expert, plus `scipy.fft`; Faber: a hand-written radix-2 FFT (gradus has none) on rust, clif and Metal |
| `knn` | Faber on Metal | brute-force k = 8 nearest neighbours of 20,000 points in 16-D (4e8 distances); experts `scipy.spatial.cKDTree` and Numba (parallel); Faber: a lane per query on Metal |

## Results (2026-10-28, unit A: four cases)

Machine: Mac Studio, Apple M5 Max, 18 cores, 36 GB. numpy 2.5.4 (Accelerate), numba 0.68.1, numexpr 2.14.2
(16 threads), scipy 1.18.1, faber 1.16.0 on radix `28a6d8e073` (release build). Raw data and every
repeat: `results/2026-10-28.json` (regenerate the tables with `report.py`; `check.py` re-verifies).

**The studio was heavily loaded the whole time** (load average 20 to 90 on 18 cores, shared by about ten
agents; per-case values are in each heading). Single-threaded CPU variants (numpy elementwise, the Faber
rust and clif builds) were steady (spreads of a few percent). The Faber `device-cpu` runs were not (min
to max spans 5x to 15x) and are the least trustworthy numbers here; the multi-threaded Python
variants (numexpr, numba-parallel, Accelerate) and Metal also share the machine, so read them as
upper bounds on time. "x vs numpy" and "x vs expert" are baseline median divided by variant median
(above 1 is faster than the baseline). The expert for `big-add` is none (NumPy is the expert); for
`matmul` it is NumPy's BLAS with a preallocated result; for `fused-expr` numexpr; for `ema-reset`
Numba (and `lfilter` for the no-reset reference point only). "first" is the first repeat (start-up,
JIT, device session). IO for the clif rows is the in-program input generation.


### big-add {'n': 100000000}  (load avg start [23.8, 71.2, 58.8], end [35.3, 52.6, 53.6])

| variant | median (min-max) | first | IO | x vs numpy | x vs expert | correct (max abs err) |
|---|---|---|---|---|---|---|
| numpy | 10.95 ms (10.78 ms-12.01 ms) | 11.35 ms | - | 1 | - | yes (0) |
| numpy-out | 11.11 ms (10.68 ms-11.74 ms) | 11.13 ms | - | 0.985 | - | yes (0) |
| rust | 62.16 ms (60.61 ms-69.75 ms) | 124.6 ms | 126.5 ms | 0.176 | - | yes (1.1e-07) |
| clif | 273.8 ms (271.5 ms-300.1 ms) | 321.8 ms | 5.11 s | 0.04 | - | yes (1.1e-07) |
| device-cpu | 17.8 s (4.21 s-60.7 s) | 91.9 s | 5.44 s | 0.000616 | - | yes (1.1e-07) |
| device-metal | 3.541 ms (3.495 ms-3.731 ms) | 246.5 ms | 2.98 s | 3.09 | - | yes (1.1e-07) |

runner sanity: correct

### matmul {'n': 2048}  (load avg start [35.3, 52.6, 53.6], end [55.5, 48.4, 50.4])

| variant | median (min-max) | first | IO | x vs numpy | x vs expert | correct (max abs err) |
|---|---|---|---|---|---|---|
| numpy | 8.068 ms (7.369 ms-10.33 ms) | 9.98 ms | - | 1 | 0.96 | yes (6.6e-07) |
| scipy-sgemm | 34.25 ms (32.02 ms-36.54 ms) | 36.95 ms | - | 0.236 | 0.226 | yes (6.6e-07) |
| numpy-out | 7.743 ms (7.376 ms-8.398 ms) | 14.54 ms | - | 1.04 | 1 | yes (6.6e-07) |
| rust | 667 ms (647.9 ms-686.7 ms) | 687 ms | 10.45 ms | 0.0121 | 0.0116 | yes (1.4e-07) |
| clif | 50.3 s (46.3 s-55.1 s) | 56.7 s | 240.8 ms | 0.00016 | 0.000154 | yes (4.7e-09) |
| device-cpu | 25.8 s (2.95 s-41.8 s) | 33.9 s | 106.3 ms | 0.000312 | 0.0003 | yes (4.7e-09) |
| device-metal | 9.466 ms (9.46 ms-9.51 ms) | 29.69 ms | 88.86 ms | 0.852 | 0.818 | yes (1.2e-07) |

runner sanity: correct

### fused-expr {'n': 10000000}  (load avg start [55.5, 48.4, 50.4], end [45.4, 51.2, 51.5])

| variant | median (min-max) | first | IO | x vs numpy | x vs expert | correct (max abs err) |
|---|---|---|---|---|---|---|
| numpy | 6.089 ms (5.164 ms-6.55 ms) | 5.123 ms | - | 1 | 0.633 | yes (2.6e-07) |
| numexpr | 3.853 ms (3.764 ms-3.928 ms) | 4.263 ms | - | 1.58 | 1 | yes (2.6e-07) |
| numexpr-1t | 17.67 ms (16.64 ms-21.01 ms) | 17.75 ms | - | 0.345 | 0.218 | yes (2.6e-07) |
| numba | 3.238 ms (3.174 ms-3.707 ms) | 118.4 ms | - | 1.88 | 1.19 | yes (2.6e-07) |
| numba-parallel | 2.193 ms (1.874 ms-6.596 ms) | 185.8 ms | - | 2.78 | 1.76 | yes (2.6e-07) |
| rust | 28.16 ms (23.13 ms-30.33 ms) | 37.15 ms | 61.64 ms | 0.216 | 0.137 | yes (1.1e-07) |
| rust-lane | 623.7 ms (605.9 ms-652.3 ms) | 628.1 ms | 60.87 ms | 0.00976 | 0.00618 | yes (1.1e-07) |
| clif | 63.04 ms (60.05 ms-71.61 ms) | 86.1 ms | 1.34 s | 0.0966 | 0.0611 | yes (9.4e-08) |
| device-cpu | 7.67 s (2.09 s-26.1 s) | 53.6 s | 793.3 ms | 0.000794 | 0.000503 | yes (9.4e-08) |
| device-cpu-lane | 19.1 s (5.36 s-36.6 s) | 12.8 s | 938.6 ms | 0.000318 | 0.000201 | yes (1.1e-07) |
| device-metal | 1.259 ms (1.224 ms-1.616 ms) | 36 ms | 638.9 ms | 4.84 | 3.06 | yes (1.1e-07) |
| device-metal-lane | 1.277 ms (1.189 ms-1.301 ms) | 31.97 ms | 635.8 ms | 4.77 | 3.02 | yes (1.1e-07) |

runner sanity: correct

### ema-reset {'n': 10000000}  (load avg start [45.4, 51.2, 51.5], end [36.7, 48.9, 50.7])

| variant | median (min-max) | first | IO | x vs numpy | x vs expert | correct (max abs err) |
|---|---|---|---|---|---|---|
| numpy | 1.18 s (1.17 s-1.18 s) | 1.17 s | - | 1 | 0.0203 | yes (3.8e-07) |
| numba | 23.92 ms (23.84 ms-23.97 ms) | 71.95 ms | - | 49.2 | 1 | yes (3.8e-07) |
| numba-noreset | 23.96 ms (23.95 ms-24.02 ms) | 23.84 ms | - | - | 0.969 | yes (1.1e-07) |
| lfilter-noreset | 23.23 ms (23.13 ms-25.3 ms) | 25.11 ms | - | - | 1 | yes (1.2e-07) |
| rust | 132.8 ms (130.3 ms-137.1 ms) | 136.8 ms | 11.22 ms | 8.86 | 0.18 | yes (4.4e-08) |
| rust-noreset | 134.6 ms (132.1 ms-138.8 ms) | 134.5 ms | 11.22 ms | - | 0.173 | yes (4.4e-08) |
| clif | 24.43 ms (24.26 ms-24.88 ms) | 24.12 ms | 445.8 ms | 48.2 | 0.979 | yes (1.7e-08) |
| clif-noreset | 23.9 ms (23.67 ms-25.32 ms) | 24.35 ms | 445.8 ms | - | 0.972 | yes (1.7e-08) |

runner sanity: correct


## Results (2026-10-28, unit B: four more cases)

Same machine, same method, same `radix` build (`target/release/faber`, faber 1.16.0 at `28a6d8e073`) as
unit A, run in one pass (about 90 s, the studio far less loaded than in unit A: load average 12 to 17 on
18 cores, per-case values in each heading). Tables are the output of `report.py`. "x vs numpy" and
"x vs expert" are baseline median divided by variant median (above 1 is faster). Experts: `where-branch`
numexpr; `particles` Numba (serial); `hysteresis` Numba; `sum-reduce` NumPy's own `sum`. The other
expert variants are rows in each table. `device-cpu` was not run (see Method).

### where-branch {'n': 10000000}  (load avg start [12.9, 14.2, 25.2], end [12.5, 14.0, 24.8])

| variant | median (min-max) | first | IO | x vs numpy | x vs expert | correct (max abs err) |
|---|---|---|---|---|---|---|
| numpy | 38.28 ms (37.43 ms-42.09 ms) | 41.16 ms | - | 1 | 0.338 | yes (2.3e-07) |
| numexpr | 12.93 ms (11.48 ms-13.56 ms) | 10.89 ms | - | 2.96 | 1 | yes (1.7e-07) |
| numexpr-1t | 105.1 ms (104.7 ms-108.8 ms) | 107.4 ms | - | 0.364 | 0.123 | yes (1.7e-07) |
| numpy-masked | 155.1 ms (150.7 ms-158.7 ms) | 158.9 ms | - | 0.247 | 0.0834 | yes (2.3e-07) |
| numba | 70.57 ms (69.5 ms-72.58 ms) | 291.9 ms | - | 0.542 | 0.183 | yes (1.7e-07) |
| numba-parallel | 12.64 ms (10.31 ms-13.43 ms) | 115.6 ms | - | 3.03 | 1.02 | yes (1.7e-07) |
| rust | 150.3 ms (149.8 ms-152.5 ms) | 161.1 ms | 10.78 ms | 0.255 | 0.086 | yes (7.3e-08) |
| rust-lane | 208.6 ms (204.5 ms-217.2 ms) | 216.2 ms | 6.24 ms | 0.183 | 0.062 | yes (7.3e-08) |
| clif | 123.8 ms (121.9 ms-124.9 ms) | 124.3 ms | 249.5 ms | 0.309 | 0.104 | yes (7.3e-08) |
| device-metal | run failed (exit 1): error: E_DEVICE_UNSUPPORTED: kernel `wb_glyph` has no device kernel: device program constructor: kernel 0 decomposition failed: collection op TensorMath(Sin) has no kernel plan (no recipe and not an elementwise transform) | | | | | |
| device-metal-lane | 0.9761 ms (0.9345 ms-1.055 ms) | 11.3 ms | 96.25 ms | 39.2 | 13.2 | yes (5.7e-08) |

runner sanity: correct

### particles {'n': 128, 'steps': 100000}  (load avg start [12.5, 14.0, 24.8], end [12.8, 14.0, 24.6])

| variant | median (min-max) | first | IO | x vs numpy | x vs expert | correct (max abs err) |
|---|---|---|---|---|---|---|
| numpy | 534.9 ms (516.1 ms-548.5 ms) | 536.8 ms | - | 1 | 0.152 | yes (0) |
| numba | 81.44 ms (81.37 ms-81.58 ms) | 130.7 ms | - | 6.57 | 1 | yes (0) |
| numba-parallel | 9.789 ms (9.634 ms-9.831 ms) | 158.8 ms | - | 54.6 | 8.32 | yes (0) |
| rust | 81.14 ms (80.94 ms-86 ms) | 80.55 ms | 2.408 ms | 6.59 | 1 | yes (2.9e-08) |
| clif | 80.84 ms (74.3 ms-97.13 ms) | 90.56 ms | 0.01313 ms | 6.62 | 1.01 | NO (0.31) |
| device-metal | 3.356 ms (2.831 ms-5.257 ms) | 12.93 ms | 0.1123 ms | 159 | 24.3 | yes (2.9e-08) |

runner sanity: correct

### hysteresis {'n': 10000000}  (load avg start [12.8, 14.0, 24.6], end [14.5, 14.4, 24.6])

| variant | median (min-max) | first | IO | x vs numpy | x vs expert | correct (max abs err) |
|---|---|---|---|---|---|---|
| numpy | 391.5 ms (382 ms-405 ms) | 376.3 ms | - | 1 | 0.0175 | yes (0) |
| numba | 6.852 ms (6.665 ms-6.964 ms) | 40.68 ms | - | 57.1 | 1 | yes (0) |
| numpy-ffill | 41.89 ms (40.91 ms-44.35 ms) | 40.38 ms | - | 9.35 | 0.164 | yes (0) |
| rust | 74.38 ms (71.51 ms-79.75 ms) | 74.94 ms | 10.99 ms | 5.26 | 0.0921 | yes (0) |
| clif | 20.23 ms (18.9 ms-20.86 ms) | 21.24 ms | 202.5 ms | 19.4 | 0.339 | yes (0) |

runner sanity: correct

### sum-reduce {'n': 100000000}  (load avg start [14.2, 14.3, 24.5], end [17.4, 15.0, 24.5])

A `device-metal-grid` variant (direct rank-2 grid reduction into `tensor<f32,[1]>`, `kernel allsum`)
has since been added beside the historical row-partials `device-metal` route; its timing is not in this
table and comes from the next manual studio sweep.

| variant | median (min-max) | first | IO | x vs numpy | x vs expert | correct (max abs err) |
|---|---|---|---|---|---|---|
| numpy | 12.59 ms (12.06 ms-13.23 ms) | 11.29 ms | - | 1 | 1 | yes (0.66) |
| numpy-f64acc | 19.87 ms (18.59 ms-23.25 ms) | 18.52 ms | - | 0.634 | 0.634 | yes (0) |
| fsum | 2.07 s (2 s-2.1 s) | 1.9 s | - | 0.00607 | 0.00607 | yes (0) |
| numba-seq-f32 | 54.39 ms (53.09 ms-55.84 ms) | 92.37 ms | - | 0.231 | 0.231 | NO (1.6e+07) |
| numba-seq-f64 | 55 ms (54.38 ms-56.92 ms) | 86 ms | - | 0.229 | 0.229 | yes (0) |
| rust | 64.19 ms (62.3 ms-65.99 ms) | 79.87 ms | 63.85 ms | 0.196 | 0.196 | NO (1.6e+07) |
| rust-f64acc | 61.07 ms (60.55 ms-66.06 ms) | 62.12 ms | 63.85 ms | 0.206 | 0.206 | yes (0) |
| clif | 129.4 ms (124.2 ms-137.7 ms) | 136.6 ms | 2.26 s | 0.0973 | 0.0973 | yes (1.3) |
| clif-f64acc | 130.9 ms (126 ms-142.1 ms) | 128.7 ms | 2.26 s | 0.0962 | 0.0962 | yes (0) |
| device-metal | 5.172 ms (5.14 ms-5.386 ms) | 52.49 ms | 1.14 s | 2.43 | 2.43 | yes (1.3) |

runner sanity: correct

### sum-reduce: error against the exact sum

Exact sum of the stored f32 values (`math.fsum`): 49996728.6627537. Error is variant minus exact.

| variant | value | abs error | rel error | note |
|---|---|---|---|---|
| numpy `sum` (f32, pairwise) | 49996728.0 | -0.66 | -1.3e-8 | within half an f32 ulp (ulp is 4 at this size) |
| numpy `sum(dtype=float64)` | 49996728.66 | 0 | 0 | same as `fsum` to the printed digits |
| numba sequential f64 | 49996728.66 | 0 | 0 | |
| numba sequential f32 | 33554432.0 | -1.64e7 | -0.329 | stalls at 2^25: once the running sum is 2^25 an addend below 2 rounds away |
| Faber rust, `tensor.sum()` (f32) | 33554432.0 | -1.64e7 | -0.329 | the same stall: a sequential f32 fold (gap 10) |
| Faber rust, `reduce via sum … ↦ f64` | 49996728.66 | 0 | 0 | |
| Faber clif, sequential `f32` accumulator | 49996730.0 | +1.34 | +2.7e-8 | accurate only because clif does not round f32 per operation (gap 9) |
| Faber clif, f64 accumulator | 49996728.66 | 0 | 0 | |
| Faber Metal, row partials plus host sum (historical `device-metal`) | 49996730.0 | +1.34 | +2.7e-8 | within an f32 ulp of the exact sum; 100000 row sums of 1000, then a sum of 100000 partials |
| Faber Metal, rank-2 grid reduction (`device-metal-grid`) | 49996730.0 | +1.34 | +2.7e-8 | pending a fresh Metal run; +1.34 as measured for row partials, grid expected identical (same on-device f32 lane sums) |

NumPy's pairwise summation (blocks of 128 elements accumulated in 8 lanes, then a tree) is why
its f32 sum is accurate to about 1e-8 at no cost in time (12.6 ms). The repo tolerance (relative 1e-6,
about 50 on this sum) separates the stalled sequential f32 sums (-33%) from every other variant.


## Results (2026-10-28, unit C: the last four cases)

Same machine, build and method as unit A and B (`target/release/faber`, faber 1.16.0 at `28a6d8e073`), one
pass of about 12 minutes (the `knn` rust-tensor run alone is two minutes per repeat). The studio load was
17 to 60 on 18 cores (per-case values in each heading), so the multi-threaded rows are upper bounds. The
experts: `stencil-branch` parallel Numba; `sort` `np.sort`; `fft` `np.fft` (also `scipy.fft`, with one
thread and with all workers); `knn` parallel Numba (and `cKDTree`). In `knn`, "correct (max abs err)" holds
the number of wrong rows (0 for every variant; no variant disagrees with the float64 reference as a set).
For `stencil-branch` the `ndimage` row fails only on the whole-grid check (a few cells flip the threshold
branch because `ndimage.convolve` sums in double: max abs 2.3e-4); its 143 sampled cells pass. The rust
tensor row of `stencil-branch` fails because of gap 14, not arithmetic (one repeat is correct).

### stencil-branch {'n': 2048, 'steps': 100}  (load avg start [20.8, 18.6, 20.1], end [49.6, 28.6, 23.7])

| variant | median (min-max) | first | IO | x vs numpy | x vs expert | correct (max abs err) |
|---|---|---|---|---|---|---|
| numpy | 842.3 ms (834.1 ms-850.4 ms) | 886.6 ms | - | 1 | 0.25 | yes (0) |
| numba | 572.2 ms (571.8 ms-572.6 ms) | 1.71 s | - | 1.47 | 0.368 | yes (0) |
| numba-parallel | 210.7 ms (210.4 ms-211 ms) | 500.8 ms | - | 4 | 1 | yes (0) |
| ndimage | 1.93 s (1.86 s-2 s) | 1.86 s | - | 0.436 | 0.109 | NO (0.00023) |
| rust | 22.8 s (22.7 s-22.9 s) | 21.4 s | 5.999 ms | 0.0369 | 0.00923 | NO (0.044) |
| rust-list | 1.19 s (1.17 s-1.2 s) | 1.17 s | 7.825 ms | 0.71 | 0.178 | yes (2.8e-08) |
| clif | 10.9 s (10.8 s-11 s) | 10.7 s | 119.4 ms | 0.0771 | 0.0193 | NO (1.6e-05) |
| device-metal | 7.709 ms (7.621 ms-7.796 ms) | 23.48 ms | 50.66 ms | 109 | 27.3 | yes (2.8e-08) |

runner sanity: correct

### sort {'n': 10000000}  (load avg start [17.6, 17.9, 20.0], end [18.2, 18.0, 19.9])

| variant | median (min-max) | first | IO | x vs numpy | x vs expert | correct (max abs err) |
|---|---|---|---|---|---|---|
| numpy | 168.3 ms (162.8 ms-172.6 ms) | 168.3 ms | - | 1 | 1 | yes (0) |
| numpy-stable | 772.5 ms (747.2 ms-780.5 ms) | 775.9 ms | - | 0.218 | 0.218 | yes (0) |
| numpy-inplace | 178.8 ms (175.4 ms-184.5 ms) | 179.4 ms | - | 0.941 | 0.941 | yes (0) |
| rust | 171.9 ms (170.4 ms-176.3 ms) | 176.2 ms | 9.239 ms | 0.979 | 0.979 | yes (1e-07) |
| rust-expr | 198.9 ms (190 ms-200.1 ms) | 192.6 ms | 9.27 ms | 0.846 | 0.846 | yes (1e-07) |
| clif | 492.2 ms (481.5 ms-511.9 ms) | 476.9 ms | 234.6 ms | 0.342 | 0.342 | yes (1e-07) |

runner sanity: correct

### fft {'n': 1048576}  (load avg start [18.2, 18.0, 19.9], end [20.8, 18.6, 20.1])

| variant | median (min-max) | first | IO | x vs numpy | x vs expert | correct (max abs err) |
|---|---|---|---|---|---|---|
| numpy | 18.1 ms (17.09 ms-19.6 ms) | 19.64 ms | - | 1 | 1 | yes (0.00012) |
| numpy-c128 | 16 ms (15.63 ms-18.64 ms) | 16.84 ms | - | 1.13 | 1.13 | yes (0) |
| scipy-fft | 8.091 ms (7.617 ms-8.31 ms) | 12.24 ms | - | 2.24 | 2.24 | yes (0.00059) |
| scipy-fft-workers | 4.264 ms (2.542 ms-14.69 ms) | 6.325 ms | - | 4.24 | 4.24 | yes (0.00059) |
| rust | 1.54 s (1.48 s-1.58 s) | 1.52 s | 3.31 ms | 0.0118 | 0.0118 | yes (0.00028) |
| rust-list | build failed: error: cargo build exited with status exit status: 101 | | | | | |
| clif | 183.2 ms (171.9 ms-185.3 ms) | 183.6 ms | 52.54 ms | 0.0988 | 0.0988 | yes (9.4e-05) |
| device-metal | 3.524 ms (3.472 ms-3.859 ms) | 18.2 ms | 40.43 ms | 5.13 | 5.13 | yes (0.00028) |

runner sanity: correct

### knn {'n': 20000, 'dim': 16, 'k': 8}  (load avg start [49.6, 28.6, 23.7], end [19.9, 60.9, 51.1])

| variant | median (min-max) | first | IO | x vs numpy | x vs expert | correct (max abs err) |
|---|---|---|---|---|---|---|
| numpy | 3.83 s (3.8 s-3.85 s) | 3.93 s | - | 1 | 0.039 | yes (0) |
| cKDTree | 446.5 ms (439.2 ms-453.7 ms) | 475.8 ms | - | 8.57 | 0.335 | yes (0) |
| numba | 1.2 s (1.19 s-1.22 s) | 1.4 s | - | 3.18 | 0.124 | yes (0) |
| numba-parallel | 149.4 ms (142.5 ms-156.3 ms) | 489.8 ms | - | 25.6 | 1 | yes (0) |
| rust | 123 s (119 s-127 s) | 125 s | 2.675 ms | 0.0312 | 0.00122 | yes (0) |
| rust-list | 1.06 s (1.06 s-1.06 s) | 990.6 ms | 1.793 ms | 3.62 | 0.141 | yes (0) |
| clif | 29.9 s (29.9 s-30 s) | 30.8 s | 9.732 ms | 0.128 | 0.00499 | yes (0) |
| device-metal | 6.72 ms (6.702 ms-6.739 ms) | 20.38 ms | 4.003 ms | 569 | 22.2 | yes (0) |

runner sanity: correct


## Faber failures and gaps found (by name)

1. **`main args <name>` (CLI surface) on the rust target**: the emitted Rust declares the binding as
   `args` but reads `l_args` (`error[E0425]: cannot find value l_args`, any binder name gives the same
   `l_<name>`). On the clif target `faber build` refuses with `PKG001 package_mir_cli_surface_unsupported`.
   The runner accepts it (the drone package uses it). Worked around in the benchmark source by reading
   `process.argv()`, which all targets accept.
2. **clif cannot take any tensor program**: `faber build --target clif` on a tensor program stops with
   `PKG001 clif-policy` (capability classifier: tensors, vectors, matrices are a "device value" policy
   rejection), and the default output carries no message, only the code. The clif target also has no fs
   leaf (`leaves=clock`) and no argv. The clif variants are therefore separate list<f32> and scalar-loop
   programs that generate their inputs in the program.
3. **Whole-tensor elementwise kernel generic over a run-time extent (fixed)**: the initial benchmark
   found that `fn add<size N>(..){ o ⇇ a + b }` called with a run-time `let size N ← ..` tensor gave
   `E_DEVICE_UNSUPPORTED ... runtime-shaped elementwise kernel carries no runtime extent binding for its
   bounds guard`. The lane form (`for from a at [i] thread lane`) and a literal-extent signature worked.
   Hardware verification of the runtime-extent repair now passes on Apple M5 Max; see
   [`results/2026-11-02-metal-runtime-elementwise.md`](results/2026-11-02-metal-runtime-elementwise.md).
4. **Module-level `const size N` is not a tensor extent**: `tensor<f32, [N]>` with `const size N = ..` at
   module level is `SEM002 figura_unknown_index` (the in-block `let size N ← k` form is the only
   run-time extent spelling).
5. **A literal-extent kernel called with run-time-extent tensors passes `faber check` and fails at launch**
   as `invalid MIR: call argument type mismatch (expected tensor<f32, [1000]>, got tensor<f32, [<runtime:ScalarBinding>]>)`:
   a shape mismatch is reported as invalid MIR, not as a check diagnostic.
6. **Bulk byte decode needs literal extents** (`list<b8> ↦ tensor<f32, [..]> via le`, documented), so every
   case hard-codes its size in the source; the harness rewrites the literals for the short runner run.
7. **`--device cpu` does not scale and is slow**: about 45 ns per element on a whole-tensor `a + b`
   (10^6 elements: 43 ms at `--threads 1`, 47 ms at `--threads 9`, identical, so the whole-tensor stage
   is not being split across workers), 4 s to 60 s at 10^8 (first launch 92 s) with 9 GB resident under
   load (`--stats` shows the three inputs uploaded once, then 145 one-element downloads for the samples). The matmul on the cpu device is 3 s to 42 s.

8. **Metal: a whole-tensor select over lifted math does not lower** (`where-branch`, glyph form):
   `o ⇇ (x ≻ 0.0) ✓ x.sin() ⊙ (-x).exp() ✗ x.cos() ⊙ x ⊙ x` on `--device metal` fails with
   `E_DEVICE_UNSUPPORTED: kernel wb_glyph has no device kernel: ... collection op TensorMath(Sin) has no
   kernel plan (no recipe and not an elementwise transform)`. The fused arithmetic glyph form of unit A
   lowers, and the lane form with the same scalar math (`v.sin()`, `.exp()`, `.cos()` and `✓ ✗` on
   scalars) works on Metal, so the planner admits the math in a lane but not as a lifted tensor op.
9. **clif does not round `f32` arithmetic or `f32` stores to `f32`.** Probe: `mut f32 s ← 16777216.0`
   then four times `s ← s + 1.0` prints 16777220.0 on clif (and 16777220.0 for a `list<f32>` element
   updated the same way) and 16777216.0 on the runner and the rust target. Consequences measured here:
   `particles` on clif disagrees with the f32 reference on 127 of 128 particles (max abs 0.31 after 10^5
   steps), and `sum-reduce` on clif gives an f32 sequential sum close to the exact one instead of
   the f32 stall. `numeric-model.md` says floats round per operation at their width (line 324).
   Reported, not worked around.
10. **rust target: `tensor.sum()` of `f32` is a sequential `f32` fold.** 10^8 values summed to
    33554432.0 against an exact 49996728.66 (-33%), the same as a naive `f32` loop; the f64-accumulating
    `reduce via sum from x at [i, j] let v { return v ↦ f64 }` is exact. `numeric-model.md` row 17
    describes the runner as summing tensors exactly-then-rounded; the rust target does not match that
    description. (The runner was only run at n = 4096, where both are right.)
11. **Metal: no reduction to a scalar.** The corpus exemplar `corpus/cuda/summa-proof.fab`
    (`let f32 total ← a.sum(); out[0] ← total` in a kernel) run as `faber run --device metal` at [256]
    fails with `E_DEVICE_NONE_ADMITTED ... kernel 0 ABI synthesis failed: kernel must have either one
    buffer parameter or input*/output/index parameters`, and so does the same kernel at [100000] and
    at 10^8. A kernel returning `f32` fails the same way (`kernel parameter and return types must match`),
    and `reduce via sum from x at [i] thread lane let v { return v }` in a lane helper fails with
    `MIR-to-Metal unsupported: lane kernel statement other than assign: RuntimeCall FilumReduce`. What works,
    and is what the historical `device-metal` variant times: one lane per row writing a row partial sum,
    then `part.sum()` on the host over 100000 partials. *Update: one spelling now has device evidence for reducing to a scalar on
    Metal — the rank-2 grid form `out[[0]] ← reduce via sum from x at [r, c] thread lane let v ∴ v` into
    `tensor<f32,[1]>` (`workloads/numpy-bench/cases/sum-reduce/faber/src/main.fab:47-49`, `kernel allsum`) measured
    on Metal at 10^8: printed sum 49996730.0 (2.48 ms against the row-partials 3.01 ms), timed as the
    `device-metal-grid` variant and to be re-checked on device after merge. The `a.sum()`,
    kernel-return-`f32`, and lane-helper spellings above remain failed per the evidence here.*
12. **rust target: a `thread lane` loop whose source is the `mut` output tensor emits invalid Rust.**
    `for from out at [i] thread lane let o { ... out[[i]] ← acc }` (the loop source is the written
    parameter) gives `error[E0502]: cannot borrow *p_out as mutable because it is also borrowed as
    immutable` from cargo; a separate read-only domain tensor as the source (the `dom` pattern of
    `corpus/kernel/region.fab`) builds. `faber check` accepts both.
13. **`tensor<f32, [N]>` select on the rust target is a chain of whole-tensor temporaries, and the f32
    transcendental functions go through f64** (not a failure, a cost): see the first read.
14. **rust target: `copy` of a tensor aliases the source** (`stencil-branch`, rust tensor variant). `a ← copy x` is emitted as
    `l_a = l_x.clone()`, and `Tensor<T>` is `{ data: Arc<Mutex<Vec<T>>>, … }` with a derived `Clone`, so the
    "copy" shares storage and a later `step(…, &mut l_a)` overwrites `x`. With one repeat the program is
    correct (checked: max abs 2.8e-8), with two the second repeat starts from the evolved grid (S,0 0.5031 against
    0.4944) and the benchmark's check fails (max abs 0.044). The language says `copy` duplicates deeply.
15. **rust target: a plain integer variable used to read a `mut list<f32>` parameter is emitted without `as usize`.**
    The list FFT (`re[i]`, `re[j]`, `re[i1]` with `i`, `j`, `i1` locals) gives eight
    `error[E0277]: the type [f32] cannot be indexed by i64` at `(*p_re)[l_i]`, while the write `re[i] ← …` is emitted
    `(*p_re)[(l_i) as usize]`. The same source builds on clif, so the `fft` `rust-list` row is a build failure. (The
    list programs of the other cases use expression indices such as `a[row + j]`, which are cast.)
16. **Kernel independence check refuses lane bodies that write more than their own coordinate.** A radix-2 butterfly lane
    that writes positions `i0` and `i1` gives `SEM010 filum_independence_unproven` (`write_not_own…`/`inconsistent…`),
    and so does a lane writing `o[[q, 0]]` … `o[[q, 7]]` (eight columns of its own row; `inconsistent_written_coordinate`).
    Both were rewritten: the FFT in gather form (a lane per output element, each reading its two inputs), `knn` with
    eight output tensors written at `[q]`.
17. **Kernel integer-range prover rejects ordinary index arithmetic.** `SEM008 nucleum_extent_unproven` (an index computed
    from a run-time `i32` stride), `nucleum_trapping_store` (`store of width i32/u32 may trap`: an index kept in a
    cell and stored to a tensor), `nucleum_wide_integer` (a `for range` variable is `i64`) and `nucleum_wide_intermediate`.
    The lane index binder is neither `i32` nor `u32` (`SEM011 numeric_arithmetic_operands_identical` against both), so locals
    derived from it must be `let _`. Consequences here: the FFT stage sizes had to be literals (20 generated kernels, one per
    stage, `cases/fft/gen.py`), and `knn` keeps the neighbour indices in `f32` cells (exact below 2^24) and writes `f32` tensors.
18. **No device sort, and no FFT in gradus.** The Metal emitter has no sort recipe (a search of `radix-mir-metal` finds only Rust-side `sort` calls and no
    sort collection op), so `sort` and `sort via` are host
    code on every target. `gradus/src` has no FFT either (`grep -ri fft` finds nothing in gradus or radix `lib`); the case
    writes its own.
19. **clif list loops are 3x to 28x slower than the same source built for rust.** `knn` 29.9 s against 1.06 s, `stencil-branch`
    10.9 s against 1.19 s, `sort` 492 ms against 172 ms (the library sort). The generated loops are evidently not
    bounds-check-eliminated, hoisted or vectorised (not diagnosed further); it ties Numba only on the scalar loop of `ema-reset`.
20. (unit A gap 9 recurs) clif's un-rounded f32 arithmetic makes `stencil-branch` clif fail: threshold flips give max abs
    1.6e-5 against the f32 reference.
21. **rust target tensors are 20x to 120x slower than rust lists for the same loop.** `stencil-branch` 22.8 s (tensors)
    against 1.19 s (lists); `knn` 123 s against 1.06 s. Element access is `Tensor::index_get` through the general
    `accipe` path on `Arc<Mutex<Vec<T>>>` storage (unit A measured 13 ns to 62 ns per access); the list version is a plain
    `Vec<f32>` index. This is the single largest CPU cost found in the whole spike.

## First read: why each Faber variant lands where it does

* **rust target, `big-add` (0.18x numpy) and `fused-expr` glyph (0.22x)**: the generated Rust for
  `o ⇇ a + b` is `o.write_values(&a.addita(&b))`: the add allocates a temporary tensor, then copies it
  into `o`; the fused expression is five such operations (`multiplica` x3, `addita`, `subtrahe`), each
  allocating its own full-size temporary, then the copy. The call site also clones both read-only tensor arguments (`add(l_a.clone(), l_b.clone(),
  &mut l_o)`) every call, 800 MB of copying for `big-add`. About five passes over memory against NumPy's
  one explains the 5x. `@ kernel` functions on this target are plain host functions: no threads, no fusion.
* **rust target, lane kernel (`fused-expr` rust-lane, 0.01x) and `ema-reset` (133 ms, 5.5x behind
  Numba)**: element access is `Tensor::index_get(&[i])`, which goes through the generic N-d,
  view-and-edge-policy-aware `accipe` path on every element (62 ns per element for the 7 accesses of the
  fused lane body, 13 ns per element in the EMA loop). A direct `data[i]` for standard-layout
  tensors with a proven in-range index would be the obvious cut.
* **rust target, `matmul` (667 ms, 80x behind Accelerate)**: scalar code at about 26 GFLOP/s, single
  thread, no blocking, no SIMD tiling, no AMX or threads. The expected "not Faber on CPU" result.
* **clif, `ema-reset` (24.4 ms, 0.98x of Numba, 48x faster than the natural NumPy loop)**: the one place
  Faber is at the expert's level, and on the same ground (a compiled scalar loop, no per-element
  overhead beyond bounds checks). 2.4 ns per element, equal to Numba. This is the case that favours
  Faber, and only the clif build shows it; the rust build (133 ms) is 9x faster than natural NumPy
  but 5.5x behind Numba.
* **clif, `big-add` (0.04x), `fused-expr` (0.10x), `matmul` (50 s)**: serial `list<f32>` loops with a bounds
  check on every access (7 accesses in `fused-expr`: 6 ns per element), no vectorisation, no threads. The
  matmul figure is the textbook i-k-j loop at 5.8 ns per multiply-add.
* **Metal (`--device metal`)**: `fused-expr` 1.26 ms is 4.8x numpy and 3.1x numexpr (glyph and lane
  forms identical, so the whole-tensor expression is fused on the device); `big-add` 3.5 ms is 3.1x numpy
  (about 340 GB/s of the 1.2 GB moved, which suggests the host buffers are used without a copy);
  `matmul` 9.5 ms is 0.85x of Accelerate (about 1.8 TFLOP/s in f32), within 20% of the vendor BLAS.
  The cost is the first launch (30 to 250 ms) and the IO: the runner-hosted decode of the inputs takes
  0.09 s to 3.0 s (Metal rows; 5.4 s on `device-cpu`), against 0.01 to 0.2 s for the compiled rust build.
* **`device-cpu`**: see gap 7: roughly the speed of an interpreter evaluating the kernel per element,
  not of compiled code on 9 workers.
* **Python baselines**: `big-add` is memory-bound (about 110 GB/s from one NumPy thread, no allocation
  effect: `numpy-out` is the same); the fused expression gains only 1.6x from numexpr and 2.8x from
  parallel Numba because NumPy's six passes are cheap on this memory system; the natural-NumPy EMA loop
  is 1.2 s for 10^7 samples, 49x slower than Numba, and `lfilter` (no reset) is no faster than the
  Numba loop that does reset (23 ms against 24 ms).

### Unit B

* **`where-branch` (expected to favour Faber).** On the CPU it does not: natural NumPy 38 ms, numexpr
  12.9 ms, parallel Numba 12.6 ms, serial Numba 70.6 ms, Faber clif 124 ms, rust glyph 150 ms,
  rust lane 209 ms. NumPy evaluating both branches is cheap because its `f32` `sin`/`exp`/`cos` are
  SIMD loops (about 4 ns per element for the whole expression); the masked "smart NumPy" form is four
  times slower (155 ms; the boolean gather and scatter evidently cost more than the second branch they save). The generated
  Rust explains Faber's CPU numbers: the glyph form lowers to a `convert_elements` per math call and
  a `multiplica` per product, each allocating a 40 MB temporary, then `lift_with3` for the select and a
  copy into `o` (about ten passes); the lane form is one loop but pays `index_get`/`index_set` per
  element and calls `(x as f64).sin() as f32` (a double-precision libm call per element, 21 ns per
  element in all). clif at 12 ns per element is the closest to the compiled-scalar floor (serial Numba
  7 ns). The favourable result is Metal: the lane form runs in 0.98 ms, 39x natural NumPy and 13x
  numexpr or parallel Numba (the limit is the transcendental throughput of the GPU, not memory), while the glyph form is declined by name (gap 8). So the
  win exists only with a device and only in the lane spelling.
* **`particles` (expected to favour Faber).** It does, and by the most of any case. Natural NumPy
  needs 535 ms (5.3 us per step for a dozen-plus NumPy calls on 128 elements: call overhead
  dominates, which Numba removes: 81 ms serial, 9.8 ms with `prange`). Faber on rust is 81 ms, equal
  to serial Numba (6.3 ns per particle-step each), and clif is the same speed (81 ms) but wrong
  (gap 9). On Metal, one lane per particle with the 10^5-step loop inside the lane takes 3.4 ms:
  159x NumPy, 24x serial Numba and 2.9x parallel Numba on 16 threads. Only 128 lanes are running (four
  SIMD groups), so the run is bound by the dependent chain of one step (34 ns per step, about ten
  dependent floating-point operations), not by throughput; more particles would cost almost nothing
  until the GPU fills. The results are bit-identical to the rust target and the f32 Numba reference
  (all 128 printed positions equal), so Metal shows no fused-multiply-add effect here. A time loop inside a `thread lane` body lowers and runs
  on Metal with no workaround.
* **`hysteresis` (expected to favour Faber).** Against natural NumPy yes: clif is 19x faster and the
  rust target 5x. Against the experts it does not win: Numba is 6.9 ms; clif 20 ms (3x slower), rust
  74 ms (11x slower; the loop calls `index_get(&[i])` per sample, the same generic-accessor cost seen in
  unit A, and compares through `f64`). The premise that NumPy needs a Python loop is only half true:
  the vectorised forward-fill form (`np.maximum.accumulate` over the last set-or-reset index) is exact,
  has no loop, and takes 41.9 ms, 9x faster than the NumPy loop and 2x slower than clif. The natural
  loop is itself only 392 ms (39 ns per sample): the state changes in about 5% of samples, so the
  branch is predictable and the interpreter overhead is the whole cost. No Metal variant: it is a
  sequential state machine, and a data-parallel version (each lane looks back to the last set-or-reset
  marker for its chunk's initial state, then scans its chunk and counts) was not attempted.
* **`sum-reduce` (expected NOT to favour Faber on CPU).** Confirmed on speed: NumPy sums 10^8 f32
  in 12.6 ms and is accurate to 1.3e-8; Faber's rust host reduction is 64 ms (5x slower) and clif 129 ms
  (10x slower), and both are sequential accumulates. The interesting part is
  accuracy: the rust `tensor.sum()` returns 33554432.0 for a true 49996728.66 (gap 10), exactly the
  answer of a naive `f32` loop, while NumPy's pairwise summation avoids it for free. The f64
  accumulator costs nothing extra in Faber (61 ms against 64 ms) and is exact, so the fix for the
  accuracy is a default, not a price. Metal wins (5.2 ms, 2.4x NumPy, about 77 GB/s over the 400 MB),
  but through a device reduction that at the time only the row-partials workaround provided (gap 11);
  a direct rank-2 grid variant (`device-metal-grid`) has since been added beside it (see the gap 11
  update). Its first launch is 52 ms and the runner-hosted decode of the 400 MB input is 1.1 s
  (IO column). clif's near-exact f32 sum is the artefact of gap 9, not a strength.

### Unit C

* **`stencil-branch` (expected to favour Faber).** On Metal, yes by a wide margin: 7.7 ms for 100 steps of a 2048 x 2048
  grid (77 us per step including the launch; the grid is 16 MB, so it stays in cache: about 1.2 TB/s of load and store traffic), 109x natural NumPy
  (842 ms: four `np.roll` copies and both branches every step) and 27x parallel Numba (211 ms; serial Numba 572 ms). The
  host time loop with two ping-pong launches per turn costs nothing visible, and the result matches the reference to
  2.8e-8. On the CPU it does not: the list program on the rust target is 1.19 s (0.71x NumPy, 2.1x slower than serial Numba),
  the same code on clif 10.9 s, and the tensor program on rust 22.8 s (gaps 19, 21). `scipy.ndimage` is slower than NumPy's
  rolls here (1.93 s) and not bit-identical (its double-precision sum flips a few threshold cells).
* **`sort` (expected NOT to favour Faber).** Confirmed as a tie, not a loss: the rust target's list `sort()` takes 172 ms against
  `np.sort`'s 168 ms (0.98x), `sort via asc from` 199 ms, and NumPy's `kind="stable"` is 4.6x slower than both (773 ms).
  clif's 492 ms is the library sort compiled by Cranelift's host (0.34x). Both sorts are host-only: there is no device sort
  in the Metal backend (gap 18), so the case has no Metal row. At 17 ns per element none of the CPU sorts is bandwidth-bound; a
  parallel or SIMD sort would be the lever.
* **`fft` (expected NOT to favour Faber).** The expectation holds on the CPU and fails on Metal. The hand-written radix-2 FFT
  takes 183 ms on clif (0.099x pocketfft's 18.1 ms), 1.54 s with tensor kernels on the rust target (0.012x), and the list
  version does not build for rust (gap 15). On Metal the 20 gather-form stages run in 3.52 ms, 5.1x `np.fft`, 2.3x `scipy.fft` on
  one thread and 1.2x `scipy.fft` with all workers (4.26 ms); first launch 18 ms. The error is 2.8e-4 max abs against the
  complex128 reference (pocketfft complex64: 1.2e-4), inside the documented bound of 8.4e-3. Caveats: the twiddle table
  is plan data supplied untimed, the input is already on the device, and the stage kernels had to be generated with literal
  sizes (gap 17), so this is a measured kernel win, not an ergonomic one.
* **`knn` (expected to favour Faber on Metal).** It does, the largest ratio of the 12 cases: 6.72 ms against 3.83 s natural
  NumPy (569x), 447 ms for `cKDTree` (66x; a KD-tree in 16-D is close to brute force) and 149 ms for parallel Numba (22x);
  that is 2e10 floating-point operations in 6.7 ms, about 3 TFLOP/s. All variants return the reference neighbours on
  all 20,000 queries (0 wrong rows, 0 rows differing as sets). The lane-per-query form needed eight output tensors and `f32`
  index cells (gaps 16, 17). On the CPU the list program on rust (1.06 s) equals serial Numba (1.2 s); the tensor program is
  116x slower (123 s) and clif is 28x slower (29.9 s).

## Closing summary: where Faber wins and loses, across all 12 cases

"x np" is natural NumPy median over the variant median; "x exp" the expert's. The best variant per target is shown
(for `stencil-branch` and `knn` the rust column is the list program; the tensor program is 19x and 116x slower). WRONG marks a
variant that fails the correctness check.

| case | numpy | expert | Faber rust | Faber clif | Faber Metal |
|---|---|---|---|---|---|
| big-add | 10.9 ms | - | 62.2 ms (0.18x np) | 274 ms (0.04x np) | 3.54 ms (3.1x np) |
| matmul | 8.07 ms | 7.74 ms | 667 ms (0.012x np) | 50.3 s (0.00016x np) | 9.47 ms (0.85x np, 0.82x exp) |
| fused-expr | 6.09 ms | 3.85 ms | 28.2 ms (0.22x np, 0.14x exp) | 63 ms (0.097x np) | 1.26 ms (4.8x np, 3.1x exp) |
| ema-reset | 1.18 s | 23.9 ms | 133 ms (8.9x np, 0.18x exp) | 24.4 ms (48x np, 0.98x exp) | no kernel form |
| where-branch | 38.3 ms | 12.9 ms | 150 ms (0.25x np, 0.086x exp) | 124 ms (0.31x np, 0.1x exp) | 0.976 ms lane form (39x np, 13x exp); glyph form fails |
| particles | 535 ms | 81.4 ms | 81.1 ms (6.6x np, 1.0x exp) | 80.8 ms (6.6x np) WRONG | 3.36 ms (159x np, 24x exp) |
| hysteresis | 392 ms | 6.85 ms | 74.4 ms (5.3x np, 0.092x exp) | 20.2 ms (19x np, 0.34x exp) | no kernel form |
| sum-reduce | 12.6 ms | 12.6 ms | 64.2 ms (0.2x np) WRONG | 129 ms (0.097x np) | 5.17 ms (2.4x np), `device-metal` row partials (historical); `device-metal-grid` added, timing pending the next sweep |
| stencil-branch | 842 ms | 211 ms | 1.19 s (0.71x np, 0.18x exp) | 10.9 s (0.077x np) WRONG | 7.71 ms (109x np, 27x exp) |
| sort | 168 ms | 168 ms | 172 ms (0.98x np) | 492 ms (0.34x np) | no device sort |
| fft | 18.1 ms | 18.1 ms | 1.54 s (0.012x np) | 183 ms (0.099x np) | 3.52 ms (5.1x np; 1.2x scipy all workers) |
| knn | 3.83 s | 149 ms | 1.06 s (3.6x np, 0.14x exp) | 29.9 s (0.13x np, 0.005x exp) | 6.72 ms (569x np, 22x exp) |

**Metal.** Faber on Metal beats natural NumPy in 8 of the 9 cases that have a Metal row (all but `matmul`, 0.85x, within 20% of
Accelerate), by 2.4x to 569x, and beats the named expert in 7 of them (`fused-expr`, `where-branch`, `particles`,
`stencil-branch`, `knn`, `sum-reduce`, and `fft` against `np.fft`; against `scipy.fft` with all workers `fft` is 1.2x). The
wins are largest where the work is dependent per-lane compute with small data (`particles` 159x, `knn` 569x) or a
cache-resident repeated step (`stencil-branch` 109x), and smallest where the case is bandwidth-bound (`big-add` 3.1x, `sum-reduce`
2.4x). Four cases have no Metal row because they are sequential (`ema-reset`, `hysteresis`) or have no device kernel
(`sort`). Every Metal win needed a spelling the compiler accepts, not the natural one (gaps 8, 11, 16, 17).
For gap 11 the rank-2 grid spelling has since landed for `sum-reduce` (the `device-metal-grid` variant);
the other gap-11 forms stand.

**rust target.** It beats natural NumPy only where NumPy needs a Python loop (`ema-reset` 8.9x, `particles` 6.6x, `hysteresis`
5.3x, and `knn` with lists 3.6x), ties on `sort` (0.98x), reaches the expert once (`particles` 1.0x serial Numba), and loses
elsewhere, by 1.4x (`stencil-branch` lists) to 83x (`matmul`). The rust target's tensor path costs a further 20x to 120x
(gap 21), and its default `f32` sum is wrong (gap 10).

**clif.** It beats natural NumPy only against Python loops (`ema-reset` 48x, `hysteresis` 19x, `particles` 6.6x but WRONG) and
ties Numba once (`ema-reset`, 0.98x). Everywhere else it is 3x to 6000x slower than NumPy and 3x to 28x slower than the same
source on the rust target (gap 19). Three of its results are wrong because it does not round `f32` (gap 9).

**Ranked improvement list** (by measured impact on the spike; each item names the evidence)

1. **Rust-target tensor access and `copy`** (gaps 14, 21, and unit A's element-access finding). Give standard-layout tensors a
   direct slice path for proven-in-range indices (no per-element mutex and edge-policy resolution), make `copy` deep, stop
   cloning read-only arguments at call sites. Evidence: `stencil-branch` 22.8 s vs 1.19 s, `knn` 123 s vs 1.06 s,
   `hysteresis` 74 ms vs clif's 20 ms, `ema-reset` 133 ms vs 24 ms, fused-lane 0.01x.
2. **Fuse elementwise tensor chains on the rust target into one loop** (no temporaries): `big-add` 0.18x, `fused-expr` 0.22x,
   `where-branch` 0.25x are all temporaries plus copy-out, and `f32` `sin`/`exp`/`cos` go through `f64` per element
   (21 ns per element in `where-branch`).
3. **clif `f32` rounding** (gap 9, an open compiler item) and **rust `tensor.sum()` accuracy** (gap 10, an open compiler item): wrong
   answers in `particles`, `stencil-branch`, `sum-reduce`. Correctness first; the sum fix is a default (the f64 accumulator costs
   nothing: 61 ms vs 64 ms).
4. **Metal kernel surface** (gaps 8, 11, 16, 17, an open compiler item for the first three): scalar reductions, math inside a
   lifted select, lanes that write more than their own coordinate, and an integer-range prover that accepts ordinary index
   arithmetic (run-time strides, index-valued cells). Each of these forced a contorted rewrite in a winning case
   (`sum-reduce` row partials — superseded by the rank-2 `device-metal-grid` variant; the other gap-11 forms
   remain, `fft` generated literal kernels, `knn` eight outputs and `f32` indices).
5. **clif list-loop code quality** (gap 19): bounds-check elimination for loops over a known extent, loop-invariant hoisting
   and, if possible, vectorisation. 3x to 28x behind the rust target on the same source; the default native host should not
   lose a `knn` to a 29.9 s run.
6. **rust-target codegen defects**: the `as usize` omission on list reads (gap 15) and the `thread lane` borrow clash
   (gap 12): both are build failures on valid programs.
7. **CPU matmul** (unit A): a blocked, SIMD micro-kernel with threads, or a BLAS call, against 667 ms (80x behind Accelerate).
8. **`device-cpu`** (unit A gap 7): it does not scale across workers and is 100x to 10^4x off the compiled targets.
9. **Libraries that are missing** (gap 18): a sort (host parallel and device), a scan, and an FFT (gradus has none); the
   spike's own radix-2 FFT is already 5x NumPy on Metal and would be the starting point.
10. **Start-up and IO on the device path**: the first Metal launch (12 to 52 ms) and the runner-hosted bulk decode of inputs
    (1 s to 3 s for 400 MB), which dominate any single-shot use.

## Reproduce

```text
~/work/ianzepp/studio-pool/scripta/studio-exec <worktree> -- bash -c \
  '~/venvs/numpy-bench/bin/python -u workloads/numpy-bench/bench.py --out /path/to/lanes/tmp/nb-results/run.json'
scp studio-lan:/path/to/lanes/tmp/nb-results/run.json workloads/numpy-bench/results/<date>.json
python3 workloads/numpy-bench/report.py workloads/numpy-bench/results/<date>.json
~/venvs/numpy-bench/bin/python workloads/numpy-bench/check.py workloads/numpy-bench/results/<date>.json
```

`--cases a,b`, `--skip-python`, `--skip-faber`, `--only-variants rust,clif` and `--merge` (replace only
the named variants in an existing results file) select parts. `NB_DATA` moves the input directory
(default `~/numpy-bench-data`), `NB_WORK` the build directory. About 16 minutes for the whole of unit A
on a loaded studio; unit B alone is about 90 s on a lightly loaded one, and unit C about 12 minutes (the `knn` rust-tensor run is two minutes per repeat).
