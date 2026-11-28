# bio-md: molecular-dynamics trajectory analysis, Faber against the Python biology stack

Benchmark spike, 2026-10-28, studio (Apple M5 Max, 18 cores, 36 GB), `radix` peer/bio-md at 28a6d8e073.
Everything is on the studio. **The studio is shared: load average was 24-50 on 18 cores for the whole
run** (see `results/bench-2026-10-28.log`, `LOAD_*` lines), so absolute times are noisy by perhaps 15%
(two full runs of the Rust variant: 0.81/0.56/8.2 s and 0.97/0.67/8.8 s). Every ratio below is far outside
that. Medians of 5 repeats; min is in `results/2026-10-28.json`.

## Workload

`gen.py` writes `traj.f32`: raw little-endian float32, `[2000 frames, 5000 atoms, 3]` (120 MB), seeded
(`default_rng(20261028)`), no downloads. A 3.8 A-bond chain folded into a 32 A sphere, then per frame an
Ornstein-Uhlenbeck fluctuation of every atom (stationary std 1.85 A/axis) under a drifting rigid rotation
and translation (so superposition matters). Rg 23.2-23.5 A, RMSD to frame 0 up to 3.3 A, 2.7% of pair-frames
in contact, 18 pair-frames within 4e-6 A of the 8 A cutoff. It also writes the float64 reference
(`ref.npz`: SVD-Kabsch with explicit rotation, Rg, contact counts) computed from the same float32 values.

Three analyses, each per frame:
1. RMSD against frame 0 after optimal superposition (all 5000 atoms, unweighted).
2. Contact map: for each of the 124,750 pairs of the first 500 atoms, the number of frames with d <= 8 A.
3. Radius of gyration (unweighted).

Data is read once by every variant; load time is reported separately and never in the timed region.

## Variants

| variant | what | notes |
|---|---|---|
| `numpy` | natural NumPy, loop over frames in Python | RMSD: float64 SVD + sign fix (Kabsch); contacts: float32 broadcasting |
| `mdanalysis` | `rms.RMSD`, `radius_of_gyration()`, `distance.self_distance_array` | in-memory `MemoryReader`, no format conversion; contacts are float32 inside the C code |
| `mdtraj` | `md.rmsd`, `md.compute_rg`, `md.compute_distances` | `md.Trajectory(xyz)` in memory, units are labels only; float32 SSE QCP. **`md.rmsd` centres the trajectory array in place** (the bench gives it a private copy; found when Numba then read slightly different data) |
| `numba` / `numba_par` | `@njit` QCP, Rg, contacts; `_par` is `prange` over frames / pair rows (18 threads) | jit compile (1.0 s / 1.6 s) excluded; float64 from the float32 file |
| `rust` | `faber build -t rust --release src/host.fab` | single thread, float64 arithmetic over the f32 tensor |
| `clif` | `faber build -t clif` | **cannot run this workload**, see Failures; scalar-only stand-in below |
| `metal` | `faber run --device metal src/device.fab` | f32; one lane per frame for RMSD and Rg, one lane per pair for contacts; timed region = launch + readback of one element; the first repeat carries kernel compile |

Faber RMSD is QCP (Theobald; Liu, Wang, Wang): Faber has no SVD, eigensolver or det, so the top eigenvalue
of Horn's 4x4 key matrix is found by Newton iteration on its characteristic quartic. NumPy's Kabsch and the
reference use SVD. Numba uses the same QCP code as Faber, so Numba against Faber-Rust is the same algorithm.

## Results (studio, 2000 frames x 5000 atoms; 125k pairs)

Speedup columns: `median(NumPy) / median(variant)` and `median(best expert) / median(variant)`, best expert
= the faster of MDAnalysis and MDTraj on that analysis (> 1 is faster).

**RMSD vs frame 0 (QCP / Kabsch)**

| variant | median s | vs NumPy | vs best expert | correct |
|---|---|---|---|---|
| numpy | 0.142 | 1x | 0.12x | yes (f64) |
| mdanalysis | 0.313 | 0.46x | 0.06x | yes (QCP f64) |
| mdtraj (best expert) | 0.0175 | 8.1x | 1x | yes (f32 bound) |
| numba | 0.0321 | 4.4x | 0.55x | yes (QCP f64) |
| numba_par | 0.0106 | 13x | 1.7x | yes (QCP f64) |
| **faber rust** | 0.967 | 0.15x | 0.018x | yes (QCP f64) |
| **faber metal** | 0.00252 | 57x | 7.0x | yes (f32 bound) |

**Radius of gyration**

| variant | median s | vs NumPy | vs best expert | correct |
|---|---|---|---|---|
| numpy | 0.112 | 1x | 1.5x | yes (f64) |
| mdanalysis | 0.329 | 0.34x | 0.50x | yes (f64) |
| mdtraj (best expert) | 0.164 | 0.68x | 1x | yes (f32 bound) |
| numba | 0.0161 | 6.9x | 10x | yes (f64) |
| numba_par | 0.00903 | 12x | 18x | yes (f64) |
| **faber rust** | 0.674 | 0.17x | 0.24x | yes (f64) |
| **faber metal** | 0.00240 | 46x | 68x | yes (f32 bound) |

**Contact map (125k pairs x 2000 frames = 250M pair-frames)**

| variant | median s | vs NumPy | vs best expert | correct |
|---|---|---|---|---|
| numpy | 6.95 | 1x | 0.054x | yes |
| mdanalysis (best expert) | 0.374 | 19x | 1x | yes |
| mdtraj | 0.552 | 13x | 0.68x | yes (2 pairs differ by 1 frame, both within the near-cutoff allowance) |
| numba | 0.708 | 9.8x | 0.53x | yes |
| numba_par | 0.104 | 67x | 3.6x | yes |
| **faber rust** | 8.77 | 0.79x | 0.043x | yes (exact) |
| **faber metal** | 0.00389 | 1780x | 96x | yes (exact, all 124,750 pairs) |

**Rust read-region change (paired run, 2026-11-24)**

The Rust target was measured at the commit before the first read-region change and at the second
change's merge, in one session on Apple M5 Max with the same data and 5 repeats. Both runs pass every
bound in `check.py` and report the same errors. Load average was 13.4 before the first run and 44.8
when the second started; the second run is faster despite the higher load.

| analysis | before median s | after median s | after/before | before min s | after min s |
|---|---|---|---|---|---|
| rmsd | 0.839 | 0.0650 | 12.9x | 0.788 | 0.0644 |
| rg | 0.575 | 0.0509 | 11.3x | 0.554 | 0.0509 |
| contacts | 7.55 | 0.806 | 9.4x | 7.16 | 0.795 |

`before` is `d940e6923d`, the parent of the first read-region change; `after` is `034648f12b`, the
merge of the second. Rows are in `results/2026-11-24.json`; raw logs and checks are
`results/bench-2026-11-24-{before,after}.log` and
`results/check-2026-11-24-{before,after}.json`.

**Rust rank-three plain-slice change (paired run, 2026-11-24)**

The same before and after were measured again in one session on Apple M5 Max after the rank-three
plain-slice change, with the same data and 5 repeats. Both runs pass every bound in `check.py` and
report the same errors. Load average was 10.3 before the first run and 10.6 when the second started.

| analysis | before median s | after median s | after/before | before min s | after min s |
|---|---|---|---|---|---|
| rmsd | 0.809 | 0.0258 | 31.3x | 0.751 | 0.0258 |
| rg | 0.570 | 0.0236 | 24.1x | 0.521 | 0.0236 |
| contacts | 7.28 | 0.756 | 9.6x | 6.88 | 0.750 |

`before` is `d940e6923d`, the parent of the first read-region change; `after` is `61860903a7`, which
contains the rank-three plain-slice change. The before binary is the one built at `d940e6923d` for the
earlier paired run; the after binary was built in this session. Rows are in
`results/2026-11-24-ranklink.json`; raw logs and checks are
`results/bench-2026-11-24-ranklink-{before,after}.log` and
`results/check-2026-11-24-ranklink-{before,after}.json`.

Setup, kept out of the timed regions (seconds): np.fromfile 0.01; MDAnalysis Universe 0.35; MDTraj
Trajectory 0.09; Numba jit 1.0 / 1.6; Faber-Rust file read 0.03 (bulk `list<b8> -> tensor via le`);
Faber-Metal file read 0.36 (MIR runner); Metal process wall 1.2 s; Faber-Rust process wall 52 s is the
sum of all five repeats (the run time, not a build time). Builds: faber release 4m47s cold; generated
Rust crate 15-27 s.

**Faber on clif: no row.** `faber build -t clif host.fab` fails (CODEGEN001, below). The scalar stand-in
(`src/scalar.fab`, generated by `mk_scalar.py`: the same QCP/Rg/contacts code over a procedural, unstored
trajectory, 100 frames x 5000 atoms, 500 contact atoms, wall measured around the process):

| target | seconds (3 runs) | checksum |
|---|---|---|
| rust (rustc, release) | 0.65-0.69 | sum_rmsd 89.8621863369815, sum_rg 3004.5438290693287, contacts 1655135 |
| clif (Cranelift) | 3.18-3.21 | identical (bitwise equal floats) |

So Cranelift is 4.8x slower than rustc on the same scalar Faber, with bit-identical results.

## Correctness

`check.py`, bounds fixed before the first measurement (derivations in its docstring).

* float64 variants: |x - ref| <= 1e-6 + 1e-6 |ref|. Met by NumPy, Numba, Faber-Rust for Rg, and by all
  contacts exactly.
* RMSD by QCP in float64 (MDAnalysis, Numba, Faber-Rust): rmsd^2 = 2(E0 - lam)/N subtracts two numbers of
  size N Rg^2, so the solver cannot resolve rmsd below about sqrt(2 C eps64) Rg. The test is therefore
  |x - ref| <= sqrt(r^2 + B) - sqrt(max(r^2 - B, 0)), B = 2 C eps Rg^2, C = 64, eps = 2^-53. The strict
  1e-6 test is also reported: it passes for Numba and Faber-Rust (error 2e-12) and fails for exactly
  one frame of MDAnalysis (max error 1.3e-6; most likely frame 0, whose true RMSD is 0 and where the QCP floor applies; not checked per frame).
* float32 variants (MDTraj, Faber-Metal): same bound with eps = 2^-24: for this data B = 4.1e-3 A^2, so
  the largest permitted error near r ~ 0 is 0.064 A and about 7e-4 near r = 3. Observed max error:
  MDTraj 9.4e-5, Metal 1.4e-3 (58% of the bound at its worst frame, which is a small-r frame where the bound is larger).
  Rg in float32: relative bound N eps / 2 = 1.5e-4 (Higham's recursive-summation bound); observed 3.7e-6.
  The strict 1e-6 test fails for these (1751 and 1971 of 2000 frames): float32 cannot meet it, and f64
  is a refused kernel value (D2).
* contacts: exact per pair. float32 variants may differ from the reference by at most the pair's own count
  of near-cutoff pair-frames (|d - 8| <= 4e-6 A; 18 in the data). MDTraj differs in 2 pair-frames; every
  other variant matches exactly, Metal included.

## Failures, by name (nothing worked around in the compiler)

Also in `results/failures-2026-10-28.json`.

* **R1 rust `main_args_binder_unresolved`**: `@ cli` + `main args <name>` emits `let args = ...` but reads `l_<name>`; rustc E0425 for any binder name. The bench uses `process.argv()`.
* **R2 rust tensor runtime cost**: see "Why", below.
* **R3 rust (resolved)**: package Rust builds now copy the completed artifact to an explicitly supplied `-o DIR`; generated sources and Cargo's original artifact remain under `<pkg>/target/`.
* **C1 clif `leaf_unsupported_on_target`**: fs leaf (`solum:lege`) and process leaf unsupported. The clif host program cannot read `traj.f32` or `argv`.
* **C2 clif tensors**: CODEGEN001 declines `device value`, `Collection(TensorCreate/TensorSet/TensorGet)`, `TensorShapeSize`. A probe with `list<f32>` append/index also declined (`Provider(MirProvider)`).
* **C3 clif clock**: `time.monotonic()`, `time.active()`, `time.sleep()` all decline although `faber targets` lists `leaves=clock`.
* **C4 clif**: a template string `"x,§\ny"(3)` prints a literal backslash-n (runner and Rust print a newline).
* **D1 device**: an `i32` counter in a lane is `SEM008 nucleum_trapping_store`; the suggested `wrapping<i32>` cannot be stored into an i32 tensor on Metal (`E_DEVICE_UNSUPPORTED: lane kernel conversion ...`). Contacts count in f32.
* **D2 device `nucleum_f64`**: no f64 in kernels, so the RMSD solver is float32.
* **D3 device `WARN033 unproven_kernel_index`** on every `x[[t,i,k]]` of the `size`-generic kernels (each access keeps a compare).
* **L1 language**: no SVD / eigensolver / det anywhere; QCP is written twice (f64 host, f32 kernel).
* **L2 language**: `list<b8> -> tensor via le` needs literal extents, so the problem size is written into `main` (the bench seds a copy for small checks) and the file goes through a 120M-element `list<b8>` first.

The MIR runner (`faber run` without a device) works and is correct on a 600-atom, 40-frame case, but is
two orders slower (contacts 7.9 s for 5M pair-evaluations; the full workload would be about 400 s), so it
is not a row.

## Why each Faber variant lands where it does

* **rust, 12-42x slower than Numba on the same algorithm.** The generated Rust is not a loop over a slice.
  Each element read is `Tensor::index_get(&[t, j, 0])`, which goes through `accipe` on
  `Arc<Mutex<Vec<T>>>` with runtime shape, strides, offset and an edge-policy view, builds a temporary
  index array and takes a lock; the contact counter update is `exact::add` in i128 plus
  `store::<i32>`; `for range` is an `iter::from_fn` closure with `checked_add`. About 30 ns per
  pair-evaluation (Numba: 1-3 ns). The RMSD and Rg gaps (30x, 42x) are the same cost over 30M element
  reads per pass. The numerics are right (error 1e-12), and the file read is the best of any variant
  (30 ms for 120 MB).
* **clif, 4.8x slower than rustc** on scalar code, bit-identical output: plain Cranelift codegen (no
  inlining of `hash01`/`coord`, i64 `%`, checked integer ops) against LLVM. It cannot run the real
  workload at all (C1-C3).
* **metal, 7-96x faster than the best expert, 57-1780x faster than NumPy.** The workload is
  embarrassingly parallel (2000 frames, 125k pairs) and 120 MB fits in the system cache, so one lane per
  pair runs at the arithmetic rate. RMSD is the smallest win (2.5 ms against 5.7-10.6 ms for 18-thread Numba and 17 ms for MDTraj) because 2000 lanes
  barely fill the GPU; the contact map is a clean win (3.9 ms for 250M
  pair-frames, exact). The cost is precision (float32, D2) and the 0.4-2 s the MIR runner spends
  reading and converting the file, which is not in the timed region but is in a real job.

## Top three improvement opportunities

1. **Lower statically-shaped tensors to plain slices in the Rust (and clif) backend.** All three analyses
   are 12-42x off the same algorithm in Numba, and the cause is the generic runtime `Tensor`
   (mutex, dynamic strides, per-access index validation, i128 arithmetic). A tensor whose shape is a type
   (`tensor<f32,[F,N,3]>`) can be a `Vec<f32>` with the offset computed once, bounds proved by the loop
   range (the compiler already proves them for kernels), `i64`/`f64` straight arithmetic, and the
   `for range` as a `for` loop. That closes most of the gap with no language change.
2. **Give clif the leaves and types a real program needs**: tensors (or at least lists of floats), the fs
   and process leaves (a host program cannot read its input today), the clock, and the `\n` escape. As it
   stands clif cannot run a single data-processing program, and its scalar code is 4.8x off rustc.
3. **Make kernels reach for the library's precision and reductions**: f64 in kernels (or `f32` pairwise /
   Kahan summation as the lowering of `reduce`/`sum`) so an RMSD can meet 1e-6, a lane-safe integer
   counter (D1), and a linear-algebra core in Norma (small-matrix SVD / symmetric eigensolver) so
   Kabsch/QCP is not hand-written twice per workload. Also the runtime-extent `via le` (L2) so a
   program does not carry its problem size as a literal.

## Files and reproduction

`gen.py` (data + reference), `bench.py` (`py` and `faber` modes), `check.py`, `report.py` (table + JSON),
`src/host.fab` (Rust / runner), `src/kernels.fab` + `src/device.fab` (Metal), `mk_scalar.py` +
`scalar_run.sh` (Rust vs clif), `build.sh`, `run_all.sh`, `results/` (`2026-10-28.json`, the raw
`bench-2026-10-28.log`, `check-2026-10-28.json`, `scalar-2026-10-28.log`, `failures-2026-10-28.json`,
`table-2026-10-28.md`, `data-meta.json`, and the paired `2026-11-24.json` and
`2026-11-24-ranklink.json` with their before/after logs and checks).

```bash
S=~/work/ianzepp/studio-pool/scripta/studio-exec
$S <worktree> -- bash -c 'cargo build --release -p faber'
$S <worktree> -- bash -c '~/venvs/bio-bench/bin/python workloads/bio-md/gen.py --out ~/bio-bench-data/full'
$S <worktree> -- workloads/bio-md/build.sh ~/bio-bench-data/build
$S <worktree> -- workloads/bio-md/run_all.sh ~/bio-bench-data/full ~/bio-bench-data/build 5
$S <worktree> -- workloads/bio-md/scalar_run.sh ~/bio-bench-data/scalar 3
```

Environment: `~/venvs/bio-bench` (Python 3.12.15; numpy 2.5.4, mdanalysis, mdtraj 1.11.2, numba 0.68.1).
