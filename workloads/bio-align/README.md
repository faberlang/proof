# bio-align: Faber against the Python biology stack on Smith-Waterman

Benchmark spike (operator, 2026-10-28). Smith-Waterman local alignment, integer scores, affine
gap, protein with BLOSUM62. Faber (`--target rust` release, `--target clif`, the MIR runner,
and `--device metal`) against pure Python, NumPy, Biopython `PairwiseAligner`, parasail and Numba.

Alphabet: **protein, BLOSUM62.** It is what parasail and Biopython are tuned and tested on, it
needs a 20x20 substitution-table gather in the inner loop (a DNA match/mismatch scheme would
reduce to a compare and hide the cost of table lookups). Gap of length k costs
`11 + (k - 1) * 1` (open 11, extend 1, the BLAST default; the parasail and Biopython convention).

## Workloads (seeded, synthetic, identical in Python and Faber)

Both sides use the same 31-bit LCG (`common.py`, `src/gen.fab`); nothing is downloaded.

* **(a)** one pair, 10000 x 10000 (100 M cells). A 400-residue segment of the first sequence is
  planted (10% substituted) in the second, so the best local alignment is unique and the end
  coordinates are well defined.
* **(b)** 10000 queries of length 300 against one reference of length 300 (900 M cells). Even
  queries are the reference with 25% of positions replaced; odd queries are random.

## Method

* Timed region: the alignment call(s) only. Input generation, conversion to each variant's native
  form (numpy arrays, strings, tensors) and the Numba JIT warmup are before the timer. Every
  variant is its own process. Faber programs read the clock themselves (`norma:time`) around the
  alignment; the clif route cannot read a clock (below), so it is timed by process wall at 1 and
  at 4 repeats and the difference over 3 is one repeat; Metal times the 599+1 launches and the
  readback of the first score, once per process (3 processes, so each timing includes
  first-launch cost).
* The number in the tables is the **minimum over the repeats** (3 for most; 5 for parasail; 1 for
  pure Python (a), the runner and the sampled rows).
* Single thread everywhere except the two rows that say otherwise: `numba-par` (`prange` over
  pairs, Numba's default thread count = all 18 cores) and `faber metal` (GPU).
* Build first, time only the run: `build.sh` builds the Faber binaries; their build times are not
  in the tables.
* **Rows marked `*` are extrapolated**: pure Python and NumPy on (b), and the MIR runner on (b),
  time the first 40 / 400 / 40 pairs and scale linearly to 10000. Their first-k scores are checked
  exactly against the full-set answer; they are not full runs.
* Machine: Mac Studio (Apple M5 Max, 18 cores), shared with about ten other agents. **Timings are
  contaminated by load.** Run 1 ran at load average ~50 (`results/2026-10-28-run1-loaded.json`);
  the reported run 2 ran at load ~11-17 (`results/2026-10-28.json`). Single-thread numbers moved
  by 10-30% between the runs; the ranking and the orders of magnitude did not. Treat any ratio
  under ~1.3x as noise.
* Python 3.12.x, numpy 2.5.4, numba 0.68.1, biopython 1.88, parasail 1.3.4 (`~/venvs/bio-bench`
  on the studio; parasail needed `brew install autoconf automake libtool` to build from source).
  parasail runs `sw_striped_16` (workload a) and the striped profile API with the reference as the
  profile (workload b), the idiom for one-against-many.
* Faber: `radix` at 28a6d8e073 (this branch), `cargo build --release -p faber`.

## Correctness

`check.py` (all passed: 29 checks, 0 mismatches; a `--selftest` checks every Python variant
against the pure-Python reference on small instances).

* (a): score **2121** and end cell **(3399, 6399)** (1-based ends in a and b) identical across
  every variant that can report an end (Biopython needs `align()` for the coordinates: 1.35 s, not
  in the table, its `score()` is). The pure-Python DP is the reference and the maximum is unique.
* (b): all full-set variants produce the identical 10000-score vector (sha256 equal; score sum
  6276761), and 143 sampled pairs (the first 40 and every 97th) equal the pure-Python reference.

## Results (run 2, `results/2026-10-28.json`)

`vs pure` = pure-Python time over the row's time; `vs parasail` = parasail time over the row's
time (below 1.00x is slower than parasail). Gcells/s = cells over the time.

### (a) one pair, 10000 x 10000 (100 M cells)

| variant | time | Gcells/s | vs pure | vs parasail | correct |
|---|---:|---:|---:|---:|---|
| pure Python | 21.1 s | 0.005 | 1x | 0.001x | exact |
| NumPy (anti-diagonal) | 0.330 s | 0.30 | 64x | 0.07x | exact |
| Biopython `score()` | 0.303 s | 0.33 | 70x | 0.07x | exact |
| parasail striped-16 | **0.022 s** | 4.59 | 970x | 1.00x | exact |
| Numba (njit, scalar) | 0.217 s | 0.46 | 98x | 0.10x | exact |
| **Faber rust --release** | 0.290 s | 0.35 | 73x | 0.08x | exact |
| **Faber clif** | 1.113 s | 0.09 | 19x | 0.02x | exact |
| Faber MIR runner (`faber run`) | 129 s | 0.001 | 0.16x | 0.0002x | exact |

### (b) 10000 pairs of 300 x 300 (900 M cells)

| variant | time | Gcells/s | vs pure | vs parasail | correct |
|---|---:|---:|---:|---:|---|
| pure Python (40 pairs timed)* | 162 s | 0.006 | 1x | 0.003x | exact |
| NumPy (400 pairs timed)* | 27.4 s | 0.033 | 5.9x | 0.02x | exact |
| Biopython `score()` | 2.04 s | 0.44 | 80x | 0.22x | exact |
| parasail striped-16, profile | 0.447 s | 2.01 | 362x | 1.00x | exact |
| Numba (njit, scalar, 1 thread) | 1.93 s | 0.47 | 84x | 0.23x | exact |
| Numba `prange` (all 18 cores, shared) | 0.176 s | 5.13 | 922x | 2.55x | exact |
| **Faber rust, as written** (flat query list) | 5.97 s | 0.15 | 27x | 0.07x | exact |
| **Faber rust, one list per query** | 2.23 s | 0.40 | 73x | 0.20x | exact |
| **Faber clif**, flat list | 9.16 s | 0.10 | 18x | 0.05x | exact |
| **Faber clif**, one list per query | 8.34 s | 0.11 | 19x | 0.05x | exact |
| **Faber Metal**, anti-diagonal wavefront | **0.159 s** | 5.68 | 1021x | 2.82x | exact |
| Faber MIR runner (40 pairs timed)* | 1126 s | 0.001 | 0.14x | 0.0004x | exact |

The Metal row times the device work only. The Faber process spent about 10 s more, untimed, in the
MIR runner generating the 3 M residues and copying them list-to-tensor (not decomposed further).

## Where Faber wins and loses

* **Wins:** (1) The Metal wavefront beats the best single-thread CPU code (parasail) 2.8x and
  Numba's 18-core `prange` run, from Faber source, with no GPU code written other than a kernel
  in Faber and exact scores. (2) Faber `--target rust` is on par with Numba and Biopython on the
  scalar DP (73x the pure-Python time on (a); 1.3x behind Numba), and the correct answer came out
  of about 40 lines of ordinary Faber with no types beyond `int`.
* **Loses:** Against the expert (parasail SIMD) Faber rust is 12x behind on (a) and 5x behind on
  (b) per core; clif is 50x behind on (a); the interpreter is unusable at this size (129 s for what
  parasail does in 0.022 s). A natural one-line API call (Biopython `score`, parasail) gets within
  5x of the best, while Faber has no library for this.
* **Where each Faber variant lands, and why:**
  * *rust (a), 3.2 ns/cell:* scalar code, one cell at a time, the algorithm of Numba (2.2 ns/cell)
    plus the cost of Faber's safety model in generated Rust: every list read is
    `.get(i).cloned()` through `faber::trap::some`, every `+`/`-` goes through `faber::exact` in
    `i128` and is fitted back to `i64`, ranges are `from_fn` iterators with `checked_add`, and the
    list element is `i64` (8 B, against parasail's 16-bit lanes, 8 or 16 per vector). That whole
    stack costs only ~1.3x versus Numba here, so LLVM sees through most of it. The 13x gap to
    parasail is vectorisation (Farrar's striped layout), not checks.
  * *rust (b) as written, 6.0 s vs 2.2 s:* `sw_affine(list<int> a, ...)` takes lists by value, and
    the generated Rust passes `l_p.a.clone()`, a **24 MB copy of the whole flat query list on every
    one of 10000 calls**, though an unmarked parameter is read-only by language rule. About 3.7
    of the 6.0 s is that memcpy. Splitting the queries into one list per query (a user-level
    workaround) removes it.
  * *clif (a), 12 ns/cell, 3.8x behind rust:* a Cranelift object with no inlining or loop
    optimisation of the Rust/LLVM kind; I did not inspect the generated code, so this is the
    expected cause, not a measured one. The flat/per-query difference is small (9.2 vs 8.3 s), so
    clif does not copy the list the way rust does.
  * *Metal, 5.7 Gcells/s:* the recorded benchmark is the anti-diagonal wavefront: one launch per
    diagonal, each reading the two previous diagonals from global memory. About 7 tensors of N x
    300 int32 stream through memory on every launch, so it is memory-bound (an estimated 60 GB of
    traffic in 0.159 s), not compute-bound. The lane-per-pair alternative is now admitted by the
    checker and its runnable 3-pair Metal result matches the reference and CPU devices; it has not
    yet been benchmarked at workload scale, so the result table above remains the wavefront
    measurement.
  * *MIR runner:* an interpreter at ~1.3 us/cell (4.7 ms per 300x300 pair, 130 s for workload a);
    it is a correctness oracle, not a performance route.

## Faber gaps found (historical; gap 1 is resolved; repros remain in `failures/`)

1. **RESOLVED — flattened lane-owned scratch rows.** `failures/sw_kernel_lane_per_pair.fab`
   writes `h[[base + j]]` with `base = k * 301` and `j` in `1‥301`. The independence proof
   admits it only when the inner counted range proves the residual is within the stride; `h[[k + j]]`
   and ranges wider than the stride remain rejected. The fixture runs on Metal, CPU-device and
   reference-device routes and asserts the same score. The tiny fixture is a correctness probe,
   not a full workload benchmark.
2. **Kernel integer envelope** (`SEM008 nucleum_wide_intermediate`, `nucleum_trapping_store`):
   any arithmetic on an `i32` read from a tensor is "unbounded", so every read has to be clamped
   inline (`.maximum(-100).minimum(1000000)`); a helper function does not carry the bound. Plus
   `SEM011 numeric_arithmetic_operands_identical`: lane coordinate (i32) and `for range` variable
   (int) cannot be mixed, and `int ↦ i32` in a kernel is a failable conversion
   (`failable_conversio_requires_handler`).
3. **rust: `main args <name>`** generates `l_<name>` uses with no declaration (E0425).
   (`rust_main_args.fab`.) clif refuses the same surface by name
   (`PKG001 package_mir_cli_surface_unsupported`), so every benchmark entry is argument-free.
4. **rust: module-level `const list<int>`** with negative elements emits `&[i64; N]` where a
   `Vec<i64>` is expected (E0308) and is not visible from another module (E0425). The table is a
   function that returns the literal. (`rust_const_list.fab`.)
5. **rust: indexing a `mut list<int>` parameter** emits `(*p_h)[l_j]` with an i64 index (E0277).
   `sw_affine` allocates its own row lists instead. (`rust_mut_list_param.fab`.)
6. **rust: a range slice of a class field inside a loop moves the field** (E0382); bind it to a
   `let` first. (`rust_slice_field_in_loop.fab`.)
7. **rust: read-only list parameters are passed by value and cloned at every call** (above; this
   is a performance defect, not a compile failure).
8. **clif, file mode: any call into an imported module is declined** (`CODEGEN001 clif target
   declines: external definition call`); package mode links the same program
   (`failures/clif_import_call/`). I built the clif entries as single concatenated files
   (`make_clif.py`) because I built per-entry files.
9. **clif: `norma:time` is declined** (`CODEGEN001 ... runtime call Provider`), so a clif
   program cannot time itself (`failures/clif_time.fab`).
10. `ref` is a binding keyword, so `ref` cannot be a variable name (it surfaced as a type error).
11. Host-side tensor construction from lists in the runner is slow (about 10 s for 3 M residues
    together with generation; not decomposed).

## Top three improvement opportunities

1. **Borrow read-only list (and tensor) parameters in the Rust backend, and fix the `mut list`
   parameter index and `main args` emission.** Unmarked parameters are read-only by language rule, so
   `&[T]` is always legal; the clone-per-call cost 2.7x on workload (b) and would hit any program
   that passes a large list into a function in a loop. This is a backend-only change, and gaps
   3-6 are the same class of "generated Rust does not compile for ordinary Faber".
2. **Lane-owned rows and a usable integer envelope in kernels.** Prove independence when the
   written index contains the lane coordinate as a whole leading slot (`h[[k, j]]` with `k` the
   lane), and let a lane have private storage (or threadgroup memory) for a rolling row. Carry
   value ranges through helper functions and tensor element types
   (`tensor<trapping<i32, 0…20000>, ...>`) so the clamps go away. This turns the memory-bound
   wavefront into the natural lane-per-pair kernel, and the same kernel text would serve both
   Metal and a CPU lane executor.
3. **Make the CPU forms vectorisable.** The scalar generated Rust is within 1.3x of Numba but 13x
   behind a SIMD kernel; clif is a further 3.8x behind rust. Two routes: (a) emit the lane kernels
   (the same `thread lane` source as the Metal kernel) to a CPU SIMD executor, so one wavefront
   kernel text gets SIMD on the CPU as it gets GPU lanes; and (b) use the facts the compiler already
   proves (loop bounds, index ranges) to drop the `i128`-exact and bounds-check wrappers and to pick
   narrower element types (`list<i16>`/`i32` are available but the natural `int` is i64). The
   language-level `reduce`/`for from` forms already carry shape; a DP wavefront needs a
   recurrence form the optimiser can see.

## Files

* `common.py` seeded inputs, BLOSUM62, scalar reference. `variants.py` the Python variants.
* `bench.py` driver (`py`, `faber`, `all`); `check.py` correctness (`--selftest`, or a results
  file); `report.py` markdown tables from a results file.
* `src/` the Faber programs: `gen.fab` inputs, `blosum.fab`, `sw.fab` the DP, `harness*.fab`
  drivers, `bench_{a,b,bs}.fab` rust entries, `runner_*.fab` runner entries, `smoke.fab`.
* `metal/` the Metal wavefront package (`sync.sh` copies `gen.fab`, `blosum.fab` in: a package
  cannot import outside itself, `PKG001 package_import_escape`).
* `make_clif.py`, `build.sh` build the Faber binaries (run on the studio).
* `failures/` repro per gap. `results/2026-10-28.json` run 2 (reported), `...-run1-loaded.json`
  run 1 (load ~50).

Reproduce on the studio, from `workloads/bio-align`:

```bash
F=<repo>/target/release/faber; D=/path/to/lanes/tmp/bio-out
./build.sh $F $D
~/venvs/bio-bench/bin/python bench.py all --faber-dir $D --faber $F --out results/DATE.json
~/venvs/bio-bench/bin/python check.py results/DATE.json && ~/venvs/bio-bench/bin/python report.py results/DATE.json
```
