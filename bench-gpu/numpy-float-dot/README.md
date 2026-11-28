# Floating-point dot product against NumPy

**Status:** implemented (two variants); correctness verified at all sizes; exploratory measurements complete (AC, interleaved, every value checked exactly); final quiet-window pass open.
**Directory:** `bench-gpu/numpy-float-dot` (Batch 1 of the 2026-11-04 dispatch).
**Baseline:** NumPy `np.dot` on contiguous float64 vectors — the BLAS `ddot`
path (provider recorded from `np.show_config` in every receipt).

Read [the performance corpus contract](../README.md) and
[PATTERNS.md](../PATTERNS.md) before changing anything here. This scenario is
the float reduction family beside `numba-integer-dot`'s host-route receipts
(A2/P9 evidence pairing).

## Workload contract

One complete float64 dot product `Σ a[i]·b[i]` over n elements. Shared
deterministic inputs (no files, no RNG), with zero-based i and
`q(i) = ((c·i + o) mod 16) − 8` (an integer in [−8, 7]):

```
a[i] = q_a(i) / 4   with c=1103515245, o=12345
b[i] = q_b(i) / 4   with c=2654435761, o=987654321
```

Every product is an integer multiple of 1/16 with magnitude ≤ 4, and the
complete sum over n ≤ 2^23 has magnitude ≤ 2^25 at sixteenth resolution
(≤ 29 significant bits), so **every partial sum in any summation order is
exact in float64**: the fused Faber loop, the tensor library operations and
the BLAS `ddot` all return the same bit-exact value, and the checker compares
with plain equality — no tolerance anywhere. Inputs are constructed once per
process, untimed, by both competitors from the same formulas.

Sizes (`case.toml`): smoke n=1,024; medium n=2^20; large n=2^23 (8,388,608).

## Timing boundary (identical on both competitors)

One timed solve = the complete reduction to the scalar. Excluded from timing:
input construction (once per process), printing and checking. Sample zero per
process is the cold first call, reported separately. NumPy cold includes no
JIT (a first `np.dot` on touched pages); Faber cold is the first solve in a
fresh process.

## Faber implementations

- `faber/` (primary, variant `loop`): one fused host loop over two `list<f64>`
  values — the same host-route shape the `numba-integer-dot` receipts
  measured, with f64 native on the host (kernels are not involved; f64 is a
  host value, and the A10 kernel refusal never arises on this route).
- `faber-tensor/` (variant `tensor`): the P10 library-op form — the Hadamard
  product `a ⊙ b` then the `.sum()` fold. Measured beside the loop to answer
  whether the library route pays for a reduction; it materializes an
  n-element f64 intermediate by construction.

Both build as generated Rust release AOT (`faber build --target rust
--release`); the route is recorded with every number. The MIR runner
(`faber run --device interpreter`) is a correctness oracle only (A2). Both
sources carry reference material in their headers; the primary's
`+++ text stdout` section is the exact output of `faber run . -- 8`,
run-verified twice and formatter-canonical.

## Baseline (`baseline/`)

Idiomatic NumPy `np.dot(a, b)` on C-contiguous float64 vectors, nothing
disabled. Pinned CPython 3.12.8 + NumPy 2.2.6, hashed lock, `uv pip sync
--require-hashes`; `np.show_config` recorded per receipt. BLAS thread env
pinned to 1 for a single-thread comparison row (the vecLib/Accelerate ddot
path is otherwise free to spawn its own pool).

## Independent oracle (`checker.py`)

Exact integer arithmetic (no NumPy import, no shared code): the expected dot
is `float(Σ qa(i)·qb(i)) / 16` with the sum computed in Python integers and
its exact-domain bound asserted (`n ≤ 2^23` refused beyond). Wrong values,
non-finite values and malformed lines are rejected.

## Current one-command entry point

The shared runner builds each release package, invokes the pinned NumPy baseline, and checks
both the baseline and each Faber variant using `case.toml`:

```sh
faber perf bench-gpu/numpy-float-dot --size smoke
faber perf bench-gpu/numpy-float-dot --size medium
faber perf bench-gpu/numpy-float-dot --size large
```

The previous `benchmark.py` runner and its runner-specific tests have been retired. The
baseline program, checker, verifier and Faber packages are retained; historical benchmark
receipts and descriptions below document the older measurements only.

## Exact commands (from the checkout root)

```sh
cargo build -p faber
bench-gpu/numpy-float-dot/baseline/setup.sh
target/float-dot/venv/bin/python bench-gpu/numpy-float-dot/verify.py --all-sizes
target/float-dot/venv/bin/python bench-gpu/numpy-float-dot/verify.py --all-sizes --variant tensor
faber perf bench-gpu/numpy-float-dot --variant loop --size smoke
faber perf bench-gpu/numpy-float-dot --variant loop --size medium
faber perf bench-gpu/numpy-float-dot --variant loop --size large
faber perf bench-gpu/numpy-float-dot --variant tensor --size smoke   # + medium, large
PATH=/opt/homebrew/bin:$PATH python3 -m unittest discover -s bench-gpu/numpy-float-dot -p 'test_*.py'
```

`verify.py --all-sizes` checks nine exact-value cases (smoke, 1, 2, 3, 8, 17,
31, medium, large) per variant on NumPy + native Rust debug, with the MIR
runner on every case ≤ 65,536 elements; corrupted values and six invalid CLI invocations are
rejected. `faber perf` runs fresh Faber/NumPy processes interleaved and checks each output, using
warmups and repetitions from the manifest; the previous harness's cold-start, RSS and environment
receipts are historical and are not reproduced by the compact shared runner.

## Exploratory results (2026-11-04/05, all AC power, not a quiet window)

| Variant | Size | Faber warm median | NumPy warm median | Faber/NumPy |
| --- | --- | ---: | ---: | ---: |
| loop | smoke (n=1,024) | 0.001500 ms | 0.000917 ms | 1.636× |
| loop | medium (n=2^20) | 0.670334 ms | 0.083833 ms | 7.996× (first pass 6.592×) |
| loop | large (n=2^23) | 5.122666 ms | 1.055709 ms | 4.852× |
| tensor | smoke (n=1,024) | 0.004625 ms | 0.000750 ms | 6.167× |
| tensor | medium (n=2^20) | 3.056542 ms | 0.055584 ms | 54.990× |
| tensor | large (n=2^23) | 17.035083 ms | 1.050250 ms | 16.220× |

Faber loses at every size in both shapes. Every cold and warm call's value
was checked exactly (24 checks per run); every power snapshot was AC. Finding
worth keeping: for this reduction the fused host **loop beats the P10
library-op form by ~3.3× at large** — the Hadamard form materializes an
n-element intermediate that the fused loop never allocates, while NumPy's
BLAS `ddot` is itself a fused pass. The library-op route pays for reductions;
it does not carry the matmul precedent here. Receipts:
`receipts/2026-11-05-exploratory/`.

## Limitations and open items

- No quiet reserved host window: all numbers above are exploratory.
- Single-thread dimension; the NumPy BLAS thread pool pinned to 1.
- Device/kernel routes are not measured (the f64 kernel refusal, A10, makes
  that a non-question on device rows today); this scenario's question is the
  host route.

## Phase ledger

| Phase | Status | Evidence |
| --- | --- | --- |
| Contract initialization | this README, `case.toml`, checker, packages | Batch 1 dispatch 2026-11-04 |
| Implementation | completed — two variants and correctness support remain | `faber/`, `faber-tensor/`, `baseline/`, `checker.py`, `verify.py`; legacy measurement runner retired |
| Correctness | verified — 9 exact-value cases × 2 variants, corruption + invalid CLI rejected, oracle attachment run-verified twice | `receipts/2026-11-05-exploratory/verification-{loop,tensor}.json` |
| Measurement (exploratory) | done — 2 variants × 3 sizes × interleaved pairs, AC, every value checked | `receipts/2026-11-05-exploratory/benchmark-*/` |
| Measurement (final) | open — requires quiet reserved window per PLAN §4 | — |

Record start/sync SHAs, actual commands and elapsed times, blockers, artifact
identity and commit hashes below as work proceeds.

- Branch `peer/fix-perf-batch1`, start commit `95b7380c9c`; scenario 1
  committed as `48cf97fa95` before this scenario's work.
- Compiler: `cargo build -p faber` PASS (2m13s, worktree-local target).
- `verify.py --all-sizes` (both variants): PASS, 9 cases each, ~13 s and ~12 s.
- Benchmarks: all six variant×size runs `verified-exploratory`, 6 runs/24
  checks each, power AC only. A stray shell-invocation artifact (zsh `set --`
  splitting in a batch loop) printed FAIL lines while the receipts completed
  verified; every receipt was re-validated by status and run count afterwards.

### Branch gate record (2026-11-05, worktree `fix-perf-batch1`)

No Rust source, Cargo or shared files were changed by this scenario (Python,
Faber, TOML and Markdown only). Gates run on the branch tip:

- `cargo fmt --all -- --check`: PASS, 7.0 s.
- `./scripta/test --stage 1`: FAIL, 30 s — two inherited tracked-file-size
  offenders (`grammar/EBNF.hi.md`, `grammar/EBNF.th-TH.md`, grown past their
  ceilings at upstream `4e5d02e80d`; both files unchanged by this branch).
- `./scripta/test --stage 2`: PASS, 17 s, 0 errors.
- `./scripta/test --pedantic`: FAIL — one inherited finding
  (`crates/radix-hir/src/nodes.rs:1384` `clippy::struct_excessive_bools`,
  upstream `04c60e7a46`; zero `crates/` changes on this branch).

Both reds are upstream-owned and predate this branch's base `95b7380c9c`;
per the corpus README the phase stays incomplete until they clear upstream.
