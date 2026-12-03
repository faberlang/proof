# Stencil throughput rungs

Small, self-contained Faber programs, each one piece of a finite-volume
shallow-water step, timed on a device. They break the A2 flood solver
(`simulations/a2-flood`) into pieces small enough to debug one at a
time. The question each case answers is whether that piece runs as fast as the
same piece written directly for the GPU. A rung that is slower than its twin by
more than the run-to-run noise is a defect to explain, not a fact to accept.

The cases are clean-room: they import nothing beyond Norma. Each is a package
with its kernels in `src/kernels.fab`, beside the host program in
`src/main.fab`, because that is how the A2 solver is laid out, and kernels in
an imported module and kernels in the entry file are not yet compiled alike
(an `i32` helper parameter takes a lane coordinate only from a module).

| # | Case | Piece | Unit |
| --- | --- | --- | --- |
| 1 | [copy-state](copy-state/src/main.fab) | copy the state grid, `vector<f32, size 4>` cells; the bandwidth floor | one copy, 44.4 MB moved |
| 2 | [stencil-views](stencil-views/src/main.fab) | each cell plus its neighbours two either way on both axes, through clamped `shift(...).edge<clamp>()` views read at the lane's coordinate (PATTERNS.md P5), summed | one pass |
| 3 | [stencil-guards](stencil-guards/src/main.fab) | the same reads as the A2 solver writes them: `line_x` and `line_y` helpers taking the lane coordinate as `i32`, views of the state, bed and kind planes, and the open-edge guards that read the planes only on edge lanes | one pass |
| 4 | [solver-recon](solver-recon/src/main.fab) | MUSCL reconstruction along x (minmod slopes of depth, surface and velocity) | one pass |
| 5 | [solver-hll](solver-hll/src/main.fab) | the HLL flux across each cell's east face | one pass |
| 6 | [solver-axis](solver-axis/src/main.fab) | one axis of the right-hand side: three reconstructions, two fluxes, hydrostatic reconstruction | one pass |
| 7 | [solver-rhs-core](solver-rhs-core/src/main.fab) | both axes over clamped neighbours, combined as the solver combines them | one pass |
| 8 | [solver-geo](solver-geo/src/main.fab) | the geo frame per cell: the lattice interpolated bilinearly and renormalized | one pass |
| 9 | [solver-rhs](solver-rhs/src/main.fab) | the whole right-hand side as stage 1 computes it: open-edge ghosts, both axes, the geo frame, the flip force | one pass |
| 10 | [solver-stage1](solver-stage1/src/main.fab) | the solver's stage 1 kernel, unchanged | one launch |
| 11 | [solver-stage2](solver-stage2/src/main.fab) | the solver's stage 2 kernel unchanged; wave speed is computed once in setup, not in the repeated stage | one launch |
| 12 | [solver-reduce](solver-reduce/src/main.fab) | the solver's wave-speed reduction alone (`reduce via max` into the clock) | one launch |
| 13 | [solver-advance](solver-advance/src/main.fab) | the solver's one-lane clock kernel, launch after dependent launch | one launch |

The A2 flood driver launches `stage2` and `wave_speed` separately each step;
CFL reduction cost belongs to the reduction, not the stage-2 rung.

Rungs 4-13 share one copy of the solver in [solver/](solver/): the A2 kernels
copied unchanged with each rung's entry kernel appended (`kernels.fab`), the
parameters (`params.fab`), and the synthetic grid (`grid.fab`), reached through
`[paths.templates]`. The grid has the A2 run's shape and mix (ocean deepening to
the west, land to the east, scattered wet land cells, water moving both ways,
hour 18 of the crust flip); every input is an integer formula scaled by a power
of two, so it is exact in f32 and identical in the twins. These rungs print the
mean absolute value of each output component to four significant digits; the
oracle is the WebGPU twin's summary, which runs the donor's own functions
(the reference ladder/twin-solver.mjs), and every rung matches it.

Shapes are the A2 grid: 1132 rows by 1227 columns, sized at run time as the
solver sizes it. Every case does `n` units and prints the same stdout for every
`n` (from 64 for the stage-2 rung, whose repeats settle to a fixed point).
Rungs 1-3 check an exact checksum computed independently in binary64.

On the CLIF JIT the CPU device refuses every rung (a vec4 cell store in rungs
1-3, the `advance` kernel's record parameter in 4-13), as it refuses the A2
solver. The rungs are timed on Metal.

## Timing

`scripta/corpus-ramp --suite stencil --device metal` times the Faber
side alone. The WebGPU twins live with the A2 acceptance program, outside the
public export, because they copy the shape of the donor's shader:
`the reference ladder/compare.py` ramps each case and its twin
side by side in one session, alternating which runs first, and reports both
costs per unit and their ratio.

## 2026-11-29, Apple M5 Max, Metal, AC power (powermode 2): `faber 1.26.0` (`1c13ad768e`)

`scripta/corpus-ramp --suite stencil --device metal --limit 5 --peak-gbps 546`
on modernized `proof` `b24351c` using release `faber 1.26.0` (commit
`1c13ad768eee77991d8fc79eba8f8cf188a250bd`), with `--limit 15` for `solver-rhs`
and `solver-stage1`, and `--start 64` + `--stats-file` for `solver-stage2`.
Power remained `AC Power, powermode 2` at start and end of every run; all 13
cases matched their oracles.

| Case | Unit (ms) | Last doubling (ms) | Rate | Setup / Compile | Note |
| --- | ---: | ---: | --- | ---: | --- |
| `copy-state` | 0.0467 | 0.0464 | 952.0 GB/s *(SLC)* | 0.49 s | Straight |
| `solver-advance` | 0.0016 | 0.0016 | 614k launches/s | 0.48 s | Straight |
| `solver-recon` | 0.0497 | 0.0534 | 893.8 GB/s *(SLC)* | 0.99 s | Straight |
| `solver-hll` | 0.0507 | 0.0512 | 877.1 GB/s *(SLC)* | 0.88 s | Straight |
| `solver-reduce` | 0.0517 | 0.0529 | 429.7 GB/s (79%) | 0.59 s | Straight |
| `solver-axis` | 0.0810 | 0.0930 | 549.1 GB/s (101%) | 0.85 s | Straight |
| `stencil-views` | 0.0905 | 0.0999 | 491.1 GB/s (90%) | 0.55 s | Straight |
| `stencil-guards` | 0.1084 | 0.1145 | 474.1 GB/s (87%) | 0.75 s | Straight |
| `solver-geo` | 0.1204 | 0.1307 | 369.1 GB/s (68%) | 0.92 s | Straight |
| `solver-rhs-core` | 0.1521 | 0.1680 | 292.2 GB/s (54%) | 1.17 s | Straight |
| `solver-rhs` | 0.3274 | 0.3885 | 157.0 GB/s (29%) | 7.55 s | Straight (`--limit 15`) |
| `solver-stage1` | 0.3627 | 0.3605 | 141.7 GB/s (26%) | 6.00 s | Straight (`--limit 15`, 60,049 lines MSL) |
| `solver-stage2` | ~0.443 *(GPU stats)* | *(n=512: 0.467, n=2048: 0.443)* | ~166 GB/s (30%) | 11.6–13.1 s | `--start 64`; 116,482 lines MSL (2,557 inlined fault CAS sites) |

- **Monolithic inlining + fault bloat on `1.26.0`:** Individual pieces run at
  87–174% of DRAM bandwidth with under 1 s compile time, while composing them
  into `solver-stage1` (60,049 lines MSL) and `solver-stage2` (116,482 lines
  MSL, 2,557 inlined fault CAS spinloops) pushes shader compilation to 6–13 s
  with ±1–2 s compile jitter and drops effective bandwidth to 26–30%. Outlining
  fault writes (`radix` `#5369`) and device helpers, plus eliding proven loop
  checks (`#4934` + `#5581`), directly target this cliff.

## 2026-12-02, Apple M5 Max, Metal, AC power (powermode 2): `faber 1.28.0`

Commands run sequentially on `proof` `30df04c` (`macOS 27.2.1`, `Apple M5 Max`, `AC Power`, `powermode 2`, `faber 1.28.0`):

```bash
./scripta/check-smoke --device cpu
./scripta/check-smoke --device metal
./scripta/corpus-ramp --suite stencil --device metal --limit 5 --peak-gbps 546 \
  --faber "$FABER_BIN" --json /tmp/proof-bench-v1.28.0-stencil.json
./scripta/corpus-ramp --suite stencil --device metal --limit 15 --peak-gbps 546 \
  --faber "$FABER_BIN" --case solver-rhs --case solver-stage1
./scripta/corpus-ramp --suite stencil --device metal --start 64 --limit 25 --peak-gbps 546 \
  --faber "$FABER_BIN" --case solver-stage2
```

Smoke summary: **`13/13` passed on both CPU (`clif-jit`) and Metal** (`0` refused, `0` failed — CPU no longer refuses the `vector<f32, size 4>` stores or `advance` record parameter). Ramp summary: **`13/13` passed** (`solver-stage2` requires `--start 64` for fixed-point convergence and `--limit 25` to clear its ~15.7 s shader compile setup; `copy-state` was also re-checked with `--repeat 3` after a single-point cache-spill transition on pass 1).

| Case | Unit (ms) | Last doubling (ms) | Rate | Setup / Compile | Note |
| --- | ---: | ---: | --- | ---: | --- |
| `copy-state` | 0.0444 | 0.0302 | 1,001.2 GB/s *(SLC)* | 0.60 s | Pass 1 (`n=131072`, `NOT STRAIGHT`); `--repeat 3`: 0.1108 ms / 401.2 GB/s (73%, straight at `n=65536` DRAM spill) |
| `solver-advance` | 0.0018 | 0.0018 | 556k launches/s | 0.49 s | Straight |
| `solver-recon` | 0.0439 | 0.0450 | 1,011.6 GB/s *(SLC)* | 0.81 s | Straight (1.13× faster than `1.26.0`) |
| `solver-hll` | 0.0445 | 0.0460 | 998.7 GB/s *(SLC)* | 0.82 s | Straight (1.14× faster than `1.26.0`) |
| `solver-reduce` | 0.0425 | 0.0424 | 523.4 GB/s (96%) | 0.53 s | Straight (1.22× faster than `1.26.0`) |
| `solver-axis` | 0.0607 | 0.0663 | 731.7 GB/s *(SLC)* | 1.05 s | Straight (1.33× faster than `1.26.0`) |
| `stencil-views` | 0.0601 | 0.0639 | 739.4 GB/s *(SLC)* | 0.56 s | Straight (1.51× faster than `1.26.0`) |
| `stencil-guards` | 0.0639 | 0.0693 | 804.6 GB/s *(SLC)* | 0.82 s | Straight (1.70× faster than `1.26.0`) |
| `solver-geo` | 0.0921 | 0.0975 | 482.8 GB/s (88%) | 0.88 s | Straight (1.31× faster than `1.26.0`) |
| `solver-rhs-core` | 0.1200 | 0.1271 | 370.3 GB/s (68%) | 1.21 s | Straight (1.27× faster than `1.26.0`) |
| `solver-rhs` | 0.2283 | 0.2403 | 225.1 GB/s (41%) | 7.42 s | Straight (`--limit 15`; 1.43× faster than `1.26.0`) |
| `solver-stage1` | 0.2455 | 0.2646 | 209.3 GB/s (38%) | 7.56 s | Straight (`--limit 15`; 1.48× faster than `1.26.0`) |
| `solver-stage2` | 0.2830 | 0.2991 | 260.1 GB/s (48%) | 15.67 s | Straight (`--start 64 --limit 25`; `--stats-file` GPU kernel `0.287 ms` at `n=512`, `0.275 ms` at `n=2048`; 1.57× faster than `1.26.0`) |

- **Substantial throughput gains across all stencil and composite solver rungs:** `stencil-guards` (1.70×), `solver-stage2` (1.57×, up from 166 to 260.1 GB/s), `stencil-views` (1.51×), `solver-stage1` (1.48×, up from 141.7 to 209.3 GB/s), and `solver-rhs` (1.43×, up from 157.0 to 225.1 GB/s) all improved markedly, while cold Metal compile time on `solver-stage1`/`solver-stage2` remains 7.6–15.7 s.
