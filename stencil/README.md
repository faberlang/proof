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
| 11 | [solver-stage2](solver-stage2/src/main.fab) | the solver's stage 2 kernel with the fused wave-speed maximum, unchanged | one launch |
| 12 | [solver-reduce](solver-reduce/src/main.fab) | the solver's wave-speed reduction alone (`reduce via max` into the clock) | one launch |
| 13 | [solver-advance](solver-advance/src/main.fab) | the solver's one-lane clock kernel, launch after dependent launch | one launch |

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
