# Global flood

The A2 crust-flip flood solver on the whole sphere. A2
([`../a2-flood`](../a2-flood/)) is a regional solver whose open edges caused
most of its kernel gaps, and its f32 arithmetic produced metre-scale errors
(A2's f64 twin agrees with the independent f64 reference bit-for-bit). This
simulation is closed (no edges), binary64 only, and keeps the terrain that
decides where water crosses on the cell faces, so straits and ridges narrower
than a cell open and close where the real ground does.

It is also the performance-discovery workload: run it as exact and as fine as
the hardware allows, and fix what is slow.

## Status

In build (work units 1-7 of [`PLAN.md`](PLAN.md) done). The frame
kinematics, the face fluxes (HLL + MUSCL + sill hydrostatics), and the
SSP-RK2 stage (`rhs_x`, `rhs_y`, `combine`) are written and proven: the
kinematics matches the donor formulas to 1e-12 relative, the fluxes are
well-balanced to rounding on the aquaplanet and a ridged bed and feel the
surface gradient on moving water to 1.3e-14, the lake at rest over ridges
and gaps crossing seams holds to 1.4e-13 m/s for 1000 steps, and a moving
aquaplanet conserves water to 2e-15 relative. The corpus run solves the
100-step corpus flip on both devices bit-identically, and the independent
binary64 Python solver
([`reference/flood_reference.py`](reference/flood_reference.py)) agrees
with it to 1.8e-12 m per cell after 20 steps and generates the smoke
case's stdout. Williamson case 2 (steady geostrophic flow, axis tilted 45
degrees so it crosses seams and corners) converges at second order in
height: the day-5 normalized l2 height error is 1.2e-2 / 3.2e-3 /
8.3e-4 at C16/C32/C64 (3.87x, 3.87x per halving) with the seam rows within
1.5x of the interior everywhere -- the ghost-copy approximation is
clean. The Coriolis rotation is Strang-split around the RK step since
2026-11-08 (half a turn before the rhs, half after, `combine`'s rotation
mode): the C16 velocity error no longer changes with the CFL (5.57e-2
at CFL 0.4 vs 5.61e-2 at CFL 0.1, 0.8%), and the step's eight buffer
copies are gone (four combines per step, no GF14 aliasing at all). The height error was 3.5-3.8x larger with A2's minmod limiter;
the slope limiter is monotonized central (van Leer) since 2026-11-08,
amended with the reviewer's measurements (minmod's half-slope away from
extrema; MC is exact on linear fields and TVD in the same regime, and
every earlier oracle re-proved unchanged: flux identities 3.8e-16, rest
1.3e-13 m/s with zero depth drift over 1000 steps, mass 2.5e-15, the
20-step Python agreement 1.8e-12 m). The velocity error's temporal half (the
once-per-step rotation outside the stages) is gone with the Strang
split above; the increment (R - I) q per-stage form was measured first
order (1/2(I + R^2) carries a 1/2 A^2 dt^2 local error) and is recorded
as a dead end. The velocity error's cause was the ghost COPY at the cube
seams: adjacent panels' grids align only at the shared edge, so a
ghost's continuation position sat up to 0.45 cells from its source
(first order, worst toward the edge ends), and the O(dx) sample error
left a non-converging spurious acceleration of about 2.7e-4 m/s^2 on
every seam-adjacent cell, which five days of geostrophic adjustment
spread into the interior. FIXED 2026-11-08 by the interpolated ghost
fill (the approved ruling): each edge ghost bilinearly interpolates its
four bracketing donor cells in the donor panel's coordinates (static
weights in the ghost tables); h, the reconstruction bed and q use the
same weights so the surface stays exactly flat at rest; the fallback is
the first wet donor wherever any donor is dry; the sills and their
clamp keep the copied src-shifted reads (seam copies bit-identical),
with the dry-side zero-face-depth guard closing the leak class the
clamp cannot see. Day-5 velocity now converges 5.54x / 4.74x per
halving (1.60e-2 / 2.89e-3 / 6.09e-4 at C16/C32/C64; it was 2.87x),
height 6.59x / 5.19x, seams within 1.12x of the interior, and every
rest oracle holds: the ridge rest 1.31e-13 m/s, the frozen mid-flip
bulge with coastlines across seams 3.31e-13, mass 2.5e-15, flux
identities 3.8e-16, the 20-step Python agreement 4.5e-12 both devices
byte-identical, the post-flip potential bit-exact. Two smaller named
terms remain: the residual first-order seam-ring term about 30x smaller
that survives exact ghost values (in the seam-face flux/mirror
machinery; an open thread), and the MC limiter's interior first-order
term at smooth extrema (the price of TVD; accepted for now).
The centrifugal potential (unit 7) moves the effective bed and sills
every step right after the kinematics, measured from the STARTING
rotation Omega_init = omega0 PRM_SPIN (the moving equatorial bulge the
water must feel under the crust) and scaled by the elastic body-tide
factor gamma = 1 + k2 - h2 = 0.694 (IERS 2010; PRM_GAMMA, 1.0 the rigid
bound): d = gamma (-1/2 R^2) [(|om|^2 - (om.n)^2) - (|om_init|^2 -
(om_init.n)^2)] / g. Sills shift by the average of their two cells'
potential, every cell read through its source, so both copies of a seam
face are bit-identical. Oracles: the peak-window C16 flip compare 4.1e-12
m, the post-flip potential bit-exact against gamma times the analytic
bulge change (amplitude 7636 m = gamma * 11 km), the w2 rung bit-identical
with the potential wired (d exactly 0 with the flip off). The frozen mid-flip
lake-at-rest oracle (restprobe phase 2, theta pinned mid-flip, no Euler
force) holds at 3.5e-13 m/s with zero depth drift over 1000 steps, seams
included: the averaged sill shift is clamped so a shifted sill never
falls below a side's effective bed where it started at or above that
side's static bed (the well-balanced algebra needs z* >= z_side; a sill
below a dry cell's bed gives that cell face depth and leaks water out of
it -- measured 1.78 m/s in one step before the clamp). Sills that start
below a side's bed (channels) keep their relation. The full 24 h flip at
C8 (1500 steps) with the bulge conserves mass to 0 ppb -- the bulge dries
and floods ground but the clip creates no water.

Sill design decision for unit 8 (real terrain): the same failure happens
without any potential whenever a real sill lies below a dry neighbour's
mean bed -- a channel cutting through a mostly-land cell. Chosen:
per-cell STORAGE CURVES (each cell stores water by level from its
fine-scale terrain, so a mostly-land cell still holds a flooded channel;
prep and solver work in unit 8), with the dry-side zero-face-depth guard
as the stopgap until they exist. A2's clamp-to-max is rejected: it
closes straits whose neighbouring cells are mostly land -- exactly the
Bosphorus-type case the sills exist for. The flip duration is a run
value since 2026-11-08 (flip_profile takes it; the Python twin takes
--flip-duration), defaulting to an end-to-end 24 h flip: A2's 1.5 h
profile peaked at ~12x Earth's spin and drove the potential by hundreds
of km per update, which the dry clip turned into gross mass error
(+2.6e9 ppb at C8); at 24 h the peak rate is ~0.75x Earth's spin and
the corpus run conserves mass to 0 ppb again. Still to build: the ETOPO
prep, scale, and CUDA.
Compiler findings live in [`GAPS.md`](GAPS.md) (GF11-GF15 found by this
build).

## Run

From the repository root:

```sh
cargo build -p faber
target/debug/faber run simulations/global-flood
target/debug/faber run --device cpu --threads 4 simulations/global-flood
# Build with `--features interpreter` for `--device interpreter`.
python3 simulations/global-flood/reference/global_reference.py
```

The default device is the multi-threaded CPU (`[device]` in `faber.toml`;
half the cores unless `--threads N`). Metal and WGSL have no f64; CUDA
(`sm_80+`) carries native binary64.

The 20-step cell-by-cell check against the independent Python solver (the
unit-5 oracle; `--device interpreter` gives the same dump bit for bit):

```sh
target/debug/faber run simulations/global-flood/refcheck > /tmp/refcheck.txt
python3 simulations/global-flood/reference/flood_reference.py --n 16 --steps 20 --dump 20 /tmp/refcheck-py.txt --flip-start -43200.0 > /dev/null
python3 simulations/global-flood/reference/refcheck_compare.py /tmp/refcheck.txt /tmp/refcheck-py.txt
```

The refcheck flip starts half a duration early (`--flip-start -43200.0` in
the twin, `PRM_FLIP_START` in the package), so its 20-step window covers
the peak rate. The post-flip potential against the analytic bulge:

```sh
target/debug/faber run simulations/global-flood/potflip > /tmp/potflip.txt
python3 simulations/global-flood/reference/potflip_check.py /tmp/potflip.txt
```

Williamson case 2, the day-5 convergence rung (the unit-6 oracle; one
command runs C16, C32 and C64, about two minutes on `--device cpu`):

```sh
target/debug/faber run simulations/global-flood/w2probe > /tmp/w2.txt
python3 simulations/global-flood/reference/w2_probe.py /tmp/w2.txt
```

For the `--device interpreter` leg set `W2_NMAX` to 16 in
`w2probe/src/main.fab` first (the interpreter needs about five minutes for
C16 and would take hours for C32/C64); its C16 dump is bit-identical to
the cpu device's.

Today's run is the corpus-size C8 aquaplanet flip: 100 steps (6000 s) of
the full launch graph, with the rung-0 validation lines (area, water
volume, ghosts, seams, the first CFL decision) followed by the solve
summary. The two devices print identical lines.

## Files

| Path | What |
| --- | --- |
| `src/params.fab` | constants, the f64 parameter block and clock layouts, the flip profile |
| `src/sphere.fab` | the cubed sphere: panel layout, geometry planes, ghost and seam tables |
| `src/terrain.fab` | terrain planes, the prepared-file format, the synthetic aquaplanet, ghost fill |
| `src/kernels.fab` | the solver contract and the written kernels |
| `src/solver.fab` | the declared solver kernels (bodiless, `@ unstable`) |
| `src/main.fab` | the corpus-size run |
| `smoke/` | the suite case: the same run over the template base, stdout from the reference |
| `probe/` | kernel probes: the kinematics clock dump (compared by `reference/kinematics_probe.py`) and the GAPS probes |
| `dryprobe/` | direct `combine` regression: a dry ghost selects a wet donor whose updated depth and three momentum components must be used |
| `fluxprobe/` | the well-balanced flux oracle (compared by `reference/flux_probe.py`) |
| `restprobe/` | the lake-at-rest and mass-conservation oracle (1000 steps, both devices) |
| `refcheck/` | the 20-step cell dump compared against the Python solver |
| `w2probe/` | the Williamson-2 tilt-45 run to day 5 at C16/C32/C64 |
| `potflip/` | the post-flip potential at sample cells (compared by `reference/potflip_check.py`) |
| `reference/refcheck_compare.py` | the 20-step Faber-vs-Python cell comparison (1e-9 m) |
| `reference/w2_probe.py` | Williamson-2 l2 errors, seam-vs-interior split, convergence |
| `reference/flood_reference.py` | independent binary64 solver; generates the smoke stdout |
| `reference/global_reference.py` | independent binary64 reference for the golden |
| `reference/global_flood_pytorch.py` | PyTorch GPU (`f64`, eager + `torch.compile`) baseline for cross-framework comparison |
| `runs/2026-12-07/` | verified cross-hardware performance ladder JSON runs (M5 Max, RTX 5070, A100, B300) |
| `prep/convert.sh` | GDAL mosaic of the 288 ETOPO 2022 15" tiles into one raw f32 grid |

## Measured Performance Ladder (`faber 1.32.0`, 2026-12-07)

All Faber GPU runs conserve global water mass to **`0 ppb`** via on-device CFL reduction (`cells = 6 * (N + 4)^2`, native IEEE binary64). Raw JSON run records live in [`runs/2026-12-07/`](runs/2026-12-07/).

### 1. Cross-Hardware Scaling (`Apple M5 Max` → `RTX 5070` → `A100-80GB` → `B300-288GB`)

| Hardware | Backend | Max Verified Rung | Cells | Peak FP64 State | Steady `ms/step` | Throughput | Mass Error |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| **Pure Python CPU** (`flood_reference.py`) | CPU (1 thread) | `C8` | `864` | `<0.01 GB` | `38.45 ms` | `0.0225 Mcells/s` | `0 ppb` |
| **Apple M5 Max** (14 CPU threads) | Faber CPU | `C256` | `0.41M` | `0.21 GB` | `151.61 ms` | `2.68 Mcells/s` | `0 ppb` |
| **NVIDIA RTX 5070** (`12 GB` GDDR7) | Faber CUDA | `C1536` | `14.23M` | `7.23 GB` | `139.61 ms` | `101.93 Mcells/s` | `0 ppb` |
| **NVIDIA A100-SXM4** (`80 GB`, `9.7 TF` FP64) | Faber CUDA | `C4096` | `100.86M` | `51.24 GB` | `130.21 ms` | **`774.58 Mcells/s`** | `0 ppb` |
| **NVIDIA B300 SXM6** (`288 GB` HBM3e) | Faber CUDA | **`C8192`** (~1.13 km) | **`403.05M`** | **`204.75 GB`** | `1,802.20 ms` | `223.64 Mcells/s` | `0 ppb` |

*Architecture note:* `global-flood` is FP64-compute-bound. A100's native `1:2` FP64 rate (`9.7 TFLOPS`) delivers `3.46×` higher per-cell throughput than B300's AI-first `sm_103` FP64 rate (`774.6` vs `223.6 Mcells/s`), while B300's `288 GB` HBM3e enables single-card planetary resolution up to **`C8192` (`403.05M` cells, `204.75 GB`)** — `4×` more cells than an 80 GB card can hold.

### 2. Faber vs PyTorch GPU (`reference/global_flood_pytorch.py`)

Note: `reference/global_flood_pytorch.py` uses simplified single-donor ghost gathers and fixed `dt = 60 s` rather than 4-donor bilinear ghost interpolation, symmetric seam-mirror averaging, and on-device CFL reduction — doing slightly less work per step than Faber.

**On `NVIDIA RTX 5070` (`12 GB`, PyTorch `2.10.0+cu128`, [`runs/2026-12-07/rtx5070_baselines.json`](runs/2026-12-07/rtx5070_baselines.json)):**

| Rung | Cells | Faber `1.32.0` (`ms` / `VRAM`) | PyTorch `compile` (`ms` / `VRAM`) | PyTorch Eager (`ms` / `VRAM`) | Faber vs `compile` | Faber vs Eager |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `C64` | `0.03M` | **`0.516 ms`** (`0.02 GB`) | `1.102 ms` (`0.07 GB`) | `20.959 ms` (`0.07 GB`) | **`2.14×`** | **`40.6×`** |
| `C256` | `0.41M` | **`4.516 ms`** (`0.21 GB`) | `5.723 ms` (`0.27 GB`) | `21.015 ms` (`0.36 GB`) | **`1.27×`** | **`4.65×`** |
| `C512` | `1.60M` | **`16.408 ms`** (`0.81 GB`) | `23.096 ms` (`0.86 GB`) | `72.104 ms` (`1.43 GB`) | **`1.41×`** | **`4.39×`** |
| `C1024` | `6.34M` | **`62.931 ms`** (`3.22 GB`) | `94.603 ms` (`3.42 GB`) | `488.177 ms` (`5.66 GB`) | **`1.50×`** | **`7.76×`** |
| **`C1536`** | `14.23M` | **`139.605 ms`** (`7.23 GB`) | `212.481 ms` (`7.68 GB`) | **OOM** | **`1.52×`** | *Faber fits* |

**On `1× NVIDIA B300 SXM6` (`288 GB` HBM3e, PyTorch `2.8.0+cu128`, [`runs/2026-12-07/b300_1x_baselines.json`](runs/2026-12-07/b300_1x_baselines.json)):**

| Rung | Mean Δx | Cells | Faber `1.32.0` (`ms` / `Mcells/s` / `VRAM`) | PyTorch Eager (`ms` / `VRAM`) | PyTorch `compile` | Faber vs Eager |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| `C512` | 18.01 km | `1.60M` | **`7.882 ms`** · `202.7 Mcells/s` · `0.81 GB` | `15.466 ms` (`1.43 GB`) | *Triton `sm_103a` err* | **`1.96×`** |
| `C1024` | 9.00 km | `6.34M` | **`29.509 ms`** · `214.9 Mcells/s` · `3.22 GB` | `51.990 ms` (`5.66 GB`) | *Triton `sm_103a` err* | **`1.76×`** |
| `C2048` | 4.50 km | `25.26M` | **`114.744 ms`** · `220.2 Mcells/s` · `12.84 GB` | `203.116 ms` (`22.56 GB`) | *Triton `sm_103a` err* | **`1.77×`** |
| `C4096` | 2.25 km | `100.86M` | **`453.210 ms`** · `222.6 Mcells/s` · `51.24 GB` | `792.584 ms` (`90.12 GB`) | *Triton `sm_103a` err* | **`1.75×`** |
| `C6144` | 1.50 km | `226.79M` | **`1,015.712 ms`** · `223.3 Mcells/s` · `115.21 GB` | `1,775.536 ms` (`202.52 GB`) | *Triton `sm_103a` err* | **`1.75×`** |
| **`C8192`** | **1.13 km** | **`403.05M`** | **`1,802.201 ms`** · **`223.6 Mcells/s`** · **`204.75 GB`** | **OOM** (`>288 GB`) | **OOM** | *Only Faber fits* |
