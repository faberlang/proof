# Chemical diffusion

This package runs the phase-1 Gray–Scott regular workload on a periodic grid.
The checked lane kernels dispatch a single reaction or diffusion stage for
single-physics cases, or fuse reaction followed by five-point diffusion for
coupled cases. Periodic stencil views use `shift(...).edge<wrap>()` inside
`do device`, with one output writer per cell.

Run from the repository root:

```sh
target/debug/faber run --device cpu --threads 2 simulations/chemical-diffusion -- coupled 40 0.1 medium
target/debug/faber run --device metal simulations/chemical-diffusion -- coupled 40 0.1 medium
target/debug/faber run --device cuda simulations/chemical-diffusion -- coupled 40 0.1 medium
target/debug/faber run --device cpu --threads 2 simulations/chemical-diffusion/smoke
```

## Post-merge regression verification

From the repository root, with Python 3, NumPy, a Rust toolchain and an
executable Faber compiler with the Rust target installed, run:

```sh
: "${FABER_BIN:=$(command -v faber)}"
export FABER_BIN
test -n "$FABER_BIN" && test -x "$FABER_BIN" || { echo 'Faber unavailable' >&2; exit 1; }
python3 -c 'import numpy' || exit 1
python3 -m unittest discover -s simulations/chemical-diffusion/reference -p test_oracle_check.py -v
```

The Faber output tests build the retained materialized Rust baseline, compare
CSV bytes for every `FABER_RUNS` case, and check complete fields against the
binary64 oracle. The NumPy test independently cross-checks that oracle; the
bench-oracle test also checks Faber output. Do not count a run with skipped
tests as verification.

Arguments are `CASE STEPS DT SHAPE`. Defaults are `coupled 40 0.1 medium`.
Cases are `coupled`, `diffusion`, `equilibrium`, and `reaction`; shapes are
`small` (17×19), `medium` (33×35), and the phase-2 refinement rungs
`refine1` (66×70, h = 0.5) and `refine2` (132×140, h = 0.25) — the same
physical domain as `medium` with the mesh refined, seed thresholds scaled,
and the time step reduced per `SCIENTIFIC_MODEL.md`. Output is one CSV
header and one row per cell. The equations, fixtures, and frozen tolerances
are described in `SCIENTIFIC_MODEL.md`.

The package requires native kernel execution (`--device cpu`, `--device metal`,
or `--device cuda` on `sm_80+`). `--device cpu` selects Faber's CPU lane
runtime; it does not replace the lane kernels with a host loop.
