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

## Post-merge comparison verification

Before closing verification after a merge, run the complete comparison suite
from `simulations/chemical-diffusion/reference` in Bash. Install NumPy for
`python3`, and install the Rust toolchain (including Cargo). Set `FABER_BIN` to
an absolute path to the executable Faber compiler with its Rust target. The
command fails if a prerequisite is missing, a test fails, or any test is
skipped; ordinary package runs do not perform these comparisons.

```bash
set -euo pipefail
: "${FABER_BIN:?Set FABER_BIN to the absolute Faber executable path}"
[[ "$FABER_BIN" = /* && -f "$FABER_BIN" && -x "$FABER_BIN" ]]
python3 -c 'import numpy'
cargo --version
log=$(mktemp)
trap 'rm -f "$log"' EXIT
python3 -m unittest -v test_oracle_check 2>&1 | tee "$log"
grep -qx 'OK' "$log" # unittest reports skips as OK (skipped=...), not OK
```

The suite builds the retained materialized baseline in Rust release mode and
checks ten configurations for CSV byte identity and complete-field binary64
oracle agreement, plus three independent bench-oracle fixtures. The NumPy f64
cross-check compares the Python oracles; it is not a Faber-output test. Record
the command, working directory, proof revision, Faber identity, Rust/toolchain
environment, and full test output with the verification results.
