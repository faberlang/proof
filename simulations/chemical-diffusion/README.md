# Chemical diffusion

This package runs the phase-1 Gray–Scott regular workload on a periodic grid.
The checked lane kernels dispatch a single reaction or diffusion stage for
single-physics cases, or fuse reaction followed by five-point diffusion for
coupled cases. Periodic stencil views use `shift(...).edge<via wrap>()` inside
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

Before closing verification, run the complete comparison suite from the
repository root. It requires an absolute path to an executable Faber binary,
its Rust target and Rust toolchain, and Python 3 with NumPy installed. Package
smoke runs alone do not perform these comparisons.

```sh
export FABER_BIN=/absolute/path/to/faber
cd simulations/chemical-diffusion/reference
python3 - <<'PY'
import os
import sys
import unittest

binary = os.environ.get('FABER_BIN', '')
if not os.path.isabs(binary) or not os.path.isfile(binary) or not os.access(binary, os.X_OK):
    sys.exit('FABER_BIN must be an absolute path to an executable file')
import numpy  # Required: the NumPy cross-check must not skip.
import test_oracle_check

suite = unittest.defaultTestLoader.loadTestsFromModule(test_oracle_check)
result = unittest.TextTestRunner(verbosity=2).run(suite)
if not result.wasSuccessful() or result.skipped:
    sys.exit('Verification failed or skipped tests')
PY
```

A successful run has zero failures and zero skips: it builds the retained Rust
release baseline and checks 10 byte-identical CSVs, 10 complete fields against
the binary64 oracle, and three independent bench-oracle fixtures. The NumPy
cross-check compares Python implementations; it is not Faber verification.
Record the command, working directory, proof revision, Faber identity, Rust and
Python/NumPy toolchain versions, and complete test output with the verification
receipt. Any failed build, comparison, or skipped test leaves verification open.
