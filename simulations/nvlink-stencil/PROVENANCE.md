# Provenance

- This simulation is project-authored in pure Faber: a 2D native-FP64 5-point
  diffusion PDE flattened to 1D (`W = 65,536`, `512 KB` per-row halo) designed
  to exercise multi-GPU NVLink halo exchange and owned-slab partitioning via
  `--device cuda --partitions N`.
- The analytical oracle is closed-form: on the checkerboard eigenmode
  `u_0(r, c) = (-1)^(r + c)` with `alpha = 0.25`, every interior cell decays
  by an exact power of two (`u_T(r, c) = (-1)^(r + c) * (0.5)^T`, bit-exact in
  IEEE binary64 up to `T = 500`), requiring no external datasets or donor code.
- `smoke/` drives `init_checker` and `step_diffuse` directly from `../src` via
  the manifest template base and pins the exact analytical stdout (`max-err 0.0`
  across all 21 inter-GPU partition seam rows).
