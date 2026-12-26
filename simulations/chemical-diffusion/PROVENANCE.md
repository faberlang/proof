# Provenance

This package implements the model contract in
`SCIENTIFIC_MODEL.md`. It uses the specified Gray–Scott
rates, explicit Euler reaction followed by explicit five-point Euler diffusion,
periodic boundaries, deterministic seed rectangles, and `f32` checked kernels.

The output fields are initialized on the host. Each time step dispatches one
public lane kernel: `diffuse` for diffusion-only, `react` for reaction-only,
and `react_diffuse` for coupled cases. The fused kernel evaluates reaction at
the center and four periodic neighbors before applying diffusion. Its neighbor
views use `shift(...).edge<via wrap>()`; no neighbor field is materialized by the
host. The two state pairs alternate between steps, and no kernel reads a buffer
it writes. Generic kernel dimensions match the selected grid.

The retained `materialize/` provenance baseline uses separate reaction and
diffusion launches and materializes the eight neighbor fields on the host.
This implementation makes no claim about device residency or transfer
elimination; route-specific transfer behavior remains subject to measurement.

The independent implementation and numerical controls are maintained alongside
the acceptance materials. No device result is used to define the reference.
This package has no randomness, clipping, fallback solver, or relaxed kernel
tier.
