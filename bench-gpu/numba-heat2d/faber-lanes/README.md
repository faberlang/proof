# Host-lane heat2d candidate

This package keeps the scenario's exact zero-boundary, four-neighbor
`floor(sum / 4)` recurrence and deterministic initial field. It uses host lane
functions with rank-two `for from … at […] thread lane` loops, matching the
native-access TensorLoopAccess fast-path shape, plus a separate reduction after
each timestep. The separate reduction is an algorithm-schedule difference
from the scalar package; it returns the same per-step interior sums. The final
field is materialized in row-major order.

These are host loops that exercise native Rust bulk access; they are not device
kernels. In this scenario's initial `@kernel` experiment, generated native Rust did not
contain TensorLoopAccess helpers. Removing that annotation and using host lane
functions produced the existing bulk-access fast path. This is an observed
code-generation distinction for this package, not a language change.

The CLI matches the scalar package: `rows cols steps [samples]`. With no
samples it prints the sums followed by every final cell. With a positive
sample count it prints one duration and then that complete output for the cold
call and each warm call. Timing includes allocation, initialization, all steps,
sum reductions, and full output materialization; printing happens afterward.
