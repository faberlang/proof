# Flat-list heat2d candidate

This package preserves the scenario's deterministic `i32` field, zero outer
boundary, four-neighbor `floor(sum / 4)` update, per-step interior sums, and
row-major final output. It stores each row-major grid in an unbounded
`list<i32>` and fuses each destination write with that step's sum accumulation.

Two buffers remain allocated for the entire solve. Step parity selects the
source and destination, so the program never copies a full list to swap them.
Only interior cells are written after initialization; both buffers' outer
boundaries remain zero.

The numeric shift `neighbors ⇒ 2` is `floor(neighbors / 4)`. The field
invariant is stronger: initialization stores `formula % 256`, so every cell is
in 0…255; each update averages four cells from that range, and the outer
boundary stays zero. Thus the scenario's neighbor sum is in 0…1020 and each
updated cell remains in 0…255.

The sum is stored in `i64`. Even for arbitrary `i32` source cells, four values
sum within `[-2^33, 2^33 - 4]`, which fits `i64`. Arithmetic right shift by two
maps that interval into `[-2^31, 2^31 - 1]`, which fits the destination `i32`.
Both intermediate stores are exact, with no overflow-policy change.


The CLI and timed boundary match the scalar and host-lane packages:
`rows cols steps [samples]`. A zero sample count prints sums then all final
cells. A positive count prints one duration and the complete output for the
cold call and each requested warm call. Each timed solve includes allocation,
initialization, all steps, sums, and full output materialization; printing is
outside the timed interval.
