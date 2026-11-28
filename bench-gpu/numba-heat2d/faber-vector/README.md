# Four-output heat2d candidate

This candidate unrolls four adjacent interior cells. Each cell has an independent
exact i64 neighbor sum and shift, and four independent int64 output-sum lanes.
A bounded scalar tail handles the final zero to three interior columns in every
row.

The field remains `i32`; input values, fixed zero boundaries, per-step sums,
full final output, ping-pong parity and CLI match `faber-flat`. Each timed solve
still allocates and initializes both buffers, advances all steps, records every
sum and materializes all final cells. Printing stays outside timing.

An explicit `vector<i64, size 4>` probe typechecked and built, but the Rust
backend represented it as `[i64; 4]` and emitted vector addition with
`std::array::from_fn`. The release `advance` function had no vector-register
instructions in its disassembly. That representation was dropped for this
candidate in favor of scalar unrolling. This does not propose a language or
compiler change. No benchmark measurements are part of this handoff.
