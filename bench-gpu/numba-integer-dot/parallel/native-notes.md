# Native async-generator row-slab probe

The source package is `parallel/native/faber/`, named `numba-integer-dot-native-async`. It targets the existing Rust package backend and the parent-prepared medium binary input directory (`B=16`, `N=8191`). It is a source-only probe; it has not been built or run while the measurement grid is active.

`slab_dot` takes `copy list<i32>` parameters for one contiguous row slab and vector. It computes every row in the slab and yields one `list<i64>` at the end. `parallel_1`, `parallel_2`, `parallel_4`, and `parallel_8` create explicit cursor bindings with `let _ t0` … `t7` before consuming any cursor. Each `slab_dot(copy slab, copy vector, length)` call happens after the warm-window timer starts. `run_N` consumes each one-list stream, concatenates its results, and ends the timer only after the full output list is ready.

The main async entry reads the shared binary arrays and shape before timing, flattens A, then slices contiguous row slabs for the selected worker count. It performs a warmup call and emits the existing `SAMPLE,<nanoseconds>` plus result-vector protocol for each requested window. No formula or result is embedded in the competitor.

The ownership pattern is grounded in `corpus/mutabilitas/copy-param.fab`: `copy` deep-copies a list at the call. The live Rust generator lowering in `crates/radix-hir-rust/src/decl.rs::generate_async_generator_block` emits one `std::thread::spawn` per async-generator invocation. This route uses OS threads created by the existing backend; thread QoS is not set or observed in this source and must be reported as unverified if measured.

## Source check

```sh
target/release/faber check bench-gpu/numba-integer-dot/parallel/native/faber --target rust
```

Result: pass. No build, run, timing, benchmark, or Git operation was performed, per the measurement-grid hold.

The eventual timing boundary in the source includes per-worker slab/vector copies, thread creation, whole-slab computation, cursor consumption/join, and output concatenation. Binary input decoding and row-slab preparation happen before it. Each producer yields only once, so it does not send one item per row.

## Large shape and int64-bound correctness continuation

After the measurement-grid hold, the medium source was copied to `parallel/native/large/`; only its package name, shape literals, and contiguous slab offsets changed. Each worker branch covers a contiguous portion of `[0, 8388608)` with no gaps or overlaps. The async producer and copy/join/output logic is unchanged.

The large package passed the Rust-target check and built successfully. Build receipt:
`target/performance/numba-integer-dot/rust-build/1793579458182674000/receipt.json`.

- Package: `numba-integer-dot-native-async-large`
- Compiler SHA256: `39a98618228ee436e7c9a460716f99ed23ec1a706d8ad2bb01b895073fc112c8`
- Source tree SHA256: `23109d4916f5f1285146c4489438db31b014e33121982fc89e3e049dc0dd6f9c`
- Artifact: `target/performance/numba-integer-dot/rust-build/1793579458182674000/source/target/release/numba-integer-dot-native-async-large`
- Artifact SHA256: `b851ad13d2c11c7f100d4c202912bc206eef41ed7b126ed80fd604b9c12bad10`

The parent-prepared large binary input hashes match a canonical 64×131072 fixture. The large native artifact ran with four worker producers and `windows=0`; the independent arbitrary-precision checker accepted all 64 outputs. The pre-existing medium native artifact also ran with four worker producers on the parent wide fixture. Its exact checker accepted all 16 outputs, whose oracle extrema are −8,190,999,000 and 8,191,000,000, both outside int32 range.

Exact check/build commands:

```sh
target/release/faber check bench-gpu/numba-integer-dot/parallel/native/large --target rust
target/performance/numba-integer-dot/venv/bin/python bench-gpu/numba-integer-dot/build-rust --package bench-gpu/numba-integer-dot/parallel/native/large
timeout 30 target/performance/numba-integer-dot/rust-build/1793579458182674000/source/target/release/numba-integer-dot-native-async-large target/performance/numba-integer-dot/parallel/inputs/large 0 4 > target/performance/numba-integer-dot/parallel/native/large/large.stdout 2> target/performance/numba-integer-dot/parallel/native/large/large.stderr
timeout 30 env PYTHONDONTWRITEBYTECODE=1 target/performance/numba-integer-dot/venv/bin/python -c 'import sys; sys.path.insert(0,"bench-gpu/numba-integer-dot"); from check import check; print(check("target/performance/numba-integer-dot/parallel/native/large/large-oracle-input.txt", "target/performance/numba-integer-dot/parallel/native/large/large.stdout"))'
timeout 30 target/performance/numba-integer-dot/rust-build/1793578979591619000/source/target/release/numba-integer-dot-native-async target/performance/numba-integer-dot/parallel/wide/inputs 0 4 > target/performance/numba-integer-dot/parallel/native/large/medium-wide.stdout 2> target/performance/numba-integer-dot/parallel/native/large/medium-wide.stderr
timeout 30 env PYTHONDONTWRITEBYTECODE=1 target/performance/numba-integer-dot/venv/bin/python -c 'import sys; sys.path.insert(0,"bench-gpu/numba-integer-dot"); from check import check; print(check("target/performance/numba-integer-dot/parallel/wide/input.txt", "target/performance/numba-integer-dot/parallel/native/large/medium-wide.stdout"))'
```

The oracle checks printed `64` and `16`. The large fixture text SHA256 is `e7e571201562711692b506d373157a5500570d46c2eeeec284c808f523d032b7`; its parent binary files match after little-endian preparation. The wide fixture text SHA256 is `167f51098d5931c3fa91a810e0fc81a3a5698cd6983cbc42a249be456a78ca1e`; its parent binary files also match.

These are functional checks with zero timing windows. No benchmark or performance ratio was collected. The native async worker threads still have no QoS control or observation in this source, so any later comparison must report that limitation.
