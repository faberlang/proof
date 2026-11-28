# Video decode: Faber host-port gaps

Measured 2026-10-28 on `radix` peer/video-decode (fc9a66cff7 plus the port), debug `faber`
built on the studio (Apple arm64; go 1.27.3, node + tsc, rustc 1.99, python 3.14, clang).
Docs are stale by default; every row below was reproduced against the built binary. The
repros are single files in `probes/repros/` (and two small packages under `probes/`), each
with its expected and observed output in a header comment. Every comparison is the SHA-256
and size of the whole PNM file against `golden/checksums.txt` (libjpeg-turbo 3.2.1
`djpeg -dct int -nosmooth`): no tolerance anywhere.

The port is the package `src/{util,bits,huffman,idct,color,jpeg,main}.fab`, 1040 lines of
Faber. It reads the `.jpg` with `norma:fs`, writes the PNM with `norma:fs`
(`faber run workloads/video-decode -- IN.jpg OUT.pnm`). `compare.py --faber` builds three
variants (see its docstring): **package** (as written; file I/O), **flat** (the same modules
concatenated, for targets that cannot compile cross-module code) and **embedded** (flat,
with the vector embedded at build time and the PNM printed as decimal text; for targets
that have no file I/O).

## Results

Matches out of 21 vectors, SHA-256 and size of the whole PNM against the golden. "build"
is a build or run error, with the gap id; "no host" means it builds and nothing here can run it.

| target | package (file I/O, as written) | flat (file I/O) | embedded (no file I/O) |
| --- | --- | --- | --- |
| runner | 21 | 21 | 21 |
| rust | 21 | 21 | 21 |
| go | build (G14) | 21 | 21 |
| ts | build (G15) | build (G15) | 21 |
| python | build (G17) | build (G15) | 21 |
| llvm-host | build (G15) | build (G15) | 21 |
| clif | build (G18) | build (G18) | 21 |
| wasm | build (G15, G19) | build (G15, G19) | builds, no host (G19) |

Wall clock of the 21-vector run, embedded variant, debug `faber`: runner 112 s, rust 219 s
(includes the rustc builds), go 18 s, ts 18 s, python 15 s, llvm-host 407 s, clif 30 s.

Everything that matches matches on all the vectors it ran, bit for bit; no target produced
a wrong pixel anywhere. A red cell is always a build failure or a crash, never a
difference in the decoded image. All 21 vectors ran on the embedded variant of seven
targets (147 of 147 byte-identical); wasm was built only.

## Gaps

Each gap names a minimal repro. "Defect" means a Faber (compiler, backend or library)
defect; the source of the port is shaped around it where a neutral workaround existed (the
workaround is marked in the source with the gap id).

**G01 rust: an element read through a reference parameter does not compile. Defect.**
`xs[i]` where `xs` is a `mut list<T>` parameter, or a list reached through a `ref`
parameter or a `ref` class's field, emits `(*p_xs)[l_i]` with an `i64` index:
`E0277 the type [i64] cannot be indexed by i64`. Stores, reads of a list in a local, and
reads of a list field of a `mut` class parameter are cast correctly.
Repro `probes/repros/rust_mut_list_param_read.fab`. Port: lists are returned or kept in a
class field read through a `mut` class parameter (`util.Tables`, `jpeg.decode_mcu`).

**G02 rust: reads clone whole values. Partial fix (performance).** The former
`f.comps[0].plane[i]` lowering cloned the whole component (and its 2 MB plane) per sample;
Rust field projections from indexed genus elements now borrow the selected element, including
nested list projections. The video port no longer uses `Planes` for this path. The 1080p
release output matches the golden byte for byte at 0.091 s (best of three, build excluded).
Standalone owned list-index reads still emit `.cloned()`, as do nested list reads that are
not field projections; read-only list/class parameter behavior is also separate. No repro
file: inspect emitted Rust for a read of `list_of_class[i].list_field[j]` and nested field
projections.

**G03 rust: storing a `mut` alias back into a list, and `mut list[i]` as an argument. Defect.**
`mut Comp c ← f.comps[0]` then `f.comps[0] ← c` emits `*get_mut(0) = l_c` with `l_c:
&mut Comp` (`E0308 expected Comp, found &mut Comp`), and `set(mut f.comps[0])` passes an
`Option<&mut Comp>` where `Option<Comp>` is expected. Repro `rust_alias_store_back.fab`
(runner prints 7).

**G04 check: `mut c.plane` and `c.pw` in one call is SEM052 in one module, clean across a
module boundary. Defect (inconsistent borrow check).** The two fields are disjoint. The
port read `pw` into a local first; the package variant had checked clean until the flat
variant (one module) failed. Repro `sem052_disjoint_fields.fab`.

**G05 lint: WARN008 `unused_mut_parameter` is a false positive when the parameter is only
forwarded `mut` to a function in another module. Defect (lint).** Seen on
`huffman.huff_decode`, `jpeg.decode_block`. Same code in one module does not warn.

**G06 typing: `1 ⇐ t` is a `u64`, and `n ∧ 7` does not compare equal to an `int`. Defect (or
at least a surprise).** `v - (1 ⇐ t) + 1` with `int v` is `SEM011
u64_signed_arithmetic_requires_conversion`; `x ≡ 208 + (n ∧ 7)` with `int x, n` is `SEM010
equality_exact_types_required`. Repro `literal_shift_u64.fab`. Port: `let int one ← 1` and `%`.

**G07 `embed` plus any text index is SEM060. Defect.** `const list<b8> DATA = embed "f"` fails
`SEM060 constant_initializer_not_constant` as soon as the module indexes a string anywhere
(`h[v]`, `HEX[v]`). Package `probes/embed_text_index/` (without the text index it runs).

**G08 llvm-host: a record built in a callee and stored into a list reads back wrong. Defect
(memory safety).** Same family as drone-mission G07. Repro `llvm_record_in_callee.fab`
(runner 23 and 3; llvm-host "array index out of bounds"; inside the decoder the fields read
as garbage). Port: component records are built in the function that reads them; the
Huffman tables are one flat `list<int>` instead of a list of table records.

**G09 llvm-host: `mut c ← list[i]` is a shallow copy, not an alias. Defect (semantics differ
from the runner and rust).** Scalar writes through `c` are lost; the list inside is shared.
Repro `llvm_mut_alias_copies.fab` (runner 7 1 8 8 42; llvm-host 0 1 0 1 1). Port: the
`Comp` record's scalars are `let`, set at construction; only the shared plane is written.

**G10 llvm-host and wasm: a store through a field and an index, `box.xs[i] ← v`, is
unsupported. Defect (missing feature).** llvm-host: `unsupported-mir-shape:nested place
projection set`; wasm: `MIR-to-WASM unsupported: nested place projection set`. Repro
`nested_place_set.fab`. Port: tables are passed as plain `mut list<int>` parameters and
indexed there; no store goes through a record field.

**G11 llvm-host: a loop that touches a list leaks stack; SIGSEGV after about 2^18-2^19
iterations. FIXED (memory safety).** A read `z[1]` cost about 32 bytes per iteration and
an `append` about 16; the program exited 139 with no message. The same read in a function
called from the loop was fine (the frame is released). The emitted module now hoists every
fixed-size body allocation into its function's entry block (`hoist_function_allocas`), so
no loop allocates. Measured 2026-10-30: `llvm_stack_growth.fab` at 2^22 iterations prints
20971520 with exit 0, and it still does with the stack limited to 64 KB (`ulimit -s 64`),
so the loop's stack use does not grow; before the hoist the same file died at 2^19 with
the default 8 MB stack. Repro `llvm_stack_growth.fab`. The first 641x479 run crashed;
port: `decode_mcu`, `render_row` and `util.append_run` are functions of their own so that
no loop is longer than a row, an MCU or 4096 elements.

**G12 llvm-host: release LLVM optimization mislaid mixed-width host state. Fixed.** The
bit-reader's `receive_extend` example reduces the relevant shape to mutable state containing
a `list<b8>`, `int`, `b8`, and `int`, with the shift amount read from a table. The host LLVM
module previously omitted its data layout while it was optimized before clang selected the
native target. LLVM's generic layout assumed 4-byte `i64` alignment, whereas the supported
64-bit host ABI uses 8-byte alignment; SROA then rewrote mixed-width records at offsets that
disagreed with the native ABI. The corrupted reader state could make `t` invalid and trigger
`negative shift count` at `one ⇐ (t - 1)`.

The host emitter now includes the native host data layout before optimization. Removing only
that line from the emitted release module for `01_1x1_444_q75.jpg` makes the unoptimized
control match its golden but makes `opt -O2` fail the `llvm_release_interesting.py` oracle;
with the line present, that vector matches. The reduced source case is
`reference/llvm-host/bit-reader-release-shift.fab` and is checked on runner and llvm-host.
Validation: `compare.py --faber target/debug/faber --targets llvm-host --variants embedded
--release --all-embedded` matched all 21 vectors (0 diffs, 0 errors). The earlier
2026-10-30 20-trap measurement above describes the pre-fix build.


**G13 llvm-host: an index narrowed to `i8` does not link. Defect (missing runtime row).**
`undefined symbol ___faber_aggregate_index_i8_to_i64` (and `..._to_ptr` for a string
element) for `z[i % 3]`. Repro `llvm_narrow_index.fab`. Also the multi-hole format of G19.

**G14 go: a `mut` class parameter forwarded across modules, and norma:console. Defect.**
(a) `cannot use (*p_r) (variable of type *Reader) as **Reader value in argument to
lib.Next` when function `a` in one module forwards its `mut Reader r` to `lib.next(mut r)`;
one module is fine, so the **flat** variant passes and the **package** variant does not
(`go run` in `probes/go_forward_mut_class/`). (b) any program that imports `norma:console`
fails `CODEGEN001 go_failable_call_unhoisted` in console.fab (`probes/repros/stdio_import.fab`).

**G15 leaves: file and stdio availability. Missing feature (known, by target table).**
`faber targets` lists the leaves per target. `fs` exists on rust and go (and the runner);
there is none on ts, python, llvm-host, clif and wasm, so the **package** variant cannot
run there (`the fs leaf is not supported on the ts target (route solum:lege)`). `norma:console`
is worse than its leaf list: importing it pulls the whole module, so `console.write_bytes`
fails on ts and llvm-host with `the stdio leaf is not supported ... (route consolum:hauri)`
though only the write is called (`stdio_import.fab`). Port: output goes through
`fs.write_bytes(path, ...)`, and the **embedded** variant (`embed` in, `print` out) is the
route for targets without file I/O.

**G16 ts: an if/elif chain whose branches call functions and `continue` fails tsc;
`\n` in a format template prints a backslash and an n. Defects.** `TS1107 Jump target
cannot cross function boundary`, and `TS2322 Type 'void' is not assignable to type ...`
when the branches call a function taking a `mut` argument (the chain is emitted as nested
conditional expressions of immediately-invoked functions). Repros `ts_elif_continue.fab`,
`ts_format_escape.fab` (runner `a` newline `5`; ts `a\n5`). Port: one `if` per marker; the
PNM header is built from digits, not from a template.

**G17 python: no package build, and `list.extend` has no lowering. Missing features.**
`PKG001 package_target_assembly_pending` for any package. `CODEGEN001
python_target_unsupported: extende has no Python lowering` (repro `python_extend.fab`). The
port first grew planes by doubling with `extend`; it appends in runs of 4096 now, which
also avoids G11. The flat and embedded variants otherwise run on python.

**G18 clif: `list<saturating<u8>> ↦ list<b8>` inside a function. Missing feature.** `clif-subset:
runtime call Convert Runtime explicit Array->Array` (`faber emit --diagnostics -t clif`
shows the text; `faber build` prints only the code). Repro `clif_list_convert.fab`. Port:
the embedded variant prints the saturating list and never converts it.

**G19 wasm: two or more holes in a format, an aggregate-to-aggregate conversion, and no host
to run the module. Missing features.** `text format arity 3_text_i64_i64` (repro
`wasm_format_arity.fab`); `convert_1_aggregate_to_aggregate` (the byte-list conversion of
the file-writing entry; the embedded variant leaves it out). The module that builds needs
imports (`faber_rt_v1`, `faber_aggregate`) that no host here provides, so wasm is
build-only: nothing runs, nothing is compared.

## Device acceptance pipeline

The IDCT port lives separately in `device/src/idct_device.fab`. It consumes the current
`jpeg.decode_core(..., true, ...)` hand-off: dequantized natural-order coefficients in
component/block-major order. The coefficient tensor is `i32`, the column workspace and
butterfly arithmetic are `i64`, and the final block-major samples are `i32` in 0..255.
This removes the earlier lossy [-8192, 8191] clamp. The helper bounds inputs at 2^40 only
to prove its arithmetic fits; that envelope includes every `i32` coefficient and every
column result from those coefficients. The row pass uses the current host's saturating
byte range limiter, not libjpeg's corrupt-stream wraparound table.

The device-only dimension check now runs immediately after parsing the SOF and before any
component coefficient buffers are allocated. The focused regression,
`probes/test_device_dimension_guard.py`, exercises both oversized axes using the device
coefficient hand-off and confirms rejection at 8193 pixels.

The IDCT-only proof is `probes/test_device_idct.py` with `DEVICE=cpu` and `DEVICE=metal`.
It compares the column workspace against the Python butterfly and the final samples
against both Python and the unchanged Faber host IDCT. Synthetic cases include signed
rounding boundaries, each natural-order position, clipping and wide workspace. Signed
diagonal-AC blocks specifically detect visible-pixel changes from the removed 13-bit
workspace clamp, with an oracle-only comparison against the old clamped calculation.
Eight small JPEG vectors check the actual decoder hand-off against Python's coefficients
and every block's samples against its unmodified `idct_islow`, including component padding.
The probe explicitly converts each host byte to `i32` before comparing with the device
sample. Both devices executed the probe on 2026-11-24 (Studio Apple arm64): `DEVICE=cpu`
and `DEVICE=metal` each passed all 5 tests, as did `device/test_pixel_conversion.py`
(8 tests on each device). The complete 21-vector device pipeline then matched every
golden SHA-256 and size on CPU and Metal (`compare.py --decoder 'bash …/device/run.sh'`,
0 failed on each device), and the host matrix was re-run at 21/21 on runner and rust with
no regressions.

Constraints retained from bring-up:

- A lane writes only its own output coordinate. The IDCT uses 64 output lanes per block;
  each lane recomputes an eight-point pass and selects one result by scalar branches.
- Samples remain `i32` for the colour consumer, with a final explicit clamp to 0..255.
- Lane coordinates are bound to typed `i32` locals before address arithmetic. The caller
  must supply a complete sequence of 64-value blocks within the lane-index envelope.
- The package keeps copies of six host modules under `device/src/`; `sync-host.sh`
  refreshes them and `run.sh` rejects stale copies. The IDCT probe uses `src/` directly.

The earlier upsample/colour kernel remains in `device/src/device.fab`, with one correction:
its block-stride clamp is removed. The host's SOF-derived stride reaches the addressing
helper unchanged, because an `hmax=3` frame up to the advertised 8192 wide needs a stride
of 1026 blocks (first width the old `minimum(1024)` corrupted: 8185); the other input
envelopes are identities for frames inside the 8192 limit. `device/test_pixel_conversion.py`
now proves addressing bounds and `i32` fit for every width and height up to 8192 across all
sampling factors, pins the unclamped pass-through, and checks the block-major addressing
against `reference/jpeg.py`'s row-major replication upsampling (8 tests, passing on CPU
and Metal, 2026-11-24). `device/src/main.fab` wires the complete driver — coefficient
hand-off, `idct_device` columns/rows, `device.color_convert`, PNM output — and all 21
golden PNM comparisons pass on CPU and Metal, with the six host module copies
byte-identical to `src/` and the host matrix green. No Faber syntax or semantics changes
are involved.

## Source choices worth knowing

- Garbage-in policy: malformed input panics (the reference raises). The default host path
  dequantizes each coefficient as it is decoded and IDCTs the block straight into its
  plane. The opt-in `decode_core(..., keep, ..., ...)` path instead retains dequantized
  coefficients in natural-order block-major arrays for a device consumer. A quantization
  table redefined between two scans of one image would be read at its latest value (the
  reference latches it at the first scan). No vector has either case.
- `saturating<u8>` is the range limit (`plane[i] ↤ v + 128`), which equals libjpeg's
  `& 1023` table for descaled values in -512..511; see the README.
- `b8` carries the byte under inspection and each bit is cut out with `b8` shifts and a
  mask; values are assembled in `int`. A `b8` cannot be added or compared with a number,
  so every crossing is `↦ u8` then `↦ int` (a direct `b8 ↦ int` is `SEM016
  bits_conversion_width_mismatch`).
- Integer `/` floors and `⇒` floors, which is what the descale and the upsampling index
  maps need; no truncating division is used on a negative number.
