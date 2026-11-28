# QR static: byte-accurate video over tiled temporal transport

The full video path is implemented in Faber: binary QR recovery, systematic
GF(256) erasure recovery, original keyed tile placement, temporal correlation,
file chunking, and a protected length/SHA-256 manifest. A fresh decoder recovers
the original file from only the persisted carrier and key.

The carrier is a playable FFV1 grayscale Matroska video. Python/FFmpeg handle
q8 sample conversion and the media envelope; they do not recover payload bytes.
The QTV1 profile is carried as metadata. Original file bytes travel exclusively
through the QR tiles; their QVF1 manifest is protected by the same transport.

The first complete proof used a one-second 32x24 H.264 MP4 (2,053 bytes), eight
windows/512 carrier frames, and an 11 MB saved carrier. Native Faber raw output
matched the pinned Rust donor byte for byte. Both Faber and Rust recovered the
saved carrier, and final byte/length/SHA comparisons matched. The debug-build
receipt is `results/video-2026-10-30-debug.json`. The optimized default-command
receipt is `results/video-2026-10-30.json`: 38.28 seconds including 19.79 seconds
of build, native encode 1.92 seconds, native decode 0.55 seconds. These are local
single-run observations, not a general performance benchmark.

Current fixed profile: 165x132, QR v4,64 frames/window,D3/P2, noise0.42,
signal0.22, threshold6,24fps. Capacity is 284 bytes/window. A 64-window cap allows
18,132 original bytes after the 44-byte file manifest. Larger files are refused
explicitly; this is a bounded spike profile. The output preserves exact input
file bytes, including source container metadata. Lossy carrier transcoding and
optical capture remain outside scope.

## Full video commands

```sh
cargo build -p faber
python3 workloads/qr-static/video_test.py
python3 workloads/qr-static/video.py acceptance --out workloads/qr-static/out/video

# User-selected small video; same complete proof:
python3 workloads/qr-static/video.py acceptance --input input.mp4 --out workloads/qr-static/out/custom

# Separate persisted-file encode/decode:
python3 workloads/qr-static/video.py encode input.mp4 example-key carrier.mkv
python3 workloads/qr-static/video.py decode carrier.mkv example-key recovered.mp4
```

## Individual-frame saved-carrier mutation matrix

Run the opt-in fixed-profile matrix with:

```sh
cargo build -p faber
python3 workloads/qr-static/frame_mutations_test.py
python3 workloads/qr-static/frame_mutations.py --out workloads/qr-static/out/frame-mutations
```

The driver creates a deterministic 241-byte fixture (two 64-frame windows),
checks native/donor QTV1 wire parity, muxes a saved FFV1 carrier, and mutates
decoded q8 grayscale samples. Each resulting carrier keeps the original QTV1
header and is decoded again to verify its frame count and sample hash. The five
mutations are removal at frame 20, append of frame 127 at index 128, swap of
adjacent frames 20/21 in one window, replace frame 20 with frame 21, and replace
frame 20 with constant gray 128. Decode destinations begin with sentinels and
must retain them on refusal. A receipt is accepted only when all outcomes match
explicit regression expectations; count-preserving cases are cross-checked
against the frozen donor. Timeout, signal, infrastructure, and unrelated I/O
failures are not counted as decoder refusals.

The committed native-run receipt is
`results/frame-mutations-2026-10-30.json`. On that run, removing one frame
(127 total) and appending one (129 total) both stopped at adapter frame-count
validation. Swapping adjacent frames, replacing one frame with another, and
replacing one with constant gray each recovered the original 241 bytes exactly
in both native and frozen donor decoders. These are measured outcomes for this
fixture and fixed profile, not a general frame-drop recovery or robustness
claim. The receipt pins source and executable hashes and records carrier hashes,
indices, output byte/length/SHA comparisons, and structured refusal evidence.

## Larger tiled dead-zone profile probe (library only)

The production surface supports exactly one tiled profile (165x132). The
library probe `tiled_larger.py` exercises the same existing tiled APIs at one
larger test-only configuration before any decision to broaden the production
envelope: 200x167, QR v4, 64 frames/window, D3/P2, noise 0.42, amplitude 0.22,
threshold 6.0. That gives tile side 33, 6x5 = 30 tiles, 6 groups, and a
476-byte capacity. The 2-pixel right and bottom margins leave 730 video
pixels outside every complete tile, so the dead-zone noise fill survives in
the emitted buffer — border samples the 165x132 profile (whose dead margins
are both zero) never compares. One full-capacity 476-byte deterministic block
(session 1, index 2, count 4) is carried under two fixed keys.

The driver builds both implementations — the Faber entry
`src/tiled_larger_probe.fab` and the frozen-donor oracle
`reference/tiled_larger_main.rs` (outside `reference/vendor/`, which stays
unchanged) — and runs them as `encode|decode KEY INPUT OUTPUT` over raw
little-endian f32 sample streams with no envelope: 2,137,600 samples,
8,550,400 bytes per stream. For each key it requires complete raw parity of
both emitted buffers, byte for byte including all border noise with no
floating-point tolerance, then cross-decodes each implementation's stream
with the other decoder and self-decodes both, back to the exact block
metadata and all 476 payload bytes, and requires wrong-key refusal from both
decoders with no output written. Both binaries verify the block metadata and
payload internally as well. Run it with:

```sh
cargo build -p faber
python3 workloads/qr-static/tiled_larger_test.py
python3 workloads/qr-static/tiled_larger.py --faber target/debug/faber --out workloads/qr-static/out/tiled-larger --receipt workloads/qr-static/results/tiled-larger-$(date +%F).json
```

The build-free unit tests check the driver's layout arithmetic, payload formula,
build commands, refusal classification, and receipt shape. The dated receipt is
`results/tiled-larger-2026-11-03.json`; it pins the configuration, source and
binary identities, every full-buffer SHA-256, and per-child elapsed durations.
On this run both keys passed exact 8,550,400-byte parity; the alpha buffer hash
was `a2ab5184126f782335f8f84faed1b1d7398bbc6e30fed1245ae08410cc71daa4`, and
the beta buffer hash was
`800ee2292144f08a6e3628714f740a5f1f633028ba6aeb040b516ae0051a72f7` (Faber and
donor hashes match within each key). Faber/donor builds took 3.473/0.770 s.
Encode times were 0.343/0.111 s (alpha) and 0.314/0.058 s (beta); individual
cross/self decode and wrong-key refusal times are in the receipt. All decoder
runs recovered metadata `(1,2,4)` and the full 476-byte payload, and both
implementations refused both wrong keys without writing output. These are
single-run observations, not performance thresholds.

This is a measured library probe of existing tiled APIs at one test-only
configuration. It does not add production profile support: `video.py`'s
fixed-profile QTV1 parser, QTV1 acceptance, and file limits remain unchanged.
Nor is it full-frame detector-threshold calibration: tile-sized frames do not
exercise or calibrate the separately omitted full-frame padded detector profile.

## Repeated transport benchmark

`bench.py` is the reproducible single-core comparator for the transport itself.
It benchmarks the existing profile only, against the frozen donor; it never
optimizes algorithms, adds parallelism, alters profiles, or benchmarks FFmpeg
inside the native comparison.

Method. Deterministic hash-chain fixtures fill exactly 1 and 8 tiled windows
(240 and 2,228 original bytes). Both implementations are built outside all
timed regions — Faber native release (`faber build src/video_main.fab --target
rust --release`) and the donor (`rustc --edition=2024 -O
reference/tiled_main.rs`) — and the receipt records the actual commands,
compiler versions, host/platform, binary/source hashes, and workload hashes.
Children run strictly sequentially: one warmup, then five measured repetitions
per implementation and operation. Raw-file QTV1 encode and decode are timed
separately as whole child processes, including native file I/O; these are
serial application measurements, not isolated kernels and not proof of CPU
affinity. The existing q8/FFV1 conversion then runs once per workload, and both
decoders decode the same quantized QTV1 file; media-conversion durations are
recorded as observed cost and are never compared. Every warmup and repeat must
show complete raw encode parity (Faber bytes == donor bytes) and exact
recovered bytes, and the raw encode output must not change between repeats.
Faber/donor ratios are observations; no speed ratio passes or fails a
benchmark, and acceptance requires parity and recovery only.

Run it with:

```sh
python3 workloads/qr-static/bench.py --windows 1,8 --warmups 1 --repeats 5
```

Baseline on the recording host (`results/bench-2026-10-30.json`; medians of 5
serial repetitions, individual durations and spread in the receipt; build
costs 5.68 s Faber native and 1.23 s donor rustc, recorded but never timed as
runtime):

| workload | operation | Faber s | donor s | Faber/donor | Faber frames/s |
| --- | --- | --- | --- | --- | --- |
| 1 window, 64 frames | raw encode | 0.184 | 0.035 | 5.2x | 347 |
| 1 window, 64 frames | raw decode | 0.094 | 0.026 | 3.5x | 683 |
| 8 windows, 512 frames | raw encode | 1.382 | 0.227 | 6.1x | 371 |
| 8 windows, 512 frames | raw decode | 0.534 | 0.164 | 3.3x | 959 |

Fresh uninstrumented verification for this attribution, run with the exact command
below, accepted both workloads with complete donor parity and exact recovery on
every warmup and repeat. The committed copy is
`results/bench-2026-10-30-encode-attribution.json`; these are new local medians,
not replacements for the earlier receipt above:

```sh
python3 workloads/qr-static/bench.py --windows 1,8 --warmups 1 --repeats 5
```

| workload | raw encode Faber median s | raw encode donor median s | ratio |
| --- | ---: | ---: | ---: |
| 1 window, 64 frames | 0.147187 | 0.026768 | 5.4986x |
| 8 windows, 512 frames | 1.082653 | 0.193001 | 5.6096x |

Observed media conversion for the same workloads (never compared): 0.269 s mux
+ 0.159 s demux for 1 window, 1.682 s + 1.054 s for 8 windows. The encode gap
is the optimization target this comparator exists to track; later units should
re-run this benchmark and compare medians, not assume the ratios.

## Optimized encode attribution profile

The bounded verifier builds both the ordinary native encoder and a diagnostic
repeat harness with Faber's `--release` Rust target, then samples deterministic
1- and 8-window fixtures with macOS Xcode Instruments Time Profiler. Exact
invocation (the default output directory is ignored; the committed receipt is
written with `--receipt`):

```sh
python3 workloads/qr-static/profile.py --windows 1,8 --repeat-1 12 --repeat-8 2 --receipt workloads/qr-static/results/profile-2026-10-30.json
python3 workloads/qr-static/profile_test.py
```

`profile_main.fab` repeats the same fixture manifest/chunk logic and calls the
same `tiled.encode`, `wire.pack_samples`, and `fs.write_bytes` functions. It
runs 12 one-window iterations and 2 eight-window iterations in one process to
collect useful samples; its final bytes are checked exactly against the
ordinary optimized `video_main.fab` executable. In addition, the verifier takes
one direct 8-window profile of the ordinary production executable. The receipt
records full compiler and rustc versions, release build and profiler commands,
source hashes, both executable hashes, fixture/output hashes, trace/sample-file
hashes, stack-symbol shares, and native symbol/disassembly command hashes.
The production executable SHA-256 is
`bfa880f038667c1b905c39766c387b66b64bef7eadd7d968ea8c456dc16b324f`; the
repeat-harness executable SHA-256 is
`f0d5a2d5f104e9875e3cc6558605458b434afefe8be442dbc4e021bbce6d9f8b`.

The table gives sampled CPU-stack shares among samples resolving to application
symbols (not wall-time stage percentages). The companion repeats produce the
first two columns; direct production profiling is shown separately because its
packing function retains a distinct optimized symbol:

| workload / method | tiled generation | sample packing | final file output | other / unresolved app work |
| --- | ---: | ---: | ---: | ---: |
| 1 window, repeat harness x12 | 83.4% (196/235) | 0 samples | 4.7% (11/235) | 11.9% |
| 8 windows, repeat harness x2 | 83.7% (220/263) | 0 samples | 4.2% (11/263) | 12.2% |
| 8 windows, direct production process | 81.3% (143/176) | 2.3% (4/176) | 3.4% (6/176) | 13.1% |

Zero packing samples in the repeat harness do not mean zero packing cost: release
optimization inlines that short loop there. The direct 8-window production
capture resolves it, but only four samples land in it, so the share is coarse.
The profile samples at 1 ms, and stack unwinding / symbol attribution loses
some work into the unresolved category. These are statistical CPU-running
samples, not exact cycles, isolated stage timers, or latency fractions. The
profiled repeat-harness wall times include Instruments startup and observer
overhead and are diagnostic only; do not compare them with the fresh,
uninstrumented whole-process timings in `bench.py` or treat them as production
performance.

Within the generation samples, QR encode is the largest single named bucket:
30.1% and 32.3% for the 1- and 8-window repeat profiles. In the direct 8-window
production capture, the generation samples divide into QR encode 31.5%, SHA/PRNG
23.1%, temporal schedule 14.7%, temporal permutation 6.3%, and temporal frame
generation 8.4%; tile/FEC/layout and visible allocation/clone/memory helpers
account for the remainder (6.3% and 9.8%). The repeat profiles put 20.9–27.3%
in SHA/PRNG and 25.9–28.6% in temporal frame generation; optimized inlining
prevents clean schedule/permutation splits there. These are named stack-sample
buckets, not exact function-cycle shares or allocation counts. The committed
receipt has exact sample counts and shares for each run.

Native code inspection used `nm -nm` and LLVM `llvm-objdump -d --demangle` on
the optimized production executable. The selected `qr.encode` disassembly has
38 static `RawVec::grow_one` call sites and 7 clone call sites; its source makes
one candidate-grid copy per each of the eight mask scores. `tiled.encode`
contains 36 static `RawVec::grow_one` call sites and `temporal.encode` has 4;
these are code sites, not dynamic allocation counts. `pack_samples` compiles to
a scalar f32 load/store loop with a capacity check and reserve path, with no
named bulk memcpy/memmove call in that function. `fs.write_bytes` builds a byte
vector from an iterator before the file operation. This identifies allocation
and conversion paths, but static assembly does not quantify bytes copied or
allocation frequency.

One bounded next optimization is to change QR mask scoring in `src/qr.fab`:
reuse one scratch candidate matrix across the eight masks instead of cloning
the base grid for each mask. QR encode accounts for about one-third of sampled
generation work in the repeated profiles, and the source performs the eight
candidate copies explicitly. Preserve the same mask scores and final cell
ordering, then verify exact donor parity and rerun the uninstrumented benchmark.
This is a measured target plus a source-level hypothesis, not a claimed speedup;
no optimization is included here.

The profiler is currently macOS/Xcode-only. It does not count allocations,
prove CPU affinity, or prevent host scheduling and profiler overhead. The trace
bundles and exported sample XML remain in ignored `workloads/qr-static/out/profile/`;
`results/profile-2026-10-30.json` is the portable, source/binary-identified
summary and records those raw artifact hashes. The sampling profile itself does
not replace exact donor parity or recovery acceptance.

Requires FFmpeg/ffprobe and Rust; no third-party Python packages. The driver
builds an optimized native program and always runs the donor oracle (built
automatically unless an explicit oracle path is supplied). Acceptance
compares every raw donor byte and cross-decodes, then runs the fresh Faber
recovery. It rejects wrong keys, truncated video, malformed metadata, frame-count
mismatches, reordered/repeated windows, and corrupted frames. Tiled probes also
prove two erased shards/group recover while three are refused. The native
output is durably written in its workspace only after all windows, metadata,
length and SHA checks pass. The adapter stages the recovered file beside the
user destination, syncs its contents, and atomically replaces the destination;
on POSIX it then syncs the containing directory. Atomic replacement provides
complete-file visibility, while crash durability depends on platform and
filesystem support. A directory-sync error can be reported after the new
complete file is already visible; it cannot roll the replacement back. This
is protocol separation in a fresh process directory, not OS sandboxing.

Outputs under ignored `out/video/` include original.mp4, carrier.mkv,
recovered.mp4, raw QTV1 buffers, execution logs, and receipt.json. The receipt
pins compiler/app/oracle/input hashes and the actual source files. Probe entries
are `src/qr_decode_probe.fab`, `src/tiled_probe.fab`, and `probes/video_wire/`.
Build source entries serially because they share the owning package's native
output; the driver copies its video executable before subsequent builds.

A scalar byte-unpacking implementation timed out at 180 seconds because every
sample cloned its entire raw window. Bulk reinterpretation via tensor f32
removed the quadratic copies; the same debug decoder then finished in 44.90 s.
The optimized native decoder later completed in 0.55 s. The goal and exact
interfaces are in `docs/factory/qr-static/`.
## Fixed-profile payload boundaries and peak resources

`boundaries.py` checks the six deterministic opaque-byte inputs 0, 239, 240,
241, 18,132, and 18,133 bytes against the existing 165x132 QR v4 / 64-frame
profile. A 44-byte QVF1 manifest means 239 and 240 bytes each use one window,
241 bytes crosses to two, and the advertised maximum 18,132 bytes uses all 64
windows (4,096 frames). The 18,133-byte input requires 65 windows and must be
refused by the native encoder before it creates an output.

Run the complete matrix and the focused, build-free harness checks with:

```sh
python3 workloads/qr-static/boundaries.py
python3 workloads/qr-static/boundaries_test.py
```

The driver builds fresh native and donor binaries, records source and binary
SHA-256 identities, and writes `workloads/qr-static/out/boundaries/receipt.json`.
Every supported case requires exact full-file native/donor QTV1 parity, then
saves the existing q8-quantized, lossless FFV1 Matroska carrier and decodes that
carrier in fresh native and donor processes. Both decoders must recover the
exact original bytes, including the zero-byte input. The native app uses the durable
empty-text write route for that zero-length result because the empty-byte durable
write path currently fails with `IoFault.InvalidArgument`. Outputs are cleared before
each child; the over-capacity case is accepted only for the attributed native
`child_exit` containing the fixed-profile capacity diagnostic and no new output.
A child start/management failure, timeout, unrelated panic, success, or output
creation cannot count as expected refusal.

Measured once on macOS 27.0.1, arm64 (`/usr/bin/time -l`; peak resident set
size as reported in bytes, displayed below in MiB = 1,048,576 bytes). Times are
whole native child wall seconds. The media column is observed q8/FFV1 mux and
demux wall time, not compared against native runtimes.

| Input bytes | Expected / actual windows | Expected / actual frames | Raw QTV1 bytes | Carrier bytes | Native encode seconds / peak RSS | Native decode seconds / peak RSS | Media mux / demux seconds |
| ---: | :---: | :---: | ---: | ---: | :---: | :---: | :---: |
| 0 | 1 / 1 | 64 / 64 | 5,575,736 | 1,391,139 | 0.226 / 832.0 MiB | 0.207 / 25.5 MiB | 0.179 / 0.137 |
| 239 | 1 / 1 | 64 / 64 | 5,575,736 | 1,391,203 | 0.170 / 832.2 MiB | 0.169 / 25.5 MiB | 0.331 / 0.310 |
| 240 | 1 / 1 | 64 / 64 | 5,575,736 | 1,390,995 | 0.180 / 832.1 MiB | 0.221 / 26.0 MiB | 0.353 / 0.250 |
| 241 | 2 / 2 | 128 / 128 | 11,151,416 | 2,778,664 | 0.317 / 1,668.9 MiB | 0.202 / 25.6 MiB | 0.627 / 0.427 |
| 18,132 | 64 / 64 | 4,096 / 4,096 | 356,843,576 | 88,871,949 | 47.718 / 23,334.0 MiB | 3.579 / 28.7 MiB | 14.957 / 5.748 |
| 18,133 | 65 / refused | 4,160 / refused | — | — | 0.009 / 2.7 MiB | — | — |

These are single-run host observations, not portable thresholds. Per-child peak
RSS is the operating system's maximum-resident-set report from the native
process, normalized to bytes in the receipt; the `/usr/bin/time` wrapper is not
included in that process's RSS. Measurements are explicitly `unavailable` (with
a reason, never zero) on hosts without a supported RSS mechanism. In particular,
the 64-window encoder's observed 23,334.0 MiB peak is a material resource cost,
not an estimate of a safe concurrent workload. The full per-child times, RSS,
media sizes/costs, actual counts, refusal evidence, source hashes, and binary
hashes are in the ignored receipt.

## Original temporal-encoder MVP


The Faber application encodes a message into a QR matrix, seeds xoshiro256**
with SHA-256, shuffles balanced temporal chips and per-frame spatial
permutations, and embeds the QR signal in 64 f32 noise frames. The application
contains the actual algorithms; it does not call the Rust encoder.

The frozen Rust oracle then recovers the original message from the exact
Faber-generated frame bytes. Tests also compare SHA-256 bytes, initial PRNG
words, every QR cell, and every frame bit against the Rust implementation.
There is no floating-point tolerance in this MVP.

## Run locally

From the repository root, using Python 3.9+ and the Rust toolchain:

```sh
cargo build -p faber
python3 workloads/qr-static/run_test.py
python3 workloads/qr-static/run.py --all
```

Without `--all`, the driver selects five smoke vectors. `--faber PATH` selects
a compiler; `--out DIR` selects the result directory. The driver builds both
the Faber package for the native Rust target and a std-only Rust reference.
Each case has a 60-second timeout, each build 120 seconds, and a timeout kills
the child's process group. `--skip-build` is only for explicitly reusing the
already built binaries; their hashes still appear in the receipt.

Outputs in `out/` (ignored by Git):

- `receipt.json`: source/binary hashes, compiler commit, host, build/generation
  times, per-case verdicts, and full-frame hashes.
- `<case>.f32`: all 64 frames, frame-major then row-major, little-endian f32.
- `<case>-static.png`: a grayscale preview of the first Faber-generated frame.
- `<case>-qr.png`: the exact Faber-generated QR matrix with a white quiet zone.
- Build logs and per-case standard error.

The generated program's stdout is a versioned integer-word protocol:
`QRSTATIC1`, QR size, frame width, frame height, frame count, 32 digest bytes,
eight PRNG words, the QR cells, and each f32 frame word interpreted as u32.
The comparator checks exact counts and word domains before comparison.

## Profile and acceptance boundary

The profile is 64 frames, noise amplitude 0.42, signal amplitude 0.22, and
decoder threshold 6.0. Frames match the QR dimensions: 21, 25, 29, 33, 37, or
41 cells per side. QR encoding is byte mode, EC-H, versions 1–6, up to 58
UTF-8 bytes. The full run covers 13 messages: empty input, both sides of each
version-capacity boundary, maximum capacity, and UTF-8 with a long Unicode key
that also exercises multi-block SHA-256.

Every vector must match every reference stage, cross-decode to the original
payload, and fail original-payload recovery with the wrong key. A 59-byte
payload must be refused. Checker tests plant QR and last-frame corruption,
truncated output, and infinity, and verify frozen-reference source hashes.

Frame dimensions intentionally follow the QR. In an initial reference-only
probe, putting a 21-cell QR into a 41-cell frame diluted the full-frame mean
detector score to 4.813, below the donor's fixed threshold of 6.0. Padding
requires its own calibrated profile and is outside this MVP; the threshold
was retained.

The committed receipt is `results/mvp-2026-10-30.json`. It records the exact
compiler commit and hashes of all acceptance inputs, including the harness.
Acceptance inputs were untracked when the initial receipt was captured;
`tracked_dirty` describes tracked files only. The hashes identify those inputs
independently of the later commit containing them.

This is native CPU/Rust parity with the pinned implementation. It does not
establish GPU performance, Faber decoding, robustness to transmission faults,
standards certification, or cryptographic concealment. Generation timing
includes QR encoding and textual output; it is not an isolated kernel benchmark.
The source checker reports two complexity warnings for QR pattern placement
and mask scoring. Native Rust build warnings are retained in its log.
The formatter currently refuses some imported mutable calls; see `GAPS.md`.

## Reference provenance

`reference/vendor/` contains the donor's production Rust source from
`ianzepp/qrstatic` at `19ecca086726d58848f7ec84be7fc74d29d72a22`.
`reference/provenance.json` records original and vendored hashes and the
declared MIT license. Only trailing test modules were omitted. The small
`reference/main.rs` and `vendor/codec/mod.rs` adapters are local to this spike.
Execution reads no other repository and requires no third-party Python or
Rust packages.

The spike exposed and fixed three compiler defects, each with a focused
regression: imported `mut` argument facts, raw-bit shift parentheses in Rust
tail expressions, and non-moving reads of string fields in structural records.
Minimal Faber reproductions are under `probes/`.
