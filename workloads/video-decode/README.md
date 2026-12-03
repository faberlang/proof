# Video decode: bit-exact, integer, serial-parse acceptance workload

The drone workload (`../../simulations/drone-mission`) is branchy float state; A2 (`../a2-flood`) is
uniform float grid math. This one is the integer side of the language, and it has an
oracle with no tolerance.

What it stresses that those do not:

- **Serial bit-level parsing.** Huffman now, arithmetic or VLC coding later, on the
  raw-bits domain (`b8`, `b32`; shifts, masks) with data-dependent code lengths.
- **Exact integer transforms** with defined rounding (the islow IDCT, fixed-point colour
  conversion): the Faber store rule ("math in the ether, the destination decides at the
  store") is what makes the arithmetic mean what the C code means.
- **Clipping to 0..255** at the store, which is `saturating<u8>`.
- **Dense 2D indexing** at edges: 8x8 blocks, MCUs, planes cropped at sizes that are not
  multiples of 8 or 16.
- **A bit-exact oracle.** One SHA-256 per decoded frame; any off-by-one rounding shows.

Plan, in order. Steps 1 and 2 exist; step 3 has its seed clips and pinned oracle.

1. **Baseline JPEG reference + vectors.** Python decoder, 21 test files, golden checksums
   from libjpeg-turbo. Done.
2. **Faber host port** of the JPEG decoder, compared byte for byte on every host target.
   Done (see "Faber port" below and `GAPS.md`).
3. **MPEG-1 video reference + vectors.** Same method, ffmpeg `framemd5` as oracle.
4. **Faber port of MPEG-1**, then the **device pieces**: IDCT, colour conversion, motion
   compensation as kernels.

## Layout

```text
workloads/video-decode/
  README.md  GAPS.md  compare.py  faber.toml
  vectors/     21 baseline JPEGs (254 KB) + make_vectors.sh (how they were made)
               mpeg1/ three MPEG-1 seed clips + make_vectors.sh + make_dconly_intra.py (the DC-only intra seed writer) + checksums.txt + README.md
  golden/      checksums.txt (SHA-256 + size of djpeg's PNM per vector) + make_golden.sh
               mpeg1/ per-clip framemd5 goldens + metadata.txt + make_golden.sh + check_golden.sh
  reference/   jpeg.py (decoder, 477 lines) + test_jpeg.py (18 tests); mpeg1.py + mpeg1_idct.py + tests
  src/         the Faber decoder: util bits huffman idct color jpeg main (1040 lines)
  device/      the host-driven IDCT + upsample/colour-conversion device package
  probes/      minimal repros for every gap in GAPS.md
```

## Re-run step 1

```bash
cd workloads/video-decode/reference
python3 -m unittest test_jpeg            # 18 tests; the proof is VectorsMatchDjpeg (~2 s)
python3 jpeg.py ../vectors/16_641x479_420_q75.jpg out.ppm
python3 jpeg.py --sha256 ../vectors/16_641x479_420_q75.jpg

cd ..
python3 compare.py                                   # reference vs golden, byte for byte
python3 compare.py --decoder 'CMD ARGS'              # any decoder: CMD ARGS <file.jpg> > PNM
python3 compare.py --check-golden                    # golden rows still equal djpeg's (needs djpeg)

# regenerate (needs ffmpeg and libjpeg-turbo; both are Homebrew installs on the studio)
vectors/make_vectors.sh vectors && golden/make_golden.sh
```

The reference runs on Python 3.9 and 3.14 (standard library only); 1920x1080 decodes in
under a second on the studio.

Tool versions behind the committed golden: libjpeg-turbo 3.2.1 (build 20261026,
Homebrew, arm64 with SIMD). The vectors were cut with the same `cjpeg`; ffmpeg only
generated the synthetic sources (`testsrc2`, `smptebars`, `mandelbrot`, seeded noise),
so no copyrighted image is involved. `make_vectors.sh` is provenance, not a promise of
identical bytes on another ffmpeg or cjpeg; the committed `.jpg` files are the vectors.

## Vectors

All baseline sequential (SOF0), Huffman, 8-bit, JFIF YCbCr (grayscale for 07 and 18),
built by `cjpeg -baseline -dct int`. Sizes in bytes of the JPEG.

| file | size | sampling | quality | restart (MCUs) | source | bytes |
| --- | --- | --- | --- | --- | --- | --- |
| 01_1x1_444_q75 | 1x1 | 4:4:4 | 75 | off | testsrc2 | 631 |
| 02_16x16_444_q75 | 16x16 | 4:4:4 | 75 | off | testsrc2 | 834 |
| 03_16x16_420_q75 | 16x16 | 4:2:0 | 75 | off | smptebars | 659 |
| 04_33x17_444_q50 | 33x17 | 4:4:4 | 50 | off | testsrc2 | 992 |
| 05_33x17_422_q75 | 33x17 | 4:2:2 | 75 | off | testsrc2 | 1074 |
| 06_33x17_420_q95 | 33x17 | 4:2:0 | 95 | off | testsrc2 | 1368 |
| 07_33x17_gray_q75 | 33x17 | gray | 75 | off | testsrc2 | 590 |
| 08_1x33_420_q75 | 1x33 | 4:2:0 | 75 | off | testsrc2 | 663 |
| 09_33x1_422_q75 | 33x1 | 4:2:2 | 75 | off | smptebars | 695 |
| 10_64x64_420_q75_rst1b | 64x64 | 4:2:0 | 75 | every 1 (DRI 1, 15 RSTs) | testsrc2 | 2044 |
| 11_65x49_422_q75_rst2 | 65x49 | 4:2:2 | 75 | every 10 (2 MCU rows, 3 RSTs) | testsrc2 | 2145 |
| 12_100x75_440_q75 | 100x75 | 4:4:0 (1x2) | 75 | off | mandelbrot | 2784 |
| 13_100x60_411_q75 | 100x60 | 4:1:1 (4x1) | 75 | off | testsrc2 | 2710 |
| 14_129x97_444_q95_noise | 129x97 | 4:4:4 | 95 | off | noise | 24921 |
| 15_64x64_444_q100_noise | 64x64 | 4:4:4 | 100 | off | noise | 14249 |
| 16_641x479_420_q75 | 641x479 | 4:2:0 | 75 | off | mandelbrot | 28751 |
| 17_641x479_422_q50 | 641x479 | 4:2:2 | 50 | off | smptebars | 12442 |
| 18_641x479_gray_q95 | 641x479 | gray | 95 | off | testsrc2 | 24170 |
| 19_641x479_444_q75_rst20b | 641x479 | 4:4:4 | 75 | every 20 (242 RSTs) | testsrc2 | 35939 |
| 20_640x480_420_q75_opt | 640x480 | 4:2:0 | 75 | off | testsrc2 | 17840 (`-optimize`: image-specific Huffman tables) |
| 21_1920x1080_420_q75 | 1920x1080 | 4:2:0 | 75 | off | testsrc2 | 78468 |

(The 4:4:0 and 4:1:1 rows are beyond the requested set; they cover non-square and 4x
horizontal sampling ratios in the generic upsampler.) Coverage measured over the set:
94,546 blocks, 462 ZRL (0xF0) symbols, 1,075 blocks with all 63 AC slots coded and no
EOB, AC magnitude categories up to 9, and output samples that clip at both 0 and 255.

Golden = `djpeg -dct int -nosmooth -pnm`: libjpeg's integer islow IDCT, plain (non-fancy)
upsampling, P6 for colour and P5 for gray. `-nosmooth` also routes h2v1/h2v2 images
through libjpeg's merged upsample + colour conversion (`jdmerge.c`); it uses the same
tables and the same expressions per pixel, so its output equals "replicate, then
convert", which is what the reference does. The checksum covers the whole file, header
included (`P6\n<w> <h>\n255\n`).

## Results (2026-10-28, studio, Python 3.14, libjpeg-turbo 3.2.1)

All 21 vectors decode to the golden SHA-256 and size. The 1920x1080 output is also
`cmp`-identical to djpeg's file. No vector mismatches.

## Integer pipeline (what the Faber port must mirror)

Names are those of `reference/jpeg.py`, which follows `jidctint.c` and `jdcolor.c` of
libjpeg operation for operation. Every integer is exact (unbounded in the reference).
The only places a width matters are the final stores into 8-bit samples.

### 1. Entropy decoding (T.81 F.2)

- Bits come MSB first. `FF 00` is a data byte `FF`; any other `FF xx` is a marker and
  ends the segment. The reader never prefetches past the byte it is consuming.
- A Huffman code is read one bit at a time; the code is canonical (T.81 Annex C): codes
  of one length are consecutive; going to the next length doubles the next code.
  Symbols with the same length are in DHT order.
- DC: category `t`, then `t` bits `v`; `EXTEND`: `v < 2^(t-1) ? v - 2^t + 1 : v`
  (`t = 0` gives 0). `DC = pred + diff`, `pred` starts at 0 per component and again after
  every restart marker. `pred` is a plain int (libjpeg keeps 16 bits; no valid stream
  differs).
- AC: symbol `rs`, run `r = rs >> 4`, size `s = rs & 15`. `s = 0`: `r = 15` is ZRL (skip
  16 coefficient slots, no EOB), otherwise EOB. Else `k += r`, store
  `EXTEND(bits(s))` at zigzag position `k`, `k += 1`. A block may end at `k = 64` with
  no EOB. `k > 63` after a run is an error.
- Restart: with `DRI = n`, after every `n` MCUs drop the partial byte, require
  `FF D0+(i mod 8)` (`i` counts restarts from 0, fill `FF` bytes allowed before it),
  reset all DC predictors. Restart intervals decode independently: that is the hook for
  parallel entropy decoding on the device later.
- MCU layout: interleaved scan, per MCU each component in frame order, `H x V` blocks
  row-major. A one-component scan is one block per MCU over `ceil(ceil(W*h/hmax)/8)` by
  `ceil(ceil(H*v/vmax)/8)` blocks (so a gray image with declared `2x2` sampling is not
  padded to 16).
- Image sizes: `mcux = ceil(W / (8*hmax))`, `mcuy = ceil(H / (8*vmax))`; component block
  grid `mcux*h` by `mcuy*v`. Padding blocks decode like any other; the output crops.

### 2. Dequantize

`coef[natural(k)] = zigzag_coef[k]`, then `x[i] = coef[i] * q[i]`, both natural order,
plain int product. The DQT stores `q` in zigzag order; convert on load with the same
`ZIGZAG` table. `q` is latched per component at its first scan.

### 3. IDCT (`idct_islow`, jidctint.c)

Constants `FIX(x) = floor(x * 2^13 + 0.5)`, `CONST_BITS = 13`, `PASS1_BITS = 2`:

```
0.298631336=2446  0.390180644=3196  0.541196100=4433  0.765366865=6270
0.899976223=7373  1.175875602=9633  1.501321110=12299 1.847759065=15137
1.961570560=16069 2.053119869=16819 2.562915447=20995 3.072711026=25172
```

One 1-D pass over `i0..i7` (all products are exact, nothing is rounded inside):

```
z1  = (i2 + i6) * 4433
t2  = z1 + i6 * -15137            t3  = z1 + i2 * 6270
t0  = (i0 + i4) << 13             t1  = (i0 - i4) << 13
t10 = t0 + t3   t13 = t0 - t3     t11 = t1 + t2   t12 = t1 - t2
t0, t1, t2, t3 = i7, i5, i3, i1
z1 = t0 + t3   z2 = t1 + t2   z3 = t0 + t2   z4 = t1 + t3
z5 = (z3 + z4) * 9633
t0 *= 2446  t1 *= 16819  t2 *= 25172  t3 *= 12299
z1 *= -7373  z2 *= -20995  z3 = z3 * -16069 + z5  z4 = z4 * -3196 + z5
t0 += z1 + z3   t1 += z2 + z4   t2 += z2 + z3   t3 += z1 + z4
out = (t10+t3, t11+t2, t12+t1, t13+t0, t13-t0, t12-t1, t11-t2, t10-t3)
```

- **Pass 1, columns** (`c = 0..7`, input `x[c + 8r]`): each output `o_r` is
  `ws[c + 8r] = (o_r + 2^10) >> 11` (descale by `CONST_BITS - PASS1_BITS = 11`).
- **Pass 2, rows** (`ws[8r .. 8r+7]`): each output is
  `limit[((o_k + 2^17) >> 18) & 1023]` (descale by `CONST_BITS + PASS1_BITS + 3 = 18`).
- `limit` is the 1024-entry post-IDCT range-limit table of `jdmaster.c`: index `v`
  (a `& 1023` of the descaled value) gives `v + 128` for `v < 128`, `255` for
  `128 <= v < 512`, `0` for `512 <= v < 896`, `v - 896` for `v >= 896`. For descaled
  values in `-512..511` (everything a valid stream produces) this is exactly
  `clamp(x + 128, 0, 255)`, i.e. `saturating<u8>` of `x + 128`.
- The shortcuts in `idct_islow` (an all-AC-zero column becomes `x0 << 2`, an all-zero
  row tail becomes `(w0 + 16) >> 5`) are bit-identical to the general path (the tests
  prove it); the port may omit them.

Truncation versus floor, everywhere it matters:

- Every `>>` above is an arithmetic shift, i.e. floor division by a power of two.
  Descaling negative values with truncating division (`/` in C99, or `int(x / 2^n)`)
  is wrong by one on every odd negative case. In Faber `x ⇒ n` on a number is
  `floor(x / 2^n)` (the skill's shift row), which is the required operation.
- `a << 13` of a negative `a` is `a * 8192`; there is no wrap or sign trouble in the
  ether. `x ⇐ n` on a number is `x * 2^n`.
- Rounding is "add half, then shift" (round half up in the floor sense), never
  round-half-even (this is not the `⌊x⌉` rounding of Faber).
- `limit[]` indexing uses `& 1023` on a possibly negative int: it is the two's
  complement low 10 bits (Python `&` and C agree). With the clamp form no mask is needed.

### 4. Upsampling

Plain replication: output pixel `(x, y)` of component `c` is
`plane_c[y * v_c // vmax][x * h_c // hmax]` (integer floor division; operands are
non-negative). The planes are the full-block IDCT outputs, so the source never runs out
of rows or columns at odd sizes. No `+1` offsets, no triangle filter (that is the
"fancy" upsampling `-nosmooth` turns off).

### 5. YCbCr to RGB (`ycc_rgb_convert`, jdcolor.c)

`SCALEBITS = 16`, `ONE_HALF = 2^15`, `FIX(x) = floor(x * 2^16 + 0.5)`:
`FIX(1.40200) = 91881`, `FIX(1.77200) = 116130`, `FIX(0.71414) = 46802`,
`FIX(0.34414) = 22554`. For `i = 0..255`, `x = i - 128`:

```
Cr_r[i] = (91881 * x + 32768) >> 16        Cb_b[i] = (116130 * x + 32768) >> 16
Cr_g[i] = -46802 * x                       Cb_g[i] = -22554 * x + 32768
R = clamp(Y + Cr_r[Cr])
G = clamp(Y + ((Cb_g[Cb] + Cr_g[Cr]) >> 16))       // sum first, then one floor shift
B = clamp(Y + Cb_b[Cb])
```

`clamp` to 0..255 is `saturating<u8>` at the store of the sample. The two `>> 16`
here are again floor shifts on possibly negative values (`Cr_r[0] = -179`, not `-180`
or `-178`). Components are JFIF YCbCr unless an Adobe marker says transform 0 or the
component ids are `R G B` (then no conversion). Gray: the IDCT output is the pixel.

### 6. Output

`P6\n<W> <H>\n255\n` then `W*H*3` bytes (row-major, R G B), or `P5` and `W*H` bytes for
gray. The golden checksum is over that whole file.

### Caveat: out-of-range input

libjpeg-turbo's SIMD IDCT multiplies in 16 bits and saturates packed results; the C
reference does neither. For coefficient values a real encoder produces (|coef * q|
< 2^15) all agree, which the 21 vectors confirm. Corrupt or adversarial streams are not
in the set and are not covered by the golden.

## Step 3: MPEG-1 video (plan)

- **Vectors.** `ffmpeg -f lavfi -i testsrc2/smptebars/mandelbrot -c:v mpeg1video` with
  fixed GOPs (`-g`, `-bf`) so I, P and B pictures, forward/backward/bidirectional
  motion and skipped macroblocks all occur; odd sizes (not multiples of 16);
  `-qscale` and `-b:v` variants; a small intra-only and a P-only stream. About 12 clips
  of 10 to 30 frames, in an `.m1v` elementary stream (no system layer).
- **Oracle.** `ffmpeg -i clip.m1v -f framemd5 -` (per-frame MD5 of the decoded frames in
  `yuv420p`); store as golden. No tolerance. Risk to settle first: MPEG-1 only requires
  IDCT accuracy (IEEE 1180), not bit-exactness, so ffmpeg's output depends on its IDCT
  choice. Pin it with `-idct simple` (or whichever ffmpeg version-stable C IDCT proves
  deterministic across the studio and a fresh build) and `-flags +bitexact`, and have
  the Python reference reproduce that exact IDCT, mismatch control (oddification)
  included. If it cannot be pinned, the fallback oracle is the reference's own output
  checked against ffmpeg within an IEEE 1180 bound, and the golden becomes the
  reference's per-frame checksums.
- **Reference.** `reference/mpeg1.py`, standard library only, from ISO 11172-2: sequence,
  GOP and picture headers; start-code scanning; slices and macroblock types; the VLC
  tables (macroblock address increment, macroblock type, coded block pattern, motion
  vectors, DC size, run-level coefficients with escape); intra DC prediction; dequant
  with the intra/non-intra matrices and the mismatch control; half-pel motion
  compensation with the exact rounding (`(a + b + 1) >> 1` for bidirectional and for
  half-pel averaging, round up); I/P/B reordering to display order; output as
  `yuv420p` frames for the `framemd5` comparison. It reuses the JPEG decoder's bit
  reader, Huffman idea and a (different) IDCT.
- **Proof.** `test_mpeg1.py` decodes every clip and matches the golden frame MD5s.

### Seed clips and pinned oracle (2026-10-30, done; DC-only seed 2026-11-02)

`vectors/mpeg1/` holds three small elementary streams made by `make_vectors.sh`:
the DC-only intra seed, an I/P chain, and an I/P/B stream. Picture types were
read back with `ffprobe` and are asserted by the script, not inferred from
`-g`/`-bf`:

| clip | dimensions | pixel format | frames | picture types | bytes |
| --- | --- | --- | --- | --- | --- |
| `01_intra_44x36_q2.m1v` | 44x36 | yuv420p | 3 | I I I | 383 |
| `02_p_64x48_q2.m1v` | 64x48 | yuv420p | 6 | I P P P P P | 2851 |
| `03_ipb_64x48_q2.m1v` | 64x48 | yuv420p | 8 | I B B P B B P P | 4389 |

The intra seed is DC-only by construction: `vectors/mpeg1/make_dconly_intra.py`
writes it deterministically (no encoder, byte-identical on every machine), with
DC differences that vary per block, macroblock, plane and frame in both signs,
so intra DC prediction, its per-slice reset and the 44x36 crop are all
exercised. The original ffmpeg mandelbrot intra clip carried AC coefficients
and was refused by the DC-only subset; replacing it reconciles the seed with
the scope (AC decoding is follow-up work, and the P/B clips still carry AC and
inter data for it). A DC-only block reconstructs to its constant DC value
exactly under the pinned simple IDCT, so the seed's framemd5 golden is pinned
analytically; `golden/mpeg1/check_golden.sh` verifies it against ffmpeg where
the pinned build is installed.

The step-3 reference proof for this scope is in place:
`reference/mpeg1.py` decodes the DC-only intra seed end to end - start-code
scan, sequence/GOP/picture headers, slices, macroblock address and DC VLCs,
EOB enforcement, per-slice predictor resets, dequantisation, simple IDCT and
cropped `yuv420p` output - and `reference/test_mpeg1.py`
(`DcOnlySeedClipTests`) matches every frame's size and MD5 against the pinned
framemd5 golden, plus a block-constancy check that pins the seed's bytes.
AC payloads, skipped macroblocks and P/B pictures are refused with explicit
errors (also tested).

The oracle is ffmpeg 9.0.2 (Homebrew build 9.0.2_1, Apple arm64; full build
configuration in `vectors/mpeg1/ffmpeg-version.txt`), decoded with the explicit C
integer IDCT and `yuv420p`:

```bash
ffmpeg -hide_banner -nostdin -v error -flags +bitexact -idct simple \
  -i CLIP -pix_fmt yuv420p -f framemd5 -
```

`-idct int` changes the frame data of every clip, so the simple-IDCT choice is real.
Three repeated decodes per clip were byte-identical; `golden/mpeg1/check_golden.sh`
repeats that check against the committed goldens and the input hashes. The fallback
oracle was not used. Cross-build determinism is unresolved: only the Homebrew 9.0.2_1
build is installed on this studio. Exact encode commands, hashes, and regeneration
steps are in `vectors/mpeg1/README.md`.

## Faber port (step 2)

`src/` is a package (`faber.toml`, `edition balbus`, locale `en`), 1040 lines:

| file | what |
| --- | --- |
| `util.fab` | `b8 -> int`, `be16`, zero/filled lists, the `Tables` class |
| `bits.fab` | `BitReader` over `list<b8>`: byte-stuffing, `next_bit` on `b8` shifts and masks, `receive_extend`, restart markers |
| `huffman.fab` | canonical tables (T.81 F.2.2.3 DECODE) in one flat `list<int>` |
| `idct.fab` | jidctint.c islow, `int` math, `saturating<u8>` stores |
| `color.fab` | jdcolor.c tables and the green offset |
| `jpeg.fab` | markers, scan/MCU/block decode, upsample + colour, PNM header |
| `main.fab` | `faber run workloads/video-decode -- IN.jpg OUT.pnm` |

It mirrors the integer pipeline above operation for operation. The normal host entry point
still dequantizes each block and IDCTs it into the component plane as it is decoded;
`jpeg.decode_core(..., true, ..., ...)` is an opt-in coefficient hand-off that instead
keeps dequantized blocks in natural-order, block-major lists and returns frame/component
metadata for the device consumer. `device/` contains the column and row IDCT port,
the upsample/colour-conversion kernels and the integrated driver; the full pipeline is
accepted over all 21 vectors on CPU and Metal (see the device step below).
Other host-side differences are that `elif` is spelled as separate `if`s and
malformed input panics. Faber facts it leans on: integer `/` and `⇒` floor, so the descales
and the `x * h / hmax` index maps are the literal formulas; math is exact until the store,
so `plane[i] ↤ v + 128` into a `list<saturating<u8>>` is the whole range limiter; `b8` has no
arithmetic, so the bit reader crosses `↦ u8 ↦ int` for every value it assembles.

```bash
# on the machine where faber is built (the studio): the whole matrix, byte for byte
python3 workloads/video-decode/compare.py --faber target/debug/faber
python3 workloads/video-decode/compare.py --faber target/debug/faber --targets runner,rust --variants package
python3 workloads/video-decode/compare.py --faber target/release/faber --bench --release --only 21_ --runs 3
faber run workloads/video-decode -- vectors/16_641x479_420_q75.jpg /tmp/out.pnm
```

### Results (2026-10-28, studio, debug `faber`; Rust performance rechecked 2026-11-01)

Every cell is byte-identical to the golden on every vector it ran; none produced a wrong
pixel. Matches out of 21 vectors (details and gap ids in GAPS.md):

| target | package | flat | embedded |
| --- | --- | --- | --- |
| runner | 21 | 21 | 21 |
| rust | 21 | 21 | 21 |
| go | build error | 21 | 21 |
| ts | no fs leaf | no fs leaf | 21 |
| python | no package build | no fs leaf | 21 |
| llvm-host | no fs leaf | no fs leaf | 21 |
| clif | clif subset | clif subset | 21 |
| wasm | build error | build error | builds, no host |

### Coefficient hand-off (2026-11-02)

The public `jpeg.decode_core(data, true, meta, coefs)` path decodes entropy and dequantizes
without running the host IDCT. `meta` contains image dimensions, component count, sampling,
colour mode, and each component's block grid; `coefs` contains every component's natural-
order 64-value blocks in block-major order. The ordinary host rendering path remains the
default. `probes/test-coefficient-handoff.sh` now runs this public path over all 21 committed
JPEG vectors and checks empty rendered output, metadata shape, component sampling maxima,
block-grid dimensions, and the total dequantized coefficient count.

The host regression matrix was re-run against the current source on 2026-11-24 with
`python3 workloads/video-decode/compare.py --faber target/debug/faber --targets runner,rust --variants package`:
runner matched 21/21 vectors (0 differences, 0 errors; 25 s), and Rust matched 21/21
(0 differences, 0 errors; 16 s; the local build needs `--features hir-rust` for the
`rust` target). The seven current host source modules are 1040 lines in total (`bits` 105,
`color` 47, `huffman` 72, `idct` 127, `jpeg` 583, `main` 37, `util` 69); the six host
module copies under `device/src/` are byte-identical to them (`device/sync-host.sh`
refreshes them, `device/run.sh` refuses stale copies).

### Decode time, 1920x1080 4:2:0 (`21_1920x1080_420_q75.jpg`), one thread

Best of 3, wall clock of the finished program with the build excluded; the Faber programs
embed the vector and print a checksum of the PNM bytes, which is checked against the
checksum of djpeg's output (`compare.py --bench`). Studio (Apple arm64), shared with other
sessions.

| decoder | time | notes |
| --- | --- | --- |
| djpeg (libjpeg-turbo 3.2.1, `-dct int -nosmooth`) | 0.005 s | C, one thread |
| Faber on rust, release `faber` | 0.091 s | no `Planes` workaround; byte-identical, best of 3 |
| Faber on llvm-host, debug profile | 1.551 s | `--release` programs die (G12), so not an optimised number |
| Faber on python | 5.834 s | |
| Faber on the runner, release `faber` | 17.946 s | MIR interpreter |

## Device step (JPEG IDCT port; integrated and accepted)

`device/src/idct_device.fab` consumes the current host decoder's coefficient hand-off:
concatenated components, row-major blocks within each component, 64 natural-order integers
per block. `idct_cols` takes `i32` coefficients and writes an `i64` workspace; `idct_rows`
consumes that workspace and writes block-major `i32` samples in 0..255. Both passes use the
host's integer islow butterfly and flooring descales, with one output cell per lane.

The earlier kernel clamped both coefficients and workspace to [-8192, 8191]. The port
widens the arithmetic and workspace instead. Its helper's explicit 2^40 input envelope is
large enough for every `i32` coefficient and every column result from such coefficients;
it does not alter pipeline values. Only the final byte-range limiter saturates samples,
matching the current host IDCT (including synthetic inputs outside valid JPEG ranges).
The tensor length must be a positive multiple of 64 and fit the device's lane-index range.

The focused probe copies the current host modules into a temporary IDCT-only package,
compares device output with the unchanged Faber host IDCT using same-type `i32` samples,
and independently compares both passes with the Python reference butterfly. For each
JPEG hand-off it also checks the coefficients against the Python entropy decoder and all
64 output samples per block against the unmodified `jpeg.idct_islow` range table, including
neutral edge-padding blocks. Two signed diagonal-AC regression blocks have workspace
outside the old 13-bit clamp and pixels that the clamp would change; an oracle-only test
confirms that the old clamped calculation disagrees with the reference on these blocks.
Other synthetic cases cover DC rounding, all 64 coefficient positions with both signs,
clipping and workspace beyond `i32`. Eight small JPEG hand-offs cover edge padding,
grayscale, sampling ratios, restart markers and noise. The probe does not run the colour
kernel or PNM driver. Run these proofs on a build machine:

```bash
FABER="$PWD/target/debug/faber" DEVICE=cpu python3 workloads/video-decode/probes/test_device_idct.py
FABER="$PWD/target/debug/faber" DEVICE=metal python3 workloads/video-decode/probes/test_device_idct.py
```

**Validation status (2026-11-24, Studio Apple arm64):** the IDCT probe passed on both
devices — `DEVICE=cpu` and `DEVICE=metal`, 5 tests each — and
`device/test_pixel_conversion.py` passed on both devices (8 tests each). The complete
21-vector device pipeline was then run over every committed vector; see below.

`device/src/device.fab` still holds the earlier fused upsample/colour-conversion kernel;
its block-stride clamp is gone. The kernel now takes the component block stride the host
derives from the SOF unchanged: an `hmax=3` frame up to the advertised 8192 pixels wide
legitimately needs a stride of 1026 blocks, which the former `minimum(1024)` clamp
silently redirected to earlier blocks (first corrupted width: 8185). The remaining input
envelopes are identities for frames inside the 8192 limit; `device/test_pixel_conversion.py`
proves every width and height up to 8192 addresses inside the padded component blocks for
all sampling factors, that the whole three-component 8192x8192 address fits `i32`, and that
the block-major addressing selects exactly the samples `reference/jpeg.py`'s replication
upsampling takes from its row-major planes.
`device/src/main.fab` wires the whole driver: it decodes with the coefficient hand-off,
runs `idct_device` (columns, then rows), `device.color_convert` with the SOF-derived
block strides, and writes the PNM with `norma:fs`. The full-pipeline proof ran on
2026-11-24 and every vector matched its golden SHA-256 and size on both devices:

```bash
FABER=target/debug/faber DEVICE=cpu python3 workloads/video-decode/compare.py \
  --decoder 'bash workloads/video-decode/device/run.sh'   # 21/21, 0 failed (17 s)
FABER=target/debug/faber DEVICE=metal python3 workloads/video-decode/compare.py \
  --decoder 'bash workloads/video-decode/device/run.sh'   # 21/21, 0 failed (19 s)
```

## What the port found hard (measured)

1. **Bit reading on `b8`** was not hard: `(cur ⇒ cnt) ∧ 1` on a `b8`, then `↦ u8 ↦ int`
   once per bit, is exact on every target. The cost is the conversion chain, not the
   semantics.
2. **Huffman tables** are a flat `list<int>` (a list of records is wrong on llvm-host, G08);
   `receive_extend` is plain `int` arithmetic.
3. **Shifts on negative numbers** worked as predicted: `⇒` floors on `int` everywhere.
   One typing trap: `1 ⇐ t` is a `u64` (G06).
4. **Store clipping** is `list<saturating<u8>>` plus `↤`, correct on every target.
5. **What actually cost time** was backend coverage, not language semantics: Rust cannot
   index through `mut`/`ref` list parameters (G01); genus field projections now borrow list
   elements directly, verified without the `Planes` workaround at 0.091 s for 1080p;
   llvm-host has five defects (G08-G13); file I/O exists on the runner, rust and go only
   (G15); go, python, clif and wasm each have their own gaps (G14, G17, G18, G19).
