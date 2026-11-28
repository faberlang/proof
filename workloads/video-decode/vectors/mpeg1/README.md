# MPEG-1 seed clips

Three small MPEG-1 elementary streams (`.m1v`, no system layer) for the step-3
decoder work: a DC-only intra-only clip, an I/P prediction chain, and an I/P/B
stream. They are the committed vectors; `make_vectors.sh` is provenance. The
DC-only clip is written deterministically by a Python script, so its bytes do
not depend on any tool version; the two encoded clips are not a promise that
another ffmpeg build produces the same bytes.

## Provenance

`01_intra_44x36_q2.m1v` is the DC-only intra seed: three 44x36 I pictures in
which every macroblock is intra and every block carries one DC coefficient and
EOB, written by [`make_dconly_intra.py`](make_dconly_intra.py):

```bash
python3 workloads/video-decode/vectors/mpeg1/make_dconly_intra.py \
  workloads/video-decode/vectors/mpeg1/01_intra_44x36_q2.m1v
```

The output is byte-deterministic (the script asserts its own invariants: values
in range, no start-code emulation). An ffmpeg encode at any useful quality
carries AC coefficients, which the DC-only acceptance scope refuses, so the
seed is written rather than encoded; an earlier mandelbrot-encoded intra clip
was replaced for exactly that reason (its AC payload is follow-up work). The
quantiser_scale_code is 2 in every slice, which is the `q2` in the name.

The other two clips were made on the studio on 2026-10-30 with Homebrew
ffmpeg 9.0.2 (build 9.0.2_1, Apple arm64; full `ffmpeg -version` and
`-buildconf` output is in [`ffmpeg-version.txt`](ffmpeg-version.txt)). Each is
a `mandelbrot` lavfi source at 25 fps, encoded at qscale 2 with
`-flags +bitexact -fflags +bitexact`, no audio, no system layer. The exact
encode commands, run from the repository root:

```bash
ffmpeg -hide_banner -nostdin -v error -y -f lavfi -i 'mandelbrot=size=64x48:rate=25' \
  -frames:v 6 -an -c:v mpeg1video -pix_fmt yuv420p -g 12 -bf 0 -q:v 2 \
  -flags +bitexact -fflags +bitexact -f mpeg1video \
  workloads/video-decode/vectors/mpeg1/02_p_64x48_q2.m1v

ffmpeg -hide_banner -nostdin -v error -y -f lavfi -i 'mandelbrot=size=64x48:rate=25' \
  -frames:v 8 -an -c:v mpeg1video -pix_fmt yuv420p -g 12 -bf 2 -q:v 2 \
  -flags +bitexact -fflags +bitexact -f mpeg1video \
  workloads/video-decode/vectors/mpeg1/03_ipb_64x48_q2.m1v
```

`make_vectors.sh` runs the writer and those commands, reads the picture types
back with `ffprobe`, and fails if they are not the expected sequence. The GOP
and B-frame flags are therefore checked, not assumed. It also writes
`checksums.txt` and `ffmpeg-version.txt`.

## Clips

Decoded metadata comes from `ffprobe -count_frames`; picture types come from
`ffprobe -show_entries frame=pict_type`. Input hashes and sizes are also in
[`checksums.txt`](checksums.txt).

| clip | dimensions | pixel format | frames | picture types | bytes | SHA-256 |
| --- | --- | --- | --- | --- | --- | --- |
| `01_intra_44x36_q2.m1v` | 44x36 | yuv420p | 3 | I I I | 383 | `8cfb6929d00198d1588d617e7215f74902b6d04b14d7b83912a4c36928622c5c` |
| `02_p_64x48_q2.m1v` | 64x48 | yuv420p | 6 | I P P P P P | 2851 | `81cc13f75f5b702de12b0951405f5b2d6c356652115e230b10e251fc927bf8cd` |
| `03_ipb_64x48_q2.m1v` | 64x48 | yuv420p | 8 | I B B P B B P P | 4389 | `5e1a217737c422b8a515489fa93d104509fec55cc769417adcfa8cf4e9451a56` |

The 44x36 clip is deliberately not a multiple of 16 in either dimension.

## Oracle

The committed goldens under `golden/mpeg1/` are FFmpeg `framemd5` output for the
explicitly pinned C integer IDCT, with `yuv420p` output:

```bash
ffmpeg -hide_banner -nostdin -v error -flags +bitexact -idct simple \
  -i CLIP -pix_fmt yuv420p -f framemd5 -
```

`golden/mpeg1/make_golden.sh` writes the `<clip>.framemd5` files and
`metadata.txt` with this command. `golden/mpeg1/check_golden.sh` checks each
clip against `checksums.txt`, decodes it twice, requires the two runs to be
byte-identical, and compares them with the committed golden.

The DC-only seed's committed golden was written without ffmpeg: a DC-only
block with DC coefficient `8*dc` reconstructs to exactly the constant sample
`dc` under the pinned simple IDCT (the fixed-point column pass rounds
`(64*dc + 32) * 16383 >> 20` down to `dc`), so the framemd5 rows are exact by
construction. `check_golden.sh` verifies them against the pinned ffmpeg on any
host that has it; the two encoded clips' goldens are ffmpeg runs from the
studio.

The explicit `-idct simple` matters: `-idct int` changes the frame data of every
clip. (`-idct auto` happens to resolve to simple on these three streams, but the
oracle does not rely on that.) The main README's fallback (reference output checked
against ffmpeg with an IEEE 1180 bound) was not needed because the simple IDCT
is available and locally repeatable.

Local repeatability (2026-10-30): three decodes per clip were byte-identical,
and the committed `framemd5` files are one of those runs. Cross-build
determinism is unresolved: only the Homebrew 9.0.2_1 build is installed on this
studio, so a second ffmpeg build has not been compared.

## Regenerate

```bash
workloads/video-decode/vectors/mpeg1/make_vectors.sh workloads/video-decode/vectors/mpeg1
workloads/video-decode/golden/mpeg1/make_golden.sh
workloads/video-decode/golden/mpeg1/check_golden.sh
```
