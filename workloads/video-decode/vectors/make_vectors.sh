#!/usr/bin/env bash
# Regenerate the baseline-JPEG test vectors from synthetic ffmpeg sources.
#   make_vectors.sh <outdir>
# Needs ffmpeg and libjpeg-turbo (cjpeg) on PATH. The committed .jpg files are the
# vectors; this script records how they were made. A different ffmpeg or cjpeg build
# may produce different bytes, so re-run golden/make_golden.sh after regenerating.
# No copyrighted content: every source is an ffmpeg lavfi generator (testsrc2,
# smptebars, mandelbrot, seeded noise).
set -eu
out="${1:?usage: make_vectors.sh <outdir>}"
mkdir -p "$out"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

# vec NAME SOURCE W H -- CJPEG_ARGS...
# SOURCE is a lavfi generator; it is rendered at least 64x64 (sides rounded up to 16) and cropped to W x H.
vec() {
  local name="$1" src="$2" w="$3" h="$4"
  shift 5
  local gw=$(( w < 64 ? 64 : (w + 15) / 16 * 16 )) gh=$(( h < 64 ? 64 : (h + 15) / 16 * 16 ))
  local filt
  case "$src" in
    noise) filt="color=c=gray:size=${gw}x${gh}:rate=1,noise=alls=100:allf=u:all_seed=7" ;;
    *)     filt="${src}=size=${gw}x${gh}:rate=1" ;;
  esac
  ffmpeg -v error -y -f lavfi -i "$filt" -vf "format=rgb24,crop=${w}:${h}:0:0" \
    -frames:v 1 -f image2 -c:v ppm "$tmp/$name.ppm"
  cjpeg -baseline -dct int "$@" -outfile "$out/$name.jpg" "$tmp/$name.ppm"
}

vec 01_1x1_444_q75            testsrc2   1    1   -- -quality 75 -sample 1x1
vec 02_16x16_444_q75          testsrc2   16   16  -- -quality 75 -sample 1x1
vec 03_16x16_420_q75          smptebars  16   16  -- -quality 75 -sample 2x2
vec 04_33x17_444_q50          testsrc2   33   17  -- -quality 50 -sample 1x1
vec 05_33x17_422_q75          testsrc2   33   17  -- -quality 75 -sample 2x1
vec 06_33x17_420_q95          testsrc2   33   17  -- -quality 95 -sample 2x2
vec 07_33x17_gray_q75         testsrc2   33   17  -- -quality 75 -grayscale
vec 08_1x33_420_q75           testsrc2   1    33  -- -quality 75 -sample 2x2
vec 09_33x1_422_q75           smptebars  33   1   -- -quality 75 -sample 2x1
vec 10_64x64_420_q75_rst1b    testsrc2   64   64  -- -quality 75 -sample 2x2 -restart 1B
vec 11_65x49_422_q75_rst2     testsrc2   65   49  -- -quality 75 -sample 2x1 -restart 2
vec 12_100x75_440_q75         mandelbrot 100  75  -- -quality 75 -sample 1x2
vec 13_100x60_411_q75         testsrc2   100  60  -- -quality 75 -sample 4x1
vec 14_129x97_444_q95_noise   noise      129  97  -- -quality 95 -sample 1x1
vec 15_64x64_444_q100_noise   noise      64   64  -- -quality 100 -sample 1x1
vec 16_641x479_420_q75        mandelbrot 641  479 -- -quality 75 -sample 2x2
vec 17_641x479_422_q50        smptebars  641  479 -- -quality 50 -sample 2x1
vec 18_641x479_gray_q95       testsrc2   641  479 -- -quality 95 -grayscale
vec 19_641x479_444_q75_rst20b testsrc2   641  479 -- -quality 75 -sample 1x1 -restart 20B
vec 20_640x480_420_q75_opt    testsrc2   640  480 -- -quality 75 -sample 2x2 -optimize
vec 21_1920x1080_420_q75      testsrc2   1920 1080 -- -quality 75 -sample 2x2
