#!/usr/bin/env bash
# Regenerate the MPEG-1 seed clips.
#   make_vectors.sh <outdir>
# Needs ffmpeg and ffprobe on PATH for the two prediction-chain clips; the
# DC-only intra seed is written deterministically by make_dconly_intra.py and
# needs no encoder. The committed .m1v files are the vectors; this script
# records how they were made and fails if the picture types no longer come
# out as expected. A different ffmpeg build may produce different bytes for
# the encoded clips, so re-run golden/mpeg1/make_golden.sh after regenerating.
# No copyrighted content: every source is an ffmpeg lavfi generator (mandelbrot).
set -euo pipefail
export LC_ALL=C
here="$(cd "$(dirname "$0")" && pwd)"
out="${1:?usage: make_vectors.sh <outdir>}"
mkdir -p "$out"

sha256() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    sha256sum "$1" | awk '{print $1}'
  fi
}

# clip NAME SOURCE FRAMES GOP BF EXPECTED_PICTURE_TYPES
# The source is a lavfi generator. The output is an MPEG-1 elementary stream
# (no system layer), yuv420p, at qscale 2.
clip() {
  local name="$1" source="$2" frames="$3" gop="$4" bf="$5" expected="$6"
  ffmpeg -hide_banner -nostdin -v error -y -f lavfi -i "$source" \
    -frames:v "$frames" -an -c:v mpeg1video -pix_fmt yuv420p \
    -g "$gop" -bf "$bf" -q:v 2 -flags +bitexact -fflags +bitexact \
    -f mpeg1video "$out/$name.m1v"
  check_picture_types "$out/$name.m1v" "$expected"
}

check_picture_types() {
  local clip="$1" expected="$2" actual
  actual="$(ffprobe -v error -select_streams v:0 -show_entries frame=pict_type \
    -of default=nw=1:nk=1 "$clip" |
    awk 'NF {printf "%s%s", sep, $0; sep=","} END {print ""}')"
  if [ "$actual" != "$expected" ]; then
    printf 'make_vectors.sh: %s picture types are %s, expected %s\n' \
      "$(basename "$clip")" "$actual" "$expected" >&2
    exit 1
  fi
}

# The DC-only intra seed: deterministic bytes from the Python writer. An
# ffmpeg encode at any useful quality carries AC coefficients, which the
# DC-only acceptance scope refuses, so this clip is written, not encoded.
python3 "$here/make_dconly_intra.py" "$out/01_intra_44x36_q2.m1v"
check_picture_types "$out/01_intra_44x36_q2.m1v" 'I,I,I'

# A P-only prediction chain and a stream with B pictures, from lavfi sources.
clip 02_p_64x48_q2 'mandelbrot=size=64x48:rate=25' 6 12 0 'I,P,P,P,P,P'
clip 03_ipb_64x48_q2 'mandelbrot=size=64x48:rate=25' 8 12 2 'I,B,B,P,B,B,P,P'

{
  printf '# Captured from the ffmpeg that made the MPEG-1 clips and goldens.\n'
  printf '# command: ffmpeg -version\n'
  ffmpeg -version 2>&1
  printf '\n# command: ffmpeg -hide_banner -buildconf\n'
  ffmpeg -hide_banner -buildconf 2>&1
} > "$out/ffmpeg-version.txt"

{
  printf '# %s\n' "$(ffmpeg -version 2>&1 | sed -n '1p')"
  printf '# columns: sha256  bytes  clip\n'
  for f in "$out"/*.m1v; do
    printf '%s  %s  %s\n' "$(sha256 "$f")" "$(wc -c < "$f" | tr -d ' ')" "$(basename "$f")"
  done
} > "$out/checksums.txt"
