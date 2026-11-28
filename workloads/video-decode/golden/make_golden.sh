#!/usr/bin/env bash
# Regenerate golden/checksums.txt: SHA-256 of the file djpeg writes for each vector.
#   golden/make_golden.sh            (run from anywhere; needs djpeg from libjpeg-turbo)
# djpeg -dct int           libjpeg's integer "islow" IDCT (jidctint.c)
# djpeg -nosmooth          no fancy upsampling: plain sample replication
# -ppm / -pnm              P6 for colour, P5 for grayscale
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
vec="$here/../vectors"
out="$here/checksums.txt"
{
  echo "# $(djpeg -version 2>&1 | head -1)"
  echo "# djpeg -dct int -nosmooth -pnm   (sha256 of the whole PNM file, header included)"
  echo "# columns: sha256  bytes  vector"
  for f in "$vec"/*.jpg; do
    n="$(basename "$f")"
    djpeg -dct int -nosmooth -pnm "$f" > /tmp/vd-golden.$$.pnm
    printf '%s  %s  %s\n' "$(shasum -a 256 /tmp/vd-golden.$$.pnm | cut -d' ' -f1)" "$(wc -c < /tmp/vd-golden.$$.pnm | tr -d ' ')" "$n"
  done
} > "$out"
rm -f /tmp/vd-golden.$$.pnm
