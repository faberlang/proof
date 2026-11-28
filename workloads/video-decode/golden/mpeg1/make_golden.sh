#!/usr/bin/env bash
# Regenerate the MPEG-1 framemd5 goldens and decode metadata.
#   golden/mpeg1/make_golden.sh
# The decoder is pinned to FFmpeg's C integer simple IDCT (-idct simple) with
# bitexact flags and explicit yuv420p output. Needs ffmpeg and ffprobe on PATH.
set -euo pipefail
export LC_ALL=C
here="$(cd "$(dirname "$0")" && pwd)"
vec="$here/../../vectors/mpeg1"

decode() {
  ffmpeg -hide_banner -nostdin -v error -flags +bitexact -idct simple \
    -i "$1" -pix_fmt yuv420p -f framemd5 -
}

{
  printf '# MPEG-1 seed-clip oracle metadata\n'
  printf '# %s\n' "$(ffmpeg -version 2>&1 | sed -n '1p')"
  printf '# decode: ffmpeg -hide_banner -nostdin -v error -flags +bitexact -idct simple -i CLIP -pix_fmt yuv420p -f framemd5 -\n'
  printf '# columns: clip width height pix_fmt frames picture_types\n'
  for clip in "$vec"/*.m1v; do
    name="$(basename "$clip" .m1v)"
    decode "$clip" > "$here/$name.framemd5"
    meta="$(ffprobe -v error -select_streams v:0 -count_frames \
      -show_entries stream=width,height,pix_fmt,nb_read_frames -of csv=p=0 "$clip")"
    IFS=, read -r width height pix_fmt frames _ <<< "$meta"
    types="$(ffprobe -v error -select_streams v:0 -show_entries frame=pict_type \
      -of default=nw=1:nk=1 "$clip" |
      awk 'NF {printf "%s%s", sep, $0; sep=","} END {print ""}')"
    printf '%s %s %s %s %s %s\n' "$name.m1v" "$width" "$height" "$pix_fmt" "$frames" "$types"
  done
} > "$here/metadata.txt"
