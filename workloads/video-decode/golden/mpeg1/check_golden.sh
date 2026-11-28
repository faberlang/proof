#!/usr/bin/env bash
# Verify the committed MPEG-1 seed clips and framemd5 goldens.
#   golden/mpeg1/check_golden.sh
# Checks each clip against vectors/mpeg1/checksums.txt, verifies the pinned
# ffmpeg identity, decodes it twice, and compares frame records and provenance
# separately with the committed framemd5 golden. Needs ffmpeg and shasum or
# sha256sum on PATH.
set -euo pipefail
export LC_ALL=C
here="$(cd "$(dirname "$0")" && pwd)"
vec="$here/../../vectors/mpeg1"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

sha256() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    sha256sum "$1" | awk '{print $1}'
  fi
}

decode() {
  ffmpeg -hide_banner -nostdin -v error -flags +bitexact -idct simple \
    -i "$1" -pix_fmt yuv420p -f framemd5 -
}

compare_framemd5() {
  local left="$1" right="$2" label="$3" kind mismatch=0
  for kind in records provenance headers; do
    case "$kind" in
      records)
        awk '!/^#/ { print }' "$left" > "$tmp/$label.left"
        awk '!/^#/ { print }' "$right" > "$tmp/$label.right"
        ;;
      provenance)
        awk '/^#software:/ { print }' "$left" > "$tmp/$label.left"
        awk '/^#software:/ { print }' "$right" > "$tmp/$label.right"
        ;;
      headers)
        awk '/^#/ && !/^#software:/ { print }' "$left" > "$tmp/$label.left"
        awk '/^#/ && !/^#software:/ { print }' "$right" > "$tmp/$label.right"
        ;;
    esac
    if ! cmp -s "$tmp/$label.left" "$tmp/$label.right"; then
      printf '%s: %s differ\n' "$label" "$kind" >&2
      diff -u "$tmp/$label.right" "$tmp/$label.left" >&2 || true
      mismatch=1
    fi
  done
  return "$mismatch"
}

if ! command -v ffmpeg >/dev/null 2>&1; then
  printf 'ffmpeg is required to check the MPEG-1 goldens\n' >&2
  exit 1
fi
expected_version="$(awk '/^# ffmpeg version / { sub(/^# /, ""); print; exit }' "$here/metadata.txt")"
if [ -z "$expected_version" ]; then
  printf 'missing ffmpeg version identity in metadata.txt\n' >&2
  exit 1
fi
if ! actual_version="$(ffmpeg -version 2>&1 | sed -n '1p')"; then
  printf 'could not probe ffmpeg version\n' >&2
  exit 1
fi
if [ "$actual_version" != "$expected_version" ]; then
  printf 'ffmpeg identity mismatch (got: %s; want: %s)\n' \
    "$actual_version" "$expected_version" >&2
  exit 1
fi

status=0
while IFS= read -r line; do
  case "$line" in ''|'#'*) continue ;; esac
  read -r want bytes name <<< "$line"
  got="$(sha256 "$vec/$name")"
  if [ "$got" != "$want" ]; then
    printf 'input hash mismatch: %s (got %s, want %s)\n' "$name" "$got" "$want" >&2
    status=1
  fi
done < "$vec/checksums.txt"

for clip in "$vec"/*.m1v; do
  name="$(basename "$clip" .m1v)"
  golden="$here/$name.framemd5"
  if [ ! -f "$golden" ]; then
    printf 'missing golden: %s\n' "$name.framemd5" >&2
    status=1
    continue
  fi
  first="$tmp/$name.1"
  second="$tmp/$name.2"
  decode "$clip" > "$first"
  decode "$clip" > "$second"
  if ! compare_framemd5 "$first" "$second" "repeat-$name"; then
    status=1
  fi
  if ! compare_framemd5 "$first" "$golden" "golden-$name"; then
    status=1
  fi
  if [ "$status" -eq 0 ]; then
    printf 'ok %s: %s frames, repeated decode and golden match\n' \
      "$name" "$(grep -vc '^#' "$golden")"
  fi
done
exit "$status"
