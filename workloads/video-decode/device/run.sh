#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/.." && pwd)"
for module in util bits huffman idct color jpeg; do
    if ! cmp -s "$root/src/$module.fab" "$here/src/$module.fab"; then
        echo "device host-module copy is stale: $module.fab (run device/sync-host.sh)" >&2
        exit 1
    fi
done
faber_bin="${FABER:-faber}"
device="${DEVICE:-cpu}"
if [[ $# -ne 1 ]]; then
    echo "usage: run.sh IMAGE.jpg" >&2
    exit 2
fi
tmp="$(mktemp "${TMPDIR:-/tmp}/jpeg-device.XXXXXX")"
trap 'rm -f "$tmp"' EXIT
"$faber_bin" run --device "$device" "$here" -- "$1" "$tmp" >/dev/null
cat "$tmp"
