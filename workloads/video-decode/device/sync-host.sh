#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/.." && pwd)"
for module in util bits huffman idct color jpeg; do
    cp "$root/src/$module.fab" "$here/src/$module.fab"
done
