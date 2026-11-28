#!/bin/bash
# Build the Faber binaries on the studio (run from the radix root, with target/release/faber built).
#   workloads/bio-md/build.sh <out-dir>
# An explicit -o publishes the completed package binary to OUT; the studio-exec rsync
# removes package-local target artifacts on the next call, so the binary is copied out here.
set -e
OUT=${1:?out dir}
F=$PWD/target/release/faber
mkdir -p "$OUT"
rm -rf workloads/bio-md/target
$F build -t rust --release -o "$OUT" workloads/bio-md/src/host.fab 2>&1 | grep -E "^error|Finished"
mv "$OUT/bio-md" "$OUT/host-rust"
ls -la "$OUT/host-rust"
