#!/bin/bash
# Build the Faber benchmark binaries (run on the studio; time only the runs, not this).
#   build.sh <faber> <outdir>
# rust: bench_a, bench_b, bench_bs  (faber build --target rust --release, then cargo's binary is copied)
# clif: clif_{a,b,bs}{1,4}  (single-file entries from make_clif.py)
set -eu
F=$1; OUT=$2; HERE=$(cd "$(dirname "$0")" && pwd); mkdir -p "$OUT"
python3 "$HERE/make_clif.py"
cd "$HERE/src"
for w in a b bs; do
  "$F" build bench_$w.fab --target rust --release -o "$OUT/rust-$w-src" >/dev/null 2>&1 || { echo "rust build failed: bench_$w"; exit 1; }
  cp "$HERE/target/release/bio-align" "$OUT/rust_$w"
done
cd "$HERE/clif"
for n in a1 a4 b1 b4 bs1 bs4; do
  "$F" build clif_$n.fab --target clif --release -o "$OUT/clif-$n-src" >/dev/null 2>&1 || { echo "clif build failed: $n"; exit 1; }
  cp "$OUT/clif-$n-src/clif_$n" "$OUT/clif_$n"
done
ls -la "$OUT"
