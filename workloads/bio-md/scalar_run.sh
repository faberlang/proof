#!/bin/bash
# The scalar-only comparison of the Rust and clif targets (see mk_scalar.py), on the studio.
#   workloads/bio-md/scalar_run.sh <work-dir> <reps> [frames atoms contact]
set -eu
W=${1:?work dir}; REPS=${2:-3}; FR=${3:-100}; AT=${4:-5000}; CO=${5:-500}
F=$PWD/target/release/faber
PY=$HOME/venvs/bio-bench/bin/python
rm -rf "$W"; mkdir -p "$W"
$PY workloads/bio-md/mk_scalar.py --frames "$FR" --atoms "$AT" --contact "$CO" > "$W/scalar.fab"
cd "$W"
$F build -t rust --release scalar.fab -o rust 2>&1 | grep -E "^error|Finished" || true
$F build -t clif scalar.fab -o clif 2>&1 | grep -E "^error" || true
ls -la clif/scalar rust/target/release/scalar 2>&1 | head
for v in rust clif; do
  bin=clif/scalar; [ $v = rust ] && bin=rust/target/release/scalar
  for r in $(seq 1 "$REPS"); do
    s=$($PY -c 'import time;print(time.perf_counter())')
    out=$($bin | tr '\n' ' ')
    e=$($PY -c 'import time;print(time.perf_counter())')
    echo "SCALAR variant=$v rep=$r seconds=$($PY -c "print(round($e-$s,4))") out=$out"
  done
done
