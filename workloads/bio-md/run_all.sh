#!/bin/bash
# Full benchmark on the studio. From the radix root, after `cargo build --release -p faber`:
#   <studio-exec> <worktree> -- workloads/bio-md/run_all.sh <data-dir> <build-dir> <reps>
# Writes <data-dir>/out/*.npz, <data-dir>/bench.log (RESULT/SETUP/STATUS lines), <data-dir>/check.json.
set -u
DATA=${1:?data dir}; BUILD=${2:?build dir}; REPS=${3:-5}
P=$HOME/venvs/bio-bench/bin/python
F=$PWD/target/release/faber
OUT=$DATA/out
mkdir -p "$OUT"
cd workloads/bio-md
LOG=$DATA/bench.log
{
  echo "HOST $(hostname) cores=$(sysctl -n hw.ncpu) mem=$(sysctl -n hw.memsize)"
  echo "DATE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "LOAD_BEFORE $(uptime)"
  $P bench.py py --data "$DATA" --out "$OUT" --reps "$REPS"
  echo "LOAD_AFTER_PY $(uptime)"
  $P bench.py faber --data "$DATA" --out "$OUT" --variant rust --reps "$REPS" \
     --argv "[\"$BUILD/host-rust\",\"{DATA}\",\"{REPS}\"]"
  $P bench.py faber --data "$DATA" --out "$OUT" --variant metal --reps "$REPS" \
     --argv "[\"$F\",\"run\",\"--device\",\"metal\",\"../../workloads/bio-md/src/device.fab\",\"--\",\"{DATA}\",\"{REPS}\"]"
  echo "LOAD_AFTER_FABER $(uptime)"
  $P check.py --data "$DATA" --out "$OUT" --json "$DATA/check.json"
} 2>&1 | tee "$LOG"
