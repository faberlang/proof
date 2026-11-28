#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../../../.." && pwd)
VENV="$ROOT/target/numba-grayscott2d/venv"
CACHE="$ROOT/target/numba-grayscott2d/numba-cache"
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$ROOT/target/numba-grayscott2d" "$CACHE"
if [ ! -x "$VENV/bin/python" ]; then
    uv venv --python 3.12.8 "$VENV"
fi
"$VENV/bin/python" -c 'import platform; assert platform.python_version() == "3.12.8", platform.python_version()'
uv pip sync --require-hashes --python "$VENV/bin/python" "$ROOT/bench-gpu/numba-grayscott2d/baseline/requirements.lock"
NUMBA_CACHE_DIR="$CACHE" "$VENV/bin/python" "$ROOT/bench-gpu/numba-grayscott2d/baseline/worker.py" --warm-cache
NUMBA_CACHE_DIR="$CACHE" "$VENV/bin/python" "$ROOT/bench-gpu/numba-grayscott2d/baseline/environment.py" --output "$ROOT/target/numba-grayscott2d/environment.json"
for size in smoke medium large; do
    python3 "$ROOT/bench-gpu/numba-grayscott2d/checker.py" prime \
        "$ROOT/bench-gpu/numba-grayscott2d/inputs/$size.txt"
done
