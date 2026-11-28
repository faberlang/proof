#!/bin/sh
set -eu
mkdir -p target/performance/numba-integer-dot
if [ ! -x target/performance/numba-integer-dot/venv/bin/python ]; then
    uv venv --python 3.12.12 target/performance/numba-integer-dot/venv
fi
uv pip sync --require-hashes --python target/performance/numba-integer-dot/venv/bin/python bench-gpu/numba-integer-dot/baseline/requirements.lock
