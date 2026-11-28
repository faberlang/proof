#!/bin/sh
set -eu
if [ ! -x target/batched-bisection/venv/bin/python ]; then
    uv venv --python 3.12.8 target/batched-bisection/venv
fi
target/batched-bisection/venv/bin/python -c 'import platform; assert platform.python_version() == "3.12.8"'
uv pip sync --require-hashes --python target/batched-bisection/venv/bin/python bench-gpu/numba-batched-bisection/baseline/requirements.lock
