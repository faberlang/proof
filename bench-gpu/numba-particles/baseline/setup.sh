#!/bin/sh
set -eu
# Run from the repository root. Virtualenv and compiled artifacts stay in target/.
if [ ! -x target/numba-particles/venv/bin/python ]; then
    uv venv --python 3.12.8 target/numba-particles/venv
fi
target/numba-particles/venv/bin/python -c 'import platform; assert platform.python_version() == "3.12.8"'
uv pip sync --require-hashes --python target/numba-particles/venv/bin/python bench-gpu/numba-particles/baseline/requirements.lock
