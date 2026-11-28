#!/bin/sh
set -eu
# Run from the checkout root. All generated environment state stays in target/.
if [ ! -x target/heat2d/venv/bin/python ]; then
    uv venv --python 3.12.8 target/heat2d/venv
fi
target/heat2d/venv/bin/python -c 'import platform; assert platform.python_version() == "3.12.8"'
uv pip sync --require-hashes --python target/heat2d/venv/bin/python bench-gpu/numba-heat2d/baseline/requirements.lock
