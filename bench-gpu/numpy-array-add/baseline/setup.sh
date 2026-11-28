#!/bin/sh
set -eu
# Run from the checkout root. All generated environment state stays in target/.
if [ ! -x target/array-add/venv/bin/python ]; then
    uv venv --python 3.12.8 target/array-add/venv
fi
target/array-add/venv/bin/python -c 'import platform; assert platform.python_version() == "3.12.8"'
uv pip sync --require-hashes --python target/array-add/venv/bin/python bench-gpu/numpy-array-add/baseline/requirements.lock
