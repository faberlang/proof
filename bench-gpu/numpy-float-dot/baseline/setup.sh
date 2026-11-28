#!/bin/sh
set -eu
# Run from the checkout root. All generated environment state stays in target/.
if [ ! -x target/float-dot/venv/bin/python ]; then
    uv venv --python 3.12.8 target/float-dot/venv
fi
target/float-dot/venv/bin/python -c 'import platform; assert platform.python_version() == "3.12.8"'
uv pip sync --require-hashes --python target/float-dot/venv/bin/python bench-gpu/numpy-float-dot/baseline/requirements.lock
