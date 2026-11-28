#!/bin/sh
set -eu
# Keep the virtualenv and uv cache under the ignored worktree target tree.
export UV_CACHE_DIR=target/nozzle-flow/uv-cache
mkdir -p "$UV_CACHE_DIR"
if [ ! -x target/nozzle-flow/venv/bin/python ]; then
    uv venv --python 3.12.8 target/nozzle-flow/venv
fi
target/nozzle-flow/venv/bin/python -c 'import platform; assert platform.python_version() == "3.12.8"'
uv pip sync --require-hashes --python target/nozzle-flow/venv/bin/python bench-gpu/numba-nozzle-flow/baseline/requirements.lock
