#!/bin/sh
set -eu
if [ ! -x target/scipy-fft/venv/bin/python ]; then
    uv venv --python 3.12.15 target/scipy-fft/venv
fi
uv pip sync --require-hashes --python target/scipy-fft/venv/bin/python bench-gpu/scipy-fft/baseline/requirements.lock
