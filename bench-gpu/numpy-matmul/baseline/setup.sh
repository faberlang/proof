#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../../../.." && pwd)
UV_PROJECT_ENVIRONMENT="$ROOT/target/performance/numpy-matmul/venv" uv sync --locked --project "$ROOT/bench-gpu/numpy-matmul/baseline" --python 3.12.12
