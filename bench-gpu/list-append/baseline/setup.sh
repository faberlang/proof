#!/bin/sh
set -eu
rustc --edition=2021 -C opt-level=3 -C debuginfo=0 baseline/worker.rs -o "${1:?output executable path required}"
