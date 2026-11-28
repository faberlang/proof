#!/usr/bin/env python3
"""Capture interpreter, NumPy/Numba and native backend configuration."""

from __future__ import annotations

import argparse
import json
import os
import platform
from pathlib import Path

import llvmlite
import llvmlite.binding as llvm
import numba
import numpy as np


def environment() -> dict[str, object]:
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "numpy": np.__version__,
        "numpy_native_configuration": np.show_config(mode="dicts"),
        "numba": numba.__version__,
        "llvmlite": llvmlite.__version__,
        "llvm": ".".join(str(part) for part in llvm.llvm_version_info),
        "kernel": "serial @njit(cache=True), range loops, parallel=False, no BLAS",
        "numba_num_threads": numba.config.NUMBA_NUM_THREADS,
        "numba_threading_layer_setting": numba.config.THREADING_LAYER,
        "numba_cache_dir": os.environ.get("NUMBA_CACHE_DIR"),
        "environment_variables": {
            key: os.environ[key]
            for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")
            if key in os.environ
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    document = environment()
    encoded = json.dumps(document, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
