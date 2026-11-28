#!/usr/bin/env python3
"""Parallel Numba row dot baseline with exact signed int64 output."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="text fixture or binary input directory")
    parser.add_argument("environment_json", type=Path, help="destination for runtime and compile metadata")
    parser.add_argument("windows", type=int, help="number of warm timing windows (0..1000)")
    parser.add_argument("workers", type=int, help="Numba worker budget")
    args = parser.parse_args()
    if not 0 <= args.windows <= 1000:
        parser.error("windows must be between zero and 1000")
    if args.workers < 1:
        parser.error("workers must be at least one")
    return args


# Numba fixes its maximum pool size at import time. Set that ceiling from the
# explicit CLI budget, then apply the same budget with set_num_threads below.
if __name__ == "__main__":
    _ARGS = parse_args()
    os.environ["NUMBA_NUM_THREADS"] = str(_ARGS.workers)
else:
    _ARGS = None

import llvmlite
import numba
import numpy as np
from numba import njit, prange

from priority import configure_main_thread_utility, observe_numba_workers


@njit(parallel=True, fastmath=False, cache=False)
def dot_rows(a, b):
    out = np.empty(a.shape[0], dtype=np.int64)
    for row in prange(a.shape[0]):
        total = np.int64(0)
        for col in range(a.shape[1]):
            total += np.int64(a[row, col]) * np.int64(b[col])
        out[row] = total
    return out


def load_text_inputs(path):
    raw = np.loadtxt(path, dtype=np.int32, ndmin=1)
    if raw.size < 2:
        raise ValueError("fixture is missing batch and length")
    batch, length = map(int, raw[:2])
    if batch < 1 or length < 1 or raw.size != 2 + length * (batch + 1):
        raise ValueError("fixture shape mismatch")
    b = np.ascontiguousarray(raw[2:2 + length])
    a = np.ascontiguousarray(raw[2 + length:].reshape(batch, length))
    return a, b


def load_binary_inputs(directory):
    shape_lines = (directory / "shape.txt").read_text(encoding="utf-8").splitlines()
    if len(shape_lines) != 2:
        raise ValueError("shape.txt must contain batch and length on separate lines")
    try:
        batch, length = map(int, shape_lines)
    except ValueError as error:
        raise ValueError("shape.txt must contain integer batch and length") from error
    if batch < 1 or length < 1:
        raise ValueError("binary fixture shape must be positive")

    b_little_endian = np.fromfile(directory / "b.i32", dtype=np.dtype("<i4"))
    a_little_endian = np.fromfile(directory / "a.i32", dtype=np.dtype("<i4"))
    if b_little_endian.size != length or a_little_endian.size != batch * length:
        raise ValueError("binary fixture shape mismatch")
    b = np.ascontiguousarray(b_little_endian.astype(np.int32, copy=False))
    a = np.ascontiguousarray(
        a_little_endian.astype(np.int32, copy=False).reshape(batch, length)
    )
    return a, b


def load_inputs(path):
    path = Path(path)
    if path.is_dir():
        return load_binary_inputs(path)
    return load_text_inputs(path)


def write_vector(values):
    for value in values:
        print(int(value))


def main(args=None):
    if args is None:
        args = parse_args()
    if args.workers > numba.config.NUMBA_NUM_THREADS:
        raise ValueError(
            f"requested {args.workers} workers, but Numba configured only "
            f"{numba.config.NUMBA_NUM_THREADS}"
        )

    main_qos = configure_main_thread_utility()
    a, b = load_inputs(args.input)
    numba.set_num_threads(args.workers)

    started = time.perf_counter()
    dot_rows.compile((numba.typeof(a), numba.typeof(b)))
    compile_seconds = time.perf_counter() - started

    worker_qos = observe_numba_workers(args.workers, a.shape[0])
    started_ns = time.perf_counter_ns()
    result = dot_rows(a, b)
    warmup_nanoseconds = time.perf_counter_ns() - started_ns
    actual_workers = numba.get_num_threads()
    threading_layer = numba.threading_layer()
    if actual_workers != args.workers:
        raise RuntimeError(
            f"requested {args.workers} workers but Numba used {actual_workers}"
        )
    if result.dtype != np.dtype(np.int64) or result.shape != (a.shape[0],):
        raise RuntimeError("parallel dot returned an unexpected output shape or dtype")

    qos_supported = main_qos["supported"] and worker_qos["supported"]
    qos_matched = qos_supported and worker_qos.get("matched") is True
    qos = {
        "requested_class": "utility",
        "qos_class_value": 0x11,
        "relative_priority": 0,
        "status": "matched" if qos_matched else "unsupported" if not qos_supported else "unmatched",
        "matched": qos_matched,
        "main_thread": main_qos,
        "worker_observation": worker_qos,
    }

    write_vector(result)
    for _ in range(args.windows):
        started_ns = time.perf_counter_ns()
        output = dot_rows(a, b)
        elapsed_nanoseconds = time.perf_counter_ns() - started_ns
        print(f"SAMPLE,{elapsed_nanoseconds}")
        write_vector(output)
        del output

    environment = {
        "python": sys.version,
        "numpy": np.__version__,
        "numba": numba.__version__,
        "llvmlite": llvmlite.__version__,
        "compile_seconds": compile_seconds,
        "warmup_nanoseconds": warmup_nanoseconds,
        "signature": str(dot_rows.signatures),
        "parallel": True,
        "fastmath": False,
        "workers_requested": args.workers,
        "numba_threads_configured": numba.config.NUMBA_NUM_THREADS,
        "numba_threads_after_warmup": actual_workers,
        "threading_layer_after_warmup": threading_layer,
        "input_format": "binary-directory" if Path(args.input).is_dir() else "text-file",
        "input_dtype": str(a.dtype),
        "input_contiguous": bool(a.flags.c_contiguous and b.flags.c_contiguous),
        "input_shape": {"batch": int(a.shape[0]), "length": int(a.shape[1])},
        "output_dtype": str(result.dtype),
        "qos_matching": qos,
        "numpy_config": str(np.show_config(mode="dicts")),
        "thread_environment": {
            name: os.environ.get(name)
            for name in (
                "NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            )
        },
    }
    args.environment_json.write_text(json.dumps(environment, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(_ARGS))
