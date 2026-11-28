"""Timed NumPy matmul worker with a line-oriented result protocol."""

import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

import numpy as np
from threadpoolctl import threadpool_info


SCENARIO_DIR = Path(__file__).resolve().parents[1]


THREAD_ENV_MARKERS = ("THREAD", "OPENBLAS", "BLAS", "MKL", "VECLIB", "ACCELERATE")
THREAD_COUNT_TIMEOUT_SECONDS = 2


sys.path.insert(0, str(SCENARIO_DIR))
from measure_support import make_inputs


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("m", type=int)
    parser.add_argument("k", type=int)
    parser.add_argument("n", type=int)
    parser.add_argument("repeats", type=int)
    parser.add_argument("windows", type=int)
    parser.add_argument("--metadata", type=Path)
    args = parser.parse_args(argv)

    for name in ("m", "k", "n"):
        value = getattr(args, name)
        if not 1 <= value <= 2048:
            parser.error(f"{name} must be between 1 and 2048")
    if not 1 <= args.repeats <= 10000:
        parser.error("repeats must be between 1 and 10000")
    if not 1 <= args.windows <= 20:
        parser.error("windows must be between 1 and 20")
    return args


def capture_numpy_config():
    output = io.StringIO()
    errors = io.StringIO()
    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
        np.show_config()
    return output.getvalue(), errors.getvalue()


def max_rss_metadata():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        unit = "bytes"
    elif sys.platform.startswith("linux"):
        unit = "KiB"
    else:
        unit = "platform-native-unknown"
    return {"value": value, "unit": unit}


def scheduling_nice_metadata(pid):
    result = {
        "method": "os.getpriority(os.PRIO_PROCESS, pid)",
        "value": None,
    }
    try:
        result["value"] = os.getpriority(os.PRIO_PROCESS, pid)
    except (AttributeError, OSError) as error:
        result["error"] = f"{type(error).__name__}: {error}"
    return result


def thread_count_metadata(pid):
    command = ["ps", "-M", "-p", str(pid)]
    result = {
        "method": "ps -M -p PID; count rows after the header",
        "command": command,
        "timeout_seconds": THREAD_COUNT_TIMEOUT_SECONDS,
        "count": None,
    }
    if platform.system() != "Darwin":
        result["error"] = "thread count probe is supported only on macOS"
        return result

    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            check=False,
            text=True,
            timeout=THREAD_COUNT_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        result["error"] = f"{type(error).__name__}: {error}"
        return result
    if completed.returncode != 0:
        result["error"] = completed.stderr.strip() or f"ps exited {completed.returncode}"
        return result

    rows = completed.stdout.splitlines()
    if len(rows) < 2:
        result["error"] = "ps returned no thread rows"
        return result
    result["count"] = len(rows) - 1
    return result


def numpy_extension_metadata():
    result = {"path": None, "sha256": None}
    try:
        extension_path = Path(np._core._multiarray_umath.__file__).resolve(strict=True)
        digest = hashlib.sha256()
        with extension_path.open("rb") as extension:
            while chunk := extension.read(1024 * 1024):
                digest.update(chunk)
        result["path"] = str(extension_path)
        result["size_bytes"] = extension_path.stat().st_size
        result["sha256"] = digest.hexdigest()
    except (AttributeError, OSError, RuntimeError) as error:
        result["error"] = f"{type(error).__name__}: {error}"
    return result


def capture_metadata(args, first_matmul_ns, elapsed_ns, token, shape):
    pools = threadpool_info()
    pid = os.getpid()
    numpy_config, numpy_config_stderr = capture_numpy_config()
    return {
        "protocol": "matmul-native-v3",
        "python": {
            "version": platform.python_version(),
            "sys_version": sys.version,
            "executable": sys.executable,
        },
        "process": {
            "pid": pid,
            "scheduling_nice": scheduling_nice_metadata(pid),
            "thread_count": thread_count_metadata(pid),
        },
        "numpy_version": np.__version__,
        "numpy_extension": numpy_extension_metadata(),
        "numpy_show_config": numpy_config,
        "numpy_show_config_stderr": numpy_config_stderr,
        "threadpool_info": pools,
        "thread_environment": {
            name: value
            for name, value in sorted(os.environ.items())
            if any(marker in name.upper() for marker in THREAD_ENV_MARKERS)
        },
        "runtime_libraries": [
            {
                key: pool[key]
                for key in (
                    "user_api",
                    "internal_api",
                    "prefix",
                    "version",
                    "threading_layer",
                    "architecture",
                    "filepath",
                    "num_threads",
                )
                if key in pool
            }
            for pool in pools
        ],
        "measurement": {
            "shape": shape,
            "dtype": "float32",
            "first_matmul_ns": first_matmul_ns,
            "cold_boundary": "first-allocated-matmul-ready-inputs-v1",
            "repeats_per_window": args.repeats,
            "completed_repeats": args.repeats,
            "windows": args.windows,
            "elapsed_ns": elapsed_ns,
            "token": token,
            "boundary": "allocated-matmul-plus-scalar-consumption-v1",
        },
        "max_rss": max_rss_metadata(),
    }


def run(args):
    a, b = make_inputs(args.m, args.k, args.n)
    if a.dtype != np.float32 or b.dtype != np.float32:
        raise TypeError("make_inputs must return float32 matrices")
    if a.shape != (args.m, args.k) or b.shape != (args.k, args.n):
        raise ValueError("make_inputs returned matrices with unexpected shapes")
    if not a.flags.c_contiguous or not b.flags.c_contiguous:
        raise ValueError("make_inputs must return C-contiguous matrices")

    # Measure the first allocated matmul over ready inputs, including BLAS
    # first-call setup. Its result remains the untimed warmup result.
    first_matmul_start = time.perf_counter_ns()
    c = np.matmul(a, b)
    first_matmul_ns = time.perf_counter_ns() - first_matmul_start
    if c.shape != (args.m, args.n) or c.dtype != np.float32:
        raise ValueError("NumPy matmul returned an unexpected output")

    elapsed_ns = []
    token = float(c[0, 0])
    for _ in range(args.windows):
        start = time.perf_counter_ns()
        for _ in range(args.repeats):
            c = np.matmul(a, b)
            token += float(c[0, 0])
        elapsed_ns.append(time.perf_counter_ns() - start)

    flat_values = json.dumps(c.ravel(order="C").tolist(), allow_nan=False)
    shape = list(c.shape)
    metadata = capture_metadata(args, first_matmul_ns, elapsed_ns, token, shape)

    if args.metadata is not None:
        args.metadata.parent.mkdir(parents=True, exist_ok=True)
        args.metadata.write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    # Keep stdout free of diagnostics: callers use these exact lines as the
    # cross-language result protocol.
    print("matmul-native-v3")
    print(first_matmul_ns)
    for elapsed in elapsed_ns:
        print(elapsed)
    print(json.dumps(token, allow_nan=False))
    print(json.dumps(shape))
    print(flat_values)


def main(argv=None):
    run(parse_args(argv))


if __name__ == "__main__":
    main()
