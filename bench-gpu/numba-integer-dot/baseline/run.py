"""Serial production Numba fused row reduction; no fastmath or parallel pool."""
import json
import sys
import time
from pathlib import Path

import llvmlite
import numba
import numpy as np
from numba import njit


@njit(fastmath=False, parallel=False, cache=False)
def dot_rows(a, b):
    out = np.empty(a.shape[0], dtype=np.int64)
    for row in range(a.shape[0]):
        total = np.int64(0)
        for col in range(a.shape[1]):
            total += np.int64(a[row, col]) * np.int64(b[col])
        out[row] = total
    return out


def main():
    raw = np.loadtxt(sys.argv[1], dtype=np.int32, ndmin=1)
    batch, length = map(int, raw[:2])
    if raw.size != 2 + length * (batch + 1):
        raise ValueError("fixture shape mismatch")
    b = np.ascontiguousarray(raw[2:2 + length])
    a = np.ascontiguousarray(raw[2 + length:].reshape(batch, length))
    start = time.perf_counter()
    dot_rows.compile((numba.typeof(a), numba.typeof(b)))
    compilation = time.perf_counter() - start
    result = dot_rows(a, b)
    for value in result:
        print(int(value))
    windows = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    if not 0 <= windows <= 1000:
        raise ValueError("windows must be between zero and 1000")
    for _ in range(windows):
        start = time.perf_counter_ns()
        output = dot_rows(a, b)
        elapsed = time.perf_counter_ns() - start
        print(f"SAMPLE,{elapsed}")
        for value in output:
            print(int(value))
        del output

    Path(sys.argv[2]).write_text(json.dumps({
        "python": sys.version, "numpy": np.__version__, "numba": numba.__version__,
        "llvmlite": llvmlite.__version__, "compile_seconds": compilation,
        "signature": str(dot_rows.signatures), "compute_threads": 1,
        "parallel": False, "fastmath": False, "numpy_config": str(np.show_config(mode="dicts")),
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
