"""matmul: 2048 x 2048 f32 matrix multiply.  Expected NOT to favour Faber on the CPU: NumPy hands it
to a tuned BLAS (Accelerate on this machine).  Inputs are scaled to [-1/16, 1/16) so the f32
accumulation error over K = 2048 stays well under the repo atol 1e-6."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import nbcommon as C  # noqa: E402

NAME = "matmul"
FULL = dict(n=2048)
SANITY = dict(n=64)
FABER_REWRITE = {"4194304": "4096", "2048": "64"}
FABER_TAGS = {"S": "o"}
FILES = ["a", "b"]
PY_REPS = 9


def inputs(n):
    return {"a": C.uniform(n * n, 3, -4).reshape(n, n), "b": C.uniform(n * n, 4, -4).reshape(n, n)}


def natural(inp):
    return {"o": inp["a"] @ inp["b"]}


def reference64(inp):
    return {"o": inp["a"].astype(np.float64) @ inp["b"].astype(np.float64)}
