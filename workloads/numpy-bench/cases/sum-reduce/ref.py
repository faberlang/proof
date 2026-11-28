"""sum-reduce: the sum of 10^8 f32 (each in [-0.5, 1.5), mean 0.5, so the sum is about 5e7).
Expected NOT to favour Faber on CPU: the sum is memory-bound and NumPy's is already pairwise, SIMD
and tuned.  The interest is the accuracy: the exact sum of the stored f32 values (math.fsum) is the
reference, and every variant's error against it is recorded.  NumPy's `sum` over f32 uses pairwise
summation (blocks of 128 accumulated in 8 lanes, blocks combined in a tree), so its error is about
1e-7 relative; a plain sequential f32 accumulator stalls once the running sum exceeds 2^24 and the
per-element increments (about 0.5) lose their low bits."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import nbcommon as C  # noqa: E402

NAME = "sum-reduce"
FULL = dict(n=100_000_000)
SANITY = dict(n=4096)
FABER_REWRITE = {"100000": "64", "1000": "64"}
FABER_TAGS = {"S": "s", "SN": "sn"}
GROUP_KEYS = {"main": "s", "noreset": "sn"}
GROUP_LABELS = {"noreset": "f64acc"}          # the second timing group is the f64-accumulator form
FILES = ["x"]
PY_REPS = 3
TOL = dict(atol=1e-6, rtol=1e-6)            # the repo tolerance, relative 1e-6 on a ~5e7 sum is ~50


def inputs(n):
    return {"x": C.uniform(n, 51, 0) + np.float32(0.5)}


def natural(inp):
    return {"s": np.array([np.sum(inp["x"])], dtype=np.float32)}


def reference64(inp):
    """The exact sum of the stored values (math.fsum), as a float64."""
    t = np.array([math.fsum(inp["x"])], dtype=np.float64)
    return {"s": t, "sn": t}
