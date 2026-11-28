"""sort: sort 10^7 f32 in [-4, 4).  Expected NOT to favour Faber: np.sort is a tuned (SIMD) sort and
sorting is memory-bound.  Output compared exactly (sorting returns the same values; the repo
tolerance admits nothing but equality for values that are exact f32)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import nbcommon as C  # noqa: E402

NAME = "sort"
FULL = dict(n=10_000_000)
SANITY = dict(n=4096)
FABER_REWRITE = {"10000000": "4096"}
FABER_TAGS = {"S": "o"}
FILES = ["x"]
PY_REPS = 5


def inputs(n):
    return {"x": C.uniform(n, 71, 2)}


def natural(inp):
    return {"o": np.sort(inp["x"])}


def reference64(inp):
    return {"o": np.sort(inp["x"].astype(np.float64))}
