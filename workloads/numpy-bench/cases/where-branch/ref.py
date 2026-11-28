"""where-branch: o = where(x > 0, sin(x) * exp(-x), cos(x) * x * x) over 10^7 f32 in [-2, 2).
Expected to favour Faber: natural NumPy evaluates both branches over the whole array (about eight
passes, six temporaries), whatever the condition; a fused loop evaluates one branch per element."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import nbcommon as C  # noqa: E402

NAME = "where-branch"
FULL = dict(n=10_000_000)
SANITY = dict(n=4096)
FABER_REWRITE = {"10000000": "4096"}
FABER_TAGS = {"S": "o"}
FILES = ["x"]
PY_REPS = 5


def inputs(n):
    return {"x": C.uniform(n, 21, 1)}            # [-2, 2)


def natural(inp):
    x = inp["x"]
    return {"o": np.where(x > 0, np.sin(x) * np.exp(-x), np.cos(x) * x * x)}


def reference64(inp):
    x = inp["x"].astype(np.float64)
    return {"o": np.where(x > 0, np.sin(x) * np.exp(-x), np.cos(x) * x * x)}
