"""big-add: o = a + b over 10^8 f32.  Expected NOT to favour Faber: one pass, memory-bound, NumPy is
already the expert (a single vectorised add in C)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import nbcommon as C  # noqa: E402

NAME = "big-add"
FULL = dict(n=100_000_000)
SANITY = dict(n=4096)
FABER_REWRITE = {"100000000": "4096"}          # literal extents in the Faber sources, sanity run
FABER_TAGS = {"S": "o"}                         # sample tag -> output key
FILES = ["a", "b"]
PY_REPS = 7


def inputs(n):
    return {"a": C.uniform(n, 1, 1), "b": C.uniform(n, 2, 1)}      # [-2, 2)


def natural(inp):
    return {"o": inp["a"] + inp["b"]}


def reference64(inp):
    return {"o": inp["a"].astype(np.float64) + inp["b"].astype(np.float64)}
