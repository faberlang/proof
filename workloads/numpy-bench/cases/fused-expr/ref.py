"""fused-expr: o = a*b + c*d - e*f over 10^7 f32.  Expected to favour Faber: natural NumPy runs six
passes and allocates five temporaries; a fused loop touches each input once."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import nbcommon as C  # noqa: E402

NAME = "fused-expr"
FULL = dict(n=10_000_000)
SANITY = dict(n=4096)
FABER_REWRITE = {"10000000": "4096"}
FABER_TAGS = {"S": "o"}
FILES = ["a", "b", "c", "d", "e", "f"]
PY_REPS = 9


def inputs(n):
    return {k: C.uniform(n, 5 + i, 0) for i, k in enumerate(FILES)}          # [-1, 1)


def natural(inp):
    return {"o": inp["a"] * inp["b"] + inp["c"] * inp["d"] - inp["e"] * inp["f"]}


def reference64(inp):
    f = {k: v.astype(np.float64) for k, v in inp.items() if not k.startswith("_")}
    return {"o": f["a"] * f["b"] + f["c"] * f["d"] - f["e"] * f["f"]}
