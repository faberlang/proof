"""big-add expert route: none.  NumPy is the expert; the one extra variant preallocates the output
(`np.add(a, b, out=o)`), which removes the page faults of a fresh 400 MB result."""
import numpy as np

BASELINES = {"": ("numpy", None)}      # group -> (natural variant, expert variant)


def prepare(inp):
    inp["_o"] = np.empty_like(inp["a"])


def variants(inp):
    def add_out():
        np.add(inp["a"], inp["b"], out=inp["_o"])
        return {"o": inp["_o"]}
    return {"numpy-out": ("", add_out)}
