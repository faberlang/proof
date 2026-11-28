"""sort routes: np.sort is the expert (default quicksort kind), plus the stable kind and an in-place
sort of a copy."""
import numpy as np

BASELINES = {"": ("numpy", "numpy")}


def variants(inp):
    x = inp["x"]

    def inplace():
        y = x.copy()
        y.sort()
        return {"o": y}

    return {"numpy-stable": ("", lambda: {"o": np.sort(x, kind="stable")}), "numpy-inplace": ("", inplace)}
