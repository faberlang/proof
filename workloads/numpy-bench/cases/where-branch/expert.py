"""where-branch expert routes: numexpr (the named expert; `where` evaluates both branches, but
fused, blocked and multi-threaded), Numba (a branching loop that evaluates one branch per element,
serial and parallel), and the smart-NumPy masked form (each branch evaluated only on its own
elements)."""
import numba
import numexpr as ne
import numpy as np

BASELINES = {"": ("numpy", "numexpr")}


@numba.njit(cache=False)
def _wb_serial(x, o):
    for i in range(x.size):
        xi = x[i]
        if xi > 0:
            o[i] = np.sin(xi) * np.exp(-xi)
        else:
            o[i] = np.cos(xi) * xi * xi


@numba.njit(parallel=True, cache=False)
def _wb_par(x, o):
    for i in numba.prange(x.size):
        xi = x[i]
        if xi > 0:
            o[i] = np.sin(xi) * np.exp(-xi)
        else:
            o[i] = np.cos(xi) * xi * xi


def prepare(inp):
    inp["_o"] = np.empty_like(inp["x"])


def variants(inp):
    x, o = inp["x"], inp["_o"]
    expr = "where(x > 0, sin(x) * exp(-x), cos(x) * x * x)"

    def numexpr_all():
        return {"o": ne.evaluate(expr, local_dict=dict(x=x))}

    def numexpr_1t():
        old = ne.set_num_threads(1)
        try:
            return {"o": ne.evaluate(expr, local_dict=dict(x=x))}
        finally:
            ne.set_num_threads(old)

    def nb_serial():
        _wb_serial(x, o)
        return {"o": o}

    def nb_par():
        _wb_par(x, o)
        return {"o": o}

    def masked():
        m = x > 0
        out = np.empty_like(x)
        xp, xn = x[m], x[~m]
        out[m] = np.sin(xp) * np.exp(-xp)
        out[~m] = np.cos(xn) * xn * xn
        return {"o": out}

    return {"numexpr": ("", numexpr_all), "numexpr-1t": ("", numexpr_1t), "numpy-masked": ("", masked),
            "numba": ("", nb_serial), "numba-parallel": ("", nb_par)}
