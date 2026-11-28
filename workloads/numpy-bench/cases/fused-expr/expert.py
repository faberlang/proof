"""fused-expr expert routes: numexpr (the named expert, all threads and one thread) and a Numba
fused loop (serial and parallel)."""
import numba
import numexpr as ne
import numpy as np

BASELINES = {"": ("numpy", "numexpr")}


@numba.njit(cache=False)
def _fused_serial(a, b, c, d, e, f, o):
    for i in range(a.size):
        o[i] = a[i] * b[i] + c[i] * d[i] - e[i] * f[i]


@numba.njit(parallel=True, cache=False)
def _fused_par(a, b, c, d, e, f, o):
    for i in numba.prange(a.size):
        o[i] = a[i] * b[i] + c[i] * d[i] - e[i] * f[i]


def prepare(inp):
    inp["_o"] = np.empty_like(inp["a"])


def variants(inp):
    a, b, c, d, e, f, o = (inp["a"], inp["b"], inp["c"], inp["d"], inp["e"], inp["f"], inp["_o"])

    def numexpr_all():
        return {"o": ne.evaluate("a*b + c*d - e*f", local_dict=dict(a=a, b=b, c=c, d=d, e=e, f=f))}

    def numexpr_1t():
        old = ne.set_num_threads(1)
        try:
            return {"o": ne.evaluate("a*b + c*d - e*f", local_dict=dict(a=a, b=b, c=c, d=d, e=e, f=f))}
        finally:
            ne.set_num_threads(old)

    def nb_serial():
        _fused_serial(a, b, c, d, e, f, o)
        return {"o": o}

    def nb_par():
        _fused_par(a, b, c, d, e, f, o)
        return {"o": o}

    return {"numexpr": ("", numexpr_all), "numexpr-1t": ("", numexpr_1t),
            "numba": ("", nb_serial), "numba-parallel": ("", nb_par)}
