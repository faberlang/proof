"""matmul expert routes: SciPy's BLAS sgemm binding straight onto a preallocated result, and
np.matmul with `out=` (the BLAS call NumPy makes, minus the allocation)."""
import numpy as np
import scipy.linalg.blas as blas

BASELINES = {"": ("numpy", "numpy-out")}   # scipy-sgemm uses scipy's bundled OpenBLAS, not Accelerate: informational


def prepare(inp):
    inp["_o"] = np.empty((inp["a"].shape[0], inp["b"].shape[1]), dtype=np.float32)


def variants(inp):
    a, b = inp["a"], inp["b"]

    def sgemm():
        return {"o": blas.sgemm(1.0, a, b)}

    def matmul_out():
        np.matmul(a, b, out=inp["_o"])
        return {"o": inp["_o"]}

    return {"scipy-sgemm": ("", sgemm), "numpy-out": ("", matmul_out)}
