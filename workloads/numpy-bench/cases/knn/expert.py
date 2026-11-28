"""knn expert routes: scipy.spatial.cKDTree (float64, k + 1 neighbours, the point itself dropped;
in 16 dimensions a KD-tree degrades towards brute force) with all workers, and Numba brute force
(parallel over queries, a sorted-insertion of the eight best), serial and parallel."""
import numba
import numpy as np
from scipy.spatial import cKDTree

BASELINES = {"": ("numpy", "numba-parallel")}


@numba.njit(cache=False)
def _knn_one(p, q, k, bd, bi):
    n, dim = p.shape
    for t in range(k):
        bd[t] = np.float32(np.inf)
        bi[t] = -1
    for j in range(n):
        if j == q:
            continue
        s = np.float32(0.0)
        for c in range(dim):
            t = p[j, c] - p[q, c]
            s += t * t
        if s < bd[k - 1]:
            m = k - 1
            while m > 0 and s < bd[m - 1]:
                bd[m] = bd[m - 1]
                bi[m] = bi[m - 1]
                m -= 1
            bd[m] = s
            bi[m] = j


@numba.njit(parallel=True, cache=False)
def _knn_par(p, k, out):
    for q in numba.prange(p.shape[0]):
        bd = np.empty(k, dtype=np.float32)
        bi = np.empty(k, dtype=np.int64)
        _knn_one(p, q, k, bd, bi)
        for t in range(k):
            out[q, t] = bi[t]


@numba.njit(cache=False)
def _knn_ser(p, k, out):
    bd = np.empty(k, dtype=np.float32)
    bi = np.empty(k, dtype=np.int64)
    for q in range(p.shape[0]):
        _knn_one(p, q, k, bd, bi)
        for t in range(k):
            out[q, t] = bi[t]


def prepare(inp):
    inp["_out"] = np.empty((inp["p"].shape[0], inp["_k"]), dtype=np.int64)


def variants(inp):
    p, k, out = inp["p"], inp["_k"], inp["_out"]

    def kd():
        tree = cKDTree(p)
        _, idx = tree.query(p, k=k + 1, workers=-1)
        return {"idx": idx[:, 1:].astype(np.int64)}

    def nb_par():
        _knn_par(p, k, out)
        return {"idx": out}

    def nb_ser():
        _knn_ser(p, k, out)
        return {"idx": out}

    return {"cKDTree": ("", kd), "numba": ("", nb_ser), "numba-parallel": ("", nb_par)}
