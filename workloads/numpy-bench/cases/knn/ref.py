"""knn: brute-force k = 8 nearest neighbours (squared Euclidean distance, the point itself excluded) of
each of 20,000 points in 16 dimensions (all-pairs: 4e8 distances).  Expected to favour Faber on Metal:
natural NumPy materialises the distance matrix block by block and partitions it; a lane per query
keeps its eight best in registers.  Points: uniform in [-1, 1) (stream 91).  Distance: the f32 sum over
the 16 coordinates in order of (p_j - p_i)^2.  Output: the 8 neighbour indices per query, ascending
by (distance, index).
Correctness.  Integer output, but two f32 distances can differ in the last bit between summation
orders (Numba, a KD-tree in float64), which can swap neighbours that are 1e-7 apart; so a row is
correct if its index set equals the reference set, or, where it differs, if the float64 distances of the
returned neighbours equal the reference's sorted float64 distances to within 1e-5 relative (an
equally valid k-NN).  In the results, `max_abs` is the number of wrong rows and `max_rel` the number of
rows that differ from the float64 reference as sets but are equally valid."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import nbcommon as C  # noqa: E402

NAME = "knn"
FULL = dict(n=20_000, dim=16, k=8)
SANITY = dict(n=256, dim=16, k=8)
FABER_REWRITE = {"20000": "256"}
FABER_TAGS = {"Q": "idx"}
FILES = ["p"]
PY_REPS = 2
_CACHE = {}


def inputs(n, dim, k):
    return {"p": C.uniform(n * dim, 91, 0).reshape(n, dim), "_k": k}


def _blocks(p, k, bs=250):
    """Brute force, f32 sequential sum over the coordinates, (distance, index) order."""
    n, dim = p.shape
    out = np.empty((n, k), dtype=np.int64)
    pt = np.ascontiguousarray(p.T)
    for lo in range(0, n, bs):
        hi = min(n, lo + bs)
        d = np.zeros((hi - lo, n), dtype=np.float32)
        for c in range(dim):
            t = p[lo:hi, c:c + 1] - pt[c][None, :]
            d += t * t
        d[np.arange(hi - lo), np.arange(lo, hi)] = np.inf
        part = np.argpartition(d, k - 1, axis=1)[:, :k]
        pd = np.take_along_axis(d, part, axis=1)
        # sort the k by (distance, index)
        for r in range(hi - lo):
            o = np.lexsort((part[r], pd[r]))
            out[lo + r] = part[r][o]
    return out


def natural(inp):
    return {"idx": _blocks(inp["p"], inp["_k"])}


def reference64(inp):
    """Brute force in float64 (Numba), (distance, index) order: independent of the f32 summation order."""
    import numba

    @numba.njit(parallel=True)
    def run(p, k, out):
        n, dim = p.shape
        for q in numba.prange(n):
            bd = np.full(k, np.inf)
            bi = np.full(k, -1, dtype=np.int64)
            for j in range(n):
                if j == q:
                    continue
                s = 0.0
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
            for t in range(k):
                out[q, t] = bi[t]

    p = inp["p"]
    k = inp["_k"]
    idx = np.empty((p.shape[0], k), dtype=np.int64)
    run(p.astype(np.float64), k, idx)
    p64 = p.astype(np.float64)
    d = ((p64[idx] - p64[:, None, :]) ** 2).sum(-1)
    _CACHE[p.shape[0]] = dict(p64=p64, idx=idx, d64=np.sort(d, axis=1))
    return {"idx": idx}


def custom_check(key, got):
    """got: {flat index (q * k + t): neighbour index}.  Returns (ok, n_bad_rows, n_rows_checked, n_set_differs)."""
    n = min(m for m in _CACHE if m * 8 > max(got))        # the sanity or the full problem (k = 8)
    idx, p64, d64 = _CACHE[n]["idx"], _CACHE[n]["p64"], _CACHE[n]["d64"]
    k = idx.shape[1]
    rows = {}
    for f, v in got.items():
        rows.setdefault(int(f) // k, {})[int(f) % k] = int(v)
    bad = differs = checked = 0
    for q, r in rows.items():
        if len(r) != k:
            continue
        checked += 1
        mine = [r[t] for t in range(k)]
        if sorted(mine) == sorted(idx[q].tolist()):
            continue
        differs += 1
        dd = np.sort(((p64[mine] - p64[q]) ** 2).sum(-1))
        if q in mine or not np.allclose(dd, d64[q], rtol=1e-5, atol=1e-12):
            bad += 1
    return bad == 0 and checked > 0, bad, checked, differs
