"""Shared pieces of the NumPy-style benchmark: the deterministic input generator (a 32-bit integer
hash, identical in numpy here and in Faber), the sample index set the Faber programs print, the
output tolerance check, and warm timing.

Input generator.  Element i of stream s is the lowbias32 hash of (i xor salt(s)); `uniform` turns
the top 24 bits into an exact f32 in [-1, 1) (multiples of 2^-23), so no rounding differs between
numpy and Faber.  The same hash is written in each Faber program (`hash32`).
"""
import math
import os
import statistics
import time

import numpy as np

REPO_TOL = dict(atol=1e-6, rtol=1e-6)      # float outputs vs a float64 numpy reference
C1, C2 = 0x7FEB352D, 0x846CA68B


def data_dir():
    return os.environ.get("NB_DATA", os.path.expanduser("~/numpy-bench-data"))


def hash32(x):
    """lowbias32 over a uint32 array (wrapping), same function as the Faber `hash32`."""
    x = x.astype(np.uint32, copy=True)
    x ^= x >> np.uint32(16)
    x *= np.uint32(C1)
    x ^= x >> np.uint32(15)
    x *= np.uint32(C2)
    x ^= x >> np.uint32(16)
    return x


def salt(stream):
    return np.uint32((stream * 0x9E3779B1) & 0xFFFFFFFF)


def hash_stream(n, stream, chunk=10_000_000):
    """The raw 32-bit hashes of stream `stream`, indices 0..n-1 (uint32 array)."""
    out = np.empty(n, dtype=np.uint32)
    s = salt(stream)
    for lo in range(0, n, chunk):
        hi = min(n, lo + chunk)
        out[lo:hi] = hash32(np.arange(lo, hi, dtype=np.uint32) ^ s)
    return out


def uniform(n, stream, scale_pow2=0):
    """f32 in [-2^scale_pow2, 2^scale_pow2): ((h >> 8) - 2^23) * 2^(scale_pow2 - 23), exact."""
    h = hash_stream(n, stream)
    v = (h >> np.uint32(8)).astype(np.float32)
    v -= np.float32(8388608.0)
    v *= np.float32(2.0 ** (scale_pow2 - 23))
    return v


def sample_indices(n):
    """0..7, n-8..n-1, k*(n//64) for k in 1..63, and 64 hashed positions: hash32(k + 12345) % n."""
    idx = set(range(8)) | set(range(n - 8, n)) | {k * (n // 64) for k in range(1, 64)}
    hs = hash32(np.arange(12345, 12345 + 64, dtype=np.uint32))
    idx |= {int(h) % n for h in hs}
    return sorted(i for i in idx if 0 <= i < n)


def samples_of(flat):
    """{index: float} of a flattened output at the sample indices."""
    n = flat.size
    return {i: float(flat[i]) for i in sample_indices(n)}


def compare_samples(got, ref64_flat, tol=None):
    """Compare {index: value} (parsed from a Faber run) to the reference array.  An integer
    reference array is compared exactly; a float one with `tol` (default the repo tolerance).
    Returns (ok, max_abs_err, max_rel_err, n_checked)."""
    tol = tol or REPO_TOL
    exact = np.issubdtype(np.asarray(ref64_flat).dtype, np.integer)
    max_abs = 0.0
    max_rel = 0.0
    ok = True
    for i, v in got.items():
        r = float(ref64_flat[i])
        a = abs(v - r)
        max_abs = max(max_abs, a)
        if abs(r) > 0:
            max_rel = max(max_rel, a / abs(r))
        if exact:
            ok &= (a == 0.0)
        elif not (a <= tol["atol"] + tol["rtol"] * abs(r)):
            ok = False
    return ok, max_abs, max_rel, len(got)


def compare_full(out, ref64, tol=None):
    """Full-array check of a Python variant's output against the float64 reference."""
    tol = tol or REPO_TOL
    o = np.asarray(out, dtype=np.float64).ravel()
    r = np.asarray(ref64, dtype=np.float64).ravel()
    d = np.abs(o - r)
    ok = bool(np.all(d <= tol["atol"] + tol["rtol"] * np.abs(r)))
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(np.abs(r) > 0, d / np.abs(r), 0.0)
    return ok, float(d.max()), float(rel.max())


def time_variant(fn, reps, warmup=1):
    """Run fn() `warmup` untimed times (JIT, caches, page faults), then `reps` timed.  Returns
    (first_s, [warm seconds], last_result); first_s is the first warm-up call."""
    first = None
    res = None
    for k in range(warmup):
        t0 = time.perf_counter()
        res = fn()
        if first is None:
            first = time.perf_counter() - t0
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        res = fn()
        ts.append(time.perf_counter() - t0)
    return first, ts, res


def stats(ts):
    return dict(min=min(ts), median=statistics.median(ts), max=max(ts), n=len(ts))
