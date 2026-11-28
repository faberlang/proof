"""Independent oracle for gemm-layer-backward-hand (and gemm-layer-backward-ad), from the algorithm.

Per projection Y[t, c] = sum over k of X[t, k] * W[k, c], weights stored [in, out].
w[k, c] = (a - 5) / 4 with a = (7k + 3c + layer) mod 11
x[t, k] = (b - 6) / 8 with b = (3t + 5k + 1) mod 13          (over the input width; H for down)
g[t, c] = (d - 3) / 8 with d = (5t + 3c + layer) mod 7       (the upstream gradient dY)
dX[t, k] = sum over c of g[t, c] * w[k, c]       -> dX * 32 is an exact integer
dW[k, c] = sum over t of x[t, k] * g[t, c]       -> dW * 64 is an exact integer
Checksum of a gradient: sum over (gradient * 64) of value * (flat index % 89 + 1), flat index row-major.

Usage: python3 reference.py [T]    (default 256, the T the cases fix; pure Python on 8 processes)
"""
import sys
from multiprocessing import Pool
from operator import mul

# (name, in width, out width, layer seed)
PROJECTIONS = [("q", 960, 960, 0), ("k", 960, 320, 1), ("v", 960, 320, 2), ("o", 960, 960, 3),
               ("gate", 960, 2560, 4), ("up", 960, 2560, 5), ("down", 2560, 960, 6)]

T = int(sys.argv[1]) if len(sys.argv) > 1 else 256
CHUNK = 64


def w_row(k, out, seed):
    return [(7 * k + 3 * c + seed) % 11 - 5 for c in range(out)]


def g_row(t, out, seed):
    return [(5 * t + 3 * c + seed) % 7 - 3 for c in range(out)]


def dx_chunk(job):
    """Checksum of dX rows lo..hi: dX[t, k] = dot(g[t], w[k]) over the out width."""
    k_in, out, seed, lo, hi = job
    w = [w_row(k, out, seed) for k in range(k_in)]
    total = 0
    for t in range(lo, hi):
        g = g_row(t, out, seed)
        for k in range(k_in):
            total += 2 * sum(map(mul, g, w[k])) * ((t * k_in + k) % 89 + 1)
    return total


def dw_chunk(job):
    """Checksum of dW rows lo..hi: dW[k, c] = dot(x[:, k], g[:, c]) over the T tokens."""
    k_in, out, seed, lo, hi = job
    gt = [[(5 * t + 3 * c + seed) % 7 - 3 for t in range(T)] for c in range(out)]
    total = 0
    for k in range(lo, hi):
        xk = [(3 * t + 5 * k + 1) % 13 - 6 for t in range(T)]
        for c in range(out):
            total += sum(map(mul, xk, gt[c])) * ((k * out + c) % 89 + 1)
    return total


def chunks(rows):
    return [(lo, min(lo + CHUNK, rows)) for lo in range(0, rows, CHUNK)]


def run(job):
    kind, name, args = job
    return kind, name, (dx_chunk if kind == "dx" else dw_chunk)(args)


if __name__ == "__main__":
    weights = sum(i * o for _, i, o, _ in PROJECTIONS)
    jobs = []
    for name, k_in, out, seed in PROJECTIONS:
        jobs += [("dx", name, (k_in, out, seed, lo, hi)) for lo, hi in chunks(T)]
        jobs += [("dw", name, (k_in, out, seed, lo, hi)) for lo, hi in chunks(k_in)]
    sums = {}
    with Pool(8) as pool:
        for kind, name, total in pool.imap_unordered(run, jobs, chunksize=1):
            sums[(name, kind)] = sums.get((name, kind), 0) + total
    print("unit layer")
    print(f"flops_per_unit {4 * T * weights}")
    for name, _, _, _ in PROJECTIONS:
        print(f"{name}_dx {sums[(name, 'dx')]}")
        print(f"{name}_dw {sums[(name, 'dw')]}")
