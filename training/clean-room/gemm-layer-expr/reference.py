"""Independent oracle for gemm-layer-expr (and gemm-layer-lane), from the algorithm.

w[k, c] = (a - 5) / 4 with a = (7k + 3c + layer) mod 11     (weights stored [in, out])
x[t, k] = (b - 6) / 8 with b = (3t + 5k + 1) mod 13          (over the input width)
y[t, c] * 32 = sum over k of (a - 5) * (b - 6), an exact integer, computed directly.
Checksum: sum over y * 32 of value * ((t * out + c) % 89 + 1).

Usage: python3 reference.py [T]    (default 256, the T the cases fix; about 3 minutes in pure Python)
"""
import sys

# (name, in width, out width, layer seed)
PROJECTIONS = [("q", 960, 960, 0), ("k", 960, 320, 1), ("v", 960, 320, 2), ("o", 960, 960, 3),
               ("gate", 960, 2560, 4), ("up", 960, 2560, 5), ("down", 2560, 960, 6)]

T = int(sys.argv[1]) if len(sys.argv) > 1 else 256


def checksum(k_in, out, seed):
    w = [[(7 * k + 3 * c + seed) % 11 - 5 for c in range(out)] for k in range(k_in)]
    total = 0
    for t in range(T):
        xs = [(3 * t + 5 * k + 1) % 13 - 6 for k in range(k_in)]
        for c in range(out):
            y = sum(xs[k] * w[k][c] for k in range(k_in))
            total += y * ((t * out + c) % 89 + 1)
    return total


weights = sum(i * o for _, i, o, _ in PROJECTIONS)
print("unit layer")
print(f"flops_per_unit {2 * T * weights}")
for name, k_in, out, seed in PROJECTIONS:
    print(f"{name} {checksum(k_in, out, seed)}")
