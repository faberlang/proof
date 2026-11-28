"""Independent oracle for gemm-layer-bf16-expr (and gemm-layer-bf16-lane), from the algorithm.

w[k, c] = (a - 5) / 4 with a = (7k + 3c + layer) mod 11     (weights stored [in, out])
x[t, k] = (b - 6) / 8 with b = (3t + 5k + 1) mod 13          (over the input width)
y[t, c] * 32 = sum over k of (a - 5) * (b - 6), an exact integer.
Checksum: sum over y * 32 of value * ((t * out + c) % 89 + 1).

Both operands are exact in bf16 (|a - 5| <= 5 and |b - 6| <= 6 need at most 3 bits). The
sum is exact in f32 under any order, and the script asserts that every distinct result is
also exact in bf16 (at most 8 significant bits), so storing Y in bf16 loses nothing.

The sum depends on t only through (3t + 1) mod 13 and on c only through
(3c + layer) mod 11, so it is tabulated once per (residue, residue) pair instead of
once per element; the script cross-checks the table against the direct dot product on a
fixed sample. Prints the same checksums as gemm-layer-expr, since the numbers are the same.

Usage: python3 reference.py [T]    (default 256, the T the cases fix; a few seconds)
"""
import sys

# (name, in width, out width, layer seed)
PROJECTIONS = [("q", 960, 960, 0), ("k", 960, 320, 1), ("v", 960, 320, 2), ("o", 960, 960, 3),
               ("gate", 960, 2560, 4), ("up", 960, 2560, 5), ("down", 2560, 960, 6)]

T = int(sys.argv[1]) if len(sys.argv) > 1 else 256


def bf16_exact_integer(v):
    """True when the integer v has at most 8 significant bits (bf16 keeps 1 + 7)."""
    v = abs(v)
    while v and v % 2 == 0:
        v //= 2
    return v < 256


def checksum(k_in, out, seed):
    # table[tau][gam] = sum over k of ((tau + 5k) mod 13 - 6) * ((7k + gam) mod 11 - 5)
    table = [[sum(((tau + 5 * k) % 13 - 6) * ((7 * k + gam) % 11 - 5) for k in range(k_in))
              for gam in range(11)] for tau in range(13)]
    assert all(bf16_exact_integer(v) for row in table for v in row), "a result is not exact in bf16"
    for t, c in ((0, 0), (1, 2), (7, 100), (T - 1, out - 1), (T // 2, out // 2)):
        direct = sum(((3 * t + 5 * k + 1) % 13 - 6) * ((7 * k + 3 * c + seed) % 11 - 5) for k in range(k_in))
        assert direct == table[(3 * t + 1) % 13][(3 * c + seed) % 11], "table disagrees with the dot product"
    total = 0
    for t in range(T):
        row = table[(3 * t + 1) % 13]
        for c in range(out):
            total += row[(3 * c + seed) % 11] * ((t * out + c) % 89 + 1)
    return total


weights = sum(i * o for _, i, o, _ in PROJECTIONS)
bytes_per_unit = (2 * weights
                  + 2 * T * (6 * 960 + 2560)                 # X read by six projections, H by down
                  + 2 * T * sum(o for _, _, o, _ in PROJECTIONS))  # Y written
print("unit layer")
print(f"flops_per_unit {2 * T * weights}")
print(f"bytes_per_unit {bytes_per_unit}")
for name, k_in, out, seed in PROJECTIONS:
    print(f"{name} {checksum(k_in, out, seed)}")
