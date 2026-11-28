"""Independent oracle for qkv-glyph, qkv-split and qkv-stacked, from the algorithm.

Every weight matrix uses w[r, c] = (a - 5) / 4 with a = (7r + 3c) mod 11, r the row
within its own matrix; x[c] = (b - 6) / 8 with b = (5c + 1) mod 13. So y[r] * 32 is
an exact integer that depends only on s = 7r mod 11.
"""

COLS = 960
xs = [(5 * c + 1) % 13 - 6 for c in range(COLS)]
table = [sum(((s + 3 * c) % 11 - 5) * xs[c] for c in range(COLS)) for s in range(11)]


def weigh(rows):
    return sum(table[(7 * r) % 11] * (r % 89 + 1) for r in range(rows))


weights = 960 * COLS + 2 * 320 * COLS
print("unit qkv")
print(f"bytes_per_unit {4 * (weights + COLS + 960 + 320 + 320)}")
print(f"flops_per_unit {2 * weights}")
print(f"q {weigh(960)}")
print(f"k {weigh(320)}")
print(f"v {weigh(320)}")
