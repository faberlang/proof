"""Independent oracle for gemv-output-head, written from the algorithm.

w[r, c] = (a - 5) / 4 with a = (7r + 3c) mod 11
x[c]    = (b - 6) / 8 with b = (5c + 1) mod 13
y[r] * 32 = sum over c of (a - 5) * (b - 6), an exact integer.
"""

ROWS, COLS = 49152, 960

xs = [(5 * c + 1) % 13 - 6 for c in range(COLS)]
ys = [sum(((7 * r + 3 * c) % 11 - 5) * xs[c] for c in range(COLS)) for r in range(ROWS)]

print("unit gemv")
print(f"bytes_per_unit {4 * (ROWS * COLS + COLS + ROWS)}")
print(f"flops_per_unit {2 * ROWS * COLS}")
print(f"first {ys[0]}")
print(f"last {ys[-1]}")
print(f"checksum {sum(y * (r % 89 + 1) for r, y in enumerate(ys))}")
