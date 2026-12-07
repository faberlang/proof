"""Independent oracle for gemv-layer (and gemv-layer-lane), from the algorithm.

w[r, c] = (a - 5) / 4 with a = (7r + 3c + layer) mod 11
x[c]    = (b - 6) / 8 with b = (5c + 1) mod 13, over the input width
y[r] * 32 = sum over c of (a - 5) * (b - 6), an exact integer, computed directly.

The seven projections, in checksum order: (rows, cols, layer seed).
"""

PROJECTIONS = [(960, 960, 0), (320, 960, 1), (320, 960, 2), (960, 960, 3),
               (2560, 960, 4), (2560, 960, 5), (960, 2560, 6)]


def inputs(cols):
    return [(5 * c + 1) % 13 - 6 for c in range(cols)]


def gemv(rows, cols, seed):
    xs = inputs(cols)
    return [sum(((7 * r + 3 * c + seed) % 11 - 5) * xs[c] for c in range(cols)) for r in range(rows)]


NAMES = ["q", "k", "v", "o", "gate", "up", "down"]
weights = sum(rows * cols for rows, cols, _ in PROJECTIONS)
vectors = sum(cols + rows for rows, cols, _ in PROJECTIONS)

print("unit layer")
print(f"bytes_per_unit {4 * (weights + vectors)}")
print(f"flops_per_unit {2 * weights}")
for name, (rows, cols, seed) in zip(NAMES, PROJECTIONS):
    print(f"{name} {sum(y * (r % 89 + 1) for r, y in enumerate(gemv(rows, cols, seed)))}")
