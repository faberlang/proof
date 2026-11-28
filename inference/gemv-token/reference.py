"""Independent oracle for gemv-token, from the algorithm.

w[r, c] = (a - 5) / 4 with a = (7r + 3c + seed) mod 11
x[c]    = (b - 6) / 8 with b = (5c + 1) mod 13, over the input width
y[r] * 32 = sum over c of (a - 5) * (b - 6), an exact integer.

Since a = ((7r + seed) mod 11 + 3c) mod 11, y[r] depends only on
s = (7r + seed) mod 11, so each projection needs 11 dot products, not one per
row. The table form is checked against the direct sum on one projection.
"""

LAYERS = 32
SHAPES = [(960, 960), (320, 960), (320, 960), (960, 960), (2560, 960), (2560, 960), (960, 2560)]
NAMES = ["q", "k", "v", "o", "gate", "up", "down"]
HEAD = (49152, 960)


def inputs(cols):
    return [(5 * c + 1) % 13 - 6 for c in range(cols)]


def gemv(rows, cols, seed):
    xs = inputs(cols)
    table = [sum(((s + 3 * c) % 11 - 5) * xs[c] for c in range(cols)) for s in range(11)]
    return [table[(7 * r + seed) % 11] for r in range(rows)]


def gemv_direct(rows, cols, seed):
    xs = inputs(cols)
    return [sum(((7 * r + 3 * c + seed) % 11 - 5) * xs[c] for c in range(cols)) for r in range(rows)]


def weigh(ys):
    return sum(y * (r % 89 + 1) for r, y in enumerate(ys))


assert gemv(320, 960, 5) == gemv_direct(320, 960, 5)

weights = LAYERS * sum(r * c for r, c in SHAPES) + HEAD[0] * HEAD[1]
vectors = LAYERS * sum(r + c for r, c in SHAPES) + HEAD[0] + HEAD[1]
print("unit token")
print(f"bytes_per_unit {4 * (weights + vectors)}")
print(f"flops_per_unit {2 * weights}")
for index, (name, (rows, cols)) in enumerate(zip(NAMES, SHAPES)):
    print(f"{name} {sum(weigh(gemv(rows, cols, 7 * layer + index)) for layer in range(LAYERS))}")
print(f"head {weigh(gemv(HEAD[0], HEAD[1], 0))}")
