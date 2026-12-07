"""Independent oracle for sgd-layer-expr (and sgd-layer-lane), from the algorithm.

p[r, c] = (a - 5) / 4 with a = (7r + 3c + layer) mod 11
g[r, c] = (b - 6) / 8 with b = (5r + 11c + 3 layer) mod 13
lr = 1/8, so 64 p' = 16 (a - 5) - (b - 6), an exact integer.

Checksum per tensor: sum over r, c of 64 p' * (c mod 89 + 1) * (r mod 89 + 1).
The seven projections, in output order: (name, rows, cols, layer seed).
"""

PROJECTIONS = [("q", 960, 960, 0), ("k", 320, 960, 1), ("v", 320, 960, 2), ("o", 960, 960, 3),
               ("gate", 2560, 960, 4), ("up", 2560, 960, 5), ("down", 960, 2560, 6)]

weights = sum(rows * cols for _, rows, cols, _ in PROJECTIONS)

print("unit layer")
print(f"bytes_per_unit {12 * weights}")
print("launches_per_unit 7")
for name, rows, cols, seed in PROJECTIONS:
    total = 0
    for r in range(rows):
        row = 0
        for c in range(cols):
            a = (7 * r + 3 * c + seed) % 11
            b = (5 * r + 11 * c + 3 * seed) % 13
            row += (16 * (a - 5) - (b - 6)) * (c % 89 + 1)
        total += row * (r % 89 + 1)
    print(f"{name} {total}")
