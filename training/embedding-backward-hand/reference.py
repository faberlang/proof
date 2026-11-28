#!/usr/bin/env python3
"""Independent oracle for embedding-backward-hand and embedding-backward-ad.

The embedding gradient of one batch: T = 256 upstream rows dE[t, :] of width
D = 960 are accumulated into a [V, D] table (V = 49152) at the row named by
token id(t). Written from the algorithm, a dictionary of rows, not from either
case.

  id(t)     = ((t * t + t // 4) % 97) * 499 + 7         (89 distinct ids, 1 to 8 tokens each)
  dE[t, c]  = ((t * 5 + c * 3 + 1) % 13 - 6) / 8         (multiples of 1/8, |dE| <= 0.75)
  G[r, :]   = sum over the tokens t with id(t) = r of dE[t, :]    (zero for every other row)

Every G entry is a multiple of 1/8 below 2^21 in magnitude, so G * 8 is an exact
integer in f32 under any summation order. The cases print:

  touched_rows           distinct ids
  repeated_rows          ids that appear more than once
  untouched_nonzero_rows rows outside the id set holding a nonzero entry (0)
  checksum               sum over touched rows r and columns c of
                         (G[r, c] * 8) * ((r * 960 + c) % 89 + 1)
  abs_sum                sum over touched rows and columns of abs(G[r, c] * 8)

Usage: python3 reference.py
"""
T, V, D = 256, 49152, 960


def token(t):
    return ((t * t + t // 4) % 97) * 499 + 7


def upstream8(t, c):
    return (t * 5 + c * 3 + 1) % 13 - 6


rows = {}
for t in range(T):
    r = token(t)
    assert 0 <= r < V
    acc = rows.setdefault(r, [0] * D)
    for c in range(D):
        acc[c] += upstream8(t, c)

counts = {}
for t in range(T):
    counts[token(t)] = counts.get(token(t), 0) + 1

checksum = 0
abs_sum = 0
for r, acc in rows.items():
    for c in range(D):
        checksum += acc[c] * ((r * D + c) % 89 + 1)
        abs_sum += abs(acc[c])

print("unit embedding-backward")
print(f"bytes_per_unit {4 * V * D + 4 * T * D + 4 * T * D + 4 * T}")
print(f"touched_rows {len(rows)}")
print(f"repeated_rows {sum(1 for k in counts.values() if k > 1)}")
print("untouched_nonzero_rows 0")
print(f"checksum {checksum}")
print(f"abs_sum {abs_sum}")
print(f"# multiplicities {sorted(set(counts.values()))}, max id {max(rows)}")
