#!/usr/bin/env python3
"""Independent oracle for cross-entropy-hand and cross-entropy-ad.

Recomputes the mean softmax cross-entropy of the closed-form logits in f64 and
prints the `loss_e3` line the cases print (the loss to three decimals as an
integer). The miss counts (`loss_outside_tolerance`, `gradient_outside_tolerance`)
are expected to be 0 and come from each case's own host recompute.

Logits are ((t * 7 + v * 3) % 11) / 4 - 1.25 over T = 256 rows of V = 49152;
the target of row t is (t * 977 + 13) % V. A row holds only 11 distinct values,
so its log-sum-exp comes from the count of each value.
"""
import math

T, V = 256, 49152


def logit(t, v):
    return ((t * 7 + v * 3) % 11) * 0.25 - 1.25


total = 0.0
for t in range(T):
    counts = [0] * 11
    for v in range(V):
        counts[(t * 7 + v * 3) % 11] += 1
    values = [k * 0.25 - 1.25 for k in range(11)]
    top = max(values)
    lse = top + math.log(sum(c * math.exp(x - top) for c, x in zip(counts, values)))
    total += lse - logit(t, (t * 977 + 13) % V)

loss = total / T
print(f"loss {loss:.9f}")
print(f"loss_e3 {math.floor(loss * 1000 + 0.5)}")
