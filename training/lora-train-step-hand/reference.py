#!/usr/bin/env python3
"""Independent f64 reference oracle for training/lora-train-step-{hand,ad}."""

from __future__ import annotations

import math

T = 16
D = 64
F = 160
V = 128
R = 8
LORA_SCALE = 0.25
TOTAL_VALID = 10.0  # 6 active in mb0 (t=10..15) + 4 active in mb1 (t=12..15)
CLIP_LIMIT = 0.25
LR = 0.005
DECAY = 0.01
BETA1 = 0.9
BETA2 = 0.999
ADAM_EPS = 1e-8
BC1 = 1.0 - BETA1
BC2 = 1.0 - BETA2
RMS_EPS = 1e-5


def mat_val(r: int, c: int, seed: int) -> float:
    return (float((r * 7 + c * 11 + seed * 13 + 3) % 19) - 9.0) * 0.03125


def adapter_val(r: int, c: int, seed: int) -> float:
    return (float((r * 5 + c * 9 + seed * 17 + 1) % 15) - 7.0) * 0.0625


def gamma_val(c: int, seed: int) -> float:
    return 1.0 + (float((c * 5 + seed * 7 + 1) % 9) - 4.0) * 0.03125


def m_val(r: int, c: int, seed: int) -> float:
    return (float((r * 3 + c * 5 + seed * 7 + 1) % 11) - 5.0) * 0.00390625


def v_val(r: int, c: int, seed: int) -> float:
    return (float((r * 5 + c * 3 + seed * 11 + 2) % 9) + 1.0) * 0.0009765625


def dir_val(r: int, c: int, seed: int) -> float:
    return (float((r * 13 + c * 7 + seed * 5 + 1) % 7) - 3.0) * 0.25


def make_mat(rows: int, cols: int, seed: int, fn) -> list[list[float]]:
    return [[fn(r, c, seed) for c in range(cols)] for r in range(rows)]


def mm(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    m, k, n = len(a), len(b), len(b[0])
    return [
        [sum(a[i][p] * b[p][j] for p in range(k)) for j in range(n)]
        for i in range(m)
    ]


def rmsnorm(x: list[list[float]], g: list[float]) -> list[list[float]]:
    out = []
    for row in x:
        ms = sum(v * v for v in row) / len(row)
        inv = 1.0 / math.sqrt(ms + RMS_EPS)
        out.append([v * inv * gg for v, gg in zip(row, g)])
    return out


def lora_lin(x, w, a, b):
    base = mm(x, w)
    h = mm(x, a)
    delta = mm(h, b)
    return [
        [base[i][j] + LORA_SCALE * delta[i][j] for j in range(len(base[0]))]
        for i in range(len(base))
    ]


def swiglu(g, u):
    out = []
    for gr, ur in zip(g, u):
        row = []
        for gv, uv in zip(gr, ur):
            sig = 1.0 / (1.0 + math.exp(-gv))
            row.append((gv * sig) * uv)
        out.append(row)
    return out


def add2(a, b):
    return [[x + y for x, y in zip(ar, br)] for ar, br in zip(a, b)]


def tokens_for(mb: int):
    inp = [(t * 17 + mb * 29 + 5) % V for t in range(T)]
    tgt = [(t * 13 + mb * 23 + 11) % V for t in range(T)]
    start = 10 if mb == 0 else 12
    msk = [1.0 if t >= start else 0.0 for t in range(T)]
    return inp, tgt, msk


def forward_loss(eps: float = 0.0) -> float:
    emb = make_mat(V, D, 1, mat_val)
    w_lm = make_mat(D, V, 2, mat_val)
    gf = [gamma_val(c, 30) for c in range(D)]

    layers = []
    for l in range(2):
        base = 10 if l == 0 else 20
        g = [gamma_val(c, base + 1) for c in range(D)]
        wg = make_mat(D, F, base + 2, mat_val)
        wu = make_mat(D, F, base + 3, mat_val)
        wd = make_mat(F, D, base + 4, mat_val)

        def pert(rows, cols, s):
            a = make_mat(rows, cols, s, adapter_val)
            if eps != 0.0:
                for r in range(rows):
                    for c in range(cols):
                        a[r][c] += eps * dir_val(r, c, s)
            return a

        ag = pert(D, R, base + 5)
        bg = pert(R, F, base + 6)
        au = pert(D, R, base + 7)
        bu = pert(R, F, base + 8)
        ad = pert(F, R, base + 9)
        bd = pert(R, D, base + 10)
        layers.append((g, wg, wu, wd, ag, bg, au, bu, ad, bd))

    total = 0.0
    for mb in range(2):
        inp, tgt, msk = tokens_for(mb)
        x = [emb[tok][:] for tok in inp]
        for (g, wg, wu, wd, ag, bg, au, bu, ad, bd) in layers:
            xn = rmsnorm(x, g)
            gate = lora_lin(xn, wg, ag, bg)
            up = lora_lin(xn, wu, au, bu)
            act = swiglu(gate, up)
            down = lora_lin(act, wd, ad, bd)
            x = add2(x, down)
        hn = rmsnorm(x, gf)
        logits = mm(hn, w_lm)
        for t in range(T):
            if msk[t] > 0.0:
                row = logits[t]
                mx = max(row)
                lse = mx + math.log(sum(math.exp(v - mx) for v in row))
                total += lse - row[tgt[t]]
    return total / TOTAL_VALID


def main() -> None:
    loss0 = forward_loss(0.0)
    eps = 1e-4
    fd = (forward_loss(eps) - forward_loss(-eps)) / (2.0 * eps)
    print(f"loss = {loss0:.12f}  loss_e4 = {round(loss0 * 10000.0)}")
    print(f"fd_dir_grad = {fd:.12f}  dir_grad_e4 = {round(fd * 10000.0)}")


if __name__ == "__main__":
    main()
