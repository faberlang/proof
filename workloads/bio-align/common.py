"""Shared pieces of the bio-align benchmark: the seeded inputs (the same LCG as src/gen.fab),
BLOSUM62, the affine gap parameters, and the scalar reference.

Affine gap: a gap of length k costs GAP_OPEN + (k - 1) * GAP_EXT (parasail's and Biopython's
convention). Local alignment (Smith-Waterman), integer scores, protein, BLOSUM62.
"""
import sys

ALPHABET = "ARNDCQEGHILKMFPSTWYV"
GAP_OPEN = 11
GAP_EXT = 1
LCG_A, LCG_C, LCG_M = 1103515245, 12345, 2147483648


def blosum62():
    """20 x 20 BLOSUM62 as a list of rows, in ALPHABET order, straight from Biopython."""
    from Bio.Align import substitution_matrices
    m = substitution_matrices.load("BLOSUM62")
    return [[int(m[a][b]) for b in ALPHABET] for a in ALPHABET]


def lcg(s):
    return (s * LCG_A + LCG_C) % LCG_M


def residue(s):
    return (s // 65536) % 20


def random_seq(seed, n):
    out = []
    s = seed
    for _ in range(n):
        s = lcg(s)
        out.append(residue(s))
    return out


def workload_a(n=10000):
    """Two random sequences of length n with an n // 25 residue (400 at 10000) segment of a planted in b."""
    a = random_seq(1, n)
    b = random_seq(2, n)
    s = 7
    frm, to = n * 3 // 10, n * 6 // 10
    for k in range(n // 25):
        s = lcg(s)
        b[to + k] = residue(s) if k % 10 == 9 else a[frm + k]
    return a, b


def workload_b(count=10000):
    """One reference of 300 and `count` queries of 300 (list of lists). Even queries copy the
    reference with 25% of positions replaced; odd queries are random."""
    ref = random_seq(3, 300)
    qs = []
    s = 4
    for k in range(count):
        q = []
        for j in range(300):
            s = lcg(s)
            r = residue(s)
            s = lcg(s)
            u = (s // 65536) % 100
            q.append(r if (k % 2 == 0 and u < 25) or k % 2 == 1 else ref[j])
        qs.append(q)
    return qs, ref


def text(codes):
    return "".join(ALPHABET[c] for c in codes)


def sw_reference(a, b, sub):
    """The scalar reference (the natural pure-Python DP): (score, end_in_a, end_in_b), 1-based
    ends; the end cell is the first of the row-major scan that reaches the maximum."""
    m = len(b)
    h = [0] * (m + 1)
    f = [0] * (m + 1)
    best = bi = bj = 0
    for i in range(1, len(a) + 1):
        row = sub[a[i - 1]]
        diag = left = e = 0
        for j in range(1, m + 1):
            up = h[j]
            e = max(left - GAP_OPEN, e - GAP_EXT)
            fv = max(up - GAP_OPEN, f[j] - GAP_EXT)
            f[j] = fv
            v = max(0, diag + row[b[j - 1]], e, fv)
            h[j] = v
            diag = up
            left = v
            if v > best:
                best, bi, bj = v, i, j
    return best, bi, bj


def log(*a):
    print(*a, file=sys.stderr, flush=True)
