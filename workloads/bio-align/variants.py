"""The Python variants. Each `prep_*` builds what the variant needs outside the timed region
(inputs in the variant's own native form, JIT warmup); each `run_*` is the timed region and
returns the result. Workload (a) returns (score, end_in_a, end_in_b); workload (b) returns
the list of scores."""
import numpy as np

import common as C


# --- pure Python -------------------------------------------------------------------------

def prep_pure(sub):
    return {"sub": sub}


def run_pure_a(ctx, a, b):
    return C.sw_reference(a, b, ctx["sub"])


def run_pure_b(ctx, qs, ref):
    return [C.sw_reference(q, ref, ctx["sub"])[0] for q in qs]


# --- NumPy, anti-diagonal ----------------------------------------------------------------

def prep_numpy(sub):
    return {"S": np.array(sub, dtype=np.int32).ravel()}


def sw_numpy(a20, brev, n, m, S):
    """Anti-diagonal affine SW over int32 arrays indexed by the query position i. a20 is the
    query times 20, brev the reversed reference. Returns (score, end_i, end_j)."""
    OPEN, EXT = C.GAP_OPEN, C.GAP_EXT
    H = [np.zeros(n + 2, np.int32) for _ in range(3)]       # diagonals d, d-1, d-2 rotate
    E = [np.zeros(n + 2, np.int32) for _ in range(2)]
    F = [np.zeros(n + 2, np.int32) for _ in range(2)]
    best = bi = bj = 0
    for d in range(2, n + m + 1):
        lo = max(1, d - m)
        hi = min(n, d - 1)
        h1, h2, h0 = H[(d - 1) % 3], H[(d - 2) % 3], H[d % 3]
        e1, e0 = E[(d - 1) % 2], E[d % 2]
        f1, f0 = F[(d - 1) % 2], F[d % 2]
        s = S[a20[lo - 1:hi] + brev[m - d + lo:m - d + hi + 1]]
        en = np.maximum(h1[lo:hi + 1] - OPEN, e1[lo:hi + 1] - EXT)
        fn = np.maximum(h1[lo - 1:hi] - OPEN, f1[lo - 1:hi] - EXT)
        hn = h2[lo - 1:hi] + s
        np.maximum(hn, en, out=hn)
        np.maximum(hn, fn, out=hn)
        np.maximum(hn, 0, out=hn)
        h0[lo:hi + 1] = hn
        e0[lo:hi + 1] = en
        f0[lo:hi + 1] = fn
        mx = int(hn.max())
        if mx > best:
            best = mx
            bi = lo + int(hn.argmax())
            bj = d - bi
    return best, bi, bj


def conv_numpy_a(ctx, a, b):
    return np.array(a, dtype=np.int32) * 20, np.array(b[::-1], dtype=np.int32)


def conv_numpy_b(ctx, qs, ref):
    return [np.array(q, dtype=np.int32) * 20 for q in qs], np.array(ref[::-1], dtype=np.int32)


def run_numpy_a(ctx, a20, brev):
    return sw_numpy(a20, brev, len(a20), len(brev), ctx["S"])


def run_numpy_b(ctx, qs, brev):
    return [sw_numpy(q, brev, len(q), len(brev), ctx["S"])[0] for q in qs]


# --- Biopython PairwiseAligner (C) ------------------------------------------------------

def prep_biopython(sub):
    from Bio.Align import PairwiseAligner, substitution_matrices
    al = PairwiseAligner()
    al.mode = "local"
    al.substitution_matrix = substitution_matrices.load("BLOSUM62")
    al.open_gap_score = -C.GAP_OPEN
    al.extend_gap_score = -C.GAP_EXT
    return {"al": al}


def conv_text_a(ctx, a, b):
    return C.text(a), C.text(b)


def conv_text_b(ctx, qs, ref):
    return [C.text(q) for q in qs], C.text(ref)


def run_biopython_a(ctx, a, b):
    """Score only (aligner.score); end coordinates need align(), timed separately below."""
    return int(ctx["al"].score(a, b))


def coords_biopython_a(ctx, a, b):
    aln = ctx["al"].align(a, b)[0]
    ab = aln.aligned
    return int(aln.score), int(ab[0][-1][1]), int(ab[1][-1][1])


def run_biopython_b(ctx, qs, ref):
    al = ctx["al"]
    return [int(al.score(q, ref)) for q in qs]


# --- parasail (SIMD, striped) -----------------------------------------------------------

def prep_parasail(sub):
    import parasail
    return {"p": parasail}


def run_parasail_a(ctx, a, b):
    p = ctx["p"]
    r = p.sw_striped_16(a, b, C.GAP_OPEN, C.GAP_EXT, p.blosum62)
    return int(r.score), int(r.end_query) + 1, int(r.end_ref) + 1


def run_parasail_b(ctx, qs, ref):
    """The reference is the profile (the striped query), each query streams past it: the
    parasail idiom for one-vs-many."""
    p = ctx["p"]
    prof = p.profile_create_16(ref, p.blosum62)
    return [int(p.sw_striped_profile_16(prof, q, C.GAP_OPEN, C.GAP_EXT).score) for q in qs]


# --- Numba ------------------------------------------------------------------------------

def _numba_kernels():
    from numba import njit, prange

    @njit(cache=False)
    def sw(a, a0, n, b, m, S, h, f):
        for j in range(m + 1):
            h[j] = 0
            f[j] = 0
        best = 0
        bi = 0
        bj = 0
        for i in range(1, n + 1):
            row = a[a0 + i - 1] * 20
            diag = 0
            left = 0
            e = 0
            for j in range(1, m + 1):
                up = h[j]
                e = max(left - 11, e - 1)
                fv = max(up - 11, f[j] - 1)
                f[j] = fv
                v = max(max(diag + S[row + b[j - 1]], e), max(fv, 0))
                h[j] = v
                diag = up
                left = v
                if v > best:
                    best = v
                    bi = i
                    bj = j
        return best, bi, bj

    @njit(cache=False)
    def many(q, count, b, m, S, out):
        h = np.zeros(m + 1, np.int32)
        f = np.zeros(m + 1, np.int32)
        for k in range(count):
            out[k] = sw(q, k * 300, 300, b, m, S, h, f)[0]

    @njit(cache=False, parallel=True)
    def many_par(q, count, b, m, S, out):
        for k in prange(count):
            h = np.zeros(m + 1, np.int32)
            f = np.zeros(m + 1, np.int32)
            out[k] = sw(q, k * 300, 300, b, m, S, h, f)[0]

    return sw, many, many_par


def prep_numba(sub):
    sw, many, many_par = _numba_kernels()
    ctx = {"sw": sw, "many": many, "many_par": many_par, "S": np.array(sub, dtype=np.int32).ravel()}
    # warmup (JIT compile) outside the timed region
    z = np.zeros(300, np.int32)
    h = np.zeros(301, np.int32)
    sw(z, 0, 300, z, 300, ctx["S"], h, h.copy())
    out = np.zeros(2, np.int32)
    many(np.zeros(600, np.int32), 2, z, 300, ctx["S"], out)
    many_par(np.zeros(600, np.int32), 2, z, 300, ctx["S"], out)
    return ctx


def conv_numba_a(ctx, a, b):
    return np.array(a, dtype=np.int32), np.array(b, dtype=np.int32)


def conv_numba_b(ctx, qs, ref):
    return np.array([x for s in qs for x in s], dtype=np.int32), np.array(ref, dtype=np.int32)


def run_numba_a(ctx, an, bn):
    h = np.zeros(len(bn) + 1, np.int32)
    f = np.zeros(len(bn) + 1, np.int32)
    r = ctx["sw"](an, 0, len(an), bn, len(bn), ctx["S"], h, f)
    return int(r[0]), int(r[1]), int(r[2])


def run_numba_b(ctx, q, ref):
    out = np.zeros(len(q) // 300, np.int32)
    ctx["many"](q, len(out), ref, len(ref), ctx["S"], out)
    return [int(x) for x in out]


def run_numba_par_b(ctx, q, ref):
    out = np.zeros(len(q) // 300, np.int32)
    ctx["many_par"](q, len(out), ref, len(ref), ctx["S"], out)
    return [int(x) for x in out]


def _id(ctx, x, y):
    return x, y


# name -> (prep, conv_a, run_a, conv_b, run_b)
VARIANTS = {
    "pure": (prep_pure, _id, run_pure_a, _id, run_pure_b),
    "numpy": (prep_numpy, conv_numpy_a, run_numpy_a, conv_numpy_b, run_numpy_b),
    "biopython": (prep_biopython, conv_text_a, run_biopython_a, conv_text_b, run_biopython_b),
    "parasail": (prep_parasail, conv_text_a, run_parasail_a, conv_text_b, run_parasail_b),
    "numba": (prep_numba, conv_numba_a, run_numba_a, conv_numba_b, run_numba_b),
    "numba-par": (prep_numba, None, None, conv_numba_b, run_numba_par_b),
}
