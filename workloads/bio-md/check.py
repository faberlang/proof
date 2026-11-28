"""Correctness of every variant against the float64 reference (gen.py -> DATA/ref.npz).

  check.py --data DIR --out DIR [--json results.json]

Bounds, fixed before the first measurement:

* class f64 (the arithmetic runs in float64 on the float32 file): elementwise
  |x - ref| <= 1e-6 + 1e-6 |ref|  (atol 1e-6, rtol 1e-6).
* class f32 radius of gyration: a sum of N non-negative float32 terms has relative error at most
  N eps/(1 - N eps) (Higham, recursive summation), so Rg = sqrt(S/N) has relative error at most
  N eps / 2 with eps = 2^-24:  |x - ref| <= (N eps / 2) |ref|.
* class f64-QCP RMSD (QCP solvers in float64: MDAnalysis, Numba, the Faber host programs): the same
  derivation as the next bullet with eps = 2^-53; the strict 1e-6 test is also reported
  (`strict_violations`). The QCP value rmsd^2 = 2(E0 - lam)/N cancels two ~N Rg^2 numbers, so
  the float64 solver resolves rmsd only down to ~sqrt(2 C eps64) Rg (about 4e-7 A at Rg = 22 for an
  exactly-zero reference such as frame 0); SVD-based Kabsch (NumPy, the reference) does not.
* class f32 RMSD (QCP / SSE): rmsd^2 = 2 (E0 - lam)/N with E0 = (G1 + G2)/2 ~ N Rg^2 and lam
  the top eigenvalue of the 4x4 key matrix. Both are float32 quantities of size ~E0, so
  each carries an absolute error of ~C eps E0 (C = 64 covers the length-N sums, the
  characteristic-polynomial coefficients and the Newton iteration). That is an error of
  B = 2 C eps Rg^2 in rmsd^2, hence in rmsd itself
  |x - ref| <= sqrt(ref^2 + B) - sqrt(max(ref^2 - B, 0)),  Rg^2 taken per frame from the
  reference. (Near rmsd ~ 0 the bound is sqrt(B): the float32 solver cannot resolve below it.)
* contacts: exact per-pair frame counts against the reference. A pair-frame whose distance is
  within BAND = 4e-6 A of the 8 A cutoff is float32-rounding-ambiguous; a pair may differ from the
  reference by at most its own number of such pair-frames (ref.npz `near`). Those are reported.
  For class f64 contacts the bound is zero.
"""
import argparse
import glob
import json
import os

import numpy as np

EPS32 = 2.0 ** -24
CLASS = {   # (variant, analysis) -> f32; everything else is f64
    ("mdtraj", "rmsd"): "f32", ("mdtraj", "rg"): "f32", ("mdtraj", "contacts"): "f32",
    ("mdanalysis", "contacts"): "f32", ("numpy", "contacts"): "f32",
    ("metal", "rmsd"): "f32", ("metal", "rg"): "f32", ("metal", "contacts"): "f32",
}


QCP64 = {"mdanalysis", "numba", "numba_par", "rust", "clif", "runner"}


def klass(v, a):
    if a == "rmsd" and v in QCP64:
        return "f64qcp"

    return CLASS.get((v, a), "f64")


def check_series(v, a, x, ref, rg_ref, n):
    k = klass(v, a)
    err = np.abs(x - ref)
    strict = 1e-6 + 1e-6 * np.abs(ref)
    if k == "f64":
        allowed = 1e-6 + 1e-6 * np.abs(ref)
    elif a == "rg":
        allowed = (n * EPS32 / 2.0) * np.abs(ref)
    else:
        eps = EPS32 if k == "f32" else 2.0 ** -53
        b = 2.0 * 64 * eps * rg_ref ** 2
        allowed = np.sqrt(ref ** 2 + b) - np.sqrt(np.maximum(ref ** 2 - b, 0.0))
    bad = int(np.sum(~(err <= allowed)))
    return dict(variant=v, analysis=a, cls=k, max_abs=float(np.nanmax(err)),
                max_rel=float(np.nanmax(err / np.maximum(np.abs(ref), 1e-300))),
                max_err_over_bound=float(np.nanmax(err / allowed)), n=len(x), violations=bad, strict_violations=int(np.sum(~(err <= strict))),
                ok=bad == 0)


def check_contacts(v, x, ref, near):
    k = klass(v, "contacts")
    diff = np.abs(x - ref)
    allowed = near if k == "f32" else np.zeros_like(near)
    mism = int(np.sum(diff > 0))
    over = int(np.sum(diff > allowed))
    return dict(variant=v, analysis="contacts", cls=k, pairs=len(x), pairs_mismatch=mism,
                frames_mismatch_total=int(diff.sum()), pairs_over_bound=over,
                near_pairframes_in_ref=int(near.sum()), ok=over == 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json")
    a = ap.parse_args()
    ref = np.load(os.path.join(a.data, "ref.npz"))
    meta = json.load(open(os.path.join(a.data, "meta.json")))
    rows = []
    for path in sorted(glob.glob(os.path.join(a.out, "*.npz"))):
        v = os.path.basename(path)[:-4]
        d = np.load(path)
        if "rmsd" in d:
            rows.append(check_series(v, "rmsd", d["rmsd"], ref["rmsd"], ref["rg"], meta["atoms"]))
        if "rg" in d:
            rows.append(check_series(v, "rg", d["rg"], ref["rg"], ref["rg"], meta["atoms"]))
        if "contacts" in d:
            rows.append(check_contacts(v, d["contacts"], ref["contacts"], ref["near"]))
    for r in rows:
        print("CHECK " + " ".join("%s=%s" % (k, ("%.3g" % val) if isinstance(val, float) else val) for k, val in r.items()))
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
