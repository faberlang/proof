#!/usr/bin/env python3
"""Output verification for the NumPy-style benchmark.

Float outputs are compared with the repo tolerance (atol 1e-6, rtol 1e-6) against a float64 NumPy
reference; the maximum absolute and relative error is printed.  A Python variant is checked on its
whole output; a Faber variant on the samples it prints (nbcommon.sample_indices: head, tail, strided,
hashed positions).  Integer outputs would be compared exactly (none in the current cases).

  check.py results/<date>.json [--case NAME]     re-verify stored samples against a fresh reference
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nbcommon as C  # noqa: E402


def load_case(name, part="ref"):
    path = os.path.join(HERE, "cases", name, part + ".py")
    spec = importlib.util.spec_from_file_location("nb_%s_%s" % (name.replace("-", "_"), part), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def is_integer(arr):
    return np.issubdtype(np.asarray(arr).dtype, np.integer)


def check_full(output, ref64, tol=None, custom=None):
    """{key: array} against {key: float64 array}: (ok, max_abs, max_rel) over all keys present.
    `custom(key, {flat index: value})` replaces the comparison for a key (knn); it returns
    (ok, n_bad, n_checked, n_differs) and those two counts stand in for max_abs and max_rel."""
    ok, ma, mr = True, 0.0, 0.0
    for k, v in output.items():
        r = ref64[k]
        if custom and k == "idx":
            g, bad, _, diff = custom(k, dict(enumerate(np.asarray(v).ravel().tolist())))
            ok &= g
            ma, mr = max(ma, float(bad)), max(mr, float(diff))
            continue
        if is_integer(v):
            good = bool(np.array_equal(np.asarray(v), np.asarray(r)))
            ok &= good
            continue
        g, a, rel = C.compare_full(v, r, tol)
        ok &= g
        ma, mr = max(ma, a), max(mr, rel)
    return ok, ma, mr


def check_samples(samples, ref64, tol=None, custom=None):
    """{output key: {index: value}} against the float64 reference: (ok, max_abs, max_rel, n)."""
    ok, ma, mr, n = bool(samples), 0.0, 0.0, 0
    for key, got in samples.items():
        if custom and key == "idx":
            g, bad, chk, diff = custom(key, {int(i): v for i, v in got.items()})
            ok &= g
            ma, mr, n = max(ma, float(bad)), max(mr, float(diff)), n + chk
            continue
        g, a, rel, c = C.compare_samples({int(i): v for i, v in got.items()}, ref64[key].ravel(), tol)
        ok &= g
        ma, mr, n = max(ma, a), max(mr, rel), n + c
    return ok, ma, mr, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--case")
    a = ap.parse_args()
    res = json.load(open(a.results))
    bad = 0
    for name, case in res["cases"].items():
        if a.case and name != a.case:
            continue
        ref = load_case(name)
        inp = ref.inputs(**ref.FULL)
        ref64 = ref.reference64(inp)
        print("== %s" % name)
        if hasattr(ref, "selfcheck"):
            print("  reference selfcheck (pure Python f64 prefix == numba f64): %s" % ("PASS" if ref.selfcheck(inp, ref64) else "FAIL"))
        small = None
        for v in case["variants"]:
            if not v.get("samples"):
                print("  %-28s %s" % (v["name"], v.get("status", "no samples")))
                continue
            want = ref64
            if v["name"] == "runner-sanity":      # the short runner run is a smaller problem
                small = small or ref.reference64(ref.inputs(**ref.SANITY))
                want = small
            g, ma, mr, n = check_samples(v["samples"], want, getattr(ref, "TOL", None), getattr(ref, "custom_check", None))
            print("  %-28s %s  max_abs=%.3g max_rel=%.3g (%d samples)" % (v["name"], "PASS" if g else "FAIL", ma, mr, n))
            bad += not g
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
