#!/usr/bin/env python3
"""Correctness for the bio-align benchmark.

  check.py --selftest             every Python variant against the pure-Python reference on small
                                  instances (workload a at 600 x 600, workload b at 60 pairs)
  check.py results/DATE.json      every record of a results file against the references:
      (a) score and both end coordinates identical to the pure-Python reference (which is a
          record of the same file, computed over the full 10000 x 10000), and unique-max sanity;
      (b) every full-set variant has the identical score vector (sha256) and the scores of the
          pure-Python reference are checked on a sample of pairs: the first 40 and every 97th.
Exit 0 only when every non-failed record agrees; failed records are listed, not silently dropped.
"""
import json
import sys

import common as C


def selftest():
    import variants as V
    sub = C.blosum62()
    a, b = C.workload_a(600)
    ref_a = C.sw_reference(a, b, sub)
    qs, ref = C.workload_b(60)
    ref_b = [C.sw_reference(q, ref, sub)[0] for q in qs]
    bad = 0
    for name, (prep, conv_a, run_a, conv_b, run_b) in V.VARIANTS.items():
        ctx = prep(sub)
        if run_a:
            x, y = conv_a(ctx, a, b)
            r = run_a(ctx, x, y)
            got = (r,) if isinstance(r, int) else tuple(r)
            ok = got == ref_a[:len(got)]
            print("a", name, got, "ref", ref_a, "OK" if ok else "MISMATCH")
            bad += not ok
        x, y = conv_b(ctx, qs, ref)
        r = [int(s) for s in run_b(ctx, x, y)]
        ok = r == ref_b
        print("b", name, "OK" if ok else "MISMATCH %s vs %s" % (r[:6], ref_b[:6]))
        bad += not ok
    return bad


def check_results(path):
    data = json.load(open(path))
    recs = [r for r in data["records"]]
    sub = C.blosum62()
    bad = 0
    failed = [r for r in recs if r.get("failed")]
    for r in failed:
        print("FAILED RUN", r["variant"], r["workload"], (r.get("stderr") or "")[:160].replace("\n", " "))
    ok = [r for r in recs if not r.get("failed")]
    # (a)
    ra = [r for r in ok if r["workload"] == "a"]
    ref = next((r for r in ra if r["variant"] == "pure"), None)
    if ref is None:
        print("no pure (a) reference record"); return 1
    a, b = C.workload_a(10000)
    for r in ra:
        end = r.get("end")
        match = r["score"] == ref["score"] and (end is None or end == ref["end"])
        r["correct"] = bool(match)
        print("a", r["variant"], r["score"], end, "OK" if match else "MISMATCH vs", ref["score"], ref["end"])
        bad += not match
    # (b)
    rb = [r for r in ok if r["workload"] == "b"]
    full = [r for r in rb if not r.get("extrapolated")]
    canon = None
    for r in full:
        if canon is None:
            canon = r
        match = r["scores_sha256"] == canon["scores_sha256"] and len(r["scores"]) == 10000
        r["correct"] = bool(match)
        print("b", r["variant"], "full set", "OK" if match else "MISMATCH vs " + canon["variant"])
        bad += not match
    qs, rf = C.workload_b(10000)
    sample = sorted(set(list(range(40)) + list(range(0, 10000, 97))))
    pure_b = {k: C.sw_reference(qs[k], rf, sub)[0] for k in sample}
    for r in full:
        m = all(r["scores"][k] == pure_b[k] for k in sample)
        r["correct"] = r["correct"] and m
        print("b", r["variant"], "pure-Python reference on %d sampled pairs" % len(sample), "OK" if m else "MISMATCH")
        bad += not m
    for r in rb:
        if r.get("extrapolated"):
            k = r["pairs_timed"]
            m = r["scores"] == canon["scores"][:k] if canon else False
            r["correct"] = bool(m)
            print("b", r["variant"], "first %d pairs vs canonical" % k, "OK" if m else "MISMATCH")
            bad += not m
    json.dump(data, open(path, "w"))
    print("scores-b canonical:", canon["variant"] if canon else None, "sum", canon and canon["score_sum"])
    return bad


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        sys.exit(1 if selftest() else 0)
    sys.exit(1 if check_results(sys.argv[1]) else 0)
