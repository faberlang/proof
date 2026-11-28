#!/usr/bin/env python3
"""Markdown tables from a results JSON (after check.py has stamped `correct` on the records).

  report.py results/DATE.json
Time is the minimum over the repeats (the studio is shared and loaded: min is the least
contaminated). `vs pure` = pure_time / time; `vs parasail` = parasail_time / time (below 1 is
slower than parasail). Rows marked * are extrapolated from a sample of pairs."""
import json
import sys

ORDER = ["pure", "numpy", "biopython", "parasail", "numba", "numba-par",
         "faber rust", "faber rust (per-query lists)", "faber clif", "faber clif (per-query lists)",
         "faber metal (wavefront)", "faber runner"]
CELLS = {"a": 10000 * 10000, "b": 10000 * 300 * 300}


def fmt_t(s):
    return "%.3f s" % s if s < 100 else "%.0f s" % s


def main(path):
    data = json.load(open(path))
    recs = data["records"]
    for w, title in (("a", "(a) one pair, 10000 x 10000 (100 M cells)"), ("b", "(b) 10000 pairs of 300 x 300 (900 M cells)")):
        rows = {r["variant"]: r for r in recs if r["workload"] == w}
        pure = rows.get("pure")
        para = rows.get("parasail")
        print("\n### " + title + "\n")
        print("| variant | time (min of reps) | Gcells/s | vs pure Python | vs parasail | correct |")
        print("|---|---:|---:|---:|---:|---|")
        for v in ORDER + sorted(set(rows) - set(ORDER)):
            r = rows.get(v)
            if r is None:
                continue
            if r.get("failed"):
                print("| %s | FAILED | | | | %s |" % (v, (r.get("stderr") or "").strip().splitlines()[-1][:80] if r.get("stderr") else ""))
                continue
            t = r["min_s"]
            star = "*" if r.get("extrapolated") else ""
            vp = "%.1fx" % (pure["min_s"] / t) if pure else ""
            vs = "%.2fx" % (para["min_s"] / t) if para else ""
            ok = {True: "exact", False: "MISMATCH", None: "unchecked"}[r.get("correct")]
            print("| %s%s | %s%s | %.3f | %s | %s | %s |" % (v, " (%d pairs timed)" % r["pairs_timed"] if star else "", fmt_t(t), star, CELLS[w] / t / 1e9, vp, vs, ok))
    fails = [r for r in recs if r.get("failed")]
    print("\nloadavg at the start of each run (1 min): " + ", ".join("%s/%s %.0f" % (r["variant"], r["workload"], r.get("loadavg", -1)) for r in recs if "loadavg" in r))


if __name__ == "__main__":
    main(sys.argv[1])
