"""Turn bench.log + check.json into the results table and results/<date>.json.

  report.py --log bench.log --check check.json --out results/2026-10-28.json [--failures failures.json]

Speedups are median(numpy) / median(variant) and median(best expert) / median(variant), where the
best expert is the faster of MDAnalysis and MDTraj on that analysis (> 1 means the variant is
faster). Times are the median of the timed repeats; min is in the JSON.
"""
import argparse
import json
import re
import sys

ANALYSES = ["rmsd", "rg", "contacts"]
ORDER = ["numpy", "mdanalysis", "mdtraj", "numba", "numba_par", "rust", "metal"]
EXPERTS = ["mdanalysis", "mdtraj"]


def kv(line):
    return dict(re.findall(r"(\w+)=(\S+)", line))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--check", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--failures")
    a = ap.parse_args()
    res, setup, env = {}, [], []
    for line in open(a.log):
        if line.startswith("RESULT"):
            d = kv(line)
            res[(d["variant"], d["analysis"])] = dict(median=float(d["median_s"]), min=float(d["min_s"]),
                                                      n=int(d["n"]), first=float(d["first_s"]))
        elif line.startswith("SETUP"):
            setup.append(kv(line))
        elif line.startswith(("HOST", "DATE", "LOAD", "INTEGRITY")):
            env.append(line.strip())
    chk = {(c["variant"], c["analysis"]): c for c in json.load(open(a.check))}
    rows = []
    for an in ANALYSES:
        np_t = res[("numpy", an)]["median"]
        ex = min(res[(v, an)]["median"] for v in EXPERTS)
        for v in ORDER:
            if (v, an) not in res:
                continue
            r = res[(v, an)]
            c = chk.get((v, an), {})
            ok = c.get("ok")
            detail = ""
            if an == "contacts":
                detail = "pairs mismatching %s (over bound %s)" % (c.get("pairs_mismatch"), c.get("pairs_over_bound"))
            else:
                detail = "max abs err %.2g, %s of %s over bound" % (c.get("max_abs", float("nan")), c.get("violations"), c.get("n"))
            rows.append(dict(analysis=an, variant=v, median_s=r["median"], min_s=r["min"], first_s=r["first"], n=r["n"],
                             vs_numpy=np_t / r["median"], vs_best_expert=ex / r["median"], correct=ok,
                             cls=c.get("cls"), detail=detail))
    failures = json.load(open(a.failures)) if a.failures else []
    json.dump(dict(env=env, setup=setup, rows=rows, failures=failures, check=list(chk.values())), open(a.out, "w"), indent=1)
    for an in ANALYSES:
        print("\n### " + an)
        print("| variant | median s | min s | vs NumPy | vs best expert | correct | note |")
        print("|---|---|---|---|---|---|---|")
        for r in rows:
            if r["analysis"] == an:
                print("| %s | %.4g | %.4g | %.3gx | %.3gx | %s (%s) | %s |" % (
                    r["variant"], r["median_s"], r["min_s"], r["vs_numpy"], r["vs_best_expert"],
                    "yes" if r["correct"] else "NO", r["cls"], r["detail"]))


if __name__ == "__main__":
    main()
