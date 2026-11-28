#!/usr/bin/env python3
"""Markdown tables from results/<date>.json:  report.py results/<date>.json

One row per variant and timing group.  Time is the median of the warm runs (min-max beside it);
"x vs numpy" and "x vs expert" are baseline median / variant median, so above 1 means faster
than the baseline.  IO is read-and-decode (Faber) or in-program generation (clif)."""
import json
import sys


def rows_of(case):
    base = case["baselines"]
    meds = {}
    rows = []
    for v in case["variants"]:
        if v["kind"] == "python" and v.get("stats"):
            meds[(v["group"], v["name"])] = v["stats"]["median"]
    for v in case["variants"]:
        if v["name"] == "runner-sanity":
            continue
        if v["kind"] == "python":
            if not v.get("stats"):
                rows.append((v["group"], v["name"], v["status"], None, None, None, None, "", ""))
                continue
            rows.append((v["group"], v["name"], v["stats"], v["first_s"], None, v["correct"], v["max_abs"], v["kind"], ""))
        else:
            if v["status"] != "ok":
                rows.append(("", v["name"], v["status"], None, None, None, None, "", ""))
                continue
            for g, d in v["groups"].items():
                gg = "" if g == "main" else g
                nm = v["name"] + ("-" + case.get("group_labels", {}).get(g, g) if g != "main" else "")
                ok, ma = v["correct"], v["max_abs"]
                pk = v.get("per_key", {}).get(case.get("group_keys", {}).get(g))
                if pk:
                    ok, ma = pk["correct"], pk["max_abs"]
                rows.append((gg, nm, d["stats"], d["first_s"], v.get("io_s"), ok, ma, "faber", ""))
    return rows, base, meds


def fmt_t(s):
    return "%.4g ms" % (s * 1e3) if s < 1 else "%.3g s" % s


def table(case):
    rows, base, meds = rows_of(case)
    out = ["| variant | median (min-max) | first | IO | x vs numpy | x vs expert | correct (max abs err) |", "|---|---|---|---|---|---|---|"]
    for group, name, st, first, io, ok, ma, kind, _ in rows:
        if isinstance(st, str):
            out.append("| %s | %s | | | | | |" % (name, st))
            continue
        nat, exp = base.get(group, (None, None))
        med = st["median"]
        def base_med(name):        # a group without its own python variants (sum-reduce f64acc) uses the main one
            return meds.get((group, name), meds.get(("", name))) if name else None
        vs_n = ("%.3g" % (base_med(nat) / med)) if base_med(nat) else "-"
        vs_e = ("%.3g" % (base_med(exp) / med)) if base_med(exp) else "-"
        out.append("| %s | %s (%s-%s) | %s | %s | %s | %s | %s (%.2g) |" % (
            name, fmt_t(med), fmt_t(st["min"]), fmt_t(st["max"]), fmt_t(first) if first is not None else "-",
            fmt_t(io) if io is not None else "-", vs_n, vs_e, "yes" if ok else "NO", ma))
    return "\n".join(out)


def main():
    res = json.load(open(sys.argv[1]))
    e = res["env"]
    print("<!-- %s; load average at start %s -->" % (e["date"], [round(x, 1) for x in e["loadavg_start"]]))
    for name, case in res["cases"].items():
        print("\n### %s %s  (load avg start %s, end %s)\n" % (name, case["shape"], [round(x, 1) for x in case["load_start"]], [round(x, 1) for x in case["load_end"]]))
        print(table(case))
        san = [v for v in case["variants"] if v["name"] == "runner-sanity"]
        for v in san:
            print("\nrunner sanity: %s" % (("correct" if v.get("correct") else "WRONG") if v["status"] == "ok" else v["status"]))


if __name__ == "__main__":
    main()
