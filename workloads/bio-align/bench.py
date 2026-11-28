#!/usr/bin/env python3
"""Smith-Waterman (affine gap, BLOSUM62, protein) benchmark driver.

  bench.py py <variant> <a|b> [--count N] [--sample K] [--reps R]    one Python variant, JSON line
  bench.py faber <name> <a|b> --bin PATH [--procs P] [--clif-pair BIN4] [--args ...]   one Faber binary
  bench.py all --faber-dir DIR --faber PATH [--out results/DATE.json]   everything (then run check.py on the file)

Timed region: the alignment call(s) only. Inputs are generated and converted to each variant's
native form beforehand; JIT compile (Numba) is a warmup before timing. Every variant is its own
process. `--sample K` (workload b) times only the first K of the pairs and scales linearly;
such a row is flagged `extrapolated` and is not a full run.
"""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time

import common as C

HERE = os.path.dirname(os.path.abspath(__file__))
SUB = None


def sha(scores):
    return hashlib.sha256("\n".join(str(x) for x in scores).encode()).hexdigest()


def stats(times):
    return {"reps": len(times), "min_s": min(times), "median_s": statistics.median(times), "times_s": times}


def cmd_py(args):
    import variants as V
    sub = C.blosum62()
    prep, conv_a, run_a, conv_b, run_b = V.VARIANTS[args.variant]
    ctx = prep(sub)
    rec = {"variant": args.variant, "workload": args.workload, "kind": "python"}
    if args.workload == "a":
        a, b = C.workload_a(args.count)
        x, y = conv_a(ctx, a, b)
        times, res = [], None
        for _ in range(args.reps):
            t0 = time.perf_counter()
            res = run_a(ctx, x, y)
            times.append(time.perf_counter() - t0)
        rec.update(stats(times))
        if isinstance(res, int):                # score only
            rec["score"] = res
            if args.variant == "biopython":     # coordinates need align(): timed once, separate
                t0 = time.perf_counter()
                co = V.coords_biopython_a(ctx, x, y)
                rec["coords_align_s"] = time.perf_counter() - t0
                rec["end"] = [co[1], co[2]]
                assert co[0] == res
        else:
            rec["score"], rec["end"] = res[0], [res[1], res[2]]
    else:
        qs, ref = C.workload_b(args.count)
        k = min(args.sample or args.count, args.count)
        x, y = conv_b(ctx, qs[:k], ref)
        times, res = [], None
        for _ in range(args.reps):
            t0 = time.perf_counter()
            res = run_b(ctx, x, y)
            times.append(time.perf_counter() - t0)
        rec.update(stats(times))
        rec["pairs_timed"] = k
        rec["pairs"] = args.count
        if k < args.count:
            rec["extrapolated"] = True
            for key in ("min_s", "median_s"):
                rec[key + "_measured"] = rec[key]
                rec[key] = rec[key] * args.count / k
        rec["scores"] = [int(s) for s in res]
        rec["scores_sha256"] = sha(rec["scores"])
        rec["score_sum"] = sum(rec["scores"])
    rec["loadavg"] = os.getloadavg()[0]
    print(json.dumps(rec))


def parse_faber(stdout, workload):
    times, scores, hit = [], {}, None
    for line in stdout.splitlines():
        f = line.split()
        if f[:1] == ["TIME"]:
            times.append(float(f[2]))
        elif f[:2] == ["HIT", "a"]:
            hit = [int(f[2]), int(f[3]), int(f[4])]
        elif f[:1] == ["SCORE"]:
            scores[int(f[1])] = int(f[2])
    return times, scores, hit


def cmd_faber(args):
    """One Faber binary. `--procs P` repeats the whole process P times, one timed repeat each
    (the Metal program times itself once per process). `--clif-pair BIN4` is the clif route,
    which cannot read a clock: BIN (1 repeat) and BIN4 (4 repeats) are timed by process wall
    and the difference over 3 is one repeat."""
    cmd = [args.bin] + args.extra
    rec = {"variant": args.name, "workload": args.workload, "kind": "faber"}
    times, last = [], None
    for _ in range(args.procs):
        if args.clif_pair:
            t0 = time.perf_counter(); o1 = subprocess.run(cmd, capture_output=True, text=True); w1 = time.perf_counter() - t0
            t0 = time.perf_counter(); o4 = subprocess.run([args.clif_pair], capture_output=True, text=True); w4 = time.perf_counter() - t0
            if o1.returncode or o4.returncode:
                print(json.dumps(dict(rec, failed=True, stderr=(o1.stderr + o4.stderr)[-1500:]))); return
            times.append((w4 - w1) / 3)
            rec.setdefault("process_wall_1rep_s", []).append(w1)
            rec.setdefault("process_wall_4rep_s", []).append(w4)
            last = o4
        else:
            t0 = time.perf_counter(); o = subprocess.run(cmd, capture_output=True, text=True); wall = time.perf_counter() - t0
            if o.returncode != 0:
                print(json.dumps(dict(rec, failed=True, exit=o.returncode, stderr=o.stderr[-1500:]))); return
            t, _, _ = parse_faber(o.stdout, args.workload)
            times.extend(t)
            rec.setdefault("process_wall_s", []).append(wall)
            last = o
    _, scores, hit = parse_faber(last.stdout, args.workload)
    rec.update(stats(times))
    if args.workload == "a":
        rec["score"], rec["end"] = hit[0], [hit[1], hit[2]]
    else:
        n = len(scores)
        rec["scores"] = [scores[k] for k in range(n)]
        rec["scores_sha256"] = sha(rec["scores"])
        rec["score_sum"] = sum(rec["scores"])
        rec["pairs"] = args.count
        if n < args.count:
            rec["extrapolated"] = True
            rec["pairs_timed"] = n
            for key in ("min_s", "median_s"):
                rec[key + "_measured"] = rec[key]
                rec[key] = rec[key] * args.count / n
    rec["loadavg"] = os.getloadavg()[0]
    print(json.dumps(rec))


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def cmd_all(args):
    me = os.path.abspath(__file__)
    py = sys.executable
    plan = []
    # variant, workload, count, sample, reps
    plan += [("pure", "a", 10000, None, 1), ("numpy", "a", 10000, None, 3), ("biopython", "a", 10000, None, 3),
             ("parasail", "a", 10000, None, 5), ("numba", "a", 10000, None, 3)]
    plan += [("pure", "b", 10000, 40, 1), ("numpy", "b", 10000, 400, 1), ("biopython", "b", 10000, None, 3),
             ("parasail", "b", 10000, None, 5), ("numba", "b", 10000, None, 3), ("numba-par", "b", 10000, None, 3)]
    recs = []
    for v, w, n, sample, reps in ([] if args.skip_python else plan):
        cmd = [py, me, "py", v, w, "--count", str(n), "--reps", str(reps)] + (["--sample", str(sample)] if sample else [])
        C.log("run", " ".join(cmd[2:]))
        r = sh(cmd)
        if r.returncode != 0:
            recs.append({"variant": v, "workload": w, "kind": "python", "failed": True, "stderr": r.stderr[-1500:]})
            C.log("FAILED", v, w, r.stderr[-300:])
        else:
            recs.append(json.loads(r.stdout.strip().splitlines()[-1]))
    d, F = args.faber_dir, args.faber
    mdir = os.path.join(HERE, "metal")
    fv = [  # name, workload, bin, extra args, procs, clif pair
        ("faber rust", "a", d + "/rust_a", [], 3, None),
        ("faber rust", "b", d + "/rust_b", [], 3, None),
        ("faber rust (per-query lists)", "b", d + "/rust_bs", [], 3, None),
        ("faber clif", "a", d + "/clif_a1", [], 3, d + "/clif_a4"),
        ("faber clif", "b", d + "/clif_b1", [], 3, d + "/clif_b4"),
        ("faber clif (per-query lists)", "b", d + "/clif_bs1", [], 3, d + "/clif_bs4"),
        ("faber metal (wavefront)", "b", F, ["run", "--device", "metal", mdir], 3, None),
        ("faber runner", "a", F, ["run", os.path.join(HERE, "src", "runner_a.fab")], 1, None),
        ("faber runner", "b", F, ["run", os.path.join(HERE, "src", "runner_b40.fab")], 1, None),
    ]
    for name, w, binpath, extra, procs, pair in fv:
        cmd = [py, me, "faber", name, w, "--bin", binpath, "--procs", str(procs)] + (["--clif-pair", pair] if pair else []) + ["--args"] + extra
        C.log("run", name, w)
        r = sh(cmd)
        recs.append(json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 and r.stdout.strip() else
                   {"variant": name, "workload": w, "kind": "faber", "failed": True, "stderr": r.stderr[-1500:]})
        json.dump({"date": time.strftime("%Y-%m-%d"), "host": os.uname().nodename, "records": recs}, open(args.out, "w"))
    json.dump({"date": time.strftime("%Y-%m-%d"), "host": os.uname().nodename, "records": recs}, open(args.out, "w"))
    C.log("wrote", args.out)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("py")
    p.add_argument("variant"); p.add_argument("workload", choices="ab")
    p.add_argument("--count", type=int, default=10000); p.add_argument("--sample", type=int); p.add_argument("--reps", type=int, default=3)
    p.set_defaults(fn=cmd_py)
    p = sp.add_parser("faber")
    p.add_argument("name"); p.add_argument("workload", choices="ab"); p.add_argument("--bin", required=True)
    p.add_argument("--count", type=int, default=10000); p.add_argument("--procs", type=int, default=1)
    p.add_argument("--clif-pair")
    p.add_argument("--args", dest="extra", nargs=argparse.REMAINDER, default=[])
    p.set_defaults(fn=cmd_faber)
    p = sp.add_parser("all")
    p.add_argument("--faber-dir", required=True, help="directory with the binaries from build.sh")
    p.add_argument("--faber", required=True, help="the faber binary (runner and Metal runs)")
    p.add_argument("--skip-python", action="store_true")
    p.add_argument("--out", default=os.path.join(HERE, "results", time.strftime("%Y-%m-%d") + ".json"))
    p.set_defaults(fn=cmd_all)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
