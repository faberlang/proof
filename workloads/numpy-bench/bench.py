#!/usr/bin/env python3
"""NumPy-style benchmark driver.  Runs on the studio (see README.md): for each case it generates the
deterministic inputs, times the Python variants (natural NumPy plus the expert routes) warm, builds
every Faber variant first and times only the run, and checks each output against a float64 reference.

  bench.py [--cases big-add,matmul,...] [--faber PATH] [--skip-python] [--skip-faber]
           [--only-variants rust,cpu] [--out results/<date>.json] [--faber-reps N]

Timing.  Python variants: one untimed warm-up call (JIT, page faults), then PY_REPS timed calls; the
result is min/median/max.  Faber variants: the program times the compute alone with its own
monotonic clock and prints TIME lines; the first repeat is reported as `first` (process, device
session and JIT start-up land there), the others are the warm sample.  IO (read and decode of the
inputs; for the clif variants the in-program generation) is reported separately and is never part
of the timed region.  Faber builds are done first; their wall time is recorded as `build_s`.
"""
import argparse
import datetime
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check as K  # noqa: E402
import nbcommon as C  # noqa: E402

REPO = os.path.dirname(os.path.dirname(HERE))
WORK = os.environ.get("NB_WORK", "/path/to/lanes/tmp/nb-work")

# Faber variants per case: (name, package dir, how, mode)   how: rust | clif | device:<d>
GENERIC = [("rust", "faber", "rust", None), ("clif", "faber-clif", "clif", None),
           ("device-cpu", "faber", "device:cpu", None), ("device-metal", "faber", "device:metal", None)]
FABER = {
    "big-add": GENERIC,
    "matmul": GENERIC,
    "fused-expr": [("rust", "faber", "rust", "glyph"), ("rust-lane", "faber", "rust", "lane"),
                   ("clif", "faber-clif", "clif", None),
                   ("device-cpu", "faber", "device:cpu", "glyph"), ("device-cpu-lane", "faber", "device:cpu", "lane"),
                   ("device-metal", "faber", "device:metal", "glyph"), ("device-metal-lane", "faber", "device:metal", "lane")],
    # sequential recurrence: no kernel form, so only the compiled host targets
    "ema-reset": [("rust", "faber", "rust", None), ("clif", "faber-clif", "clif", None)],
    # unit B.  device-cpu is not run (see README gap 7: too slow to be informative)
    "where-branch": [("rust", "faber", "rust", "glyph"), ("rust-lane", "faber", "rust", "lane"),
                     ("clif", "faber-clif", "clif", None),
                     ("device-metal", "faber", "device:metal", "glyph"), ("device-metal-lane", "faber", "device:metal", "lane")],
    "particles": [("rust", "faber", "rust", None), ("clif", "faber-clif", "clif", None),
                  ("device-metal", "faber", "device:metal", None)],
    # sequential state machine: no kernel form, so only the compiled host targets
    "hysteresis": [("rust", "faber", "rust", None), ("clif", "faber-clif", "clif", None)],
    "sum-reduce": [("rust", "faber", "rust", "host"), ("clif", "faber-clif", "clif", None),
                   ("device-metal", "faber", "device:metal", "kernel"),
                   ("device-metal-grid", "faber", "device:metal", "grid")],
    # unit C.  rust-list is the clif package (list<f32>, in-program generation) built for the rust target
    "stencil-branch": [("rust", "faber", "rust", None), ("rust-list", "faber-clif", "rust", None),
                       ("clif", "faber-clif", "clif", None), ("device-metal", "faber", "device:metal", None)],
    "sort": [("rust", "faber", "rust", "stmt"), ("rust-expr", "faber", "rust", "expr"),
             ("clif", "faber-clif", "clif", None)],
    "fft": [("rust", "faber", "rust", None), ("rust-list", "faber-clif", "rust", None),
            ("clif", "faber-clif", "clif", None), ("device-metal", "faber", "device:metal", None)],
    "knn": [("rust", "faber", "rust", None), ("rust-list", "faber-clif", "rust", None),
            ("clif", "faber-clif", "clif", None), ("device-metal", "faber", "device:metal", None)],
}
FABER_REPS = {"big-add": 6, "fused-expr": 8, "matmul": 5, "ema-reset": 5, "where-branch": 8, "particles": 5,
              "hysteresis": 5, "sum-reduce": 5, "stencil-branch": 3, "sort": 4, "fft": 6, "knn": 3}
TIMEOUT = {"build": 900, "run": 1500}


def sh(cmd, cwd=None, timeout=600, env=None):
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, p.stdout, p.stderr, time.perf_counter() - t0
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        return -9, out, "TIMEOUT after %ds" % timeout, time.perf_counter() - t0


def load_avg():
    return os.getloadavg()


def write_inputs(case, ref, inp, directory):
    os.makedirs(directory, exist_ok=True)
    for k in ref.FILES:
        path = os.path.join(directory, "%s-%s.f32" % (case, k))
        arr = np.ascontiguousarray(inp[k], dtype="<f4")
        if not (os.path.exists(path) and os.path.getsize(path) == arr.nbytes):
            arr.tofile(path)


def samples_py(out):
    return {k: C.samples_of(np.asarray(v).ravel()) for k, v in out.items()}


def run_python(case, ref, expert, inp, ref64, rec):
    prep = getattr(expert, "prepare", None)
    if prep:
        prep(inp)
    variants = {"numpy": ("", lambda: ref.natural(inp))}
    variants.update(expert.variants(inp))
    for name, (group, fn) in variants.items():
        v = dict(name=name, kind="python", group=group)
        try:
            first, ts, out = C.time_variant(fn, ref.PY_REPS, warmup=1)
            ok, ma, mr = K.check_full(out, ref64, getattr(ref, "TOL", None), getattr(ref, "custom_check", None))
            v.update(status="ok", first_s=first, times_s=ts, stats=C.stats(ts), correct=bool(ok),
                     max_abs=ma, max_rel=mr, samples=samples_py(out))
            if name == "numpy":
                rec["_natural_out"] = out
            elif rec.get("_natural_out"):
                v["bitwise_equal_numpy"] = all(np.array_equal(np.asarray(out[k]), np.asarray(rec["_natural_out"][k]))
                                               for k in out if k in rec["_natural_out"])
        except Exception as e:  # a failing variant is recorded by name, never worked around
            v.update(status="failed: %s: %s" % (type(e).__name__, e))
        rec["variants"].append(v)
        print("  py   %-18s %s" % (name, v["status"] if v["status"] != "ok" else
              "min %.4fs med %.4fs max %.4fs  %s max_abs=%.2g" % (v["stats"]["min"], v["stats"]["median"], v["stats"]["max"], "OK" if v["correct"] else "WRONG", v["max_abs"])), flush=True)


def parse_faber(text, tags):
    io = None
    times = {"TIME": {}, "TIMEN": {}}
    samples = {}
    for line in text.splitlines():
        f = line.strip().split(",")
        if f[0] == "IO" and len(f) == 2:
            io = float(f[1])
        elif f[0] in times and len(f) == 3:
            times[f[0]][int(f[1])] = float(f[2])
        elif f[0] in tags and len(f) == 3:
            samples.setdefault(tags[f[0]], {})[int(f[1])] = float(f[2])
    return io, times, samples


def stage_pkg(src, dst, rewrite=None, reps=None, hook=None):
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    main = os.path.join(dst, "src", "main.fab")
    s = open(main, encoding="utf-8").read()
    for k in sorted((rewrite or {}), key=len, reverse=True):
        s = s.replace(k, rewrite[k])
    if hook and rewrite is not None:
        s = hook(dst, s)
    if reps is not None:
        s = re.sub(r"const int REPS = \d+", "const int REPS = %d" % reps, s)
    open(main, "w", encoding="utf-8").write(s)


def faber_cmd(faber, how, pkg, args):
    if how.startswith("device:"):
        return [faber, "run", "--device", how.split(":")[1], pkg, "--"] + args
    raise ValueError(how)


def run_faber_variant(case, ref, faber, name, pkgdir, how, mode, datadir, reps, ref64, rec, sanity):
    v = dict(name=name, kind="faber", group="", how=how, mode=mode)
    pkg_src = os.path.join(HERE, "cases", case, pkgdir)
    wd = os.path.join(WORK, case, name + ("-sanity" if sanity else ""))
    rewrite = ref.FABER_REWRITE if sanity else None
    args = [datadir, str(reps)] + ([mode] if mode else [])
    pkg = os.path.join(wd, "pkg")
    stage_pkg(pkg_src, pkg, rewrite, reps=reps, hook=getattr(ref, "sanity_source", None))
    env = dict(os.environ)
    if how == "rust":
        rc, out, err, secs = sh([faber, "build", "--target", "rust", "--release", pkg], timeout=TIMEOUT["build"], env=env)
        v["build_s"] = secs
        pname = re.search(r'name = "([^"]+)"', open(os.path.join(pkg, "faber.toml")).read()).group(1)
        exe = os.path.join(pkg, "target", "release", pname)
        if rc != 0 or not os.path.exists(exe):
            v["status"] = "build failed: " + (err.strip().splitlines() or ["?"])[-1][:300]
            v["build_log_tail"] = (out + err)[-1500:]
            return v
        cmd = [exe] + args
    elif how == "clif":
        exe_dir = os.path.join(wd, "clifbin")
        stage_pkg(pkg_src, exe_dir, rewrite, reps=reps)
        rc, out, err, secs = sh([faber, "build", "--target", "clif", "--release", exe_dir], cwd=exe_dir, timeout=TIMEOUT["build"], env=env)
        v["build_s"] = secs
        exe = os.path.join(exe_dir, "clifbin")
        if rc != 0 or not os.path.exists(exe):
            v["status"] = "build failed: " + ((out + err).strip().splitlines() or ["?"])[-1][:300]
            v["build_log_tail"] = (out + err)[-1500:]
            return v
        cmd = [exe]
    else:
        cmd = faber_cmd(faber, how, pkg, args)
    rc, out, err, secs = sh(cmd, timeout=TIMEOUT["run"], env=env)
    v["wall_s"] = secs
    if rc != 0:
        tail = (err.strip().splitlines() or out.strip().splitlines() or ["?"])[-1][:300]
        v["status"] = ("timeout: " if rc == -9 else "run failed (exit %d): " % rc) + tail
        v["run_log_tail"] = (err + out[-500:])[-1500:]
        return v
    io, times, samples = parse_faber(out, ref.FABER_TAGS)
    v["io_s"] = io
    groups = [("", "TIME")] + ([("noreset", "TIMEN")] if times["TIMEN"] else [])
    for group, tag in groups:
        t = [times[tag][k] for k in sorted(times[tag])]
        if len(t) < 2:
            v["status"] = "no timings"
            continue
        key = {"": "main", "noreset": "noreset"}[group]
        v.setdefault("groups", {})[key] = dict(first_s=t[0], times_s=t[1:], stats=C.stats(t[1:]))
    v["samples"] = samples
    ok, ma, mr, n = K.check_samples(samples, ref64, getattr(ref, "TOL", None), getattr(ref, "custom_check", None))
    v.update(status="ok", correct=bool(ok), max_abs=ma, max_rel=mr, n_samples=n)
    if len(samples) > 1:
        v["per_key"] = {}
        for key, got in samples.items():
            g, a, r, _ = K.check_samples({key: got}, ref64, getattr(ref, "TOL", None), getattr(ref, "custom_check", None))
            v["per_key"][key] = dict(correct=bool(g), max_abs=a, max_rel=r)
    return v


def run_faber(case, ref, faber, ref64, datadir, rec, only, sanity_only=False):
    # 1. short runner sanity run (not timed): the MIR runner on a small problem
    sdir = os.path.join(datadir, "sanity")
    sinp = ref.inputs(**ref.SANITY)
    write_inputs(case, ref, sinp, sdir)
    sref64 = ref.reference64(sinp)
    v = run_faber_variant(case, ref, faber, "runner-sanity", "faber", "device:reference", None, sdir, 2, sref64, rec, True)
    ok = v.get("status") == "ok"
    v["note"] = "MIR runner, n=%s; sanity only, not timed" % ref.SANITY
    if ok:
        v.pop("groups", None)
        v.pop("io_s", None)
    if sanity_only:
        rec["variants"].append(v)
        print("  faber runner-sanity %s" % (v["status"] if not ok else ("correct" if v["correct"] else "WRONG")), flush=True)
        return
    rec["variants"].append(v)
    print("  faber %-18s %s" % ("runner-sanity", v["status"] if not ok else ("correct (max_abs %.2g)" % v["max_abs"] if v["correct"] else "WRONG")), flush=True)
    # 2. build, then time each
    for name, pkgdir, how, mode in FABER[case]:
        if only and name not in only:
            continue
        v = run_faber_variant(case, ref, faber, name, pkgdir, how, mode, datadir, FABER_REPS[case], ref64, rec, False)
        rec["variants"].append(v)
        if v["status"] != "ok":
            print("  faber %-18s %s" % (name, v["status"]), flush=True)
            continue
        for g, d in v["groups"].items():
            s = d["stats"]
            print("  faber %-18s %-8s min %.4fs med %.4fs max %.4fs first %.4fs io %.3fs build %s %s max_abs=%.2g" % (
                name, g, s["min"], s["median"], s["max"], d["first_s"], v.get("io_s") or 0, ("%.0fs" % v["build_s"]) if "build_s" in v else "-",
                "OK" if v["correct"] else "WRONG", v["max_abs"]), flush=True)


def environment(faber):
    import numba, numexpr, scipy
    blas = "?"
    try:
        cfg = np.show_config(mode="dicts")
        blas = cfg["Build Dependencies"]["blas"]["name"]
    except Exception:
        pass
    ver = sh([faber, "--version"])[1].strip() or "?"
    git = os.environ.get("NB_COMMIT") or sh(["git", "-C", REPO, "rev-parse", "--short", "HEAD"])[1].strip()
    return dict(date=datetime.datetime.now().isoformat(timespec="seconds"), host=platform.node(), machine=platform.machine(),
                python=platform.python_version(), numpy=np.__version__, numba=numba.__version__, numexpr=numexpr.__version__,
                numexpr_threads=numexpr.get_num_threads(), scipy=scipy.__version__, numpy_blas=blas, faber=ver,
                radix_commit=git, cpus=os.cpu_count(), loadavg_start=load_avg())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=",".join(FABER))
    ap.add_argument("--faber", default=os.path.join(REPO, "target", "release", "faber"))
    ap.add_argument("--skip-python", action="store_true")
    ap.add_argument("--skip-faber", action="store_true")
    ap.add_argument("--sanity-only", action="store_true")
    ap.add_argument("--only-variants", default="")
    ap.add_argument("--merge", action="store_true", help="replace same-named variants in an existing --out file instead of overwriting it")
    ap.add_argument("--out", default=os.path.join(HERE, "results", datetime.date.today().isoformat() + ".json"))
    a = ap.parse_args()
    only = set(filter(None, a.only_variants.split(",")))
    old = json.load(open(a.out)) if a.merge and os.path.exists(a.out) else None
    out = dict(env=environment(a.faber), cases=old["cases"] if old else {})
    for case in a.cases.split(","):
        ref = K.load_case(case)
        expert = K.load_case(case, "expert")
        print("== %s  %s" % (case, ref.FULL), flush=True)
        t0 = time.perf_counter()
        inp = ref.inputs(**ref.FULL)
        write_inputs(case, ref, inp, C.data_dir())
        ref64 = ref.reference64(inp)
        if hasattr(ref, "selfcheck"):
            print("  reference selfcheck:", ref.selfcheck(inp, ref64), flush=True)
        print("  inputs and reference ready in %.1fs" % (time.perf_counter() - t0), flush=True)
        rec = dict(shape=ref.FULL, variants=[], load_start=load_avg(), baselines=expert.BASELINES,
                   group_labels=getattr(ref, "GROUP_LABELS", {}), group_keys=getattr(ref, "GROUP_KEYS", {}))
        if not a.skip_python and not a.sanity_only:
            run_python(case, ref, expert, inp, ref64, rec)
        rec.pop("_natural_out", None)
        if not a.skip_faber:
            del inp
            run_faber(case, ref, a.faber, ref64, C.data_dir(), rec, only, a.sanity_only)
        rec["load_end"] = load_avg()
        if old and case in old["cases"]:
            keep = {v["name"]: v for v in old["cases"][case]["variants"]}
            for v in rec["variants"]:
                keep[v["name"]] = v
            old["cases"][case]["variants"] = list(keep.values())
            rec = old["cases"][case]
        out["cases"][case] = rec
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1, default=float)
    if old:
        old["env"]["merged_at"] = out["env"]["date"]
        out["env"] = old["env"]
    out["env"]["loadavg_end"] = load_avg()
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
