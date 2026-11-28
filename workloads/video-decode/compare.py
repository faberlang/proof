#!/usr/bin/env python3
"""Video-decode comparison: a decoder's PNM output against golden/checksums.txt.

usage: compare.py [--decoder CMD] [--only SUBSTR] [--check-golden]
       compare.py --faber PATH [--targets runner,rust,...] [--variants package,flat,embedded]
                  [--only SUBSTR] [--timeout SECONDS] [--release] [--keep] [--json PATH]
                  [--all-embedded]
       compare.py --faber PATH --bench [--only SUBSTR] [--targets runner,rust,clif] [--runs N] [--release]

CMD (default: python3 reference/jpeg.py) is run as `CMD <vector.jpg>` and must write the
decoded P6/P5 file to stdout. Each vector's SHA-256 is compared byte for byte with the
golden row (no tolerance). On a mismatch, when `djpeg` is on PATH, the first differing
byte is reported as (row, column, channel) against `djpeg -dct int -nosmooth -pnm`.
--check-golden instead re-runs djpeg over every vector and checks the golden rows still
hold (use after a libjpeg-turbo upgrade). Exits nonzero on any mismatch. Standard library
only. The Faber port plugs in as --decoder 'faber run workloads/video-decode --'.

--faber PATH runs the Faber decoder (src/) on each host target, in temporary copies, and
compares every vector's output byte for byte (SHA-256 and size) with the golden row. A
mismatch is reported with the first differing pixel against djpeg when djpeg is on PATH.
Variants:
  package   the package as written: reads the .jpg with norma:fs, writes the PNM with
            norma:console (needs the fs and stdio leaves)
  flat      the same modules concatenated into one file (imports and module qualifiers
            removed); for targets that cannot yet compile cross-module code
  embedded  the flat source with a main that embeds one vector at build time (`embed`)
            and prints the PNM as decimal byte values, 32 per line, for targets without file or byte-stdout
            leaves; one build per (vector, target), so only a short vector list
--release builds and runs the release profile where the target has one: `rust` and
`clif` with `faber build --release`.
Run it where `faber` is built (the studio, through studio-exec); needs each target's
toolchain on PATH (node, go, cargo, clang, python3).
"""

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
VECTORS = os.path.join(HERE, "vectors")
DEFAULT_DECODER = "%s %s" % (sys.executable, os.path.join(HERE, "reference", "jpeg.py"))


def golden():
    rows = {}
    with open(os.path.join(HERE, "golden", "checksums.txt")) as handle:
        for line in handle:
            if line.startswith("#") or not line.strip():
                continue
            digest, size, name = line.split()
            rows[name] = (digest, int(size))
    return rows


def djpeg(path):
    return subprocess.run(["djpeg", "-dct", "int", "-nosmooth", "-pnm", path],
                          stdout=subprocess.PIPE, check=True).stdout


def first_difference(got, want):
    header_end = 0
    for _ in range(3):                      # magic, "W H", maxval
        header_end = want.index(b"\n", header_end) + 1
    magic, dims = want.split(b"\n", 2)[:2]
    width = int(dims.split()[0])
    channels = 3 if magic == b"P6" else 1
    for i in range(min(len(got), len(want))):
        if got[i] != want[i]:
            if i < header_end:
                return "header byte %d" % i
            p = i - header_end
            return "row %d col %d chan %d: got %d want %d" % (
                p // (width * channels), p // channels % width, p % channels, got[i], want[i])
    return "length differs: got %d want %d" % (len(got), len(want))


# ------------------------------------------------------------------ Faber decoder

FABER_TARGETS = ["runner", "rust", "go", "ts", "python", "clif", "wasm"]
MODULES = ["util", "bits", "huffman", "idct", "color", "jpeg"]
# the `embedded` variant builds one program per vector; keep the list short
EMBED_DEFAULT = ["02_16x16_444_q75", "06_33x17_420_q95", "07_33x17_gray_q75",
                 "10_64x64_420_q75_rst1b", "11_65x49_422_q75_rst2", "16_641x479_420_q75"]
EMBEDDED_MAIN = """
const list<b8> DATA = embed "vector.jpg"

fn number_line(list<saturating<u8>> d, int lo, int hi) → string {
    mut string s ← ""
    for range lo‥hi let i {
        let int v ← d[i] ↦ int
        s ← s + "§"(v) + " "
    }
    return s
}

main {
    let list<saturating<u8>> pnm ← decode_to_samples(DATA)
    let int n ← pnm.length()
    mut int i ← 0
    while i ≺ n {
        let int hi ← i + 32 ≻ n ✓ n ✗ i + 32
        print number_line(pnm, i, hi)
        i ← i + 32
    }
}
"""


BENCH_MAIN = """
const list<b8> DATA = embed "vector.jpg"

# chunked: llvm-host overflows the stack in a long list-reading loop (GAPS.md, G12)
fn fold(list<saturating<u8>> d, int lo, int hi, int acc) → int {
    mut int a ← acc
    for range lo‥hi let i {
        a ← (a * 31 + (d[i] ↦ int)) % 1000000007
    }
    return a
}

main {
    let list<saturating<u8>> pnm ← decode_to_samples(DATA)
    let int n ← pnm.length()
    mut int acc ← 0
    mut int lo ← 0
    while lo ≺ n {
        let int hi ← lo + 4096 ≻ n ✓ n ✗ lo + 4096
        acc ← fold(pnm, lo, hi, acc)
        lo ← hi
    }
    print acc
}
"""


def read_src(name):
    with open(os.path.join(HERE, "src", name + ".fab"), encoding="utf-8") as handle:
        return handle.read()


def flatten(variant):
    """The modules concatenated into one source (imports and qualifiers removed)."""
    embedded = variant.startswith("embedded") or variant == "bench"
    norma, bodies = [], []
    for name in MODULES + ["main"]:
        text = read_src(name)
        if name == "main" and variant == "bench":
            text = BENCH_MAIN
        elif name == "main" and embedded:
            text = EMBEDDED_MAIN
        for line in re.findall(r'^import from "norma:.*$', text, flags=re.M):
            if line not in norma:
                norma.append(line)
        text = re.sub(r'^import from .*\n', "", text, flags=re.M)
        text = re.sub(r"^@ public\n", "", text, flags=re.M)
        if embedded:
            # the byte-list conversion in decode_to_pnm is dead code here and some targets reject it
            text = re.sub(r"# Decode a baseline JPEG file into PNM bytes.*?\n}\n\n", "", text, flags=re.S)
        text = re.sub(r"\b(%s)\.(?=[A-Za-z_])" % "|".join(MODULES), "", text)
        bodies.append(text)
    return "\n".join(norma) + "\n\n" + "\n".join(bodies)


def make_variant(variant, tmp, vector):
    d = os.path.join(tmp, variant)
    os.makedirs(os.path.join(d, "src"))
    shutil.copy(os.path.join(HERE, "faber.toml"), d)
    if variant == "package":
        for name in MODULES + ["main"]:
            shutil.copy(os.path.join(HERE, "src", name + ".fab"), os.path.join(d, "src"))
    else:
        with open(os.path.join(d, "src", "main.fab"), "w", encoding="utf-8") as handle:
            handle.write(flatten(variant))
        if variant.startswith("embedded") or variant == "bench":
            shutil.copy(os.path.join(VECTORS, vector + ".jpg"), os.path.join(d, "vector.jpg"))
    return d


def sh(cmd, cwd, timeout, env=None):
    try:
        p = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout, env=env)
        return p.returncode, p.stdout, p.stderr.decode("utf-8", "replace")
    except subprocess.TimeoutExpired:
        return 124, b"", "timeout after %ds" % timeout


def first_error(text):
    keep = []
    for line in text.splitlines():
        t = line.strip()
        if not t or t.startswith(("|", "warning", "Compiling", "Finished", "note:")) or "failed for '" in t:
            continue
        keep.append(t)
        if len(keep) == 2:
            break
    return " / ".join(keep)[:300] if keep else "(no message)"


def prepare(faber, target, variant, d, tmp, timeout, release):
    """Build once if the target compiles. Returns (run, message): run(vector_path) ->
    (returncode, stdout_bytes, stderr_text), or None with the reason it cannot run."""
    out = os.path.join(tmp, "out-" + target)
    single = os.path.join(d, "src", "main.fab")
    extra = ["--release"] if release else []
    embedded = variant.startswith("embedded") or variant == "bench"

    def argv(vec, outp):
        return [] if embedded else ["--", vec, outp]

    def plain(vec, outp):
        return [] if embedded else [vec, outp]

    if target == "runner":
        return (lambda vec, outp: sh([faber, "run", d] + argv(vec, outp), tmp, timeout)), ""
    if target in ("ts", "go"):
        return (lambda vec, outp: sh([faber, "run", "--target", target, d] + argv(vec, outp), tmp, timeout)), ""
    if target in ("rust", "clif"):
        rc, so, se = sh([faber, "build", "-t", target, "-o", out, d] + extra, tmp, timeout)
        if rc != 0:
            return None, "build: " + first_error(se)
        name = "video-decode"
        exe = os.path.join(d, "target", "release" if release else "debug", name) if target == "rust" else os.path.join(out, os.path.basename(d))
        if not os.path.exists(exe):
            return None, "build reported success but %s is missing" % exe
        return (lambda vec, outp: sh([exe] + plain(vec, outp), tmp, timeout)), ""
    if target == "python":
        if variant == "package":
            return None, "unsupported: package build (PKG001 package_target_assembly_pending)"
        rc, so, se = sh([faber, "build", "-t", "python", single, "-o", out], tmp, timeout)
        if rc != 0:
            return None, "build: " + first_error(se)
        py = os.path.join(out, "main.py")
        return (lambda vec, outp: sh([sys.executable, py] + plain(vec, outp), tmp, timeout)), ""
    if target == "wasm":
        if variant == "package":
            rc, so, se = sh([faber, "build", "-t", "wasm", "-o", out, d], tmp, timeout)
        else:
            rc, so, se = sh([faber, "build", "-t", "wasm", single, "-o", out], tmp, timeout)
        if rc != 0:
            return None, "build: " + first_error(se)
        return None, "built; no host here runs the module"
    return None, "unknown target"


def decode_output(variant, stdout):
    if not variant.startswith("embedded"):
        return stdout
    try:
        return bytes(int(t) for t in stdout.decode("ascii", "replace").split())
    except ValueError:
        return b"<not numbers: %r>" % stdout[:60]


def checksum(data):
    """The BENCH_MAIN checksum of a byte string."""
    acc = 0
    for b in data:
        acc = (acc * 31 + b) % 1000000007
    return acc


def bench(a):
    """Decode time of one vector on runner / rust / python and on djpeg:
    best of --runs wall times of the finished program (build excluded). The Faber
    programs decode a vector embedded at build time and print a checksum of the PNM
    bytes (BENCH_MAIN), which is checked against the checksum of djpeg's output."""
    faber = os.path.abspath(a.faber)
    name = [n for n in sorted(golden()) if a.only in n][0]
    vec = os.path.join(VECTORS, name)
    want = None
    rows = []
    if shutil.which("djpeg"):
        want = checksum(djpeg(vec))
        times = []
        for _ in range(a.runs):
            t0 = time.time()
            subprocess.run(["djpeg", "-dct", "int", "-nosmooth", "-pnm", vec], stdout=subprocess.DEVNULL, check=True)
            times.append(time.time() - t0)
        rows.append(("djpeg", min(times), "ok"))
        print("%-10s %8.3fs  (best of %d)" % ("djpeg", min(times), a.runs), flush=True)
    tmp = tempfile.mkdtemp(prefix="video-decode-bench-")
    try:
        for target in a.targets.split(","):
            d = make_variant("bench", tempfile.mkdtemp(dir=tmp), name[:-4])
            run, msg = prepare(faber, target, "bench", d, tmp, a.timeout, a.release)
            if run is None:
                print("%-10s no run: %s" % (target, msg), flush=True)
                continue
            times, ok = [], "ok"
            for _ in range(a.runs):
                t0 = time.time()
                rc, so, se = run(vec, "")
                times.append(time.time() - t0)
                got = so.decode("ascii", "replace").strip()
                if rc != 0 or (want is not None and got != str(want)):
                    ok = "WRONG (exit %d, got %r)" % (rc, got[:40])
            rows.append((target, min(times), ok))
            print("%-10s %8.3fs  best of %d  %s" % (target, min(times), a.runs, ok), flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


def compare_faber(a):
    faber = os.path.abspath(a.faber)
    rows = golden()
    names = [n for n in sorted(rows) if a.only in n]
    results = []
    tmp = tempfile.mkdtemp(prefix="video-decode-compare-")
    try:
        for variant in a.variants.split(","):
            for target in a.targets.split(","):
                if variant.startswith("embedded"):
                    todo = names if (a.only or a.all_embedded) else [n for n in names if n[:-4] in EMBED_DEFAULT]
                else:
                    todo = names
                groups = [[n] for n in todo] if variant.startswith("embedded") else [todo]
                counts = {"match": 0, "diff": 0, "error": 0}
                first_msg = ""
                t0 = time.time()
                for group in groups:
                    vt = tempfile.mkdtemp(prefix="%s-%s-" % (variant, target), dir=tmp)
                    d = make_variant(variant, vt, group[0][:-4])
                    run, msg = prepare(faber, target, variant, d, vt, a.timeout, a.release)
                    if run is None:
                        counts["error"] += len(group)
                        first_msg = first_msg or msg
                        for n in group:
                            results.append({"variant": variant, "target": target, "vector": n, "status": "no-run", "message": msg})
                        continue
                    for n in group:
                        digest, size = rows[n]
                        t1 = time.time()
                        outp = os.path.join(vt, "out.pnm")
                        if os.path.exists(outp):
                            os.remove(outp)
                        rc, so, se = run(os.path.join(VECTORS, n), outp)
                        secs = round(time.time() - t1, 2)
                        if not variant.startswith("embedded"):
                            so = open(outp, "rb").read() if os.path.exists(outp) else b""
                        got = decode_output(variant, so)
                        rec = {"variant": variant, "target": target, "vector": n, "seconds": secs}
                        if rc == 0 and hashlib.sha256(got).hexdigest() == digest and len(got) == size:
                            rec["status"] = "match"
                            counts["match"] += 1
                        elif rc != 0:
                            rec["status"] = "error"
                            rec["message"] = "exit %d: %s" % (rc, first_error(se))
                            counts["error"] += 1
                            first_msg = first_msg or "%s: %s" % (n, rec["message"])
                        else:
                            rec["status"] = "diff"
                            want = djpeg(os.path.join(VECTORS, n)) if shutil.which("djpeg") else None
                            rec["message"] = first_difference(got, want) if want else "sha256 differs (no djpeg for a diff)"
                            counts["diff"] += 1
                            first_msg = first_msg or "%s: %s" % (n, rec["message"])
                        results.append(rec)
                print("%-9s %-8s match %2d  diff %2d  error %2d  %5.0fs  %s" % (
                    target, variant, counts["match"], counts["diff"], counts["error"], time.time() - t0, first_msg[:200]), flush=True)
    finally:
        if a.keep:
            print("kept", tmp)
        else:
            shutil.rmtree(tmp, ignore_errors=True)
    if a.json:
        with open(a.json, "w") as handle:
            json.dump(results, handle, indent=1)
    return 1 if any(r["status"] != "match" for r in results) else 0


def main(argv):
    args = argv[1:]
    decoder, only, check = DEFAULT_DECODER, "", False
    opts = argparse.Namespace(faber=None, targets=",".join(FABER_TARGETS), variants="package,flat,embedded",
                              timeout=900, release=False, keep=False, json=None, only="", bench=False, runs=3, all_embedded=False)
    while args:
        flag = args.pop(0)
        if flag == "--faber":
            opts.faber = args.pop(0)
        elif flag == "--targets":
            opts.targets = args.pop(0)
        elif flag == "--variants":
            opts.variants = args.pop(0)
        elif flag == "--timeout":
            opts.timeout = int(args.pop(0))
        elif flag == "--release":
            opts.release = True
        elif flag == "--all-embedded":
            opts.all_embedded = True
        elif flag == "--bench":
            opts.bench = True
        elif flag == "--runs":
            opts.runs = int(args.pop(0))
        elif flag == "--keep":
            opts.keep = True
        elif flag == "--json":
            opts.json = args.pop(0)
        elif flag == "--decoder":
            decoder = args.pop(0)
        elif flag == "--only":
            only = args.pop(0)
        elif flag == "--check-golden":
            check = True
        else:
            print(__doc__.strip(), file=sys.stderr)
            return 2
    if opts.faber:
        opts.only = only
        return bench(opts) if opts.bench else compare_faber(opts)
    have_djpeg = shutil.which("djpeg") is not None
    if check and not have_djpeg:
        print("djpeg not on PATH", file=sys.stderr)
        return 2
    failed = 0
    rows = golden()
    for name, (digest, size) in sorted(rows.items()):
        if only not in name:
            continue
        path = os.path.join(VECTORS, name)
        if check:
            out = djpeg(path)
        else:
            proc = subprocess.run(shlex.split(decoder) + [path], stdout=subprocess.PIPE)
            out = proc.stdout
            if proc.returncode != 0:
                print("FAIL %s: decoder exited %d" % (name, proc.returncode))
                failed += 1
                continue
        if hashlib.sha256(out).hexdigest() == digest and len(out) == size:
            print("ok   %s" % name)
            continue
        failed += 1
        note = first_difference(out, djpeg(path)) if have_djpeg else "(no djpeg for a diff)"
        print("FAIL %s: %s" % (name, note))
    print("%d failed" % failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
