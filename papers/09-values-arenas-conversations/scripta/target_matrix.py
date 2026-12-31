#!/usr/bin/env python3
"""Paper 09 release-pinned target capability probes."""

TARGET_PROBES: dict[str, str] = {
    "a1": (
        "main {\n    mut list<i32, [4]> buf ← [1 ↦ i32, 2 ↦ i32]\n"
        "    let list<i32, [4]> snap ← copy buf\n    ref list<i32, [4]> v ← buf\n"
        "    let i32 ? ← v[0] + snap[1]\n    buf[0] ← 9 ↦ i32\n}\n"
    ),
    "a1b": (
        "main {\n    mut list<i32, [4]> buf ← [1 ↦ i32, 2 ↦ i32]\n"
        "    ref list<i32, [4]> v ← buf\n    let i32 ? ← v[0]\n    buf[0] ← 9 ↦ i32\n}\n"
    ),
    "a2": (
        "fn view_of(ref list<i32, [4]> xs) → ref list<i32, [4]> {\n"
        "    return xs\n}\n"
        "main {\n    let list<i32, [4]> buf ← [1 ↦ i32, 2 ↦ i32]\n"
        "    ref list<i32, [4]> v ← view_of(ref buf)\n    let i32 ? ← v[0]\n}\n"
    ),
    "b": (
        "fn dbl(i32 x) pure readonly static → i32 { return x }\n"
        "main {\n    let i32 k ← 1 ↦ i32\n"
        "    let (i32) capture → i32 f ← fn (i32 x) capture → i32 ∴ k\n"
        "    do pure readonly static { let i32 ? ← dbl(k) }\n    let i32 ? ← f(k)\n}\n"
    ),
    "c1": (
        "fn get_val() async → i32 { return 42 ↦ i32 }\n"
        "main async { let i32 v ↢ get_val()\n let i32 ? ← v }\n"
    ),
    "c2": (
        "fn load(i32 x) async → i32 ⇥ string {\n"
        "    if x ≺ (0 ↦ i32) { throw \"neg\" }\n    return x\n}\n"
        "main async { do { let i32 v ↢ load(1 ↦ i32)\n let i32 ? ← v } catch e { } }\n"
    ),
    "c3": (
        "fn load(i32 x) async → i32 ⇥ string {\n"
        "    if x ≺ (0 ↦ i32) { throw \"neg\" }\n    return x\n}\n"
        "main async {\n    let async<i32 ⇥ string> p ← load(1 ↦ i32)\n"
        "    do { let i32 v ↢ p\n let i32 ? ← v } catch e { }\n}\n"
    ),
    "d1": (
        "fn nums() generator → i32 { yield 10 ↦ i32\n yield 20 ↦ i32 }\n"
        "main { let generator<i32> g ← nums()\n for from g let x { let i32 ? ← x } }\n"
    ),
    "d2": (
        "fn one(i32 x) async → i32 { return x }\n"
        "fn ag() stream → i32 { yield await one(10 ↦ i32) }\n"
        "main async { let _ g ← ag()\n for from g let x { let i32 ? ← x } }\n"
    ),
    "e1": (
        "answer '@paper/matrix:id' (signed x) → signed { return x }\n"
        "main { let signed v ← call '@paper/matrix:id' (7)\n let signed ? ← v }\n"
    ),
    "e2": (
        "answer '@paper/matrix:seq' () generator → signed { yield 1\n yield 2 }\n"
        "main {\n    let _ ch ← open '@paper/matrix:seq'\n"
        "    for from ch.receive<signed>().iterator() let f { let signed ? ← f.data }\n}\n"
    ),
    "e3": (
        "main {\n    let channel ch ← open 'runtime:echo' (\"ok\")\n"
        "    let string s ↤ ch\n    let string ? ← s\n}\n"
    ),
    "f1": (
        "main { let inf x ← 123456789012345678901234567890\n let inf ? ← x }\n"
    ),
    "f2": (
        "main {\n"
        "    mut list<b8> raw ← empty\n"
        "    for exclusive 4096 let i { raw.append(((i % 251) ↦ u8) ↦ b8) }\n"
        "    do {\n"
        "        let pages[1] p ↤ raw via le\n"
        "        let list<b8> back ↤ p via le\n"
        "        assert back.length() ≡ 4096\n"
        "        for exclusive 4096 let i { assert back[i] ≡ raw[i] }\n"
        "    } catch e {\n"
        "        assert false\n"
        "    }\n"
        "}\n"
    ),
}

TARGETS = ("clif-jit", "clif", "rust", "go", "ts", "python", "c", "swift", "wasm", "sexp")


import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import tempfile

# Each cell is asserted against an exit code and a diagnostic or named refusal.
# "success" means JIT execution for clif-jit and emission only for all others.
SUCCESS = (0, "")
WASM_SCHEMA = (70, "error[E1933] target=wasm tier=hir plugin_schema=169 host_schema=173")
SEXP_MISSING = (69, "unknown target `sexp`: no executable `faber-emit-sexp`")
UNSUPPORTED = (65, "E1765")
CLIF_ASYNC = (65, "E1829")
C_REFUSAL = (70, "[c_target_unsupported_not_yet]")
SWIFT_ASYNC = (70, "[swift_promissum_unsupported_not_yet]")
PAGES = (70, "[pages_type_unsupported_on_target_not_yet]")
SWIFT_PAGES = (70, "[swift_type_unsupported_not_yet]")

EXPECTED_MATRIX = {name: {target: SUCCESS for target in TARGETS} for name in TARGET_PROBES}
for row in EXPECTED_MATRIX.values():
    row.update(wasm=WASM_SCHEMA, sexp=SEXP_MISSING)
for name in ("c2", "c3", "d2"):
    EXPECTED_MATRIX[name]["swift"] = SWIFT_ASYNC
for name in ("c3", "d1", "d2", "e1", "e2", "e3"):
    EXPECTED_MATRIX[name]["c"] = C_REFUSAL
for target in ("clif-jit", "clif"):
    EXPECTED_MATRIX["c3"][target] = CLIF_ASYNC
for name in ("e1", "e2", "e3"):
    EXPECTED_MATRIX[name]["python"] = UNSUPPORTED
for target in ("go", "ts", "c", "swift", "sexp"):
    EXPECTED_MATRIX["f1"][target] = UNSUPPORTED
EXPECTED_MATRIX["f2"].update(go=PAGES, python=UNSUPPORTED, c=PAGES, swift=SWIFT_PAGES)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faber", required=True, help="Path to the Faber 1.45.0 binary")
    args = parser.parse_args()
    faber = str(Path(args.faber).resolve())
    with tempfile.TemporaryDirectory(prefix="paper09-matrix-") as tmp:
        root = Path(tmp)
        home = root / "home"
        home.mkdir()
        env = {**os.environ, "HOME": str(home)}
        paths = {}
        for name, source in TARGET_PROBES.items():
            path = root / f"{name}.fab"
            path.write_text(source, encoding="utf-8")
            paths[name] = path
            check = subprocess.run([faber, "check", "--deny-warnings", str(path)],
                                   capture_output=True, text=True, env=env)
            if check.returncode:
                print(f"error: matrix source {name} failed check:\n{check.stdout}\n{check.stderr}", file=sys.stderr)
                return 1

        def measure(cell):
            name, target = cell
            if target == "clif-jit":
                command = [faber, "run", str(paths[name])]
            else:
                command = [faber, "emit", str(paths[name]), "--target", target]
            proc = subprocess.run(command, capture_output=True, text=True, env=env)
            return name, target, proc.returncode, proc.stdout + "\n" + proc.stderr

        cells = [(name, target) for name in TARGET_PROBES for target in TARGETS]
        failures = []
        with ThreadPoolExecutor(max_workers=12) as pool:
            for name, target, rc, output in pool.map(measure, cells):
                expected_rc, expected_text = EXPECTED_MATRIX[name][target]
                if rc != expected_rc or expected_text not in output:
                    failures.append(f"({name}, {target}) expected rc={expected_rc} and {expected_text!r}; "
                                    f"got rc={rc}:\n{output}")
        if failures:
            print("error: matrix discrepancies:\n" + "\n".join(failures), file=sys.stderr)
            return 1
    print("[build] Verified 140 matrix cells: 90 successes, 23 refusals, "
          "14 wasm schema mismatches and 13 unavailable sexp targets; "
          "only clif-jit was executed, other successes are emission only.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
