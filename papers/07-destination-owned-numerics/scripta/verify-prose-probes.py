#!/usr/bin/env python3
"""Live-verify Paper 07 diagnostic codes, runtime traps, behavioral witnesses,
all six disclosed `faber 1.33.0` compiler defects, and the complete 10x22 host
plus 5x15 kernel capability matrices (including emitted-code checks).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
import tempfile
from pathlib import Path


CHECK_REFUSAL_PROBES: list[tuple[str, str, str]] = [
    ("int-width-E0703", "main { let signed[1] x ← 0 }\n", "E0703"),
    ("shorthand-E1172", "main { let i1024 x ← 0 }\n", "E1172"),
    ("big-lit-E0972", "main { let _ x ← 18446744073709551616 }\n", "E0972"),
    ("inf-infty-E0877", "main { let inf x ← ∞ }\n", "E0877"),
    ("int-to-float-E0905", "main { let int n ← 5\n let f64 f ← n }\n", "E0905"),
    ("int-plus-float-E1204", "main { let int n ← 5\n let f64 f ← 1.0\n let _ x ← n + f }\n", "E1204"),
    ("float-to-int-E1367", "main { let f64 x ← 3.5\n let int n ↤ x }\n", "E1367"),
    ("fact-eq-E1069", "class Box { let saturating<u8> v }\nmain { let Box b ← Box { v = 300 } }\n", "E1069"),
    ("mut-infer-E1807", "main { let saturating<u8> a ← 1\n mut _ b ← a }\n", "E1807"),
    ("wrap-float-E0666", "main { let wrapping<f32> x ← 1.0 }\n", "E0666"),
    ("range-no-policy-E0730", "main { let u8<0 ‥ 8> x ← 1 }\n", "E0730"),
    ("float-bound-int-E0725", "main { let saturating<u8, 0.0 … 10.0> x ← 5 }\n", "E0725"),
    ("range-dec-E0729", "main { let saturating<d64, 0 … 10> x ← 1.0 }\n", "E0729"),
    ("sat-dec-E0781", "main { let saturating<d64> x ← 1.0 }\n", "E0781"),
    ("wrap-dec-E0780", "main { let wrapping<d64> x ← 1.0 }\n", "E0780"),
    ("empty-range-E0726", "main { let saturating<u8, 10 … 5> x ← 5 }\n", "E0726"),
    ("disjoint-range-E0727", "main { let saturating<u8, 300 … 400> x ← 5 }\n", "E0727"),
    ("param-float-E0701", "main { let float[1, 1, 5] x ← 1.0 }\n", "E0701"),
    ("dec-bounds-E1804", "main { let decimal[8, 3] x ← 1.0 }\n", "E1804"),
    ("dec-lit-E0866", "main { let decimal[2] x ← 10.005 }\n", "E0866"),
    ("dec-sqrt-E0547", "main { let decimal[64, 4] d ← 4.0\n let decimal[64, 4] r ← √ d }\n", "E0547"),
    ("bits-width-E1798", "main { let bits[0] b ← 0 }\n", "E1798"),
    ("bits-bare-E1799", "main { let bits b ← 0 }\n", "E1799"),
    ("bits-arith-E1107", "main { let b8 a ← 1\n let b8 b ← 2\n let b8 c ← a + b }\n", "E1107"),
    ("bits-neg-shift-E1057", "main { let b8 a ← 0xff\n let b8 b ← a ⇐ -1 }\n", "E1057"),
    ("bits-cast-E1347", "main { let b8 a ← 1\n let u16 u ↤ a }\n", "E1347"),
    ("complex-unsigned-E0600", "main { let complex<float[0, 8, 23]> z ← complex<float[0, 8, 23]> { re ← 1.0, im ← 0.0 } }\n", "E0600"),
    ("complex-m0-E0597", "main { let complex<float[1, 8, 0]> z ← complex<float[1, 8, 0]> { re ← 1.0, im ← 0.0 } }\n", "E0597"),
    ("complex-policy-E0599", "main { let complex<saturating<f32>> z ← complex<saturating<f32>> { re ← 1.0, im ← 0.0 } }\n", "E0599"),
    ("complex-int-E0598", "main { let complex<i32> z ← complex<i32> { re ← 1, im ← 2 } }\n", "E0598"),
    ("complex-ord-E1121", "main { let cf32 a ← 1.0 + 2.0 ⅈ\n let cf32 b ← 2.0 + 1.0 ⅈ\n let bool c ← a ≺ b }\n", "E1121"),
    (
        "kernel-env-E0696",
        "@ public\nkernel k(tensor<u64, [1]> xs, mut tensor<u64, [1]> out) → void {\n"
        "    for from xs at [i] thread lane let m { out[[i]] ← (m + 1) - 1 }\n}\n",
        "E0696",
    ),
    (
        "kernel-sat-f32-E0691",
        "@ public\nkernel k(tf32[1] xs, mut tf32[1] out) → void {\n"
        "    for from xs at [i] thread lane let x { let saturating<f32> s ← x\n out[[i]] ← s ↦ f32 }\n}\n",
        "E0691",
    ),
    (
        "kernel-ranged-f32-E0684",
        "@ public\nkernel k(tf32[1] xs, mut tf32[1] out) → void {\n"
        "    for from xs at [i] thread lane let x { let saturating<f32, 0.0 … 1.0> s ← x\n out[[i]] ← s ↦ f32 }\n}\n",
        "E0684",
    ),
    (
        "kernel-packed-mut-E0682",
        "@ public\nkernel k(mut tensor<signed[24], [4]> out) → void {\n"
        "    for exclusive 4 thread lane let i { out[[i]] ← 1 }\n}\n",
        "E0682",
    ),
    (
        "kernel-bare-dec-E0679",
        "@ public\nkernel k(tf32[1] xs, mut tf32[1] out) → void {\n"
        "    for from xs at [i] thread lane let x { let decimal d ← 1.0\n out[[i]] ← x }\n}\n",
        "E0679",
    ),
]


RUNTIME_TRAP_PROBES: list[tuple[str, str, int, str]] = [
    ("trap-u8-overflow", "main { let u8 a ← 200\n let u8 b ← 200\n let u8 c ← a + b }\n", 70, "400 does not fit in `u8`"),
    ("trap-sat-f32-nan", "main { let f32 z ← 0.0\n let saturating<f32, 0.0 … 1.0> c ← z / z }\n", 70, "NaN does not fit"),
    ("trap-empty-witness", "main { let int n0 ← 0\n let size N ← n0\n let saturating<u32, 0 ‥ N> idx ← 5 }\n", 70, "does not fit"),
    ("trap-d64-neg-sqrt", "main { let d64 neg ← -1.0\n let d64 r ← √ neg }\n", 70, "sqrt of negative"),
    ("trap-d64-overflow", "main { let d64 a ← 50000000000.0\n let d64 b ← a + a }\n", 70, "100000000000 does not fit in `d64`"),
]


RUNTIME_WITNESS_PROBES: list[tuple[str, list[str], str, int, str]] = [
    (
        "witness-d64-widening",
        ["run"],
        'import from "norma:console"\nmain { let d64 a ← 50000000000.0\n let d64 b ← (a + a) - a\n console.out ⇇ "§\\n"(b) }\n',
        0,
        "50000000000",
    ),
    (
        "witness-const-eq-sat",
        ["run"],
        'import from "norma:console"\nconst saturating<u8> X = 300\nmain { console.out ⇇ "§\\n"(X) }\n',
        0,
        "255",
    ),
    (
        "witness-double-round",
        ["run"],
        'import from "norma:console"\nfn rt(f32 x) → f32 ∴ x\nmain {\n'
        '    let f32 a ← 1.0 + 1.0.ldexp(-23)\n'
        '    let f32 h ← 1.0.ldexp(-24)\n'
        '    let f64 eps ← 1.0.ldexp(-53)\n'
        '    let f32 r ↤ ((rt(a) ↦ f64) + (h ↦ f64) - eps)\n'
        '    let b32 bits ↤ r\n    console.out ⇇ "§\\n"(bits)\n}\n',
        0,
        "0x3f800002",
    ),
    (
        "witness-shared-helper",
        ["run", "--device", "cpu"],
        'import from "norma:console"\n'
        'fn shared(f32 hi) → f32 ∴ (hi * hi) / hi\n'
        '@ public\nkernel k(tf32[1] xs, mut tf32[1] o) → void {\n'
        '    for from xs at [i] thread lane let x { o[[i]] ← shared(x) }\n}\n'
        'main {\n    let f32 hi ← 1.0e20\n    let tf32[1] xs ↤ [hi]\n'
        '    mut tf32[1] o ← tf32[1] {}\n    k(xs, mut o)\n'
        '    console.out ⇇ "§,§\\n"(shared(hi), o[[0]])\n}\n',
        0,
        "inf,inf",
    ),
    (
        "witness-ue8m0-corners",
        ["run"],
        'import from "norma:console"\nmain {\n'
        '    let float[0, 8, 0] a ← 1.5\n    let float[0, 8, 0] b ← 3.0\n    let float[0, 8, 0] z ← 0.0\n'
        '    let b8 ba ↤ a\n    let b8 bb ↤ b\n    let b8 bz ↤ z\n'
        '    console.out ⇇ "§,§,§\\n"(ba, bb, bz)\n}\n',
        0,
        "0x80,0x80,0xff",
    ),
    (
        "witness-kernel-wrap-u64",
        ["run", "--device", "cpu"],
        'import from "norma:console"\n'
        '@ public\nkernel k(tensor<wrapping<u64>, [2]> a, tensor<wrapping<u64>, [2]> b, mut tensor<wrapping<u64>, [2]> o) → void {\n'
        '    for from a at [i] thread lane let x { o[[i]] ← x + b[[i]] }\n}\n'
        'main {\n    mut tensor<wrapping<u64>, [2]> a ← tensor<wrapping<u64>, [2]> {}\n'
        '    mut tensor<wrapping<u64>, [2]> b ← tensor<wrapping<u64>, [2]> {}\n'
        '    a[[0]] ← 0xffff_ffff_ffff_ffff\n    a[[1]] ← 10\n    b[[0]] ← 1\n    b[[1]] ← 20\n'
        '    mut tensor<wrapping<u64>, [2]> o ← tensor<wrapping<u64>, [2]> {}\n'
        '    k(a, b, mut o)\n    console.out ⇇ "§,§\\n"(o[[0]], o[[1]])\n}\n',
        0,
        "0,30",
    ),
    (
        "witness-bug1-lit-bypass",
        ["run"],
        'import from "norma:console"\nmain { let trapping<f32> x ← ∞\n console.out ⇇ "§\\n"(x) }\n',
        0,
        "inf",
    ),
    (
        "witness-bug3-kernel-trap-f32",
        ["run", "--device", "cpu"],
        '@ public\nkernel k(tf32[2] a, mut tensor<trapping<f32>, [2]> o) → void {\n'
        '    for from a at [i] thread lane let x { o[[i]] ← x ↦ trapping<f32> }\n}\n'
        'main { let tf32[2] a ↤ [1.0, 2.0]\n mut tensor<trapping<f32>, [2]> o ← tensor<trapping<f32>, [2]> {}\n k(a, mut o) }\n',
        69,
        "E0478",
    ),
    (
        "witness-bug4-f32-lit-dr",
        ["run"],
        'import from "norma:console"\nmain {\n'
        '    let f32 lone ← 1.00000017881393421514957253748434595763683319091796875\n'
        '    let f32 oneop ← 1.00000017881393421514957253748434595763683319091796875 + 0.0\n'
        '    let b32 b1 ↤ lone\n    let b32 b2 ↤ oneop\n'
        '    console.out ⇇ "§,§\\n"(b1, b2)\n}\n',
        0,
        "0x3f800002,0x3f800001",
    ),
    (
        "witness-bug5-witness-err017",
        ["run"],
        'fn clamp_witness(int cap, int raw) → u32 {\n'
        '    if cap ≼ 0 ∴ 0\n    let size N ← cap\n    let saturating<u32, 0 ‥ N> idx ← raw\n    return idx\n}\n'
        'main { let u32 r ← clamp_witness(9223372036854775296, 10) }\n',
        65,
        "ERR017",
    ),
]


HOST_TARGETS = ["clif", "rust", "go", "c", "ts", "python", "swift", "wasm", "sexp", "faber"]

HOST_MATRIX_PROBES: list[tuple[str, str, list[str]]] = [
    ("u64_add", "@ public\nfn f(u64 a, u64 b) → u64 ∴ (a + b) / 2\n", ["OK", "OK", "OK", "OK", "OK", "OK", "OK", "E1765", "E1765", "OK"]),
    ("i128", "@ public\nfn f(i128 a, i128 b) → i128 ∴ a + b\n", ["OK", "OK", "E1765", "E1765", "E1765", "E1765", "E1765", "E1765", "E1765", "OK"]),
    ("i256", "@ public\nfn f(i256 a, i256 b) → i256 ∴ a + b\n", ["OK", "E1765", "E1765", "E1765", "E1765", "E1765", "E1765", "E1765", "E1765", "OK"]),
    ("signed24", "@ public\nfn f(signed[24] a, signed[24] b) → signed[24] ∴ a + b\n", ["E1765", "OK", "E1765", "E1765", "E1765", "E1765", "E1765", "E1765", "E1765", "OK"]),
    ("inf", "@ public\nfn f(inf a, inf b) → inf ∴ a + b\n", ["OK", "OK", "OK", "OK", "OK", "OK", "OK", "OK", "OK", "OK"]),
    ("ranged_static", "@ public\nfn f(int a) → saturating<u8, 0 ‥ 8> ∴ a\n", ["OK", "OK", "OK", "OK", "E1765", "E1765", "E1765", "E1765", "E1765", "OK"]),
    ("ranged_witness", "@ public\nfn f(int n, int a) → u8 {\n let size N ← n\n let saturating<u8, 0 ‥ N> x ← a\n return x\n}\n", ["OK", "OK", "OK", "E1765", "E1765", "E1765", "E1765", "E1765", "E1765", "OK"]),
    ("trap_f32", "@ public\nfn f(f32 a) → trapping<f32> ∴ a ↦ trapping<f32>\n", ["OK", "OK", "OK", "E1765", "OK", "OK", "OK", "E1765", "OK", "OK"]),
    ("sat_f32", "@ public\nfn f(f32 a) → saturating<f32> ∴ a\n", ["OK", "OK", "OK", "E1765", "OK", "OK", "OK", "E1765", "OK", "OK"]),
    ("ranged_f32", "@ public\nfn f(f32 a) → saturating<f32, 0.0 … 1.0> ∴ a\n", ["OK", "OK", "OK", "E1765", "E1765", "E1765", "E1765", "E1765", "E1765", "OK"]),
    ("fp8_43", "@ public\nfn f(f32 a) → float[4, 3] ∴ a ↦ float[4, 3]\n", ["OK", "E1765", "E1765", "E1765", "E1765", "E1765", "E1765", "E1765", "E1765", "OK"]),
    ("ue8m0", "@ public\nfn f(f32 a) → float[0, 8, 0] ∴ a ↦ float[0, 8, 0]\n", ["OK", "E1765", "E1765", "E1765", "E1765", "E1765", "E1765", "E1765", "E1765", "OK"]),
    ("d64_arith", "@ public\nfn f(d64 a, d64 b) → d64 ∴ a + b\n", ["OK", "OK", "OK", "OK", "OK", "OK", "OK", "OK", "OK", "OK"]),
    ("d64_sqrt", "@ public\nfn f(d64 a) → d64 ∴ √ a\n", ["OK", "E0002", "E1765", "E1765", "E1765", "E1765", "E1765", "OK", "E1765", "OK"]),
    ("dec32_4", "@ public\nfn f(decimal[32, 4] a, decimal[32, 4] b) → decimal[32, 4] ∴ a + b\n", ["OK", "E1765", "E1765", "E1765", "E1765", "E1765", "E1765", "E1765", "E1765", "OK"]),
    ("b32", "@ public\nfn f(b32 a) → b32 ∴ ¬ a\n", ["OK", "OK", "OK", "OK", "OK", "OK", "OK", "OK", "OK", "OK"]),
    ("b128", "@ public\nfn f(b128 a) → b128 ∴ ¬ a\n", ["OK", "OK", "E1765", "E1765", "E1765", "E1765", "E1765", "E1765", "E1765", "OK"]),
    ("b256", "@ public\nfn f(b256 a) → b256 ∴ ¬ a\n", ["OK", "E1765", "E1765", "E1765", "E1765", "E1765", "E1765", "E1765", "E1765", "OK"]),
    ("bits12", "@ public\nfn f(bits[12] a) → bits[12] ∴ ¬ a\n", ["OK", "E1800", "E1800", "E1800", "E1800", "E1800", "E1800", "E1800", "E1800", "OK"]),
    ("cf32", "@ public\nfn f() → cf32 ∴ cf32 { re ← 1.0, im ← 2.0 }\n", ["OK", "E0005", "E0005", "E0005", "E0005", "E0005", "E0005", "E0005", "E0005", "OK"]),
    ("fma64", "@ public\nfn f(f64 a, f64 b, f64 c) → f64 ∴ a.fma(b, c)\n", ["OK", "OK", "OK", "OK", "E1765", "E1765", "OK", "E1765", "E0002", "OK"]),
    ("ldexp64", "@ public\nfn f(f64 a, i32 k) → f64 ∴ a.ldexp(k)\n", ["OK", "OK", "OK", "E1765", "OK", "E1765", "OK", "E1765", "E0002", "OK"]),
]


EMITTED_CODE_NEEDLES: dict[tuple[str, str], str] = {
    ("sat_f32", "swift"): "return Float(p_a)",
    ("fma64", "go"): "p_a.Fma(p_b, p_c)",
    ("fma64", "swift"): "p_a.fma(p_b, p_c)",
    ("ldexp64", "rust"): "p_a.ldexp(p_k)",
    ("ldexp64", "go"): "p_a.Ldexp(p_k)",
    ("ldexp64", "ts"): "p_a.ldexp(p_k)",
    ("ldexp64", "swift"): "p_a.ldexp(p_k)",
    ("u64_add", "rust"): "faber::exact::add",
    ("u64_add", "go"): "rt.ExactAdd",
    ("u64_add", "c"): "faber_add",
    ("u64_add", "ts"): "exact.add",
    ("u64_add", "swift"): "faberXAdd",
}


KIR_TARGETS = ["cranelift", "metal", "nvptx", "amdgcn", "wgsl"]

KIR_MATRIX_PROBES: list[tuple[str, str, list[str]]] = [
    ("k_f32_i32", "@ public\nkernel k(tf32[1] a, mut tf32[1] o) → void { for from a at [i] thread lane let x { o[[i]] ← x + 1.0 } }\n", ["OK", "OK", "OK", "OK", "OK"]),
    ("k_u64", "@ public\nkernel k(tensor<u64, [1]> a, mut tensor<u64, [1]> o) → void { for from a at [i] thread lane let x { o[[i]] ← x } }\n", ["OK", "OK", "OK", "OK", "OK"]),
    ("k_f64", "@ public\nkernel k(tensor<f64, [1]> a, mut tensor<f64, [1]> o) → void { for from a at [i] thread lane let x { o[[i]] ← x + 1.0 } }\n", ["OK", "E0478", "OK", "OK", "E0478"]),
    ("k_f16", "@ public\nkernel k(tensor<f16, [1]> a, mut tensor<f16, [1]> o) → void { for from a at [i] thread lane let x { o[[i]] ← x + 1.0 } }\n", ["OK", "OK", "OK", "OK", "E0478"]),
    ("k_fma", "@ public\nkernel k(tf32[1] a, mut tf32[1] o) → void { for from a at [i] thread lane let x { o[[i]] ← x.fma(x, 1.0) } }\n", ["OK", "OK", "OK", "OK", "OK"]),
    ("k_d64_sqrt", "@ public\nkernel k(tensor<d64, [1]> a, mut tensor<d64, [1]> o) → void { for from a at [i] thread lane let x { o[[i]] ← √ x } }\n", ["OK", "OK", "OK", "OK", "E0478"]),
    ("k_wrap_u64", "@ public\nkernel k(tensor<wrapping<u64>, [1]> a, mut tensor<wrapping<u64>, [1]> o) → void { for from a at [i] thread lane let x { o[[i]] ← x + x } }\n", ["OK", "OK", "OK", "OK", "OK"]),
    ("k_ranged_i32", "@ public\nkernel k(tensor<i32, [1]> a, mut tensor<saturating<i32, 0 … 10>, [1]> o) → void { for from a at [i] thread lane let x { o[[i]] ← x } }\n", ["OK", "OK", "OK", "OK", "OK"]),
    ("k_trap_f32", "@ public\nkernel k(tf32[1] a, mut tensor<trapping<f32>, [1]> o) → void { for from a at [i] thread lane let x { o[[i]] ← x ↦ trapping<f32> } }\n", ["OK", "OK", "OK", "OK", "OK"]),
    ("k_ro_s24", "@ public\nkernel k(tensor<signed[24], [4]> a, mut tensor<i32, [4]> o) → void { for from a at [i] thread lane let x { o[[i]] ← x } }\n", ["OK", "OK", "OK", "OK", "OK"]),
    ("k_mut_s24", "@ public\nkernel k(mut tensor<signed[24], [4]> o) → void { for exclusive 4 thread lane let i { o[[i]] ← 1 } }\n", ["E0682", "E0682", "E0682", "E0682", "E0682"]),
    ("k_i128", "@ public\nkernel k(tensor<i128, [1]> a, mut tensor<i128, [1]> o) → void { for from a at [i] thread lane let x { o[[i]] ← x } }\n", ["E1747", "E1747", "E1747", "E1747", "E1747"]),
    ("k_fp8", "@ public\nkernel k(tensor<float[4, 3], [1]> a, mut tensor<float[4, 3], [1]> o) → void { for from a at [i] thread lane let x { o[[i]] ← x } }\n", ["E0478", "E0478", "E0478", "E0478", "E0478"]),
    ("k_u64_ov", "@ public\nkernel k(tensor<u64, [1]> a, mut tensor<u64, [1]> o) → void { for from a at [i] thread lane let x { o[[i]] ← x + x } }\n", ["E0696", "E0696", "E0696", "E0696", "E0696"]),
    ("k_sat_f32", "@ public\nkernel k(tf32[1] a, mut tf32[1] o) → void { for from a at [i] thread lane let x { let saturating<f32> s ← x\n o[[i]] ← s ↦ f32 } }\n", ["E0691", "E0691", "E0691", "E0691", "E0691"]),
]


def run_cmd(faber: Path, args: list[str], path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(faber), *args, str(path)], capture_output=True, text=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faber", type=Path, required=True)
    args = parser.parse_args()

    failures: list[str] = []
    tasks: list[tuple[str, list[str], Path, str, str | None]] = []

    with tempfile.TemporaryDirectory(prefix="paper07-probes-") as td:
        tmpdir = Path(td)

        for name, src, code in CHECK_REFUSAL_PROBES:
            p = tmpdir / f"chk_{name}.fab"
            p.write_text(src, encoding="utf-8")
            tasks.append((f"check:{name}", ["check"], p, code, None))

        for name, src, expected_rc, needle in RUNTIME_TRAP_PROBES:
            p = tmpdir / f"trap_{name}.fab"
            p.write_text(src, encoding="utf-8")
            tasks.append((f"trap:{name}", ["run"], p, f"RC:{expected_rc}", needle))

        for name, cmd, src, expected_rc, needle in RUNTIME_WITNESS_PROBES:
            p = tmpdir / f"wit_{name}.fab"
            p.write_text(src, encoding="utf-8")
            tasks.append((f"witness:{name}", cmd, p, f"RC:{expected_rc}", needle))

        for row_name, src, expected_row in HOST_MATRIX_PROBES:
            p = tmpdir / f"host_{row_name}.fab"
            p.write_text(src, encoding="utf-8")
            for target, exp in zip(HOST_TARGETS, expected_row):
                needle = EMITTED_CODE_NEEDLES.get((row_name, target))
                tasks.append((f"host:{row_name}:{target}", ["emit", "-t", target], p, exp, needle))

        for row_name, src, expected_row in KIR_MATRIX_PROBES:
            p = tmpdir / f"kir_{row_name}.fab"
            p.write_text(src, encoding="utf-8")
            for target, exp in zip(KIR_TARGETS, expected_row):
                tasks.append((f"kir:{row_name}:{target}", ["emit", "-t", "kir", "--kir-target", target], p, exp, None))

        def eval_task(item: tuple[str, list[str], Path, str, str | None]) -> str | None:
            label, cmd, path, exp, needle = item
            res = run_cmd(args.faber, cmd, path)
            combined = res.stdout + res.stderr
            if exp == "OK":
                if res.returncode != 0:
                    return f"{label}: expected OK, got rc={res.returncode}: {combined.strip()[:140]}"
                if needle is not None and needle not in res.stdout:
                    return f"{label}: emitted code missing '{needle}'"
                return None
            if exp.startswith("RC:"):
                want_rc = int(exp.split(":", 1)[1])
                if res.returncode != want_rc or (needle and needle not in combined):
                    return f"{label}: expected rc={want_rc} + '{needle}', got rc={res.returncode}: {combined.strip()[:140]}"
                return None
            if res.returncode == 0 or exp not in combined:
                return f"{label}: expected nonzero + {exp}, got rc={res.returncode}: {combined.strip()[:140]}"
            return None

        with ThreadPoolExecutor(max_workers=8) as ex:
            for err in ex.map(eval_task, tasks):
                if err is not None:
                    failures.append(err)

    if failures:
        print(f"error: {len(failures)} prose/matrix probe(s) failed:", file=sys.stderr)
        for f in failures[:25]:
            print(f"  - {f}", file=sys.stderr)
        return 1

    print(f"[build] Verified all {len(tasks)} live prose, defect, and matrix probes against {args.faber}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
