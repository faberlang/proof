#!/usr/bin/env python3
"""Live-verify Paper 07 diagnostic codes, runtime traps, behavioral witnesses,
historical defect witnesses on `faber 1.45.0`, and the complete 10x22 host
plus 5x24 kernel capability matrices (including emitted-code checks).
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
    ("int-to-float-E0905", "main { let signed n ← 5\n let f64 f ← n }\n", "E0905"),
    ("int-plus-float-E1204", "main { let signed n ← 5\n let f64 f ← 1.0\n let _ x ← n + f }\n", "E1204"),
    ("float-to-int-E1367", "main { let f64 x ← 3.5\n let signed n ↤ x }\n", "E1367"),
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
        "kernel-bare-dec-E1916",
        "@ public\nkernel k(tf32[1] xs, mut tf32[1] out) → void {\n"
        "    for from xs at [i] thread lane let x { let decimal d ← 1.0\n out[[i]] ← x }\n}\n",
        "E1916",
    ),
]


RUNTIME_TRAP_PROBES: list[tuple[str, str, int, str]] = [
    ("trap-u8-overflow", "main { let u8 a ← 200\n let u8 b ← 200\n let u8 c ← a + b }\n", 70, "400 does not fit in `u8`"),
    ("trap-sat-f32-nan", "main { let f32 z ← 0.0\n let saturating<f32, 0.0 … 1.0> c ← z / z }\n", 70, "NaN does not fit"),
    ("trap-empty-witness", "main { let signed n0 ← 0\n let size N ← n0\n let saturating<u32, 0 ‥ N> idx ← 5 }\n", 70, "does not fit"),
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
        65,
        "E1069",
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
        "100000000000000000000.0,inf",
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
        65,
        "E1069",
    ),
    (
        "witness-bug3-kernel-trap-f32",
        ["run", "--device", "cpu"],
        '@ public\nkernel k(tf32[2] a, mut tensor<trapping<f32>, [2]> o) → void {\n'
        '    for from a at [i] thread lane let x { o[[i]] ← x ↦ trapping<f32> }\n}\n'
        'main { let tf32[2] a ↤ [1.0, 2.0]\n mut tensor<trapping<f32>, [2]> o ← tensor<trapping<f32>, [2]> {}\n k(a, mut o) }\n',
        0,
        "",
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
        "0x3f800001,0x3f800001",
    ),
    (
        "witness-bug5-witness-err017",
        ["run"],
        'fn clamp_witness(signed cap, signed raw) → u32 {\n'
        '    if cap ≼ 0 ∴ 0\n    let size N ← cap\n    let saturating<u32, 0 ‥ N> idx ← raw\n    return idx\n}\n'
        'main { let u32 r ← clamp_witness(9223372036854775296, 10) }\n',
        0,
        "",
    ),
]


HOST_TARGETS = ["clif", "rust", "go", "c", "ts", "python", "swift", "wasm", "sexp", "faber"]

HOST_MATRIX_PROBES: list[tuple[str, str, list[str]]] = [
    ("u64_add", "@ public\nfn f(u64 a, u64 b) → u64 ∴ (a + b) / 2\n", ['OK', 'OK', 'OK', 'OK', 'OK', 'OK', 'OK', 'UNAVAILABLE_WASM_E1933', 'UNAVAILABLE_SEXP', 'OK']),
    ("i128", "@ public\nfn f(i128 a, i128 b) → i128 ∴ a + b\n", ['OK', 'OK', 'MSG:error: : [not_yet] the wide integer width `i128` has no carrier on the go target [wide_int_width_target_unsupported_not_yet]', 'MSG:error: : [not_yet] the wide integer width `i128` has no carrier on the c target [wide_int_width_target_unsupported_not_yet]', 'MSG:error: : [target_refusal] the wide integer width `i128` has no carrier on the ts target [hir]', 'E1765', 'OK', 'UNAVAILABLE_WASM_E1933', 'UNAVAILABLE_SEXP', 'OK']),
    ("i256", "@ public\nfn f(i256 a, i256 b) → i256 ∴ a + b\n", ['OK', 'MSG:error: : [not_yet] the wide integer width `i256` has no carrier on the rust target [wide_int_width_target_unsupported_not_yet]', 'MSG:error: : [not_yet] the wide integer width `i256` has no carrier on the go target [wide_int_width_target_unsupported_not_yet]', 'MSG:error: : [not_yet] the wide integer width `i256` has no carrier on the c target [wide_int_width_target_unsupported_not_yet]', 'MSG:error: : [target_refusal] the wide integer width `i256` has no carrier on the ts target [hir]', 'E1765', 'MSG:error: : [not_yet] SignedBits(256) on numerus is not supported in the Swift backend [swift_type_unsupported_not_yet]', 'UNAVAILABLE_WASM_E1933', 'UNAVAILABLE_SEXP', 'OK']),
    ("signed24", "@ public\nfn f(signed[24] a, signed[24] b) → signed[24] ∴ a + b\n", ['OK', 'OK', 'MSG:error: : [not_yet] the non-native integer width `signed[24]` has no carrier on the go target [non_native_int_width_target_unsupported_not_yet]', 'MSG:error: : [not_yet] the non-native integer width `signed[24]` has no carrier on the c target [non_native_int_width_target_unsupported_not_yet]', 'MSG:error: : [target_refusal] the non-native integer width `signed[24]` has no carrier on the ts target [hir]', 'E1765', 'MSG:error: : [not_yet] SignedBits(24) on numerus is not supported in the Swift backend [swift_type_unsupported_not_yet]', 'UNAVAILABLE_WASM_E1933', 'UNAVAILABLE_SEXP', 'OK']),
    ("inf", "@ public\nfn f(inf a, inf b) → inf ∴ a + b\n", ['OK', 'OK', 'E1765', 'E1765', 'E1765', 'OK', 'E1765', 'UNAVAILABLE_WASM_E1933', 'E1765', 'OK']),
    ("ranged_static", "@ public\nfn f(signed a) → saturating<u8, 0 ‥ 8> ∴ a\n", ['OK', 'OK', 'OK', 'OK', 'OK', 'E1765', 'MSG:error: : [not_yet] RangedInt is not supported in the Swift backend [swift_type_unsupported_not_yet]', 'UNAVAILABLE_WASM_E1933', 'UNAVAILABLE_SEXP', 'OK']),
    ("ranged_witness", "@ public\nfn f(signed n, signed a) → u8 {\n let size N ← n\n let saturating<u8, 0 ‥ N> x ← a\n return x\n}\n", ['OK', 'OK', 'OK', 'MSG:error: : [not_yet] unsupported on target c: range ended by a size witness (byte 62) [c_target_unsupported_not_yet]', 'MSG:error: : [target_refusal] a range ended by a size witness has no store lowering on the ts target yet: supported targets are `clif`, `rust`, `go`, and `faber` [hir]', 'E1765', 'MSG:error: : [not_yet] RangedInt is not supported in the Swift backend [swift_type_unsupported_not_yet]', 'UNAVAILABLE_WASM_E1933', 'UNAVAILABLE_SEXP', 'OK']),
    ("trap_f32", "@ public\nfn f(f32 a) → trapping<f32> ∴ a ↦ trapping<f32>\n", ['OK', 'OK', 'OK', 'MSG:error: : [not_yet] unsupported on target c: wrapping, saturating, or policy numeric type [c_target_unsupported_not_yet]', 'OK', 'OK', 'OK', 'UNAVAILABLE_WASM_E1933', 'UNAVAILABLE_SEXP', 'OK']),
    ("sat_f32", "@ public\nfn f(f32 a) → saturating<f32> ∴ a\n", ['OK', 'OK', 'OK', 'MSG:error: : [not_yet] unsupported on target c: wrapping, saturating, or policy numeric type [c_target_unsupported_not_yet]', 'OK', 'OK', 'OK', 'UNAVAILABLE_WASM_E1933', 'UNAVAILABLE_SEXP', 'OK']),
    ("ranged_f32", "@ public\nfn f(f32 a) → saturating<f32, 0.0 … 1.0> ∴ a\n", ['OK', 'E1754', 'E1754', 'E1754', 'E1754', 'E1754', 'E1754', 'E1754', 'E1754', 'OK']),
    ("fp8_43", "@ public\nfn f(f32 a) → float[4, 3] ∴ a ↦ float[4, 3]\n", ['OK', 'MSG:error: : [not_yet] the parameterized float width `float[4, 3]` has no format-aware lowering on the rust target yet [param_float_width_target_unsupported_not_yet]', 'MSG:error: : [not_yet] the parameterized float width `float[4, 3]` has no format-aware lowering on the go target yet [param_float_width_target_unsupported_not_yet]', 'MSG:error: : [not_yet] the parameterized float width `float[4, 3]` has no format-aware lowering on the c target yet [param_float_width_target_unsupported_not_yet]', 'MSG:error: : [target_refusal] the parameterized float width `float[4, 3]` has no format-aware lowering on the ts target yet [hir]', 'E1765', 'MSG:error: : [not_yet] the parameterized float width `float[4, 3]` has no format-aware lowering on the swift target yet [param_float_width_target_unsupported_not_yet]', 'UNAVAILABLE_WASM_E1933', 'UNAVAILABLE_SEXP', 'OK']),
    ("ue8m0", "@ public\nfn f(f32 a) → float[0, 8, 0] ∴ a ↦ float[0, 8, 0]\n", ['OK', 'MSG:error: : [not_yet] the parameterized float width `float[0, 8, 0]` has no format-aware lowering on the rust target yet [param_float_width_target_unsupported_not_yet]', 'MSG:error: : [not_yet] the parameterized float width `float[0, 8, 0]` has no format-aware lowering on the go target yet [param_float_width_target_unsupported_not_yet]', 'MSG:error: : [not_yet] the parameterized float width `float[0, 8, 0]` has no format-aware lowering on the c target yet [param_float_width_target_unsupported_not_yet]', 'MSG:error: : [target_refusal] the parameterized float width `float[0, 8, 0]` has no format-aware lowering on the ts target yet [hir]', 'E1765', 'MSG:error: : [not_yet] the parameterized float width `float[0, 8, 0]` has no format-aware lowering on the swift target yet [param_float_width_target_unsupported_not_yet]', 'UNAVAILABLE_WASM_E1933', 'UNAVAILABLE_SEXP', 'OK']),
    ("d64_arith", "@ public\nfn f(d64 a, d64 b) → d64 ∴ a + b\n", ['OK', 'OK', 'OK', 'OK', 'OK', 'OK', 'OK', 'UNAVAILABLE_WASM_E1933', 'UNAVAILABLE_SEXP', 'OK']),
    ("d64_sqrt", "@ public\nfn f(d64 a) → d64 ∴ √ a\n", ['OK', 'MSG:error: : [not_yet] Rust scalar `sqrt` is not supported for this float width [rust_scalar_math_width_unsupported_not_yet]', 'OK', 'MSG:error: : [not_yet] unsupported on target c: decimal numeric method (byte 29) [c_target_unsupported_not_yet]', 'OK', 'OK', 'OK', 'UNAVAILABLE_WASM_E1933', 'UNAVAILABLE_SEXP', 'OK']),
    ("dec32_4", "@ public\nfn f(decimal[32, 4] a, decimal[32, 4] b) → decimal[32, 4] ∴ a + b\n", ['OK', 'MSG:error: : [not_yet] the parameterized decimal width `decimal[32, 4]` has no width/scale-aware lowering on the rust target yet [param_decimal_width_target_unsupported_not_yet]', 'MSG:error: : [not_yet] the parameterized decimal width `decimal[32, 4]` has no width/scale-aware lowering on the go target yet [param_decimal_width_target_unsupported_not_yet]', 'MSG:error: : [not_yet] the parameterized decimal width `decimal[32, 4]` has no width/scale-aware lowering on the c target yet [param_decimal_width_target_unsupported_not_yet]', 'MSG:error: : [target_refusal] the parameterized decimal width `decimal[32, 4]` has no width/scale-aware lowering on the ts target yet [hir]', 'E1765', 'MSG:error: : [not_yet] the parameterized decimal width `decimal[32, 4]` has no width/scale-aware lowering on the swift target yet [param_decimal_width_target_unsupported_not_yet]', 'UNAVAILABLE_WASM_E1933', 'UNAVAILABLE_SEXP', 'OK']),
    ("b32", "@ public\nfn f(b32 a) → b32 ∴ ∼ a\n", ['OK', 'OK', 'OK', 'OK', 'OK', 'OK', 'OK', 'UNAVAILABLE_WASM_E1933', 'UNAVAILABLE_SEXP', 'OK']),
    ("b128", "@ public\nfn f(b128 a) → b128 ∴ ∼ a\n", ['OK', 'OK', 'MSG:error: : [not_yet] the wide raw-bits type `b128` is not yet supported on the go target [wide_bits_target_unsupported_not_yet]', 'MSG:error: : [not_yet] the wide raw-bits type `b128` is not yet supported on the c target [wide_bits_target_unsupported_not_yet]', 'MSG:error: : [target_refusal] the wide raw-bits type `b128` is not yet supported on the ts target [hir]', 'E1765', 'MSG:error: : [not_yet] non-byte raw-bits type is not supported in the Swift backend [swift_type_unsupported_not_yet]', 'UNAVAILABLE_WASM_E1933', 'UNAVAILABLE_SEXP', 'OK']),
    ("b256", "@ public\nfn f(b256 a) → b256 ∴ ∼ a\n", ['OK', 'MSG:error: : [not_yet] the wide raw-bits type `b256` is not yet supported on the rust target [wide_bits_target_unsupported_not_yet]', 'MSG:error: : [not_yet] the wide raw-bits type `b256` is not yet supported on the go target [wide_bits_target_unsupported_not_yet]', 'MSG:error: : [not_yet] the wide raw-bits type `b256` is not yet supported on the c target [wide_bits_target_unsupported_not_yet]', 'MSG:error: : [target_refusal] the wide raw-bits type `b256` is not yet supported on the ts target [hir]', 'E1765', 'MSG:error: : [not_yet] non-byte raw-bits type is not supported in the Swift backend [swift_type_unsupported_not_yet]', 'UNAVAILABLE_WASM_E1933', 'UNAVAILABLE_SEXP', 'OK']),
    ("bits12", "@ public\nfn f(bits[12] a) → bits[12] ∴ ∼ a\n", ['OK', 'MSG:error: : [not_yet] the non-byte-aligned raw-bits type `bits[12]` is not yet supported on the rust target [non_byte_bits_target_unsupported_not_yet]', 'MSG:error: : [not_yet] the non-byte-aligned raw-bits type `bits[12]` is not yet supported on the go target [non_byte_bits_target_unsupported_not_yet]', 'MSG:error: : [not_yet] the non-byte-aligned raw-bits type `bits[12]` is not yet supported on the c target [non_byte_bits_target_unsupported_not_yet]', 'MSG:error: : [target_refusal] the non-byte-aligned raw-bits type `bits[12]` is not yet supported on the ts target [hir]', 'E1765', 'MSG:error: : [not_yet] non-byte raw-bits type is not supported in the Swift backend [swift_type_unsupported_not_yet]', 'UNAVAILABLE_WASM_E1933', 'UNAVAILABLE_SEXP', 'OK']),
    ("cf32", "@ public\nfn f() → cf32 ∴ cf32 { re ← 1.0, im ← 2.0 }\n", ['OK', 'MSG:error: : [not_yet] the complex type `cf32` has no lowering on the rust target yet [complex_type_target_unsupported_not_yet]', 'MSG:error: : [not_yet] the complex type `cf32` has no lowering on the go target yet [complex_type_target_unsupported_not_yet]', 'MSG:error: : [not_yet] the complex type `cf32` has no lowering on the c target yet [complex_type_target_unsupported_not_yet]', 'MSG:error: : [target_refusal] the complex type `cf32` has no lowering on the ts target yet [hir]', 'E1765', 'MSG:error: : [not_yet] the complex type `cf32` has no lowering on the swift target yet [complex_type_target_unsupported_not_yet]', 'UNAVAILABLE_WASM_E1933', 'UNAVAILABLE_SEXP', 'OK']),
    ("fma64", "@ public\nfn f(f64 a, f64 b, f64 c) → f64 ∴ a.fma(b, c)\n", ['OK', 'OK', 'OK', 'OK', 'MSG:error: : [target_refusal] TypeScript target has no guaranteed fused multiply-add for `fma` [hir]', 'E1765', 'OK', 'UNAVAILABLE_WASM_E1933', 'UNAVAILABLE_SEXP', 'OK']),
    ("ldexp64", "@ public\nfn f(f64 a, i32 k) → f64 ∴ a.ldexp(k)\n", ['OK', 'OK', 'OK', 'MSG:error: : [not_yet] unsupported on target c: float method outside the subset (byte 36) [c_target_unsupported_not_yet]', 'OK', 'E1765', 'OK', 'UNAVAILABLE_WASM_E1933', 'UNAVAILABLE_SEXP', 'OK']),
]


EMITTED_CODE_NEEDLES: dict[tuple[str, str], str] = {
    ("sat_f32", "swift"): "if v.isNaN",
    ("fma64", "go"): "math.FMA(p_a, float64(p_b), float64(p_c))",
    ("fma64", "swift"): "_c.addingProduct(_a, _b)",
    ("ldexp64", "rust"): "f64::from_bits",
    ("ldexp64", "go"): "math.Ldexp(__x, int(__k))",
    ("ldexp64", "ts"): "__x * (2 ** __n)",
    ("ldexp64", "swift"): "Double(bitPattern: UInt64(n + 1023) << 52)",
    ("u64_add", "rust"): "faber::exact::add",
    ("u64_add", "go"): "rt.InfAdd",
    ("u64_add", "c"): "faber_add",
    ("u64_add", "ts"): "BigInt(p_a) + BigInt(p_b)",
    ("u64_add", "swift"): "faberXAdd",
}


KIR_TARGETS = ["cranelift", "metal", "nvptx", "amdgcn", "wgsl"]

KIR_MATRIX_PROBES: list[tuple[str, str, list[str]]] = [
    ("k_f32", "@ public\nkernel k(tf32[1] a, mut tf32[1] o) → void { for from a at [i] thread lane let x { o[[i]] ← x + 1.0 } }\n", ['OK', 'OK', 'OK', 'OK', 'OK']),
    ("k_i32_u32", "@ public\nkernel k(tensor<i32, [1]> a, tensor<u32, [1]> b, mut tensor<i32, [1]> oa, mut tensor<u32, [1]> ob) → void { for from a at [i] thread lane let x { oa[[i]] ← x + 1\n ob[[i]] ← b[[i]] + 1 } }\n", ['OK', 'OK', 'OK', 'OK', 'OK']),
    ("k_i64", "@ public\nkernel k(tensor<i64, [1]> a, mut tensor<i64, [1]> o) → void { for from a at [i] thread lane let x { o[[i]] ← x } }\n", ['OK', 'OK', 'OK', 'OK', 'E0478']),
    ("k_u64", "@ public\nkernel k(tensor<u64, [1]> a, mut tensor<u64, [1]> o) → void { for from a at [i] thread lane let x { o[[i]] ← x } }\n", ['OK', 'OK', 'OK', 'OK', 'E0478']),
    ("k_f64", "@ public\nkernel k(tensor<f64, [1]> a, mut tensor<f64, [1]> o) → void { for from a at [i] thread lane let x { o[[i]] ← x + 1.0 } }\n", ['OK', 'E0478', 'OK', 'E0478', 'E0478']),
    ("k_f16", "@ public\nkernel k(tensor<f16, [1]> a, mut tensor<f16, [1]> o) → void { for from a at [i] thread lane let x { o[[i]] ← x + 1.0 } }\n", ['OK', 'OK', 'OK', 'OK', 'E0478']),
    ("k_bf16", "@ public\nkernel k(tensor<bf16, [1]> a, mut tensor<bf16, [1]> o) → void { for from a at [i] thread lane let x { o[[i]] ← x + 1.0 } }\n", ['OK', 'OK', 'OK', 'OK', 'E0478']),
    ("k_fma", "@ public\nkernel k(tf32[1] a, mut tf32[1] o) → void { for from a at [i] thread lane let x { o[[i]] ← x.fma(x, 1.0) } }\n", ['OK', 'OK', 'OK', 'OK', 'OK']),
    ("k_d64_arith", "@ public\nkernel k(tensor<d64, [1]> a, mut tensor<d64, [1]> o) → void { for from a at [i] thread lane let x { o[[i]] ← x + 1.0 } }\n", ['E0478', 'E0478', 'E0478', 'E0478', 'E0478']),
    ("k_d64_sqrt", "@ public\nkernel k(tensor<d64, [1]> a, mut tensor<d64, [1]> o) → void { for from a at [i] thread lane let x { o[[i]] ← √ x } }\n", ['OK', 'OK', 'OK', 'OK', 'E0478']),
    ("k_wrap_u64", "@ public\nkernel k(tensor<wrapping<u64>, [1]> a, mut tensor<wrapping<u64>, [1]> o) → void { for from a at [i] thread lane let x { o[[i]] ← x + x } }\n", ['OK', 'OK', 'OK', 'OK', 'E0478']),
    ("k_ranged_sat", "@ public\nkernel k(tensor<i32, [1]> a, mut tensor<saturating<i32, 0 … 10>, [1]> o) → void { for from a at [i] thread lane let x { o[[i]] ← x } }\n", ['OK', 'OK', 'OK', 'OK', 'OK']),
    ("k_ranged_wrap", "@ public\nkernel k(tensor<i32, [1]> a, mut tensor<wrapping<i32, 0 … 9>, [1]> o) → void { for from a at [i] thread lane let x { o[[i]] ← x } }\n", ['OK', 'OK', 'OK', 'OK', 'E0478']),
    ("k_ranged_trap", "@ public\nkernel k(tensor<i32, [1]> a, mut tensor<trapping<i32, 0 … 10>, [1]> o) → void { for from a at [i] thread lane let x { o[[i]] ← x } }\n", ['OK', 'OK', 'OK', 'OK', 'OK']),
    ("k_trap_f32", "@ public\nkernel k(tf32[1] a, mut tensor<trapping<f32>, [1]> o) → void { for from a at [i] thread lane let x { o[[i]] ← x ↦ trapping<f32> } }\n", ['OK', 'OK', 'OK', 'OK', 'OK']),
    ("k_ro_s24", "@ public\nkernel k(tensor<signed[24], [4]> a, mut tensor<i32, [4]> o) → void { for from a at [i] thread lane let x { o[[i]] ← x } }\n", ['OK', 'OK', 'OK', 'OK', 'E0478']),
    ("k_mut_s24", "@ public\nkernel k(mut tensor<signed[24], [4]> o) → void { for exclusive 4 thread lane let i { o[[i]] ← 1 } }\n", ['E0682', 'E0682', 'E0682', 'E0682', 'E0682']),
    ("k_i128", "@ public\nkernel k(tensor<i128, [1]> a, mut tensor<i128, [1]> o) → void { for from a at [i] thread lane let x { o[[i]] ← x } }\n", ['E1747', 'E1747', 'E1747', 'E1747', 'E1747']),
    ("k_fp8", "@ public\nkernel k(tensor<float[4, 3], [1]> a, mut tensor<float[4, 3], [1]> o) → void { for from a at [i] thread lane let x { o[[i]] ← x } }\n", ['E0478', 'E0478', 'E0478', 'E0478', 'E0478']),
    ("k_ue8m0", "@ public\nkernel k(tensor<float[0, 8, 0], [1]> a, mut tensor<float[0, 8, 0], [1]> o) → void { for from a at [i] thread lane let x { o[[i]] ← x } }\n", ['E0478', 'E0478', 'E0478', 'E0478', 'E0478']),
    ("k_u64_ov", "@ public\nkernel k(tensor<u64, [1]> a, mut tensor<u64, [1]> o) → void { for from a at [i] thread lane let x { o[[i]] ← x + x } }\n", ['E0696', 'E0696', 'E0696', 'E0696', 'E0696']),
    ("k_sat_u64_ov", "@ public\nkernel k(tensor<saturating<u64>, [1]> a, mut tensor<saturating<u64>, [1]> o) → void { for from a at [i] thread lane let x { o[[i]] ← x + x } }\n", ['E0696', 'E0696', 'E0696', 'E0696', 'E0696']),
    ("k_sat_f32", "@ public\nkernel k(tf32[1] a, mut tf32[1] o) → void { for from a at [i] thread lane let x { let saturating<f32> s ← x\n o[[i]] ← s ↦ f32 } }\n", ['E0691', 'E0691', 'E0691', 'E0691', 'E0691']),
    ("k_ranged_f32", "@ public\nkernel k(tf32[1] a, mut tf32[1] o) → void { for from a at [i] thread lane let x { let saturating<f32, 0.0 … 1.0> s ← x\n o[[i]] ← s ↦ f32 } }\n", ['E0684', 'E0684', 'E0684', 'E0684', 'E0684']),
]


KIR_CPU_RUN_PROBES: list[tuple[str, str, int, str]] = [
    (
        "cpu_f32_i32_u32",
        'import from "norma:console"\n@ public\nkernel k(tf32[1] a, tensor<i32, [1]> b, tensor<u32, [1]> c, mut tf32[1] oa, mut tensor<i32, [1]> ob, mut tensor<u32, [1]> oc) → void {\n'
        '    for from a at [i] thread lane let x { oa[[i]] ← x + 1.0\n ob[[i]] ← b[[i]] + 2\n oc[[i]] ← c[[i]] + 3 }\n}\n'
        'main {\n    let tf32[1] a ↤ [1.5]\n    let tensor<i32, [1]> b ↤ [-5]\n    let tensor<u32, [1]> c ↤ [7]\n'
        '    mut tf32[1] oa ← tf32[1] {}\n    mut tensor<i32, [1]> ob ← tensor<i32, [1]> {}\n    mut tensor<u32, [1]> oc ← tensor<u32, [1]> {}\n'
        '    k(a, b, c, mut oa, mut ob, mut oc)\n    console.out ⇇ "§,§,§\\n"(oa[[0]], ob[[0]], oc[[0]])\n}\n',
        0,
        "2.5,-3,10",
    ),
    (
        "cpu_i64_u64",
        'import from "norma:console"\n@ public\nkernel k(tensor<i64, [1]> a, tensor<u64, [1]> b, mut tensor<i64, [1]> oa, mut tensor<u64, [1]> ob) → void {\n'
        '    for from a at [i] thread lane let x { oa[[i]] ← x\n ob[[i]] ← b[[i]] }\n}\n'
        'main {\n    let tensor<i64, [1]> a ↤ [-9]\n    let tensor<u64, [1]> b ↤ [42]\n'
        '    mut tensor<i64, [1]> oa ← tensor<i64, [1]> {}\n    mut tensor<u64, [1]> ob ← tensor<u64, [1]> {}\n'
        '    k(a, b, mut oa, mut ob)\n    console.out ⇇ "§,§\\n"(oa[[0]], ob[[0]])\n}\n',
        0,
        "-9,42",
    ),
    (
        "cpu_f64",
        'import from "norma:console"\n@ public\nkernel k(tensor<f64, [1]> a, mut tensor<f64, [1]> o) → void {\n'
        '    for from a at [i] thread lane let x { o[[i]] ← x + 0.25 }\n}\n'
        'main {\n    let tensor<f64, [1]> a ↤ [1.5]\n    mut tensor<f64, [1]> o ← tensor<f64, [1]> {}\n'
        '    k(a, mut o)\n    console.out ⇇ "§\\n"(o[[0]])\n}\n',
        0,
        "1.75",
    ),
    (
        "cpu_f16_bf16",
        'import from "norma:console"\n@ public\nkernel k(tensor<f16, [1]> a, tensor<bf16, [1]> b, mut tensor<f16, [1]> oa, mut tensor<bf16, [1]> ob) → void {\n'
        '    for from a at [i] thread lane let x { oa[[i]] ← x + 1.0\n ob[[i]] ← b[[i]] + 2.0 }\n}\n'
        'main {\n    let tensor<f16, [1]> a ↤ [1.5]\n    let tensor<bf16, [1]> b ↤ [3.0]\n'
        '    mut tensor<f16, [1]> oa ← tensor<f16, [1]> {}\n    mut tensor<bf16, [1]> ob ← tensor<bf16, [1]> {}\n'
        '    k(a, b, mut oa, mut ob)\n    console.out ⇇ "§,§\\n"(oa[[0]], ob[[0]])\n}\n',
        0,
        "2.5,5.0",
    ),
    (
        "cpu_fma",
        'import from "norma:console"\n@ public\nkernel k(tf32[1] a, mut tf32[1] o) → void {\n'
        '    for from a at [i] thread lane let x { o[[i]] ← x.fma(x, -1.0000002) }\n}\n'
        'main {\n    let tf32[1] a ↤ [1.0000001]\n    mut tf32[1] o ← tf32[1] {}\n'
        '    k(a, mut o)\n    console.out ⇇ "§\\n"(o[[0]])\n}\n',
        0,
        "0.000000000000014210855",
    ),
    (
        "cpu_d64_arith_sqrt",
        'import from "norma:console"\n@ public\nkernel k(tensor<d64, [2]> a, mut tensor<d64, [2]> o) → void {\n'
        '    for from a at [i] thread lane let x { o[[i]] ← √ (x + 1.0) }\n}\n'
        'main {\n    mut tensor<d64, [2]> a ← tensor<d64, [2]> {}\n    a[[0]] ← 1.0\n    a[[1]] ← 8.0\n'
        '    mut tensor<d64, [2]> o ← tensor<d64, [2]> {}\n'
        '    k(a, mut o)\n    console.out ⇇ "§,§\\n"(o[[0]], o[[1]])\n}\n',
        65,
        "E0478",
    ),
    (
        "cpu_ranged_sat_wrap",
        'import from "norma:console"\n@ public\nkernel k(tensor<i32, [2]> a, mut tensor<saturating<i32, 0 … 10>, [2]> os, mut tensor<wrapping<i32, 0 … 9>, [2]> ow) → void {\n'
        '    for from a at [i] thread lane let x { os[[i]] ← x\n ow[[i]] ← x }\n}\n'
        'main {\n    let tensor<i32, [2]> a ↤ [-1, 13]\n'
        '    mut tensor<saturating<i32, 0 … 10>, [2]> os ← tensor<saturating<i32, 0 … 10>, [2]> {}\n'
        '    mut tensor<wrapping<i32, 0 … 9>, [2]> ow ← tensor<wrapping<i32, 0 … 9>, [2]> {}\n'
        '    k(a, mut os, mut ow)\n    console.out ⇇ "§,§|§,§\\n"(os[[0]], os[[1]], ow[[0]], ow[[1]])\n}\n',
        0,
        "0,10|9,3",
    ),
    (
        "cpu_ranged_trap_e0474",
        '@ public\nkernel k(tensor<i32, [1]> a, mut tensor<trapping<i32, 0 … 10>, [1]> o) → void {\n'
        '    for from a at [i] thread lane let x { o[[i]] ← x }\n}\n'
        'main {\n    let tensor<i32, [1]> a ↤ [11]\n    mut tensor<trapping<i32, 0 … 10>, [1]> o ← tensor<trapping<i32, 0 … 10>, [1]> {}\n'
        '    k(a, mut o)\n}\n',
        70,
        "E0474",
    ),
    (
        "cpu_ro_s24",
        '@ public\nkernel k(tensor<signed[24], [2]> a, mut tensor<i32, [2]> o) → void {\n'
        '    for from a at [i] thread lane let x { o[[i]] ← x }\n}\n'
        'main {\n    mut tensor<signed[24], [2]> a ← tensor<signed[24], [2]> {}\n'
        '    a[[0]] ← -7\n    a[[1]] ← 42\n'
        '    mut tensor<i32, [2]> o ← tensor<i32, [2]> {}\n'
        '    k(a, mut o)\n}\n',
        0,
        "",
    ),
    (
        "cpu_i128_refused",
        '@ public\nkernel k(tensor<i128, [1]> a, mut tensor<i128, [1]> o) → void {\n'
        '    for from a at [i] thread lane let x { o[[i]] ← x }\n}\n'
        'main {\n    let tensor<i128, [1]> a ↤ [1]\n    mut tensor<i128, [1]> o ← tensor<i128, [1]> {}\n'
        '    k(a, mut o)\n}\n',
        65,
        "E0478",
    ),
    (
        "cpu_fp8_refused",
        '@ public\nkernel k(tensor<float[4, 3], [1]> a, mut tensor<float[4, 3], [1]> o) → void {\n'
        '    for from a at [i] thread lane let x { o[[i]] ← x }\n}\n'
        'main {\n    let tensor<float[4, 3], [1]> a ↤ [1.0]\n    mut tensor<float[4, 3], [1]> o ← tensor<float[4, 3], [1]> {}\n'
        '    k(a, mut o)\n}\n',
        65,
        "E0478",
    ),
    (
        "cpu_ue8m0_refused",
        '@ public\nkernel k(tensor<float[0, 8, 0], [1]> a, mut tensor<float[0, 8, 0], [1]> o) → void {\n'
        '    for from a at [i] thread lane let x { o[[i]] ← x }\n}\n'
        'main {\n    let tensor<float[0, 8, 0], [1]> a ↤ [2.0]\n    mut tensor<float[0, 8, 0], [1]> o ← tensor<float[0, 8, 0], [1]> {}\n'
        '    k(a, mut o)\n}\n',
        65,
        "E0478",
    ),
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

        p = tmpdir / "check_bits_cast.fab"
        p.write_text("main { let b8 a ← 1\n let u16 u ↤ a }\n", encoding="utf-8")
        tasks.append(("check:bits-cast-accepted", ["check"], p, "OK", None))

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
            for target, exp in zip(HOST_TARGETS, expected_row, strict=True):
                needle = EMITTED_CODE_NEEDLES.get((row_name, target))
                tasks.append((f"host:{row_name}:{target}", ["emit", "-t", target], p, exp, needle))

        for row_name, src, expected_row in KIR_MATRIX_PROBES:
            p = tmpdir / f"kir_{row_name}.fab"
            p.write_text(src, encoding="utf-8")
            for target, exp in zip(KIR_TARGETS, expected_row, strict=True):
                tasks.append((f"kir:{row_name}:{target}", ["emit", "-t", "kir", "--kir-target", target], p, exp, None))

        for name, src, expected_rc, needle in KIR_CPU_RUN_PROBES:
            p = tmpdir / f"cpu_{name}.fab"
            p.write_text(src, encoding="utf-8")
            tasks.append((f"cpu:{name}", ["run", "--device", "cpu"], p, f"RC:{expected_rc}", needle))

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
                if res.returncode != want_rc:
                    return f"{label}: expected rc={want_rc}, got rc={res.returncode}: {combined.strip()[:140]}"
                if needle is not None:
                    if want_rc == 0:
                        expected_stdout = f"{needle}\n" if needle else ""
                        if res.stdout != expected_stdout:
                            return f"{label}: expected exact stdout {expected_stdout!r}, got {res.stdout[:140]!r}"
                    elif needle not in combined:
                        return f"{label}: expected '{needle}' in output, got: {combined.strip()[:140]}"
                return None
            if exp == "UNAVAILABLE_WASM_E1933":
                if res.returncode != 70 or "error[E1933]" not in combined or "plugin_schema=169 host_schema=173" not in combined:
                    return f"{label}: expected incompatible wasm plugin E1933 (169/173), got rc={res.returncode}: {combined.strip()[:140]}"
                return None
            if exp == "UNAVAILABLE_SEXP":
                if res.returncode != 69 or "no executable `faber-emit-sexp`" not in combined:
                    return f"{label}: expected unavailable sexp plugin, got rc={res.returncode}: {combined.strip()[:140]}"
                return None
            if exp.startswith("MSG:"):
                if res.returncode != 70 or exp[4:] not in combined:
                    return f"{label}: expected rc=70 and {exp[4:]!r}, got rc={res.returncode}: {combined.strip()[:140]}"
                return None
            if exp.startswith("TAG:"):
                tag = exp.split(":", 1)[1]
                if res.returncode != 70 or f"[{tag}]" not in combined:
                    return f"{label}: expected rc=70 and [{tag}], got rc={res.returncode}: {combined.strip()[:140]}"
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

    unavailable_wasm = sum(item[3] == "UNAVAILABLE_WASM_E1933" for item in tasks)
    unavailable_sexp = sum(item[3] == "UNAVAILABLE_SEXP" for item in tasks)
    # Check the aggregate counts in Section 7 as well as each individual result.
    host = [task[3] for task in tasks if task[0].startswith("host:")]
    emitted = host.count("OK")
    unavailable = unavailable_wasm + unavailable_sexp
    restricted = len(host) - emitted - unavailable
    counts = f"{emitted} produced output and {restricted} encountered a compiler or target restriction"
    section = Path(__file__).resolve().parents[1] / "sections/07-targets-diagnostics-tradeoffs.tex"
    if len(host) != 220 or unavailable != 41 or counts not in section.read_text(encoding="utf-8"):
        raise RuntimeError(f"host matrix and Section 7 disagree: {counts}, {unavailable} unavailable")
    print(f"[build] Host matrix: {counts}, {unavailable} unavailable.")
    print(f"[build] Verified {len(tasks)} probes: {unavailable_wasm} wasm plugin incompatibilities, "
          f"{unavailable_sexp} missing sexp plugins, and "
          f"{len(tasks) - unavailable_wasm - unavailable_sexp} other asserted outcomes.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
