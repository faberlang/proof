#!/usr/bin/env python3
"""Verify 100% of Paper 08's cited diagnostic codes, narrowing/invalidation rules,
Table 4 numeric witnesses, Table 5 multi-target carried reductions, runtime traps,
GPU Metal proven-index elision, and branch-free TypeScript policy specialization live.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys
import tempfile


# (probe_name, source, expected_codes, require_nonzero_exit)
DIAG_PROBES: list[tuple[str, str, tuple[str, ...], bool]] = [
    # Section 2: Narrowing & versioned container lengths
    (
        "append_invalidates_len",
        "fn f(mut list<int> xs, int i) → int {\n"
        "    if i ≽ 0 and i ≺ xs.length() {\n"
        "        xs.append(1)\n"
        "        return xs.at(i)\n"
        "    }\n"
        "    return 0\n"
        "}\nmain { }",
        ("E1137",),
        True,
    ),
    (
        "unrelated_list_mutation_invalidates",
        "fn f(list<int> xs, mut list<int> other, int i) → int {\n"
        "    if i ≽ 0 and i ≺ xs.length() {\n"
        "        other.append(1)\n"
        "        return xs.at(i)\n"
        "    }\n"
        "    return 0\n"
        "}\nmain { }",
        ("E1137",),
        True,
    ),
    (
        "pure_call_invalidates_list_len",
        "fn bump(int x) pure → int { return x + 1 }\n"
        "fn f(list<int> xs, int i) → int {\n"
        "    if i ≽ 0 and i ≺ xs.length() {\n"
        "        let int ? ← bump(i)\n"
        "        return xs.at(i)\n"
        "    }\n"
        "    return 0\n"
        "}\nmain { }",
        ("E1137",),
        True,
    ),
    (
        "literal_zero_at_unproven",
        "fn f(list<int> xs) → int {\n"
        "    if xs.length() ≻ 0 { return xs.at(0) }\n"
        "    return 0\n"
        "}\nmain { }",
        ("E1137",),
        True,
    ),
    (
        "compound_index_at_unproven",
        "fn f(list<int> xs, int i) → int {\n"
        "    if i ≽ 0 and i + 1 ≺ xs.length() { return xs.at(i + 1) }\n"
        "    return 0\n"
        "}\nmain { }",
        ("E1137",),
        True,
    ),
    (
        "nonlinear_index_unproven",
        "fn f(list<int> xs, int i) → int {\n"
        "    if i ≽ 0 and i * i ≺ xs.length() { return xs.at(i * i) }\n"
        "    return 0\n"
        "}\nmain { }",
        ("E1137",),
        True,
    ),
    (
        "interprocedural_helper_unproven",
        "fn valid(list<int> xs, int i) → bool { return i ≽ 0 and i ≺ xs.length() }\n"
        "fn f(list<int> xs, int i) → int {\n"
        "    if valid(xs, i) { return xs.at(i) }\n"
        "    return 0\n"
        "}\nmain { }",
        ("E1137",),
        True,
    ),
    (
        "short_circuit_or_no_narrow",
        "fn f(string ∪ none s) → bool { return s ≡ null or s.length() ≡ 0 }\nmain { }",
        ("E0539",),
        True,
    ),
    (
        "union_is_mutable_no_narrow",
        "fn f(int ∪ string init) → int {\n"
        "    mut int ∪ string v ← init\n"
        "    if v is string { return v.length() }\n"
        "    return 0\n"
        "}\nmain { }",
        ("E0545",),
        True,
    ),
    (
        "assert_ignores_field_fact",
        "class Box { let string ∪ none s }\n"
        "fn f(Box b) → int {\n"
        "    assert b.s ≢ null\n"
        "    return b.s.length()\n"
        "}\nmain { }",
        ("E0539",),
        True,
    ),
    (
        "view_missing_product_fact",
        "fn f<size H, size DH, size QD>(tf32[H, DH] x) → tf32[QD] {\n"
        "    return x.view<tf32[QD]>()\n"
        "}\nmain { }",
        ("E1274",),
        True,
    ),
    (
        "view_literal_factor_declined",
        "fn f<size H, size QD>(tf32[2, H] x) → tf32[QD] {\n"
        "    assert 2 * H ≡ QD\n"
        "    return x.view<tf32[QD]>()\n"
        "}\nmain { }",
        ("E1274",),
        True,
    ),
    # Section 3: Indexing & contracts
    (
        "take_not_discharged",
        "fn f(list<int> xs, int k) → list<int> {\n"
        "    if 0 ≼ k and k ≼ xs.length() { return xs.take(k) }\n"
        "    return empty\n"
        "}\nmain { }",
        ("E1137",),
        True,
    ),
    (
        "kernel_unproven_index_W0053",
        "@ public\n"
        "kernel k_unproven(tf32[8] x, mut tf32[8] y, i32 k) → void {\n"
        "    for from x at [i] thread lane {\n"
        "        y[[i]] ← x[[k]]\n"
        "    }\n"
        "}\nmain { }",
        ("W0053",),
        False,
    ),
    (
        "edge_view_escape",
        "fn f(tf32[4] x) → tf32[4] { return x.shift([1]).edge<clamp>() }\nmain { }",
        ("E1572",),
        True,
    ),
    # Section 4: Policy generics
    (
        "trailing_via_call",
        "fn f<via P ∈ [sum, max]>(int x) → int { return x }\n"
        "main { let int ? ← f(1) via sum }",
        ("E0377",),
        True,
    ),
    (
        "policy_dup_member",
        "fn f<via P ∈ [a, a]>(int x) → int { return x }\nmain { }",
        ("E1229",),
        True,
    ),
    (
        "policy_bad_default",
        "fn f<via P ∈ [a, b] = c>(int x) → int { return x }\nmain { }",
        ("E1228",),
        True,
    ),
    (
        "policy_subset_fail",
        "fn inner<via P ∈ [a, b]>(int x) → int { return x }\n"
        "fn outer<via Q>(int x) → int { return inner<via Q>(x) }\nmain { }",
        ("E1230",),
        True,
    ),
    (
        "policy_dispatch_unbounded",
        "fn f<via P>(int x) → int {\n"
        "    match P { case a { return x } default { return 0 } }\n"
        "}\nmain { }",
        ("E1707",),
        True,
    ),
    (
        "policy_dispatch_qualified",
        "enum Mode { fast, safe }\n"
        "fn f<via P ∈ Mode>(int x) → int {\n"
        "    match P { case Mode.fast { return x } case safe { return 0 } }\n"
        "}\nmain { }",
        ("E1708",),
        True,
    ),
    (
        "policy_dispatch_non_exhaustive",
        "fn f<via P ∈ [a, b]>(int x) → int {\n"
        "    match P { case a { return x } }\n"
        "}\nmain { }",
        ("E1515",),
        True,
    ),
    (
        "policy_dispatch_duplicate_arm",
        "fn f<via P ∈ [a, b]>(int x) → int {\n"
        "    match P { case a { return x } case a { return 0 } case b { return 1 } }\n"
        "}\nmain { }",
        ("E1521",),
        True,
    ),
    (
        "policy_value_position",
        "fn f<via P ∈ [a, b]>() → void { let _ ? ← P }\nmain { }",
        ("E0505",),
        True,
    ),
    (
        "policy_hole_in_sig",
        "class Tag<via P ∈ [a, b]> { let int v }\n"
        "fn f(Tag<via _> t) → int { return t.v }\nmain { }",
        ("E0704",),
        True,
    ),
    (
        "policy_hole_requires_via",
        "class Tag<via P ∈ [a, b]> { let int v }\n"
        "fn f<via P ∈ [a, b]>(Tag<via P> t) → int { return t.v }\n"
        "main {\n"
        "    let Tag<via a> t ← Tag<via a> { v ← 1 }\n"
        "    let int ? ← f<_>(t)\n"
        "}",
        ("E0705",),
        True,
    ),
    (
        "policy_hole_unsolved",
        "fn f<via P ∈ [a, b] = a>(int x) → int { return x }\n"
        "main { let int ? ← f<via _>(1) }",
        ("E0706",),
        True,
    ),
    (
        "policy_hole_conflict",
        "class Tag<via P ∈ [a, b]> { let int v }\n"
        "fn same<via P ∈ [a, b]>(Tag<via P> x, Tag<via P> y) → int { return x.v + y.v }\n"
        "main {\n"
        "    let Tag<via a> x ← Tag<via a> { v ← 1 }\n"
        "    let Tag<via b> y ← Tag<via b> { v ← 2 }\n"
        "    let int ? ← same<via _>(x, y)\n"
        "}",
        ("E1719",),
        True,
    ),
    (
        "policy_reduce_needs_expected",
        "fn f<via Op ∈ [sum, max]>(tf32[3] xs) → f32 {\n"
        "    let _ r ← reduce via Op from xs\n"
        "    return r\n"
        "}\nmain { }",
        ("E1791",),
        True,
    ),
    (
        "policy_convert_inferred_sink",
        "fn f<via R>(f64 x) → i64 {\n"
        "    do { return x ↦ i64 via R } catch err { return 0 }\n"
        "}\nmain { }",
        ("E1788",),
        True,
    ),
    # Section 5: Stratified generics (including all 7 arg + 7 default codes + E1148 + E1347)
    (
        "order_type_after_size",
        "fn f<size N, T>(T x) → T { return x }\nmain { }",
        ("E0337",),
        True,
    ),
    (
        "order_size_after_via",
        "fn f<via P, size N>(int x) → int { return x }\nmain { }",
        ("E0334",),
        True,
    ),
    (
        "default_not_trailing",
        "fn f<T = int, U>(T a, U b) → T { return a }\nmain { }",
        ("E0332",),
        True,
    ),
    (
        "implements_bound_unsatisfied",
        "interface Showable { fn show() → string }\n"
        "fn f<T implements Showable>(T x) → string { return x.show() }\n"
        "main { let string ? ← f<int>(1) }",
        ("E1148",),
        True,
    ),
    (
        "float_bad_default",
        "fn id_f<float F = i32>(F x) → F { return x }\nmain { }",
        ("E1139",),
        True,
    ),
    (
        "float_rejects_i32",
        "fn id_f<float F>(F x) → F { return x }\nmain { let _ ? ← id_f<i32>(1 ↦ i32) }",
        ("E1140",),
        True,
    ),
    (
        "float_rejects_param_float",
        "fn id_f<float F>(F x) → F { return x }\n"
        "fn g(float[4, 3] x) → float[4, 3] { return id_f<float[4, 3]>(x) }\nmain { }",
        ("E1140",),
        True,
    ),
    (
        "signed_bad_default",
        "fn id_s<signed I = u32>(I x) → I { return x }\nmain { }",
        ("E1251",),
        True,
    ),
    (
        "signed_rejects_int",
        "fn id_s<signed I>(I x) → I { return x }\nmain { let _ ? ← id_s<int>(1) }",
        ("E1252",),
        True,
    ),
    (
        "unsigned_bad_default",
        "fn id_u<unsigned U = i32>(U x) → U { return x }\nmain { }",
        ("E1297",),
        True,
    ),
    (
        "unsigned_rejects_i32",
        "fn id_u<unsigned U>(U x) → U { return x }\nmain { let _ ? ← id_u<i32>(1 ↦ i32) }",
        ("E1299",),
        True,
    ),
    (
        "bits_bad_default",
        "fn id_b<bits B = u8>(B x) → B { return x }\nmain { }",
        ("E1109",),
        True,
    ),
    (
        "bits_rejects_u8",
        "fn id_b<bits B>(B x) → B { return x }\nmain { let _ ? ← id_b<u8>(1 ↦ u8) }",
        ("E1110",),
        True,
    ),
    (
        "word_bad_default",
        "fn id_w<word W = b8>(W x) → W { return x }\nmain { }",
        ("E1307",),
        True,
    ),
    (
        "word_rejects_b8",
        "fn id_w<word W>(W x) → W { return x }\nmain { let _ ? ← id_w<b8>((1 ↦ u8) ↦ b8) }",
        ("E1308",),
        True,
    ),
    (
        "page_bad_default",
        "fn id_p<page P = b32>(P x) → P { return x }\nmain { }",
        ("E1221",),
        True,
    ),
    (
        "page_rejects_b32",
        "fn id_p<page P>(P x) → P { return x }\nmain { let _ ? ← id_p<b32>((1 ↦ u32) ↦ b32) }",
        ("E1222",),
        True,
    ),
    (
        "decimal_bad_default",
        "fn id_d<decimal D = f64>(D x) → D { return x }\nmain { }",
        ("E1805",),
        True,
    ),
    (
        "decimal_rejects_bare",
        "fn id_d<decimal D>(D x) → D { return x }\nmain { let _ ? ← id_d<decimal>(1.0 ↦ d64) }",
        ("E1806",),
        True,
    ),
    (
        "size_mut_refused",
        "main { mut size N ← 4 }",
        ("E0313",),
        True,
    ),
    (
        "size_bare_top_level",
        "size N = 4\nmain { }",
        ("E0314",),
        True,
    ),
    (
        "size_let_eq_refused",
        "main { let size N = 4 }",
        ("E0315",),
        True,
    ),
    (
        "size_const_non_literal",
        "const int X = 4\nconst size N = X\nmain { }",
        ("E0316",),
        True,
    ),
    (
        "size_let_uninitialized",
        "main { let size N }",
        ("E0317",),
        True,
    ),
    (
        "size_missing_echo",
        "fn f<size N>() → int { return N }\nmain { let int ? ← f<4>() }",
        ("E1570",),
        True,
    ),
    (
        "size_cannot_infer",
        "fn f<size N>() → int { return N }\nmain { let int ? ← f() }",
        ("E1332",),
        True,
    ),
    (
        "spec_time_overflow_i8",
        "fn store_200<signed I>() → I {\n"
        "    let I x ← 200\n"
        "    return x\n"
        "}\n"
        "main { let i8 ? ← store_200<i8>() }",
        ("E1069",),
        True,
    ),
    (
        "spec_time_bitcast_width_mismatch",
        "fn low_nibble<bits B, unsigned U>(B v, U zero) → U { return ((v ∧ 0x0f) ↦ U) + zero }\n"
        "main { let u16 ? ← low_nibble((0xab ↦ u8) ↦ b8, 0 ↦ u16) }",
        ("E1347",),
        True,
    ),
    # Section 6: Unified iteration
    (
        "for_while_and_until",
        "main { for exclusive 4 let i while i ≺ 3 until i ≡ 2 { } }",
        ("E1825",),
        True,
    ),
    (
        "for_while_on_comma_head",
        "main { for exclusive 3, exclusive 3 let i, j while i ≺ 2 { } }",
        ("E1827",),
        True,
    ),
    (
        "for_while_on_thread_loop",
        "@ public\n"
        "kernel k_thr(tf32[4] x) → void { for from x at [i] thread lane while i ≺ 2 { } }\n"
        "main { }",
        ("E1828",),
        True,
    ),
    (
        "for_binder_type_prefix",
        "main { for exclusive 4 let f32 i { } }",
        ("E0367",),
        True,
    ),
    (
        "reduce_until_guard",
        "main { let int ? ← reduce via sum exclusive 4 let i until i ≡ 2 { return i } }",
        ("E1769",),
        True,
    ),
    (
        "reduce_via_on_list",
        "main {\n"
        "    let list<int> xs ← [1, 2, 3]\n"
        "    let int ? ← reduce via sum from xs\n"
        "}",
        ("E1027",),
        True,
    ),
    (
        "reduce_via_and_carry",
        "main {\n"
        "    let list<int> xs ← [1, 2]\n"
        "    let int ? ← reduce via sum from xs carry 0 as acc let x { return acc + x }\n"
        "}",
        ("E0225",),
        True,
    ),
    (
        "reduce_impure_write",
        "main {\n"
        "    mut int side ← 0\n"
        "    let int ? ← reduce via sum exclusive 3 let i {\n"
        "        side ← side + i\n"
        "        return i\n"
        "    }\n"
        "}",
        ("E0992",),
        True,
    ),
    (
        "reduce_host_callable",
        "fn helper(int x) → int { return x + 1 }\n"
        "main {\n"
        "    let int ? ← reduce via sum exclusive 3 let i { return helper(i) }\n"
        "}",
        ("E0991",),
        True,
    ),
    (
        "reduce_catch_forbidden",
        "main { let int ? ← reduce via sum exclusive 3 let i { do { return i } catch err { return 0 } } }",
        ("E0993",),
        True,
    ),
    (
        "reduce_yield_forbidden",
        "fn g() generator → int { let int ? ← reduce via sum exclusive 3 let i { yield i\n return i } }\n"
        "main { }",
        ("E0994",),
        True,
    ),
    (
        "carry_unbounded_list_field",
        "main {\n"
        "    let list<int> init_xs ← empty\n"
        "    let _ ? ← reduce exclusive 3 carry { xs ← init_xs } as s let i {\n"
        "        return s\n"
        "    }\n"
        "}",
        ("E1835",),
        True,
    ),
    (
        "loop_collection_shape_change",
        "main {\n"
        "    mut list<int> xs ← [1, 2]\n"
        "    for from xs let x { xs.append(x) }\n"
        "}",
        ("E1192",),
        True,
    ),
    (
        "lockstep_unequal_static_ranges",
        "main { for exclusive 3 with exclusive 4 let a with b { } }",
        ("E0924",),
        True,
    ),
    (
        "lockstep_unproven_lists",
        "fn f(list<int> xs, list<int> ys) → void {\n"
        "    for from xs with ys let a with b { }\n"
        "}\nmain { }",
        ("E0925",),
        True,
    ),
    (
        "scan_exclusive_max_refused",
        "@ public\n"
        "kernel k_scan(tf32[4] xs) → tf32[4] {\n"
        "    return scan via max total exclusive from xs\n"
        "        at [i] order asc thread lane let v { return v }\n"
        "}\nmain { }",
        ("E1043",),
        True,
    ),
]

PASS_PROBES: list[tuple[str, str]] = [
    (
        "string_len_survives_call",
        "fn bump(int x) → int { return x + 1 }\n"
        "fn f(string s, int i) → char {\n"
        "    if i ≽ 0 and i ≺ s.length() {\n"
        "        let int ? ← bump(i)\n"
        "        return s.at(i)\n"
        "    }\n"
        "    return 'a'\n"
        "}\nmain { let char ? ← f(\"hi\", 0) }",
    ),
    (
        "short_circuit_and_narrows",
        "fn f(string ∪ none s) → bool { return s ≢ null and s.length() ≻ 0 }\n"
        "main { let bool ? ← f(\"hi\") }",
    ),
    (
        "union_is_immutable_narrows",
        "fn f(int ∪ string v) → int {\n"
        "    if v is string { return v.length() }\n"
        "    return 0\n"
        "}\nmain { let int ? ← f(\"hi\") }",
    ),
    (
        "in_range_guard_proves_at",
        "fn f(list<int> xs, int i) → int {\n"
        "    if i ∈ 0 ‥ xs.length() { return xs.at(i) }\n"
        "    return -1\n"
        "}\nmain { let int ? ← f([10, 20], 1) }",
    ),
    (
        "compound_minus_discharges_directly",
        "fn last_direct(list<int> xs) → int {\n"
        "    let int n ← xs.length()\n"
        "    if n ≻ 0 { return xs.at(n - 1) }\n"
        "    return -1\n"
        "}\n"
        "fn prev_direct(list<int> xs, int i) → int {\n"
        "    if i ≽ 1 and i ≺ xs.length() { return xs.at(i - 1) }\n"
        "    return -1\n"
        "}\n"
        "main {\n"
        "    let int ? ← last_direct([10, 20])\n"
        "    let int ? ← prev_direct([10, 20], 1)\n"
        "}",
    ),
    (
        "kernel_proven_clean",
        "@ public\n"
        "kernel k_proven(tf32[8] x, mut tf32[8] y, i32 k) → void {\n"
        "    for from x at [i] thread lane {\n"
        "        if 0 ≼ k and k ≺ 8 { y[[i]] ← x[[k]] }\n"
        "    }\n"
        "}\nmain { }",
    ),
    (
        "kernel_unsafe_clean",
        "@ public\n"
        "kernel k_unsafe(tf32[8] x, mut tf32[8] y, i32 k) unsafe → void {\n"
        "    for from x at [i] thread lane {\n"
        "        y[[i]] ← x[[k]]\n"
        "    }\n"
        "}\nmain { }",
    ),
    (
        "table4_all_seven_positive_witnesses",
        "fn id_f<float F>(F x) → F { return x }\n"
        "fn id_s<signed I>(I x) → I { return x }\n"
        "fn id_u<unsigned U>(U x) → U { return x }\n"
        "fn id_b<bits B>(B x) → B { return x }\n"
        "fn id_w<word W>(W x) → W { return x }\n"
        "fn id_p<page P>(P x) → P { return x }\n"
        "fn id_d<decimal D>(D x) → D { return x }\n"
        "fn check_all(f16 a, bf16 b, f32 c, f64 d, i128 s1, i512 s2, signed[2] s3,\n"
        "    u128 u1, u512 u2, unsigned[1] u3, b8 b1, b512 b2, bits[24] b3, bits[64] b4,\n"
        "    words[1] w1, b32 w2, pages[1] p1, d64 d1, decimal[8] d2, decimal[64, 4] d3) → void {\n"
        "    let _ ? ← id_f<f16>(a)\n"
        "    let _ ? ← id_f<bf16>(b)\n"
        "    let _ ? ← id_f<f32>(c)\n"
        "    let _ ? ← id_f<f64>(d)\n"
        "    let _ ? ← id_s<i128>(s1)\n"
        "    let _ ? ← id_s<i512>(s2)\n"
        "    let _ ? ← id_s<signed[2]>(s3)\n"
        "    let _ ? ← id_u<u128>(u1)\n"
        "    let _ ? ← id_u<u512>(u2)\n"
        "    let _ ? ← id_u<unsigned[1]>(u3)\n"
        "    let _ ? ← id_b<b8>(b1)\n"
        "    let _ ? ← id_b<b512>(b2)\n"
        "    let _ ? ← id_b<bits[24]>(b3)\n"
        "    let _ ? ← id_b<words[1]>(w1)\n"
        "    let _ ? ← id_w<words[1]>(w1)\n"
        "    let _ ? ← id_w<b32>(w2)\n"
        "    let _ ? ← id_w<b512>(b2)\n"
        "    let _ ? ← id_w<bits[64]>(b4)\n"
        "    let _ ? ← id_p<pages[1]>(p1)\n"
        "    let _ ? ← id_d<d64>(d1)\n"
        "    let _ ? ← id_d<decimal[8]>(d2)\n"
        "    let _ ? ← id_d<decimal[64, 4]>(d3)\n"
        "}\n"
        "@ public\n"
        "fn keep_used(f16 a, bf16 b, f32 c, f64 d, i128 s1, i512 s2, signed[2] s3,\n"
        "    u128 u1, u512 u2, unsigned[1] u3, b8 b1, b512 b2, bits[24] b3, bits[64] b4,\n"
        "    words[1] w1, b32 w2, pages[1] p1, d64 d1, decimal[8] d2, decimal[64, 4] d3) → void {\n"
        "    check_all(a, b, c, d, s1, s2, s3, u1, u2, u3, b1, b2, b3, b4, w1, w2, p1, d1, d2, d3)\n"
        "}\nmain { }",
    ),
    (
        "all_four_math_reduction_glyphs",
        "main {\n"
        "    let tf32[3] xs ↤ [1.0, 2.0, 3.0]\n"
        "    let f32 s ← ∑ from xs\n"
        "    let f32 p ← ∏ from xs\n"
        "    let bool a ← ∀ from xs let v { return v ≻ 0.0 }\n"
        "    let bool e ← ∃ from xs let v { return v ≻ 2.5 }\n"
        "    if s ≻ 0.0 and p ≻ 0.0 and a and e { }\n"
        "}",
    ),
]

# Runtime trap probes: (name, source, expected_rc, expected_substr, covered_codes)
RUNTIME_TRAP_PROBES: list[tuple[str, str, int, str, tuple[str, ...]]] = [
    (
        "bracket_oob_ERR019",
        'import from "norma:console"\n'
        'main {\n'
        '    let list<int> xs ← [1]\n'
        '    console.out ⇇ "§\\n"(xs[5])\n'
        '}',
        70,
        "ERR019",
        ("ERR019",),
    ),
    (
        "assert_trap_exit70",
        "main { assert 1 ≡ 2 }",
        70,
        "assertion failed",
        (),
    ),
    (
        "negative_let_size_trap_exit70",
        "main {\n"
        "    do {\n"
        "        let int n ← -3\n"
        "        let size M ← n\n"
        "        let tf32[M] ? ← tf32[M] {}\n"
        "    } catch err { }\n"
        "}",
        70,
        "negative",
        (),
    ),
]


def verify_metal_proven_elision(faber: str, td: Path) -> None:
    """Confirm default unproven emits kir_fault + bounds checks, whereas proven and unsafe omit all three."""
    variants = {
        "unproven": (
            "@ public\n"
            "kernel k(tf32[8] x, mut tf32[8] y, i32 k) → void {\n"
            "    for from x at [i] thread lane { y[[i]] ← x[[k]] }\n"
            "}\nmain { }\n"
        ),
        "proven": (
            "@ public\n"
            "kernel k(tf32[8] x, mut tf32[8] y, i32 k) → void {\n"
            "    for from x at [i] thread lane {\n"
            "        if 0 ≼ k and k ≺ 8 { y[[i]] ← x[[k]] }\n"
            "    }\n"
            "}\nmain { }\n"
        ),
        "unsafe": (
            "@ public\n"
            "kernel k(tf32[8] x, mut tf32[8] y, i32 k) unsafe → void {\n"
            "    for from x at [i] thread lane { y[[i]] ← x[[k]] }\n"
            "}\nmain { }\n"
        ),
    }
    for name, src in variants.items():
        pkg = td / f"metal_{name}"
        (pkg / "src").mkdir(parents=True)
        (pkg / "faber.toml").write_text(
            f'[package]\nname = "metal_{name}"\nversion = "0.1.0"\n\n'
            '[paths]\nsource = "src"\nentry = "main.fab"\n\n'
            '[build]\nkind = "bin"\n',
            encoding="utf-8",
        )
        (pkg / "src" / "main.fab").write_text(src, encoding="utf-8")
        out_dir = pkg / "out"
        proc = subprocess.run(
            [faber, "build", str(pkg), "--target", "metal-text", "--out-dir", str(out_dir)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"metal-text build failed for {name}: {proc.stdout}\n{proc.stderr}")
        metal_files = list(out_dir.rglob("*.metal"))
        if not metal_files:
            raise RuntimeError(f"no .metal output produced for {name} in {out_dir}")
        metal_src = "\n".join(p.read_text(encoding="utf-8") for p in metal_files)
        m_kern = re.search(r"kernel\s+void\s+\w+\s*\([^{]*\)\s*\{", metal_src)
        if not m_kern:
            raise RuntimeError(f"{name} Metal shader missing `kernel void` entry:\n{metal_src}")
        start = m_kern.end()
        depth = 1
        idx = start
        while idx < len(metal_src) and depth > 0:
            if metal_src[idx] == "{":
                depth += 1
            elif metal_src[idx] == "}":
                depth -= 1
            idx += 1
        kernel_body = metal_src[start : idx - 1]

        # Verify indexed input read flows directly into an indexed output assignment store.
        m_flow = re.search(
            r"const\s+float\s+(\w+)\s*=\s*b_b0\[([^\]]+)\];\s*b_b1\[[^\]]+\]\s*=\s*\1;",
            kernel_body,
        )
        if not m_flow:
            raise RuntimeError(
                f"{name} Metal kernel body missing indexed read-to-store flow (`const float v = b_b0[...]; b_b1[...] = v;`):\n{kernel_body}"
            )
        read_idx = m_flow.group(2).strip()

        has_fault = "kir_fault" in metal_src
        has_lo = "< 0l" in metal_src
        has_hi = ">= 8l" in metal_src
        if name == "unproven":
            before_read = kernel_body[: m_flow.start()]
            lo_guard = re.search(
                r"if\s*\(\s*\(\s*(\w+)\s*<\s*0l\s*\)\s*\)\s*\{(?:\s*\{)?[^}]*kir_fault_write\(",
                before_read,
            )
            hi_guard = re.search(
                r"if\s*\(\s*\(\s*(\w+)\s*>=\s*8l\s*\)\s*\)\s*\{(?:\s*\{)?[^}]*kir_fault_write\(",
                before_read,
            )
            if not (has_fault and lo_guard and hi_guard and lo_guard.group(1) == hi_guard.group(1) == read_idx):
                raise RuntimeError(
                    f"unproven Metal kernel missing guarded kir_fault_write bounds checks preceding read index `{read_idx}`:\n{kernel_body}"
                )
        else:
            if name == "proven":
                proven_guarded = re.search(
                    r"if\s*\(\s*\w+\s*\)\s*\{\s*const\s+float\s+(\w+)\s*=\s*b_b0\[[^\]]+\];\s*b_b1\[[^\]]+\]\s*=\s*\1;\s*\}",
                    kernel_body,
                )
                if not proven_guarded:
                    raise RuntimeError(f"proven Metal kernel missing guarded indexed read-to-store block:\n{kernel_body}")
            if has_fault or has_lo or has_hi:
                raise RuntimeError(f"{name} Metal shader unexpectedly kept kir_fault or bounds checks:\n{metal_src}")


def verify_ts_policy_and_carried_targets(faber: str, td: Path) -> set[str]:
    """Verify branch-free TS specialization (including forwarded clones) and Table 5 carried-reduce targets."""
    covered: set[str] = set()
    poly_file = td / "ts_policy.fab"
    poly_file.write_text(
        "enum Agg { Sum, Prod }\n"
        "fn combine<via P ∈ Agg = Sum>(int a, int b) → int {\n"
        "    match P {\n"
        "        case Sum { return a + b }\n"
        "        case Prod { return a * b }\n"
        "    }\n"
        "}\n"
        "fn forward_reduce<via Op ∈ [sum, max]>(tf32[3] xs) → f32 { return reduce via Op from xs }\n"
        "fn forward_sort<via Dir ∈ [asc, desc]>(list<int> xs) → list<int> { return sort via Dir from xs }\n"
        "fn forward_round<via R ∈ [floor, ceil]>(f64 x) → i64 { return x ↦ i64 via R ⊥ 0 }\n"
        "main {\n"
        "    let int ? ← combine(3, 4)\n"
        "    let int ? ← combine<via Prod>(3, 4)\n"
        "    let tf32[3] xs ↤ [1.0, 2.0, 3.0]\n"
        "    let f32 ? ← forward_reduce<via sum>(xs)\n"
        "    let list<int> ? ← forward_sort<via desc>([3, 1, 2])\n"
        "    let i64 ? ← forward_round<via ceil>(2.2)\n"
        "}\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [faber, "emit", str(poly_file), "--target", "ts"],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ts emit failed for policy probe: {proc.stdout}\n{proc.stderr}")
    ts_src = proc.stdout
    if "switch" in ts_src:
        raise RuntimeError(f"unexpected runtime switch in monomorphized TS output:\n{ts_src}")

    def extract_ts_fn_body(src: str, fn_name: str) -> str:
        m = re.search(rf"function\s+{re.escape(fn_name)}\b[^{{]*\{{", src)
        if not m:
            raise RuntimeError(f"expected `function {fn_name}(...)` definition in TS output:\n{src}")
        start = m.end()
        depth = 1
        i = start
        while i < len(src) and depth > 0:
            if src[i] == "{":
                depth += 1
            elif src[i] == "}":
                depth -= 1
            i += 1
        if depth != 0:
            raise RuntimeError(f"unbalanced braces extracting `{fn_name}` from TS output")
        return src[start : i - 1]

    sum_body = extract_ts_fn_body(ts_src, "combine__Sum")
    prod_body = extract_ts_fn_body(ts_src, "combine__Prod")
    red_body = extract_ts_fn_body(ts_src, "forward_reduce__summa")
    sort_body = extract_ts_fn_body(ts_src, "forward_sort__descendens")
    round_body = extract_ts_fn_body(ts_src, "forward_round__ceil")

    for name, body in (
        ("combine__Sum", sum_body),
        ("combine__Prod", prod_body),
        ("forward_reduce__summa", red_body),
        ("forward_sort__descendens", sort_body),
    ):
        for forbidden in ("switch", "if (", "if(", "?"):
            if forbidden in body:
                raise RuntimeError(f"unexpected runtime branch `{forbidden}` inside `{name}`:\n{body}")
    if not re.search(r"return\s+exact\.store\(\s*exact\.add\(\s*p_a\s*,\s*p_b\s*\)", sum_body) or "*" in sum_body:
        raise RuntimeError(f"`combine__Sum` body does not specialize strictly to addition:\n{sum_body}")
    if not re.search(r"return\s+exact\.store\(\s*\(\s*BigInt\(\s*p_a\s*\)\s*\*\s*BigInt\(\s*p_b\s*\)\s*\)", prod_body) or "exact.add(" in prod_body:
        raise RuntimeError(f"`combine__Prod` body does not specialize strictly to multiplication:\n{prod_body}")
    if not re.search(r"r\d+_a\[[^\]]+\]\s*\+=\s*r\d+_v\s*;", red_body) or not re.search(r"return\s+r\d+_a\[0\]\s*;", red_body):
        raise RuntimeError(f"`forward_reduce__summa` body missing direct sum accumulation:\n{red_body}")
    if not re.search(r"return\s+\(\(__src\)\s*=>\s*\[\.\.\.__src\]\.sort\(\(a,\s*b\)\s*=>\s*order\.compare\(b,\s*a\)\)\)\(p_xs\)\s*;", sort_body):
        raise RuntimeError(f"`forward_sort__descendens` body missing direct descending sort:\n{sort_body}")
    if not re.fullmatch(
        r"return\s+\(\(__v:\s*number\):\s*number\s*\|\s*bigint\s*=>\s*"
        r"\(!Number\.isFinite\(__v\)\s*\|\|\s*__v\s*<\s*-9223372036854775808\s*\|\|\s*__v\s*>=\s*9223372036854775808\)"
        r"\s*\?\s*0\s*:\s*\(Number\.isSafeInteger\(__v\)\s*\?\s*__v\s*:\s*BigInt\(__v\)\)\)\(Math\.ceil\(p_x\)\);",
        round_body.strip(),
    ):
        raise RuntimeError(f"`forward_round__ceil` body does not match direct Math.ceil conversion without policy dispatch:\n{round_body}")

    # Verify Table 5 carried-reduce targets:
    # (a) General list carried reduce: C & Go succeed; Rust, TS, Swift, Python refuse with E0019.
    carry_file = td / "carry_general.fab"
    carry_file.write_text(
        "main {\n"
        "    let int ? ← reduce from [1, 2, 3] carry 0 as acc let x { return acc + x }\n"
        "}\n",
        encoding="utf-8",
    )
    for ok_target in ("c", "go"):
        p_ok = subprocess.run(
            [faber, "emit", str(carry_file), "--target", ok_target, "--no-diagnostics"],
            capture_output=True,
            text=True,
        )
        if p_ok.returncode != 0:
            raise RuntimeError(f"expected carried reduce to succeed on --target {ok_target}, got rc={p_ok.returncode}: {p_ok.stdout}{p_ok.stderr}")

    for e0019_target in ("rust", "ts", "swift", "python"):
        p_fail = subprocess.run(
            [faber, "emit", str(carry_file), "--target", e0019_target, "--no-diagnostics"],
            capture_output=True,
            text=True,
        )
        out = p_fail.stdout + p_fail.stderr
        if p_fail.returncode == 0 or "E0019" not in out:
            raise RuntimeError(f"expected E0019 for carried reduce on --target {e0019_target}, got rc={p_fail.returncode}: {out}")
        covered.add("E0019")

    # (b) Narrow single-level lockstep-range carried reduce without stop/if succeeds on all 6 targets.
    narrow_carry = td / "carry_narrow_lockstep.fab"
    narrow_carry.write_text(
        "main {\n"
        "    let int ? ← reduce from 0 ‥ 3 with 1 ‥ 4 carry 0 as acc let a with b {\n"
        "        return acc + a + b\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )
    for target in ("c", "go", "rust", "ts", "swift", "python"):
        p_narrow = subprocess.run(
            [faber, "emit", str(narrow_carry), "--target", target, "--no-diagnostics"],
            capture_output=True,
            text=True,
        )
        if p_narrow.returncode != 0:
            raise RuntimeError(
                f"expected narrow lockstep-range carried reduce to succeed on --target {target}, "
                f"got rc={p_narrow.returncode}: {p_narrow.stdout}{p_narrow.stderr}"
            )
    return covered


def verify_manuscript_diagnostic_coverage(paper_dir: Path, probed_codes: set[str]) -> int:
    """Ensure 100% of diagnostic codes cited in main.tex + sections/*.tex are live-probed
    and that sections/01-intro.tex reports the exact count.
    """
    tex_files = [paper_dir / "main.tex", *sorted((paper_dir / "sections").glob("*.tex"))]
    cited: set[str] = set()
    code_re = re.compile(r"\b(?:E\d{4}|W\d{4}|ERR\d{3})\b")
    for tf in tex_files:
        text = tf.read_text(encoding="utf-8")
        # Expand explicit code ranges like E0704--E0706
        for m in re.finditer(r"\bE(\d{4})\}\s*--\s*\\code\{E(\d{4})\b", text):
            lo, hi = int(m.group(1)), int(m.group(2))
            for n in range(lo, hi + 1):
                cited.add(f"E{n:04d}")
        cited.update(code_re.findall(text))

    missing = sorted(cited - probed_codes)
    if missing:
        raise RuntimeError(f"manuscript cites unprobed diagnostic code(s): {', '.join(missing)}")

    intro_text = (paper_dir / "sections" / "01-intro.tex").read_text(encoding="utf-8")
    m = re.search(r"all (\d+) cited diagnostic codes", intro_text, re.IGNORECASE)
    if not m:
        raise RuntimeError("sections/01-intro.tex missing 'all <N> cited diagnostic codes' claim")
    claimed = int(m.group(1))
    if claimed != len(cited):
        raise RuntimeError(
            f"sections/01-intro.tex claims {claimed} cited diagnostic codes, but manuscript cites {len(cited)}: {sorted(cited)}"
        )
    return len(cited)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faber", type=Path, required=True, help="Path to faber binary")
    args = parser.parse_args()

    paper_dir = Path(__file__).resolve().parent.parent
    faber = str(args.faber.resolve())
    probed_codes: set[str] = set()

    with tempfile.TemporaryDirectory(prefix="paper08-probes-") as td_str:
        td = Path(td_str)
        probe = td / "probe.fab"

        for name, src, expected_codes, require_nonzero in DIAG_PROBES:
            probe.write_text(src + "\n", encoding="utf-8")
            proc = subprocess.run(
                [faber, "check", "--no-diagnostics", str(probe)],
                capture_output=True,
                text=True,
            )
            out = proc.stdout + proc.stderr
            if require_nonzero and proc.returncode == 0:
                print(f"error: diagnostic probe `{name}` unexpectedly exited 0 (expected {expected_codes})", file=sys.stderr)
                return 1
            if not require_nonzero and proc.returncode != 0:
                print(f"error: warning-only probe `{name}` exited {proc.returncode} (expected 0): {out.strip()}", file=sys.stderr)
                return 1
            for code in expected_codes:
                if code not in out:
                    print(f"error: diagnostic probe `{name}` expected `{code}`, got rc={proc.returncode}: {out.strip()}", file=sys.stderr)
                    return 1
                probed_codes.add(code)

        for name, src in PASS_PROBES:
            probe.write_text(src + "\n", encoding="utf-8")
            proc = subprocess.run(
                [faber, "check", "--deny-warnings", "--no-diagnostics", str(probe)],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                print(f"error: pass probe `{name}` failed (rc={proc.returncode}): {(proc.stdout + proc.stderr).strip()}", file=sys.stderr)
                return 1

        for name, src, expected_rc, expected_substr, covered in RUNTIME_TRAP_PROBES:
            probe.write_text(src + "\n", encoding="utf-8")
            proc = subprocess.run([faber, "run", str(probe)], capture_output=True, text=True)
            out = proc.stdout + proc.stderr
            if proc.returncode != expected_rc or expected_substr not in out:
                print(
                    f"error: runtime trap probe `{name}` expected rc={expected_rc} and {expected_substr!r}, "
                    f"got rc={proc.returncode}: {out.strip()}",
                    file=sys.stderr,
                )
                return 1
            probed_codes.update(covered)

        verify_metal_proven_elision(faber, td)
        probed_codes.update(verify_ts_policy_and_carried_targets(faber, td))
        cited_count = verify_manuscript_diagnostic_coverage(paper_dir, probed_codes)

    print(
        f"[build] Verified all {cited_count} cited diagnostic codes ({len(DIAG_PROBES)} diagnostic probes, "
        f"{len(PASS_PROBES)} compile probes, {len(RUNTIME_TRAP_PROBES)} runtime trap probes), "
        "Metal proven-index check elision, branch-free TypeScript policy specialization, and Table 5 carried-reduce targets."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
