#!/usr/bin/env python3
"""Verify 100% of Paper 09's cited diagnostic refusal codes, positive edge cases,
runtime refusal boundaries, and 14x10 cross-target capability & refusal matrix
live against `faber 1.33.0`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys
import tempfile


# (probe_name, source, expected_codes)
DIAG_PROBES: list[tuple[str, str, tuple[str, ...]]] = [
    # Section 2: Three-tier value acquisition
    (
        "t1_ref_int",
        "main {\n    let int a ← 1\n    ref int b ← a\n}\n",
        ("E0739",),
    ),
    (
        "t1_copy_own_vf32",
        "main {\n    let vf32[2] v ↤ [1.0, 2.0]\n"
        "    let vf32[2] c ← copy v\n    let vf32[2] m ← own v\n}\n",
        ("E0739",),
    ),
    (
        "t2_unmarked_bind",
        "main {\n    let list<int, [4]> a ← [1, 2]\n    let list<int, [4]> b ← a\n}\n",
        ("E1666",),
    ),
    (
        "t2_outer_copy_spread",
        "main {\n    let list<list<int, [4]>, [4]> src ← [[1, 2]]\n"
        "    let list<list<int, [4]>, [8]> dst ← copy [spread src]\n}\n",
        ("E1666",),
    ),
    (
        "t2_unmarked_param_return",
        "fn bad(list<int, [4]> xs) → list<int, [4]> { return xs }\nmain { }\n",
        ("E1665",),
    ),
    (
        "t2_write_while_borrowed",
        "main {\n    mut list<int, [4]> a ← [1, 2]\n    ref list<int, [4]> v ← a\n"
        "    a[0] ← 9\n    let int ? ← v[0]\n}\n",
        ("E1535",),
    ),
    (
        "t2_view_prop_keeps_frozen",
        "main {\n    mut list<int, [4]> a ← [1, 2]\n    ref list<int, [4]> b ← a\n"
        "    let _ c ← b\n    a[0] ← 9\n    let int ? ← c[0]\n}\n",
        ("E1535",),
    ),
    (
        "t2_callsite_first_view_write_frozen",
        "fn first_view(ref list<int, [4]> xs) → ref list<int, [4]> { return xs }\n"
        "main {\n    mut list<int, [4]> buf ← [10, 20, 30]\n"
        "    ref list<int, [4]> view ← first_view(ref buf)\n"
        "    buf[1] ← 99\n    let int ? ← view[1]\n}\n",
        ("E1535",),
    ),
    (
        "t2_callsite_first_view_move_frozen",
        "fn first_view(ref list<int, [4]> xs) → ref list<int, [4]> { return xs }\n"
        "main {\n    mut list<int, [4]> buf ← [10, 20, 30]\n"
        "    ref list<int, [4]> view ← first_view(ref buf)\n"
        "    let list<int, [4]> moved ← own buf\n    let int ? ← view[1] + moved[1]\n}\n",
        ("E1537",),
    ),
    (
        "t2_move_while_borrowed",
        "main {\n    mut list<int, [4]> a ← [1, 2]\n    ref list<int, [4]> v ← a\n"
        "    let list<int, [4]> m ← own a\n    let int ? ← v[0] + m[0]\n}\n",
        ("E1537",),
    ),
    (
        "t2_write_through_ref",
        "main {\n    mut list<int, [4]> a ← [1, 2]\n    ref list<int, [4]> v ← a\n    v[0] ← 9\n}\n",
        ("E1542",),
    ),
    (
        "t2_local_ref_return_escape",
        "fn bad() → ref list<int, [4]> {\n    let list<int, [4]> local ← [1, 2]\n"
        "    ref list<int, [4]> v ← local\n    return v\n}\nmain { }\n",
        ("E1539",),
    ),
    (
        "t2_local_ref_store_escape",
        "main {\n    let list<int, [4]> outer ← [1, 2]\n    ref list<int, [4]> out ← outer\n"
        "    if true {\n        let list<int, [4]> inner ← [3, 4]\n"
        "        ref list<int, [4]> v ← inner\n        out ← v\n    }\n"
        "    let int ? ← out[0]\n}\n",
        ("E1832",),
    ),
    (
        "t2_closure_capture_buf",
        "main {\n    let list<int, [4]> buf ← [1, 2]\n"
        "    let () capture → int f ← fn () capture → int ∴ buf[0]\n    let int ? ← f()\n}\n",
        ("E1664",),
    ),
    (
        "t2_closure_capture_ref",
        "main {\n    let list<int, [4]> buf ← [1, 2]\n    ref list<int, [4]> v ← buf\n"
        "    let () capture → int f ← fn () capture → int ∴ v[0]\n    let int ? ← f()\n}\n",
        ("E1538", "E1664"),
    ),
    (
        "t3_let_index_store",
        "main {\n    let list<int> xs ← [1, 2]\n    xs[0] ← 9\n}\n",
        ("E1502",),
    ),
    (
        "t3_let_append",
        "main {\n    let list<int> xs ← [1, 2]\n    xs.append(3)\n}\n",
        ("E1503",),
    ),
    (
        "t3_let_mut_param",
        "fn bump(mut list<int> xs) → void { xs.append(1) }\n"
        "main {\n    let list<int> xs ← [1, 2]\n    bump(mut xs)\n}\n",
        ("E1504",),
    ),
    (
        "t3_deep_let_wrapper",
        "class Box { mut list<int> items }\n"
        "main {\n    let Box b ← Box { items ← [1, 2] }\n    b.items.append(3)\n}\n",
        ("E1506",),
    ),
    (
        "t3_deep_let_into_mut",
        "main {\n    let list<int> xs ← [1, 2]\n    mut list<int> ys ← xs\n}\n",
        ("E1662",),
    ),
    (
        "t3_loop_shape_change",
        "main {\n    mut list<int> xs ← [1, 2]\n    for from xs let x { xs.append(x) }\n}\n",
        ("E1192",),
    ),
    (
        "own_on_binding_type",
        "main {\n    let list<int, [4]> seed ← [1, 2]\n    let own list<int, [4]> a ← copy seed\n}\n",
        ("E0287",),
    ),
    (
        "own_use_after_move_local",
        "main {\n    let list<int, [4]> seed ← [1, 2]\n"
        "    let list<int, [4]> a ← copy seed\n    let list<int, [4]> b ← own a\n"
        "    let int ? ← a.length() + b.length()\n}\n",
        ("E1528",),
    ),
    (
        "own_use_after_param_transfer",
        "fn eat(own list<int, [4]> xs) → int { return xs.length() }\n"
        "main {\n    let list<int, [4]> a ← [1, 2]\n    let int ? ← eat(own a)\n"
        "    let int ? ← a[0]\n}\n",
        ("E1529",),
    ),
    (
        "own_from_unmarked_let_still_live",
        "main {\n    let list<int, [4]> a ← [1, 2]\n    let list<int, [4]> b ← own a\n"
        "    let int ? ← a[0] + b[0]\n}\n",
        ("E1574",),
    ),
    (
        "own_from_unmarked_mut_still_live",
        "main {\n    mut list<int, [4]> a ← [1, 2]\n    let list<int, [4]> b ← own a\n"
        "    let int ? ← a[0] + b[0]\n}\n",
        ("E1574",),
    ),
    (
        "call_echo_missing_mut",
        "fn bump(mut list<int> xs) → void { xs.append(1) }\n"
        "main {\n    mut list<int> a ← [1]\n    bump(a)\n}\n",
        ("E1550",),
    ),
    (
        "call_echo_mismatch",
        "fn bump(mut list<int> xs) → void { xs.append(1) }\n"
        "main {\n    mut list<int> a ← [1]\n    bump(own a)\n}\n",
        ("E1549",),
    ),
    (
        "call_echo_on_readonly",
        "fn peek(list<int> xs) → int { return xs.length() }\n"
        "main {\n    mut list<int> a ← [1]\n    let int ? ← peek(mut a)\n}\n",
        ("E1551",),
    ),
    # Section 4: Postfix callable & block discipline
    (
        "do_modifier_redundant",
        "main { do pure pure { let int ? ← 1 } }\n",
        ("E0363",),
    ),
    (
        "do_two_runtime_modifiers",
        "main { do batch eligible { let int ? ← 1 } }\n",
        ("E0363",),
    ),
    (
        "closure_missing_capture",
        "main {\n    let int k ← 5\n    let (int) → int f ← fn (int x) → int ∴ x + k\n    let int ? ← f(1)\n}\n",
        ("E0887",),
    ),
    (
        "capture_coercion_mismatch",
        "fn apply((int) → int f) → int { return f(1) }\n"
        "main {\n    let int k ← 5\n    let (int) capture → int f ← fn (int x) capture → int ∴ x + k\n"
        "    let int ? ← apply(f)\n}\n",
        ("E0877", "E0825"),
    ),
    (
        "pure_async_forbidden",
        "fn bad() pure async → int { return 1 }\nmain { }\n",
        ("E0979",),
    ),
    (
        "pure_outer_write",
        "main {\n    mut int x ← 1\n    do pure { x ← 2 }\n}\n",
        ("E0980",),
    ),
    (
        "pure_host_io",
        'import from "norma:console"\n'
        'fn bad(int x) pure → int { console.out ⇇ "§\\n"(x)\n return x }\nmain { }\n',
        ("E0981",),
    ),
    (
        "pure_calls_impure",
        'import from "norma:console"\n'
        'fn noisy() → void { console.out ⇇ "hi\\n" }\n'
        'fn bad() pure → void { noisy() }\nmain { }\n',
        ("E0982",),
    ),
    (
        "readonly_mut_param",
        "fn bad(mut list<int> xs) readonly → void { xs.append(1) }\nmain { }\n",
        ("E0987",),
    ),
    (
        "readonly_outer_write",
        "main {\n    mut int x ← 1\n    do readonly { x ← 2 }\n}\n",
        ("E0988",),
    ),
    (
        "static_alloc_list",
        "fn bad() static → list<int> { return [1, 2] }\nmain { }\n",
        ("E1809",),
    ),
    (
        "static_string_literal_refused",
        'fn bad() static → string { return "hi" }\nmain { }\n',
        ("E1809",),
    ),
    (
        "static_calls_alloc",
        "fn mk() → list<int> { return [1, 2] }\n"
        "fn bad() static → int { let list<int> xs ← mk()\n return xs.length() }\nmain { }\n",
        ("E1810",),
    ),
    (
        "static_capture_forbidden",
        "main {\n    let int k ← 1\n    let _ f ← fn (int x) static capture → int ∴ x + k\n    let int ? ← f(1)\n}\n",
        ("E1811",),
    ),
    (
        "static_async_forbidden",
        "fn bad() static async → int { return 1 }\nmain { }\n",
        ("E1812",),
    ),
    (
        "reduce_host_call",
        "fn h(int x) pure static → int { return x + 1 }\n"
        "main { let int ? ← reduce via sum exclusive 3 let i { return h(i) } }\n",
        ("E0991",),
    ),
    (
        "reduce_outer_write",
        "main {\n    mut int s ← 0\n"
        "    let int ? ← reduce via sum exclusive 3 let i { s ← s + i\n return i }\n}\n",
        ("E0992",),
    ),
    (
        "do_device_host_io",
        'main { do device { print "hi" } }\n',
        ("E0678",),
    ),
    (
        "do_device_alloc",
        "main { do device { let list<int> ? ← [1, 2] } }\n",
        ("E0679",),
    ),
    # Section 5: Statement-boundary async & generators
    (
        "generator_foreign_cursor",
        "fn g() generator → int { yield 1 }\nmain { let cursor<int> ? ← g() }\n",
        ("E0438",),
    ),
    (
        "generator_unknown_stream",
        "fn g() generator → int { yield 1 }\nmain { let stream<int> ? ← g() }\n",
        ("E0528",),
    ),
    (
        "async_nested_await",
        "fn f() async → int { return 1 }\nmain async { let int ? ← 1 + await f() }\n",
        ("E1850",),
    ),
    (
        "async_reassign_await",
        "fn f() async → int { return 1 }\nmain async { mut int x ← 0\n x ← await f()\n let int ? ← x }\n",
        ("E1850",),
    ),
    (
        "async_reassign_arrow",
        "fn f() async → int { return 1 }\nmain async { mut int x ← 0\n x ↢ f()\n let int ? ← x }\n",
        ("E0397",),
    ),
    (
        "async_yield_await_in_sync_gen",
        "fn f() async → int { return 1 }\nfn bad() generator → int { yield await f() }\nmain { }\n",
        ("E0833",),
    ),
    (
        "async_destructure_arrow",
        "fn pair() async → list<int> { return [1, 2] }\nmain async { let [a, b] ↢ pair() }\n",
        ("E0110",),
    ),
    (
        "async_outside_context",
        "fn f() async → int { return 1 }\nmain { let int ? ↢ f() }\n",
        ("E0833",),
    ),
    (
        "async_await_stmt_non_promise",
        "main async { let int x ← 1\n await x }\n",
        ("E0851",),
    ),
    (
        "async_bind_non_promise",
        "main async { let int x ← 1\n let int ? ↢ x }\n",
        ("E0834",),
    ),
    (
        "async_yield_in_plain_async",
        "fn f() async → int { return 1 }\nfn bad() async → int { yield await f()\n return 0 }\nmain { }\n",
        ("E0850",),
    ),
    (
        "async_discarded_failable_promise",
        "fn f() async → int ⇥ string { return 1 }\nmain async { f() }\n",
        ("E1820",),
    ),
    (
        "promise_comma_error",
        "fn f(promise<int, string> p) async → int ⇥ string { return await p }\nmain { }\n",
        ("E0432",),
    ),
    (
        "promise_arrow_parse_error",
        "fn f(promise<int → string> p) async → int ⇥ string { return await p }\nmain { }\n",
        ("E0256",),
    ),
    # Section 6: Typed route conversations
    (
        "route_duplicate",
        "@ answer 'dup:op'\nfn a() → int { return 1 }\n"
        "@ answer 'dup:op'\nfn b() → int { return 2 }\nmain { }\n",
        ("E0553",),
    ),
    (
        "route_arity_gt1",
        "@ answer 'bad:two'\nfn f(int a, int b) → int { return a + b }\nmain { }\n",
        ("E1454",),
    ),
    (
        "route_bodyless",
        '@ answer \'bad:bodyless\'\n@ unstable "pending"\nfn f() → int\nmain { }\n',
        ("E1455",),
    ),
    (
        "route_generic",
        "@ answer 'bad:gen'\nfn f<T>(T x) → T { return x }\nmain { }\n",
        ("E1457",),
    ),
    (
        "route_kernel",
        "@ answer 'bad:kern'\n@ kernel\nfn k(tf32[4] x) → void { }\nmain { }\n",
        ("E1458",),
    ),
    (
        "route_multiple_on_fn",
        "@ answer 'bad:one'\n@ answer 'bad:two'\nfn f() → int { return 1 }\nmain { }\n",
        ("E1459",),
    ),
    (
        "route_not_top_level",
        "class C {\n    @ answer 'bad:method'\n    fn f() → int { return 1 }\n}\nmain { }\n",
        ("E1460",),
    ),
    (
        "route_reserved_runtime",
        "@ answer 'runtime:custom'\nfn f() → int { return 1 }\nmain { }\n",
        ("E1461",),
    ),
    (
        "route_invalid_shape",
        "@ answer 'badshape'\nfn f() → int { return 1 }\nmain { }\n",
        ("E1462",),
    ),
    (
        "route_missing_opener",
        "@ answer 'm:one'\nfn f(int x) → int { return x }\nmain { let _ ? ← call 'm:one' }\n",
        ("E0821",),
    ),
    (
        "route_opener_mismatch",
        "@ answer 'm:one'\nfn f(int x) → int { return x }\nmain { let _ ? ← call 'm:one' (\"bad\") }\n",
        ("E0822",),
    ),
    (
        "route_unexpected_opener",
        "@ answer 'm:zero'\nfn f() → int { return 1 }\nmain { let _ ? ← call 'm:zero' (1) }\n",
        ("E0823",),
    ),
    (
        "route_send_closed",
        "@ answer 'm:one'\nfn f(int x) → int { return x }\n"
        "main {\n    let _ ch ← call 'm:one' (1)\n    let _ tx ← ch.send<int>()\n    tx.sink(2)\n}\n",
        ("E0824",),
    ),
    (
        "channel_bad_arity_ring",
        "fn f(channel<int, int, size 8> ch) → void { }\nmain { }\n",
        ("E0744",),
    ),
    (
        "channel_narrow_refused",
        "fn f(channel ch) → channel<int, int> { return ch }\nmain { }\n",
        ("E1055",),
    ),
    (
        "channel_bad_materialize",
        "@ answer 'm:one'\nfn f(int x) → int { return x }\n"
        "main {\n    let _ ch ← call 'm:one' (1)\n    let string s ↤ ch\n    let string ? ← s\n}\n",
        ("E1053",),
    ),
]

PASS_PROBES: list[tuple[str, str]] = [
    (
        "char_outside_E0739_audit_nuance",
        "main {\n    let char c ← 'a'\n    ref char r ← c\n    let char ? ← r\n}\n",
    ),
    (
        "t1_scalar_param_ref_mut_permitted",
        "fn peek(ref int x) → int { return x }\n"
        "fn bump(mut int x) → void { x ← x + 1 }\n"
        "main {\n    mut int a ← 1\n    bump(mut a)\n    let int ? ← peek(ref a)\n}\n",
    ),
    (
        "static_admits_class_and_tensor_audit_nuance",
        "class Box { let int x }\n"
        "fn mk_box(int v) static → Box { return Box { x ← v } }\n"
        "fn mk_t() static → tf32[4] { let tf32[4] t ↤ [1.0, 2.0, 3.0, 4.0]\n return t }\n"
        "main {\n    let Box ? ← mk_box(7)\n    let tf32[4] ? ← mk_t()\n}\n",
    ),
    (
        "async_discarded_infallible_promise_ok",
        "fn label(int k) async → int { return k + 1 }\nmain async { label(41) }\n",
    ),
    (
        "t2_bounded_in_static",
        "fn ok() static → list<int, [4]> { return [1, 2] }\n"
        "main {\n    do static { let list<int, [4]> ? ← ok() }\n}\n",
    ),
    (
        "t2_spread_copy_inner",
        "main {\n    let list<list<int, [4]>, [4]> src ← [[1, 2]]\n"
        "    let list<list<int, [4]>, [8]> ? ← [copy spread src]\n}\n",
    ),
    (
        "readonly_allows_io",
        'import from "norma:console"\n'
        'fn ok(list<int> xs) readonly → void { console.out ⇇ "§\\n"(xs.length()) }\n'
        'main { ok([1, 2]) }\n',
    ),
    (
        "async_destructure_await",
        "fn pair() async → list<int> { return [1, 2] }\n"
        "main async { let [a, b] ← await pair()\n let int ? ← a + b }\n",
    ),
    (
        "channel_widen_to_bare",
        "@ answer 'm:one'\nfn f(int x) → int { return x }\n"
        "main { let channel ? ← call 'm:one' (1) }\n",
    ),
]

# Runtime refusal probes: (name, source, expected_rc, expected_substr)
RUNTIME_PROBES: list[tuple[str, str, int, str]] = [
    (
        "clif_stored_failable_promise_E0051",
        "fn load(int id) async → int ⇥ string {\n"
        "    if id ≺ 0 { throw \"bad\" }\n    return id\n}\n"
        "main async {\n"
        "    let promise<int ⇥ string> fut ← load(1)\n"
        "    do { let int ? ↢ fut } catch e { }\n}\n",
        69,
        "E0051",
    ),
    (
        "clif_name_hole_failable_await_E0051",
        "fn load(int id) async → int ⇥ string {\n"
        "    if id ≺ 0 { throw \"bad\" }\n    return id\n}\n"
        "main async { do { let int ? ↢ load(-2) } catch e { } }\n",
        69,
        "E0051",
    ),
    (
        "clif_answer_non_scalar_reply_E0051",
        "@ answer 'bad:list'\nfn mk() → list<int> { return [1, 2] }\n"
        "main { let _ ch ← call 'bad:list'\n let list<int> xs ↤ ch\n let int ? ← xs.length() }\n",
        69,
        "E0051",
    ),
    (
        "clif_answer_non_int_gen_E0051",
        "@ answer 'bad:strs'\nfn strs() generator → string { yield \"hi\" }\n"
        "main { let _ ch ← call 'bad:strs'\n let list<string> xs ↤ ch\n let int ? ← xs.length() }\n",
        69,
        "E0051",
    ),
    (
        "unregistered_route_exit70",
        "main {\n    let _ ch ← call 'missing:op' (1)\n    let int v ↤ ch\n    let int ? ← v\n}\n",
        70,
        "missing:op",
    ),
]

# Table 4 (14x10 cross-target capability & refusal census)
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
        "main async {\n    let promise<i32 ⇥ string> p ← load(1 ↦ i32)\n"
        "    do { let i32 v ↢ p\n let i32 ? ← v } catch e { }\n}\n"
    ),
    "d1": (
        "fn nums() generator → i32 { yield 10 ↦ i32\n yield 20 ↦ i32 }\n"
        "main { let iterator<i32> g ← nums()\n for from g let x { let i32 ? ← x } }\n"
    ),
    "d2": (
        "fn one(i32 x) async → i32 { return x }\n"
        "fn ag() async generator → i32 { yield await one(10 ↦ i32) }\n"
        "main async { let _ g ← ag()\n for from g let x { let i32 ? ← x } }\n"
    ),
    "e1": (
        "@ answer 't:id'\nfn id(int x) → int { return x }\n"
        "main { let _ ch ← call 't:id' (7)\n let int v ↤ ch\n let int ? ← v }\n"
    ),
    "e2": (
        "@ answer 't:seq'\nfn seq() generator → int { yield 1\n yield 2 }\n"
        "main {\n    let _ ch ← call 't:seq'\n"
        "    for from ch.receive<int>().iterator() let f { let int ? ← f.data }\n}\n"
    ),
    "e3": (
        "main {\n    let channel ch ← call 'runtime:echo' (\"ok\")\n"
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
        "        assert back[0] ≡ ((0 ↦ u8) ↦ b8)\n"
        "        assert back[17] ≡ ((17 ↦ u8) ↦ b8)\n"
        "        assert back[4095] ≡ (((4095 % 251) ↦ u8) ↦ b8)\n"
        "    } catch e {\n"
        "        assert false\n"
        "    }\n"
        "}\n"
    ),
}

TARGETS = ("clif-jit", "clif", "rust", "go", "ts", "python", "c", "swift", "wasm", "sexp")

# Expected Table 4 cells: None means PASS, string means exact error code
EXPECTED_MATRIX: dict[str, dict[str, str | None]] = {
    "a1":  {"clif-jit": None, "clif": None, "rust": None, "go": None, "ts": None, "python": None, "c": None, "swift": None, "wasm": "E1765", "sexp": None},
    "a1b": {"clif-jit": None, "clif": None, "rust": None, "go": None, "ts": None, "python": None, "c": None, "swift": None, "wasm": None, "sexp": None},
    "a2":  {"clif-jit": None, "clif": None, "rust": None, "go": None, "ts": None, "python": None, "c": None, "swift": None, "wasm": None, "sexp": None},
    "b":   {"clif-jit": None, "clif": None, "rust": None, "go": None, "ts": None, "python": None, "c": None, "swift": None, "wasm": None, "sexp": None},
    "c1":  {"clif-jit": None, "clif": None, "rust": None, "go": None, "ts": None, "python": None, "c": None, "swift": None, "wasm": None, "sexp": None},
    "c2":  {"clif-jit": None, "clif": None, "rust": None, "go": None, "ts": None, "python": None, "c": "E1765", "swift": "E1765", "wasm": None, "sexp": None},
    "c3":  {"clif-jit": "E0051", "clif": "E1765", "rust": None, "go": None, "ts": None, "python": None, "c": "E1765", "swift": "E1765", "wasm": "E1765", "sexp": "E1765"},
    "d1":  {"clif-jit": None, "clif": None, "rust": None, "go": None, "ts": None, "python": None, "c": "E1765", "swift": None, "wasm": "E1765", "sexp": "E0002"},
    "d2":  {"clif-jit": None, "clif": None, "rust": None, "go": None, "ts": None, "python": None, "c": "E1765", "swift": "E1765", "wasm": "E1765", "sexp": "E0002"},
    "e1":  {"clif-jit": None, "clif": None, "rust": None, "go": None, "ts": None, "python": "E1765", "c": "E1765", "swift": "E1765", "wasm": "E1765", "sexp": None},
    "e2":  {"clif-jit": None, "clif": None, "rust": None, "go": None, "ts": None, "python": "E1765", "c": "E1765", "swift": "E1765", "wasm": "E1765", "sexp": "E0002"},
    "e3":  {"clif-jit": None, "clif": None, "rust": None, "go": None, "ts": None, "python": "E1765", "c": "E1765", "swift": "E1765", "wasm": None, "sexp": None},
    "f1":  {"clif-jit": None, "clif": None, "rust": None, "go": None, "ts": None, "python": None, "c": None, "swift": None, "wasm": None, "sexp": None},
    "f2":  {"clif-jit": None, "clif": None, "rust": None, "go": "E1765", "ts": "E1765", "python": "E1765", "c": "E1765", "swift": "E1765", "wasm": "E1765", "sexp": "E1765"},
}


def run_cmd(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, capture_output=True, text=True)


def check_all_cited_codes_covered(paper_dir: Path) -> None:
    sections_dir = paper_dir / "sections"
    cited: set[str] = set()
    for tex in sections_dir.glob("*.tex"):
        text = tex.read_text(encoding="utf-8")
        cited.update(re.findall(r"\bE\d{4}\b", text))
        for lo_s, hi_s in re.findall(r"\bE(\d{4})--E(\d{4})\b", text):
            for n in range(int(lo_s), int(hi_s) + 1):
                cited.add(f"E{n:04d}")
    covered: set[str] = set()
    for _, _, codes in DIAG_PROBES:
        covered.update(codes)
    for _, _, _, substr in RUNTIME_PROBES:
        covered.update(re.findall(r"\bE\d{4}\b", substr))
    for row in EXPECTED_MATRIX.values():
        for code in row.values():
            if code:
                covered.add(code)
    missing = sorted(cited - covered)
    if missing:
        raise RuntimeError(f"Diagnostic codes cited in sections/*.tex but not verified by probes: {missing}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faber", required=True, help="Path to faber 1.33.0 binary")
    args = parser.parse_args()
    faber = args.faber
    paper_dir = Path(__file__).resolve().parent.parent

    check_all_cited_codes_covered(paper_dir)

    with tempfile.TemporaryDirectory(prefix="paper09-probes-") as td_raw:
        td = Path(td_raw)

        # 1. Negative diagnostic probes
        for name, src, expected_codes in DIAG_PROBES:
            p = td / f"diag_{name}.fab"
            p.write_text(src, encoding="utf-8")
            proc = run_cmd([faber, "check", "--no-diagnostics", str(p)])
            out = proc.stdout + "\n" + proc.stderr
            if proc.returncode == 0:
                print(f"error: probe {name} unexpectedly passed check", file=sys.stderr)
                return 1
            for code in expected_codes:
                if code not in out:
                    print(f"error: probe {name} missing {code}; got:\n{out}", file=sys.stderr)
                    return 1

        # 2. Positive probes
        for name, src in PASS_PROBES:
            p = td / f"pass_{name}.fab"
            p.write_text(src, encoding="utf-8")
            proc = run_cmd([faber, "check", "--deny-warnings", str(p)])
            if proc.returncode != 0:
                print(f"error: positive probe {name} failed check:\n{proc.stdout}\n{proc.stderr}", file=sys.stderr)
                return 1

        # 3. Runtime probes
        for name, src, expected_rc, expected_substr in RUNTIME_PROBES:
            p = td / f"rt_{name}.fab"
            p.write_text(src, encoding="utf-8")
            chk = run_cmd([faber, "check", "--deny-warnings", str(p)])
            if chk.returncode != 0:
                print(f"error: runtime probe {name} failed check:\n{chk.stdout}\n{chk.stderr}", file=sys.stderr)
                return 1
            run = run_cmd([faber, "run", str(p)])
            out = run.stdout + "\n" + run.stderr
            if run.returncode != expected_rc or expected_substr not in out:
                print(
                    f"error: runtime probe {name} expected rc={expected_rc} and {expected_substr!r}; "
                    f"got rc={run.returncode}:\n{out}",
                    file=sys.stderr,
                )
                return 1

        # 4. 14x10 Cross-target matrix
        cells = 0
        for probe_id, src in TARGET_PROBES.items():
            p = td / f"target_{probe_id}.fab"
            p.write_text(src, encoding="utf-8")
            chk = run_cmd([faber, "check", "--deny-warnings", str(p)])
            if chk.returncode != 0:
                print(f"error: target probe {probe_id} failed check:\n{chk.stdout}\n{chk.stderr}", file=sys.stderr)
                return 1
            for target in TARGETS:
                expected = EXPECTED_MATRIX[probe_id][target]
                if target == "clif-jit":
                    proc = run_cmd([faber, "run", str(p)])
                else:
                    proc = run_cmd([faber, "emit", str(p), "--target", target, "--no-diagnostics"])
                out = proc.stdout + "\n" + proc.stderr
                if expected is None:
                    if proc.returncode != 0:
                        print(f"error: matrix ({probe_id}, {target}) expected PASS; got rc={proc.returncode}:\n{out}", file=sys.stderr)
                        return 1
                else:
                    if proc.returncode == 0 or expected not in out:
                        print(
                            f"error: matrix ({probe_id}, {target}) expected {expected}; "
                            f"got rc={proc.returncode}:\n{out}",
                            file=sys.stderr,
                        )
                        return 1
                cells += 1

    print(
        f"[build] Verified {len(DIAG_PROBES)} diagnostic probes, {len(PASS_PROBES)} positive probes, "
        f"{len(RUNTIME_PROBES)} runtime probes, and {cells} cross-target matrix cells (100% cited-code coverage)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
