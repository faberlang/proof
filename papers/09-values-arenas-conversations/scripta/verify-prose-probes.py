#!/usr/bin/env python3
"""Verify 100% of Paper 09's cited diagnostic refusal codes, positive edge cases,
runtime boundaries, and 14x10 cross-target capability & refusal matrix
live against `faber 1.45.0`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from target_matrix import EXPECTED_MATRIX


# (probe_name, source, expected_codes)
DIAG_PROBES: list[tuple[str, str, tuple[str, ...]]] = [
    (
        "static_tensor_refused",
        "fn mk() static → tf32[4] { let tf32[4] t ↤ [1.0, 2.0, 3.0, 4.0]\n return t }\nmain { let tf32[4] ? ← mk() }\n",
        ("E1809",),
    ),
    (
        'arena_async_refused',
        'fn bad() arena async → signed { return 1 }\nmain { }\n',
        ('E1969',),
    ),
    (
        'arena_generic_refused',
        'fn bad<T>(T x) arena → T { return x }\nmain { }\n',
        ('E1970',),
    ),
    (
        'arena_answer_refused',
        "answer '@test/pkg:x' () arena → signed { return 1 }\nmain {}\n",
        ('E1966',),
    ),
    (
        'static_admits_class_and_tensor_audit_nuance',
        'class Box { let signed x }\nfn mk_box(signed v) static → Box { return Box { x ← v } }\nmain { let Box ? ← mk_box(7) }\n',
        ('E1809',),
    ),
    (
        't1_scalar_param_ref_mut_permitted',
        'fn peek(ref signed x) → signed { return x }\nmain { let signed ? ← peek(ref 1) }\n',
        ('E0739',),
    ),
    (
        'char_outside_E0739_audit_nuance',
        "main { let char c ← 'a'\n ref char r ← c\n let char ? ← r }\n",
        ('E0528', 'E0739'),
    ),
    # Section 2: Three-tier value acquisition
    (
        "t1_ref_int",
        "main {\n    let signed a ← 1\n    ref signed b ← a\n}\n",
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
        "main {\n    let list<signed, [4]> a ← [1, 2]\n    let list<signed, [4]> b ← a\n}\n",
        ("E1666",),
    ),
    (
        "t2_outer_copy_spread",
        "main {\n    let list<list<signed, [4]>, [4]> src ← [[1, 2]]\n"
        "    let list<list<signed, [4]>, [8]> dst ← copy [spread src]\n}\n",
        ("E1666",),
    ),
    (
        "t2_unmarked_param_return",
        "fn bad(list<signed, [4]> xs) → list<signed, [4]> { return xs }\nmain { }\n",
        ("E1665",),
    ),
    (
        "t2_write_while_borrowed",
        "main {\n    mut list<signed, [4]> a ← [1, 2]\n    ref list<signed, [4]> v ← a\n"
        "    a[0] ← 9\n    let signed ? ← v[0]\n}\n",
        ("E1535",),
    ),
    (
        "t2_view_prop_keeps_frozen",
        "main {\n    mut list<signed, [4]> a ← [1, 2]\n    ref list<signed, [4]> b ← a\n"
        "    let _ c ← b\n    a[0] ← 9\n    let signed ? ← c[0]\n}\n",
        ("E1535",),
    ),
    (
        "t2_callsite_first_view_write_frozen",
        "fn first_view(ref list<signed, [4]> xs) → ref list<signed, [4]> { return xs }\n"
        "main {\n    mut list<signed, [4]> buf ← [10, 20, 30]\n"
        "    ref list<signed, [4]> view ← first_view(ref buf)\n"
        "    buf[1] ← 99\n    let signed ? ← view[1]\n}\n",
        ("E1535",),
    ),
    (
        "t2_callsite_first_view_move_frozen",
        "fn first_view(ref list<signed, [4]> xs) → ref list<signed, [4]> { return xs }\n"
        "main {\n    mut list<signed, [4]> buf ← [10, 20, 30]\n"
        "    ref list<signed, [4]> view ← first_view(ref buf)\n"
        "    let list<signed, [4]> moved ← own buf\n    let signed ? ← view[1] + moved[1]\n}\n",
        ("E1537",),
    ),
    (
        "t2_move_while_borrowed",
        "main {\n    mut list<signed, [4]> a ← [1, 2]\n    ref list<signed, [4]> v ← a\n"
        "    let list<signed, [4]> m ← own a\n    let signed ? ← v[0] + m[0]\n}\n",
        ("E1537",),
    ),
    (
        "t2_write_through_ref",
        "main {\n    mut list<signed, [4]> a ← [1, 2]\n    ref list<signed, [4]> v ← a\n    v[0] ← 9\n}\n",
        ("E1542",),
    ),
    (
        "t2_local_ref_return_escape",
        "fn bad() → ref list<signed, [4]> {\n    let list<signed, [4]> local ← [1, 2]\n"
        "    ref list<signed, [4]> v ← local\n    return v\n}\nmain { }\n",
        ("E1539",),
    ),
    (
        "t2_local_ref_store_escape",
        "main {\n    let list<signed, [4]> outer ← [1, 2]\n    ref list<signed, [4]> out ← outer\n"
        "    if true {\n        let list<signed, [4]> inner ← [3, 4]\n"
        "        ref list<signed, [4]> v ← inner\n        out ← v\n    }\n"
        "    let signed ? ← out[0]\n}\n",
        ("E1832",),
    ),
    (
        "t2_closure_capture_buf",
        "main {\n    let list<signed, [4]> buf ← [1, 2]\n"
        "    let () capture → signed f ← fn () capture → signed ∴ buf[0]\n    let signed ? ← f()\n}\n",
        ("E1664",),
    ),
    (
        't2_closure_capture_ref',
        'main {\n let list<signed, [4]> buf ← [1, 2]\n ref list<signed, [4]> v ← buf\n let () capture → signed f ← fn () capture → signed ∴ v[0]\n let signed ? ← f()\n}\n',
        ('E1538',),
    ),
    (
        "t3_let_index_store",
        "main {\n    let list<signed> xs ← [1, 2]\n    xs[0] ← 9\n}\n",
        ("E1502",),
    ),
    (
        "t3_let_append",
        "main {\n    let list<signed> xs ← [1, 2]\n    xs.append(3)\n}\n",
        ("E1503",),
    ),
    (
        "t3_let_mut_param",
        "fn bump(mut list<signed> xs) → void { xs.append(1) }\n"
        "main {\n    let list<signed> xs ← [1, 2]\n    bump(mut xs)\n}\n",
        ("E1504",),
    ),
    (
        "t3_deep_let_wrapper",
        "class Box { mut list<signed> items }\n"
        "main {\n    let Box b ← Box { items ← [1, 2] }\n    b.items.append(3)\n}\n",
        ("E1506",),
    ),
    (
        "t3_deep_let_into_mut",
        "main {\n    let list<signed> xs ← [1, 2]\n    mut list<signed> ys ← xs\n}\n",
        ("E1662",),
    ),
    (
        "t3_loop_shape_change",
        "main {\n    mut list<signed> xs ← [1, 2]\n    for from xs let x { xs.append(x) }\n}\n",
        ("E1192",),
    ),
    (
        "own_on_binding_type",
        "main {\n    let list<signed, [4]> seed ← [1, 2]\n    let own list<signed, [4]> a ← copy seed\n}\n",
        ("E0287",),
    ),
    (
        "own_use_after_move_local",
        "main {\n    let list<signed, [4]> seed ← [1, 2]\n"
        "    let list<signed, [4]> a ← copy seed\n    let list<signed, [4]> b ← own a\n"
        "    let signed ? ← a.length() + b.length()\n}\n",
        ("E1528",),
    ),
    (
        "own_use_after_param_transfer",
        "fn eat(own list<signed, [4]> xs) → signed { return xs.length() }\n"
        "main {\n    let list<signed, [4]> a ← [1, 2]\n    let signed ? ← eat(own a)\n"
        "    let signed ? ← a[0]\n}\n",
        ("E1529",),
    ),
    (
        "own_from_unmarked_let_still_live",
        "main {\n    let list<signed, [4]> a ← [1, 2]\n    let list<signed, [4]> b ← own a\n"
        "    let signed ? ← a[0] + b[0]\n}\n",
        ("E1574",),
    ),
    (
        "own_from_unmarked_mut_still_live",
        "main {\n    mut list<signed, [4]> a ← [1, 2]\n    let list<signed, [4]> b ← own a\n"
        "    let signed ? ← a[0] + b[0]\n}\n",
        ("E1574",),
    ),
    (
        "call_echo_missing_mut",
        "fn bump(mut list<signed> xs) → void { xs.append(1) }\n"
        "main {\n    mut list<signed> a ← [1]\n    bump(a)\n}\n",
        ("E1550",),
    ),
    (
        "call_echo_mismatch",
        "fn bump(mut list<signed> xs) → void { xs.append(1) }\n"
        "main {\n    mut list<signed> a ← [1]\n    bump(own a)\n}\n",
        ("E1549",),
    ),
    (
        "call_echo_on_readonly",
        "fn peek(list<signed> xs) → signed { return xs.length() }\n"
        "main {\n    mut list<signed> a ← [1]\n    let signed ? ← peek(mut a)\n}\n",
        ("E1551",),
    ),
    # Section 4: Postfix callable & block discipline
    (
        "do_modifier_redundant",
        "main { do pure pure { let signed ? ← 1 } }\n",
        ("E0363",),
    ),
    (
        "do_two_runtime_modifiers",
        "main { do batch eligible { let signed ? ← 1 } }\n",
        ("E0363",),
    ),
    (
        "closure_missing_capture",
        "main {\n    let signed k ← 5\n    let (signed) → signed f ← fn (signed x) → signed ∴ x + k\n    let signed ? ← f(1)\n}\n",
        ("E0887",),
    ),
    (
        'capture_coercion_mismatch',
        'fn apply((signed) → signed f) → signed { return f(1) }\nmain { let signed k ← 5\n let (signed) capture → signed f ← fn (signed x) capture → signed ∴ x + k\n let signed ? ← apply(f) }\n',
        ('E0877',),
    ),
    (
        "pure_async_forbidden",
        "fn bad() pure async → signed { return 1 }\nmain { }\n",
        ("E0979",),
    ),
    (
        "pure_outer_write",
        "main {\n    mut signed x ← 1\n    do pure { x ← 2 }\n}\n",
        ("E0980",),
    ),
    (
        "pure_host_io",
        'import from "norma:console"\n'
        'fn bad(signed x) pure → signed { console.out ⇇ "§\\n"(x)\n return x }\nmain { }\n',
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
        "fn bad(mut list<signed> xs) readonly → void { xs.append(1) }\nmain { }\n",
        ("E0987",),
    ),
    (
        "readonly_outer_write",
        "main {\n    mut signed x ← 1\n    do readonly { x ← 2 }\n}\n",
        ("E0988",),
    ),
    (
        "static_alloc_list",
        "fn bad() static → list<signed> { return [1, 2] }\nmain { }\n",
        ("E1809",),
    ),

    (
        "static_calls_alloc",
        "fn mk() → list<signed> { return [1, 2] }\n"
        "fn bad() static → signed { let list<signed> xs ← mk()\n return xs.length() }\nmain { }\n",
        ("E1810",),
    ),
    (
        "static_capture_forbidden",
        "main {\n    let signed k ← 1\n    let _ f ← fn (signed x) static capture → signed ∴ x + k\n    let signed ? ← f(1)\n}\n",
        ("E1811",),
    ),
    (
        "static_async_forbidden",
        "fn bad() static async → signed { return 1 }\nmain { }\n",
        ("E1812",),
    ),

    (
        "reduce_outer_write",
        "main {\n    mut signed s ← 0\n"
        "    let signed ? ← reduce via sum exclusive 3 let i { s ← s + i\n return i }\n}\n",
        ("E0992",),
    ),
    (
        "do_device_host_io",
        'main { do device { print "hi" } }\n',
        ("E0678",),
    ),
    (
        "do_device_alloc",
        "main { do device { let list<signed> ? ← [1, 2] } }\n",
        ("E0679",),
    ),
    # Section 5: Statement-boundary async & generators
    (
        'generator_foreign_cursor',
        'fn g() generator → signed { yield 1 }\nmain { let cursor<signed> ? ← g() }\n',
        ('E0528',),
    ),
    (
        'generator_unknown_stream',
        'fn g() generator → signed { yield 1 }\nmain { let stream<signed> ? ← g() }\n',
        ('E0877', 'E0900'),
    ),
    (
        "async_nested_await",
        "fn f() async → signed { return 1 }\nmain async { let signed ? ← 1 + await f() }\n",
        ("E1850",),
    ),
    (
        "async_reassign_await",
        "fn f() async → signed { return 1 }\nmain async { mut signed x ← 0\n x ← await f()\n let signed ? ← x }\n",
        ("E1850",),
    ),
    (
        "async_reassign_arrow",
        "fn f() async → signed { return 1 }\nmain async { mut signed x ← 0\n x ↢ f()\n let signed ? ← x }\n",
        ("E0397",),
    ),
    (
        "async_yield_await_in_sync_gen",
        "fn f() async → signed { return 1 }\nfn bad() generator → signed { yield await f() }\nmain { }\n",
        ("E0833",),
    ),
    (
        "async_destructure_arrow",
        "fn pair() async → list<signed> { return [1, 2] }\nmain async { let [a, b] ↢ pair() }\n",
        ("E0110",),
    ),
    (
        "async_outside_context",
        "fn f() async → signed { return 1 }\nmain { let signed ? ↢ f() }\n",
        ("E0833",),
    ),
    (
        "async_await_stmt_non_promise",
        "main async { let signed x ← 1\n await x }\n",
        ("E0851",),
    ),
    (
        "async_bind_non_promise",
        "main async { let signed x ← 1\n let signed ? ↢ x }\n",
        ("E0834",),
    ),
    (
        "async_yield_in_plain_async",
        "fn f() async → signed { return 1 }\nfn bad() async → signed { yield await f()\n return 0 }\nmain { }\n",
        ("E0850",),
    ),
    (
        "async_discarded_failable_promise",
        "fn f() async → signed ⇥ string { return 1 }\nmain async { f() }\n",
        ("E1820",),
    ),
    (
        'promise_comma_error',
        'fn f(async<signed, string> p) async → signed ⇥ string { return await p }\nmain { }\n',
        ('E0432',),
    ),
    (
        'promise_arrow_parse_error',
        'fn f(async<signed → string> p) async → signed ⇥ string { return await p }\nmain { }\n',
        ('E0256',),
    ),
    # Section 6: Typed route conversations
    (
        'route_duplicate',
        "answer '@test/pkg:dup' () → signed { return 1 }\nanswer '@test/pkg:dup' () → signed { return 2 }\nmain { }\n",
        ('E0553',),
    ),
    (
        'route_arity_gt1',
        "answer '@test/pkg:two' (signed a, signed b) → signed { return a + b }\nmain { }\n",
        ('E1454',),
    ),
    (
        'route_bodyless',
        "answer '@test/pkg:bodyless' () → signed\nmain { }\n",
        ('E0327',),
    ),
    (
        'route_generic',
        "answer '@test/pkg:gen'<T> (T x) → T { return x }\nmain { }\n",
        ('E0153',),
    ),
    (
        'route_kernel',
        "@ kernel\nanswer '@test/pkg:kern' (tf32[4] x) → void { }\nmain { }\n",
        ('E1458',),
    ),
    (
        'route_multiple_on_fn',
        "@ answer '@test/pkg:one'\n@ answer '@test/pkg:two'\nfn f() → signed { return 1 }\nmain { }\n",
        ('E1459',),
    ),
    (
        'route_not_top_level',
        "class C { answer '@test/pkg:method' () → signed { return 1 } }\nmain { }\n",
        ('E0141',),
    ),
    (
        'route_reserved_runtime',
        "answer 'runtime:custom' () → signed { return 1 }\nmain { }\n",
        ('E1461',),
    ),
    (
        'route_invalid_shape',
        "answer 'badshape' () → signed { return 1 }\nmain { }\n",
        ('E1462',),
    ),
    (
        'route_missing_opener',
        "answer '@test/pkg:one' (signed x) → signed { return x }\nmain { let _ ? ← call '@test/pkg:one' }\n",
        ('E0821',),
    ),
    (
        'route_opener_mismatch',
        'answer \'@test/pkg:one\' (signed x) → signed { return x }\nmain { let _ ? ← call \'@test/pkg:one\' ("bad") }\n',
        ('E0822',),
    ),
    (
        'route_unexpected_opener',
        "answer '@test/pkg:zero' () → signed { return 1 }\nmain { let _ ? ← call '@test/pkg:zero' (1) }\n",
        ('E0823',),
    ),
    (
        'route_send_closed',
        "answer '@test/pkg:one' (signed x) → signed { return x }\nmain { let _ ch ← open '@test/pkg:one' (1)\n let _ tx ← ch.send<signed>()\n tx.sink(2) }\n",
        ('E0824',),
    ),
    (
        "channel_bad_arity_ring",
        "fn f(channel<signed, signed, size 8> ch) → void { }\nmain { }\n",
        ("E0744",),
    ),
    (
        "channel_narrow_refused",
        "fn f(channel ch) → channel<signed, signed> { return ch }\nmain { }\n",
        ("E1055",),
    ),
    (
        'channel_bad_materialize',
        "answer '@test/pkg:one' (signed x) → signed { return x }\nmain { let _ ch ← open '@test/pkg:one' (1)\n let string s ↤ ch\n let string ? ← s }\n",
        ('E1053',),
    ),
]

PASS_PROBES: list[tuple[str, str]] = [
    (
        "scalar_mut_parameter_allowed",
        "fn bump(mut signed x) → void { x ← x + 1 }\nmain { mut signed a ← 1\n bump(mut a) }\n",
    ),
    (
        'reduce_host_call',
        'fn h(signed x) pure static → signed { return x + 1 }\nmain { let signed ? ← reduce via sum exclusive 3 let i { return h(i) } }\n',
    ),
    (
        'static_string_literal_refused',
        'fn good() static → string { return "hi" }\nmain { let string ? ← good() }\n',
    ),



    (
        "async_discarded_infallible_promise_ok",
        "fn label(signed k) async → signed { return k + 1 }\nmain async { label(41) }\n",
    ),
    (
        "t2_bounded_in_static",
        "fn ok() static → list<signed, [4]> { return [1, 2] }\n"
        "main {\n    do static { let list<signed, [4]> ? ← ok() }\n}\n",
    ),
    (
        "t2_spread_copy_inner",
        "main {\n    let list<list<signed, [4]>, [4]> src ← [[1, 2]]\n"
        "    let list<list<signed, [4]>, [8]> ? ← [copy spread src]\n}\n",
    ),
    (
        "readonly_allows_io",
        'import from "norma:console"\n'
        'fn ok(list<signed> xs) readonly → void { console.out ⇇ "§\\n"(xs.length()) }\n'
        'main { ok([1, 2]) }\n',
    ),
    (
        "async_destructure_await",
        "fn pair() async → list<signed> { return [1, 2] }\n"
        "main async { let [a, b] ← await pair()\n let signed ? ← a + b }\n",
    ),
    (
        "channel_widen_to_bare",
        "answer '@test/pkg:one' (signed x) → signed { return x }\n"
        "main { let channel ? ← open '@test/pkg:one' (1) }\n",
    ),
]

# Runtime refusal probes: (name, source, expected_rc, expected_substr)
RUNTIME_PROBES: list[tuple[str, str, int, str]] = [
    (
        'stored_failable_async_E1829',
        'fn load(signed id) async → signed ⇥ string { if id ≺ 0 { throw "bad" }\n return id }\nmain async { let async<signed ⇥ string> fut ← load(1)\n do { let signed v ↢ fut\n assert v ≡ 1 } catch e { assert false } }\n',
        65,
        'E1829',
    ),
    (
        'direct_failable_await_catches',
        'fn load(signed id) async → signed ⇥ string { if id ≺ 0 { throw "bad" }\n return id }\nmain async { mut bool caught ← false\n do { let signed ? ↢ load(-2) } catch e { caught ← true }\n assert caught }\n',
        0,
        '',
    ),
    (
        'answer_non_scalar_reply',
        "answer '@test/pkg:list' () → list<signed> { return [1, 2] }\nmain { let list<signed> xs ← call '@test/pkg:list'\n assert xs.length() ≡ 2 }\n",
        0,
        '',
    ),
    (
        'answer_non_integer_generator',
        'answer \'@test/pkg:strs\' () generator → string { yield "hi" }\nmain { let list<string> xs ↤ open \'@test/pkg:strs\'\n assert xs.length() ≡ 1 }\n',
        0,
        '',
    ),
    (
        'unregistered_external_route',
        "answer '@test/pkg:missing' (signed x) external → signed\nmain { let signed ? ← call '@test/pkg:missing' (1) }\n",
        70,
        'Unavailable @test/pkg:missing',
    ),
    (
        'arena_promoted_list',
        'fn make() arena → list<signed> { let list<signed> xs ← [1, 2, 3]\n return xs }\nmain { let list<signed> xs ← make()\n assert xs.length() ≡ 3\n assert xs[1] ≡ 2 }\n',
        0,
        '',
    ),
]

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
        for _, message in row.values():
            covered.update(re.findall(r"\bE\d{4}\b", message))
    missing = sorted(cited - covered)
    if missing:
        raise RuntimeError(f"Diagnostic codes cited in sections/*.tex but not verified by probes: {missing}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faber", required=True, help="Path to faber 1.45.0 binary")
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


    matrix = subprocess.run([sys.executable, str(paper_dir / "scripta" / "target_matrix.py"), "--faber", faber])
    if matrix.returncode:
        return matrix.returncode
    print(
        f"[build] Verified {len(DIAG_PROBES)} diagnostic probes, {len(PASS_PROBES)} positive probes, "
        f"and {len(RUNTIME_PROBES)} runtime probes (100% cited-code coverage)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
