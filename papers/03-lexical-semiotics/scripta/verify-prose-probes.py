#!/usr/bin/env python3
"""Verify Paper 03 Table 4 diagnostic triggers and key Section 5.1 newline/postfix probes live."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile


# Every Table 4 diagnostic row (plus Section 5.1 newline error probes):
# (probe_name, source, expected_codes, require_nonzero_exit)
DIAG_PROBES: list[tuple[str, str, tuple[str, ...], bool]] = [
    ("confusable_names", "main { let signed cope ← 1\n let signed соре ← 2\n let signed total ← cope + соре }", ("W0067",), False),
    ("assignment_multiline_ascii_eq", "main {\n mut signed x ← 1\n x = 2\n}", ("E1917",), True),
    ("duplicate_license", "+++ toml\nlocale = \"en\"\n+++ license mit\nMIT\n+++ license mit\nMIT\n+++ faber\nmain {}", ("E0454",), True),
    ("assign_eq", "main { mut signed x ← 1; x = 5 }", ("E0397",), True),
    ("compound_plus_eq", "main { mut signed x ← 1; x += 1 }", ("E0397",), True),
    ("ascii_eq", "main { let bool b ← 1 == 2 }", ("E0381",), True),
    ("ascii_neq", "main { let bool b ← 1 != 2 }", ("E0381",), True),
    ("ascii_lt", "main { let bool b ← 1 < 2 }", ("E0381",), True),
    ("ascii_bang", "main { let bool b ← !true }", ("E1851",), True),
    ("ascii_arrow", "main { let signed x <- 5 }", ("E1851",), True),
    ("ascii_and", "main { let bool b ← true && false }", ("E0080",), True),
    ("ascii_or", "main { let bool b ← true || false }", ("E0080",), True),
    ("ascii_ret_arrow", "fn f(signed a) -> signed { return a }\nmain { }", ("E0327",), True),
    ("ternary_q_colon", "main { let signed x ← true ? 1 : 2 }", ("E0383",), True),
    ("nullable_suffix", "fn f(signed? x) → signed { return 0 }\nmain { }", ("E0428",), True),
    ("dotdot_range", "main { let _ r ← 0..5 }", ("E1919",), True),
    ("slash_comment", "main { // hi\n let signed x ← 1 }", ("E0082",), True),
    ("block_comment", "main { /* hi */ let signed x ← 1 }", ("E0081",), True),
    ("escaped_quote_warn", 'main { let string s ← "she said \\"hi\\"" }', ("W0055",), False),
    ("var_typed", "main { var signed x ← 5 }", ("E0324",), True),
    ("var_untyped_analysis", "main { var x ← 5 }", ("E0324",), True),
    ("let_missing_type", "main { let x ← 5 }", ("E0288",), True),
    ("const_runtime_arrow", "main { const signed c ← 1 }", ("E0310",), True),
    ("const_runtime_eq", "fn f(signed a) → signed { const signed c = a\n return c }\nmain { }", ("E1632",), True),
    ("underscore_name", "main { let signed _ ← 1 }", ("E0323",), True),
    ("underscore_loop_binder", "main { let list<signed> xs ← [1]\n for from xs let _ { } }", ("E0259",), True),
    ("qmark_type", "main { let ? x ← 1 }", ("E0421",), True),
    ("mut_qmark", "main { mut signed ? ← 1 }", ("E0302",), True),
    ("ref_qmark", "main { let signed x ← 1\n ref signed ? ← x }", ("E0307",), True),
    ("read_qmark", "main { let signed y ← ? }", ("E1920",), True),
    ("empty_list_hole", "main { let list<_> xs ← [] }", ("E1328",), True),
    ("int_to_f64_store", "fn f(signed n) → f64 { let f64 x ← n\n return x }\nmain { }", ("E0905",), True),
    ("missing_mut_echo", "fn bump(mut list<signed> xs) { xs.append(1) }\nmain { mut list<signed> xs ← [1]\n bump(xs) }", ("E1550",), True),
    ("missing_size_echo", "fn mk<T, size N>(list<T> xs) → signed { return N }\nmain { let signed n ← mk<signed, 2>([1]) }", ("E1570",), True),
    ("bare_policy_hole", "enum Mode { Fast, Safe }\nclass Box<via P ∈ Mode> { let signed v }\nfn take<via P ∈ Mode>(Box<via P> b) → signed { return b.v }\nmain { let Box<via Fast> b ← Box<via Fast> { v ← 1 }\n let signed n ← take<_>(b) }", ("E0705",), True),
    ("unsolved_policy_hole", "enum Mode { Fast, Safe }\nfn tag<via P ∈ Mode>(signed x) → signed { return x }\nmain { let signed n ← tag<via _>(1) }", ("E0706",), True),
    ("schema_two_columns_same_line", "schema S { column signed a column signed b }\nmain { }", ("E1671",), True),
    ("unbraced_annotation_same_line", "@ public fn f() → signed { return 1 }\nmain { }", ("E0353",), True),
    ("throw_newline_unreachable", 'fn f() → signed ⇥ string { throw "e"\n if true { return 1 }\n return 0 }\nmain { }', ("W0016",), False),
    ("panic_newline_unreachable", 'fn f() → signed { panic "m"\n if true { return 1 }\n return 0 }\nmain { }', ("W0016",), False),
    ("return_newline_void", "fn f() → signed { return\n 1 }\nmain { }", ("E1040", "W0016"), True),
    ("await_expr_same_line", "fn f(promise<signed> p) async → signed { let signed x ← 1 + await p\n return x }\nmain { }", ("E1850",), True),
    ("cross_line_call_capture", "fn f() → signed { return 1 }\nmain { let signed x ← f()\n (1 + 2) }", ("E1314", "W0069"), True),
]

PASS_PROBES: list[tuple[str, str]] = [
    ("distinct_licenses", "+++ toml\nlocale = \"en\"\n+++ license mit\nMIT\n+++ license apache-2.0\nApache\n+++ faber\nmain {}"),
    ("license_after_faber", "+++ faber\nmain {}\n+++ license mit\nMIT"),
    ("schema_single_col_same_line", "schema S { column signed id }\nmain { }"),
    ("guarded_throw_same_line", 'fn f() → signed ⇥ string { throw "e" if true\n return 1 }\nmain { let signed ? ← f() ⊥ 0 }'),
    ("guarded_panic_same_line", 'fn f() → signed { panic "m" if false\n return 1 }\nmain { let signed ? ← f() }'),
    ("ternary_check_ballot", "main { let signed ? ← true ✓ 1 ✗ 2 }"),
]

RUN_PROBES: list[tuple[str, str, bytes]] = [
    (
        "cross_line_dot_capture",
        'import from "norma:console"\nmain {\n    let signed n ← "hi"\n    .length()\n    console.out ⇇ "§\\n"(n)\n}',
        b"2\n",
    ),
    (
        "cross_line_index_capture",
        'import from "norma:console"\nmain {\n    let signed n ← [10, 20]\n    [1]\n    console.out ⇇ "§\\n"(n)\n}',
        b"20\n",
    ),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faber", type=Path, required=True, help="Path to faber binary")
    args = parser.parse_args()

    faber = str(args.faber.resolve())
    with tempfile.TemporaryDirectory(prefix="paper03-probes-") as td:
        probe = Path(td) / "probe.fab"
        for name, src, expected_codes, require_nonzero in DIAG_PROBES:
            probe.write_text(src + "\n", encoding="utf-8")
            cmd = [faber, "check", "--no-diagnostics", str(probe)]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            out = proc.stdout + proc.stderr
            if require_nonzero and proc.returncode == 0:
                print(f"error: diagnostic probe `{name}` unexpectedly exited 0 (expected {expected_codes})", file=sys.stderr)
                return 1
            if not require_nonzero and proc.returncode != 0:
                print(f"error: warning probe `{name}` failed (rc={proc.returncode}): {out.strip()}", file=sys.stderr)
                return 1
            for code in expected_codes:
                if code not in out:
                    print(f"error: diagnostic probe `{name}` expected `{code}`, got rc={proc.returncode}: {out.strip()}", file=sys.stderr)
                    return 1

        for name, src in PASS_PROBES:
            probe.write_text(src + "\n", encoding="utf-8")
            proc = subprocess.run([faber, "check", "--deny-warnings", "--no-diagnostics", str(probe)], capture_output=True, text=True)
            if proc.returncode != 0:
                print(f"error: pass probe `{name}` failed (rc={proc.returncode}): {(proc.stdout + proc.stderr).strip()}", file=sys.stderr)
                return 1

        for name, src, expected_bytes in RUN_PROBES:
            probe.write_text(src + "\n", encoding="utf-8")
            proc = subprocess.run([faber, "run", str(probe)], capture_output=True)
            if proc.returncode != 0 or proc.stdout != expected_bytes:
                print(
                    f"error: run probe `{name}` expected {expected_bytes!r}, got rc={proc.returncode} stdout={proc.stdout!r} stderr={proc.stderr.decode('utf-8', 'replace')!r}",
                    file=sys.stderr,
                )
                return 1

    print(
        f"[build] Verified {len(DIAG_PROBES)} Table 4/newline diagnostic probes, "
        f"{len(PASS_PROBES)} compile probes, and {len(RUN_PROBES)} runtime probes."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
