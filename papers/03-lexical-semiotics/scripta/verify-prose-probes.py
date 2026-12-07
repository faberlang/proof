#!/usr/bin/env python3
"""Verify Paper 03 Table 4 diagnostic probes and Section 5.1 newline behaviors live."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile


DIAG_PROBES: list[tuple[str, str, str]] = [
    ("assign_eq", "main { mut int x ← 1; x = 5 }", "E0397"),
    ("compound_plus_eq", "main { mut int x ← 1; x += 1 }", "E0397"),
    ("ascii_eq", "main { let bool b ← 1 == 2 }", "E0381"),
    ("ascii_lt", "main { let bool b ← 1 < 2 }", "E0381"),
    ("ascii_bang", "main { let bool b ← !true }", "E1851"),
    ("ascii_arrow", "main { let int x <- 5 }", "E1851"),
    ("ascii_and", "main { let bool b ← true && false }", "E0080"),
    ("ascii_or", "main { let bool b ← true || false }", "E0080"),
    ("ascii_ret_arrow", "fn f(int a) -> int { return a }\nmain { }", "E0327"),
    ("ternary_q_colon", "main { let int x ← true ? 1 : 2 }", "E0383"),
    ("nullable_suffix", "fn f(int? x) → int { return 0 }\nmain { }", "E0428"),
    ("dotdot_range", "main { let _ r ← 0..5 }", "E0141"),
    ("slash_comment", "main { // hi\n let int x ← 1 }", "E0082"),
    ("block_comment", "main { /* hi */ let int x ← 1 }", "E0081"),
    ("var_typed", "main { var int x ← 5 }", "E0324"),
    ("var_untyped_analysis", "main { var x ← 5 }", "E0510"),
    ("let_missing_type", "main { let x ← 5 }", "E0288"),
    ("const_runtime_arrow", "main { const int c ← 1 }", "E0310"),
    ("const_runtime_eq", "fn f(int a) → int { const int c = a\n return c }\nmain { }", "E1632"),
    ("underscore_name", "main { let int _ ← 1 }", "E0323"),
    ("qmark_type", "main { let ? x ← 1 }", "E0421"),
    ("mut_qmark", "main { mut int ? ← 1 }", "E0302"),
    ("ref_qmark", "main { let int x ← 1\n ref int ? ← x }", "E0307"),
    ("read_qmark", "main { let int y ← ? }", "E0397"),
    ("empty_list_hole", "main { let list<_> xs ← [] }", "E1328"),
    ("int_to_f64_store", "fn f(int n) → f64 { let f64 x ← n\n return x }\nmain { }", "E0905"),
    ("schema_two_columns_same_line", "schema S { column int a column int b }\nmain { }", "E1671"),
]

PASS_PROBES: list[tuple[str, str]] = [
    ("schema_single_col_same_line", "schema S { column int id }\nmain { }"),
    ("ternary_check_ballot", "main { let int x ← true ✓ 1 ✗ 2 }"),
    ("cross_line_dot_capture", 'main { let int n ← "hi"\n .length() }'),
    ("cross_line_index_capture", "main { let int n ← [10, 20]\n [1] }"),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faber", type=Path, required=True, help="Path to faber binary")
    args = parser.parse_args()

    faber = str(args.faber)
    with tempfile.TemporaryDirectory(prefix="paper03-probes-") as td:
        probe = Path(td) / "probe.fab"
        for name, src, expected_code in DIAG_PROBES:
            probe.write_text(src + "\n", encoding="utf-8")
            proc = subprocess.run([faber, "check", "--no-diagnostics", str(probe)], capture_output=True, text=True)
            out = proc.stdout + proc.stderr
            if proc.returncode == 0 or expected_code not in out:
                print(f"error: diagnostic probe `{name}` expected `{expected_code}`, got rc={proc.returncode}: {out.strip()}", file=sys.stderr)
                return 1

        for name, src in PASS_PROBES:
            probe.write_text(src + "\n", encoding="utf-8")
            proc = subprocess.run([faber, "check", "--no-diagnostics", str(probe)], capture_output=True, text=True)
            if proc.returncode != 0:
                print(f"error: pass probe `{name}` failed (rc={proc.returncode}): {(proc.stdout + proc.stderr).strip()}", file=sys.stderr)
                return 1

    print(f"[build] Verified {len(DIAG_PROBES)} Table 4/newline diagnostic probes and {len(PASS_PROBES)} positive syntax probes.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
