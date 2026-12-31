#!/usr/bin/env python3
"""Verify 1.45.0 conversion, normalized HIR, display, diagnostics and locale probes."""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile

import locale_limits
from pathlib import Path

ALL_LOCALES = [
    "ar", "de", "en", "es", "fr", "he", "hi", "la",
    "pt-BR", "ru", "th-TH", "vi", "zh-Hans", "zh-Hant",
]
EXPECTED_DISPLAY = {
    "en": b"true | false | none | tuple [1, 2]\n",
    "la": b"verum | falsum | nihil | iuncta [1, 2]\n",
    "zh-Hans": "真 | 假 | 无 | 元组 [1, 2]\n".encode("utf-8"),
    "zh-Hant": "真 | 假 | 無 | 元組 [1, 2]\n".encode("utf-8"),
    "he": "אמת | שקר | כלום | רשומה [1, 2]\n".encode("utf-8"),

    "hi": "सत्य | असत्य | कुछनहीं | टपल [1, 2]\n".encode("utf-8"),
    "ar": "صواب | خطأ | لاشيء | توبل [1, 2]\n".encode("utf-8"),
    "th-TH": "จริง | เท็จ | ไม่มี | ทูเพิล [1, 2]\n".encode("utf-8"),
    "vi": "đúng | sai | hư_không | bộ [1, 2]\n".encode("utf-8"),
    "es": b"verdadero | falso | nada | tupla [1, 2]\n",
    "pt-BR": b"verdadeiro | falso | nenhum | tupla [1, 2]\n",
    "de": b"wahr | falsch | nichts | tupel [1, 2]\n",
    "fr": b"vrai | faux | rien | tuple [1, 2]\n",
    "ru": "истина | ложь | ничто | кортеж [1, 2]\n".encode("utf-8"),
}


def run_bytes(cmd: list[str], stdin_bytes: bytes | None = None) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(cmd, input=stdin_bytes, capture_output=True)


def run_text(cmd: list[str], stdin_text: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, input=stdin_text, capture_output=True, text=True)



def parse_sexp(text: str) -> list:
    """Parse canonical HIR S-expression output into nested Python lists of atom strings."""
    tokens = re.findall(r'\(|\)|"(?:[^"\\]|\\.)*"|[^\s()]+', text)
    stack: list[list] = [[]]
    for tok in tokens:
        if tok == "(":
            lst: list = []
            stack[-1].append(lst)
            stack.append(lst)
        elif tok == ")":
            assert len(stack) > 1, "unbalanced closing paren in HIR S-expression"
            stack.pop()
        else:
            stack[-1].append(tok)
    assert len(stack) == 1 and len(stack[0]) == 1, "expected single root S-expression"
    return stack[0][0]


def find_sexp_child(node: list, tag: str) -> list:
    for child in node[1:]:
        if isinstance(child, list) and child and child[0] == tag:
            return child
    raise AssertionError(f"missing ({tag} ...) child in HIR S-expression")


def strip_hir_node(node: list | str, syms: list[str]) -> list | str:
    if isinstance(node, list):
        if node and node[0] == "span":
            return ["span", "_", "_"]
        if len(node) == 2 and node[0] == "sym" and isinstance(node[1], str) and node[1].isdigit():
            idx = int(node[1])
            assert idx < len(syms), f"out-of-range interner index {idx}"
            return ["sym", syms[idx]]
        return [strip_hir_node(child, syms) for child in node]
    return node


def normalize_hir(sexp: str) -> tuple[list, list, list, str]:
    """Parse HIR S-expression into (normalized_items, normalized_block, ordered_types, sinking_line)."""
    root = parse_sexp(sexp)
    syms = find_sexp_child(root, "interner")[1:]
    type_table = find_sexp_child(root, "type-table")
    ordered_types = find_sexp_child(type_table, "types")[1:]
    module = find_sexp_child(root, "module")
    norm_items = strip_hir_node(find_sexp_child(module, "items"), syms)
    norm_block = strip_hir_node(find_sexp_child(module, "block"), syms)
    m_sink = re.search(r'\(sinking [^\n]+', sexp)
    sinking_line = m_sink.group(0).strip() if m_sink else ""
    return norm_items, norm_block, ordered_types, sinking_line



def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faber", type=Path, required=True)
    parser.add_argument("--paper-dir", type=Path, required=True)
    args = parser.parse_args()

    faber = str(args.faber)
    examples = args.paper_dir / "examples"
    tmp = Path(tempfile.mkdtemp(prefix="paper04-probes-"))
    try:
        # 1. 14-locale round-trip census (raw bytes) & exact normalized HIR equivalence on 01_word_audit.fab
        ex1 = examples / "01_word_audit.fab"
        canon_en = run_bytes([faber, "convert", str(ex1), "--to", "en", "--stdout"])
        assert canon_en.returncode == 0, canon_en.stderr.decode("utf-8", errors="replace")
        expected_audit_out = b"ok:almanac/canamla n=3 w=6\nfallback: empty\n"

        baseline_hir: tuple[list, list, list, str] | None = None

        for loc in ALL_LOCALES:
            conv = run_bytes([faber, "convert", str(ex1), "--to", loc, "--stdout"])
            assert conv.returncode == 0, f"convert -> {loc} failed: {conv.stderr.decode('utf-8', errors='replace')}"
            out_file = tmp / f"audit_{loc}.fab"
            out_file.write_bytes(conv.stdout)

            chk_plain = run_text([faber, "check", str(out_file)])
            assert chk_plain.returncode == 0, f"check {loc} failed: {chk_plain.stderr}"

            chk_deny = run_text([faber, "check", "--deny-warnings", str(out_file)])
            assert chk_deny.returncode == 0, f"check --deny-warnings {loc} failed: {chk_deny.stderr}"

            run_res = run_bytes([faber, "run", str(out_file)])
            assert run_res.returncode == 0, f"run {loc} failed: {run_res.stderr.decode('utf-8', errors='replace')}"
            assert run_res.stdout == expected_audit_out, f"raw-byte stdout mismatch on {loc}: {run_res.stdout!r}"

            hir_res = run_text([faber, "debug", "hir", str(out_file)])
            assert hir_res.returncode == 0, f"debug hir {loc} failed: {hir_res.stderr}"
            norm = normalize_hir(hir_res.stdout)
            if baseline_hir is None:
                baseline_hir = norm
            else:
                assert norm == baseline_hir, f"normalized HIR (module, type table and sinking) diverged on {loc}"

            idem = run_bytes([faber, "convert", str(out_file), "--to", loc, "--stdout"])
            assert idem.returncode == 0 and idem.stdout == conv.stdout, f"raw-byte idempotency failed on {loc}"

            rt = run_bytes([faber, "convert", str(out_file), "--to", "en", "--stdout"])
            assert rt.returncode == 0 and rt.stdout == canon_en.stdout, f"raw-byte round-trip -> en failed on {loc}"

        assert baseline_hir is not None

        # 2. 14-locale live runtime display tokens (raw bytes, including tuple) on 05_display_tokens.fab
        ex5 = examples / "05_display_tokens.fab"
        for loc in ALL_LOCALES:
            conv5 = run_bytes([faber, "convert", str(ex5), "--to", loc, "--stdout"])
            assert conv5.returncode == 0, f"convert ex5 -> {loc}: {conv5.stderr.decode('utf-8', errors='replace')}"
            f5 = tmp / f"disp_{loc}.fab"
            f5.write_bytes(conv5.stdout)
            r5 = run_bytes([faber, "run", str(f5)])
            assert r5.returncode == 0, f"run ex5 {loc}: {r5.stderr.decode('utf-8', errors='replace')}"
            assert r5.stdout == EXPECTED_DISPLAY[loc], f"raw-byte display token mismatch {loc}: {r5.stdout!r}"

        locale_limits.run(faber, examples, tmp)
        print("[build] Verified 14-locale conversion, normalized HIR, display, diagnostics, sealing, collision and limit probes.")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
