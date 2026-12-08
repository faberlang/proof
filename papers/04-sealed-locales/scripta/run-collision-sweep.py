#!/usr/bin/env python3
"""Reproducible 281-word Latin target-locale identifier collision sweep for Paper 04 (Table 9).

Candidate selection rule:
  All unique identifier-shaped surface spellings matching `^[A-Za-z_][A-Za-z0-9_]*$`
  across the Latin (`la`) reader pack's `[keywords]` and `[types]` tables in `faber 1.33.0`
  (281 distinct candidates).

Probe templates (`en` -> `la` via `faber convert --to la --stdout`, then `faber check`):
  1. Expression-read slot:
       @ public
       fn probe() → int {
           let int W ← 7
           return W + 1
       }
  2. Mutable assignment-target (LHS) slot:
       @ public
       fn probe() → int {
           mut int W ← 7
           W ← W + 1
           return W
       }

Usage:
  python3 papers/04-sealed-locales/scripta/run-collision-sweep.py --faber ~/.faber/bin/faber
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# Exact 281 identifier-shaped Latin keywords and built-in types in faber 1.33.0
# (`^[A-Za-z_][A-Za-z0-9_]*$`, sorted lexicographically).
LATIN_CANDIDATES: tuple[str, ...] = (
    "ArithmeticaFault", "ConversioFault", "IndexFault", "MapFault", "NaN", "RangeFault",
    "ab", "ad", "adfirma", "air", "alias", "allowed", "annotatio", "ante", "apud",
    "argmaxima", "argminima", "argumenta", "ascendens", "ascii", "atomic", "aut", "axis",
    "backward", "be", "bin", "binding", "bits", "bivalens", "bound_resource_binding",
    "brevis", "cape", "capta", "captura", "casu", "causal", "cede", "ceil", "census",
    "ceteri", "ceterum", "clampa", "clausura", "cli", "closing", "code", "columna",
    "commune", "complexus", "contract", "conversio", "copia", "cum", "cursor", "cursor_t",
    "custodi", "de", "decimalis", "descendens", "descriptio", "discerne", "discretio",
    "donec", "dum", "ego", "elige", "ergo", "errata", "erratum", "erratur", "est", "et",
    "ex", "exactus", "exclusive", "exemplum", "exitus", "exspecta", "faber", "fac",
    "factum", "falsum", "fer", "field", "fiet", "filtrum", "filum", "finge", "fiunt",
    "fixum", "floor", "forma", "fractus", "fragilis", "fragment", "fragment_output",
    "full", "functio", "futura", "futurum", "generis", "genus", "gregatim", "half",
    "half_even", "heap", "hex", "iace", "iacit", "idonea", "ignotum", "immutata",
    "imperia", "imperium", "implendum", "implet", "importa", "incipit", "inclusive",
    "inferior", "insere", "insignatus", "instans", "inter", "interceptum", "interleaved",
    "interna", "intervallum", "intra", "intutus", "involuta", "itera", "iuncta", "json",
    "lane", "laxus", "le", "lege", "lineam", "lista", "littera", "longum", "machina",
    "magnitudo", "mapa", "matrix", "maxima", "meta", "methodus", "metior", "meus",
    "minima", "mir", "modulus", "modulus_t", "mone", "mori", "nega", "nihil", "nomen",
    "non", "nondum", "nota", "note", "nucleum", "nulla", "numeratio", "numerus",
    "numquam", "objectum", "obsoletum", "oct", "omitte", "omnia", "operandus", "optio",
    "optiones", "order", "ordering", "ordinata", "ordo", "pagina", "paginae", "param",
    "penes", "per", "perge", "permitte", "pipeline", "postpara", "postparabit",
    "praefixum", "praepara", "praeparabit", "prima", "privata", "pro", "proba",
    "probandum", "promissum", "protecta", "publica", "purus", "queue", "quidlibet",
    "quilibet", "radix", "ratio", "redde", "reducta", "reflexa", "regex", "regio",
    "reice", "repete", "replace", "requirit", "resource_binding", "retired", "role",
    "route", "rumpe", "saturatus", "scan", "schema", "scribe", "scrinium", "scriptum",
    "secus", "series", "sermo", "shader_contract", "si", "signatus", "sin", "since",
    "singula", "sinking", "siste", "sit", "solum", "solum_in", "sparge", "sparsa",
    "sponte", "stack", "summa", "superior", "tabula", "tabulae", "tacet", "tag", "target",
    "temporis", "tensor", "textus", "tier", "total", "trunc", "tuus", "typus", "ubi",
    "ubique", "usque", "ut", "vacua", "vacuum", "valor", "varia", "varying", "vector",
    "vel", "verba", "verbum", "versio", "verte", "vertex_layout", "verum", "via", "vide",
    "visibilitas",
)

EXPECTED_EXPR_FAIL = [
    "ad", "clausura", "ego", "exspecta", "filum", "finge", "iuncta", "non", "praefixum",
]
EXPECTED_WARNINGS = {
    "W0038": ["NaN", "falsum", "nulla", "verum"],
    "W0037": ["vacua"],
    "W0036": ["mone", "nota", "scribe", "sin", "vide"],
}


def run_probe(faber: str, tmp: Path, name: str, src: str) -> tuple[int, int | None, list[str]]:
    in_path = tmp / f"{name}.fab"
    in_path.write_bytes(src.encode("utf-8"))
    conv = subprocess.run([faber, "convert", str(in_path), "--to", "la", "--stdout"], capture_output=True)
    if conv.returncode != 0:
        out_text = (conv.stdout + conv.stderr).decode("utf-8", errors="replace")
        codes = sorted(set(re.findall(r"\b[EWI]\d{4}\b", out_text)))
        return conv.returncode, None, codes
    la_path = tmp / f"{name}_la.fab"
    la_path.write_bytes(conv.stdout)
    chk = subprocess.run([faber, "check", str(la_path)], capture_output=True)
    chk_text = (chk.stdout + chk.stderr).decode("utf-8", errors="replace")
    codes = sorted(set(re.findall(r"\b[EWI]\d{4}\b", chk_text)))
    return 0, chk.returncode, codes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faber", type=Path, default=Path("faber"), help="Path to faber 1.33.0 binary")
    args = parser.parse_args()

    faber = str(args.faber)
    assert len(LATIN_CANDIDATES) == 281

    expr_fail: list[str] = []
    lhs_fail: list[str] = []
    lhs_source_fail: list[tuple[str, list[str]]] = []
    warn_buckets: dict[str, list[str]] = {}
    warned_words: set[str] = set()

    tmp = Path(tempfile.mkdtemp(prefix="paper04-collision-sweep-"))
    try:
        for w in LATIN_CANDIDATES:
            expr_src = (
                '+++ toml\nlocale = "en"\n\n+++ faber\n'
                f'@ public\nfn probe() → int {{\n    let int {w} ← 7\n    return {w} + 1\n}}\nmain {{}}\n'
            )
            conv_rc, chk_rc, codes = run_probe(faber, tmp, f"expr_{w}", expr_src)
            if conv_rc != 0:
                assert "E0049" in codes, f"expr {w}: expected E0049, got {codes}"
                expr_fail.append(w)
            else:
                assert chk_rc == 0, f"expr {w}: check failed with rc={chk_rc}, codes={codes}"
                for code in codes:
                    if code.startswith("W"):
                        warn_buckets.setdefault(code, []).append(w)
                        warned_words.add(w)

            lhs_src = (
                '+++ toml\nlocale = "en"\n\n+++ faber\n'
                f'@ public\nfn probe() → int {{\n    mut int {w} ← 7\n    {w} ← {w} + 1\n    return {w}\n}}\nmain {{}}\n'
            )
            lhs_rc, lhs_chk_rc, lhs_codes = run_probe(faber, tmp, f"lhs_{w}", lhs_src)
            if lhs_rc != 0:
                if "E0049" in lhs_codes:
                    lhs_fail.append(w)
                else:
                    lhs_source_fail.append((w, lhs_codes))
            else:
                assert lhs_chk_rc == 0, f"lhs {w}: check failed with rc={lhs_chk_rc}, codes={lhs_codes}"

        print(f"Candidates swept: {len(LATIN_CANDIDATES)}")
        print(f"Expression-read E0049 ({len(expr_fail)}): {expr_fail}")
        print(f"Assignment-LHS E0049 ({len(lhs_fail)}): {lhs_fail}")
        print(f"Assignment-LHS source-en refusal ({len(lhs_source_fail)}): {lhs_source_fail}")
        print(f"Total unique warned words in read slot: {len(warned_words)}")
        for wk, ws in sorted(warn_buckets.items()):
            print(f"Read warning {wk} ({len(ws)}): {ws}")

        assert expr_fail == EXPECTED_EXPR_FAIL, f"expr_fail mismatch: {expr_fail}"
        assert len(lhs_fail) == 51, f"expected 51 assignment-LHS E0049 failures, got {len(lhs_fail)}"
        assert lhs_source_fail == [("schema", ["E0141"])], f"unexpected lhs_source_fail: {lhs_source_fail}"
        for must_fail in ("functio", "sit", "redde", "si", "et"):
            assert must_fail in lhs_fail, f"expected {must_fail} in lhs_fail"
        for must_pass in ("numerus", "textus"):
            assert must_pass not in lhs_fail and must_pass not in expr_fail
        assert warn_buckets == EXPECTED_WARNINGS, f"warn_buckets mismatch: {warn_buckets}"
        assert len(warned_words) == 10, f"expected exactly 10 warned words, got {len(warned_words)}: {sorted(warned_words)}"

        print("[sweep] Verified 281-word Latin collision census (51 target-la LHS E0049 + 1 shared-en `schema` E0141, 9 read E0049, 10 read warnings across W0036/W0037/W0038).")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
