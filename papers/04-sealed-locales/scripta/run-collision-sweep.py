#!/usr/bin/env python3
"""Reproducible 287-word Latin target-locale identifier collision sweep for Paper 04 (Table 9).

Candidate selection rule:
  All unique identifier-shaped surface spellings matching `^[A-Za-z_][A-Za-z0-9_]*$`
  across the Latin (`la`) reader pack's `[keywords]` and `[types]` tables in `faber 1.45.0`
  (287 distinct candidates).

Probe templates (`en` -> `la` via `faber convert --to la --stdout`, then `faber check`):
  1. Expression-read slot:
       @ public
       fn probe() → signed {
           let signed W ← 7
           return W + 1
       }
  2. Mutable assignment-target (LHS) slot:
       @ public
       fn probe() → signed {
           mut signed W ← 7
           W ← W + 1
           return W
       }

Usage:
  python3 papers/04-sealed-locales/scripta/run-collision-sweep.py --faber ~/.faber/bin/faber
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# Identifier-shaped surface values from the 1.45.0 Latin pack's keywords and types.
LATIN_CANDIDATES = ('ArithmeticaFault',
 'ConversioFault',
 'IndexFault',
 'MapFault',
 'NaN',
 'RangeFault',
 'ab',
 'ad',
 'adfirma',
 'air',
 'alias',
 'allowed',
 'annotatio',
 'ante',
 'aperi',
 'apud',
 'arena',
 'argmaxima',
 'argminima',
 'argumenta',
 'ascendens',
 'ascii',
 'atomic',
 'aut',
 'axis',
 'backward',
 'be',
 'bin',
 'binding',
 'bits',
 'bivalens',
 'bound_resource_binding',
 'brevis',
 'cape',
 'capta',
 'captura',
 'casu',
 'causal',
 'cede',
 'ceil',
 'census',
 'ceteri',
 'ceterum',
 'clampa',
 'clausura',
 'cli',
 'closing',
 'code',
 'columna',
 'commune',
 'complexus',
 'contract',
 'conversio',
 'copia',
 'cum',
 'cursor',
 'custodi',
 'de',
 'decimalis',
 'descendens',
 'descriptio',
 'discerne',
 'discretio',
 'donec',
 'dum',
 'ego',
 'elige',
 'ergo',
 'errata',
 'erratum',
 'erratur',
 'est',
 'et',
 'ex',
 'exactus',
 'exclusive',
 'exemplum',
 'exitus',
 'exspecta',
 'externa',
 'faber',
 'fac',
 'factum',
 'falsum',
 'fer',
 'field',
 'fiet',
 'filtrum',
 'filum',
 'finge',
 'fiunt',
 'fixum',
 'floor',
 'flumen',
 'forma',
 'fractus',
 'fragilis',
 'fragment',
 'fragment_output',
 'full',
 'functio',
 'futura',
 'futurum',
 'generis',
 'genus',
 'gregatim',
 'half',
 'half_even',
 'heap',
 'hex',
 'iace',
 'iacit',
 'idonea',
 'ignotum',
 'immutata',
 'imperia',
 'imperium',
 'implendum',
 'implet',
 'importa',
 'incipit',
 'inclusive',
 'inferior',
 'insere',
 'insignatus',
 'instans',
 'inter',
 'interceptum',
 'interleaved',
 'interna',
 'intervallum',
 'intra',
 'intutus',
 'involuta',
 'itera',
 'iuncta',
 'json',
 'lane',
 'laxus',
 'le',
 'lege',
 'lineam',
 'lista',
 'longum',
 'machina',
 'magnitudo',
 'mapa',
 'matrix',
 'maxima',
 'meta',
 'methodus',
 'metior',
 'meus',
 'minima',
 'mir',
 'modulus',
 'modulus_t',
 'mone',
 'mori',
 'nega',
 'nihil',
 'nomen',
 'non',
 'nondum',
 'nota',
 'note',
 'nucleum',
 'nulla',
 'numeratio',
 'numquam',
 'objectum',
 'obsoletum',
 'oct',
 'omitte',
 'omnia',
 'operandus',
 'optio',
 'optiones',
 'order',
 'ordering',
 'ordinata',
 'ordo',
 'pagina',
 'paginae',
 'param',
 'penes',
 'per',
 'perge',
 'permitte',
 'pipeline',
 'postpara',
 'postparabit',
 'praefixum',
 'praepara',
 'praeparabit',
 'prima',
 'privata',
 'pro',
 'proba',
 'probandum',
 'protecta',
 'publica',
 'punctum',
 'purus',
 'queue',
 'quidlibet',
 'quilibet',
 'radix',
 'ratio',
 'rationalis',
 'redde',
 'reducta',
 'reflexa',
 'regex',
 'regio',
 'reice',
 'repete',
 'replace',
 'requirit',
 'resource_binding',
 'responsum',
 'retired',
 'retro',
 'role',
 'route',
 'rumpe',
 'saturatus',
 'scan',
 'schema',
 'scribe',
 'scrinium',
 'scriptum',
 'secus',
 'series',
 'sermo',
 'shader_contract',
 'si',
 'signatus',
 'sin',
 'since',
 'sine',
 'singula',
 'sinking',
 'siste',
 'sit',
 'solum',
 'solum_in',
 'sparge',
 'sparsa',
 'spatium',
 'sponte',
 'stack',
 'summa',
 'superior',
 'tabula',
 'tabulae',
 'tacet',
 'tag',
 'target',
 'temporis',
 'tensor',
 'textus',
 'tier',
 'total',
 'trunc',
 'tuus',
 'typus',
 'ubi',
 'ubique',
 'usque',
 'ut',
 'vacua',
 'vacuum',
 'valor',
 'varia',
 'varying',
 'vector',
 'vel',
 'verba',
 'verbum',
 'versio',
 'verte',
 'vertex_layout',
 'verum',
 'via',
 'vide',
 'visibilitas')
HISTORICAL_ONLY = ("cursor_t", "littera", "numerus", "promissum")
EXPECTED_EXPR_FAIL = ["clausura", "exspecta", "filum", "finge", "iuncta", "praefixum"]
EXPECTED_LHS_FAIL = ["aut", "clausura", "et", "exspecta", "filum", "finge", "inter", "intra", "iuncta", "praefixum", "vel"]
EXPECTED_WARNINGS = {"W0038": ["NaN", "falsum", "nulla", "verum"]}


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
    parser.add_argument("--faber", type=Path, default=Path("faber"), help="Path to faber 1.45.0 binary")
    args = parser.parse_args()

    faber = str(args.faber)
    assert len(LATIN_CANDIDATES) == 287

    expr_fail: list[str] = []
    lhs_fail: list[str] = []
    lhs_source_fail: list[tuple[str, list[str]]] = []
    warn_buckets: dict[str, list[str]] = {}
    warned_words: set[str] = set()

    tmp = Path(tempfile.mkdtemp(prefix="paper04-collision-sweep-"))
    try:
        def probe_word(w: str) -> tuple[str, tuple[int, int | None, list[str]], tuple[int, int | None, list[str]]]:
            prefix = '+++ toml\nlocale = "en"\n\n+++ faber\n'
            expr = prefix + f'@ public\nfn probe() → signed {{\n    let signed {w} ← 7\n    return {w} + 1\n}}\nmain {{}}\n'
            lhs = prefix + f'@ public\nfn probe() → signed {{\n    mut signed {w} ← 7\n    {w} ← {w} + 1\n    return {w}\n}}\nmain {{}}\n'
            return w, run_probe(faber, tmp, f"expr_{w}", expr), run_probe(faber, tmp, f"lhs_{w}", lhs)

        with ThreadPoolExecutor(max_workers=16) as pool:
            for w, (conv_rc, chk_rc, codes), (lhs_rc, lhs_chk_rc, lhs_codes) in pool.map(probe_word, LATIN_CANDIDATES):
                if conv_rc != 0:
                    assert conv_rc == 65 and codes == ["E1921"], f"expr {w}: {conv_rc}, {codes}"
                    expr_fail.append(w)
                else:
                    assert chk_rc == 0, f"expr {w}: check failed with rc={chk_rc}, codes={codes}"
                    for code in codes:
                        if code.startswith("W"):
                            warn_buckets.setdefault(code, []).append(w)
                            warned_words.add(w)
                if lhs_rc != 0:
                    if lhs_rc == 65 and lhs_codes == ["E1921"]:
                        lhs_fail.append(w)
                    else:
                        lhs_source_fail.append((w, lhs_codes))
                else:
                    assert lhs_chk_rc == 0, f"lhs {w}: check failed with rc={lhs_chk_rc}, codes={lhs_codes}"
                    assert lhs_codes == (["W0038"] if w in EXPECTED_WARNINGS["W0038"] else []), f"lhs {w}: unexpected diagnostics {lhs_codes}"

        # Retain the four 1.33 sweep inputs no longer present in the 1.45 pack.
        with ThreadPoolExecutor(max_workers=4) as pool:
            for w, expr, lhs in pool.map(probe_word, HISTORICAL_ONLY):
                assert expr == (0, 0, []), f"historical expr {w}: {expr}"
                assert lhs == (0, 0, []), f"historical lhs {w}: {lhs}"

        print(f"Candidates swept: {len(LATIN_CANDIDATES)}")
        print(f"Expression-read E1921 ({len(expr_fail)}): {expr_fail}")
        print(f"Assignment-LHS E1921 ({len(lhs_fail)}): {lhs_fail}")
        print(f"Assignment-LHS source-en refusal ({len(lhs_source_fail)}): {lhs_source_fail}")
        print(f"Total unique warned words in read slot: {len(warned_words)}")
        for wk, ws in sorted(warn_buckets.items()):
            print(f"Read warning {wk} ({len(ws)}): {ws}")

        assert expr_fail == EXPECTED_EXPR_FAIL, f"expr_fail mismatch: {expr_fail}"
        assert lhs_fail == EXPECTED_LHS_FAIL, f"lhs_fail mismatch: {lhs_fail}"
        assert lhs_source_fail == [], f"unexpected source refusal: {lhs_source_fail}"
        assert warn_buckets == EXPECTED_WARNINGS, f"warn_buckets mismatch: {warn_buckets}"
        assert len(warned_words) == 4

        print("[sweep] Verified 287-word Latin collision census (6 expression and 11 assignment E1921 refusals; 4 W0038 warnings).")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
