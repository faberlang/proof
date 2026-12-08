#!/usr/bin/env python3
"""Live-verify Paper 04 prose probes against `faber 1.33.0`:
- All 13 locales: round-trip `faber convert`, idempotency, byte-exact stdout, canonical `en` round-trip, HIR equivalence/delta
- All 13 locales: live runtime display tokens including tuple (`05_display_tokens.fab`)
- All 13 locales: decoupled `--diagnostics-locale` rendering for `E0438` preserving code-locale `int`
- Default diagnostics locale precedence (`check` standalone, `check -` stdin, `doc` compact mode)
- Sealing refusal & advisory codes (`E0355`, `E0411`, `E0438`, `E0450`, `E0470`, `E1834`, `E1362`, `E1819`, `E1739`, `W0001`, `W0002+E0528`, `W0003`)
- Mixed-locale package CLI `--locale en` override refusal
- Slot-dependent collision probes (types on assignment LHS, assignment-LHS `E0049`, 9 expression-head `E0049` words + `es` `no`, active `verum` `E0049`)
- Documented `1.33.0` limits (all 5 `E1180` packs, `+++ faber test` `E0510`, `fs.digest_file` `en->de`, deprecated `print` `E0049`, typed discard `E0044`)
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ALL_LOCALES = [
    "ar", "de", "en", "es", "fr", "hi", "la",
    "pt-BR", "ru", "th-TH", "vi", "zh-Hans", "zh-Hant",
]
GROUP_A = {"ar", "en", "hi", "la", "th-TH", "vi", "zh-Hans", "zh-Hant"}
GROUP_B = {"de", "es", "fr", "pt-BR", "ru"}

EXPECTED_DISPLAY = {
    "en": "true | false | none | tuple [1, 2]",
    "la": "verum | falsum | nihil | iuncta [1, 2]",
    "zh-Hans": "真 | 假 | 无 | 元组 [1, 2]",
    "zh-Hant": "真 | 假 | 無 | 元組 [1, 2]",
    "hi": "सत्य | असत्य | कुछनहीं | टपल [1, 2]",
    "ar": "صواب | خطأ | لاشيء | توبل [1, 2]",
    "th-TH": "จริง | เท็จ | ไม่มี | ทูเพิล [1, 2]",
    "vi": "đúng | sai | hư_không | bộ [1, 2]",
    "es": "verdadero | falso | nada | tupla [1, 2]",
    "pt-BR": "verdadeiro | falso | nenhum | tupla [1, 2]",
    "de": "wahr | falsch | nichts | tupel [1, 2]",
    "fr": "vrai | faux | rien | tuple [1, 2]",
    "ru": "истина | ложь | ничто | кортеж [1, 2]",
}


def run_cmd(cmd: list[str], stdin_text: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, input=stdin_text, capture_output=True, text=True)


def assert_contains(label: str, haystack: str, needle: str) -> None:
    if needle not in haystack:
        raise AssertionError(f"{label}: expected {needle!r} in output:\n{haystack}")


def normalize_hir(sexp: str) -> tuple[str, int, str]:
    """Strip spans, resolve positional interner indices, and extract (items_and_entry, type_count, sinking_line)."""
    m_int = re.search(r'\(\n    interner\n(.*?)\n  \)', sexp, re.S)
    assert m_int is not None, "could not locate interner block in HIR dump"
    syms = [line.strip() for line in m_int.group(1).splitlines() if line.strip()]

    m_tt = re.search(r'\(\n      types\n(.*?)\n    \)', sexp, re.S)
    if m_tt is None:
        m_tt = re.search(r'\(\n    type-table\n(.*?)\n  \)', sexp, re.S)
    assert m_tt is not None, "could not locate type-table block in HIR dump"
    type_lines = len([l for l in m_tt.group(1).splitlines() if l.strip()])

    m_mod = re.search(r'\(\n    module\n(.*?)\n    \(\n      trivia\n', sexp, re.S)
    assert m_mod is not None, "could not locate module items/entry block in HIR dump"
    body = re.sub(r'\(\s*span\s+\d+\s+\d+\s*\)', '(span _ _)', m_mod.group(1))
    body = re.sub(
        r'\(\s*sym\s+(\d+)\s*\)',
        lambda m: f'(sym {syms[int(m.group(1))]})' if int(m.group(1)) < len(syms) else m.group(0),
        body,
    )
    body = re.sub(r'\s+', ' ', body).strip()
    m_sink = re.search(r'\(sinking [^\n]+', sexp)
    sinking_line = m_sink.group(0).strip() if m_sink else ""
    return body, type_lines, sinking_line


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faber", type=Path, required=True)
    parser.add_argument("--paper-dir", type=Path, required=True)
    args = parser.parse_args()

    faber = str(args.faber)
    examples = args.paper_dir / "examples"
    tmp = Path(tempfile.mkdtemp(prefix="paper04-probes-"))
    try:
        # 1. 13-locale round-trip census & HIR equivalence/delta on 01_word_audit.fab
        ex1 = examples / "01_word_audit.fab"
        canon_en = run_cmd([faber, "convert", str(ex1), "--to", "en", "--stdout"])
        assert canon_en.returncode == 0, canon_en.stderr
        expected_audit_out = "ok:almanac/canamla n=3 w=6\nfallback: empty\n"

        hir_group_a: tuple[str, int, str] | None = None
        hir_group_b: tuple[str, int, str] | None = None

        for loc in ALL_LOCALES:
            conv = run_cmd([faber, "convert", str(ex1), "--to", loc, "--stdout"])
            assert conv.returncode == 0, f"convert -> {loc} failed: {conv.stderr}"
            out_file = tmp / f"audit_{loc}.fab"
            out_file.write_text(conv.stdout, encoding="utf-8")

            chk_plain = run_cmd([faber, "check", str(out_file)])
            assert chk_plain.returncode == 0, f"check {loc} failed: {chk_plain.stderr}"

            chk_deny = run_cmd([faber, "check", "--deny-warnings", str(out_file)])
            if loc in GROUP_A:
                assert chk_deny.returncode == 0, f"check --deny-warnings {loc} failed: {chk_deny.stderr}"
            else:
                assert chk_deny.returncode == 65, f"expected Group B W0027 on {loc}, got {chk_deny.returncode}"
                assert_contains(f"Group B {loc}", chk_deny.stdout + chk_deny.stderr, "W0027")

            run_res = run_cmd([faber, "run", str(out_file)])
            assert run_res.returncode == 0, f"run {loc} failed: {run_res.stderr}"
            assert run_res.stdout == expected_audit_out, f"stdout mismatch on {loc}: {run_res.stdout!r}"

            hir_res = run_cmd([faber, "debug", "hir", str(out_file)])
            assert hir_res.returncode == 0, f"debug hir {loc} failed: {hir_res.stderr}"
            norm = normalize_hir(hir_res.stdout)
            if loc in GROUP_A:
                if hir_group_a is None:
                    hir_group_a = norm
                else:
                    assert norm == hir_group_a, f"Group A HIR diverged on {loc}"
            else:
                if hir_group_b is None:
                    hir_group_b = norm
                else:
                    assert norm == hir_group_b, f"Group B HIR diverged on {loc}"

            idem = run_cmd([faber, "convert", str(out_file), "--to", loc, "--stdout"])
            assert idem.returncode == 0 and idem.stdout == conv.stdout, f"idempotency failed on {loc}"

            rt = run_cmd([faber, "convert", str(out_file), "--to", "en", "--stdout"])
            assert rt.returncode == 0 and rt.stdout == canon_en.stdout, f"round-trip -> en failed on {loc}"

        assert hir_group_a is not None and hir_group_b is not None
        assert hir_group_a[1] - hir_group_b[1] == 4, f"expected 4 fewer types in Group B, got {hir_group_a[1]} vs {hir_group_b[1]}"
        assert "(sinking #nil)" in hir_group_b[2], f"expected (sinking #nil) in Group B, got {hir_group_b[2]}"

        # 2. 13-locale live runtime display tokens (including tuple) on 05_display_tokens.fab
        ex5 = examples / "05_display_tokens.fab"
        for loc in ALL_LOCALES:
            conv5 = run_cmd([faber, "convert", str(ex5), "--to", loc, "--stdout"])
            assert conv5.returncode == 0, f"convert ex5 -> {loc}: {conv5.stderr}"
            f5 = tmp / f"disp_{loc}.fab"
            f5.write_text(conv5.stdout, encoding="utf-8")
            r5 = run_cmd([faber, "run", str(f5)])
            assert r5.returncode == 0, f"run ex5 {loc}: {r5.stderr}"
            assert r5.stdout.strip() == EXPECTED_DISPLAY[loc], f"display token mismatch {loc}: {r5.stdout!r}"

        # 3. Decoupled --diagnostics-locale across all 13 packs + default precedence probes
        diag_probe = tmp / "diag_e0438.fab"
        diag_probe.write_text('+++ toml\nlocale = "en"\n\n+++ faber\nmain {\n    let numerus x ← 1\n    let int ? ← x\n}\n', encoding="utf-8")
        for loc in ALL_LOCALES:
            res = run_cmd([faber, "check", "--diagnostics-locale", loc, str(diag_probe)])
            combined = res.stdout + res.stderr
            assert res.returncode == 65, f"diag {loc} rc={res.returncode}"
            assert_contains(f"diag {loc}", combined, "E0438")
            assert_contains(f"diag {loc} code token", combined, "`int`")
            assert "[locale pack missing row" not in combined, f"missing row marker in {loc}"

        zh_err = tmp / "zh_err.fab"
        zh_err.write_text('+++ toml\nlocale = "zh-Hans"\n\n+++ faber\n入口 {\n    设 numerus x ← 1\n}\n', encoding="utf-8")
        r_zh_chk = run_cmd([faber, "check", str(zh_err)])
        assert r_zh_chk.returncode == 65
        assert_contains("default check diag prose en", r_zh_chk.stdout + r_zh_chk.stderr, "is not declared on this reader surface")
        assert_contains("default check code token zh", r_zh_chk.stdout + r_zh_chk.stderr, "`整数`")

        r_zh_doc = run_cmd([faber, "doc", str(zh_err)])
        assert r_zh_doc.returncode == 65
        assert "message:" not in (r_zh_doc.stdout + r_zh_doc.stderr), "expected compact doc diagnostics without message:"

        # 4. Sealing refusal & advisory probes
        sealing_cases = [
            ("e0411_kw", '+++ toml\nlocale = "en"\n\n+++ faber\nfunctio f() → int { return 1 }\n', 65, "E0411"),
            ("e0355_ann_en", '+++ toml\nlocale = "en"\n\n+++ faber\n@ nucleum\nfn k() {}\n', 65, "E0355"),
            ("e0355_ann_la", '+++ toml\nlocale = "la"\n\n+++ faber\n@ kernel\nfunctio k() {}\n', 65, "E0355"),
            ("e1834_target", '+++ toml\nlocale = "en"\n\n+++ faber\n@ annotation { target = functio }\nclass A {}\n', 65, "E1834"),
            ("e0450_imp", '+++ toml\nlocale = "en"\n\n+++ faber\nimport { ex = "norma:console", name = "console" }\nmain {}\n', 65, "E0450"),
            ("e0470_fm", '+++ toml\nlocale = "xx-Fake"\n\n+++ faber\nmain {}\n', 78, "E0470"),
            ("e1362_via", '+++ toml\nlocale = "zh-Hans"\n\n+++ faber\n入口 {\n    设 f64 x ← 1.5\n    设 整数 n ← x ↦ 整数 经由 floor\n    设 整数 ? ← n\n}\n', 65, "E1362"),
            ("e1819_nan", '+++ toml\nlocale = "la"\n\n+++ faber\nincipit {\n    sit f64 ? ← nonnumerus\n}\n', 65, "E1819"),
            ("e1739_norma", '+++ toml\nlocale = "la"\n\n+++ faber\nimporta ex "norma:solum"\nincipit {}\n', 65, "E1739"),
            ("w0001_es", '+++ toml\nlocale = "es"\n\n+++ faber\ninicio {\n    sea entero funcion ← 1\n    sea entero ? ← funcion\n}\n', 0, "W0001"),
            ("w0003_script", '+++ toml\nlocale = "en"\n\n+++ faber\nmain {\n    let int v\u0430lue ← 1\n    let int ? ← v\u0430lue\n}\n', 0, "W0003"),
        ]
        for name, src, exp_rc, exp_code in sealing_cases:
            p = tmp / f"{name}.fab"
            p.write_text(src, encoding="utf-8")
            res = run_cmd([faber, "check", str(p)])
            assert res.returncode == exp_rc, f"{name}: expected rc={exp_rc}, got {res.returncode}\n{res.stdout}{res.stderr}"
            assert_contains(name, res.stdout + res.stderr, exp_code)

        r_w0002 = run_cmd([faber, "check", "-"], stdin_text="incipit {}\n")
        assert r_w0002.returncode == 65
        assert_contains("w0002", r_w0002.stdout + r_w0002.stderr, "W0002")
        assert_contains("w0002 e0528", r_w0002.stdout + r_w0002.stderr, "E0528")

        # 5. Polyglot package CLI --locale override refusal
        poly_override = run_cmd([faber, "check", "--locale", "en", str(examples / "polyglot_pkg")])
        assert poly_override.returncode == 65
        assert_contains("poly override", poly_override.stdout + poly_override.stderr, "E0355")

        # 6. Slot-dependent collision probes
        lhs_type = tmp / "lhs_numerus.fab"
        lhs_type.write_text('+++ toml\nlocale = "en"\n\n+++ faber\n@ public\nfn f() → int {\n    mut int numerus ← 7\n    numerus ← numerus + 1\n    return numerus\n}\nmain {}\n', encoding="utf-8")
        assert run_cmd([faber, "convert", str(lhs_type), "--to", "la", "--stdout"]).returncode == 0

        lhs_kw = tmp / "lhs_si.fab"
        lhs_kw.write_text('+++ toml\nlocale = "en"\n\n+++ faber\n@ public\nfn f() → int {\n    mut int si ← 7\n    si ← si + 1\n    return si\n}\nmain {}\n', encoding="utf-8")
        r_lhs = run_cmd([faber, "convert", str(lhs_kw), "--to", "la", "--stdout"])
        assert r_lhs.returncode == 65 and "E0049" in (r_lhs.stdout + r_lhs.stderr)

        t2_active = tmp / "t2_active.fab"
        t2_active.write_text('+++ toml\nlocale = "en"\n\n+++ faber\nmain {\n    let int verum ← 7\n    let bool b ← true\n    let int ? ← verum\n    let bool ? ← b\n}\n', encoding="utf-8")
        r_t2 = run_cmd([faber, "convert", str(t2_active), "--to", "la", "--stdout"])
        assert r_t2.returncode == 65 and "E0049" in (r_t2.stdout + r_t2.stderr)

        for expr_w in ("ad", "clausura", "ego", "exspecta", "filum", "finge", "iuncta", "non", "praefixum"):
            pf = tmp / f"expr_{expr_w}.fab"
            pf.write_text(f'+++ toml\nlocale = "en"\n\n+++ faber\n@ public\nfn f() → int {{\n    let int {expr_w} ← 7\n    return {expr_w} + 1\n}}\nmain {{}}\n', encoding="utf-8")
            rf = run_cmd([faber, "convert", str(pf), "--to", "la", "--stdout"])
            assert rf.returncode == 65 and "E0049" in (rf.stdout + rf.stderr), f"expr {expr_w} did not fail E0049"

        t3_es = tmp / "t3_es.fab"
        t3_es.write_text('+++ toml\nlocale = "en"\n\n+++ faber\n@ public\nfn f() → bool {\n    let bool no ← false\n    return no\n}\nmain {}\n', encoding="utf-8")
        r_t3 = run_cmd([faber, "convert", str(t3_es), "--to", "es", "--stdout"])
        assert r_t3.returncode == 65 and "E0049" in (r_t3.stdout + r_t3.stderr)

        # 7. All 5 Group B E1180 packs + documented conversion limits
        sink_en = tmp / "sink_en.fab"
        sink_en.write_text('+++ toml\nlocale = "en"\n\n+++ faber\nimport from "norma:console"\nmain {\n    console.write_line("hi")\n}\n', encoding="utf-8")
        for loc in sorted(GROUP_B):
            sc = run_cmd([faber, "convert", str(sink_en), "--to", loc, "--stdout"])
            assert sc.returncode == 0, f"convert sink probe -> {loc}: {sc.stderr}"
            sp = tmp / f"sink_{loc}.fab"
            sp.write_text(sc.stdout.replace('console.write_line("hi")', 'console.out ⇇ "hi\\n"'), encoding="utf-8")
            rs = run_cmd([faber, "check", str(sp)])
            assert rs.returncode == 65
            assert_contains(f"sink {loc} E1180", rs.stdout + rs.stderr, "E1180")

        p_print = tmp / "legacy_print.fab"
        p_print.write_text('+++ toml\nlocale = "en"\n\n+++ faber\nmain {\n    print "hi"\n}\n', encoding="utf-8")
        r_print = run_cmd([faber, "convert", str(p_print), "--to", "la", "--stdout"])
        assert r_print.returncode == 65 and "E0049" in (r_print.stdout + r_print.stderr)

        p_disc = tmp / "typed_discard.fab"
        p_disc.write_text('+++ toml\nlocale = "en"\n\n+++ faber\nmain {\n    let int foo ← 7\n    let int ? ← foo + 1\n}\n', encoding="utf-8")
        r_disc = run_cmd([faber, "convert", str(p_disc), "--to", "la", "--stdout"])
        assert r_disc.returncode == 65 and "E0044" in (r_disc.stdout + r_disc.stderr)

        p_fs = tmp / "fs_digest.fab"
        p_fs.write_text('+++ toml\nlocale = "en"\n\n+++ faber\nimport from "norma:fs"\n@ public\nfn digest(string p) → string {\n    return fs.digest_file(p) ⊥ ""\n}\nmain {}\n', encoding="utf-8")
        r_fs_conv = run_cmd([faber, "convert", str(p_fs), "--to", "de", "--stdout"])
        assert r_fs_conv.returncode == 0 and "fs.digest_file" in r_fs_conv.stdout
        p_fs_de = tmp / "fs_digest_de.fab"
        p_fs_de.write_text(r_fs_conv.stdout, encoding="utf-8")
        assert run_cmd([faber, "check", str(p_fs_de)]).returncode == 65

        # 8. E4 conversion preserves shebang/title/comments and leaves +++ faber test untranslated (E0510)
        ex4 = examples / "04_preserve_and_collide.fab"
        r_ex4 = run_cmd([faber, "convert", str(ex4), "--to", "la", "--stdout"])
        assert r_ex4.returncode == 0
        assert r_ex4.stdout.startswith("#!/usr/bin/env faber\n")
        assert 'title = "preservation-probe"' in r_ex4.stdout
        assert "redde redde" in r_ex4.stdout
        assert 'describe "collide"' in r_ex4.stdout
        ex4_la = tmp / "ex4_la.fab"
        ex4_la.write_text(r_ex4.stdout, encoding="utf-8")
        r_ex4_test = run_cmd([faber, "test", str(ex4_la)])
        assert r_ex4_test.returncode == 65
        assert_contains("ex4_la E0510", r_ex4_test.stdout + r_ex4_test.stderr, "E0510")

        print("[build] Verified all 13-locale round-trip, HIR delta, display-token, diagnostic, sealing, collision, and limit probes.")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
