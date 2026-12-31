"""Diagnostic, sealing, collision, and conversion probes."""
from __future__ import annotations

from pathlib import Path
import re
import subprocess

ALL_LOCALES = [
    "ar", "de", "en", "es", "fr", "he", "hi", "la",
    "pt-BR", "ru", "th-TH", "vi", "zh-Hans", "zh-Hant",
]
GROUP_B = {"de", "es", "fr", "pt-BR", "ru"}

EXPECTED_DIAG_E0438: dict[str, tuple[str, str]] = {
    "en": ("type `textus` is not declared on this reader surface", "use the type spelling declared by this reader locale: `string`"),
    "la": ("typus `textus` in hac superficie lectoris declaratus non est", "utere scriptura typi ab hac lingua lectoris declarata: `string`"),
    "zh-Hans": ("类型 `textus` 未在当前读取器语法面上声明", "请使用此读取器语言环境声明的类型拼写: `string`"),
    "zh-Hant": ("型別 `textus` 未宣告於此讀取器語法介面上", "請使用此讀取器語系所宣告的型別寫法: `string`"),
    "he": ("הטיפוס `textus` אינו מוצהר על משטח קורא זה", "השתמש באיות הטיפוס שהוצהר בלוקאל הקורא של קובץ זה: `string`"),
    "hi": ("प्रकार `textus` इस रीडर सतह पर घोषित नहीं है", "इस रीडर लोकेल द्वारा घोषित प्रकार वर्तनी का उपयोग करें: `string`"),
    "ar": ("النوع `textus` غير معلن على سطح القارئ هذا", "استخدم تهجئة النوع المعلنة في لغة القارئ لهذا الملف: `string`"),
    "th-TH": ("ชนิด `textus` ไม่ได้ประกาศไว้บนพื้นผิวตัวอ่านนี้", "ใช้การสะกดชนิดที่ประกาศไว้ใน locale ของตัวอ่านนี้: `string`"),
    "vi": ("kiểu `textus` không được khai báo trên bề mặt đọc này", "hãy dùng cách viết kiểu được khai báo bởi ngôn ngữ đọc này: `string`"),
    "es": ("el tipo `textus` no está declarado en esta superficie de lectura", "usa la escritura de tipo declarada por esta configuración regional de lectura: `string`"),
    "pt-BR": ("o tipo `textus` não está declarado nesta superfície de leitura", "use a grafia de tipo declarada por esta localidade de leitura: `string`"),
    "de": ("Der Typ `textus` ist auf dieser Reader-Oberfläche nicht deklariert", "Die von dieser Reader-Locale deklarierte Typschreibweise verwenden: `string`"),
    "fr": ("le type `textus` n'est pas déclaré pour cette surface de lecture", "utilisez la graphie de type déclarée par cette locale de lecture: `string`"),
    "ru": ("тип `textus` не объявлен в текущей раскладке читателя", "используйте написание типа, объявленное для локали читателя этого файла: `string`"),
}


def run_bytes(cmd: list[str], stdin_bytes: bytes | None = None) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(cmd, input=stdin_bytes, capture_output=True)


def run_text(cmd: list[str], stdin_text: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, input=stdin_text, capture_output=True, text=True)


def assert_contains(label: str, haystack: str, needle: str) -> None:
    if needle not in haystack:
        raise AssertionError(f"{label}: expected {needle!r} in output:\n{haystack}")



def run(faber: str, examples: Path, tmp: Path) -> None:
    # 3. Decoupled --diagnostics-locale across all 14 packs (exact localized message & help) + default precedence
    diag_probe = tmp / "diag_e0438.fab"
    diag_probe.write_text('+++ toml\nlocale = "en"\n\n+++ faber\nmain {\n    let textus x ← "a"\n    let string ? ← x\n}\n', encoding="utf-8")
    for loc in ALL_LOCALES:
        res = run_text([faber, "check", "--diagnostics-locale", loc, str(diag_probe)])
        combined = res.stdout + res.stderr
        assert res.returncode == 65, f"diag {loc} rc={res.returncode}"
        assert_contains(f"diag {loc}", combined, "E0438")
        assert "[locale pack missing row" not in combined, f"missing row marker in {loc}"
        exp_msg, exp_help = EXPECTED_DIAG_E0438[loc]
        m_msg = re.search(r"^message:\s*(.+)$", combined, re.M)
        m_help = re.search(r"^help:\s*(.+)$", combined, re.M)
        assert m_msg is not None and m_msg.group(1).strip() == exp_msg, f"diag {loc} message mismatch: {m_msg}"
        assert m_help is not None and m_help.group(1).strip() == exp_help, f"diag {loc} help mismatch: {m_help}"

    zh_err = tmp / "zh_err.fab"
    zh_err.write_text('+++ toml\nlocale = "zh-Hans"\n\n+++ faber\n入口 {\n    设 textus x ← "a"\n}\n', encoding="utf-8")
    r_zh_chk = run_text([faber, "check", str(zh_err)])
    assert r_zh_chk.returncode == 65
    assert_contains("default check diag prose en", r_zh_chk.stdout + r_zh_chk.stderr, "is not declared on this reader surface")
    assert_contains("default check code token zh", r_zh_chk.stdout + r_zh_chk.stderr, "`文本`")

    r_zh_doc = run_text([faber, "doc", str(zh_err)])
    assert r_zh_doc.returncode == 65
    assert_contains("default doc diag prose en", r_zh_doc.stdout + r_zh_doc.stderr, "is not declared on this reader surface")
    assert_contains("default doc code token zh", r_zh_doc.stdout + r_zh_doc.stderr, "`文本`")

    # 4. Sealing refusal & advisory probes (including separate zh-Hans probes using `设`)
    sealing_cases = [
        ("e0411_kw", '+++ toml\nlocale = "en"\n\n+++ faber\nfunctio f() → signed { return 1 }\n', 65, "E0411"),
        ("e0411_zh_kw", '+++ toml\nlocale = "zh-Hans"\n\n+++ faber\nfn f() → 有符号 { 返回 1 }\n', 65, "E0411"),
        ("e0438_zh_type", '+++ toml\nlocale = "zh-Hans"\n\n+++ faber\n入口 {\n    设 textus x ← "a"\n}\n', 65, "E0438"),
        ("e0438_la_type", '+++ toml\nlocale = "la"\n\n+++ faber\nincipit {\n    sit string x ← "a"\n}\n', 65, "E0438"),
        ("e0438_zh_signed", '+++ toml\nlocale = "zh-Hans"\n\n+++ faber\n入口 {\n    设 signed x ← 1\n}\n', 65, "E0438"),
        ("e0355_ann_en", '+++ toml\nlocale = "en"\n\n+++ faber\n@ nucleum\nfn k() {}\n', 65, "E0355"),
        ("e0355_ann_la", '+++ toml\nlocale = "la"\n\n+++ faber\n@ kernel\nfunctio k() {}\n', 65, "E0355"),
        ("e1834_target", '+++ toml\nlocale = "en"\n\n+++ faber\n@ annotation { target = functio }\nclass A {}\n', 65, "E1834"),
        ("e0450_imp", '+++ toml\nlocale = "en"\n\n+++ faber\nimport { ex = "faber:console", name = "console" }\nmain {}\n', 65, "E0450"),
        ("e0470_fm", '+++ toml\nlocale = "xx-Fake"\n\n+++ faber\nmain {}\n', 78, "E0470"),
        ("e1362_via", '+++ toml\nlocale = "zh-Hans"\n\n+++ faber\n入口 {\n    设 f64 x ← 1.5\n    设 有符号 n ← x ↦ 有符号 经由 floor\n    设 有符号 ? ← n\n}\n', 65, "E1362"),
        ("e1819_nan", '+++ toml\nlocale = "la"\n\n+++ faber\nincipit {\n    sit f64 ? ← nonnumerus\n}\n', 65, "E1819"),
        ("e1739_norma", '+++ toml\nlocale = "la"\n\n+++ faber\nimporta ex "norma:solum"\nincipit {}\n', 65, "E1739"),
        ("w0001_es", '+++ toml\nlocale = "es"\n\n+++ faber\ninicio {\n    sea signado funcion ← 1\n    sea signado ? ← funcion\n}\n', 0, "W0001"),
        ("w0003_script", '+++ toml\nlocale = "en"\n\n+++ faber\nmain {\n    let signed v\u0430lue ← 1\n    let signed ? ← v\u0430lue\n}\n', 0, "W0003"),
    ]
    for name, src, exp_rc, exp_code in sealing_cases:
        p = tmp / f"{name}.fab"
        p.write_text(src, encoding="utf-8")
        res = run_text([faber, "check", str(p)])
        assert res.returncode == exp_rc, f"{name}: expected rc={exp_rc}, got {res.returncode}\n{res.stdout}{res.stderr}"
        assert_contains(name, res.stdout + res.stderr, exp_code)

    r_w0002 = run_text([faber, "check", "-"], stdin_text="incipit {}\n")
    assert r_w0002.returncode == 65
    assert_contains("w0002", r_w0002.stdout + r_w0002.stderr, "W0002")
    assert_contains("w0002 e0528", r_w0002.stdout + r_w0002.stderr, "E0528")

    # 5. Polyglot package CLI --locale override refusal
    poly_override = run_text([faber, "check", "--locale", "en", str(examples / "polyglot_pkg")])
    assert poly_override.returncode == 65
    assert_contains("poly override", poly_override.stdout + poly_override.stderr, "E0355")

    # 6. Slot-dependent collision probes
    lhs_type = tmp / "lhs_numerus.fab"
    lhs_type.write_text('+++ toml\nlocale = "en"\n\n+++ faber\n@ public\nfn f() → signed {\n    mut signed numerus ← 7\n    numerus ← numerus + 1\n    return numerus\n}\nmain {}\n', encoding="utf-8")
    assert run_text([faber, "convert", str(lhs_type), "--to", "la", "--stdout"]).returncode == 0

    lhs_kw = tmp / "lhs_si.fab"
    lhs_kw.write_text('+++ toml\nlocale = "en"\n\n+++ faber\n@ public\nfn f() → signed {\n    mut signed si ← 7\n    si ← si + 1\n    return si\n}\nmain {}\n', encoding="utf-8")
    r_lhs = run_text([faber, "convert", str(lhs_kw), "--to", "la", "--stdout"])
    assert r_lhs.returncode == 0, r_lhs.stderr
    lhs_la = tmp / "lhs_si_la.fab"
    lhs_la.write_text(r_lhs.stdout, encoding="utf-8")
    assert run_text([faber, "check", str(lhs_la)]).returncode == 0

    t2_active = tmp / "t2_active.fab"
    t2_active.write_text('+++ toml\nlocale = "en"\n\n+++ faber\nmain {\n    let signed verum ← 7\n    let bool b ← true\n    let signed ? ← verum\n    let bool ? ← b\n}\n', encoding="utf-8")
    r_t2 = run_text([faber, "convert", str(t2_active), "--to", "la", "--stdout"])
    assert r_t2.returncode == 65 and "E1921" in (r_t2.stdout + r_t2.stderr)

    for expr_w in ("ad", "clausura", "ego", "exspecta", "filum", "finge", "iuncta", "non", "praefixum"):
        pf = tmp / f"expr_{expr_w}.fab"
        pf.write_text(f'+++ toml\nlocale = "en"\n\n+++ faber\n@ public\nfn f() → signed {{\n    let signed {expr_w} ← 7\n    return {expr_w} + 1\n}}\nmain {{}}\n', encoding="utf-8")
        rf = run_text([faber, "convert", str(pf), "--to", "la", "--stdout"])
        if expr_w in {"ad", "ego", "non"}:
            assert rf.returncode == 0, f"expr {expr_w}: {rf.stderr}"
            converted = tmp / f"expr_{expr_w}_la.fab"
            converted.write_text(rf.stdout, encoding="utf-8")
            assert run_text([faber, "check", str(converted)]).returncode == 0, expr_w
        else:
            assert rf.returncode == 65 and "E1921" in (rf.stdout + rf.stderr), f"expr {expr_w}: {rf.stdout}{rf.stderr}"

    t3_es = tmp / "t3_es.fab"
    t3_es.write_text('+++ toml\nlocale = "en"\n\n+++ faber\n@ public\nfn f() → bool {\n    let bool no ← false\n    return no\n}\nmain {}\n', encoding="utf-8")
    r_t3 = run_text([faber, "convert", str(t3_es), "--to", "es", "--stdout"])
    assert r_t3.returncode == 0, r_t3.stderr
    t3_es_out = tmp / "t3_es_out.fab"
    t3_es_out.write_text(r_t3.stdout, encoding="utf-8")
    assert run_text([faber, "check", str(t3_es_out)]).returncode == 0

    # 7. Repeat Group B sink and conversion-limit probes
    sink_en = tmp / "sink_en.fab"
    sink_en.write_text('+++ toml\nlocale = "en"\n\n+++ faber\nimport from "faber:console"\nmain {\n    console.write_line("hi")\n}\n', encoding="utf-8")
    for loc in sorted(GROUP_B):
        sc = run_bytes([faber, "convert", str(sink_en), "--to", loc, "--stdout"])
        assert sc.returncode == 0, f"convert sink probe -> {loc}: {sc.stderr.decode('utf-8', errors='replace')}"
        sp = tmp / f"sink_{loc}.fab"
        sp.write_bytes(sc.stdout.replace(b'console.write_line("hi")', 'console.out ⇇ "hi\\n"'.encode("utf-8")))
        rs = run_text([faber, "check", str(sp)])
        assert rs.returncode == 0, f"sink {loc}: {rs.stdout}{rs.stderr}"
        sink_run = run_bytes([faber, "run", str(sp)])
        assert sink_run.returncode == 0 and sink_run.stdout == b"hi\n", f"sink {loc}: {sink_run.stdout!r} {sink_run.stderr!r}"

    p_print = tmp / "legacy_print.fab"
    p_print.write_text('+++ toml\nlocale = "en"\n\n+++ faber\nmain {\n    print "hi"\n}\n', encoding="utf-8")
    r_print = run_text([faber, "convert", str(p_print), "--to", "la", "--stdout"])
    assert r_print.returncode == 65 and "E0049" in (r_print.stdout + r_print.stderr)

    p_disc = tmp / "typed_discard.fab"
    p_disc.write_text('+++ toml\nlocale = "en"\n\n+++ faber\nmain {\n    let signed foo ← 7\n    let signed ? ← foo + 1\n}\n', encoding="utf-8")
    r_disc = run_text([faber, "convert", str(p_disc), "--to", "la", "--stdout"])
    assert r_disc.returncode == 0, r_disc.stderr
    disc_la = tmp / "typed_discard_la.fab"
    disc_la.write_text(r_disc.stdout, encoding="utf-8")
    assert run_text([faber, "check", str(disc_la)]).returncode == 0

    p_fs = tmp / "fs_digest.fab"
    p_fs.write_text('+++ toml\nlocale = "en"\n\n+++ faber\nimport from "faber:fs"\n@ public\nfn digest(string p) → string {\n    return fs.digest_file(p) ⊥ ""\n}\nmain {}\n', encoding="utf-8")
    r_fs_conv = run_text([faber, "convert", str(p_fs), "--to", "de", "--stdout"])
    assert r_fs_conv.returncode == 0 and "fs.dateiprüfsumme" in r_fs_conv.stdout
    p_fs_de = tmp / "fs_digest_de.fab"
    p_fs_de.write_text(r_fs_conv.stdout, encoding="utf-8")
    assert run_text([faber, "check", str(p_fs_de)]).returncode == 0

    # 8. E4 conversion preserves shebang/title/comments and translates the test section
    ex4 = examples / "04_preserve_and_collide.fab"
    r_ex4 = run_bytes([faber, "convert", str(ex4), "--to", "la", "--stdout"])
    assert r_ex4.returncode == 0
    ex4_text = r_ex4.stdout.decode("utf-8")
    assert ex4_text.startswith("#!/usr/bin/env faber\n")
    assert 'title = "preservation-probe"' in ex4_text
    assert "redde redde" in ex4_text
    assert 'probandum "collide"' in ex4_text
    assert 'proba "sums keyword-named params"' in ex4_text
    assert "adfirma collide(1, 2, 3) ≡ 6" in ex4_text
    ex4_la = tmp / "ex4_la.fab"
    ex4_la.write_bytes(r_ex4.stdout)
    r_ex4_test = run_text([faber, "test", str(ex4_la)])
    assert r_ex4_test.returncode == 0, r_ex4_test.stdout + r_ex4_test.stderr
    assert_contains("ex4_la test", r_ex4_test.stdout + r_ex4_test.stderr, "1 passed; 0 failed")
