#!/usr/bin/env python3
"""Live-verify Paper 04 prose probes against `faber 1.33.0`:
- All 13 locales (raw bytes): round-trip `faber convert`, idempotency, byte-exact stdout, canonical `en` round-trip
- All 13 locales: exact normalized HIR type-table and module-body equivalence (0 diffs within Group A and Group B, exact 4 omitted types and 17/-3 + 4/-4 remapped type-ID equivalence across Group A vs. Group B, plus `(sinking #nil)`)
- All 13 locales: live runtime display tokens including tuple (`05_display_tokens.fab`)
- All 13 locales: decoupled `--diagnostics-locale` verbatim localized `message:` and `help:` text (with `` `int` `` pinned inside `help:`)
- Default diagnostics locale precedence (`check` standalone, `check -` stdin, `doc` compact mode)
- Sealing refusal & advisory codes (`E0355`, `E0411`, `E0438` in `en` and `zh-Hans`, `E0528` in `la` and `zh-Hans`, `E0450`, `E0470`, `E1834`, `E1362`, `E1819`, `E1739`, `W0001`, `W0002+E0528`, `W0003`)
- Mixed-locale package CLI `--locale en` override refusal
- Slot-dependent collision probes (built-in types on assignment LHS, assignment-LHS `E0049`, 9 expression-head `E0049` words + `es` `no`, active `verum` `E0049`)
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
    "en": b"true | false | none | tuple [1, 2]\n",
    "la": b"verum | falsum | nihil | iuncta [1, 2]\n",
    "zh-Hans": "真 | 假 | 无 | 元组 [1, 2]\n".encode("utf-8"),
    "zh-Hant": "真 | 假 | 無 | 元組 [1, 2]\n".encode("utf-8"),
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

EXPECTED_DIAG_E0438: dict[str, tuple[str, str]] = {
    "en": ("type `numerus` is not declared on this reader surface", "use the type spelling declared by this reader locale: `int`"),
    "la": ("typus `numerus` in hac superficie lectoris declaratus non est", "utere scriptura typi ab hac lingua lectoris declarata: `int`"),
    "zh-Hans": ("类型 `numerus` 未在当前读取器语法面上声明", "请使用此读取器语言环境声明的类型拼写: `int`"),
    "zh-Hant": ("型別 `numerus` 未宣告於此讀取器語法介面上", "請使用此讀取器語系所宣告的型別寫法: `int`"),
    "hi": ("प्रकार `numerus` इस रीडर सतह पर घोषित नहीं है", "इस रीडर लोकेल द्वारा घोषित प्रकार वर्तनी का उपयोग करें: `int`"),
    "ar": ("النوع `numerus` غير معلن على سطح القارئ هذا", "استخدم تهجئة النوع المعلنة في لغة القارئ لهذا الملف: `int`"),
    "th-TH": ("ชนิด `numerus` ไม่ได้ประกาศไว้บนพื้นผิวตัวอ่านนี้", "ใช้การสะกดชนิดที่ประกาศไว้ใน locale ของตัวอ่านนี้: `int`"),
    "vi": ("kiểu `numerus` không được khai báo trên bề mặt đọc này", "hãy dùng cách viết kiểu được khai báo bởi ngôn ngữ đọc này: `int`"),
    "es": ("el tipo `numerus` no está declarado en esta superficie de lectura", "usa la escritura de tipo declarada por esta configuración regional de lectura: `int`"),
    "pt-BR": ("o tipo `numerus` não está declarado nesta superfície de leitura", "use a grafia de tipo declarada por esta localidade de leitura: `int`"),
    "de": ("Der Typ `numerus` ist auf dieser Reader-Oberfläche nicht deklariert", "Die von dieser Reader-Locale deklarierte Typschreibweise verwenden: `int`"),
    "fr": ("le type `numerus` n'est pas déclaré pour cette surface de lecture", "utilisez la graphie de type déclarée par cette locale de lecture: `int`"),
    "ru": ("тип `numerus` не объявлен в текущей раскладке читателя", "используйте написание типа, объявленное для локали читателя этого файла: `int`"),
}


def run_bytes(cmd: list[str], stdin_bytes: bytes | None = None) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(cmd, input=stdin_bytes, capture_output=True)


def run_text(cmd: list[str], stdin_text: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, input=stdin_text, capture_output=True, text=True)


def assert_contains(label: str, haystack: str, needle: str) -> None:
    if needle not in haystack:
        raise AssertionError(f"{label}: expected {needle!r} in output:\n{haystack}")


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


TYPE_ID_SLOTS = {("expression", 3), ("local", 3), ("parameter", 3)}
EXPECTED_OMITTED_TYPES = [
    (35, ["struct", ["def", "user", "21"]]),
    (36, ["interface", ["def", "user", "22"]]),
    (37, ["applied", "36", ["type", "0"]]),
    (43, ["param", '"T"']),
]


def verify_cross_group_hir(
    group_a: tuple[list, list, list, str],
    group_b: tuple[list, list, list, str],
) -> None:
    """Verify exact ordered type-table subsequence, exact type-ID remapping in type-ID slots only, and 0 structural diffs."""
    items_a, block_a, types_a, sink_a = group_a
    items_b, block_b, types_b, sink_b = group_b

    assert "(sinking (def user 22))" in sink_a, f"unexpected Group A sinking slot: {sink_a}"
    assert "(sinking #nil)" in sink_b, f"unexpected Group B sinking slot: {sink_b}"

    # 1. Verify exact ordered type-table alignment after removing the 4 known omitted entries.
    omitted_indices = {idx for idx, _ in EXPECTED_OMITTED_TYPES}
    for idx, expected_entry in EXPECTED_OMITTED_TYPES:
        assert types_a[idx] == expected_entry, f"types_a[{idx}]={types_a[idx]!r}, expected {expected_entry!r}"
    filtered_types_a = [entry for idx, entry in enumerate(types_a) if idx not in omitted_indices]
    assert filtered_types_a == types_b, "ordered type-table mismatch after removing the 4 known omitted entries"

    # Build exact old_type_id -> new_type_id map from the ordered retained indices.
    type_id_map: dict[int, int] = {}
    new_idx = 0
    for old_idx in range(len(types_a)):
        if old_idx not in omitted_indices:
            type_id_map[old_idx] = new_idx
            new_idx += 1
    assert new_idx == len(types_b)

    # 2. Walk normalized (items ...) and (block ...) S-expressions in lockstep;
    #    permit diffs ONLY in exact HIR type-ID slots matching type_id_map[old_id] == new_id.
    shift_counts: dict[int, int] = {}

    def walk(a: list | str, b: list | str, parent_tag: str = "", pos: int = 0) -> None:
        if isinstance(a, list) and isinstance(b, list):
            assert len(a) == len(b), f"S-expr length mismatch under {parent_tag}: {len(a)} vs {len(b)}"
            tag = a[0] if a and isinstance(a[0], str) else parent_tag
            for idx, (ca, cb) in enumerate(zip(a, b)):
                walk(ca, cb, tag, idx)
        elif isinstance(a, str) and isinstance(b, str):
            if (parent_tag, pos) in TYPE_ID_SLOTS:
                if a.isdigit() and b.isdigit():
                    old_id, new_id = int(a), int(b)
                    assert type_id_map.get(old_id) == new_id, (
                        f"type-ID remap mismatch at ({parent_tag}, {pos}): {old_id} -> {new_id}, expected {type_id_map.get(old_id)}"
                    )
                    delta = new_id - old_id
                    if delta != 0:
                        shift_counts[delta] = shift_counts.get(delta, 0) + 1
                    return
                assert a == b, f"non-numeric type-ID slot diff at ({parent_tag}, {pos}): {a!r} vs {b!r}"
                return
            assert a == b, (
                f"unexpected diff outside type-ID slots at ({parent_tag}, {pos}): {a!r} vs {b!r}"
            )
        else:
            raise AssertionError(f"S-expr node kind mismatch under ({parent_tag}, {pos}): {a!r} vs {b!r}")

    walk(items_a, items_b)
    walk(block_a, block_b)
    assert shift_counts == {-3: 17, -4: 4}, f"expected {{-3: 17, -4: 4}} type-ID shifts, got {shift_counts}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faber", type=Path, required=True)
    parser.add_argument("--paper-dir", type=Path, required=True)
    args = parser.parse_args()

    faber = str(args.faber)
    examples = args.paper_dir / "examples"
    tmp = Path(tempfile.mkdtemp(prefix="paper04-probes-"))
    try:
        # 1. 13-locale round-trip census (raw bytes) & exact HIR equivalence/delta on 01_word_audit.fab
        ex1 = examples / "01_word_audit.fab"
        canon_en = run_bytes([faber, "convert", str(ex1), "--to", "en", "--stdout"])
        assert canon_en.returncode == 0, canon_en.stderr.decode("utf-8", errors="replace")
        expected_audit_out = b"ok:almanac/canamla n=3 w=6\nfallback: empty\n"

        hir_group_a: tuple[list, list, list, str] | None = None
        hir_group_b: tuple[list, list, list, str] | None = None

        for loc in ALL_LOCALES:
            conv = run_bytes([faber, "convert", str(ex1), "--to", loc, "--stdout"])
            assert conv.returncode == 0, f"convert -> {loc} failed: {conv.stderr.decode('utf-8', errors='replace')}"
            out_file = tmp / f"audit_{loc}.fab"
            out_file.write_bytes(conv.stdout)

            chk_plain = run_text([faber, "check", str(out_file)])
            assert chk_plain.returncode == 0, f"check {loc} failed: {chk_plain.stderr}"

            chk_deny = run_text([faber, "check", "--deny-warnings", str(out_file)])
            if loc in GROUP_A:
                assert chk_deny.returncode == 0, f"check --deny-warnings {loc} failed: {chk_deny.stderr}"
            else:
                assert chk_deny.returncode == 65, f"expected Group B W0027 on {loc}, got {chk_deny.returncode}"
                assert_contains(f"Group B {loc}", chk_deny.stdout + chk_deny.stderr, "W0027")

            run_res = run_bytes([faber, "run", str(out_file)])
            assert run_res.returncode == 0, f"run {loc} failed: {run_res.stderr.decode('utf-8', errors='replace')}"
            assert run_res.stdout == expected_audit_out, f"raw-byte stdout mismatch on {loc}: {run_res.stdout!r}"

            hir_res = run_text([faber, "debug", "hir", str(out_file)])
            assert hir_res.returncode == 0, f"debug hir {loc} failed: {hir_res.stderr}"
            norm = normalize_hir(hir_res.stdout)
            if loc in GROUP_A:
                if hir_group_a is None:
                    hir_group_a = norm
                else:
                    assert norm == hir_group_a, f"Group A HIR (module + type-table) diverged on {loc}"
            else:
                if hir_group_b is None:
                    hir_group_b = norm
                else:
                    assert norm == hir_group_b, f"Group B HIR (module + type-table) diverged on {loc}"

            idem = run_bytes([faber, "convert", str(out_file), "--to", loc, "--stdout"])
            assert idem.returncode == 0 and idem.stdout == conv.stdout, f"raw-byte idempotency failed on {loc}"

            rt = run_bytes([faber, "convert", str(out_file), "--to", "en", "--stdout"])
            assert rt.returncode == 0 and rt.stdout == canon_en.stdout, f"raw-byte round-trip -> en failed on {loc}"

        assert hir_group_a is not None and hir_group_b is not None
        verify_cross_group_hir(hir_group_a, hir_group_b)

        # 2. 13-locale live runtime display tokens (raw bytes, including tuple) on 05_display_tokens.fab
        ex5 = examples / "05_display_tokens.fab"
        for loc in ALL_LOCALES:
            conv5 = run_bytes([faber, "convert", str(ex5), "--to", loc, "--stdout"])
            assert conv5.returncode == 0, f"convert ex5 -> {loc}: {conv5.stderr.decode('utf-8', errors='replace')}"
            f5 = tmp / f"disp_{loc}.fab"
            f5.write_bytes(conv5.stdout)
            r5 = run_bytes([faber, "run", str(f5)])
            assert r5.returncode == 0, f"run ex5 {loc}: {r5.stderr.decode('utf-8', errors='replace')}"
            assert r5.stdout == EXPECTED_DISPLAY[loc], f"raw-byte display token mismatch {loc}: {r5.stdout!r}"

        # 3. Decoupled --diagnostics-locale across all 13 packs (exact localized message & help) + default precedence
        diag_probe = tmp / "diag_e0438.fab"
        diag_probe.write_text('+++ toml\nlocale = "en"\n\n+++ faber\nmain {\n    let numerus x ← 1\n    let int ? ← x\n}\n', encoding="utf-8")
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
        zh_err.write_text('+++ toml\nlocale = "zh-Hans"\n\n+++ faber\n入口 {\n    设 numerus x ← 1\n}\n', encoding="utf-8")
        r_zh_chk = run_text([faber, "check", str(zh_err)])
        assert r_zh_chk.returncode == 65
        assert_contains("default check diag prose en", r_zh_chk.stdout + r_zh_chk.stderr, "is not declared on this reader surface")
        assert_contains("default check code token zh", r_zh_chk.stdout + r_zh_chk.stderr, "`整数`")

        r_zh_doc = run_text([faber, "doc", str(zh_err)])
        assert r_zh_doc.returncode == 65
        assert "message:" not in (r_zh_doc.stdout + r_zh_doc.stderr), "expected compact doc diagnostics without message:"

        # 4. Sealing refusal & advisory probes (including separate zh-Hans probes using `设`)
        sealing_cases = [
            ("e0411_kw", '+++ toml\nlocale = "en"\n\n+++ faber\nfunctio f() → int { return 1 }\n', 65, "E0411"),
            ("e0397_zh_kw", '+++ toml\nlocale = "zh-Hans"\n\n+++ faber\nfn f() → 整数 { 返回 1 }\n', 65, "E0397"),
            ("e0438_zh_type", '+++ toml\nlocale = "zh-Hans"\n\n+++ faber\n入口 {\n    设 numerus x ← 1\n}\n', 65, "E0438"),
            ("e0528_la_type", '+++ toml\nlocale = "la"\n\n+++ faber\nincipit {\n    sit string x ← "a"\n}\n', 65, "E0528"),
            ("e0528_zh_type", '+++ toml\nlocale = "zh-Hans"\n\n+++ faber\n入口 {\n    设 int x ← 1\n}\n', 65, "E0528"),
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
        lhs_type.write_text('+++ toml\nlocale = "en"\n\n+++ faber\n@ public\nfn f() → int {\n    mut int numerus ← 7\n    numerus ← numerus + 1\n    return numerus\n}\nmain {}\n', encoding="utf-8")
        assert run_text([faber, "convert", str(lhs_type), "--to", "la", "--stdout"]).returncode == 0

        lhs_kw = tmp / "lhs_si.fab"
        lhs_kw.write_text('+++ toml\nlocale = "en"\n\n+++ faber\n@ public\nfn f() → int {\n    mut int si ← 7\n    si ← si + 1\n    return si\n}\nmain {}\n', encoding="utf-8")
        r_lhs = run_text([faber, "convert", str(lhs_kw), "--to", "la", "--stdout"])
        assert r_lhs.returncode == 65 and "E0049" in (r_lhs.stdout + r_lhs.stderr)

        t2_active = tmp / "t2_active.fab"
        t2_active.write_text('+++ toml\nlocale = "en"\n\n+++ faber\nmain {\n    let int verum ← 7\n    let bool b ← true\n    let int ? ← verum\n    let bool ? ← b\n}\n', encoding="utf-8")
        r_t2 = run_text([faber, "convert", str(t2_active), "--to", "la", "--stdout"])
        assert r_t2.returncode == 65 and "E0049" in (r_t2.stdout + r_t2.stderr)

        for expr_w in ("ad", "clausura", "ego", "exspecta", "filum", "finge", "iuncta", "non", "praefixum"):
            pf = tmp / f"expr_{expr_w}.fab"
            pf.write_text(f'+++ toml\nlocale = "en"\n\n+++ faber\n@ public\nfn f() → int {{\n    let int {expr_w} ← 7\n    return {expr_w} + 1\n}}\nmain {{}}\n', encoding="utf-8")
            rf = run_text([faber, "convert", str(pf), "--to", "la", "--stdout"])
            assert rf.returncode == 65 and "E0049" in (rf.stdout + rf.stderr), f"expr {expr_w} did not fail E0049"

        t3_es = tmp / "t3_es.fab"
        t3_es.write_text('+++ toml\nlocale = "en"\n\n+++ faber\n@ public\nfn f() → bool {\n    let bool no ← false\n    return no\n}\nmain {}\n', encoding="utf-8")
        r_t3 = run_text([faber, "convert", str(t3_es), "--to", "es", "--stdout"])
        assert r_t3.returncode == 65 and "E0049" in (r_t3.stdout + r_t3.stderr)

        # 7. All 5 Group B E1180 packs + documented conversion limits
        sink_en = tmp / "sink_en.fab"
        sink_en.write_text('+++ toml\nlocale = "en"\n\n+++ faber\nimport from "norma:console"\nmain {\n    console.write_line("hi")\n}\n', encoding="utf-8")
        for loc in sorted(GROUP_B):
            sc = run_bytes([faber, "convert", str(sink_en), "--to", loc, "--stdout"])
            assert sc.returncode == 0, f"convert sink probe -> {loc}: {sc.stderr.decode('utf-8', errors='replace')}"
            sp = tmp / f"sink_{loc}.fab"
            sp.write_bytes(sc.stdout.replace(b'console.write_line("hi")', 'console.out ⇇ "hi\\n"'.encode("utf-8")))
            rs = run_text([faber, "check", str(sp)])
            assert rs.returncode == 65
            assert_contains(f"sink {loc} E1180", rs.stdout + rs.stderr, "E1180")

        p_print = tmp / "legacy_print.fab"
        p_print.write_text('+++ toml\nlocale = "en"\n\n+++ faber\nmain {\n    print "hi"\n}\n', encoding="utf-8")
        r_print = run_text([faber, "convert", str(p_print), "--to", "la", "--stdout"])
        assert r_print.returncode == 65 and "E0049" in (r_print.stdout + r_print.stderr)

        p_disc = tmp / "typed_discard.fab"
        p_disc.write_text('+++ toml\nlocale = "en"\n\n+++ faber\nmain {\n    let int foo ← 7\n    let int ? ← foo + 1\n}\n', encoding="utf-8")
        r_disc = run_text([faber, "convert", str(p_disc), "--to", "la", "--stdout"])
        assert r_disc.returncode == 65 and "E0044" in (r_disc.stdout + r_disc.stderr)

        p_fs = tmp / "fs_digest.fab"
        p_fs.write_text('+++ toml\nlocale = "en"\n\n+++ faber\nimport from "norma:fs"\n@ public\nfn digest(string p) → string {\n    return fs.digest_file(p) ⊥ ""\n}\nmain {}\n', encoding="utf-8")
        r_fs_conv = run_text([faber, "convert", str(p_fs), "--to", "de", "--stdout"])
        assert r_fs_conv.returncode == 0 and "fs.digest_file" in r_fs_conv.stdout
        p_fs_de = tmp / "fs_digest_de.fab"
        p_fs_de.write_text(r_fs_conv.stdout, encoding="utf-8")
        assert run_text([faber, "check", str(p_fs_de)]).returncode == 65

        # 8. E4 conversion preserves shebang/title/comments and leaves +++ faber test untranslated (E0510)
        ex4 = examples / "04_preserve_and_collide.fab"
        r_ex4 = run_bytes([faber, "convert", str(ex4), "--to", "la", "--stdout"])
        assert r_ex4.returncode == 0
        ex4_text = r_ex4.stdout.decode("utf-8")
        assert ex4_text.startswith("#!/usr/bin/env faber\n")
        assert 'title = "preservation-probe"' in ex4_text
        assert "redde redde" in ex4_text
        assert 'describe "collide"' in ex4_text
        ex4_la = tmp / "ex4_la.fab"
        ex4_la.write_bytes(r_ex4.stdout)
        r_ex4_test = run_text([faber, "test", str(ex4_la)])
        assert r_ex4_test.returncode == 65
        assert_contains("ex4_la E0510", r_ex4_test.stdout + r_ex4_test.stderr, "E0510")

        print("[build] Verified all 13-locale raw-byte round-trip, exact HIR equivalence/delta, display-token, localized diagnostic, sealing, collision, and limit probes.")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
