#!/usr/bin/env python3
"""Verify Paper 11's published CLI snippets (Listings 1 and 2 parsed directly from
`sections/02_architecture.tex`), 10 runtime corner probes, and 11 fail-closed
compile-time reject probes against live `faber 1.33.0`.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def run_faber(faber: Path, args: list[str], stdin: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(faber), *args],
        input=stdin,
        capture_output=True,
        text=True,
    )


def extract_snippets(tex_path: Path) -> list[list[str]]:
    text = tex_path.read_text(encoding="utf-8")
    blocks = re.findall(r"\\begin\{Snippet\}\n(.*?)\n\\end\{Snippet\}", text, flags=re.DOTALL)
    return [blk.splitlines() for blk in blocks]


def check_and_run_probe(faber: Path, name: str, src: str, expected_stdout: str) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".fab", encoding="utf-8", delete=False) as tf:
        tf.write(src)
        path = Path(tf.name)
    try:
        chk = run_faber(faber, ["check", "--deny-warnings", str(path)])
        assert chk.returncode == 0, f"runtime probe {name} failed check:\n{chk.stderr}"
        run = run_faber(faber, ["run", str(path)])
        assert run.returncode == 0, f"runtime probe {name} failed run:\n{run.stderr}"
        assert run.stdout == expected_stdout, (
            f"runtime probe {name} stdout mismatch:\nexpected:\n{expected_stdout!r}\nactual:\n{run.stdout!r}"
        )
    finally:
        path.unlink(missing_ok=True)


def check_reject_probe(faber: Path, name: str, src: str, expected_code: str) -> None:
    res = run_faber(faber, ["check", "--deny-warnings", "-"], stdin=src)
    assert res.returncode == 65, f"reject probe {name} expected exit 65, got {res.returncode}:\n{res.stderr}"
    assert f"error[{expected_code}]" in res.stderr, (
        f"reject probe {name} expected {expected_code} in stderr, got:\n{res.stderr}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faber", type=Path, required=True)
    args = parser.parse_args()
    faber = args.faber

    paper_dir = Path(__file__).resolve().parent.parent
    arch_tex = paper_dir / "sections" / "02_architecture.tex"
    snippets = extract_snippets(arch_tex)
    assert len(snippets) == 2, f"expected 2 Snippet blocks in {arch_tex}, found {len(snippets)}"

    # 1. Compare FULL published Listing 1 (lst:help-banner) verbatim against live `faber --help` lines 1-19
    help_res = run_faber(faber, ["--help"])
    assert help_res.returncode == 0, "faber --help failed"
    live_help_lines = help_res.stdout.splitlines()
    assert len(live_help_lines) == 245, f"expected 245 --help lines, got {len(live_help_lines)}"
    expected_lst1 = ["$ faber --help", *live_help_lines[:19]]
    assert snippets[0] == expected_lst1, (
        f"Published Listing 1 in 02_architecture.tex drifted from live `faber --help` lines 1-19:\n"
        f"published: {snippets[0]}\nactual:    {expected_lst1}"
    )

    # 2. Compare FULL published Listing 2 (lst:diag-loop) verbatim against live `faber check -`
    #    (faber 1.33.0 emits 8 structured stderr lines with no trailing summary line;
    #    only documented Unicode bidi isolate controls U+2068/U+2069 are normalized).
    lst2 = snippets[1]
    assert lst2[0] == "$ faber check - <<'EOF'", f"unexpected Listing 2 header: {lst2[0]}"
    eof_idx = lst2.index("EOF")
    diag_src = "\n".join(lst2[1:eof_idx]) + "\n"
    diag_res = run_faber(faber, ["check", "-"], stdin=diag_src)
    assert diag_res.returncode == 65, f"expected exit 65 for Listing 2, got {diag_res.returncode}"
    assert diag_res.stdout == "", f"expected empty stdout for Listing 2, got {diag_res.stdout!r}"
    live_diag_lines = [
        line.replace("\u2068", "").replace("\u2069", "")
        for line in diag_res.stderr.splitlines()
    ]
    assert len(live_diag_lines) == 8, f"expected 8 full stderr lines from faber check -, got {len(live_diag_lines)}"
    expected_lst2_tail = [*live_diag_lines, "# exit code: 65"]
    actual_lst2_tail = lst2[eof_idx + 1 :]
    assert actual_lst2_tail == expected_lst2_tail, (
        f"Published Listing 2 in 02_architecture.tex drifted from live `faber check -`:\n"
        f"published: {actual_lst2_tail}\nactual:    {expected_lst2_tail}"
    )

    # 3. Verify 10 runtime corner probes (E1: 4, E2: 5, E3: 1)
    check_and_run_probe(
        faber,
        "E1_bounds",
        """import from "norma:console"
fn clamp_delta(saturating<u8> level, int delta) → saturating<u8> {
    let saturating<u8> next ← level + delta
    return next
}
main {
    let saturating<u8> a ← clamp_delta(0, -1)
    let saturating<u8> b ← clamp_delta(255, 1)
    console.out ⇇ "under=§ over=§\\n"(a, b)
}
""",
        "under=0 over=255\n",
    )
    check_and_run_probe(
        faber,
        "E1_zero_delta",
        """import from "norma:console"
main {
    let saturating<u8> z ← 0
    let saturating<u8> m ← 128
    console.out ⇇ "z0=§ m0=§\\n"(z + 0, m + 0)
}
""",
        "z0=0 m0=128\n",
    )
    check_and_run_probe(
        faber,
        "E1_dip_recover",
        """import from "norma:console"
main {
    let saturating<u8> base ← 200
    let saturating<u8> dip ← base - 500 + 400
    console.out ⇇ "dip=§\\n"(dip)
}
""",
        "dip=100\n",
    )
    check_and_run_probe(
        faber,
        "E1_wrap_underflow_and_d64",
        """import from "norma:console"
main {
    let wrapping<u32> z ← 0
    let wrapping<u32> u ← z - 1
    let d64 bad ↤ "not-a-number" ⊥ 0.0
    let d64 a ← -0.10
    let d64 b ← -0.20
    let d64 c ← 0.30
    let d64 sum ← a + b + c
    let d64 zero ← 0.0
    console.out ⇇ "u=§ bad=§ cancel=§\\n"(u, bad ¶ ".2", sum ≡ zero)
}
""",
        "u=4294967295 bad=0.00 cancel=true\n",
    )
    check_and_run_probe(
        faber,
        "E2_zero_matmul",
        """import from "norma:console"
main {
    let tf64[2, 3] a ↤ [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    let tf64[3, 2] b ↤ [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
    let tf64[2, 2] c ← a ⋅ b
    console.out ⇇ "z=§\\n"(c)
}
""",
        "z=[0.0, 0.0, 0.0, 0.0]\n",
    )
    check_and_run_probe(
        faber,
        "E2_neg_matmul",
        """import from "norma:console"
main {
    let tf64[2, 2] a ↤ [[-1.0, -2.0], [-3.0, -4.0]]
    let tf64[2, 2] b ↤ [[-2.0, -1.0], [-1.0, -2.0]]
    let tf64[2, 2] c ← a ⋅ b
    console.out ⇇ "neg=§\\n"(c)
}
""",
        "neg=[4.0, 5.0, 10.0, 11.0]\n",
    )
    check_and_run_probe(
        faber,
        "E2_1x1_matmul",
        """import from "norma:console"
main {
    let tf64[1, 1] a ↤ [[-3.5]]
    let tf64[1, 1] b ↤ [[2.0]]
    let tf64[1, 1] c ← a ⋅ b
    console.out ⇇ "one=§\\n"(c)
}
""",
        "one=[-7.0]\n",
    )
    check_and_run_probe(
        faber,
        "E2_rect_identity",
        """import from "norma:console"
main {
    let tf64[2, 3] a ↤ [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    let tf64[3, 1] b ↤ [[0.5], [0.5], [0.0]]
    let tf64[2, 1] c ← a ⋅ b
    console.out ⇇ "rect=§\\n"(c)
}
""",
        "rect=[1.5, 4.5]\n",
    )
    check_and_run_probe(
        faber,
        "E2_nan_propagation",
        """import from "norma:console"
main {
    let f64 z ← 0.0
    let f64 nan_v ← z ÷ z
    mut tf64[1, 2] a ← empty
    a[[0, 0]] ← nan_v
    let tf64[2, 1] b ↤ [[1.0], [1.0]]
    let tf64[1, 1] c ← a ⋅ b
    console.out ⇇ "nan=§ finite=§\\n"(c, c[[0, 0]].finite())
}
""",
        "nan=[NaN] finite=false\n",
    )
    check_and_run_probe(
        faber,
        "E3_latin_empty_neg",
        """+++ toml
locale = "la"

+++ faber
importa ex "norma:console"

functio summa_positiva(lista<numerus> xs) → numerus {
    varia numerus acc ← 0
    itera ex xs sit x {
        acc ← acc + (ubi x ≻ 0 ergo x * 2 secus 0)
    }
    redde acc
}

incipit {
    sit lista<numerus> e ← []
    sit lista<numerus> n ← [-10, -5, -1]
    console.out ⇇ "e=§ n=§\\n"(summa_positiva(e), summa_positiva(n))
}
""",
        "e=0 n=0\n",
    )

    # 4. Verify 11 fail-closed compile-time reject probes
    rejects = [
        ("R1_ascii_assign", "main {\n    mut int x ← 1\n    x = 6\n}\n", "E0397"),
        ("R2_ascii_eq", diag_src, "E0381"),
        ("R3_missing_type", "main {\n    let x ← 5\n}\n", "E0288"),
        ("R4_d64_literal_eq", "main {\n    let d64 total ← 0.30\n    let bool ? ← total ≡ 0.30\n}\n", "E0872"),
        (
            "R5_matmul_shape",
            "main {\n    let tf64[2, 3] a ↤ [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]\n    let tf64[2, 2] b ↤ [[1.0, 0.0], [0.0, 1.0]]\n    let _ ? ← a ⋅ b\n}\n",
            "E0899",
        ),
        (
            "R6_nonsquare_trace",
            "fn trace<size N>(tf64[N, N] m) → f64 {\n    return ∑ from m at [r, c] let v if r ≡ c ∴ v\n}\nmain {\n    let tf64[2, 3] w ↤ [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]\n    let f64 ? ← trace(w)\n}\n",
            "E0899",
        ),
        ("R7_latin_type_in_en", "main {\n    let numerus x ← 1\n}\n", "E0438"),
        ("R8_en_fn_in_la", "+++ toml\nlocale = \"la\"\n\n+++ faber\nfn f(numerus x) → numerus {\n    redde x\n}\n", "E0174"),
        (
            "R9_nested_when",
            "fn s(int x) → string {\n    return when x ≺ 0 then \"neg\" else when x ≡ 0 then \"zero\" else \"pos\"\n}\n",
            "E0382",
        ),
        ("R10_println", "main {\n    println(\"hi\")\n}\n", "E0510"),
        (
            "R11_const_saturating_overflow",
            "class Bucket {\n    let saturating<u8> level\n}\nmain {\n    let Bucket ? ← Bucket { level = 300 }\n}\n",
            "E1069",
        ),
    ]
    for name, src, code in rejects:
        check_reject_probe(faber, name, src, code)

    print("[build] Verified full published Listings 1-2 verbatim against live faber 1.33.0, plus 10 corner and 11 reject probes.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
