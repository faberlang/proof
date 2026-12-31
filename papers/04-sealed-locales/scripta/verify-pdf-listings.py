#!/usr/bin/env python3
"""Verify that code listings extracted from the compiled PDF match examples/*.fab
and examples/polyglot_pkg/src/*.fab codepoint-for-codepoint per trimmed line
(ignoring PDF line-number gutter spacing), that inline CJK code spans preserve
mandatory inter-token spaces, and that all extracted standalone and polyglot
package listings re-pass `faber check --deny-warnings`.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def extract_pdf_text(pdf_path: Path) -> str:
    if shutil.which("pdftotext") is None:
        raise RuntimeError("pdftotext is required to verify PDF listing extraction")
    return subprocess.check_output(
        ["pdftotext", "-layout", str(pdf_path), "-"],
        text=True,
    )


def extract_numbered_listings(pdf_text: str) -> list[list[str]]:
    lines = pdf_text.splitlines()
    blocks: list[list[str]] = []
    i = 0
    while i < len(lines):
        m = re.match(r"^\s*1(?:\s{2,}(.*)|\s*)$", lines[i])
        if m and not re.match(r"^\s*1\.\s", lines[i]):
            cur = [m.group(1) or ""]
            j = i + 1
            expected = 2
            while j < len(lines):
                m2 = re.match(rf"^\s*{expected}(?:\s+(.*)|\s*)$", lines[j])
                if m2:
                    cur.append(m2.group(1) or "")
                    expected += 1
                    j += 1
                else:
                    break
            if len(cur) >= 5:
                blocks.append(cur)
                i = j
                continue
        i += 1
    return blocks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, help="Path to compiled PDF")
    parser.add_argument("examples_dir", type=Path, help="Directory of examples/*.fab")
    parser.add_argument("--faber", type=Path, default=None, help="Optional faber binary to check extracted listings")
    args = parser.parse_args()

    pdf_text = extract_pdf_text(args.pdf)

    # Guard against font CMap corruption of U+2026 (…) into U+22EF (⋯).
    if "\u22ef" in pdf_text:
        print("error: found U+22EF in extracted PDF text (expected U+2026)", file=sys.stderr)
        return 1

    # Guard against xeCJK deleting mandatory spaces inside inline Chinese code spans.
    for collapsed in ("设有符号", "有符号经由", "经由向下取整", "@ 内核函数"):
        if collapsed in pdf_text:
            print(f"error: xeCJK collapsed mandatory space in inline CJK code span ({collapsed!r})", file=sys.stderr)
            return 1

    normalized_text = re.sub(r"\s+", " ", pdf_text)
    for expected in ("设 有符号", "有符号 经由", "经由 向下取整"):
        if expected not in normalized_text:
            print(
                f"error: expected spaced inline CJK code span missing from extracted PDF text ({expected!r})",
                file=sys.stderr,
            )
            return 1

    blocks = extract_numbered_listings(pdf_text)
    standalone = sorted(args.examples_dir.glob("*.fab"))
    pkg_sources = sorted((args.examples_dir / "polyglot_pkg" / "src").glob("*.fab"))
    examples = standalone + pkg_sources
    if not examples:
        print(f"error: no .fab files found in {args.examples_dir}", file=sys.stderr)
        return 1

    standalone_keys = {str(ex.relative_to(args.examples_dir)) for ex in standalone}
    remaining = {
        str(ex.relative_to(args.examples_dir)): [
            line.strip() for line in ex.read_text(encoding="utf-8").splitlines()
        ]
        for ex in examples
    }
    matched_blocks: list[tuple[str, list[str]]] = []

    for blk in blocks:
        blk_stripped = [line.strip() for line in blk]
        hit = None
        for name, expected_lines in remaining.items():
            if blk_stripped == expected_lines:
                hit = name
                break
        if hit is not None:
            matched_blocks.append((hit, blk))
            del remaining[hit]

    if remaining:
        print("error: PDF-extracted listings did not match all embedded .fab sources verbatim:", file=sys.stderr)
        for name, expected_lines in remaining.items():
            print(f"  missing/mismatched: {name} ({len(expected_lines)} lines)", file=sys.stderr)
        return 1

    checked = 0
    pkg_checked = False
    if args.faber is not None:
        pkg_extracted: dict[str, list[str]] = {}
        for name, blk in matched_blocks:
            if name not in standalone_keys:
                pkg_extracted[name] = blk
                continue
            extracted_src = "\n".join(blk) + "\n"
            with tempfile.NamedTemporaryFile("w", suffix=".fab", encoding="utf-8", delete=False) as tf:
                tf.write(extracted_src)
                tmp_path = Path(tf.name)
            try:
                res = subprocess.run(
                    [str(args.faber), "check", "--deny-warnings", str(tmp_path)],
                    capture_output=True,
                    text=True,
                )
                if res.returncode != 0:
                    print(f"error: PDF-extracted listing for {name} failed `faber check`:", file=sys.stderr)
                    print(res.stdout, file=sys.stderr)
                    print(res.stderr, file=sys.stderr)
                    return 1
                checked += 1
            finally:
                tmp_path.unlink(missing_ok=True)

        if pkg_extracted and (args.examples_dir / "polyglot_pkg" / "faber.toml").is_file():
            pkg_tmp = Path(tempfile.mkdtemp(prefix="paper04-pdf-pkg-"))
            try:
                shutil.copy2(args.examples_dir / "polyglot_pkg" / "faber.toml", pkg_tmp / "faber.toml")
                (pkg_tmp / "src").mkdir()
                for rel_name, blk in pkg_extracted.items():
                    dst = pkg_tmp / "src" / Path(rel_name).name
                    dst.write_text("\n".join(blk) + "\n", encoding="utf-8")
                res = subprocess.run(
                    [str(args.faber), "check", "--deny-warnings", str(pkg_tmp)],
                    capture_output=True,
                    text=True,
                )
                if res.returncode != 0:
                    print("error: PDF-extracted polyglot_pkg failed `faber check --deny-warnings`:", file=sys.stderr)
                    print(res.stdout, file=sys.stderr)
                    print(res.stderr, file=sys.stderr)
                    return 1
                pkg_checked = True
            finally:
                shutil.rmtree(pkg_tmp, ignore_errors=True)

    check_note = (
        f" and {checked} standalone listings"
        + (" + polyglot_pkg" if pkg_checked else "")
        + " passed `faber check --deny-warnings`"
        if args.faber is not None
        else ""
    )
    print(f"[build] Verified all {len(matched_blocks)} PDF-extracted listings match source (codepoint-verbatim per line){check_note}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
