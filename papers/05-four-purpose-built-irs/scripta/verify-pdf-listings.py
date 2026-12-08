#!/usr/bin/env python3
"""Verify that code listings extracted from the compiled PDF match examples/*.fab
codepoint-for-codepoint per trimmed line (ignoring PDF line-number gutter
spacing) and re-pass `faber check --deny-warnings`.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# Examples declaring `@ faber { lane = "air" }` intentionally fail closed on the
# default HIR-direct target (E1667) and must be checked against a MIR-backed target.
MIR_TARGET_EXAMPLES = {"02_air_autodiff.fab"}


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

    blocks = extract_numbered_listings(pdf_text)
    examples = sorted(args.examples_dir.glob("*.fab"))
    if not examples:
        print(f"error: no .fab files found in {args.examples_dir}", file=sys.stderr)
        return 1

    remaining = {ex.name: [line.strip() for line in ex.read_text(encoding="utf-8").splitlines()] for ex in examples}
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
        print("error: PDF-extracted listings did not match all examples/*.fab verbatim:", file=sys.stderr)
        for name, expected_lines in remaining.items():
            print(f"  missing/mismatched: {name} ({len(expected_lines)} lines)", file=sys.stderr)
        return 1

    if args.faber is not None:
        for name, blk in matched_blocks:
            extracted_src = "\n".join(blk) + "\n"
            with tempfile.NamedTemporaryFile("w", suffix=".fab", encoding="utf-8", delete=False) as tf:
                tf.write(extracted_src)
                tmp_path = Path(tf.name)
            try:
                cmd = [str(args.faber), "check", "--deny-warnings"]
                if name in MIR_TARGET_EXAMPLES:
                    cmd.extend(["-t", "clif"])
                cmd.append(str(tmp_path))
                res = subprocess.run(cmd, capture_output=True, text=True)
                if res.returncode != 0:
                    print(f"error: PDF-extracted listing for {name} failed `{' '.join(cmd)}`:", file=sys.stderr)
                    print(res.stdout, file=sys.stderr)
                    print(res.stderr, file=sys.stderr)
                    return 1
            finally:
                tmp_path.unlink(missing_ok=True)

    check_note = " and passed `faber check --deny-warnings`" if args.faber is not None else ""
    print(f"[build] Verified all {len(matched_blocks)} PDF-extracted listings match examples/*.fab (codepoint-verbatim per trimmed line){check_note}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
