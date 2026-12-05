#!/usr/bin/env python3
"""Offline regression tests for scripta/build publication ordering."""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
BUILD = SCRIPT_DIR / "build"
VERIFY = SCRIPT_DIR / "verify-pdf-listings.py"

EXAMPLE_LINES = [
    "fn main() -> void {",
    "    let x = 1",
    "    let y = 2",
    "    let z = 3",
    '    console.print("hi")',
    "}",
]
PDF_TEXT = "".join(f"{i}  {line}\n" for i, line in enumerate(EXAMPLE_LINES, 1))

STUBS = {
    "tectonic": """#!/bin/sh
set -eu
outdir=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --outdir)
      outdir="$2"
      shift 2
      ;;
    *)
      shift
      ;;
  esac
done
cp "$FAKE_PDF_SOURCE" "$outdir/main.pdf"
: > "$outdir/main.log"
""",
    "pdftotext": """#!/bin/sh
set -eu
pdf=""
for arg in "$@"; do
  case "$arg" in
    -layout|-*) ;;
    *) pdf="$arg" ;;
  esac
done
printf '%s\\n' "$pdf" >> "$FAKE_PDFTOTEXT_LOG"
if [ -n "${FAKE_PUBLISHED_SNAPSHOT:-}" ]; then
  cat "$FAKE_PUBLISHED_PATH" > "$FAKE_PUBLISHED_SNAPSHOT"
fi
case "$(cat "$pdf")" in
  NEW*)
    cat <<'EOF'
""" + PDF_TEXT + """EOF
    ;;
  *)
    printf 'unexpected pdf content\\n'
    ;;
esac
""",
    "check-public-hygiene": """#!/bin/sh
if [ -n "${FAKE_HYGIENE_FAIL:-}" ]; then
  echo "hygiene gate rejected the tree" >&2
  exit 1
fi
echo "check-public-hygiene: clean"
""",
}


class BuildPublicationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.paper = root / "papers" / "00-introducing-faber"
        scripta = self.paper / "scripta"
        scripta.mkdir(parents=True)
        (self.paper / "examples").mkdir()
        (self.paper / "examples" / "sample.fab").write_text("\n".join(EXAMPLE_LINES) + "\n", encoding="utf-8")
        (scripta / "build").write_bytes(BUILD.read_bytes())
        (scripta / "build").chmod(0o755)
        (scripta / "verify-pdf-listings.py").write_bytes(VERIFY.read_bytes())

        fonts = root / "papers" / ".cache" / "fonts"
        fonts.mkdir(parents=True)
        for name in (
            "JuliaMono-Regular.ttf",
            "JuliaMono-Bold.ttf",
            "JuliaMono-RegularItalic.ttf",
            "JuliaMono-BoldItalic.ttf",
            "NotoSansMonoCJKsc-Regular.otf",
            "NotoSansMonoCJKsc-Bold.otf",
        ):
            (fonts / name).write_bytes(b"")

        root_scripta = root / "scripta"
        root_scripta.mkdir()
        self.write_stub(root_scripta / "check-public-hygiene", STUBS["check-public-hygiene"])

        self.bin_dir = root / "bin"
        self.bin_dir.mkdir()
        self.write_stub(self.bin_dir / "tectonic", STUBS["tectonic"])
        self.write_stub(self.bin_dir / "pdftotext", STUBS["pdftotext"])

        self.published = self.paper / "00-introducing-faber.pdf"
        self.published.write_bytes(b"OLD PDF")
        self.candidate = root / "candidate.pdf"
        self.snapshot = root / "published-during-verification.bin"
        self.pdftotext_log = root / "pdftotext.log"

        self.build = scripta / "build"

    @staticmethod
    def write_stub(path: Path, body: str) -> None:
        path.write_text(body, encoding="utf-8")
        path.chmod(0o755)

    def run_build(self, pdf_content: bytes, *, hygiene_fails: bool = False) -> subprocess.CompletedProcess[str]:
        self.candidate.write_bytes(pdf_content)
        env = os.environ.copy()
        env.pop("BASH_ENV", None)
        env["PATH"] = f"{self.bin_dir}{os.pathsep}{env['PATH']}"
        env["FAKE_PDF_SOURCE"] = str(self.candidate)
        env["FAKE_PDFTOTEXT_LOG"] = str(self.pdftotext_log)
        env["FAKE_PUBLISHED_PATH"] = str(self.published)
        env["FAKE_PUBLISHED_SNAPSHOT"] = str(self.snapshot)
        if hygiene_fails:
            env["FAKE_HYGIENE_FAIL"] = "1"
        else:
            env.pop("FAKE_HYGIENE_FAIL", None)
        return subprocess.run(
            [str(self.build), "--skip-faber"],
            cwd=self.paper,
            env=env,
            capture_output=True,
            text=True,
        )

    def test_listing_gate_failure_preserves_published_pdf(self) -> None:
        result = self.run_build(b"BAD PDF")
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.published.read_bytes(), b"OLD PDF")
        verified_pdf = self.pdftotext_log.read_text(encoding="utf-8").strip()
        self.assertNotEqual(Path(verified_pdf), self.published)
        self.assertEqual(Path(verified_pdf).name, "main.pdf")

    def test_hygiene_gate_failure_preserves_published_pdf(self) -> None:
        result = self.run_build(b"NEW PDF", hygiene_fails=True)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.published.read_bytes(), b"OLD PDF")
        self.assertEqual(self.snapshot.read_bytes(), b"OLD PDF")

    def test_success_replaces_published_pdf_after_gates(self) -> None:
        result = self.run_build(b"NEW PDF")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.published.read_bytes(), b"NEW PDF")
        self.assertEqual(self.snapshot.read_bytes(), b"OLD PDF")
        verified_pdf = self.pdftotext_log.read_text(encoding="utf-8").strip()
        self.assertEqual(Path(verified_pdf).name, "main.pdf")
        self.assertNotEqual(Path(verified_pdf), self.published)


if __name__ == "__main__":
    unittest.main()
