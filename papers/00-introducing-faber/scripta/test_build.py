#!/usr/bin/env python3
"""Regression tests for Paper 00 build publication ordering."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
BUILD = REPO_ROOT / "papers/00-introducing-faber/scripta/build"
VERIFY = REPO_ROOT / "papers/00-introducing-faber/scripta/verify-pdf-listings.py"

EXAMPLE_LINES = [
    "fn main() -> void {",
    "    let first: int = 1;",
    "    let second: int = 2;",
    "    let total: int = first + second;",
    "    console.print(1);",
    "}",
]
SENTINEL = b"previously published paper\n"


def listing_text() -> str:
    return "\n".join(f"{n}  {line}" for n, line in enumerate(EXAMPLE_LINES, 1)) + "\n"


def write_executable(path: Path, body: str) -> None:
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)


class BuildPublicationOrderTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

        self.paper = self.root / "papers/00-introducing-faber"
        scripta = self.paper / "scripta"
        scripta.mkdir(parents=True)
        shutil.copy2(BUILD, scripta / "build")
        shutil.copy2(VERIFY, scripta / "verify-pdf-listings.py")

        (self.paper / "examples").mkdir()
        (self.paper / "examples/sample.fab").write_text("\n".join(EXAMPLE_LINES) + "\n", encoding="utf-8")
        (self.paper / "main.tex").write_text("% test manuscript\n", encoding="utf-8")

        fonts = self.root / "papers/.cache/fonts"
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

        self.published = self.paper / "00-introducing-faber.pdf"
        self.published.write_bytes(SENTINEL)

        self.listing = self.root / "listing.txt"
        self.listing.write_text(listing_text(), encoding="utf-8")

        self.bin = self.root / "bin"
        self.bin.mkdir()
        write_executable(
            self.bin / "tectonic",
            """#!/usr/bin/env bash
set -euo pipefail
outdir=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --outdir) outdir="$2"; shift 2 ;;
    --outdir=*) outdir="${1#--outdir=}"; shift ;;
    *) shift ;;
  esac
done
printf '%%PDF-1.4\\ntemporary paper\\n' > "$outdir/main.pdf"
: > "$outdir/main.log"
""",
        )
        write_executable(
            self.bin / "pdftotext",
            """#!/usr/bin/env bash
set -euo pipefail
pdf=""
previous=""
for arg in "$@"; do
  if [ "$previous" = "-layout" ]; then pdf="$arg"; fi
  previous="$arg"
done
case "$pdf" in
  *faber-paper00-build*) cat "${FAKE_LISTING_TEXT:?}" ;;
  *) printf 'published artifact text\\n' ;;
esac
""",
        )

        (self.root / "scripta").mkdir()
        write_executable(
            self.root / "scripta/check-public-hygiene",
            """#!/usr/bin/env bash
if [ "${FAKE_HYGIENE_RC:-0}" -ne 0 ]; then
  echo "hygiene rejected" >&2
fi
exit "${FAKE_HYGIENE_RC:-0}"
""",
        )

        self.tmpdir = self.root / "tmpdir"
        self.tmpdir.mkdir()

    def run_build(self, **extra_env: str) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env["PATH"] = f"{self.bin}:{env.get('PATH', '')}"
        env["BASH_ENV"] = "/dev/null"
        env["TMPDIR"] = str(self.tmpdir)
        env["FAKE_LISTING_TEXT"] = str(self.listing)
        env.pop("FABER_BIN", None)
        env.update(extra_env)
        return subprocess.run(
            [str(self.paper / "scripta/build"), "--skip-faber"],
            cwd=self.paper,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def test_failed_listing_gate_leaves_published_pdf_unchanged(self) -> None:
        self.listing.write_text("1  not the temporary PDF\n", encoding="utf-8")

        result = self.run_build()

        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PDF-extracted listings", result.stderr)
        self.assertEqual(self.published.read_bytes(), SENTINEL)

    def test_failed_hygiene_gate_leaves_published_pdf_unchanged(self) -> None:
        result = self.run_build(FAKE_HYGIENE_RC="1")

        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("hygiene rejected", result.stderr)
        self.assertEqual(self.published.read_bytes(), SENTINEL)

    def test_successful_build_publishes_the_verified_temporary_pdf(self) -> None:
        result = self.run_build()

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(b"temporary paper", self.published.read_bytes())
        self.assertNotEqual(self.published.read_bytes(), SENTINEL)


if __name__ == "__main__":
    unittest.main()
