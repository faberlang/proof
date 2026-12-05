#!/usr/bin/env python3
"""Regression tests for the Paper 00 build's publication ordering."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
BUILD = SCRIPT_DIR / "build"
VERIFY = SCRIPT_DIR / "verify-pdf-listings.py"
CANDIDATE = b"candidate-pdf\n"
PUBLISHED = b"previously-published-pdf\n"

TECTONIC_STUB = """#!/usr/bin/env bash
set -euo pipefail
outdir=""
want_outdir=0
for arg in "$@"; do
  if [ "$want_outdir" -eq 1 ]; then
    outdir="$arg"
    want_outdir=0
  fi
  if [ "$arg" = "--outdir" ]; then
    want_outdir=1
  fi
done
[ -n "$outdir" ] || { echo "stub tectonic: missing --outdir" >&2; exit 64; }
mkdir -p "$outdir"
printf '%s\\n' 'candidate-pdf' > "$outdir/main.pdf"
printf '%s\\n' 'stub log without missing glyphs or undefined references' > "$outdir/main.log"
"""

PDFTOTEXT_STUB = """#!/usr/bin/env bash
set -euo pipefail
pdf=""
want_pdf=0
for arg in "$@"; do
  if [ "$want_pdf" -eq 1 ]; then
    pdf="$arg"
    want_pdf=0
  fi
  if [ "$arg" = "-layout" ]; then
    want_pdf=1
  fi
done
[ -n "$pdf" ] || { echo "stub pdftotext: missing PDF path" >&2; exit 64; }
if [ -n "${TEST_INVOCATION_LOG:-}" ]; then
  printf 'pdftotext %s\\n' "$pdf" >> "$TEST_INVOCATION_LOG"
fi
if [ -n "${TEST_INVOCATION_COPY:-}" ]; then
  cp "$pdf" "$TEST_INVOCATION_COPY"
fi
case "${TEST_PDFTOTEXT_MODE:-match}" in
  match)
    n=0
    while IFS= read -r line || [ -n "$line" ]; do
      n=$((n + 1))
      printf '%d  %s\\n' "$n" "$line"
    done < "${TEST_LISTING_FILE:?}"
    ;;
  mismatch)
    printf '1  rejected listing\\n2  rejected listing\\n3  rejected listing\\n4  rejected listing\\n5  rejected listing\\n'
    ;;
  *)
    echo "stub pdftotext: unknown TEST_PDFTOTEXT_MODE" >&2
    exit 64
    ;;
esac
"""

HYGIENE_STUB = """#!/usr/bin/env bash
set -euo pipefail
if [ -n "${TEST_INVOCATION_LOG:-}" ]; then
  printf 'hygiene\\n' >> "$TEST_INVOCATION_LOG"
fi
if [ -n "${TEST_PUBLICATION_SNAPSHOT:-}" ]; then
  cp "${TEST_PUBLIC_PDF:?}" "$TEST_PUBLICATION_SNAPSHOT"
fi
exit "${TEST_HYGIENE_STATUS:-0}"
"""

LISTING = """fn fixture(
    int value
) → int {
    return value + 1
}
"""


class BuildPublicationOrderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory(prefix="paper00-test.")
        self.addCleanup(self.temp_dir.cleanup)
        self.repo = Path(self.temp_dir.name) / "repo"
        self.paper = self.repo / "papers" / "00-introducing-faber"
        self.scripta = self.paper / "scripta"
        self.scripta.mkdir(parents=True)

        shutil.copy2(BUILD, self.scripta / "build")
        shutil.copy2(VERIFY, self.scripta / "verify-pdf-listings.py")
        (self.paper / "main.tex").write_text("stub manuscript\n", encoding="utf-8")

        self.examples = self.paper / "examples"
        self.examples.mkdir()
        self.listing = self.examples / "01_fixture.fab"
        self.listing.write_text(LISTING, encoding="utf-8")

        font_dir = self.repo / "papers" / ".cache" / "fonts"
        font_dir.mkdir(parents=True)
        for name in (
            "JuliaMono-Regular.ttf",
            "NotoSansMonoCJKsc-Regular.otf",
            "NotoSansMonoCJKsc-Bold.otf",
        ):
            (font_dir / name).write_bytes(b"stub font\n")

        self.stubs = Path(self.temp_dir.name) / "stubs"
        self.stubs.mkdir()
        self._write_executable(self.stubs / "tectonic", TECTONIC_STUB)
        self._write_executable(self.stubs / "pdftotext", PDFTOTEXT_STUB)

        hygiene = self.repo / "scripta" / "check-public-hygiene"
        hygiene.parent.mkdir()
        self._write_executable(hygiene, HYGIENE_STUB)

        self.published = self.paper / "00-introducing-faber.pdf"
        self.published.write_bytes(PUBLISHED)
        self.log = Path(self.temp_dir.name) / "invocations.log"
        self.invocation_copy = Path(self.temp_dir.name) / "verified.pdf"
        self.snapshot = Path(self.temp_dir.name) / "publication-at-hygiene.pdf"

    @staticmethod
    def _write_executable(path: Path, content: str) -> None:
        path.write_text(content, encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    def _run_build(self, *, pdf_mode: str, hygiene_status: int) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env.pop("BASH_ENV", None)
        env.pop("ENV", None)
        env["PATH"] = f"{self.stubs}{os.pathsep}{env.get('PATH', '')}"
        env["TEST_LISTING_FILE"] = str(self.listing)
        env["TEST_INVOCATION_LOG"] = str(self.log)
        env["TEST_INVOCATION_COPY"] = str(self.invocation_copy)
        env["TEST_PUBLICATION_SNAPSHOT"] = str(self.snapshot)
        env["TEST_PUBLIC_PDF"] = str(self.published)
        env["TEST_PDFTOTEXT_MODE"] = pdf_mode
        env["TEST_HYGIENE_STATUS"] = str(hygiene_status)
        return subprocess.run(
            [str(self.scripta / "build"), "--skip-faber"],
            cwd=self.repo,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )

    def test_failed_listing_gate_keeps_published_pdf_and_verifies_candidate(self) -> None:
        result = self._run_build(pdf_mode="mismatch", hygiene_status=0)

        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.published.read_bytes(), PUBLISHED)
        self.assertEqual(self.invocation_copy.read_bytes(), CANDIDATE)
        invocations = self.log.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(invocations), 1, invocations)
        verified_path = Path(invocations[0].split(" ", 1)[1])
        self.assertNotEqual(verified_path, self.published.resolve())

    def test_failed_hygiene_gate_keeps_published_pdf(self) -> None:
        result = self._run_build(pdf_mode="match", hygiene_status=1)

        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.published.read_bytes(), PUBLISHED)
        self.assertEqual(self.snapshot.read_bytes(), PUBLISHED)
        log = self.log.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(log), 2, log)
        self.assertTrue(log[0].startswith("pdftotext "))
        self.assertEqual(log[1], "hygiene")

    def test_success_publishes_candidate_only_after_gates(self) -> None:
        result = self._run_build(pdf_mode="match", hygiene_status=0)

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.published.read_bytes(), CANDIDATE)
        self.assertEqual(self.snapshot.read_bytes(), PUBLISHED)
        log = self.log.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(log), 2, log)
        self.assertTrue(log[0].startswith("pdftotext "))
        self.assertEqual(log[1], "hygiene")


if __name__ == "__main__":
    unittest.main()
