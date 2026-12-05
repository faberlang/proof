#!/usr/bin/env python3
"""Regression tests for the Paper 00 build/publish gate ordering (offline)."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
BUILD_SCRIPT = SCRIPT_DIR / "build"
VERIFY_SCRIPT = SCRIPT_DIR / "verify-pdf-listings.py"
EXAMPLES_DIR = SCRIPT_DIR.parent / "examples"

SENTINEL = b"previously published PDF\n"
FRESH = b"freshly compiled temporary PDF\n"

TECTONIC_STUB = """#!/bin/sh
out=
while [ "$#" -gt 0 ]; do
  if [ "$1" = "--outdir" ]; then
    shift
    out=$1
  fi
  shift
done
[ -n "$out" ] || exit 1
printf 'freshly compiled temporary PDF\\n' > "$out/main.pdf"
printf 'fake tectonic log\\n' > "$out/main.log"
"""

PDFTOTEXT_STUB = """#!/usr/bin/env python3
import os
import sys
from pathlib import Path

if Path(sys.argv[-2]).read_bytes() != b"freshly compiled temporary PDF\\n":
    print("pdftotext did not receive the temporary PDF", file=sys.stderr)
    sys.exit(1)
if os.environ.get("TEST_PDFTOTEXT_MODE", "pass") != "pass":
    print("no numbered listing here")
    sys.exit(0)

examples = Path(os.environ["TEST_EXAMPLES_DIR"])
for example in sorted(examples.glob("*.fab")):
    for number, line in enumerate(example.read_text(encoding="utf-8").splitlines(), 1):
        print(f"{number}  {line}" if number == 1 else f"{number} {line}")
    print()
"""

HYGIENE_STUB = """#!/bin/sh
if [ "${TEST_HYGIENE_FAIL:-0}" = "1" ]; then
  echo "check-public-hygiene: failed" >&2
  exit 1
fi
echo "check-public-hygiene: clean"
"""


class BuildPublishGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.paper_dir = self.root / "papers" / "00-introducing-faber"
        self.scripta_dir = self.paper_dir / "scripta"
        self.scripta_dir.mkdir(parents=True)
        shutil.copy2(BUILD_SCRIPT, self.scripta_dir / "build")
        shutil.copy2(VERIFY_SCRIPT, self.scripta_dir / "verify-pdf-listings.py")
        shutil.copytree(EXAMPLES_DIR, self.paper_dir / "examples")
        (self.paper_dir / "main.tex").write_text("\\documentclass{article}\n", encoding="utf-8")
        self.published = self.paper_dir / "00-introducing-faber.pdf"
        self.published.write_bytes(SENTINEL)

        fonts = self.root / "papers" / ".cache" / "fonts"
        fonts.mkdir(parents=True)
        for name in (
            "JuliaMono-Regular.ttf",
            "JuliaMono-Bold.ttf",
            "JuliaMono-RegularItalic.ttf",
            "JuliaMono-BoldItalic.ttf",
            "NotoSansMonoCJKsc-Regular.otf",
            "NotoSansMonoCJKsc-Bold.otf",
        ):
            (fonts / name).write_bytes(b"stub font\n")

        proof_scripta = self.root / "scripta"
        proof_scripta.mkdir()
        self._write_executable(proof_scripta / "check-public-hygiene", HYGIENE_STUB)

        self.bin_dir = self.root / "bin"
        self.bin_dir.mkdir()
        self._write_executable(self.bin_dir / "tectonic", TECTONIC_STUB)
        self._write_executable(self.bin_dir / "pdftotext", PDFTOTEXT_STUB)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _write_executable(self, path: Path, text: str) -> None:
        path.write_text(text, encoding="utf-8")
        path.chmod(0o755)

    def _run_build(self, *, listing: str = "pass", hygiene: str = "pass") -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env.pop("BASH_ENV", None)
        env.pop("ENV", None)
        env["PATH"] = f"{self.bin_dir}:{env['PATH']}"
        env["TEST_EXAMPLES_DIR"] = str(self.paper_dir / "examples")
        env["TEST_PDFTOTEXT_MODE"] = listing
        env["TEST_HYGIENE_FAIL"] = "1" if hygiene == "fail" else "0"
        return subprocess.run(
            [str(self.scripta_dir / "build"), "--skip-faber"],
            cwd=self.paper_dir,
            env=env,
            capture_output=True,
            text=True,
        )

    def test_listing_gate_failure_keeps_published_pdf(self) -> None:
        proc = self._run_build(listing="fail")
        self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("did not match all examples", proc.stderr)
        self.assertEqual(self.published.read_bytes(), SENTINEL)

    def test_hygiene_gate_failure_keeps_published_pdf(self) -> None:
        proc = self._run_build(hygiene="fail")
        self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("check-public-hygiene: failed", proc.stderr)
        self.assertEqual(self.published.read_bytes(), SENTINEL)

    def test_successful_gates_publish_temporary_pdf(self) -> None:
        proc = self._run_build()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(self.published.read_bytes(), FRESH)


if __name__ == "__main__":
    unittest.main()
