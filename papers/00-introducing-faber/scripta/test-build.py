#!/usr/bin/env python3
"""Offline regression tests for scripta/build publication ordering (stdlib only).

The build must run the listing round-trip and public-hygiene gates against the
temporary candidate PDF, and only then install it at the publication path.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PAPER_DIR = SCRIPT_DIR.parent
PROOF_DIR = PAPER_DIR.parent.parent

STUB = '#!/usr/bin/env python3\nimport os, sys\n'

FAKE_TECTONIC = STUB + """
args = sys.argv[1:]
outdir = None
for i, a in enumerate(args):
    if a == "--outdir":
        outdir = args[i + 1]
    elif a.startswith("--outdir="):
        outdir = a.split("=", 1)[1]
if outdir is None:
    sys.exit("fake tectonic: no --outdir")
with open(os.path.join(outdir, "main.pdf"), "w", encoding="utf-8") as fh:
    fh.write(os.environ.get("FAKE_PDF_BODY", "%PDF-1.5 candidate\\n"))
sys.exit(int(os.environ.get("FAKE_TECTONIC_RC", "0")))
"""

FAKE_PDFTOTEXT = STUB + """
examples = os.environ["FAKE_EXAMPLES_DIR"]
mode = os.environ.get("FAKE_PDFTOTEXT_MODE", "listings")
if mode == "mismatch":
    print("1  not a listing")
    print("2  not a listing either")
    sys.exit(0)
if mode == "ellipsis":
    print("\\u22ef")
    sys.exit(0)
for name in sorted(os.listdir(examples)):
    if not name.endswith(".fab"):
        continue
    lines = [ln.strip() for ln in open(os.path.join(examples, name), encoding="utf-8").read().splitlines()]
    for num, line in enumerate(lines, 1):
        print(f"{num}  {line}")
"""

FAKE_HYGIENE = STUB + """
sys.exit(int(os.environ.get("FAKE_HYGIENE_RC", "0")))
"""


class BuildPublicationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="paper00-build-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.paper = self.tmp / "papers" / "00-introducing-faber"
        self.scripta = self.paper / "scripta"
        self.scripta.mkdir(parents=True)
        shutil.copy2(SCRIPT_DIR / "build", self.scripta / "build")
        shutil.copy2(SCRIPT_DIR / "verify-pdf-listings.py", self.scripta / "verify-pdf-listings.py")
        shutil.copytree(PAPER_DIR / "examples", self.paper / "examples")
        (self.paper / "main.tex").write_text("", encoding="utf-8")

        fonts = self.tmp / "papers" / ".cache" / "fonts"
        fonts.mkdir(parents=True)
        for name in (
            "JuliaMono-Regular.ttf",
            "NotoSansMonoCJKsc-Regular.otf",
            "NotoSansMonoCJKsc-Bold.otf",
        ):
            (fonts / name).write_text("stub", encoding="utf-8")

        self.published = self.paper / "00-introducing-faber.pdf"

        bins = self.tmp / "bin"
        bins.mkdir()
        self.write_stub(bins / "tectonic", FAKE_TECTONIC)
        self.write_stub(bins / "pdftotext", FAKE_PDFTOTEXT)
        hygiene = self.tmp / "scripta" / "check-public-hygiene"
        hygiene.parent.mkdir()
        self.write_stub(hygiene, FAKE_HYGIENE)

        self.env = dict(os.environ)
        self.env["PATH"] = f"{bins}{os.pathsep}{self.env['PATH']}"
        self.env["FAKE_EXAMPLES_DIR"] = str(self.paper / "examples")
        self.env.pop("FABER_BIN", None)
        # Keep the stub PATH; a host BASH_ENV would otherwise rewrite it.
        self.env.pop("BASH_ENV", None)

    @staticmethod
    def write_stub(path: Path, body: str) -> None:
        path.write_text(body, encoding="utf-8")
        path.chmod(0o755)

    def run_build(self, **env: str) -> subprocess.CompletedProcess[str]:
        merged = dict(self.env)
        merged.update(env)
        return subprocess.run(
            ["bash", str(self.scripta / "build"), "--skip-faber"],
            cwd=self.tmp,
            env=merged,
            capture_output=True,
            text=True,
            timeout=120,
        )

    def assert_published_unchanged(self, before: bytes) -> None:
        self.assertEqual(self.published.read_bytes(), before)
        leftovers = sorted(p.name for p in self.paper.iterdir() if p.name.startswith(".00-introducing-faber.pdf.tmp"))
        self.assertEqual(leftovers, [])

    def test_failed_listing_gate_leaves_published_pdf_unchanged(self) -> None:
        self.published.write_bytes(b"%PDF-1.5 previously verified\n")
        before = self.published.read_bytes()

        result = self.run_build(FAKE_PDFTOTEXT_MODE="mismatch")

        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("did not match all examples", result.stderr)
        self.assert_published_unchanged(before)

    def test_failed_ellipsis_gate_leaves_published_pdf_unchanged(self) -> None:
        self.published.write_bytes(b"%PDF-1.5 previously verified\n")
        before = self.published.read_bytes()

        result = self.run_build(FAKE_PDFTOTEXT_MODE="ellipsis")

        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("U+22EF", result.stderr)
        self.assert_published_unchanged(before)

    def test_failed_hygiene_gate_leaves_published_pdf_unchanged(self) -> None:
        self.published.write_bytes(b"%PDF-1.5 previously verified\n")
        before = self.published.read_bytes()

        result = self.run_build(FAKE_HYGIENE_RC="1")

        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_published_unchanged(before)

    def test_failed_gate_does_not_create_a_published_pdf(self) -> None:
        self.assertFalse(self.published.exists())

        result = self.run_build(FAKE_PDFTOTEXT_MODE="mismatch")

        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse(self.published.exists())

    def test_passing_gates_publish_the_candidate(self) -> None:
        self.published.write_bytes(b"%PDF-1.5 previously verified\n")

        result = self.run_build(FAKE_PDF_BODY="%PDF-1.5 candidate\n")

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.published.read_bytes(), b"%PDF-1.5 candidate\n")
        self.assertIn("[build] Verified all 7 PDF-extracted listings", result.stdout)

    def test_failed_compilation_leaves_published_pdf_unchanged(self) -> None:
        self.published.write_bytes(b"%PDF-1.5 previously verified\n")
        before = self.published.read_bytes()

        result = self.run_build(FAKE_TECTONIC_RC="1")

        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_published_unchanged(before)


if __name__ == "__main__":
    unittest.main()
