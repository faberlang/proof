#!/usr/bin/env python3
"""Regression coverage for publishing the paper only after its gates pass."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

BUILD_SCRIPT = Path(__file__).resolve().parent / "build"
PUBLISHED_PDF = "00-introducing-faber.pdf"

FAKE_TECTONIC = """#!/usr/bin/env bash
set -euo pipefail
out=""
prev=""
for arg in "$@"; do
  if [ "$prev" = "--outdir" ]; then
    out="$arg"
  fi
  prev="$arg"
done
[ -n "$out" ] || out="."
mkdir -p "$out"
printf 'fresh candidate pdf\\n' > "$out/main.pdf"
: > "$out/main.log"
"""

FAKE_VERIFIER = """#!/usr/bin/env python3
import os
import pathlib
import shutil
import sys

pdf = pathlib.Path(sys.argv[1])
log = os.environ.get("GATE_LOG")
if log:
    pathlib.Path(log).write_text(str(pdf), encoding="utf-8")
copy = os.environ.get("GATE_PDF_COPY")
if copy:
    shutil.copyfile(pdf, copy)
sys.exit(int(os.environ.get("GATE_EXIT", "0")))
"""

FAKE_HYGIENE = """#!/usr/bin/env bash
set -euo pipefail
if [ -n "${HYGIENE_LOG:-}" ]; then
  printf 'called\\n' > "$HYGIENE_LOG"
fi
exit "${HYGIENE_EXIT:-0}"
"""


class BuildPublicationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.paper = self.root / "papers" / "00-introducing-faber"
        self.scripta = self.paper / "scripta"
        self.scripta.mkdir(parents=True)
        shutil.copyfile(BUILD_SCRIPT, self.scripta / "build")
        (self.scripta / "build").chmod(0o755)
        (self.paper / "main.tex").write_text("\\documentclass{article}\n", encoding="utf-8")
        examples = self.paper / "examples"
        examples.mkdir()
        (examples / "01_demo.fab").write_text("fn main() -> void {}\n", encoding="utf-8")
        (self.scripta / "verify-pdf-listings.py").write_text(FAKE_VERIFIER, encoding="utf-8")

        fonts = self.root / "papers" / ".cache" / "fonts"
        fonts.mkdir(parents=True)
        for name in (
            "JuliaMono-Regular.ttf",
            "NotoSansMonoCJKsc-Regular.otf",
            "NotoSansMonoCJKsc-Bold.otf",
        ):
            (fonts / name).write_bytes(b"stub font\n")

        proof_scripta = self.root / "scripta"
        proof_scripta.mkdir()
        self.hygiene = proof_scripta / "check-public-hygiene"
        self.hygiene.write_text(FAKE_HYGIENE, encoding="utf-8")
        self.hygiene.chmod(0o755)

        self.bin = self.root / "bin"
        self.bin.mkdir()
        for name, body in (("tectonic", FAKE_TECTONIC), ("pdftotext", "#!/usr/bin/env bash\nexit 0\n")):
            path = self.bin / name
            path.write_text(body, encoding="utf-8")
            path.chmod(0o755)

        self.published = self.paper / PUBLISHED_PDF
        self.published.write_bytes(b"previously published pdf\n")
        self.gate_log = self.root / "gate.log"
        self.gate_pdf = self.root / "gate.pdf"
        self.hygiene_log = self.root / "hygiene.log"

    def run_build(self, *, gate_exit: int = 0, hygiene_exit: int = 0) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        env.pop("BASH_ENV", None)
        env.update(
            {
                "PATH": f"{self.bin}{os.pathsep}{env['PATH']}",
                "GATE_LOG": str(self.gate_log),
                "GATE_PDF_COPY": str(self.gate_pdf),
                "GATE_EXIT": str(gate_exit),
                "HYGIENE_LOG": str(self.hygiene_log),
                "HYGIENE_EXIT": str(hygiene_exit),
            }
        )
        return subprocess.run(
            [str(self.scripta / "build"), "--skip-faber"],
            cwd=self.root,
            env=env,
            capture_output=True,
            text=True,
        )

    def assert_round_trip_used_candidate(self) -> None:
        verified_path = Path(self.gate_log.read_text(encoding="utf-8"))
        self.assertNotEqual(verified_path, self.published)
        self.assertEqual(verified_path.name, "main.pdf")
        self.assertIn("faber-paper00-build", str(verified_path))

    def test_listing_gate_failure_leaves_published_pdf_unchanged(self) -> None:
        before = self.published.read_bytes()
        result = self.run_build(gate_exit=1)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_round_trip_used_candidate()
        self.assertEqual(self.published.read_bytes(), before)
        self.assertFalse(self.hygiene_log.exists())

    def test_hygiene_gate_failure_leaves_published_pdf_unchanged(self) -> None:
        before = self.published.read_bytes()
        result = self.run_build(hygiene_exit=1)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_round_trip_used_candidate()
        self.assertTrue(self.hygiene_log.exists())
        self.assertEqual(self.published.read_bytes(), before)

    def test_publishes_only_after_all_gates_pass(self) -> None:
        result = self.run_build()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_round_trip_used_candidate()
        self.assertEqual(self.published.read_bytes(), self.gate_pdf.read_bytes())
        self.assertEqual(self.published.read_bytes(), b"fresh candidate pdf\n")


if __name__ == "__main__":
    unittest.main()
