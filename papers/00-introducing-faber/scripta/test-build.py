#!/usr/bin/env python3
"""Regression tests for the Paper 00 build publication gate (stdlib only)."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SCRIPT_DIR = Path(__file__).resolve().parent
BUILD = SCRIPT_DIR / "build"
PREVIOUS_PDF = "previously published\n"
NEW_PDF = "new pdf\n"

FAKE_TECTONIC = """#!/usr/bin/env bash
set -euo pipefail
out=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --outdir) out="$2"; shift 2 ;;
    *) shift ;;
  esac
done
[ -n "$out" ]
printf 'new pdf\\n' > "$out/main.pdf"
: > "$out/main.log"
"""

FAKE_PDFTOTEXT = """#!/usr/bin/env bash
exit 0
"""

FAKE_VERIFY = """#!/usr/bin/env python3
import os
import sys
from pathlib import Path

published = Path(os.environ["PUBLISHED_PDF"])
pdf = Path(sys.argv[1])
if pdf == published or pdf.name != "main.pdf":
    raise SystemExit("verifier did not receive the temporary PDF")
if published.read_text(encoding="utf-8") != os.environ["PREVIOUS_PDF"]:
    raise SystemExit("verification ran after the published PDF was replaced")
with open(os.environ["GATE_LOG"], "a", encoding="utf-8") as log:
    log.write("verify\\n")
if os.environ.get("FAIL_VERIFY") == "1":
    raise SystemExit(1)
"""

FAKE_HYGIENE = """#!/usr/bin/env python3
import os
from pathlib import Path

published = Path(os.environ["PUBLISHED_PDF"])
if published.read_text(encoding="utf-8") != os.environ["PREVIOUS_PDF"]:
    raise SystemExit("hygiene gate ran after the published PDF was replaced")
with open(os.environ["GATE_LOG"], "a", encoding="utf-8") as log:
    log.write("hygiene\\n")
if os.environ.get("FAIL_HYGIENE") == "1":
    raise SystemExit(1)
"""


def write_executable(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)


class BuildPublicationGateTest(unittest.TestCase):
    def run_build(self, *, fail_verify: bool = False, fail_hygiene: bool = False) -> tuple[subprocess.CompletedProcess, str, list[str]]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paper = root / "papers" / "00-introducing-faber"
            scripta = paper / "scripta"
            bin_dir = root / "bin"
            fonts = root / "papers" / ".cache" / "fonts"
            for directory in (scripta, bin_dir, fonts, root / "scripta"):
                directory.mkdir(parents=True)

            build = scripta / "build"
            shutil.copy2(BUILD, build)
            build.chmod(0o755)
            (paper / "main.tex").write_text("", encoding="utf-8")

            for font in (
                "JuliaMono-Regular.ttf",
                "NotoSansMonoCJKsc-Regular.otf",
                "NotoSansMonoCJKsc-Bold.otf",
            ):
                (fonts / font).write_text("", encoding="utf-8")

            published = paper / "00-introducing-faber.pdf"
            published.write_text(PREVIOUS_PDF, encoding="utf-8")

            write_executable(bin_dir / "tectonic", FAKE_TECTONIC)
            write_executable(bin_dir / "pdftotext", FAKE_PDFTOTEXT)
            write_executable(scripta / "verify-pdf-listings.py", FAKE_VERIFY)
            write_executable(root / "scripta" / "check-public-hygiene", FAKE_HYGIENE)

            gate_log = root / "gates.log"
            env = os.environ.copy()
            env.pop("BASH_ENV", None)
            env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
            env.update(
                {
                    "PUBLISHED_PDF": str(published),
                    "PREVIOUS_PDF": PREVIOUS_PDF,
                    "GATE_LOG": str(gate_log),
                    "FAIL_VERIFY": "1" if fail_verify else "0",
                    "FAIL_HYGIENE": "1" if fail_hygiene else "0",
                }
            )
            proc = subprocess.run(
                [str(build), "--skip-faber"],
                cwd=paper,
                env=env,
                capture_output=True,
                text=True,
            )
            gates = gate_log.read_text(encoding="utf-8").splitlines() if gate_log.exists() else []
            return proc, published.read_text(encoding="utf-8"), gates

    def test_round_trip_failure_preserves_published_pdf(self) -> None:
        proc, published, gates = self.run_build(fail_verify=True)
        self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(published, PREVIOUS_PDF)
        self.assertEqual(gates, ["verify"])

    def test_hygiene_failure_preserves_published_pdf(self) -> None:
        proc, published, gates = self.run_build(fail_hygiene=True)
        self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(published, PREVIOUS_PDF)
        self.assertEqual(gates, ["verify", "hygiene"])

    def test_success_publishes_after_gates(self) -> None:
        proc, published, gates = self.run_build()
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(published, NEW_PDF)
        self.assertEqual(gates, ["verify", "hygiene"])


if __name__ == "__main__":
    unittest.main()
