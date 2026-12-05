#!/usr/bin/env python3
"""Regression tests for the Paper 00 build's publication gate ordering."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
BUILD = REPO / "papers/00-introducing-faber/scripta/build"
VERIFY = REPO / "papers/00-introducing-faber/scripta/verify-pdf-listings.py"

FONT_FILES = (
    "JuliaMono-Regular.ttf",
    "JuliaMono-Bold.ttf",
    "JuliaMono-RegularItalic.ttf",
    "JuliaMono-BoldItalic.ttf",
    "NotoSansMonoCJKsc-Regular.otf",
    "NotoSansMonoCJKsc-Bold.otf",
)

EXAMPLE_LINES = (
    "fn main() -> void {",
    "    let answer = 42",
    '    console.print("\u00a7"(answer))',
    '    console.print("done")',
    "}",
)

TECTONIC_STUB = """\
#!/usr/bin/env bash
set -euo pipefail
outdir=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --outdir) outdir="$2"; shift 2 ;;
    *) shift ;;
  esac
done
[ -n "$outdir" ] || { echo "missing --outdir" >&2; exit 64; }
printf 'CANDIDATE-PDF\\n' > "$outdir/main.pdf"
: > "$outdir/main.log"
"""

PDFTOTEXT_STUB = """\
#!/usr/bin/env bash
set -euo pipefail
printf '%s\\n' "$*" >> "$STUB_PDFTEXT_LOG"
cat "$STUB_PDFTEXT_FILE"
"""

HYGIENE_STUB = """\
#!/usr/bin/env bash
set -euo pipefail
if [ -n "${STUB_HYGIENE_PDF:-}" ]; then
  actual="$(cat "$STUB_HYGIENE_PDF")"
  if [ "$actual" != "${STUB_HYGIENE_EXPECTED:-}" ]; then
    echo "hygiene gate observed the publication change before it ran" >&2
    exit 7
  fi
fi
exit "${STUB_HYGIENE_RC:-0}"
"""


class BuildPublicationGateTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory(prefix="paper00-build-test-")
        self.addCleanup(self.tmpdir.cleanup)
        base = Path(self.tmpdir.name)

        self.root = base / "proof"
        self.paper = self.root / "papers" / "00-introducing-faber"
        scripta = self.paper / "scripta"
        scripta.mkdir(parents=True)
        shutil.copy2(BUILD, scripta / "build")
        shutil.copy2(VERIFY, scripta / "verify-pdf-listings.py")
        (scripta / "build").chmod(0o755)

        self.examples = self.paper / "examples"
        self.examples.mkdir()
        (self.examples / "01_example.fab").write_text("\n".join(EXAMPLE_LINES) + "\n")

        fonts = self.root / "papers" / ".cache" / "fonts"
        fonts.mkdir(parents=True)
        for name in FONT_FILES:
            (fonts / name).write_text("")

        hygiene = self.root / "scripta" / "check-public-hygiene"
        hygiene.parent.mkdir()
        hygiene.write_text(HYGIENE_STUB)
        hygiene.chmod(0o755)

        self.bin = base / "bin"
        self.bin.mkdir()
        self._write_stub("tectonic", TECTONIC_STUB)
        self._write_stub("pdftotext", PDFTOTEXT_STUB)

        self.pdf_text = base / "pdftotext.txt"
        self.pdftotext_log = base / "pdftotext.log"
        self.published = self.paper / "00-introducing-faber.pdf"
        self.published.write_text("OLD-PDF\n")

    def _write_stub(self, name: str, body: str) -> None:
        path = self.bin / name
        path.write_text(body)
        path.chmod(0o755)

    def _pdftotext_output(self) -> str:
        blocks = []
        for example in sorted(self.examples.glob("*.fab")):
            lines = example.read_text(encoding="utf-8").splitlines()
            blocks.append("\n".join(f"{number}  {line}" for number, line in enumerate(lines, 1)))
        return "\n".join(blocks) + "\n"

    def _run_build(self, *, pdf_text: str | None = None, hygiene_rc: int = 0) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env.pop("BASH_ENV", None)
        env["PATH"] = str(self.bin) + os.pathsep + env.get("PATH", "")
        env["STUB_PDFTEXT_FILE"] = str(self.pdf_text)
        env["STUB_PDFTEXT_LOG"] = str(self.pdftotext_log)
        env["STUB_HYGIENE_PDF"] = str(self.published)
        env["STUB_HYGIENE_EXPECTED"] = self.published.read_text(encoding="utf-8").strip()
        env["STUB_HYGIENE_RC"] = str(hygiene_rc)
        self.pdf_text.write_text(pdf_text or self._pdftotext_output(), encoding="utf-8")
        return subprocess.run(
            ["bash", str(self.paper / "scripta" / "build"), "--skip-faber"],
            cwd=self.paper,
            env=env,
            capture_output=True,
            text=True,
        )

    def test_failed_listing_gate_keeps_published_pdf(self) -> None:
        result = self._run_build(pdf_text="not a listing\n")

        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.published.read_text(encoding="utf-8"), "OLD-PDF\n")
        invocation = self.pdftotext_log.read_text(encoding="utf-8")
        self.assertIn("main.pdf", invocation)
        self.assertNotIn(str(self.published), invocation)

    def test_failed_hygiene_gate_keeps_published_pdf(self) -> None:
        result = self._run_build(hygiene_rc=1)

        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.published.read_text(encoding="utf-8"), "OLD-PDF\n")

    def test_passing_gates_replace_published_pdf(self) -> None:
        result = self._run_build()

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.published.read_text(encoding="utf-8"), "CANDIDATE-PDF\n")


if __name__ == "__main__":
    unittest.main()
