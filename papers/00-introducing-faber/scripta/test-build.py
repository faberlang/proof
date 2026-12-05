#!/usr/bin/env python3
"""Regression tests for paper 00's publication gates."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


BUILD = Path(__file__).with_name("build")


class PublicationGatesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        paper = root / "papers" / "00-introducing-faber"
        scripts = paper / "scripta"
        scripts.mkdir(parents=True)
        shutil.copy2(BUILD, scripts / "build")
        (paper / "examples").mkdir()
        (paper / "examples" / "example.fab").write_text("example")
        self.published = paper / "00-introducing-faber.pdf"
        self.published.write_bytes(b"previous verified PDF")
        fonts = root / "papers" / ".cache" / "fonts"
        fonts.mkdir(parents=True)
        for font in ("JuliaMono-Regular.ttf", "NotoSansMonoCJKsc-Regular.otf", "NotoSansMonoCJKsc-Bold.otf"):
            (fonts / font).touch()
        self.events = root / "events"
        self.bin = root / "bin"
        self.bin.mkdir()
        self.stub("tectonic", '''
while [ "$1" != "--outdir" ]; do shift; done
out=$2
printf 'new PDF' > "$out/main.pdf"
printf '%s' "${LOG_CONTENT:-}" > "$out/main.log"
[ "${FAIL_GATE:-}" != compile ]
''')
        self.stub("pdftotext", "exit 0\n")
        self.stub("faber", '''
[ "${FAIL_GATE:-}" != example ]
''')
        (scripts / "verify-pdf-listings.py").write_text('''
import os, pathlib, sys
pdf = pathlib.Path(sys.argv[1])
assert pdf.name == "main.pdf" and pdf.read_bytes() == b"new PDF"
assert ("--faber" in sys.argv) == (os.environ["EXPECT_FABER"] == "1")
with open(os.environ["EVENTS"], "a") as f: f.write("listing\\n")
if os.environ.get("FAIL_GATE") == "listing": sys.exit(1)
''')
        hygiene = root / "scripta" / "check-public-hygiene"
        hygiene.parent.mkdir()
        hygiene.write_text('''#!/bin/bash
set -eu
[ "$(cat "$PUBLISHED")" = "previous verified PDF" ]
echo hygiene >> "$EVENTS"
[ "${FAIL_GATE:-}" != hygiene ]
''')
        hygiene.chmod(0o755)
        self.build = scripts / "build"

    def stub(self, name, body):
        path = self.bin / name
        path.write_text("#!/bin/bash\nset -eu\n" + body)
        path.chmod(0o755)

    def run_build(self, gate="", skip=False, log=""):
        env = os.environ.copy()
        env.pop("BASH_ENV", None)
        env.update(PATH=str(self.bin) + os.pathsep + env["PATH"],
                   FABER_BIN=str(self.bin / "faber"), FAIL_GATE=gate,
                   EXPECT_FABER="0" if skip else "1", LOG_CONTENT=log,
                   EVENTS=str(self.events), PUBLISHED=str(self.published))
        return subprocess.run([str(self.build)] + (["--skip-faber"] if skip else []),
                              env=env, capture_output=True, text=True)

    def test_listing_failure_preserves_published_pdf(self):
        for skip in (False, True):
            with self.subTest(skip=skip):
                self.events.unlink(missing_ok=True)
                result = self.run_build("listing", skip)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(self.published.read_bytes(), b"previous verified PDF")
                self.assertEqual(self.events.read_text(), "listing\n")

    def test_hygiene_failure_preserves_published_pdf(self):
        result = self.run_build("hygiene")
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.published.read_bytes(), b"previous verified PDF")
        self.assertEqual(self.events.read_text(), "listing\nhygiene\n")

    def test_earlier_failures_preserve_published_pdf(self):
        for gate, log in (("example", ""), ("compile", ""),
                          ("", "Missing character: There is no glyph"),
                          ("", "LaTeX Warning: Reference foo undefined")):
            with self.subTest(gate=gate, log=log):
                result = self.run_build(gate, log=log)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(self.published.read_bytes(), b"previous verified PDF")
                self.assertFalse(self.events.exists())

    def test_success_publishes_after_gates(self):
        for skip in (False, True):
            with self.subTest(skip=skip):
                self.published.write_bytes(b"previous verified PDF")
                self.events.unlink(missing_ok=True)
                result = self.run_build(skip=skip)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(self.events.read_text(), "listing\nhygiene\n")
                self.assertEqual(self.published.read_bytes(), b"new PDF")


if __name__ == "__main__":
    unittest.main()
