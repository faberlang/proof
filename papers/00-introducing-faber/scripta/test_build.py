#!/usr/bin/env python3
"""Exercise publication ordering without a TeX installation."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

BUILD = Path(__file__).with_name("build")


class PublicationTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.paper = root / "papers" / "00-introducing-faber"
        scripts = self.paper / "scripta"
        scripts.mkdir(parents=True)
        shutil.copy(BUILD, scripts / "build")
        (self.paper / "examples").mkdir()
        (self.paper / "examples" / "example.fab").write_text("example")
        fonts = root / "papers" / ".cache" / "fonts"
        fonts.mkdir(parents=True)
        for font in ("JuliaMono-Regular.ttf", "NotoSansMonoCJKsc-Regular.otf", "NotoSansMonoCJKsc-Bold.otf"):
            (fonts / font).touch()
        self.published = self.paper / "00-introducing-faber.pdf"
        self.published.write_bytes(b"previous verified pdf")
        bins = root / "bin"
        bins.mkdir()
        self.executable(bins / "tectonic", '''#!/bin/sh
while [ "$1" != "--outdir" ]; do shift; done
printf 'candidate pdf' > "$2/main.pdf"
printf '%s' "${TEX_LOG:-}" > "$2/main.log"
''')
        self.executable(bins / "pdftotext", "#!/bin/sh\nexit 0\n")
        self.executable(bins / "faber", "#!/bin/sh\nexit 0\n")
        (scripts / "verify-pdf-listings.py").write_text('''import os, pathlib, sys
pdf = pathlib.Path(sys.argv[1])
assert pdf.name == "main.pdf" and pdf.read_bytes() == b"candidate pdf"
assert pathlib.Path(os.environ["PUBLISHED"]).read_bytes() == b"previous verified pdf"
assert ("--faber" in sys.argv) == (os.environ.get("EXPECT_FABER") == "1")
if os.environ.get("FAIL_GATE") == "listing": sys.exit(1)
''')
        hygiene = root / "scripta" / "check-public-hygiene"
        hygiene.parent.mkdir()
        self.executable(hygiene, '''#!/bin/sh
[ "$(cat "$PUBLISHED")" = 'previous verified pdf' ] || exit 1
[ "${FAIL_GATE:-}" != hygiene ]
''')
        self.env = os.environ.copy()
        self.env.pop("BASH_ENV", None)
        self.env.update(PATH=str(bins) + os.pathsep + self.env["PATH"],
                        FABER_BIN=str(bins / "faber"), PUBLISHED=str(self.published))

    @staticmethod
    def executable(path, content):
        path.write_text(content)
        path.chmod(0o755)

    def run_build(self, *args, **env):
        return subprocess.run([str(self.paper / "scripta" / "build"), *args],
                              env={**self.env, **env}, capture_output=True, text=True)

    def test_gate_failures_preserve_published_pdf(self):
        for gate in ("listing", "hygiene"):
            with self.subTest(gate=gate):
                result = self.run_build(FAIL_GATE=gate, EXPECT_FABER="1")
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(self.published.read_bytes(), b"previous verified pdf")

    def test_log_audits_preserve_published_pdf(self):
        for log in ("Missing character: There is no glyph", "LaTeX Warning: Reference x undefined"):
            with self.subTest(log=log):
                result = self.run_build(TEX_LOG=log)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(self.published.read_bytes(), b"previous verified pdf")

    def test_success_publishes_candidate_in_both_modes(self):
        for args, expect in (((), "1"), (("--skip-faber",), "0")):
            with self.subTest(args=args):
                self.published.write_bytes(b"previous verified pdf")
                result = self.run_build(*args, EXPECT_FABER=expect)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(self.published.read_bytes(), b"candidate pdf")


if __name__ == "__main__":
    unittest.main()
