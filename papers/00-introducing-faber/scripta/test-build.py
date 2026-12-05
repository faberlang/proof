#!/usr/bin/env python3
"""Exercise publication ordering with isolated compiler and gate substitutes."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

BUILD = Path(__file__).with_name("build")


class BuildPublicationTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.paper = root / "papers" / "00-introducing-faber"
        scripts = self.paper / "scripta"
        scripts.mkdir(parents=True)
        shutil.copy2(BUILD, scripts / "build")
        (self.paper / "examples").mkdir()
        (self.paper / "examples" / "example.fab").write_text("example\n")
        self.published = self.paper / "00-introducing-faber.pdf"
        self.published.write_bytes(b"previous PDF")
        fonts = root / "papers" / ".cache" / "fonts"
        fonts.mkdir(parents=True)
        for name in ("JuliaMono-Regular.ttf", "NotoSansMonoCJKsc-Regular.otf", "NotoSansMonoCJKsc-Bold.otf"):
            (fonts / name).touch()
        self.bin = root / "bin"
        self.bin.mkdir()
        self.executable(self.bin / "tectonic", '''#!/bin/sh
while [ "$1" != "--outdir" ]; do shift; done
mkdir -p "$2"
printf 'new PDF' > "$2/main.pdf"
case "$FAIL_GATE" in
  glyph) echo 'Missing character: There is no glyph' > "$2/main.log" ;;
  reference) echo 'LaTeX Warning: Reference x undefined' > "$2/main.log" ;;
  *) : > "$2/main.log" ;;
esac
''')
        self.executable(self.bin / "pdftotext", "#!/bin/sh\nexit 0\n")
        self.executable(self.bin / "faber", "#!/bin/sh\nexit 0\n")
        (scripts / "verify-pdf-listings.py").write_text('''import os, pathlib, sys
pdf = pathlib.Path(sys.argv[1])
published = pathlib.Path(os.environ["PUBLISHED"])
assert pdf != published and pdf.name == "main.pdf"
assert pdf.read_bytes() == b"new PDF"
assert published.read_bytes() == b"previous PDF"
assert ("--faber" in sys.argv) == (os.environ["EXPECT_FABER"] == "1")
pathlib.Path(os.environ["MARKER"]).touch()
if os.environ["FAIL_GATE"] == "listing": sys.exit(1)
''')
        hygiene = root / "scripta" / "check-public-hygiene"
        hygiene.parent.mkdir()
        self.executable(hygiene, '''#!/bin/sh
[ -f "$MARKER" ] || exit 2
[ "$(cat "$PUBLISHED")" = 'previous PDF' ] || exit 3
[ "$FAIL_GATE" != hygiene ]
''')
        self.env = dict(os.environ, PATH=f"{self.bin}{os.pathsep}{os.environ['PATH']}",
                        BASH_ENV="", FABER_BIN=str(self.bin / "faber"), PUBLISHED=str(self.published),
                        MARKER=str(root / "verified"))

    @staticmethod
    def executable(path, content):
        path.write_text(content)
        path.chmod(0o755)

    def run_build(self, gate, skip):
        Path(self.env["MARKER"]).unlink(missing_ok=True)
        env = dict(self.env, FAIL_GATE=gate, EXPECT_FABER=str(int(not skip)))
        args = [str(self.paper / "scripta" / "build")]
        if skip:
            args.append("--skip-faber")
        return subprocess.run(args, env=env, capture_output=True, text=True)

    def test_failed_gates_preserve_previous_pdf(self):
        for gate in ("glyph", "reference", "listing", "hygiene"):
            with self.subTest(gate=gate):
                result = self.run_build(gate, skip=True)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(self.published.read_bytes(), b"previous PDF")
                self.assertEqual(Path(self.env["MARKER"]).exists(), gate in ("listing", "hygiene"))

    def test_success_publishes_after_gates_in_both_modes(self):
        for skip in (True, False):
            with self.subTest(skip=skip):
                self.published.write_bytes(b"previous PDF")
                result = self.run_build("", skip=skip)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(self.published.read_bytes(), b"new PDF")


if __name__ == "__main__":
    unittest.main()
