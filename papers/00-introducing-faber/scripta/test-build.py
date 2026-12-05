#!/usr/bin/env python3
"""Regression tests for publishing only after the paper build gates pass."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


BUILD = Path(__file__).with_name("build")


class PublicationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.paper = root / "papers" / "00-introducing-faber"
        scripts = self.paper / "scripta"
        scripts.mkdir(parents=True)
        shutil.copy(BUILD, scripts / "build")
        (self.paper / "examples").mkdir()
        (self.paper / "examples" / "example.fab").write_text("example\n")
        self.published = self.paper / "00-introducing-faber.pdf"
        self.published.write_bytes(b"previous verified pdf")
        fonts = root / "papers" / ".cache" / "fonts"
        fonts.mkdir(parents=True)
        for font in ("JuliaMono-Regular.ttf", "NotoSansMonoCJKsc-Regular.otf", "NotoSansMonoCJKsc-Bold.otf"):
            (fonts / font).touch()
        bin_dir = root / "bin"
        bin_dir.mkdir()
        self.executable(bin_dir / "tectonic", '''#!/bin/sh
while [ "$1" != "--outdir" ]; do shift; done
printf 'new pdf' > "$2/main.pdf"
printf '%s' "${BUILD_LOG:-}" > "$2/main.log"
''')
        self.executable(bin_dir / "pdftotext", "#!/bin/sh\nexit 0\n")
        self.executable(bin_dir / "faber", "#!/bin/sh\nexit 0\n")
        (scripts / "verify-pdf-listings.py").write_text('''import os, pathlib, sys
pdf = pathlib.Path(sys.argv[1])
assert pdf.name == "main.pdf" and pdf.read_bytes() == b"new pdf"
assert pathlib.Path(os.environ["PUBLISHED"]).read_bytes() == b"previous verified pdf"
assert ("--faber" in sys.argv) == (os.environ.get("EXPECT_FABER") == "1")
if os.environ.get("FAIL_GATE") == "listing":
    print("listing gate rejected", file=sys.stderr)
    sys.exit(1)
''')
        hygiene = root / "scripta" / "check-public-hygiene"
        hygiene.parent.mkdir()
        self.executable(hygiene, '''#!/bin/sh
[ "$(cat "$PUBLISHED")" = 'previous verified pdf' ] || exit 1
if [ "${FAIL_GATE:-}" = hygiene ]; then echo 'hygiene gate rejected' >&2; exit 1; fi
''')
        self.env = dict(os.environ, BASH_ENV="", PATH=f"{bin_dir}:{os.environ['PATH']}", PUBLISHED=str(self.published), FABER_BIN=str(bin_dir / "faber"))

    @staticmethod
    def executable(path, text):
        path.write_text(text)
        path.chmod(0o755)

    def run_build(self, *args, **env):
        return subprocess.run([str(self.paper / "scripta" / "build"), *args], env={**self.env, **env}, capture_output=True, text=True)

    def test_failed_gates_preserve_publication(self):
        for args, env, diagnostic in ((("--skip-faber",), {"FAIL_GATE": "listing"}, "listing gate rejected"),
                                      ((), {"FAIL_GATE": "listing", "EXPECT_FABER": "1"}, "listing gate rejected"),
                                      (("--skip-faber",), {"FAIL_GATE": "hygiene"}, "hygiene gate rejected"),
                                      (("--skip-faber",), {"BUILD_LOG": "Missing character: There is no glyph"}, "missing Unicode/CJK glyph"),
                                      (("--skip-faber",), {"BUILD_LOG": "LaTeX Warning: Reference x undefined"}, "undefined citation or cross-reference")):
            with self.subTest(env=env):
                result = self.run_build(*args, **env)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn(diagnostic, result.stderr)
                self.assertEqual(self.published.read_bytes(), b"previous verified pdf")

    def test_success_publishes_verified_pdf(self):
        for args in (("--skip-faber",), ()):
            with self.subTest(args=args):
                self.published.write_bytes(b"previous verified pdf")
                result = self.run_build(*args, EXPECT_FABER="0" if args else "1")
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(self.published.read_bytes(), b"new pdf")


if __name__ == "__main__":
    unittest.main()
