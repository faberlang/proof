import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


BUILD = Path(__file__).with_name("build")


class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.paper = self.root / "papers/00-introducing-faber"
        (self.paper / "scripta").mkdir(parents=True)
        (self.paper / "examples").mkdir()
        (self.paper / "examples/example.fab").touch()
        (self.root / "scripta").mkdir()
        fonts = self.root / "papers/.cache/fonts"
        fonts.mkdir(parents=True)
        for name in ("JuliaMono-Regular.ttf", "NotoSansMonoCJKsc-Regular.otf", "NotoSansMonoCJKsc-Bold.otf"):
            (fonts / name).touch()
        shutil.copy(BUILD, self.paper / "scripta/build")
        self.published = self.paper / "00-introducing-faber.pdf"
        self.published.write_bytes(b"old verified PDF")
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.script(self.bin / "tectonic", '''
while [ "$1" != "--outdir" ]; do shift; done
printf 'candidate PDF' > "$2/main.pdf"
printf '%s' "${BUILD_LOG:-}" > "$2/main.log"
''')
        self.script(self.bin / "pdftotext", "exit 0\n")
        self.script(self.bin / "faber", "exit 0\n")
        self.script(self.root / "scripta/check-public-hygiene", '''
[ "$(cat "$PUBLICATION")" = 'old verified PDF' ] || exit 91
exit "${HYGIENE_FAIL:-0}"
''')
        (self.paper / "scripta/verify-pdf-listings.py").write_text('''
import os, pathlib, sys
pdf = pathlib.Path(sys.argv[1])
assert pdf.name == "main.pdf" and pdf.read_bytes() == b"candidate PDF"
assert pathlib.Path(os.environ["PUBLICATION"]).read_bytes() == b"old verified PDF"
assert ("--faber" in sys.argv) == (os.environ.get("EXPECT_FABER") == "1")
sys.exit(int(os.environ.get("VERIFY_FAIL", "0")))
''')

    def script(self, path, body):
        path.write_text("#!/bin/sh\n" + body)
        path.chmod(0o755)

    def run_build(self, *, skip=False, **env):
        environ = os.environ.copy()
        environ.pop("BASH_ENV", None)
        environ.update(PATH=str(self.bin) + os.pathsep + environ["PATH"],
                       PUBLICATION=str(self.published), FABER_BIN=str(self.bin / "faber"),
                       EXPECT_FABER="0" if skip else "1", **env)
        return subprocess.run([str(self.paper / "scripta/build")] + (["--skip-faber"] if skip else []),
                              env=environ, capture_output=True, text=True)

    def test_verifier_failure_preserves_publication(self):
        for skip in (False, True):
            with self.subTest(skip=skip):
                result = self.run_build(skip=skip, VERIFY_FAIL="7")
                self.assertEqual(result.returncode, 7, result.stderr)
                self.assertEqual(self.published.read_bytes(), b"old verified PDF")

    def test_hygiene_failure_preserves_publication(self):
        result = self.run_build(HYGIENE_FAIL="8")
        self.assertEqual(result.returncode, 8, result.stderr)
        self.assertEqual(self.published.read_bytes(), b"old verified PDF")

    def test_log_failure_preserves_publication(self):
        for log in ("Missing character: There is no X", "LaTeX Warning: Reference x undefined"):
            with self.subTest(log=log):
                result = self.run_build(BUILD_LOG=log)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(self.published.read_bytes(), b"old verified PDF")

    def test_success_publishes_candidate(self):
        for skip in (False, True):
            with self.subTest(skip=skip):
                self.published.write_bytes(b"old verified PDF")
                result = self.run_build(skip=skip)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(self.published.read_bytes(), b"candidate PDF")


if __name__ == "__main__":
    unittest.main()
