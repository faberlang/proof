#!/usr/bin/env python3
"""Exercise publication ordering without requiring a TeX toolchain."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


BUILD = Path(__file__).with_name("build")
OLD = b"previously published PDF\n"
NEW = b"candidate PDF\n"


class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.paper = root / "papers" / "00-introducing-faber"
        (self.paper / "scripta").mkdir(parents=True)
        (self.paper / "examples").mkdir()
        shutil.copy(BUILD, self.paper / "scripta" / "build")
        fonts = root / "papers" / ".cache" / "fonts"
        fonts.mkdir(parents=True)
        for font in ("JuliaMono-Regular.ttf", "NotoSansMonoCJKsc-Regular.otf", "NotoSansMonoCJKsc-Bold.otf"):
            (fonts / font).touch()
        self.published = self.paper / "00-introducing-faber.pdf"
        self.published.write_bytes(OLD)
        self.bin = root / "bin"
        self.bin.mkdir()
        (root / "scripta").mkdir()
        self.executable(root / "scripta" / "check-public-hygiene", '''#!/bin/bash
[ "$(cat "$PUBLISHED")" = "previously published PDF" ] || exit 91
[ "${FAIL_GATE:-}" != hygiene ]
''')
        self.executable(self.bin / "tectonic", '''#!/bin/bash
while [ "$1" != --outdir ]; do shift; done
[ "${FAIL_GATE:-}" != compile ] || exit 42
printf 'candidate PDF\\n' > "$2/main.pdf"
case "${FAIL_GATE:-}" in
  glyph) echo 'Missing character: There is no glyph' > "$2/main.log" ;;
  reference) echo 'LaTeX Warning: Reference x undefined' > "$2/main.log" ;;
  *) : > "$2/main.log" ;;
esac
''')
        self.executable(self.bin / "pdftotext", "#!/bin/bash\nexit 0\n")
        self.executable(self.bin / "python3", '''#!/bin/bash
[ "$(cat "$PUBLISHED")" = "previously published PDF" ] || exit 92
[ "$2" != "$PUBLISHED" ] && [ "$(cat "$2")" = "candidate PDF" ] || exit 93
printf '%s\\n' "$*" > "$VERIFIER_ARGS"
[ "${FAIL_GATE:-}" != listing ]
''')
        self.executable(self.bin / "faber", '''#!/bin/bash
[ "${FAIL_GATE:-}" != faber ]
''')
        (self.paper / "examples" / "example.fab").touch()
        self.env = os.environ.copy()
        self.env.pop("BASH_ENV", None)
        self.env.update(PATH=str(self.bin) + os.pathsep + self.env["PATH"],
                        PUBLISHED=str(self.published), VERIFIER_ARGS=str(root / "args"),
                        FABER_BIN=str(self.bin / "faber"))

    @staticmethod
    def executable(path, contents):
        path.write_text(contents)
        path.chmod(0o755)

    def run_build(self, gate="", skip=False):
        env = dict(self.env, FAIL_GATE=gate)
        return subprocess.run([str(self.paper / "scripta" / "build")] +
                              (["--skip-faber"] if skip else []),
                              env=env, text=True, capture_output=True)

    def test_failed_gates_preserve_published_pdf(self):
        for gate in ("faber", "compile", "glyph", "reference", "listing", "hygiene"):
            with self.subTest(gate=gate):
                args = Path(self.env["VERIFIER_ARGS"])
                args.unlink(missing_ok=True)
                result = self.run_build(gate)
                self.assertEqual(args.exists(), gate in ("listing", "hygiene"))
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(self.published.read_bytes(), OLD)

    def test_success_verifies_candidate_then_publishes(self):
        result = self.run_build()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.published.read_bytes(), NEW)
        args = Path(self.env["VERIFIER_ARGS"]).read_text()
        self.assertIn("/main.pdf", args)
        self.assertIn("--faber " + self.env["FABER_BIN"], args)

    def test_skip_faber_still_verifies_candidate(self):
        result = self.run_build(skip=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.published.read_bytes(), NEW)
        self.assertNotIn("--faber", Path(self.env["VERIFIER_ARGS"]).read_text())


if __name__ == "__main__":
    unittest.main()
