import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


BUILD = Path(__file__).with_name('build')
OLD = b'previously published pdf\n'
NEW = b'candidate pdf\n'


class PublicationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.paper = root / 'papers' / '00-introducing-faber'
        (self.paper / 'scripta').mkdir(parents=True)
        (self.paper / 'examples').mkdir()
        shutil.copy(BUILD, self.paper / 'scripta' / 'build')
        fonts = root / 'papers' / '.cache' / 'fonts'
        fonts.mkdir(parents=True)
        for font in ('JuliaMono-Regular.ttf', 'NotoSansMonoCJKsc-Regular.otf', 'NotoSansMonoCJKsc-Bold.otf'):
            (fonts / font).touch()
        self.published = self.paper / '00-introducing-faber.pdf'
        self.published.write_bytes(OLD)
        self.bin = root / 'bin'
        self.bin.mkdir()
        self.script(self.bin / 'tectonic', '''
while [ "$1" != "--outdir" ]; do shift; done
printf 'candidate pdf\\n' > "$2/main.pdf"
printf '%s\\n' "${LOG_CONTENT:-clean}" > "$2/main.log"
''')
        self.script(self.bin / 'pdftotext', 'exit 0\n')
        self.script(self.bin / 'faber', 'exit 0\n')
        # The verifier must receive the candidate, while publication remains untouched.
        (self.paper / 'scripta' / 'verify-pdf-listings.py').write_text('''
import os, pathlib, sys
candidate = pathlib.Path(sys.argv[1])
assert candidate.name == "main.pdf"
assert candidate.read_bytes() == b"candidate pdf\\n"
assert pathlib.Path(os.environ["PUBLISHED"]).read_bytes() == b"previously published pdf\\n"
assert ("--faber" in sys.argv) == (os.environ.get("EXPECT_FABER") == "1")
if os.environ.get("FAIL_GATE") == "listing":
    print("injected listing failure", file=sys.stderr)
    sys.exit(1)
''')
        (root / 'scripta').mkdir()
        self.script(root / 'scripta' / 'check-public-hygiene', '''
[ "$(cat "$PUBLISHED")" = 'previously published pdf' ] || exit 2
if [ "${FAIL_GATE:-}" = hygiene ]; then echo "injected hygiene failure" >&2; exit 1; fi
''')
        self.env = dict(os.environ, BASH_ENV='', PATH=f'{self.bin}:' + os.environ['PATH'],
                        PUBLISHED=str(self.published), FABER_BIN=str(self.bin / 'faber'))

    def script(self, path, content):
        path.write_text('#!/bin/sh\n' + content)
        path.chmod(0o755)

    def run_build(self, *args, **env):
        return subprocess.run([str(self.paper / 'scripta' / 'build'), *args],
                              env=dict(self.env, **env), capture_output=True, text=True)

    def test_failed_gates_preserve_published_pdf(self):
        for gate in ('listing', 'hygiene'):
            with self.subTest(gate=gate):
                result = self.run_build('--skip-faber', FAIL_GATE=gate)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn(f"injected {gate} failure", result.stderr)
                self.assertEqual(self.published.read_bytes(), OLD)
        for warning in ('Missing character: There is no glyph', 'LaTeX Warning: Reference foo undefined'):
            with self.subTest(warning=warning):
                result = self.run_build('--skip-faber', LOG_CONTENT=warning)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn(warning, result.stderr)
                self.assertEqual(self.published.read_bytes(), OLD)

    def test_success_publishes_candidate(self):
        result = self.run_build('--skip-faber')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.published.read_bytes(), NEW)

    def test_faber_verification_uses_candidate(self):
        (self.paper / 'examples' / 'example.fab').write_text('example')
        result = self.run_build(EXPECT_FABER='1')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.published.read_bytes(), NEW)


if __name__ == '__main__':
    unittest.main()
