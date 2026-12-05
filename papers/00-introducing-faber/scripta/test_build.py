import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


BUILD = Path(__file__).with_name('build')


class PublicationGateTest(unittest.TestCase):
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
        for name in ('JuliaMono-Regular.ttf', 'NotoSansMonoCJKsc-Regular.otf', 'NotoSansMonoCJKsc-Bold.otf'):
            (fonts / name).touch()
        self.published = self.paper / '00-introducing-faber.pdf'
        self.published.write_bytes(b'old published pdf')
        self.bin = root / 'bin'
        self.bin.mkdir()
        self.script(self.bin / 'tectonic', '''#!/bin/bash
while [ "$1" != --outdir ]; do shift; done
mkdir -p "$2"
printf 'candidate pdf' > "$2/main.pdf"
printf '%s' "${LOG_CONTENT:-}" > "$2/main.log"
''')
        self.script(self.bin / 'pdftotext', '#!/bin/sh\nexit 0\n')
        self.script(self.paper / 'scripta' / 'verify-pdf-listings.py', '''import os, pathlib, sys
pdf = pathlib.Path(sys.argv[1])
assert pdf.name == 'main.pdf' and pdf.read_bytes() == b'candidate pdf'
assert pathlib.Path(os.environ['PUBLISHED']).read_bytes() == b'old published pdf'
assert ('--faber' in sys.argv) == (os.environ.get('EXPECT_FABER') == '1')
if os.environ.get('FAIL_GATE') == 'listing': sys.exit(1)
''')
        self.script(root / 'scripta' / 'check-public-hygiene', '''#!/bin/sh
[ "$(cat "$PUBLISHED")" = 'old published pdf' ] || exit 2
[ "$FAIL_GATE" != hygiene ]
''')
        self.script(self.bin / 'faber', '#!/bin/sh\nexit 0\n')
        self.env = dict(os.environ, BASH_ENV='', PATH=str(self.bin) + os.pathsep + os.environ['PATH'],
                        PUBLISHED=str(self.published), FAIL_GATE='', EXPECT_FABER='0')

    @staticmethod
    def script(path, content):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        path.chmod(0o755)

    def run_build(self, *args, **env):
        return subprocess.run([str(self.paper / 'scripta' / 'build'), *args],
                              env={**self.env, **env}, capture_output=True, text=True)

    def test_failing_gates_preserve_published_pdf(self):
        for env in ({'FAIL_GATE': 'listing'}, {'FAIL_GATE': 'hygiene'},
                    {'LOG_CONTENT': 'Missing character: There is no glyph'},
                    {'LOG_CONTENT': 'LaTeX Warning: Reference x undefined'}):
            with self.subTest(env=env):
                result = self.run_build('--skip-faber', **env)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(self.published.read_bytes(), b'old published pdf')

    def test_success_publishes_verified_candidate(self):
        result = self.run_build('--skip-faber')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.published.read_bytes(), b'candidate pdf')

    def test_faber_mode_verifies_candidate(self):
        (self.paper / 'examples' / 'example.fab').touch()
        result = self.run_build(FABER_BIN=str(self.bin / 'faber'), EXPECT_FABER='1')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.published.read_bytes(), b'candidate pdf')


if __name__ == '__main__':
    unittest.main()
