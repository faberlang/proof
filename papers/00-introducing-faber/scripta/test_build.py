import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class PublicationTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.paper = root / 'papers' / '00-introducing-faber'
        scripts = self.paper / 'scripta'
        scripts.mkdir(parents=True)
        shutil.copy(Path(__file__).with_name('build'), scripts / 'build')
        (self.paper / 'examples').mkdir()
        (self.paper / 'examples' / 'sample.fab').write_text('example')
        fonts = root / 'papers' / '.cache' / 'fonts'
        fonts.mkdir(parents=True)
        for name in ('JuliaMono-Regular.ttf', 'NotoSansMonoCJKsc-Regular.otf',
                     'NotoSansMonoCJKsc-Bold.otf'):
            (fonts / name).touch()
        self.published = self.paper / '00-introducing-faber.pdf'
        self.published.write_bytes(b'old pdf')
        self.bin = root / 'bin'
        self.bin.mkdir()
        self.stub(self.bin / 'tectonic', '''#!/bin/bash
while [ "$1" != --outdir ]; do shift; done
printf 'candidate pdf' > "$2/main.pdf"
printf '%s' "${LOG_TEXT:-}" > "$2/main.log"
''')
        self.stub(self.bin / 'pdftotext', '#!/bin/sh\nexit 0\n')
        self.stub(self.bin / 'faber', '#!/bin/sh\nexit 0\n')
        self.stub(scripts / 'verify-pdf-listings.py', '''import os, pathlib, sys
pdf = pathlib.Path(sys.argv[1])
assert pdf.name == 'main.pdf' and pdf.read_bytes() == b'candidate pdf'
assert pathlib.Path(os.environ['PUBLISHED']).read_bytes() == b'old pdf'
if os.environ.get('FAIL_GATE') == 'listing':
    print('listing rejected', file=sys.stderr)
    sys.exit(1)
''')
        hygiene = root / 'scripta' / 'check-public-hygiene'
        hygiene.parent.mkdir()
        self.stub(hygiene, '''#!/bin/bash
[ "$(cat "$PUBLISHED")" = 'old pdf' ] || exit 2
if [ "${FAIL_GATE:-}" = hygiene ]; then echo 'hygiene rejected' >&2; exit 1; fi
''')
        self.env = dict(os.environ, PATH=str(self.bin) + os.pathsep + os.environ['PATH'],
                        PUBLISHED=str(self.published), BASH_ENV='')

    @staticmethod
    def stub(path, contents):
        path.write_text(contents)
        path.chmod(0o755)

    def build(self, skip=True, **env):
        args = [str(self.paper / 'scripta' / 'build')]
        if skip:
            args.append('--skip-faber')
        return subprocess.run(args,
                              env=dict(self.env, **env), capture_output=True, text=True)

    def test_failed_gates_preserve_published_pdf(self):
        for env, message in (({'FAIL_GATE': 'listing'}, 'listing rejected'),
                             ({'FAIL_GATE': 'hygiene'}, 'hygiene rejected'),
                             ({'LOG_TEXT': 'Missing character: There is no glyph'}, 'missing Unicode'),
                             ({'LOG_TEXT': 'LaTeX Warning: Reference x undefined'}, 'undefined citation')):
            with self.subTest(env=env):
                result = self.build(**env)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn(message, result.stderr)
                self.assertEqual(self.published.read_bytes(), b'old pdf')

    def test_success_publishes_verified_candidate(self):
        result = self.build()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.published.read_bytes(), b'candidate pdf')

    def test_full_mode_verifies_candidate(self):
        result = self.build(skip=False, FABER_BIN=str(self.bin / 'faber'))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.published.read_bytes(), b'candidate pdf')


if __name__ == '__main__':
    unittest.main()
