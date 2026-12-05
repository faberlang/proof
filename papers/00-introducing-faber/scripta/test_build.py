import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

BUILD = Path(__file__).with_name('build')
OLD = b'previous verified PDF\n'
NEW = b'candidate PDF\n'


class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.paper = root / 'proof/papers/00-introducing-faber'
        scripts = self.paper / 'scripta'
        scripts.mkdir(parents=True)
        shutil.copy(BUILD, scripts / 'build')
        fonts = self.paper.parent / '.cache/fonts'
        fonts.mkdir(parents=True)
        for name in ('JuliaMono-Regular.ttf', 'NotoSansMonoCJKsc-Regular.otf',
                     'NotoSansMonoCJKsc-Bold.otf'):
            (fonts / name).touch()
        (self.paper / 'examples').mkdir()
        (self.paper / 'examples/example.fab').write_text('example\n')
        self.published = self.paper / '00-introducing-faber.pdf'
        self.published.write_bytes(OLD)
        bin_dir = root / 'bin'
        bin_dir.mkdir()
        self.stub(bin_dir / 'tectonic', '''#!/bin/bash
while [ "$1" != "--outdir" ]; do shift; done
printf 'candidate PDF\\n' > "$2/main.pdf"
printf '%s' "${LOG_CONTENT:-}" > "$2/main.log"
''')
        self.stub(bin_dir / 'pdftotext', '#!/bin/sh\nexit 0\n')
        self.stub(bin_dir / 'faber', '#!/bin/sh\nexit 0\n')
        self.stub(scripts / 'verify-pdf-listings.py', '''import os, pathlib, sys
pdf = pathlib.Path(sys.argv[1])
assert pdf.name == 'main.pdf' and pdf.read_bytes() == b'candidate PDF\\n'
assert pathlib.Path(os.environ['PUBLISHED']).read_bytes() == b'previous verified PDF\\n'
assert ('--faber' in sys.argv) == (os.environ.get('EXPECT_FABER') == '1')
if os.environ.get('FAIL_GATE') == 'listing':
    print('listing rejected', file=sys.stderr)
    sys.exit(1)
''')
        self.stub(root / 'proof/scripta/check-public-hygiene', '''#!/bin/sh
[ "$(cat "$PUBLISHED")" = 'previous verified PDF' ] || exit 1
if [ "${FAIL_GATE:-}" = hygiene ]; then echo "hygiene rejected" >&2; exit 1; fi
''')
        self.env = dict(os.environ, PATH=str(bin_dir) + os.pathsep + os.environ['PATH'],
                        PUBLISHED=str(self.published), FABER_BIN=str(bin_dir / 'faber'), BASH_ENV='')

    @staticmethod
    def stub(path, text):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        path.chmod(0o755)

    def run_build(self, *args, **env):
        return subprocess.run([str(self.paper / 'scripta/build'), *args],
                              env=dict(self.env, **env), capture_output=True, text=True)

    def test_failed_gates_preserve_previous_pdf(self):
        for gate in ('listing', 'hygiene'):
            for args in ((), ('--skip-faber',)):
                with self.subTest(gate=gate, args=args):
                    result = self.run_build(*args, FAIL_GATE=gate,
                                            EXPECT_FABER='0' if args else '1')
                    self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertIn(gate + " rejected", result.stderr)
                    self.assertEqual(self.published.read_bytes(), OLD)

    def test_log_audits_preserve_previous_pdf(self):
        for log in ('Missing character: There is no glyph',
                    'LaTeX Warning: Reference foo undefined'):
            with self.subTest(log=log):
                result = self.run_build('--skip-faber', LOG_CONTENT=log)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn(log, result.stderr)
                self.assertEqual(self.published.read_bytes(), OLD)

    def test_success_publishes_verified_candidate(self):
        for args in ((), ('--skip-faber',)):
            with self.subTest(args=args):
                self.published.write_bytes(OLD)
                result = self.run_build(*args, EXPECT_FABER='0' if args else '1')
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(self.published.read_bytes(), NEW)


if __name__ == '__main__':
    unittest.main()
