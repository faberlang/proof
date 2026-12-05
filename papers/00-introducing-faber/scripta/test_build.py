import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


BUILD = Path(__file__).with_name('build')


class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.paper = root / 'papers' / '00-introducing-faber'
        (self.paper / 'scripta').mkdir(parents=True)
        (self.paper / 'examples').mkdir()
        (self.paper / 'examples' / 'sample.fab').write_text('example')
        shutil.copy(BUILD, self.paper / 'scripta' / 'build')
        fonts = root / 'papers' / '.cache' / 'fonts'
        fonts.mkdir(parents=True)
        for name in ('JuliaMono-Regular.ttf', 'NotoSansMonoCJKsc-Regular.otf',
                     'NotoSansMonoCJKsc-Bold.otf'):
            (fonts / name).touch()
        self.published = self.paper / '00-introducing-faber.pdf'
        self.published.write_bytes(b'old verified pdf')
        self.bin = root / 'bin'
        self.bin.mkdir()
        self.stub('tectonic', '''#!/bin/bash
while [ "$1" != "--outdir" ]; do shift; done
printf 'candidate pdf' > "$2/main.pdf"
printf '%s' "${LOG_CONTENT:-}" > "$2/main.log"
''')
        self.stub('pdftotext', '#!/bin/sh\nexit 0\n')
        self.stub('faber', '#!/bin/sh\nexit 0\n')
        verifier = self.paper / 'scripta' / 'verify-pdf-listings.py'
        verifier.write_text('''import os, pathlib, sys
p = pathlib.Path(sys.argv[1])
assert p.name == "main.pdf" and p.read_bytes() == b"candidate pdf"
assert pathlib.Path(os.environ["PUBLISHED"]).read_bytes() == b"old verified pdf"
assert ("--faber" in sys.argv) == (os.environ.get("EXPECT_FABER") == "1")
sys.exit(int(os.environ.get("LISTING_FAIL", "0")))
''')
        hygiene = root / 'scripta' / 'check-public-hygiene'
        hygiene.parent.mkdir()
        hygiene.write_text('''#!/bin/sh
[ "$(cat "$PUBLISHED")" = 'old verified pdf' ] || exit 2
exit "${HYGIENE_FAIL:-0}"
''')
        hygiene.chmod(0o755)
        self.env = os.environ.copy()
        self.env.pop('BASH_ENV', None)
        self.env.update(PATH=str(self.bin) + os.pathsep + os.environ['PATH'],
                        PUBLISHED=str(self.published))

    def stub(self, name, contents):
        path = self.bin / name
        path.write_text(contents)
        path.chmod(0o755)

    def run_build(self, skip_faber=True, **env):
        args = [str(self.paper / 'scripta' / 'build')]
        if skip_faber:
            args.append('--skip-faber')
        return subprocess.run(args,
                              env={**self.env, **env}, capture_output=True, text=True)

    def test_success_publishes_candidate_after_gates(self):
        result = self.run_build()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.published.read_bytes(), b'candidate pdf')

    def test_faber_mode_verifies_candidate(self):
        result = self.run_build(skip_faber=False, EXPECT_FABER='1',
                                FABER_BIN=str(self.bin / 'faber'))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.published.read_bytes(), b'candidate pdf')

    def test_failed_gates_preserve_previous_pdf(self):
        for env in ({'LISTING_FAIL': '1'}, {'HYGIENE_FAIL': '1'},
                    {'LOG_CONTENT': 'Missing character: There is no glyph'},
                    {'LOG_CONTENT': 'LaTeX Warning: Reference x undefined'}):
            with self.subTest(env=env):
                result = self.run_build(**env)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(self.published.read_bytes(), b'old verified pdf')


if __name__ == '__main__':
    unittest.main()
