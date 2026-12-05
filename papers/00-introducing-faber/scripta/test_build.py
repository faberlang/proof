import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


BUILD = Path(__file__).with_name('build')
OLD = b'previous published PDF\n'
NEW = b'candidate PDF\n'


class PublicationGateTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.paper = root / 'papers' / '00-introducing-faber'
        (self.paper / 'scripta').mkdir(parents=True)
        (self.paper / 'examples').mkdir()
        (self.paper / 'examples' / 'example.fab').touch()
        shutil.copy2(BUILD, self.paper / 'scripta' / 'build')
        fonts = root / 'papers' / '.cache' / 'fonts'
        fonts.mkdir(parents=True)
        for name in ('JuliaMono-Regular.ttf', 'NotoSansMonoCJKsc-Regular.otf',
                     'NotoSansMonoCJKsc-Bold.otf'):
            (fonts / name).touch()
        self.published = self.paper / '00-introducing-faber.pdf'
        self.published.write_bytes(OLD)
        self.bin = root / 'bin'
        self.bin.mkdir()
        self.stub('tectonic', '''#!/bin/bash
while [ "$1" != "--outdir" ]; do shift; done
printf 'candidate PDF\\n' > "$2/main.pdf"
printf '%s\\n' "${LOG_CONTENT:-clean}" > "$2/main.log"
''')
        self.stub('pdftotext', '#!/bin/sh\nexit 0\n')
        self.stub('faber', '#!/bin/sh\nexit 0\n')
        verifier = self.paper / 'scripta' / 'verify-pdf-listings.py'
        verifier.write_text('''import os, pathlib, sys
pdf = pathlib.Path(sys.argv[1])
assert pdf.name == "main.pdf" and pdf.read_bytes() == b"candidate PDF\\n"
assert sys.argv[2].endswith("/examples")
if os.environ.get("EXPECT_FABER"):
    assert sys.argv[3:] == ["--faber", os.environ["FABER_BIN"]]
assert pathlib.Path(os.environ["PUBLISHED"]).read_bytes() == b"previous published PDF\\n"
pathlib.Path(os.environ["VERIFIED"]).touch()
sys.exit(int(os.environ.get("FAIL_LISTING", "0")))
''')
        hygiene = root / 'scripta' / 'check-public-hygiene'
        hygiene.parent.mkdir()
        hygiene.write_text('''#!/bin/bash
[ "$(cat "$PUBLISHED")" = 'previous published PDF' ] || exit 2
[ -f "$VERIFIED" ] || exit 3
exit "${FAIL_HYGIENE:-0}"
''')
        hygiene.chmod(0o755)
        self.env = os.environ.copy()
        self.env.pop('BASH_ENV', None)
        self.env.update(PATH=str(self.bin) + os.pathsep + self.env['PATH'],
                        PUBLISHED=str(self.published), VERIFIED=str(root / 'verified'))

    def stub(self, name, content):
        path = self.bin / name
        path.write_text(content)
        path.chmod(0o755)

    def run_build(self, skip=True, **env):
        command = [str(self.paper / 'scripta' / 'build')]
        if skip:
            command.append('--skip-faber')
        return subprocess.run(command,
                              env={**self.env, **env}, capture_output=True, text=True)

    def test_success_publishes_verified_candidate(self):
        result = self.run_build()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(Path(self.env['VERIFIED']).exists())
        self.assertEqual(self.published.read_bytes(), NEW)

    def test_faber_mode_verifies_candidate_before_publishing(self):
        result = self.run_build(skip=False, FABER_BIN=str(self.bin / 'faber'),
                                EXPECT_FABER='1')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.published.read_bytes(), NEW)

    def test_missing_pdftotext_preserves_published_pdf(self):
        (self.bin / 'pdftotext').unlink()
        for name in ('bash', 'dirname', 'mkdir', 'mktemp', 'grep', 'rm'):
            (self.bin / name).symlink_to(shutil.which(name))
        result = self.run_build(PATH=str(self.bin))
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('pdftotext is required', result.stderr)
        self.assertFalse(Path(self.env['VERIFIED']).exists())
        self.assertEqual(self.published.read_bytes(), OLD)

    def test_failed_gates_preserve_published_pdf(self):
        for env in ({'FAIL_LISTING': '1'}, {'FAIL_HYGIENE': '1'},
                    {'LOG_CONTENT': 'Missing character: There is no glyph'},
                    {'LOG_CONTENT': 'LaTeX Warning: Reference foo undefined'}):
            with self.subTest(env=env):
                Path(self.env['VERIFIED']).unlink(missing_ok=True)
                result = self.run_build(**env)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(self.published.read_bytes(), OLD)


if __name__ == '__main__':
    unittest.main()
