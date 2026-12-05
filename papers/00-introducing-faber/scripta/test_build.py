import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

BUILD = Path(__file__).with_name('build')


class PublicationTest(unittest.TestCase):
    def test_gates_before_publication(self):
        for failure in ('listing', 'faber-listing', 'hygiene', 'glyph', 'reference', 'none'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                paper = root / 'papers' / '00-introducing-faber'
                scripts = paper / 'scripta'
                scripts.mkdir(parents=True)
                shutil.copy(BUILD, scripts / 'build')
                fonts = root / 'papers' / '.cache' / 'fonts'
                fonts.mkdir(parents=True)
                for name in ('JuliaMono-Regular.ttf', 'NotoSansMonoCJKsc-Regular.otf', 'NotoSansMonoCJKsc-Bold.otf'):
                    (fonts / name).touch()
                (paper / 'examples').mkdir()
                (paper / 'examples' / 'example.fab').write_text('example')
                published = paper / '00-introducing-faber.pdf'
                published.write_bytes(b'previous')
                tools = root / 'bin'
                tools.mkdir()
                def executable(path, text):
                    path.write_text(text)
                    path.chmod(0o755)
                executable(tools / 'tectonic', '''#!/bin/bash
while [ "$1" != --outdir ]; do shift; done
mkdir -p "$2"
printf candidate > "$2/main.pdf"
case "$FAILURE" in
 glyph) echo 'Missing character: There is no glyph' > "$2/main.log" ;;
 reference) echo 'LaTeX Warning: Reference foo undefined' > "$2/main.log" ;;
esac
''')
                executable(tools / 'pdftotext', '#!/bin/sh\nexit 0\n')
                executable(tools / 'faber', '#!/bin/sh\nexit 0\n')
                # This stub checks both the candidate path and its contents, before failing.
                (scripts / 'verify-pdf-listings.py').write_text('''import os, pathlib, sys
p = pathlib.Path(sys.argv[1])
assert p.name == 'main.pdf' and p.read_bytes() == b'candidate'
assert pathlib.Path(os.environ['PUBLISHED']).read_bytes() == b'previous'
pathlib.Path(os.environ['TRACE']).write_text('listing')
if os.environ['FAILURE'] == 'faber-listing':
    assert sys.argv[3:] == ['--faber', os.environ['FABER_BIN']]
sys.exit(os.environ['FAILURE'] in ('listing', 'faber-listing'))
''')
                hygiene = root / 'scripta' / 'check-public-hygiene'
                hygiene.parent.mkdir()
                executable(hygiene, '''#!/bin/bash
[ "$(cat "$PUBLISHED")" = previous ] || exit 2
echo hygiene >> "$TRACE"
[ "$FAILURE" != hygiene ]
''')
                env = dict(os.environ, PATH=f'{tools}:{os.environ["PATH"]}', FAILURE=failure, PUBLISHED=str(published))
                env.pop('BASH_ENV', None)
                env['TRACE'] = str(root / 'trace')
                env['FABER_BIN'] = str(tools / 'faber')
                args = [] if failure == 'faber-listing' else ['--skip-faber']
                result = subprocess.run([str(scripts / 'build'), *args], env=env, capture_output=True, text=True)
                trace = (root / 'trace').read_text() if (root / 'trace').exists() else ''
                if failure in ('listing', 'faber-listing'):
                    self.assertEqual(trace, 'listing')
                elif failure in ('hygiene', 'none'):
                    self.assertEqual(trace, 'listinghygiene\n')
                else:
                    self.assertEqual(trace, '')
                if failure == 'none':
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(published.read_bytes(), b'candidate')
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertEqual(published.read_bytes(), b'previous')


if __name__ == '__main__':
    unittest.main()
