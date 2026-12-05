import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


BUILD = Path(__file__).with_name('build')


class PublicationTest(unittest.TestCase):
    def test_gates_precede_publication(self):
        for failure in ('listing', 'hygiene', 'glyph', 'reference', '', 'faber'):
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
                examples = paper / 'examples'
                examples.mkdir()
                (examples / 'sample.fab').touch()
                published = paper / '00-introducing-faber.pdf'
                published.write_bytes(b'previous')
                bin_dir = root / 'bin'
                bin_dir.mkdir()

                def executable(path, text):
                    path.write_text(text)
                    path.chmod(0o755)

                executable(bin_dir / 'tectonic', '''#!/bin/bash
while [ "$1" != "--outdir" ]; do shift; done
printf candidate > "$2/main.pdf"
case "$FAILURE" in
 glyph) echo 'Missing character: There is no glyph' > "$2/main.log";;
 reference) echo 'LaTeX Warning: Reference x undefined' > "$2/main.log";;
 *) : > "$2/main.log";;
esac
''')
                executable(bin_dir / 'faber', '#!/bin/sh\nexit 0\n')
                executable(bin_dir / 'pdftotext', '#!/bin/sh\nexit 0\n')
                (scripts / 'verify-pdf-listings.py').write_text('''import os, pathlib, sys
pdf = pathlib.Path(sys.argv[1])
assert pdf.name == "main.pdf" and pdf.read_bytes() == b"candidate"
if os.environ["FAILURE"] == "faber":
    assert sys.argv[3:] == ["--faber", os.environ["FABER_BIN"]]
assert pathlib.Path(__file__).parent.parent.joinpath("00-introducing-faber.pdf").read_bytes() == b"previous"
sys.exit(os.environ["FAILURE"] == "listing")
''')
                hygiene = root / 'scripta' / 'check-public-hygiene'
                hygiene.parent.mkdir()
                executable(hygiene, '''#!/bin/bash
[ "$(cat "$PUBLISHED")" = previous ] || exit 2
[ "$FAILURE" != hygiene ]
''')
                env = dict(os.environ, PATH=str(bin_dir) + os.pathsep + os.environ['PATH'],
                           FAILURE=failure, PUBLISHED=str(published), FABER_BIN=str(bin_dir / 'faber'))
                env.pop('BASH_ENV', None)
                result = subprocess.run([str(scripts / 'build')] + ([] if failure == 'faber' else ['--skip-faber']), env=env,
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode == 0, failure in ('', 'faber'), result.stdout + result.stderr)
                self.assertEqual(published.read_bytes(), b'candidate' if failure in ('', 'faber') else b'previous')


if __name__ == '__main__':
    unittest.main()
