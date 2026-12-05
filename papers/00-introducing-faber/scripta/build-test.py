#!/usr/bin/env python3
"""Hermetic regression for the XeLaTeX bibliography search path."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

build = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name('build')).resolve()
with tempfile.TemporaryDirectory(prefix='paper build test ') as tmp:
    root = Path(tmp)
    paper = root / 'proof' / 'papers' / 'paper with spaces'
    scripts = paper / 'scripta'
    scripts.mkdir(parents=True)
    shutil.copy(build, scripts / 'build')
    (paper / 'references.bib').write_text('known bibliography\n')
    fonts = paper.parent / '.cache' / 'fonts'
    fonts.mkdir(parents=True)
    for name in ('JuliaMono-Regular.ttf', 'NotoSansMonoCJKsc-Regular.otf', 'NotoSansMonoCJKsc-Bold.otf'):
        (fonts / name).touch()
    hygiene = root / 'proof' / 'scripta' / 'check-public-hygiene'
    hygiene.parent.mkdir()
    hygiene.write_text('#!/bin/bash\nexit 0\n')
    hygiene.chmod(0o755)
    tools = root / 'tools'
    tools.mkdir()
    for name in ('dirname', 'mkdir', 'mktemp', 'rm', 'grep', 'cp'):
        (tools / name).symlink_to(shutil.which(name))
    def stub(name, content):
        path = tools / name
        path.write_text('#!/bin/bash\nset -eu\n' + content)
        path.chmod(0o755)
    stub('xelatex', '''for arg in "$@"; do
  case "$arg" in -output-directory=*) out="${arg#*=}";; esac
done
printf '%s' "$out" > "$TEST_TMP_RECORD"
printf '\\bibdata{references}\\n' > "$out/main.aux"
touch "$out/main.log" "$out/main.pdf"
''')
    stub('bibtex', '''[ "$PWD" = "$(cat "$TEST_TMP_RECORD")" ]
[ "$BIBINPUTS" = "$EXPECTED_BIBINPUTS" ]
found=no
IFS=: read -ra paths <<< "$BIBINPUTS"
for dir in "${paths[@]}"; do
  if [ -f "$dir/references.bib" ]; then found=yes; fi
done
[ "$found" = yes ]
printf 'bibliography found\\n' > main.bbl
''')
    stub('pdftotext', 'exit 0\n')
    stub('python3', 'exit 0\n')
    # The stubs use these utilities, too; no host Tectonic can enter PATH.
    for name in ('cat', 'touch'):
        (tools / name).symlink_to(shutil.which(name))
    for inherited in (None, str(root / 'existing bib path')):
        env = os.environ.copy()
        env.pop('BASH_ENV', None)
        env.pop('BIBINPUTS', None)
        if inherited is not None:
            env['BIBINPUTS'] = inherited
        env.update(PATH=str(tools), TEST_TMP_RECORD=str(root / 'build-tmp-record'),
                   EXPECTED_BIBINPUTS=f'{paper}:{inherited or ""}')
        result = subprocess.run(['/bin/bash', str(scripts / 'build'), '--skip-faber'],
                                env=env, text=True, capture_output=True)
        if result.returncode:
            raise AssertionError(f'build failed ({inherited!r}):\n{result.stdout}\n{result.stderr}')
        assert (paper / '00-introducing-faber.pdf').exists()
        assert not Path((root / 'build-tmp-record').read_text()).exists(), 'temporary output leaked'
        assert not (paper / 'main.bbl').exists(), 'BibTeX output escaped temporary directory'
print('XeLaTeX bibliography lookup regression passed')
