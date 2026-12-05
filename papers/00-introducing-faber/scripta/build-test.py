#!/usr/bin/env python3
"""Regression test for the isolated XeLaTeX/BibTeX build path."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class FallbackTest(unittest.TestCase):
    def test_bibtex_lookup_and_isolated_outputs(self):
        source = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory(prefix="paper build ") as tmp:
            root = Path(tmp)
            paper = root / "proof" / "papers" / "00-introducing-faber"
            scripts = paper / "scripta"
            scripts.mkdir(parents=True)
            shutil.copy(source / "build", scripts / "build")
            (paper / "references.bib").write_text("bibliography fixture\n")
            fonts = paper.parent / ".cache" / "fonts"
            fonts.mkdir(parents=True)
            for name in ("JuliaMono-Regular.ttf", "NotoSansMonoCJKsc-Regular.otf", "NotoSansMonoCJKsc-Bold.otf"):
                (fonts / name).touch()
            hygiene = root / "proof" / "scripta" / "check-public-hygiene"
            hygiene.parent.mkdir()
            hygiene.write_text("#!/bin/bash\nexit 0\n")
            hygiene.chmod(0o755)
            # Exercise the verification branch even on hosts with pdftotext installed,
            # without feeding its real implementation a fake PDF.
            (scripts / "verify-pdf-listings.py").write_text(
                "from pathlib import Path\nimport sys\n"
                "assert Path(sys.argv[1]).read_text() == 'pdf with bibliography'\n"
                "Path(sys.argv[1] + '.verified').touch()\n"
            )
            tools = root / "tools"
            tools.mkdir()
            commands = {
                "xelatex": '''#!/bin/bash
set -eu
for arg in "$@"; do case "$arg" in -output-directory=*) out=${arg#*=};; esac; done
printf '\\\\bibdata{references}\\n' > "$out/main.aux"
if [ -f "$out/main.bbl" ]; then printf 'pdf with bibliography' > "$out/main.pdf"; fi
''',
                "bibtex": '''#!/bin/bash
set -eu
[ "$1" = main ] && [ -f main.aux ]
[ "$PWD" != "$PAPER" ]
[ "$BIBINPUTS" = "$PAPER:$EXPECTED_BIBINPUTS" ]
[ -f "${BIBINPUTS%%:*}/references.bib" ]
printf 'bibliography' > main.bbl
''',
                "pdftotext": "#!/bin/bash\nexit 0\n",
            }
            for name, content in commands.items():
                path = tools / name
                path.write_text(content)
                path.chmod(0o755)
            # Use a controlled PATH: no Tectonic, regardless of the host.
            env = dict(os.environ, PATH=f"{tools}:/usr/bin:/bin", PAPER=str(paper))
            env.pop("BASH_ENV", None)
            for inherited in (None, f"{root / 'extra'}:"):
                with self.subTest(bibinputs=inherited):
                    if inherited is None:
                        env.pop("BIBINPUTS", None)
                    else:
                        env["BIBINPUTS"] = inherited
                    env["EXPECTED_BIBINPUTS"] = inherited or ""
                    result = subprocess.run([str(scripts / "build"), "--skip-faber"],
                                            env=env, text=True, capture_output=True)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertIn("xelatex + bibtex", result.stdout)
                    verified = paper / "00-introducing-faber.pdf.verified"
                    self.assertTrue(verified.exists())
                    verified.unlink()
                    self.assertEqual((paper / "00-introducing-faber.pdf").read_text(), "pdf with bibliography")
                    self.assertFalse(any(paper.glob("main.*")))


if __name__ == "__main__":
    unittest.main()
