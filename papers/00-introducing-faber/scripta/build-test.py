#!/usr/bin/env python3
"""Regression test for the XeLaTeX/BibTeX build path, without TeX dependencies."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class FallbackBuildTest(unittest.TestCase):
    def test_bibliography_lookup_and_temporary_outputs(self):
        with tempfile.TemporaryDirectory(prefix="paper fallback ") as tmp:
            root = Path(tmp)
            paper = root / "proof/papers/00-introducing-faber"
            scripts = paper / "scripta"
            scripts.mkdir(parents=True)
            shutil.copy2(Path(__file__).with_name("build"), scripts / "build")
            (paper / "references.bib").write_text("bibliography fixture\n")
            fonts = paper.parent / ".cache/fonts"
            fonts.mkdir(parents=True)
            for name in ("JuliaMono-Regular.ttf", "NotoSansMonoCJKsc-Regular.otf", "NotoSansMonoCJKsc-Bold.otf"):
                (fonts / name).touch()
            hygiene = root / "proof/scripta/check-public-hygiene"
            hygiene.parent.mkdir()
            hygiene.write_text("#!/bin/bash\nexit 0\n")
            hygiene.chmod(0o755)

            tools = root / "bin"
            tools.mkdir()
            for name in ("bash", "dirname", "mkdir", "mktemp", "rm", "cp", "grep"):
                (tools / name).symlink_to(shutil.which(name))

            def tool(name, body):
                path = tools / name
                path.write_text("#!/bin/bash\nset -eu\n" + body)
                path.chmod(0o755)

            tool("xelatex", '''
for arg in "$@"; do
  case "$arg" in -output-directory=*) out=${arg#*=};; esac
done
if [ -f "$out/main.aux" ]; then [ -f "$out/main.bbl" ]; fi
printf '%s\\n' '\\bibdata{references}' > "$out/main.aux"
printf 'pdf fixture\\n' > "$out/main.pdf"
: > "$out/main.log"
''')
            tool("bibtex", '''
[ "$1" = main ]
[ "$PWD" != "$PAPER_DIR_TEST" ]
[ -f main.aux ]
[ "$BIBINPUTS" = "$PAPER_DIR_TEST:$EXTRA_BIBINPUTS" ]
[ -f "${BIBINPUTS%%:*}/references.bib" ]
printf 'bibliography fixture\\n' > main.bbl
printf '%s\\n' "$PWD" > "$TRACE_DIR/bibtex-dir"
''')
            # Explicitly provide pdftotext and a Python verifier stub: neither host
            # tool availability nor an invalid fixture PDF can affect this test.
            tool("pdftotext", "exit 99\n")
            tool("python3", 'printf "verified\\n" > "$TRACE_DIR/verified"\n')
            env = os.environ.copy()
            env.update(PATH=str(tools), PAPER_DIR_TEST=str(paper), TRACE_DIR=str(root),
                       BIBINPUTS="existing-search-path:", EXTRA_BIBINPUTS="existing-search-path:")
            env.pop("BASH_ENV", None)
            result = subprocess.run([str(scripts / "build"), "--skip-faber"],
                                    env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("xelatex + bibtex", result.stdout)
            self.assertTrue((paper / "00-introducing-faber.pdf").is_file())
            self.assertTrue((root / "verified").is_file())
            self.assertFalse(Path((root / "bibtex-dir").read_text().strip()).exists())
            env.pop("BIBINPUTS")
            env["EXTRA_BIBINPUTS"] = ""
            result = subprocess.run([str(scripts / "build"), "--skip-faber"],
                                    env=env, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertFalse(Path((root / "bibtex-dir").read_text().strip()).exists())
            for suffix in ("aux", "bbl", "log"):
                self.assertFalse((paper / ("main." + suffix)).exists())


if __name__ == "__main__":
    unittest.main()
