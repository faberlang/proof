#!/usr/bin/env python3
"""Regression test for the XeLaTeX/BibTeX fallback, without TeX dependencies."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

BUILD = Path(__file__).with_name("build")


class FallbackBuildTest(unittest.TestCase):
    def test_bibliography_lookup_and_temporary_outputs(self):
        with tempfile.TemporaryDirectory(prefix="paper fallback ") as tmp:
            root = Path(tmp)
            paper = root / "proof/papers/00-introducing-faber"
            scripts = paper / "scripta"
            scripts.mkdir(parents=True)
            shutil.copy2(BUILD, scripts / "build")
            (paper / "references.bib").write_text("bibliography fixture\n")
            fonts = paper.parent / ".cache/fonts"
            fonts.mkdir(parents=True)
            for name in (
                "JuliaMono-Regular.ttf",
                "NotoSansMonoCJKsc-Regular.otf",
                "NotoSansMonoCJKsc-Bold.otf",
            ):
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

            tool(
                "xelatex",
                '''
for arg in "$@"; do
  case "$arg" in -output-directory=*) out=${arg#*=};; esac
done
printf '%s\\n' '\\bibdata{references}' > "$out/main.aux"
printf 'pdf fixture\\n' > "$out/main.pdf"
: > "$out/main.log"
''',
            )
            tool(
                "bibtex",
                '''
[ "$1" = main ]
[ "$PWD" != "$PAPER_DIR_TEST" ]
[ -f main.aux ]
[ "$BIBINPUTS" = "$EXPECTED_BIBINPUTS" ]
[ -f "${BIBINPUTS%%:*}/references.bib" ]
printf 'bibliography fixture\\n' > main.bbl
printf '%s\\n' "$PWD" > "$TRACE_DIR/bibtex-dir"
''',
            )
            # Neither host tool availability nor an invalid fixture PDF can
            # affect this test: both PDF tools are controlled by fixtures.
            tool("pdftotext", "exit 99\n")
            tool("python3", 'printf "verified\\n" > "$TRACE_DIR/verified"\n')

            def run(extra_bibinputs):
                env = os.environ.copy()
                env.update(
                    PATH=str(tools),
                    PAPER_DIR_TEST=str(paper),
                    TRACE_DIR=str(root),
                )
                if extra_bibinputs is None:
                    env.pop("BIBINPUTS", None)
                    expected = f"{paper}:"
                else:
                    env["BIBINPUTS"] = extra_bibinputs
                    expected = f"{paper}:{extra_bibinputs}"
                env["EXPECTED_BIBINPUTS"] = expected
                env.pop("BASH_ENV", None)
                result = subprocess.run(
                    [str(scripts / "build"), "--skip-faber"],
                    env=env,
                    text=True,
                    capture_output=True,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("xelatex + bibtex", result.stdout)
                self.assertTrue((paper / "00-introducing-faber.pdf").is_file())
                self.assertTrue((root / "verified").is_file())
                self.assertFalse(Path((root / "bibtex-dir").read_text().strip()).exists())
                for suffix in ("aux", "bbl", "log"):
                    self.assertFalse((paper / ("main." + suffix)).exists())
                (root / "verified").unlink()

            run("existing-search-path")
            run(None)


if __name__ == "__main__":
    unittest.main()
