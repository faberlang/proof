#!/usr/bin/env python3
"""Regression test for the isolated XeLaTeX/BibTeX fallback."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

BUILD = Path(__file__).with_name("build")


class FallbackTest(unittest.TestCase):
    def test_bibtex_search_path_and_temporary_outputs(self):
        with tempfile.TemporaryDirectory(prefix="paper test ") as tmp:
            root = Path(tmp)
            paper = root / "proof/papers/paper with spaces"
            scripts = paper / "scripta"
            scripts.mkdir(parents=True)
            shutil.copy(BUILD, scripts / "build")
            (paper / "references.bib").write_text("bibliography marker")
            fonts = paper.parent / ".cache/fonts"
            fonts.mkdir(parents=True)
            for name in ("JuliaMono-Regular.ttf", "NotoSansMonoCJKsc-Regular.otf", "NotoSansMonoCJKsc-Bold.otf"):
                (fonts / name).touch()
            hygiene = root / "proof/scripta/check-public-hygiene"
            hygiene.parent.mkdir()
            hygiene.write_text("#!/bin/sh\nexit 0\n")
            hygiene.chmod(0o755)
            # Isolate PDF verification from any real pdftotext on the host.
            (scripts / "verify-pdf-listings.py").write_text("# stub PDF verification\n")
            tools = root / "bin"
            tools.mkdir()
            # Only expose the utilities the build needs, never host TeX tools.
            for name in ("bash", "dirname", "mkdir", "mktemp", "rm", "cp"):
                (tools / name).symlink_to(shutil.which(name))
            def tool(name, content):
                path = tools / name
                path.write_text("#!/bin/sh\nset -eu\n" + content)
                path.chmod(0o755)
            tool("xelatex", '''
for arg in "$@"; do
  case "$arg" in -output-directory=*) out=${arg#*=};; esac
done
printf 'aux' > "$out/main.aux"
if [ -f "$out/main.bbl" ]; then cp "$out/main.bbl" "$out/main.pdf"; fi
''')
            tool("bibtex", '''
[ "$1" = main ] && [ -f main.aux ]
[ "$PWD" != "$PAPER" ]
[ "$BIBINPUTS" = "$EXPECTED" ]
[ -f "$PAPER/references.bib" ]
cp "$PAPER/references.bib" main.bbl
''')
            tool("pdftotext", "exit 99\n")
            # Use the host interpreter for the deliberately stubbed verifier.
            tool("python3", 'exec "' + os.sys.executable + '" "$@"\n')
            for existing in (None, str(root / "custom bib") + ":"):
                env = os.environ.copy()
                env.update(PATH=str(tools), PAPER=str(paper))
                env.pop("BASH_ENV", None)
                if existing is None:
                    env.pop("BIBINPUTS", None)
                else:
                    env["BIBINPUTS"] = existing
                env["EXPECTED"] = str(paper) + ":" + (existing or "")
                result = subprocess.run([str(scripts / "build"), "--skip-faber"], env=env, text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual((paper / "00-introducing-faber.pdf").read_text(), "bibliography marker")
                self.assertFalse(any(paper.glob("main.*")))


if __name__ == "__main__":
    unittest.main()
