#!/usr/bin/env python3
"""Regression tests for verification modes and publication ordering in Paper 07 scripta/build."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

BUILD = Path(__file__).resolve().parent / "build"

HOST_TOOLS = (
    "basename",
    "bash",
    "cat",
    "chmod",
    "cmp",
    "cp",
    "dirname",
    "grep",
    "head",
    "ls",
    "mkdir",
    "mktemp",
    "mv",
    "rm",
    "sed",
    "tr",
    "wc",
)

OLD_PDF = "published-pdf-before-this-build"
NEW_PDF = "candidate-pdf-from-this-build"


class Paper07BuildTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="paper07-build-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

        self.paper = self.tmp / "papers root" / "07-destination-owned-numerics"
        (self.paper / "scripta").mkdir(parents=True)
        (self.paper / "examples").mkdir()
        for name in (
            "01_exact_intermediates.fab",
            "02_store_policies_intervals.fab",
            "03_host_vs_kernel_floats.fab",
            "04_parameterized_floats.fab",
            "05_orthogonal_families.fab",
        ):
            (self.paper / "examples" / name).write_text("main {}\n", encoding="utf-8")
        (self.paper / "main.tex").write_text("\\documentclass{article}\n", encoding="utf-8")
        (self.paper / "references.bib").write_text(
            "@article{smith1962complex,\n  author = {Smith, Robert L.},\n"
            "  title = {Algorithm 116: Complex Division},\n  journal = {CACM},\n  year = {1962}\n}\n",
            encoding="utf-8",
        )

        fonts = self.tmp / "papers root" / ".cache" / "fonts"
        fonts.mkdir(parents=True)
        (fonts / "JuliaMono-Regular.ttf").write_bytes(b"")

        shutil.copy2(BUILD, self.paper / "scripta" / "build")
        (self.paper / "scripta" / "build").chmod(0o755)
        (self.paper / "scripta" / "verify-pdf-listings.py").write_text("#!/usr/bin/env python3\n", encoding="utf-8")
        (self.paper / "scripta" / "verify-prose-probes.py").write_text("#!/usr/bin/env python3\n", encoding="utf-8")

        self.published = self.paper / "07-destination-owned-numerics.pdf"
        self.published.write_text(OLD_PDF, encoding="utf-8")

        self.bindir = self.tmp / "bin"
        self.bindir.mkdir()
        for tool in HOST_TOOLS:
            resolved = shutil.which(tool)
            if resolved is not None and not (self.bindir / tool).exists():
                os.symlink(resolved, self.bindir / tool)

        self.call_log = self.tmp / "calls.log"
        self.verifier_log = self.tmp / "verifier.log"
        self.bibtex_log = self.tmp / "bibtex.log"

        self.write_script(
            self.bindir / "tectonic",
            """#!/bin/sh
outdir=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --outdir) outdir="$2"; shift 2 ;;
    *) shift ;;
  esac
done
printf '%s' "$TECTONIC_PDF" > "$outdir/main.pdf"
printf 'no missing glyphs\\n' > "$outdir/main.log"
""",
        )
        self.write_script(
            self.bindir / "xelatex",
            """#!/bin/sh
outdir=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    -output-directory) outdir="$2"; shift 2 ;;
    -output-directory=*) outdir="${1#*=}"; shift ;;
    *) shift ;;
  esac
done
[ -n "$outdir" ] || outdir="."
printf '%s' "$TECTONIC_PDF" > "$outdir/main.pdf"
printf 'no missing glyphs\\n' > "$outdir/main.log"
printf '\\\\relax\\n\\\\bibdata{references}\\n\\\\bibstyle{plain}\\n' > "$outdir/main.aux"
""",
        )
        self.write_script(
            self.bindir / "bibtex",
            """#!/bin/sh
set -eu
name="${1:-main}"
aux="$name.aux"
[ -f "$aux" ] || { echo "bibtex: cannot find $aux" >&2; exit 1; }
bib="$(sed -n 's/.*\\\\bibdata{\\([^}]*\\)}.*/\\1/p' "$aux")"
found=0
old_ifs="$IFS"
IFS=:
set -f
for dir in . ${BIBINPUTS:-}; do
  [ -n "$dir" ] || dir=.
  if [ -f "$dir/$bib.bib" ]; then found=1; break; fi
done
IFS="$old_ifs"
set +f
[ "$found" -eq 1 ] || exit 1
printf '\\\\begin{thebibliography}{1}\\n\\\\bibitem{smith1962complex} Smith.\\n\\\\end{thebibliography}\\n' > "$name.bbl"
printf 'cwd=%s\\nbibinputs=%s\\n' "$PWD" "${BIBINPUTS-<unset>}" >> "${BIBTEX_LOG:?}"
""",
        )
        self.write_script(self.bindir / "pdftotext", "#!/bin/sh\nexit 0\n")
        self.write_script(
            self.bindir / "faber",
            """#!/bin/sh
case "$1" in
  --version) echo "${FABER_VERSION_STR:-faber 1.33.0}"; exit "${FABER_VERSION_RC:-0}" ;;
  check) exit "${FABER_CHECK_RC:-0}" ;;
  run)
    for arg in "$@"; do last="$arg"; done
    case "$last" in
      *01_exact_intermediates.fab)
        printf '%s\\n%s\\n%s\\n%s\\n' \
          'sum8=400 avg64=18446744073709551615 diff64=-7' \
          'wide=680564733841876926926749214863536422910' \
          'floor=-4 rem=1,-1 true=66.666664' \
          'shifts=3200,-4 cmp=true,true' ;;
      *02_store_policies_intervals.fab)
        printf '%s\\n%s\\n%s\\n' \
          'single=255 split=205' \
          'wrap=15,19 witness=7,0' \
          'nz=-0.0 (0x80000000) open_hi=0.99999994 (0x3f7fffff)' ;;
      *03_host_vs_kernel_floats.fab)
        printf '%s\\n%s\\n%s\\n' \
          'host=1.0,100000000000000000000.0 dev=0.0,inf' \
          'fin=true inf=true nan=true' \
          'fma=0.00000000000000000000000000000004930380657631324 unf=0.0 ld=8.0 pi32=3.1415927' ;;
      *04_parameterized_floats.fab)
        printf '%s\\n%s\\n%s\\n%s\\n' \
          'alias=1.5 fp8_max=240.0 (0x77)' \
          'fp8_over=inf (0x78, inf=true)' \
          'ue8m0=2.0 (0x80) ldexp=8.0 (0x82)' \
          'cast=1.0,1.5,240.0' ;;
      *05_orthogonal_families.fab)
        printf '%s\\n%s\\n%s\\n%s\\n' \
          'dec=0,0.00000002 sqrt2=1.41421356' \
          'bits=0xb0,0x54 f32=0x3f800000->1.0' \
          'smith=1.0 + 1.0i abs=5.0' \
          'via=2,4,-3' ;;
    esac
    exit "${FABER_RUN_RC:-0}" ;;
  *) exit 0 ;;
esac
""",
        )
        self.write_script(
            self.bindir / "python3",
            f"""#!/bin/sh
printf '%s\\n' "$@" >> "{self.verifier_log}"
case "$1" in
  *verify-pdf-listings.py) exit "${{VERIFIER_RC:-0}}" ;;
  *verify-prose-probes.py) exit "${{PROBES_RC:-0}}" ;;
  *) exit 0 ;;
esac
""",
        )
        (self.tmp / "scripta").mkdir()
        self.write_script(
            self.tmp / "scripta" / "check-public-hygiene",
            f"""#!/bin/sh
printf 'hygiene\\n' >> "{self.call_log}"
exit "${{HYGIENE_RC:-0}}"
""",
        )

    @staticmethod
    def write_script(path: Path, body: str) -> None:
        path.write_text(body, encoding="utf-8")
        path.chmod(0o755)

    def run_build(self, *flags: str, **overrides: str) -> subprocess.CompletedProcess[str]:
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in {"BASH_ENV", "ENV", "FABER_BIN", "BIBINPUTS"}
        }
        env["PATH"] = str(self.bindir)
        env["CALL_LOG"] = str(self.call_log)
        env["BIBTEX_LOG"] = str(self.bibtex_log)
        env["TECTONIC_PDF"] = NEW_PDF
        env.update(overrides)
        return subprocess.run(
            [shutil.which("bash") or "/bin/bash", str(self.paper / "scripta" / "build"), *flags],
            env=env,
            capture_output=True,
            text=True,
        )

    def test_verified_build_publishes_after_all_gates(self) -> None:
        result = self.run_build()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Mode: verified", result.stdout)
        self.assertEqual(self.published.read_text(encoding="utf-8"), NEW_PDF)
        argv = self.verifier_log.read_text(encoding="utf-8").splitlines()
        self.assertTrue(any(a.endswith("verify-prose-probes.py") for a in argv))
        self.assertTrue(any(a.endswith("verify-pdf-listings.py") for a in argv))
        self.assertTrue(self.call_log.is_file())

    def test_verified_build_rejects_wrong_faber_version(self) -> None:
        result = self.run_build(FABER_VERSION_STR="faber 1.32.0")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("faber 1.33.0", result.stderr)
        self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)

    def test_verified_build_refuses_without_faber(self) -> None:
        (self.bindir / "faber").unlink()
        result = self.run_build()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)

    def test_unverified_build_runs_without_faber_or_pdftotext(self) -> None:
        (self.bindir / "faber").unlink()
        (self.bindir / "pdftotext").unlink()
        result = self.run_build("--unverified")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Mode: UNVERIFIED", result.stdout)
        self.assertEqual(self.published.read_text(encoding="utf-8"), NEW_PDF)

    def test_listing_or_hygiene_failure_preserves_published_pdf(self) -> None:
        res_list = self.run_build(VERIFIER_RC="1")
        self.assertNotEqual(res_list.returncode, 0)
        self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)

        res_hyg = self.run_build(HYGIENE_RC="1")
        self.assertNotEqual(res_hyg.returncode, 0)
        self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)

    def test_pdf_out_override_preserves_target_when_hygiene_fails(self) -> None:
        res_alias = self.run_build(HYGIENE_RC="1", PAPER_PDF_OUT=str(self.published))
        self.assertNotEqual(res_alias.returncode, 0)
        self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)

        not_a_dir = self.tmp / "blocker"
        not_a_dir.write_text("file", encoding="utf-8")
        res_bad_out = self.run_build(PAPER_PDF_OUT=str(not_a_dir / "paper07.pdf"))
        self.assertNotEqual(res_bad_out.returncode, 0)
        self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)

        # Aliasing PAPER_PDF_OUT to the canonical PDF (including via a directory symlink)
        # must publish in a single copy/rename, while a symlinked parent resolving elsewhere
        # must still export distinctly.
        real_cp = shutil.which("cp")
        cp_log = self.tmp / "cp.log"
        (self.bindir / "cp").unlink()
        self.write_script(
            self.bindir / "cp",
            f'#!/bin/sh\nprintf "%s\\n" "$2" >> "{cp_log}"\nexec "{real_cp}" "$@"\n',
        )
        paper_link = self.tmp / "paper-link"
        os.symlink(self.paper, paper_link)
        res_single = self.run_build(PAPER_PDF_OUT=str(paper_link / "07-destination-owned-numerics.pdf"))
        self.assertEqual(res_single.returncode, 0, res_single.stderr)
        self.assertEqual(self.published.read_text(encoding="utf-8"), NEW_PDF)
        self.assertEqual(len(cp_log.read_text(encoding="utf-8").splitlines()), 1)

        other_child = self.tmp / "other" / "child"
        other_child.mkdir(parents=True)
        os.symlink(other_child, self.paper / "link")
        cp_log.unlink()
        res_sym_distinct = self.run_build(
            PAPER_PDF_OUT=str(self.paper / "link" / ".." / "07-destination-owned-numerics.pdf")
        )
        self.assertEqual(res_sym_distinct.returncode, 0, res_sym_distinct.stderr)
        self.assertEqual((self.tmp / "other" / "07-destination-owned-numerics.pdf").read_text(encoding="utf-8"), NEW_PDF)
        self.assertEqual(len(cp_log.read_text(encoding="utf-8").splitlines()), 2)

        out_copy = self.tmp / "export" / "paper07.pdf"
        res_ok = self.run_build(PAPER_PDF_OUT=str(out_copy))
        self.assertEqual(res_ok.returncode, 0, res_ok.stderr)
        self.assertEqual(out_copy.read_text(encoding="utf-8"), NEW_PDF)

    def test_xelatex_fallback_resolves_bibliography(self) -> None:
        (self.bindir / "tectonic").unlink()
        result = self.run_build()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(self.bibtex_log.is_file())
        self.assertEqual(self.published.read_text(encoding="utf-8"), NEW_PDF)


if __name__ == "__main__":
    unittest.main()
