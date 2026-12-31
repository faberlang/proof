#!/usr/bin/env python3
"""Regression tests for verification modes and publication ordering in scripta/build.

The default verified build must fail closed without a usable faber compiler or
pdftotext, the explicitly unverified mode must run without either dependency,
and the build must verify the freshly compiled candidate PDF inside its
temporary directory and leave an already published PDF untouched whenever a
gate fails. The XeLaTeX fallback must also make the paper directory searchable
by BibTeX while keeping its outputs in the temporary build directory.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

BUILD = Path(__file__).resolve().parent / "build"

# Commands the build script calls that must resolve on the sandboxed PATH.
HOST_TOOLS = (
    "bash",
    "cat",
    "chmod",
    "cp",
    "dirname",
    "grep",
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


class BuildPublicationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="paper00-build-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

        # A space in the path also checks that the bibliography search path is
        # quoted as one directory rather than split into separate words.
        self.paper = self.tmp / "papers root" / "00-introducing-faber"
        (self.paper / "scripta").mkdir(parents=True)
        (self.paper / "examples").mkdir()
        (self.paper / "examples" / "01_example.fab").write_text("fn main() -> void {\n}\n", encoding="utf-8")
        (self.paper / "main.tex").write_text("\\documentclass{article}\n", encoding="utf-8")
        (self.paper / "references.bib").write_text(
            "@book{iverson1962apl,\n  author = {Kenneth E. Iverson},\n"
            "  title = {A Programming Language},\n  year = {1962}\n}\n",
            encoding="utf-8",
        )

        # Pre-seed the font cache so the build never downloads.
        fonts = self.tmp / "papers root" / ".cache" / "fonts"
        fonts.mkdir(parents=True)
        for name in (
            "JuliaMono-Regular.ttf",
            "NotoSansMonoCJKsc-Regular.otf",
            "NotoSansMonoCJKsc-Bold.otf",
        ):
            (fonts / name).write_bytes(b"")

        shutil.copy2(BUILD, self.paper / "scripta" / "build")
        (self.paper / "scripta" / "build").chmod(0o755)

        self.published = self.paper / "00-introducing-faber.pdf"
        self.published.write_text(OLD_PDF, encoding="utf-8")

        self.bindir = self.tmp / "bin"
        self.bindir.mkdir()
        for tool in HOST_TOOLS:
            resolved = shutil.which(tool)
            if resolved is not None and not (self.bindir / tool).exists():
                os.symlink(resolved, self.bindir / tool)

        self.call_log = self.tmp / "calls.log"
        self.verifier_log = self.tmp / "verifier.log"
        self.verified_pdf_copy = self.tmp / "verified-candidate.pdf"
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
[ -n "$bib" ] || { echo "bibtex: no bibdata in $aux" >&2; exit 1; }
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
if [ "$found" -ne 1 ]; then
  echo "bibtex: cannot find $bib.bib in '.' or BIBINPUTS=${BIBINPUTS-<unset>}" >&2
  exit 1
fi
printf '\\\\begin{thebibliography}{1}\\n\\\\bibitem{iverson1962apl} Kenneth E. Iverson. A Programming Language. 1962.\\n\\\\end{thebibliography}\\n' > "$name.bbl"
{
  printf 'cwd=%s\\n' "$PWD"
  printf 'bibinputs=%s\\n' "${BIBINPUTS-<unset>}"
} >> "${BIBTEX_LOG:?}"
""",
        )
        self.write_script(
            self.bindir / "pdftotext",
            "#!/bin/sh\nexit 0\n",
        )
        self.write_script(
            self.bindir / "faber",
            """#!/bin/sh
case "$1" in
  --version) echo 'faber test 0.0.0'; exit "${FABER_VERSION_RC:-0}" ;;
  check) exit "${FABER_CHECK_RC:-0}" ;;
  run) echo '[0.0, 0.8, 0.0, 0.8, 0.79999995, 0.8, 0.0, 0.8, 0.0]'; exit "${FABER_RUN_RC:-0}" ;;
  *) exit 0 ;;
esac
""",
        )
        self.write_script(
            self.bindir / "python3",
            f"""#!/bin/sh
printf '%s\\n' "$@" > "{self.verifier_log}"
case "$1" in
  *verify-pdf-listings.py)
    if [ -f "$2" ]; then
      cat "$2" > "{self.verified_pdf_copy}"
    fi
    ;;
esac
exit "${{VERIFIER_RC:-0}}"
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
        # Drop BASH_ENV/ENV so a host shell profile cannot widen the sandboxed PATH.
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

    def test_output_and_log_overrides_preserve_default_publication(self) -> None:
        pdf = self.tmp / "custom output.pdf"
        log = self.tmp / "custom build.log"
        result = self.run_build(PAPER_PDF_OUT=str(pdf), PAPER_BUILD_LOG=str(log))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(pdf.read_text(encoding="utf-8"), NEW_PDF)
        self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)
        self.assertIn("no missing glyphs", log.read_text(encoding="utf-8"))

    def test_verified_build_passes_faber_to_the_listing_verifier(self) -> None:
        result = self.run_build()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Mode: verified", result.stdout)
        argv = self.verifier_log.read_text(encoding="utf-8").splitlines()
        self.assertIn("--faber", argv)
        self.assertEqual(Path(argv[argv.index("--faber") + 1]), self.bindir / "faber")

    def test_verified_build_refuses_to_run_without_faber(self) -> None:
        (self.bindir / "faber").unlink()

        result = self.run_build()

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("faber", result.stderr)
        self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)
        self.assertFalse(self.verifier_log.is_file(), "the build must stop before verification")

    def test_verified_build_refuses_an_unusable_faber(self) -> None:
        result = self.run_build(FABER_VERSION_RC="1")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("not usable", result.stderr)
        self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)

    def test_verified_build_fails_when_a_compiler_check_fails(self) -> None:
        result = self.run_build(FABER_CHECK_RC="1")

        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)
        self.assertFalse(self.verifier_log.is_file(), "the build must stop before the listing gate")

    def test_unverified_build_runs_without_verification_dependencies(self) -> None:
        (self.bindir / "faber").unlink()
        (self.bindir / "pdftotext").unlink()

        result = self.run_build("--unverified")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Mode: UNVERIFIED", result.stdout)
        self.assertEqual(self.published.read_text(encoding="utf-8"), NEW_PDF)
        self.assertFalse(self.verifier_log.is_file(), "unverified builds skip listing verification")

    def test_legacy_skip_faber_alias_selects_unverified_mode(self) -> None:
        (self.bindir / "faber").unlink()

        result = self.run_build("--skip-faber")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Mode: UNVERIFIED", result.stdout)
        self.assertEqual(self.published.read_text(encoding="utf-8"), NEW_PDF)

    def test_unverified_build_extracts_listings_without_compiler_checks(self) -> None:
        result = self.run_build("--unverified")

        self.assertEqual(result.returncode, 0, result.stderr)
        argv = self.verifier_log.read_text(encoding="utf-8").splitlines()
        self.assertNotIn("--faber", argv)
        self.assertTrue(argv[0].endswith("verify-pdf-listings.py"))

    def test_publishes_candidate_after_listing_and_hygiene_gates_pass(self) -> None:
        result = self.run_build()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.published.read_text(encoding="utf-8"), NEW_PDF)
        self.assertTrue(self.call_log.is_file(), "hygiene gate did not run")
        self.assertTrue(self.verifier_log.is_file(), "listing verifier did not run")

    def test_listing_verifier_receives_the_temporary_candidate(self) -> None:
        result = self.run_build()

        self.assertEqual(result.returncode, 0, result.stderr)
        argv = self.verifier_log.read_text(encoding="utf-8").splitlines()
        self.assertTrue(argv[0].endswith("verify-pdf-listings.py"))
        candidate = Path(argv[1])
        self.assertEqual(candidate.name, "main.pdf")
        self.assertNotEqual(candidate.parent, self.paper)
        self.assertEqual(self.verified_pdf_copy.read_text(encoding="utf-8"), NEW_PDF)
        self.assertFalse(candidate.exists(), "the candidate should be discarded after publication")

    def test_listing_gate_failure_keeps_published_pdf(self) -> None:
        for flags in ((), ("--unverified",), ("--skip-faber",)):
            with self.subTest(flags=flags):
                self.verifier_log.unlink(missing_ok=True)
                result = self.run_build(*flags, VERIFIER_RC="1")

                self.assertTrue(self.verifier_log.is_file(), "listing verifier must run")
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)
                self.assertFalse(self.call_log.is_file(), "hygiene must not run after a failed listing gate")

    def test_hygiene_gate_failure_keeps_published_pdf(self) -> None:
        result = self.run_build(HYGIENE_RC="1")

        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)

    def test_missing_pdftotext_refuses_to_publish(self) -> None:
        (self.bindir / "pdftotext").unlink()

        result = self.run_build()

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("pdftotext", result.stderr)
        self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)
        self.assertFalse(self.verifier_log.is_file(), "listing verifier cannot run without pdftotext")

    def test_overlapping_publications_use_independent_staging(self) -> None:
        real_cp = shutil.which("cp")
        (self.bindir / "cp").unlink()
        self.write_script(
            self.bindir / "cp",
            f'''#!/bin/sh
case "$2" in
  *00-introducing-faber*)
    if [ "${{PAUSE_COPY:-}}" = 1 ]; then
      exec 3>"$2"
      printf 'partial-' >&3
      : > "{self.tmp}/copy-started"
      while [ ! -e "{self.tmp}/release-copy" ]; do sleep 0.05; done
      printf 'finished' >&3
      exit 0
    fi ;;
esac
exec "{real_cp}" "$@"
''',
        )
        os.symlink(shutil.which("sleep"), self.bindir / "sleep")
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in {"BASH_ENV", "ENV", "FABER_BIN", "BIBINPUTS"}
        }
        env.update(PATH=str(self.bindir), BIBTEX_LOG=str(self.bibtex_log), TECTONIC_PDF=NEW_PDF, PAUSE_COPY="1")
        first = subprocess.Popen(
            [shutil.which("bash") or "/bin/bash", str(self.paper / "scripta" / "build")],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            deadline = time.monotonic() + 10
            while not (self.tmp / "copy-started").exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue((self.tmp / "copy-started").exists(), "first copy did not start")
            failed = self.run_build(VERIFIER_RC="1")
            self.assertNotEqual(failed.returncode, 0)
            second = self.run_build()
            self.assertEqual(second.returncode, 0, second.stderr)
            self.assertEqual(self.published.read_text(), NEW_PDF)
            (self.tmp / "release-copy").touch()
            stdout, stderr = first.communicate(timeout=10)
            self.assertEqual(first.returncode, 0, stdout + stderr)
            self.assertEqual(self.published.read_text(), "partial-finished")
            self.assertEqual(list(self.paper.glob(".00-introducing-faber.*")), [])
        finally:
            (self.tmp / "release-copy").touch()
            if first.poll() is None:
                first.kill()
                first.communicate()

    def test_first_run_still_publishes_when_no_artefact_exists(self) -> None:
        self.published.unlink()

        result = self.run_build()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.published.read_text(encoding="utf-8"), NEW_PDF)

    def use_xelatex_fallback(self) -> None:
        (self.bindir / "tectonic").unlink()

    def read_bibtex_log(self) -> dict[str, str]:
        self.assertTrue(self.bibtex_log.is_file(), "bibtex did not run")
        lines = self.bibtex_log.read_text(encoding="utf-8").splitlines()
        return dict(line.split("=", 1) for line in lines)

    def test_xelatex_fallback_finds_bibliography_and_cleans_outputs(self) -> None:
        self.use_xelatex_fallback()

        result = self.run_build()

        self.assertEqual(result.returncode, 0, result.stderr)
        fields = self.read_bibtex_log()
        search_path = fields["bibinputs"].split(":")
        self.assertEqual(search_path[0], str(self.paper))
        self.assertIn("", search_path, "an unset BIBINPUTS must leave the default lookup in place")
        self.assertFalse(Path(fields["cwd"]).exists(), "the temporary build directory was not removed")
        self.assertEqual(self.published.read_text(encoding="utf-8"), NEW_PDF)

    def test_xelatex_fallback_preserves_a_preexisting_bibinputs(self) -> None:
        self.use_xelatex_fallback()
        inherited = self.tmp / "inherited bib dir"
        inherited.mkdir()

        result = self.run_build(BIBINPUTS=str(inherited))

        self.assertEqual(result.returncode, 0, result.stderr)
        search_path = self.read_bibtex_log()["bibinputs"].split(":")
        self.assertEqual(search_path[0], str(self.paper))
        self.assertEqual(search_path[1:], [str(inherited)])


    def test_real_hygiene_gate_tolerates_concurrent_staging_file(self) -> None:
        repo_root = Path(__file__).resolve().parents[3]
        hygiene_src = repo_root / "scripta" / "check-public-hygiene"
        gitignore_src = repo_root / ".gitignore"

        work = self.tmp / "git-repo"
        (work / "scripta").mkdir(parents=True)
        (work / "papers" / "00-introducing-faber").mkdir(parents=True)
        shutil.copy2(hygiene_src, work / "scripta" / "check-public-hygiene")
        (work / "scripta" / "check-public-hygiene").chmod(0o755)
        shutil.copy2(gitignore_src, work / ".gitignore")
        (work / "papers" / "00-introducing-faber" / "main.tex").write_text("clean\n", encoding="utf-8")

        subprocess.run(["git", "init", "-q"], cwd=work, check=True)
        subprocess.run(["git", "add", ".gitignore", "scripta/check-public-hygiene", "papers/00-introducing-faber/main.tex"], cwd=work, check=True)

        # Simulate an in-flight atomic staging file from a concurrent Paper 00 build.
        staging = work / "papers" / "00-introducing-faber" / ".00-introducing-faber.abc123"
        staging.write_bytes(b"%PDF-1.5\n")

        res = subprocess.run(
            ["python3", str(work / "scripta" / "check-public-hygiene")],
            cwd=work,
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, res.stderr)

        # Also verify check-public-hygiene handles a disappearing untracked file (TOCTOU race).
        vanishing = work / "vanishing-temp.txt"
        vanishing.write_text("clean\n", encoding="utf-8")
        # Wrap git ls-files output by deleting after listing via a quick import test:
        code = (
            "import importlib.machinery, importlib.util, pathlib, sys\n"
            f"script = pathlib.Path({str(work / 'scripta' / 'check-public-hygiene')!r})\n"
            "loader = importlib.machinery.SourceFileLoader('hygiene', str(script))\n"
            "spec = importlib.util.spec_from_loader('hygiene', loader)\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "loader.exec_module(mod)\n"
            "orig_read = pathlib.Path.read_text\n"
            "def racing_read(self, *a, **kw):\n"
            "    if self.name == 'vanishing-temp.txt':\n"
            "        raise FileNotFoundError(self)\n"
            "    return orig_read(self, *a, **kw)\n"
            "pathlib.Path.read_text = racing_read\n"
            "sys.exit(mod.main())\n"
        )
        res2 = subprocess.run(["python3", "-c", code], cwd=work, capture_output=True, text=True)
        self.assertEqual(res2.returncode, 0, res2.stderr)


if __name__ == "__main__":
    unittest.main()
