#!/usr/bin/env python3
"""Regression tests for verification modes and publication ordering in Paper 05's scripta/build."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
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
    "sort",
    "tr",
    "uname",
    "wc",
)

OLD_PDF = "published-pdf-before-this-build"
NEW_PDF = "candidate-pdf-from-this-build"


class Paper05BuildPublicationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="paper05-build-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

        self.paper = self.tmp / "papers root" / "05-four-purpose-built-irs"
        (self.paper / "scripta").mkdir(parents=True)
        (self.paper / "examples").mkdir()
        for name in (
            "01_hir_mir_pipeline.fab",
            "02_air_autodiff.fab",
            "03_kir_kernel_profiles.fab",
            "04_multi_target_oracle.fab",
        ):
            (self.paper / "examples" / name).write_text("main {\n}\n", encoding="utf-8")

        (self.paper / "main.tex").write_text("\\documentclass{article}\n", encoding="utf-8")
        (self.paper / "references.bib").write_text(
            "@inproceedings{lattner2021mlir,\n  author = {Chris Lattner},\n"
            "  title = {{MLIR}},\n  booktitle = {CGO},\n  year = {2021}\n}\n",
            encoding="utf-8",
        )

        fonts = self.tmp / "papers root" / ".cache" / "fonts"
        fonts.mkdir(parents=True)
        for name in (
            "JuliaMono-Regular.ttf",
            "JuliaMono-Bold.ttf",
            "JuliaMono-RegularItalic.ttf",
            "JuliaMono-BoldItalic.ttf",
        ):
            (fonts / name).write_bytes(b"")

        shutil.copy2(BUILD, self.paper / "scripta" / "build")
        (self.paper / "scripta" / "build").chmod(0o755)
        (self.paper / "scripta" / "verify-pdf-listings.py").write_text("# stub\n", encoding="utf-8")
        (self.paper / "scripta" / "verify-prose-probes.py").write_text("# stub\n", encoding="utf-8")

        self.published = self.paper / "05-four-purpose-built-irs.pdf"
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
printf '\\\\begin{thebibliography}{1}\\n\\\\bibitem{lattner2021mlir} Chris Lattner.\\n\\\\end{thebibliography}\\n' > "$name.bbl"
{
  printf 'cwd=%s\\n' "$PWD"
  printf 'bibinputs=%s\\n' "${BIBINPUTS-<unset>}"
} >> "${BIBTEX_LOG:?}"
""",
        )
        self.write_script(self.bindir / "pdftotext", "#!/bin/sh\nexit 0\n")
        self.write_script(
            self.bindir / "faber",
            """#!/bin/sh
case "$1" in
  --version) echo "${FABER_VERSION_STR:-faber 1.45.0}"; exit "${FABER_VERSION_RC:-0}" ;;
  targets)
    if [ "${FABER_DEVICE_RUNTIME_AVAIL:-1}" = 1 ]; then
      echo 'metal available=yes check=yes build=yes run=yes package=yes'
    fi
    exit 0
    ;;
  emit) echo 'console.print("output")'; exit 0 ;;
  check) exit "${FABER_CHECK_RC:-0}" ;;
  run)
    for arg in "$@"; do last="$arg"; done
    case "$*" in
      *"--target ts"*) printf "error: invalid value 'ts'\\n" >&2; exit 64 ;;
      *"--target go"*04_multi_target_oracle.fab*) printf 'Go build failed int64\\n' >&2; exit 70 ;;
      *"--device metal"*)
        echo 'selected backend `metal`' >&2
        if [ "${FABER_METAL_RC:-0}" != 0 ]; then
          printf '%s\\n' "${FABER_METAL_ERR:-metal kernel failed}" >&2
          exit "${FABER_METAL_RC}"
        fi
        ;;
    esac
    case "$last" in
      *01_hir_mir_pipeline.fab) printf '0\\n0\\n40\\n255\\n0\\n' ;;
      *02_air_autodiff.fab) printf 'val=0.5\\ndx[0]=0.0 dw[0]=0.0\\ndx[1]=0.0 dw[1]=0.0\\ndx[2]=-2.0 dw[2]=3.0\\ndx[3]=1.0 dw[3]=8.0\\n' ;;
      *03_kir_kernel_profiles.fab) printf '0.0\\n0.0\\n0.25\\n0.75\\n1.0\\n' ;;
      *04_multi_target_oracle.fab) printf '15\\n10\\n-10\\n0\\n' ;;
    esac
    exit "${FABER_RUN_RC:-0}"
    ;;
  *) exit 0 ;;
esac
""",
        )
        self.write_script(
            self.bindir / "system_profiler",
            """#!/bin/sh
if [ "${MOCK_METAL_GPU:-1}" = 1 ]; then
  echo '      Metal Support: Metal 3'
fi
exit 0
""",
        )
        self.write_script(
            self.bindir / "python3",
            f"""#!/bin/sh
case "$1" in
  *verify-prose-probes.py)
    printf 'probes\\n' >> "{self.call_log}"
    exit "${{PROBES_RC:-0}}"
    ;;
  *verify-pdf-listings.py)
    printf '%s\\n' "$@" > "{self.verifier_log}"
    exit "${{VERIFIER_RC:-0}}"
    ;;
esac
exit 0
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

    def test_verified_build_passes_faber_and_runs_probes(self) -> None:
        result = self.run_build()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Mode: verified", result.stdout)
        argv = self.verifier_log.read_text(encoding="utf-8").splitlines()
        self.assertIn("--faber", argv)
        self.assertEqual(Path(argv[argv.index("--faber") + 1]), self.bindir / "faber")
        calls = self.call_log.read_text(encoding="utf-8").splitlines()
        self.assertEqual(calls, ["probes", "hygiene"])

    def test_verified_build_refuses_without_faber(self) -> None:
        (self.bindir / "faber").unlink()
        result = self.run_build()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("faber", result.stderr)
        self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)
        self.assertFalse(self.verifier_log.is_file())

    def test_verified_build_refuses_wrong_faber_version(self) -> None:
        result = self.run_build(FABER_VERSION_STR="faber 1.32.0")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("faber 1.45.0", result.stderr)
        self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)

    def test_verified_build_fails_on_check_or_probe_failure(self) -> None:
        for override in ({"FABER_CHECK_RC": "1"}, {"PROBES_RC": "1"}):
            with self.subTest(override=override):
                self.verifier_log.unlink(missing_ok=True)
                result = self.run_build(**override)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)
                self.assertFalse(self.verifier_log.is_file())

    def test_unverified_and_skip_faber_modes(self) -> None:
        (self.bindir / "faber").unlink()
        (self.bindir / "pdftotext").unlink()
        for flag in ("--unverified", "--skip-faber"):
            with self.subTest(flag=flag):
                self.published.write_text(OLD_PDF, encoding="utf-8")
                result = self.run_build(flag)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("Mode: UNVERIFIED", result.stdout)
                self.assertEqual(self.published.read_text(encoding="utf-8"), NEW_PDF)

    def test_listing_or_hygiene_gate_failure_keeps_published_pdf(self) -> None:
        override_out = self.tmp / "override-out.pdf"
        for override in ({"VERIFIER_RC": "1"}, {"HYGIENE_RC": "1"}):
            with self.subTest(override=override):
                override_out.write_text(OLD_PDF, encoding="utf-8")
                result = self.run_build(PAPER_PDF_OUT=str(override_out), **override)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)
                self.assertEqual(override_out.read_text(encoding="utf-8"), OLD_PDF)

    def test_darwin_metal_unexpected_error_fails_build_while_unavailable_skips(self) -> None:
        if os.uname().sysname != "Darwin":
            self.skipTest("Darwin-only Metal parity gate")
        failed = self.run_build(FABER_METAL_RC="1", FABER_METAL_ERR="metal kernel trap")
        self.assertNotEqual(failed.returncode, 0)
        self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)

        for skip_env in ({"MOCK_METAL_GPU": "0", "FABER_METAL_RC": "1"}, {"FABER_DEVICE_RUNTIME_AVAIL": "0", "FABER_METAL_RC": "1"}):
            with self.subTest(skip_env=skip_env):
                self.published.write_text(OLD_PDF, encoding="utf-8")
                skipped = self.run_build(**skip_env)
                self.assertEqual(skipped.returncode, 0, skipped.stderr)
                self.assertIn("Skipping optional --device metal parity", skipped.stdout)
                self.assertEqual(self.published.read_text(encoding="utf-8"), NEW_PDF)

    def test_directory_paper_pdf_out_writes_main_pdf_cleanly(self) -> None:
        out_dir = self.tmp / "out-dir"
        out_dir.mkdir()
        result = self.run_build("--unverified", PAPER_PDF_OUT=str(out_dir))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((out_dir / "main.pdf").read_text(encoding="utf-8"), NEW_PDF)
        self.assertEqual(list(out_dir.glob(".paper-pdf-out.*")), [])

    def test_directory_at_resolved_paper_pdf_out_is_rejected(self) -> None:
        out_dir = self.tmp / "out-dir-conflict"
        (out_dir / "main.pdf").mkdir(parents=True)
        result = self.run_build("--unverified", PAPER_PDF_OUT=str(out_dir))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("existing directory", result.stderr)
        self.assertEqual(list((out_dir / "main.pdf").iterdir()), [])
        self.assertEqual(list(out_dir.glob(".paper-pdf-out.*")), [])

    def test_missing_log_file_refuses_to_publish(self) -> None:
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
""",
        )
        result = self.run_build("--unverified")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("log file missing", result.stderr)
        self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)

    def test_missing_pdftotext_refuses_to_publish(self) -> None:
        (self.bindir / "pdftotext").unlink()
        result = self.run_build()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("pdftotext", result.stderr)
        self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)

    def test_xelatex_fallback_finds_bibliography_and_cleans_outputs(self) -> None:
        (self.bindir / "tectonic").unlink()
        result = self.run_build()
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = self.bibtex_log.read_text(encoding="utf-8").splitlines()
        fields = dict(line.split("=", 1) for line in lines)
        self.assertEqual(fields["bibinputs"].split(":")[0], str(self.paper))
        self.assertFalse(Path(fields["cwd"]).exists())
        self.assertEqual(self.published.read_text(encoding="utf-8"), NEW_PDF)

    def test_overlapping_publications_use_independent_staging(self) -> None:
        real_cp = shutil.which("cp")
        (self.bindir / "cp").unlink()
        self.write_script(
            self.bindir / "cp",
            f'''#!/bin/sh
case "$2" in
  *05-four-purpose-built-irs*)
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
        env = {k: v for k, v in os.environ.items() if k not in {"BASH_ENV", "ENV", "FABER_BIN", "BIBINPUTS"}}
        env.update(PATH=str(self.bindir), BIBTEX_LOG=str(self.bibtex_log), TECTONIC_PDF=NEW_PDF, PAUSE_COPY="1")
        first = subprocess.Popen(
            [shutil.which("bash") or "/bin/bash", str(self.paper / "scripta" / "build")],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            deadline = time.monotonic() + 10
            while not (self.tmp / "copy-started").exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertTrue((self.tmp / "copy-started").exists())
            failed = self.run_build(VERIFIER_RC="1")
            self.assertNotEqual(failed.returncode, 0)
            second = self.run_build()
            self.assertEqual(second.returncode, 0, second.stderr)
            self.assertEqual(self.published.read_text(), NEW_PDF)
            (self.tmp / "release-copy").touch()
            stdout, stderr = first.communicate(timeout=10)
            self.assertEqual(first.returncode, 0, stdout + stderr)
            self.assertEqual(self.published.read_text(), "partial-finished")
            self.assertEqual(list(self.paper.glob(".05-four-purpose-built-irs.*")), [])
        finally:
            (self.tmp / "release-copy").touch()
            if first.poll() is None:
                first.kill()
                first.communicate()


if __name__ == "__main__":
    unittest.main()
