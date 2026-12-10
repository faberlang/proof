#!/usr/bin/env python3
"""Regression tests for verification modes and publication ordering in Paper 04 scripta/build."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

BUILD = Path(__file__).resolve().parent / "build"

HOST_TOOLS = (
    "awk",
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

EXPECTED_FONT_SHA256 = {
    "NotoSansMonoCJKsc-Regular.otf": "ec04cc376b34887cedbdf84074e2e226ed2761eeabdcb9173fc1dd7bfd153ef7",
    "NotoSansMonoCJKsc-Bold.otf": "a452fedfc0619e43e080b7b861ce34cbd3ec4fbcea495bf8c402a5a02a5dcbdc",
    "NotoSansMonoCJKtc-Regular.otf": "82a040aed900bba51b5990bc158a86b264c8ad5071a2d8911e8696350e0794b3",
    "NotoSansDevanagari-Regular.ttf": "385e78e6359a9d88a0f243d53b1209d7548361ba2194e2b9ec779bcaa7e8949d",
    "NotoSansArabic-Regular.ttf": "ceea25b464a656dc3b26849bab9356740401af62aedf1bfa8b7f0d9b75925b1b",
    "NotoSansThai-Regular.ttf": "404ddfb5ed0aaa6b6ec8a85700d682978992062d67da93903967b56cbd9a4acc",
}

OLD_PDF = "published-pdf-before-this-build"
NEW_PDF = "candidate-pdf-from-this-build"


class Paper04BuildPublicationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="paper04-build-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

        self.paper = self.tmp / "papers root" / "04-sealed-locales"
        (self.paper / "scripta").mkdir(parents=True)
        (self.paper / "examples").mkdir()
        for name in (
            "01_word_audit.fab",
            "02_word_audit_la.fab",
            "03_word_audit_zh.fab",
            "04_preserve_and_collide.fab",
            "05_display_tokens.fab",
        ):
            (self.paper / "examples" / name).write_text("main {}\n", encoding="utf-8")
        (self.paper / "main.tex").write_text("\\documentclass{article}\n", encoding="utf-8")
        (self.paper / "references.bib").write_text(
            "@article{naur1963algol60,\n  author = {Peter Naur},\n"
            "  title = {Revised Report on {ALGOL} 60},\n  journal = {CACM},\n  year = {1963}\n}\n",
            encoding="utf-8",
        )

        # Pre-seed the font cache so tests never download from the network.
        self.fonts = self.tmp / "papers root" / ".cache" / "fonts"
        self.fonts.mkdir(parents=True)
        (self.fonts / "JuliaMono-Regular.ttf").write_bytes(b"")
        for name, digest in EXPECTED_FONT_SHA256.items():
            (self.fonts / name).write_text(f"{digest}\n", encoding="utf-8")

        shutil.copy2(BUILD, self.paper / "scripta" / "build")
        (self.paper / "scripta" / "build").chmod(0o755)

        self.published = self.paper / "04-sealed-locales.pdf"
        self.published.write_text(OLD_PDF, encoding="utf-8")

        self.bindir = self.tmp / "bin"
        self.bindir.mkdir()
        for tool in HOST_TOOLS:
            resolved = shutil.which(tool)
            if resolved is not None and not (self.bindir / tool).exists():
                os.symlink(resolved, self.bindir / tool)

        self.call_log = self.tmp / "calls.log"
        self.verifier_log = self.tmp / "verifier.log"
        self.probes_log = self.tmp / "probes.log"
        self.tectonic_log = self.tmp / "tectonic.log"
        self.bibtex_log = self.tmp / "bibtex.log"

        self.write_script(
            self.bindir / "sha256sum",
            """#!/bin/sh
content="$(cat "$1")"
case "$content" in
  [0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f])
    printf '%s  %s\n' "$content" "$1"
    ;;
  *)
    printf '0000000000000000000000000000000000000000000000000000000000000000  %s\n' "$1"
    ;;
esac
""",
        )

        self.write_script(
            self.bindir / "tectonic",
            f"""#!/bin/sh
printf 'tectonic\\n' >> "{self.tectonic_log}"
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
  echo "bibtex: cannot find $bib.bib" >&2
  exit 1
fi
printf '\\\\begin{thebibliography}{1}\\n\\\\bibitem{naur1963algol60} Naur.\\n\\\\end{thebibliography}\\n' > "$name.bbl"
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
  --version) echo "${FABER_VERSION_STR:-faber 1.33.0}"; exit "${FABER_VERSION_RC:-0}" ;;
  check) exit "${FABER_CHECK_RC:-0}" ;;
  convert) printf 'main {}\\n'; exit "${FABER_CONVERT_RC:-0}" ;;
  test) echo 'test result: ok. 1 passed; 0 failed; 0 blocked; 0 skipped'; exit 0 ;;
  run)
    case "$2" in
      *01_word_audit.fab|*02_word_audit_la.fab|*03_word_audit_zh.fab)
        printf 'ok:almanac/canamla n=3 w=6\\nfallback: empty\\n' ;;
      *04_preserve_and_collide.fab)
        printf 'sum=42\\n' ;;
      *05_display_tokens.fab)
        printf 'true | false | none | tuple [1, 2]\\n' ;;
      *)
        printf 'polyglot: 30\\n' ;;
    esac
    exit "${FABER_RUN_RC:-0}" ;;
  *) exit 0 ;;
esac
""",
        )
        self.write_script(
            self.bindir / "python3",
            f"""#!/bin/sh
case "$1" in
  *verify-prose-probes.py)
    printf '%s\\n' "$@" > "{self.probes_log}"
    exit "${{PROSE_PROBE_RC:-0}}"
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

    def test_verified_build_passes_faber_to_listing_verifier(self) -> None:
        result = self.run_build()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Mode: verified", result.stdout)
        argv = self.verifier_log.read_text(encoding="utf-8").splitlines()
        self.assertIn("--faber", argv)
        self.assertEqual(Path(argv[argv.index("--faber") + 1]), self.bindir / "faber")
        self.assertEqual(self.published.read_text(encoding="utf-8"), NEW_PDF)

    def test_verified_build_rejects_wrong_faber_version(self) -> None:
        result = self.run_build(FABER_VERSION_STR="faber 1.32.0")
        self.assertEqual(result.returncode, 69)
        self.assertIn("faber 1.33.0", result.stderr)
        self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)

    def test_verified_build_refuses_without_faber(self) -> None:
        (self.bindir / "faber").unlink()
        result = self.run_build()
        self.assertEqual(result.returncode, 69)
        self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)

    def test_verified_build_refuses_without_pdftotext(self) -> None:
        (self.bindir / "pdftotext").unlink()
        result = self.run_build()
        self.assertEqual(result.returncode, 69)
        self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)

    def test_unverified_build_works_without_faber_or_pdftotext(self) -> None:
        (self.bindir / "faber").unlink()
        (self.bindir / "pdftotext").unlink()
        result = self.run_build("--unverified")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.published.read_text(encoding="utf-8"), NEW_PDF)

    def test_listing_gate_failure_keeps_old_pdf(self) -> None:
        result = self.run_build(VERIFIER_RC="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)
        self.assertFalse(self.call_log.is_file())

    def test_hygiene_gate_failure_keeps_old_pdf(self) -> None:
        result = self.run_build(HYGIENE_RC="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)

    def test_hygiene_gate_failure_preserves_existing_paper_pdf_out(self) -> None:
        export_pdf = self.tmp / "exported.pdf"
        export_pdf.write_text(OLD_PDF, encoding="utf-8")
        result = self.run_build(HYGIENE_RC="1", PAPER_PDF_OUT=str(export_pdf))
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(export_pdf.read_text(encoding="utf-8"), OLD_PDF)
        self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)

    def test_prose_probe_gate_failure_keeps_old_pdf(self) -> None:
        (self.paper / "scripta" / "verify-prose-probes.py").write_text("#!/usr/bin/env python3\n", encoding="utf-8")
        result = self.run_build(PROSE_PROBE_RC="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue(self.probes_log.is_file(), "verify-prose-probes.py should have been invoked")
        self.assertFalse(self.tectonic_log.is_file(), "LaTeX compilation must not run after prose probe failure")
        self.assertFalse(self.verifier_log.is_file(), "listing verifier must not run after prose probe failure")
        self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)
        self.assertFalse(self.call_log.is_file())

    def test_directory_paper_pdf_out_writes_main_pdf_cleanly(self) -> None:
        out_dir = self.tmp / "out-dir"
        out_dir.mkdir()
        result = self.run_build("--unverified", PAPER_PDF_OUT=str(out_dir))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((out_dir / "main.pdf").read_text(encoding="utf-8"), NEW_PDF)
        self.assertEqual(list(out_dir.glob(".paper04-export.*")), [])

    def test_directory_at_resolved_paper_pdf_out_is_rejected(self) -> None:
        out_dir = self.tmp / "out-dir-conflict"
        (out_dir / "main.pdf").mkdir(parents=True)
        result = self.run_build("--unverified", PAPER_PDF_OUT=str(out_dir))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("existing directory", result.stderr)
        self.assertEqual(list((out_dir / "main.pdf").iterdir()), [])
        self.assertEqual(list(out_dir.glob(".paper04-export.*")), [])

    def test_tampered_cached_font_redownloads_and_rejects_bad_checksum(self) -> None:
        target_font = self.fonts / "NotoSansThai-Regular.ttf"
        target_font.write_text("tampered\n", encoding="utf-8")
        self.write_script(
            self.bindir / "curl",
            """#!/bin/sh
out=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    -o) out="$2"; shift 2 ;;
    *) shift ;;
  esac
done
printf '%s\n' "${CURL_PAYLOAD:-bad}" > "$out"
""",
        )
        # Bad download checksum fails closed without replacing the cached file or publishing.
        failed = self.run_build("--unverified", CURL_PAYLOAD="still-tampered")
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("SHA-256 mismatch", failed.stderr)
        self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)

        # Valid download checksum repairs the cache and allows the build to succeed.
        valid_digest = EXPECTED_FONT_SHA256["NotoSansThai-Regular.ttf"]
        repaired = self.run_build("--unverified", CURL_PAYLOAD=valid_digest)
        self.assertEqual(repaired.returncode, 0, repaired.stderr)
        self.assertEqual(target_font.read_text(encoding="utf-8").strip(), valid_digest)
        self.assertEqual(self.published.read_text(encoding="utf-8"), NEW_PDF)

    def test_xelatex_fallback_preserves_bibinputs(self) -> None:
        (self.bindir / "tectonic").unlink()
        inherited = self.tmp / "inherited bib dir"
        inherited.mkdir()
        result = self.run_build(BIBINPUTS=str(inherited))
        self.assertEqual(result.returncode, 0, result.stderr)
        fields = dict(
            line.split("=", 1) for line in self.bibtex_log.read_text(encoding="utf-8").splitlines()
        )
        self.assertEqual(fields["bibinputs"].split(":"), [str(self.paper), str(inherited)])
        self.assertFalse(Path(fields["cwd"]).exists())


if __name__ == "__main__":
    unittest.main()
