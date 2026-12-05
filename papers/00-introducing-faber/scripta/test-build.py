#!/usr/bin/env python3
"""Regression tests for `scripta/build` publication ordering (offline, stdlib only).

The build must run the PDF round-trip and public-hygiene gates against the freshly
compiled temporary PDF, and replace `00-introducing-faber.pdf` only after every
gate accepted it. Tectonic, pdftotext and the hygiene gate are stubbed so the tests
need no TeX installation, network access or real repository checkout.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PAPER_DIR = SCRIPT_DIR.parent


def write_stub(path: Path, body: str) -> None:
    path.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + body, encoding="utf-8")
    path.chmod(0o755)


class BuildPublishTest(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="paper00-build-test-"))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)

        self.paper = self.root / "papers" / "00-introducing-faber"
        (self.paper / "scripta").mkdir(parents=True)
        shutil.copy2(SCRIPT_DIR / "build", self.paper / "scripta" / "build")
        shutil.copy2(
            SCRIPT_DIR / "verify-pdf-listings.py",
            self.paper / "scripta" / "verify-pdf-listings.py",
        )
        shutil.copy2(PAPER_DIR / "main.tex", self.paper / "main.tex")
        shutil.copytree(PAPER_DIR / "examples", self.paper / "examples")

        fonts = self.root / "papers" / ".cache" / "fonts"
        fonts.mkdir(parents=True)
        for name in (
            "JuliaMono-Regular.ttf",
            "NotoSansMonoCJKsc-Regular.otf",
            "NotoSansMonoCJKsc-Bold.otf",
        ):
            (fonts / name).write_bytes(b"stub")

        (self.root / "scripta").mkdir()
        self.hygiene = self.root / "scripta" / "check-public-hygiene"
        write_stub(self.hygiene, "echo 'check-public-hygiene: clean'\n")

        self.bin = self.root / "bin"
        self.bin.mkdir()
        write_stub(
            self.bin / "tectonic",
            textwrap.dedent(
                """\
                outdir=""
                while [ "$#" -gt 0 ]; do
                  case "$1" in
                    --outdir) outdir="$2"; shift 2 ;;
                    *) shift ;;
                  esac
                done
                mkdir -p "$outdir"
                printf 'new pdf' > "$outdir/main.pdf"
                : > "$outdir/main.log"
                """
            ),
        )

        self.listings = self.root / "listings.txt"
        self.write_listings(self.paper / "examples")
        self.pdftotext_args = self.root / "pdftotext-args"
        write_stub(
            self.bin / "pdftotext",
            f'printf "%s\\n" "$@" > "{self.pdftotext_args}"\ncat "{self.listings}"\n',
        )

        self.published = self.paper / "00-introducing-faber.pdf"
        self.published.write_bytes(b"old pdf")

    def write_listings(self, examples_dir: Path) -> None:
        blocks = []
        for example in sorted(examples_dir.glob("*.fab")):
            lines = example.read_text(encoding="utf-8").splitlines()
            block = [f"  1  {lines[0]}"]
            block.extend(f"  {number} {line}" for number, line in enumerate(lines[1:], 2))
            blocks.append("\n".join(block))
        self.listings.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")

    def run_build(self, *, faber: Path | None = None) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        env["PATH"] = f"{self.bin}:{env['PATH']}"
        env.pop("FABER_BIN", None)
        env.pop("BASH_ENV", None)
        args = ["bash", str(self.paper / "scripta" / "build")]
        if faber is None:
            args.append("--skip-faber")
        else:
            env["FABER_BIN"] = str(faber)
        return subprocess.run(
            args,
            env=env,
            capture_output=True,
            text=True,
        )

    def test_round_trip_verifies_temporary_pdf(self) -> None:
        result = self.run_build()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        text_args = self.pdftotext_args.read_text(encoding="utf-8").splitlines()
        self.assertIn("-layout", text_args)
        self.assertNotIn(str(self.published), text_args)
        self.assertTrue(any(arg.endswith("/main.pdf") for arg in text_args), text_args)

    def test_failed_listing_gate_keeps_published_pdf(self) -> None:
        blocks = self.listings.read_text(encoding="utf-8").split("\n\n")
        self.listings.write_text("\n\n".join(blocks[:-1]) + "\n", encoding="utf-8")

        result = self.run_build()

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("did not match all examples", result.stderr)
        self.assertEqual(self.published.read_bytes(), b"old pdf")

    def test_failed_extracted_faber_check_keeps_published_pdf(self) -> None:
        faber = self.bin / "faber"
        write_stub(
            faber,
            f'if [ "$1" = check ] && [[ "$*" != *"{self.paper}/examples/"* ]]; then echo "rejected extracted listing" >&2; exit 1; fi\n'
            'echo "same output"\n',
        )
        result = self.run_build(faber=faber)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("rejected extracted listing", result.stderr)
        self.assertEqual(self.published.read_bytes(), b"old pdf")

    def test_failed_hygiene_gate_keeps_published_pdf(self) -> None:
        write_stub(self.hygiene, "echo 'hygiene failure' >&2\nexit 1\n")

        result = self.run_build()

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("hygiene failure", result.stderr)
        self.assertEqual(self.published.read_bytes(), b"old pdf")

    def test_passing_gates_replace_published_pdf(self) -> None:
        result = self.run_build()

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.published.read_bytes(), b"new pdf")


if __name__ == "__main__":
    unittest.main()
