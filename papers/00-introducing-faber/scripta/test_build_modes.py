#!/usr/bin/env python3
"""Tests for the paper build's verified/unverified dependency gate."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
BUILD = SCRIPT_DIR / "build"
BASH = shutil.which("bash") or "/bin/bash"
DIRNAME = shutil.which("dirname") or "/usr/bin/dirname"


class BuildModeTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        (self.bin / "dirname").symlink_to(DIRNAME)

        self.faber = self.bin / "faber"
        self.faber.write_text(
            "#!/bin/sh\n"
            'if [ "${1:-}" = "--version" ]; then echo "faber test"; exit 0; fi\n'
            "exit 0\n",
            encoding="utf-8",
        )
        self.faber.chmod(0o755)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def run_build(self, *args: str, faber_bin: str | None = None) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env["PATH"] = str(self.bin)
        env.pop("BASH_ENV", None)
        env.pop("ENV", None)
        env.pop("FABER_BIN", None)
        env.pop("PDFTOTEXT", None)
        if faber_bin is not None:
            env["FABER_BIN"] = faber_bin
        return subprocess.run(
            [BASH, str(BUILD), *args],
            capture_output=True,
            text=True,
            env=env,
            timeout=30,
        )

    def output(self, result: subprocess.CompletedProcess[str]) -> str:
        return result.stdout + result.stderr

    def test_default_build_fails_without_faber(self) -> None:
        result = self.run_build(faber_bin=str(self.tmp / "missing-faber"))
        self.assertEqual(result.returncode, 69)
        self.assertIn("verified build requires a usable faber compiler", self.output(result))

    def test_default_build_fails_with_unusable_faber(self) -> None:
        broken = self.bin / "broken-faber"
        broken.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
        broken.chmod(0o755)
        result = self.run_build(faber_bin=str(broken))
        self.assertEqual(result.returncode, 69)
        self.assertIn("--version failed", self.output(result))

    def test_default_build_fails_without_pdftotext(self) -> None:
        result = self.run_build(faber_bin=str(self.faber))
        self.assertEqual(result.returncode, 69)
        self.assertIn("verified build requires pdftotext", self.output(result))

    def test_verified_check_deps_passes_with_both_dependencies(self) -> None:
        pdftotext = self.bin / "pdftotext"
        pdftotext.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        pdftotext.chmod(0o755)
        result = self.run_build("--check-deps", faber_bin=str(self.faber))
        self.assertEqual(result.returncode, 0, self.output(result))
        self.assertIn("Mode: verified", result.stdout)
        self.assertIn("Verified-build dependencies are available.", result.stdout)

    def test_verified_build_fails_if_pdftotext_disappears_after_preflight(self) -> None:
        proof = self.tmp / "proof"
        paper = proof / "papers" / "paper"
        scripts = paper / "scripta"
        scripts.mkdir(parents=True)
        build = scripts / "build"
        shutil.copy(BUILD, build)
        examples = paper / "examples"
        examples.mkdir()
        (examples / "example.fab").write_text("example\n", encoding="utf-8")
        fonts = proof / "papers" / ".cache" / "fonts"
        fonts.mkdir(parents=True)
        for name in ("JuliaMono-Regular.ttf", "NotoSansMonoCJKsc-Regular.otf", "NotoSansMonoCJKsc-Bold.otf"):
            (fonts / name).touch()
        for name in ("mkdir", "mktemp", "rm", "grep", "ls", "wc", "tr", "cp"):
            (self.bin / name).symlink_to(shutil.which(name))
        pdftotext = self.bin / "pdftotext"
        pdftotext.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        pdftotext.chmod(0o755)
        self.faber.write_text(
            f'#!/bin/sh\nif [ "$1" = run ]; then rm -f "{pdftotext}"; fi\nexit 0\n',
            encoding="utf-8",
        )
        tectonic = self.bin / "tectonic"
        tectonic.write_text(
            '#!/bin/sh\nwhile [ "$1" != "--outdir" ]; do shift; done\n'
            'shift\nprintf pdf > "$1/main.pdf"\n', encoding="utf-8",
        )
        tectonic.chmod(0o755)
        env = os.environ.copy()
        env.pop("BASH_ENV", None)
        env.pop("ENV", None)
        env.update(PATH=str(self.bin), FABER_BIN=str(self.faber))
        result = subprocess.run([BASH, str(build)], capture_output=True, text=True, env=env, timeout=30)
        self.assertEqual(result.returncode, 69, self.output(result))
        self.assertIn("verified build requires pdftotext for PDF listing", self.output(result))

    def test_full_build_passes_compiler_only_in_verified_mode(self) -> None:
        proof = self.tmp / "proof"
        paper = proof / "papers" / "paper"
        scripts = paper / "scripta"
        scripts.mkdir(parents=True)
        build = scripts / "build"
        shutil.copy(BUILD, build)
        examples = paper / "examples"
        examples.mkdir()
        (examples / "example.fab").write_text("example\n", encoding="utf-8")
        fonts = proof / "papers" / ".cache" / "fonts"
        fonts.mkdir(parents=True)
        for name in ("JuliaMono-Regular.ttf", "NotoSansMonoCJKsc-Regular.otf", "NotoSansMonoCJKsc-Bold.otf"):
            (fonts / name).touch()
        for name in ("mkdir", "mktemp", "rm", "grep", "ls", "wc", "tr", "cp"):
            (self.bin / name).symlink_to(shutil.which(name))
        log = self.tmp / "calls"
        self.faber.write_text(f'#!/bin/sh\necho "faber $*" >> "{log}"\n', encoding="utf-8")
        for name, body in {
            "pdftotext": "exit 0",
            "python3": f'echo "python $*" >> "{log}"',
            "tectonic": 'while [ "$1" != "--outdir" ]; do shift; done; shift; echo pdf > "$1/main.pdf"',
        }.items():
            tool = self.bin / name
            tool.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
            tool.chmod(0o755)
        hygiene = proof / "scripta" / "check-public-hygiene"
        hygiene.parent.mkdir()
        hygiene.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        hygiene.chmod(0o755)
        env = os.environ.copy()
        env.pop("BASH_ENV", None)
        env.pop("ENV", None)
        env.update(PATH=str(self.bin), FABER_BIN=str(self.faber))
        for args in ((), ("--unverified",)):
            log.unlink(missing_ok=True)
            result = subprocess.run([BASH, str(build), *args], capture_output=True, text=True, env=env, timeout=30)
            self.assertEqual(result.returncode, 0, self.output(result))
            calls = log.read_text(encoding="utf-8")
            self.assertIn("verify-pdf-listings.py", calls)
            if args:
                self.assertNotIn("faber ", calls)
                self.assertNotIn("--faber", calls)
                self.assertIn("Mode: UNVERIFIED", self.output(result))
            else:
                self.assertIn(f"faber check --deny-warnings {examples / 'example.fab'}", calls)
                self.assertIn(f"--faber {self.faber}", calls)
                self.assertIn("Mode: verified", self.output(result))

    def test_unverified_check_deps_skips_dependencies(self) -> None:
        result = self.run_build("--check-deps", "--unverified")
        self.assertEqual(result.returncode, 0, self.output(result))
        self.assertIn("Mode: UNVERIFIED", result.stderr)
        self.assertNotIn("Mode: verified", result.stdout)

    def test_skip_faber_alias_selects_unverified_mode(self) -> None:
        result = self.run_build("--check-deps", "--skip-faber")
        self.assertEqual(result.returncode, 0, self.output(result))
        self.assertIn("Mode: UNVERIFIED", result.stderr)


if __name__ == "__main__":
    unittest.main()
