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
