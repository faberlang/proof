#!/usr/bin/env python3
"""Regression tests for verified and explicitly unverified paper builds."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

PAPER = Path(__file__).resolve().parents[1]


class BuildModes(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.paper = root / 'proof/papers/00-introducing-faber'
        self.paper.mkdir(parents=True)
        shutil.copytree(PAPER / 'scripta', self.paper / 'scripta')
        shutil.copytree(PAPER / 'examples', self.paper / 'examples')
        fonts = self.paper.parent / '.cache/fonts'
        fonts.mkdir(parents=True)
        for name in ('JuliaMono-Regular.ttf', 'NotoSansMonoCJKsc-Regular.otf', 'NotoSansMonoCJKsc-Bold.otf'):
            (fonts / name).touch()
        hygiene = root / 'proof/scripta/check-public-hygiene'
        hygiene.parent.mkdir()
        hygiene.write_text('#!/bin/sh\nexit 0\n')
        hygiene.chmod(0o755)
        self.bin = root / 'bin'
        self.bin.mkdir()
        for name in ('dirname', 'basename', 'mkdir', 'mktemp', 'rm', 'grep', 'tail', 'ls', 'wc', 'tr', 'cp', 'python3'):
            (self.bin / name).symlink_to(shutil.which(name))
        self.script('tectonic', 'while [ "$1" != "--outdir" ]; do shift; done\nshift\ntouch "$1/main.pdf" "$1/main.log"\n')
        (self.bin / 'touch').symlink_to(shutil.which('touch'))
        self.log = root / 'faber.log'
        self.env = dict(os.environ, PATH=str(self.bin), FABER_BIN=str(self.bin / 'faber'), FABER_LOG=str(self.log), BASH_ENV='/dev/null')

    def script(self, name, body):
        path = self.bin / name
        path.write_text('#!/bin/sh\n' + body)
        path.chmod(0o755)
        return path

    def compiler(self, extra=''):
        self.script('faber', 'echo "$*" >> "$FABER_LOG"\n' + extra + '\nexit 0\n')

    def pdftotext(self):
        # Real extractor sees the same numbered listings a PDF text extraction emits.
        text = '\n\n'.join('\n'.join(f'{i}  {line}' for i, line in enumerate(p.read_text().splitlines(), 1))
                           for p in sorted((self.paper / 'examples').glob('*.fab')))
        fixture = self.paper / 'extracted.txt'
        fixture.write_text(text)
        self.script('pdftotext', f'/bin/cat "{fixture}"\n')

    def build(self, *args):
        return subprocess.run(['/bin/bash', str(self.paper / 'scripta/build'), *args], env=self.env,
                              text=True, capture_output=True)

    def test_missing_and_unusable_compiler(self):
        for setup in (lambda: None, lambda: self.script('faber', 'exit 1\n')):
            setup()
            result = self.build()
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('usable Faber compiler', result.stderr)

    def test_missing_pdftotext(self):
        self.compiler()
        result = self.build()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('pdftotext is required', result.stderr)

    def test_verified_invokes_real_extractor_and_compiler(self):
        self.compiler('case "$1" in run) echo same;; esac')
        self.pdftotext()
        result = self.build()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('Mode: verified', result.stdout)
        self.assertIn('passed `faber check --deny-warnings`', result.stdout)
        checks = [line for line in self.log.read_text().splitlines() if line.startswith('check --deny-warnings')]
        self.assertEqual(len(checks), 2 * len(list((self.paper / 'examples').glob('*.fab'))))

    def test_unverified_build_without_dependencies(self):
        for flag in ('--unverified', '--skip-faber'):
            result = self.build(flag)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('Mode: UNVERIFIED', result.stdout)
            self.assertIn('skipping PDF listing comparison', result.stderr)

    def test_extracted_compiler_failure_is_fatal(self):
        self.compiler('case "$*" in *examples/*.fab) ;; *check*".fab") exit 1;; esac\ncase "$1" in run) echo same;; esac')
        self.pdftotext()
        result = self.build()
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('PDF-extracted listing', result.stderr)

    def test_compiler_disappearing_after_preflight_is_fatal(self):
        self.compiler('if [ "$1" = "--version" ]; then /bin/rm "$0"; fi')
        self.pdftotext()
        self.assertNotEqual(self.build().returncode, 0)

    def test_relative_compiler_path_survives_directory_change(self):
        self.compiler('case "$1" in run) echo same;; esac')
        self.pdftotext()
        self.env['FABER_BIN'] = os.path.relpath(self.bin / 'faber')
        result = self.build()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_source_failure_is_fatal(self):
        self.compiler('case "$1" in check) exit 1;; esac')
        self.pdftotext()
        self.assertNotEqual(self.build().returncode, 0)

    def test_pdftotext_failure_after_preflight_is_fatal(self):
        self.compiler('case "$1" in run) echo same;; esac')
        self.script('pdftotext', 'exit 1\n')
        self.assertNotEqual(self.build().returncode, 0)


if __name__ == '__main__':
    unittest.main()
