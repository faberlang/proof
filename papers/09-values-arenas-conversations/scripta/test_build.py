#!/usr/bin/env python3
"""Regression tests for verification modes, log audits, and atomic publication in scripta/build."""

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
    "printf",
    "python3",
    "rm",
    "tr",
    "wc",
)

OLD_PDF = "published-pdf-before-this-build"
NEW_PDF = "candidate-pdf-from-this-build"


class Paper09BuildTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="paper09-build-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

        self.root = self.tmp / "proof"
        self.paper = self.root / "papers" / "09-values-arenas-conversations"
        (self.paper / "scripta").mkdir(parents=True)
        (self.paper / "examples").mkdir()
        (self.root / "scripta").mkdir(parents=True)

        for name in (
            "01_three_tier_acquisition.fab",
            "02_frame_arena_tensors.fab",
            "03_callable_discipline.fab",
            "04_statement_async_generators.fab",
            "05_route_conversations.fab",
        ):
            (self.paper / "examples" / name).write_text("main { }\n", encoding="utf-8")

        (self.paper / "main.tex").write_text("\\documentclass{article}\n", encoding="utf-8")

        fonts = self.root / "papers" / ".cache" / "fonts"
        fonts.mkdir(parents=True)
        (fonts / "JuliaMono-Regular.ttf").write_bytes(b"")

        shutil.copy2(BUILD, self.paper / "scripta" / "build")
        (self.paper / "scripta" / "build").chmod(0o755)

        self.published = self.paper / "09-values-arenas-conversations.pdf"
        self.published.write_text(OLD_PDF, encoding="utf-8")

        self.bindir = self.tmp / "bin"
        self.bindir.mkdir()
        for tool in HOST_TOOLS:
            resolved = shutil.which(tool)
            if resolved is not None and not (self.bindir / tool).exists():
                os.symlink(resolved, self.bindir / tool)

        self.write_script(self.root / "scripta" / "check-public-hygiene", "#!/bin/sh\nexit 0\n")
        self.write_script(self.paper / "scripta" / "verify-prose-probes.py", "#!/usr/bin/env python3\nimport sys\nsys.exit(0)\n")
        self.write_script(self.paper / "scripta" / "verify-pdf-listings.py", "#!/usr/bin/env python3\nimport sys\nsys.exit(0)\n")
        self.write_script(
            self.bindir / "tectonic",
            "#!/bin/sh\n"
            "outdir=\"\"\n"
            "while [ \"$#\" -gt 0 ]; do\n"
            "  case \"$1\" in\n"
            "    --outdir) outdir=\"$2\"; shift 2 ;;\n"
            "    *) shift ;;\n"
            "  esac\n"
            "done\n"
            f"printf '%s' '{NEW_PDF}' > \"$outdir/main.pdf\"\n"
            "printf '%s\\n' 'Output written on main.pdf (10 pages).' > \"$outdir/main.log\"\n",
        )

    def write_script(self, path: Path, content: str) -> None:
        path.write_text(content, encoding="utf-8")
        path.chmod(0o755)

    def run_build(self, *args: str, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        env = {"PATH": str(self.bindir), "HOME": str(self.tmp)}
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            [str(self.paper / "scripta" / "build"), *args],
            cwd=str(self.paper),
            env=env,
            capture_output=True,
            text=True,
        )

    def test_verified_fails_closed_without_pdftotext(self) -> None:
        res = self.run_build()
        self.assertEqual(res.returncode, 69)
        self.assertIn("pdftotext", res.stderr)
        self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)

    def test_verified_fails_closed_without_faber(self) -> None:
        self.write_script(self.bindir / "pdftotext", "#!/bin/sh\nexit 0\n")
        res = self.run_build()
        self.assertEqual(res.returncode, 69)
        self.assertIn("usable faber compiler", res.stderr)
        self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)

    def test_verified_rejects_wrong_faber_version(self) -> None:
        self.write_script(self.bindir / "pdftotext", "#!/bin/sh\nexit 0\n")
        self.write_script(self.bindir / "faber", "#!/bin/sh\necho 'faber 1.32.0'\n")
        res = self.run_build()
        self.assertEqual(res.returncode, 69)
        self.assertIn("faber 1.33.0", res.stderr)
        self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)

    def test_unverified_succeeds_without_faber_and_publishes_atomically(self) -> None:
        res = self.run_build("--unverified")
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertEqual(self.published.read_text(encoding="utf-8"), NEW_PDF)

    def test_overfull_hbox_blocks_publication_and_preserves_old_pdf(self) -> None:
        self.write_script(
            self.bindir / "tectonic",
            "#!/bin/sh\n"
            "outdir=\"\"\n"
            "while [ \"$#\" -gt 0 ]; do\n"
            "  case \"$1\" in\n"
            "    --outdir) outdir=\"$2\"; shift 2 ;;\n"
            "    *) shift ;;\n"
            "  esac\n"
            "done\n"
            f"printf '%s' '{NEW_PDF}' > \"$outdir/main.pdf\"\n"
            "printf '%s\\n' 'Overfull \\hbox (4.2pt too wide) in paragraph at lines 10--12' > \"$outdir/main.log\"\n",
        )
        res = self.run_build("--unverified")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("Overfull", res.stderr)
        self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)

    def test_listing_verifier_failure_preserves_old_pdf(self) -> None:
        self.write_script(self.bindir / "pdftotext", "#!/bin/sh\nexit 0\n")
        self.write_script(self.paper / "scripta" / "verify-pdf-listings.py", "#!/usr/bin/env python3\nimport sys\nsys.exit(1)\n")
        res = self.run_build("--unverified")
        self.assertNotEqual(res.returncode, 0)
        self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)

    def test_wrapped_undefined_reference_blocks_publication(self) -> None:
        self.write_script(
            self.bindir / "tectonic",
            "#!/bin/sh\n"
            "outdir=\"\"\n"
            "while [ \"$#\" -gt 0 ]; do\n"
            "  case \"$1\" in\n"
            "    --outdir) outdir=\"$2\"; shift 2 ;;\n"
            "    *) shift ;;\n"
            "  esac\n"
            "done\n"
            f"printf '%s' '{NEW_PDF}' > \"$outdir/main.pdf\"\n"
            "printf '%s\\n' \"LaTeX Warning: Reference \\`sec:missing' on page 3\" > \"$outdir/main.log\"\n"
            "printf '%s\\n' '               undefined on input line 42.' >> \"$outdir/main.log\"\n"
            "printf '%s\\n' 'LaTeX Warning: There were undefined references.' >> \"$outdir/main.log\"\n",
        )
        res = self.run_build("--unverified")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("undefined citation or cross-reference", res.stderr)
        self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)

    def test_hygiene_failure_preserves_published_and_pdf_out(self) -> None:
        alt_pdf = self.tmp / "alt-out.pdf"
        alt_pdf.write_text(OLD_PDF, encoding="utf-8")
        self.write_script(self.root / "scripta" / "check-public-hygiene", "#!/bin/sh\necho 'hygiene failed' >&2\nexit 1\n")
        res = self.run_build("--unverified", extra_env={"PAPER_PDF_OUT": str(alt_pdf)})
        self.assertNotEqual(res.returncode, 0)
        self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)
        self.assertEqual(alt_pdf.read_text(encoding="utf-8"), OLD_PDF)

    def test_pdf_out_directory_writes_main_pdf_without_stage_files(self) -> None:
        out_dir = self.tmp / "pdf-dir"
        out_dir.mkdir()
        res = self.run_build("--unverified", extra_env={"PAPER_PDF_OUT": str(out_dir)})
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertEqual((out_dir / "main.pdf").read_text(encoding="utf-8"), NEW_PDF)
        self.assertEqual([p.name for p in out_dir.iterdir()], ["main.pdf"])

    def test_pdf_out_directory_colliding_with_main_pdf_dir_fails_cleanly(self) -> None:
        out_dir = self.tmp / "pdf-dir-collision"
        child_dir = out_dir / "main.pdf"
        child_dir.mkdir(parents=True)
        res = self.run_build("--unverified", extra_env={"PAPER_PDF_OUT": str(out_dir)})
        self.assertEqual(res.returncode, 73)
        self.assertIn("existing directory", res.stderr)
        self.assertEqual(list(child_dir.iterdir()), [])
        self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)

    def test_pdf_out_beneath_canonical_pdf_rejected_without_blocking_next_build(self) -> None:
        self.published.unlink()
        res = self.run_build("--unverified", extra_env={"PAPER_PDF_OUT": "09-values-arenas-conversations.pdf/copy.pdf"})
        self.assertEqual(res.returncode, 73)
        self.assertIn("beneath the canonical PDF path", res.stderr)
        self.assertFalse(self.published.exists())

        res_ok = self.run_build("--unverified")
        self.assertEqual(res_ok.returncode, 0, msg=res_ok.stderr)
        self.assertEqual(self.published.read_text(encoding="utf-8"), NEW_PDF)

    def test_pdf_out_symlink_replaces_link_and_preserves_target(self) -> None:
        backing = self.tmp / "backing.pdf"
        backing.write_text(OLD_PDF, encoding="utf-8")
        link = self.tmp / "out-link.pdf"
        os.symlink(backing, link)
        res = self.run_build("--unverified", extra_env={"PAPER_PDF_OUT": str(link)})
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertEqual(backing.read_text(encoding="utf-8"), OLD_PDF)
        self.assertFalse(link.is_symlink())
        self.assertEqual(link.read_text(encoding="utf-8"), NEW_PDF)

    def test_pdf_out_symlink_parent_dotdot_resolves_real_parent(self) -> None:
        out_root = self.tmp / "out"
        actual_nested = out_root / "actual" / "nested"
        actual_nested.mkdir(parents=True)
        unrelated = out_root / "report.pdf"
        unrelated.write_text(OLD_PDF, encoding="utf-8")
        link = out_root / "link"
        os.symlink(actual_nested, link)

        res = self.run_build("--unverified", extra_env={"PAPER_PDF_OUT": f"{link}/../report.pdf"})
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertEqual(unrelated.read_text(encoding="utf-8"), OLD_PDF)
        self.assertEqual((out_root / "actual" / "report.pdf").read_text(encoding="utf-8"), NEW_PDF)


if __name__ == "__main__":
    unittest.main()
