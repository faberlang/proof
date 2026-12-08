#!/usr/bin/env python3
"""Regression tests for verification modes, receipt checks, log audits, and atomic publication in scripta/build."""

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
    "diff",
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


class Paper11BuildTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="paper11-build-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

        self.root = self.tmp / "proof"
        self.paper = self.root / "papers" / "11-binary-is-the-documentation"
        (self.paper / "scripta").mkdir(parents=True)
        (self.paper / "examples").mkdir()
        (self.paper / "runs" / "2026-12-08-v1.33.0").mkdir(parents=True)
        (self.root / "scripta").mkdir(parents=True)

        for name in (
            "01_policy_numerics.fab",
            "02_tensor_matmul.fab",
            "03_sealed_locale_la.fab",
        ):
            (self.paper / "examples" / name).write_text("main { }\n", encoding="utf-8")

        (self.paper / "main.tex").write_text("\\documentclass{article}\n", encoding="utf-8")

        fonts = self.root / "papers" / ".cache" / "fonts"
        fonts.mkdir(parents=True)
        (fonts / "JuliaMono-Regular.ttf").write_bytes(b"")

        shutil.copy2(BUILD, self.paper / "scripta" / "build")
        (self.paper / "scripta" / "build").chmod(0o755)

        self.published = self.paper / "11-binary-is-the-documentation.pdf"
        self.published.write_text(OLD_PDF, encoding="utf-8")

        self.bindir = self.tmp / "bin"
        self.bindir.mkdir()
        for tool in HOST_TOOLS:
            resolved = shutil.which(tool)
            if resolved is not None and not (self.bindir / tool).exists():
                os.symlink(resolved, self.bindir / tool)

        self.write_script(self.root / "scripta" / "check-public-hygiene", "#!/bin/sh\nexit 0\n")
        self.write_script(self.paper / "scripta" / "verify-receipts.py", "#!/usr/bin/env python3\nimport sys\nsys.exit(0)\n")
        self.write_script(self.paper / "scripta" / "verify-example-probes.py", "#!/usr/bin/env python3\nimport sys\nsys.exit(0)\n")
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
            "printf '%s\\n' 'Output written on main.pdf (14 pages).' > \"$outdir/main.log\"\n",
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

    def test_receipt_verifier_failure_blocks_publication(self) -> None:
        self.write_script(self.paper / "scripta" / "verify-receipts.py", "#!/usr/bin/env python3\nimport sys\nsys.exit(1)\n")
        res = self.run_build("--unverified")
        self.assertNotEqual(res.returncode, 0)
        self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)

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

    def test_missing_glyph_blocks_publication(self) -> None:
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
            "printf '%s\\n' 'Missing character: There is no X in font foo!' > \"$outdir/main.log\"\n",
        )
        res = self.run_build("--unverified")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("missing Unicode glyph", res.stderr)
        self.assertEqual(self.published.read_text(encoding="utf-8"), OLD_PDF)

    def test_listing_verifier_failure_preserves_old_pdf(self) -> None:
        self.write_script(self.bindir / "pdftotext", "#!/bin/sh\nexit 0\n")
        self.write_script(self.paper / "scripta" / "verify-pdf-listings.py", "#!/usr/bin/env python3\nimport sys\nsys.exit(1)\n")
        res = self.run_build("--unverified")
        self.assertNotEqual(res.returncode, 0)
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

    def test_pdf_out_beneath_canonical_pdf_rejected_without_blocking_next_build(self) -> None:
        self.published.unlink()
        res = self.run_build("--unverified", extra_env={"PAPER_PDF_OUT": "11-binary-is-the-documentation.pdf/copy.pdf"})
        self.assertEqual(res.returncode, 73)
        self.assertIn("beneath the canonical PDF path", res.stderr)
        self.assertFalse(self.published.exists())

        res_ok = self.run_build("--unverified")
        self.assertEqual(res_ok.returncode, 0, msg=res_ok.stderr)
        self.assertEqual(self.published.read_text(encoding="utf-8"), NEW_PDF)


class AuditRawTranscriptsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="paper11-audit-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.script = Path(__file__).resolve().parent / "audit-raw-transcripts.py"

    def _write_export(self, slug: str, events: list[dict]) -> Path:
        d = self.tmp / "runs" / slug
        d.mkdir(parents=True)
        p = d / "opencode-export.json"
        import json

        p.write_text(json.dumps({"messages": events}), encoding="utf-8")
        return p

    def test_denied_reads_and_bare_symlink_do_not_count_as_read_norma(self) -> None:
        import json

        fac = self.tmp / "factorial.jsonl"
        fac.write_text(
            "\n".join(
                [
                    json.dumps({"trial_slug": "t_denied", "ablation_arm": "diagnostics-only"}),
                    json.dumps({"trial_slug": "t_symlink", "ablation_arm": "diagnostics-only"}),
                    json.dumps({"trial_slug": "t_glob_only", "ablation_arm": "diagnostics-only"}),
                    json.dumps({"trial_slug": "t_dir_read", "ablation_arm": "diagnostics-only"}),
                    json.dumps({"trial_slug": "t_ls_plus_other_cat", "ablation_arm": "diagnostics-only"}),
                    json.dumps({"trial_slug": "t_rg_l_plus_other_cat", "ablation_arm": "diagnostics-only"}),
                    json.dumps({"trial_slug": "t_mixed_grep_h", "ablation_arm": "diagnostics-only"}),
                    json.dumps({"trial_slug": "t_mixed_grep_regexp", "ablation_arm": "diagnostics-only"}),
                    json.dumps({"trial_slug": "t_grep_pattern_notes", "ablation_arm": "diagnostics-only"}),
                    json.dumps({"trial_slug": "t_mixed_grep_h_norma_text", "ablation_arm": "diagnostics-only"}),
                    json.dumps({"trial_slug": "t_single_norma_rg", "ablation_arm": "diagnostics-only"}),
                    json.dumps({"trial_slug": "t_single_norma_grep_H", "ablation_arm": "diagnostics-only"}),
                    json.dumps({"trial_slug": "t_real_read", "ablation_arm": "diagnostics-only"}),
                    json.dumps({"trial_slug": "t_real_bash_cat", "ablation_arm": "diagnostics-only"}),
                    json.dumps({"trial_slug": "t_full_matched", "ablation_arm": "full"}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        # 1. Denied read of cached norma source
        self._write_export(
            "t_denied",
            [
                {
                    "type": "tool",
                    "tool": "read",
                    "state": {
                        "status": "completed",
                        "input": {"filePath": "/home/trial/.cache/faber/x/lib/norma/src/console.fab"},
                        "output": "Error: external_directory access denied",
                    },
                }
            ],
        )
        # 2. Bare symlink creation only (no actual file read)
        self._write_export(
            "t_symlink",
            [
                {
                    "type": "tool",
                    "tool": "bash",
                    "state": {
                        "status": "completed",
                        "input": {"command": "ln -s /home/trial/.cache/faber/x/lib/norma /workspace/.norma"},
                        "output": "ok",
                    },
                }
            ],
        )
        # 3. Completed glob returning only Norma filenames (no source content read)
        self._write_export(
            "t_glob_only",
            [
                {
                    "type": "tool",
                    "tool": "glob",
                    "state": {
                        "status": "completed",
                        "input": {"pattern": ".norma/src/*.fab"},
                        "output": "/workspace/.norma/src/console.fab\n/workspace/.norma/src/process.fab",
                    },
                }
            ],
        )
        # 4. Directory read with <type>directory</type> header (no Norma .fab source read)
        self._write_export(
            "t_dir_read",
            [
                {
                    "type": "tool",
                    "tool": "read",
                    "state": {
                        "status": "completed",
                        "input": {"filePath": "/workspace/.norma/src/"},
                        "output": "<type>directory</type>\nconsole.fab\nprocess.fab",
                    },
                }
            ],
        )
        # 5. Shell step that lists Norma directory and cats only the agent's own file
        self._write_export(
            "t_ls_plus_other_cat",
            [
                {
                    "type": "tool",
                    "tool": "bash",
                    "state": {
                        "status": "completed",
                        "input": {"command": "ls /workspace/.norma/src && cat /workspace/src/main.fab"},
                        "output": "console.fab\npub fn helper() -> int { return 1 }",
                    },
                }
            ],
        )
        # 6. Filename-only `rg -l` on Norma paired with `cat` on agent's own file (must NOT count)
        self._write_export(
            "t_rg_l_plus_other_cat",
            [
                {
                    "type": "tool",
                    "tool": "bash",
                    "state": {
                        "status": "completed",
                        "input": {"command": "rg -l 'pub fn' /workspace/.norma/src && cat /workspace/src/main.fab"},
                        "output": "/workspace/.norma/src/console.fab\npub fn helper() -> int { return 1 }",
                    },
                }
            ],
        )
        # 7. Mixed-input `grep -h` over Norma + workspace file returning only unprefixed workspace text (must NOT count)
        self._write_export(
            "t_mixed_grep_h",
            [
                {
                    "type": "tool",
                    "tool": "bash",
                    "state": {
                        "status": "completed",
                        "input": {"command": "grep -h 'fn helper' /workspace/.norma/src/console.fab /workspace/src/main.fab"},
                        "output": "fn helper() -> int { return 1 }",
                    },
                }
            ],
        )
        # 7b. Explicit `--regexp=...` with workspace file first and Norma second (must NOT count)
        self._write_export(
            "t_mixed_grep_regexp",
            [
                {
                    "type": "tool",
                    "tool": "bash",
                    "state": {
                        "status": "completed",
                        "input": {"command": "grep -h --regexp='fn helper' /workspace/src/main.fab /workspace/.norma/src/console.fab"},
                        "output": "fn helper() -> int { return 1 }",
                    },
                }
            ],
        )
        # 7c. Grepping workspace notes for a Norma path pattern (must NOT count even if note text contains Norma path)
        self._write_export(
            "t_grep_pattern_notes",
            [
                {
                    "type": "tool",
                    "tool": "bash",
                    "state": {
                        "status": "completed",
                        "input": {"command": "grep -n '/workspace/.norma/src' /workspace/notes.txt"},
                        "output": "3:/workspace/.norma/src/console.fab: pub fn println(string s)",
                    },
                }
            ],
        )
        # 7d. Mixed-input `grep -h` over Norma + notes where notes line mimics a Norma prefix (must NOT count)
        self._write_export(
            "t_mixed_grep_h_norma_text",
            [
                {
                    "type": "tool",
                    "tool": "bash",
                    "state": {
                        "status": "completed",
                        "input": {"command": "grep -h 'pub fn' /workspace/.norma/src/console.fab /workspace/notes.txt"},
                        "output": "/workspace/.norma/src/console.fab: pub fn println(string s)",
                    },
                }
            ],
        )
        # 8. Strictly single-target Norma `rg` returning Faber source lines (MUST count)
        self._write_export(
            "t_single_norma_rg",
            [
                {
                    "type": "tool",
                    "tool": "bash",
                    "state": {
                        "status": "completed",
                        "input": {"command": "rg -n 'pub fn' /workspace/.norma/src"},
                        "output": "1:pub fn println(string s)",
                    },
                }
            ],
        )
        # 8b. Strictly single-file Norma `grep -H` returning filename-prefixed source without line number (MUST count)
        self._write_export(
            "t_single_norma_grep_H",
            [
                {
                    "type": "tool",
                    "tool": "bash",
                    "state": {
                        "status": "completed",
                        "input": {"command": "grep -H 'pub fn' /workspace/.norma/src/console.fab"},
                        "output": "/workspace/.norma/src/console.fab:pub fn println(string s)",
                    },
                }
            ],
        )
        # 9. Genuine non-denied read of unpacked norma source via symlink
        self._write_export(
            "t_real_read",
            [
                {
                    "type": "tool",
                    "tool": "read",
                    "state": {
                        "status": "completed",
                        "input": {"filePath": "/workspace/.norma/src/console.fab"},
                        "output": "pub fn println(string s) { ... }",
                    },
                }
            ],
        )
        # 10. Genuine shell cat of unpacked norma .fab source file piped to head
        self._write_export(
            "t_real_bash_cat",
            [
                {
                    "type": "tool",
                    "tool": "bash",
                    "state": {
                        "status": "completed",
                        "input": {"command": "cat /workspace/.norma/src/process.fab | head -n 20"},
                        "output": "pub fn args() -> list<string> { ... }",
                    },
                }
            ],
        )
        # 11. Unpinned extra trial outside factorial.jsonl must be ignored
        self._write_export(
            "t_unpinned_extra",
            [
                {
                    "type": "tool",
                    "tool": "read",
                    "state": {
                        "status": "completed",
                        "input": {"filePath": "/workspace/.norma/src/console.fab"},
                        "output": "pub fn println(string s) { ... }",
                    },
                }
            ],
        )
        # 12. Matched full trial without norma read
        self._write_export("t_full_matched", [])

        res = subprocess.run(
            ["python3", str(self.script), "--factorial-jsonl", str(fac), str(self.tmp / "runs")],
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertIn("diagnostics-only  : n=14/25  read_norma= 4/14", res.stdout)
        self.assertIn("full              : n= 1/25  read_norma= 0/1", res.stdout)


if __name__ == "__main__":
    unittest.main()
