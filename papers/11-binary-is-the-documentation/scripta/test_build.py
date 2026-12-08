"""Tests for the fail-closed manuscript build and receipt reconciliation."""

import hashlib
import importlib.machinery
import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPTA = Path(__file__).resolve().parent


def load(name, path):
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


build = load("paper11_build", SCRIPTA / "build")
receipts = load("paper11_receipts", SCRIPTA / "verify_receipts.py")


class ReceiptTests(unittest.TestCase):
    def test_generated_claims_count_reused_full_arm_only_once(self):
        main, matched = receipts.verify_study(receipts.RUN)
        tex = receipts.render(main, matched)
        for literal in (
            r"\newcommand{\MainPass}{163/250}", r"\newcommand{\MainWarn}{180}",
            r"\newcommand{\Calibration}{71/100}", r"\newcommand{\HeldOut}{92/150}",
            r"\newcommand{\MainTimeoutPass}{16}", r"\newcommand{\HardenedCost}{18.28}",
            r"\newcommand{\MatchedFull}{23/25}", r"\newcommand{\MatchedDiag}{18/25}",
            r"\texttt{diagnostics-only} & 18/25 & 20/25 & 57 & 247 & 26.3 & 7.36",
            r"\texttt{no-help-banner} & 2 & 1 & 13",
            r"\newcommand{\DiscoveryPlot}{(250,0) (230,1) (221,2) (202,3) (148,4)}",
        ):
            with self.subTest(literal=literal):
                self.assertIn(literal, tex)

    def test_rejects_modified_archive_even_with_recomputed_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            shutil.copytree(receipts.RUN, run)
            data = run / f"{receipts.MAIN}.jsonl"
            before = data.read_bytes()
            after = before.replace(b'"passed": true', b'"passed": false', 1)
            self.assertNotEqual(before, after)
            data.write_bytes(after)
            with self.assertRaisesRegex(ValueError, "snapshot digest mismatch: main_25x10_full.jsonl"):
                receipts.verify_study(run)
            manifest = run / "SHA256SUMS.txt"
            manifest.write_text(manifest.read_text().replace(hashlib.sha256(before).hexdigest(),
                                                             hashlib.sha256(after).hexdigest()))
            with self.assertRaisesRegex(ValueError, "snapshot manifest digest mismatch"):
                receipts.verify_study(run)

    def test_rejects_replaced_full_control_even_if_grid_is_intact(self):
        read = receipts.read_jsonl

        def substitute(run, name):
            rows = read(run, name)
            if name == receipts.MATCHED:
                # New run_id on the full-arm row leaves the model/task grid intact.
                rows[0]["run_id"] = "replacement-full-run"
            return rows

        with patch.object(receipts, "read_jsonl", side_effect=substitute):
            with self.assertRaisesRegex(ValueError, "not the original full-arm subset"):
                receipts.verify_study(receipts.RUN)

    def test_grid_detects_a_duplicate_even_if_row_count_is_right(self):
        rows = [{"ablation_arm": "full", "model_id": "m", "task_id": "a"}] * 2
        with self.assertRaisesRegex(ValueError, "duplicate"):
            receipts.verify_grid(rows, ["full"], ["m"], ["a", "b"])

    def test_frontier_requires_a_strict_improvement_in_at_least_one_metric(self):
        points = [(1, 0, "a"), (2, 1, "b"), (2, 2, "c"), (2, 2, "d"), (3, 2, "e")]
        self.assertEqual(receipts.nondominated(points), [points[i] for i in (0, 2, 3)])


class BuildTests(unittest.TestCase):
    def test_wrong_digest_is_rejected_before_running_binary(self):
        with tempfile.TemporaryDirectory() as tmp:
            candidate = Path(tmp) / "faber"
            candidate.write_text("not the release binary", encoding="utf-8")
            with patch.object(build.shutil, "which", return_value=str(candidate)), \
                    patch.object(build.subprocess, "check_output") as run:
                with self.assertRaisesRegex(ValueError, "not an approved faber-v1.33.0"):
                    build.resolve_faber()
                run.assert_not_called()

    def test_live_stdout_must_match_the_pinned_example(self):
        name = "argumenta-raw.fab"
        source = (build.PAPER / "examples" / name).read_text(encoding="utf-8")
        case = json.dumps({"source": "\n+++ faber\n" + source + '\n+++ text stdout\n["a", "b"]\n'})
        wrong = build.subprocess.CompletedProcess([], 0, stdout=b'["b", "a"]\n')
        with patch.object(build, "EXAMPLES", {name: build.EXAMPLES[name]}), \
                patch.object(build.subprocess, "check_output", return_value=case), \
                patch.object(build, "check_source"), patch.object(build.subprocess, "run", return_value=wrong):
            with self.assertRaisesRegex(ValueError, "expected stdout"):
                build.verify_examples(Path("faber"), build.PAPER / "examples")

    def test_exact_pdf_listing_with_blank_source_line(self):
        text = 'some prose\n  1   import from "norma:console"\n  2\n\n  3   let int x ← 1\n\ncaption\n'
        source = {"sample.fab": 'import from "norma:console"\n\nlet int x ← 1\n'}
        self.assertEqual(build.match_listings(text, source), source)
        with self.assertRaisesRegex(ValueError, "found 0"):
            build.match_listings(text.replace("←", "<"), source)
        with self.assertRaisesRegex(ValueError, "found 0"):
            build.match_listings(text.replace("\n  3", "\n\f  3"), source)
        with self.assertRaisesRegex(ValueError, "found 2"):
            build.match_listings(text + text, source)

    def test_latex_log_audit(self):
        build.audit_log("Underfull \\hbox in paragraph at lines 42--44\n")
        for defect in (
            "Missing character: There is no …",
            "LaTeX Warning: Citation `key' on page 1 undefined",
            "LaTeX Warning: There were undefined references.",
            "Overfull \\hbox (1.0pt too wide)",
            "Overfull \\vbox (1.0pt too high)",
            "Package hyperref Warning: Token not allowed in a PDF string",
        ):
            with self.subTest(defect=defect), self.assertRaisesRegex(ValueError, "log check failed"):
                build.audit_log(defect)

    def test_invalid_log_or_pdf_does_not_replace_previous_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            paper = path / "papers" / build.PAPER.name
            shutil.copytree(build.PAPER / "examples", paper / "examples")
            for name in ("main.tex", "references.bib"):
                shutil.copyfile(build.PAPER / name, paper / name)
            previous = paper / f"{paper.name}.pdf"
            previous.write_bytes(b"previously verified PDF")

            def compiler(log):
                def compile_fixture(stage):
                    (stage / "main.log").write_text(log, encoding="utf-8")
                    (stage / "main.pdf").write_bytes(b"candidate PDF")
                return compile_fixture

            for log, message in (("Overfull \\hbox", "log check failed"), ("clean log", "verbatim PDF listing")):
                with self.subTest(message=message), patch.object(build, "PAPER", paper), \
                        patch.dict(build.os.environ, {}, clear=True), \
                        patch.object(build.shutil, "which", return_value="pdftotext"), \
                        patch.object(build, "stage_font"), \
                        patch.object(build, "compile_tex", side_effect=compiler(log)), \
                        patch.object(build.subprocess, "run"), \
                        patch.object(build.subprocess, "check_output", return_value="not a listing"):
                    with self.assertRaisesRegex(ValueError, message):
                        build.build(skip_faber=True)
                    self.assertEqual(previous.read_bytes(), b"previously verified PDF")


if __name__ == "__main__":
    unittest.main()
