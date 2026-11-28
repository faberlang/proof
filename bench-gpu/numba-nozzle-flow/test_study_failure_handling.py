import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run


class StudyFailureHandlingTests(unittest.TestCase):
    def test_study_compiler_defaults_to_checkout_build(self):
        self.assertEqual(run.resolve_build_compiler({}), run.COMPILER)

    def test_study_compiler_honors_faber_bin_override(self):
        override = Path("/explicit/faber")
        self.assertEqual(run.resolve_build_compiler({"FABER_BIN": str(override)}), override)

    def test_unavailable_rust_target_fails_without_writing_receipt(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with (
                patch.object(run, "BUILD_COMPILER", root / "faber"),
                patch.object(run, "HERE", root / "scenario"),
                patch.object(
                    run.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess(
                        args=["faber", "targets"],
                        returncode=0,
                        stdout="rust available=no check=yes build=no run=no\n",
                        stderr="",
                    ),
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "no timing was collected"):
                    run.run_study(backend="rust")
            self.assertFalse((root / "scenario" / "receipts").exists())


if __name__ == "__main__":
    unittest.main()
