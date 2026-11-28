"""Direct native checks for the matrix application's ranged arguments."""

from pathlib import Path
import subprocess
import tempfile
import unittest

import measurement
from measure_support import check_output, exact_output, make_inputs


class NativeApplicationContractTests(unittest.TestCase):
    def setUp(self):
        if not measurement.BINARY.is_file():
            self.fail(f"native executable is missing: {measurement.BINARY}")
        measurement.OUT.mkdir(parents=True, exist_ok=True)
        self.temp_dir = tempfile.TemporaryDirectory(
            prefix="app-contract-", dir=measurement.OUT
        )
        self.addCleanup(self.temp_dir.cleanup)
        self.output_dir = Path(self.temp_dir.name)

    def run_native(self, name, args):
        output = self.output_dir / f"{name}.stdout"
        with output.open("w", encoding="utf-8") as stdout:
            result = subprocess.run(
                [str(measurement.BINARY), *(str(arg) for arg in args)],
                cwd=self.output_dir,
                stdout=stdout,
                stderr=subprocess.PIPE,
                text=True,
                timeout=15,
                check=False,
            )
        return result, output

    def assert_valid_run(self, name, args, dimensions, repeats, windows):
        result, output_path = self.run_native(name, args)
        self.assertEqual(result.returncode, 0, result.stderr)

        a, b = make_inputs(**dimensions)
        expected = exact_output(a, b)
        first_value = float(expected[0, 0])
        self.assertNotEqual(first_value, 0.0, "token must reveal omitted solves")
        expected_token = first_value * (1 + repeats * windows)
        actual, timing = measurement.read_output(
            output_path, dimensions, windows, repeats, expected_token
        )
        checked = check_output(a, b, actual, expected=expected)

        self.assertEqual(
            checked["elements_checked"], dimensions["m"] * dimensions["n"]
        )
        self.assertEqual(checked["mismatch_count"], 0)
        self.assertEqual(timing["cold_boundary"], "first-allocated-matmul-ready-inputs-v1")
        self.assertEqual(timing["boundary"], measurement.BOUNDARY)
        self.assertEqual(timing["repeats"], repeats)
        self.assertEqual(timing["completed_repeats"], repeats)
        self.assertEqual(timing["windows"], windows)
        self.assertEqual(len(timing["elapsed_ns"]), windows)
        self.assertGreater(timing["first_matmul_ns"], 0)
        self.assertTrue(all(duration > 0 for duration in timing["elapsed_ns"]))

    def test_smoke_dimensions_match_the_full_independent_oracle(self):
        self.assert_valid_run(
            "smoke",
            (2, 3, 4, 2, 3),
            {"m": 2, "k": 3, "n": 4},
            repeats=2,
            windows=3,
        )

    def test_missing_arguments_use_defaults_and_keep_protocol_v3_counts(self):
        self.assert_valid_run(
            "defaults",
            (),
            {"m": 7, "k": 11, "n": 5},
            repeats=1,
            windows=3,
        )

    def test_maximum_dimension_is_accepted_with_small_matrix_work(self):
        self.assert_valid_run(
            "maximum-dimension",
            (2048, 1, 1, 1, 1),
            {"m": 2048, "k": 1, "n": 1},
            repeats=1,
            windows=1,
        )

    def test_invalid_dimensions_fail_direct_native_invocation(self):
        cases = (
            ("zero", (0,)),
            ("negative", (-1,)),
            ("above maximum", (2049,)),
            ("malformed", ("not-an-integer",)),
        )
        for label, args in cases:
            with self.subTest(dimension=label):
                result, output = self.run_native(f"invalid-dimension-{label}", args)
                self.assertNotEqual(result.returncode, 0, output.read_text())

    def test_repeat_and_window_bounds_fail_direct_native_invocation(self):
        cases = (
            ("zero repeats", (2, 3, 4, 0, 1)),
            ("too many repeats", (2, 3, 4, 10001, 1)),
            ("zero windows", (2, 3, 4, 1, 0)),
            ("too many windows", (2, 3, 4, 1, 21)),
        )
        for label, args in cases:
            with self.subTest(count=label):
                name = f"invalid-count-{label.replace(' ', '-')}"
                result, output = self.run_native(name, args)
                self.assertNotEqual(result.returncode, 0, output.read_text())


if __name__ == "__main__":
    unittest.main()
