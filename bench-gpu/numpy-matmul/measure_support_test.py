"""Focused checks for the NumPy matmul measurement support."""

from datetime import datetime, timezone
from fractions import Fraction
import unittest
from unittest.mock import patch

import numpy as np

from measure_support import (
    _classify_power,
    _float32_sha256,
    check_output,
    exact_output,
    host_snapshot,
    make_inputs,
    power_state,
    validate_measurement,
)


def scalar_fraction_output(a, b):
    rows, contraction = a.shape
    columns = b.shape[1]
    result = np.empty((rows, columns), dtype=np.float32)
    for i in range(rows):
        for j in range(columns):
            value = sum(
                (Fraction.from_float(float(a[i, p])) * Fraction.from_float(float(b[p, j]))
                 for p in range(contraction)),
                Fraction(0),
            )
            result[i, j] = float(value)
    return result


class InputAndOracleTests(unittest.TestCase):
    def test_inputs_are_reproducible_contiguous_float32(self):
        a, b = make_inputs(3, 5, 2)
        again_a, again_b = make_inputs(3, 5, 2)
        self.assertEqual(a.dtype, np.float32)
        self.assertEqual(b.dtype, np.float32)
        self.assertTrue(a.flags.c_contiguous)
        self.assertTrue(b.flags.c_contiguous)
        np.testing.assert_array_equal(a, again_a)
        np.testing.assert_array_equal(b, again_b)

    def test_inputs_follow_the_two_declared_park_miller_streams(self):
        a, b = make_inputs(1, 4, 1)
        np.testing.assert_array_equal(
            a, np.array([[-0.8125, -0.3125, 0.6875, -0.8125]], dtype=np.float32)
        )
        np.testing.assert_array_equal(
            b, np.array([[0.625], [0.875], [-0.6875], [-0.8125]], dtype=np.float32)
        )

    def test_exact_einsum_matches_independent_fraction_oracle(self):
        a, b = make_inputs(4, 7, 3)
        np.testing.assert_array_equal(exact_output(a, b), scalar_fraction_output(a, b))

    def test_exact_oracle_does_not_use_numpy_matmul_or_dot(self):
        a, b = make_inputs(2, 3, 2)
        with patch("numpy.matmul", side_effect=AssertionError("matmul is not an oracle")), \
                patch("numpy.dot", side_effect=AssertionError("dot is not an oracle")):
            exact_output(a, b)

    def test_oracle_rejects_values_outside_exact_domain(self):
        a, b = make_inputs(1, 2, 1)
        bad_a = a.copy()
        bad_a[0, 0] = np.float32(1.01)
        with self.assertRaisesRegex(ValueError, "magnitude"):
            exact_output(bad_a, b)
        bad_a[0, 0] = np.float32(1.0 / 10.0)
        with self.assertRaisesRegex(ValueError, "1/16 lattice"):
            exact_output(bad_a, b)
        too_wide_a = np.zeros((1, 2049), dtype=np.float32)
        too_wide_b = np.zeros((2049, 1), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "1..2048"):
            exact_output(too_wide_a, too_wide_b)


class OutputCheckerTests(unittest.TestCase):
    def setUp(self):
        self.a, self.b = make_inputs(3, 4, 2)
        self.good = exact_output(self.a, self.b)

    def test_success_checks_all_values_and_reports_hashes(self):
        report = check_output(self.a, self.b, self.good.copy())
        self.assertEqual(report["elements_checked"], 6)
        self.assertEqual(report["mismatch_count"], 0)
        self.assertEqual(report["expected_sha256"], report["output_sha256"])
        self.assertNotEqual(
            _float32_sha256(np.array([[1, 2]], dtype=np.float32)),
            _float32_sha256(np.array([[1], [2]], dtype=np.float32)),
        )

    def test_cached_expected_skips_recalculation_but_keeps_domain_checks(self):
        with patch("measure_support._exact_from_scaled", side_effect=AssertionError("recomputed")):
            self.assertEqual(check_output(self.a, self.b, self.good.copy(), self.good)["mismatch_count"], 0)
        bad_a = self.a.copy()
        bad_a[0, 0] = np.float32(0.1)
        with self.assertRaisesRegex(ValueError, "1/16 lattice"):
            check_output(bad_a, self.b, self.good.copy(), self.good)

    def test_rejects_truncated_transposed_and_wrong_dtype(self):
        with self.assertRaisesRegex(ValueError, "shape"):
            check_output(self.a, self.b, self.good[:-1])
        with self.assertRaisesRegex(ValueError, "shape"):
            check_output(self.a, self.b, self.good.T.copy())
        with self.assertRaisesRegex(ValueError, "dtype"):
            check_output(self.a, self.b, self.good.astype(np.float64))

        square_a, square_b = make_inputs(3, 4, 3)
        square_result = exact_output(square_a, square_b)
        with self.assertRaisesRegex(ValueError, "elements differ"):
            check_output(square_a, square_b, square_result.T.copy())

    def test_rejects_nonfinite_and_corruption_beyond_first_row(self):
        nonfinite = self.good.copy()
        nonfinite[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            check_output(self.a, self.b, nonfinite)
        corrupted = self.good.copy()
        corrupted[-1, -1] += np.float32(1)
        with self.assertRaisesRegex(ValueError, "1/6 elements differ") as error:
            check_output(self.a, self.b, corrupted)
        self.assertIn("expected_sha256=", str(error.exception))
        self.assertIn("output_sha256=", str(error.exception))


class PowerAndMeasurementTests(unittest.TestCase):
    @staticmethod
    def snapshot(source, timestamp):
        raw = {
            "AC": "Now drawing from 'AC Power'",
            "battery": "Now drawing from 'Battery Power'",
            "unknown": "unrecognized power output",
        }[source]
        return {"source": source, "raw": raw, "timestamp": timestamp}

    @classmethod
    def measurement(cls):
        return {
            "elapsed_ns": [1_000_000_000, 1_250_000_000],
            "repeats": 10,
            "windows": 2,
            "boundary": "allocated-matmul-plus-scalar-consumption-v1",
            "power_before": cls.snapshot("AC", "2026-11-01T10:00:00Z"),
            "power_after": cls.snapshot("AC", "2026-11-01T10:00:04Z"),
        }

    def test_power_classification_is_fail_closed(self):
        self.assertEqual(_classify_power("Now drawing from 'AC Power'"), "AC")
        self.assertEqual(_classify_power("Now drawing from 'Battery Power'"), "battery")
        self.assertEqual(_classify_power("unexpected output"), "unknown")
        self.assertEqual(_classify_power("Now drawing from 'AC Power'", 1), "unknown")

    def test_power_state_has_a_timestamp_and_raw_text(self):
        snapshot = power_state()
        self.assertIn(snapshot["source"], {"AC", "battery", "unknown"})
        self.assertIsInstance(snapshot["raw"], str)
        self.assertIsInstance(datetime.fromisoformat(
            snapshot["timestamp"].replace("Z", "+00:00")
        ).astimezone(timezone.utc), datetime)

    def test_host_snapshot_includes_honest_process_and_power_fields(self):
        with patch("measure_support._bounded_command", side_effect=[("CPU", ""), ("1\n2", ""), ("8", "")]), \
                patch("measure_support._system_profiler_gpu", return_value=("GPU", "")), \
                patch("measure_support.power_state", return_value=self.snapshot("AC", "2026-11-01T10:00:00Z")):
            snapshot = host_snapshot()
        self.assertEqual(snapshot["cpu_model"], "CPU")
        self.assertEqual(snapshot["gpu_model"], "GPU")
        self.assertEqual(snapshot["process_summary"]["process_count"], 2)
        self.assertEqual(snapshot["process_summary"]["thread_count"], 8)
        self.assertEqual(snapshot["process_summary"]["current_process_qos"], "unknown")
        self.assertEqual(snapshot["power"]["source"], "AC")

    def test_valid_measurement(self):
        result = validate_measurement(self.measurement())
        self.assertEqual(result["completed_repeats"], 10)
        self.assertEqual(result["windows"], 2)
        self.assertEqual(result["power_source"], "AC")
        self.assertFalse(result["exploratory"])

    def test_rejects_invalid_time_count_and_boundary_metadata(self):
        for elapsed in (0, -1, float("nan"), float("inf"), 1.5, True):
            measurement = self.measurement()
            measurement["elapsed_ns"][0] = elapsed
            with self.subTest(elapsed=elapsed), self.assertRaisesRegex(ValueError, "positive integer"):
                validate_measurement(measurement)

        for count in (0, -1, 1.5, True):
            measurement = self.measurement()
            measurement["repeats"] = count
            with self.subTest(repeats=count), self.assertRaisesRegex(ValueError, "positive integer"):
                validate_measurement(measurement)

        measurement = self.measurement()
        measurement["windows"] = 3
        with self.assertRaisesRegex(ValueError, "count"):
            validate_measurement(measurement)

        measurement = self.measurement()
        measurement["completed_repeats"] = 9
        with self.assertRaisesRegex(ValueError, "equal"):
            validate_measurement(measurement)

        measurement = self.measurement()
        measurement["boundary"] = "allocation-excluded"
        with self.assertRaisesRegex(ValueError, "boundary"):
            validate_measurement(measurement)

    def test_power_uncertainty_and_battery_are_valid_but_exploratory(self):
        measurement = self.measurement()
        measurement["power_before"]["source"] = "unknown"
        checked = validate_measurement(measurement)
        self.assertTrue(checked["exploratory"])
        self.assertIn("power source unknown", checked["exploratory_reasons"])

        measurement = self.measurement()
        measurement["power_before"] = self.snapshot("battery", "2026-11-01T10:00:00Z")
        measurement["power_after"] = self.snapshot("battery", "2026-11-01T10:00:04Z")
        checked = validate_measurement(measurement)
        self.assertTrue(checked["exploratory"])
        self.assertIn("battery powered", checked["exploratory_reasons"])

        measurement["power_after"] = self.snapshot("AC", "2026-11-01T10:00:04Z")
        checked = validate_measurement(measurement)
        self.assertTrue(checked["exploratory"])
        self.assertIn("power source changed during process", checked["exploratory_reasons"])

    def test_power_boundaries_must_be_ordered(self):
        measurement = self.measurement()
        measurement["power_before"]["timestamp"] = "2026-11-01T10:00:05Z"
        with self.assertRaisesRegex(ValueError, "ordered"):
            validate_measurement(measurement)

        measurement = self.measurement()
        measurement["power_before"]["raw"] = "Now drawing from 'Battery Power'"
        with self.assertRaisesRegex(ValueError, "does not match"):
            validate_measurement(measurement)


if __name__ == "__main__":
    unittest.main()
