"""Tests for the large-size analytic DFT and its complete-output checker."""
import math
import unittest

import numpy as np
from scipy import fft

import analytic
from check import direct_dft


class AnalyticOracleTests(unittest.TestCase):
    def test_input_and_reference_are_stable_typed_matrices(self):
        first = analytic.make_input(3, 32)
        second = analytic.make_input(3, 32)
        changed = analytic.make_input(3, 32, seed=20261102)
        expected = analytic.reference(3, 32)

        self.assertEqual(first.dtype, np.dtype(np.float64))
        self.assertTrue(first.flags.c_contiguous)
        self.assertEqual(expected.dtype, np.dtype(np.complex128))
        self.assertTrue(expected.flags.c_contiguous)
        np.testing.assert_array_equal(first, second)
        self.assertFalse(np.array_equal(first, changed))
        np.testing.assert_array_equal(expected[:, 0], np.full(3, -0.5))

    def test_closed_form_matches_direct_dft_for_every_small_odd_multiplier(self):
        for length in (1, 2, 4, 8, 16, 32):
            multipliers = (1,) if length == 1 else range(1, length, 2)
            offsets = sorted({0, length // 2, length - 1})
            indices = np.arange(length, dtype=np.int64)
            for multiplier in multipliers:
                for offset in offsets:
                    values = (((multiplier * indices + offset) % length)
                              / length - 0.5)
                    inputs = np.ascontiguousarray(values[None, :], dtype=np.float64)
                    closed_form = analytic._analytic_row(length, multiplier, offset)
                    direct = np.asarray(direct_dft([values.tolist()]), dtype=np.complex128)
                    self.assertEqual(closed_form[0], complex(-0.5, 0.0))
                    analytic.check_output(closed_form[None, :], direct, inputs)

    def test_full_outputs_at_medium_and_large_scenario_sizes(self):
        for batch, length in ((8, 4096), (16, 65536)):
            with self.subTest(batch=batch, length=length):
                inputs = analytic.make_input(batch, length)
                expected = analytic.reference(batch, length)
                actual = fft.fft(inputs, axis=-1, norm='backward', workers=1)
                report = analytic.check_output(actual, expected, inputs)
                self.assertEqual(report['coefficient_count'], batch * length)
                self.assertLessEqual(report['max_normalized_error'], 1.0)

    def test_checker_accepts_parsed_complex_rows_and_reports_error(self):
        inputs = analytic.make_input(2, 16)
        expected = analytic.reference(2, 16)
        actual = [[complex(value) for value in row] for row in expected]
        report = analytic.check_output(actual, expected, inputs)
        self.assertEqual(report['coefficient_count'], 32)
        self.assertEqual(report['max_absolute_error'], 0.0)
        self.assertEqual(report['max_normalized_error'], 0.0)

    def test_corruption_of_every_coefficient_is_rejected_including_last(self):
        inputs = analytic.make_input(2, 8)
        expected = analytic.reference(2, 8)
        for row in range(2):
            for column in range(8):
                with self.subTest(row=row, column=column):
                    corrupted = expected.copy()
                    corrupted[row, column] += 1.0
                    with self.assertRaises(ValueError):
                        analytic.check_output(corrupted, expected, inputs)

    def test_checker_rejects_bad_shape_dtype_and_nonfinite_values(self):
        inputs = analytic.make_input(2, 8)
        expected = analytic.reference(2, 8)
        invalid_actuals = (
            np.zeros((2, 7), dtype=np.complex128),
            np.zeros((2, 8), dtype=np.complex64),
            np.zeros((2, 8), dtype=np.float64),
        )
        for actual in invalid_actuals:
            with self.assertRaises(ValueError):
                analytic.check_output(actual, expected, inputs)

        nonfinite = expected.copy()
        nonfinite[1, 7] = complex(math.inf, 0.0)
        with self.assertRaises(ValueError):
            analytic.check_output(nonfinite, expected, inputs)

        malformed = np.zeros((2, 8), dtype=np.complex128)
        malformed[0, 0] = complex(math.nan, 0.0)
        with self.assertRaises(ValueError):
            analytic.check_output(malformed, expected, inputs)

        with self.assertRaises(ValueError):
            analytic.check_output(expected, expected.astype(np.complex64), inputs)
        with self.assertRaises(ValueError):
            analytic.check_output(expected, expected, inputs.astype(np.float32))
        with self.assertRaises(ValueError):
            analytic.check_output(expected, expected, inputs[:, ::2])

    def test_invalid_dimensions_and_seed_are_rejected(self):
        for args in ((0, 8), (1, 0), (1, 3), (True, 8)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                analytic.make_input(*args)
        with self.assertRaises(ValueError):
            analytic.reference(1, 8, seed=True)


if __name__ == '__main__':
    unittest.main()
