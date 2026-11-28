import unittest

from measure import validate_calibration, validate_samples


class MeasurementValidationTests(unittest.TestCase):
    def test_positive_fixed_cost_and_samples_are_accepted(self):
        calibration = {
            'fixed_ns_per_launch': 10.0,
            'probe_wall_ns': {'1': [100.0, 110.0], '12': [120.0, 130.0]},
        }
        self.assertEqual(validate_calibration(calibration), 10.0)
        validate_samples([0.001, 0.002], 'fixture-route')

    def test_nonpositive_fixed_cost_is_rejected(self):
        calibration = {
            'fixed_ns_per_launch': -1.0,
            'probe_wall_ns': {'1': [100.0], '12': [120.0]},
        }
        with self.assertRaisesRegex(ValueError, 'fixed-cost calibration'):
            validate_calibration(calibration)

    def test_nonfinite_calibration_sample_is_rejected(self):
        calibration = {
            'fixed_ns_per_launch': 10.0,
            'probe_wall_ns': {'1': [float('nan')], '12': [120.0]},
        }
        with self.assertRaisesRegex(ValueError, 'calibration samples'):
            validate_calibration(calibration)

    def test_nonpositive_or_nonfinite_timing_is_rejected(self):
        for invalid in ([0.0], [-0.1], [float('inf')]):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, 'timed samples'):
                validate_samples(invalid, 'fixture-route')


if __name__ == '__main__':
    unittest.main()
