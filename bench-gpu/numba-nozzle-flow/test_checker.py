import unittest

import numpy as np

from checker import check_state


class IndependentNozzleCheckerTests(unittest.TestCase):
    def test_accepts_positive_ideal_gas_state(self):
        state = np.asarray([[1.0, 0.8], [10.0, -4.0], [100000.0, 90000.0]])
        result = check_state(state)
        self.assertGreater(result["minimum_density"], 0.0)
        self.assertGreater(result["minimum_pressure"], 0.0)

    def test_rejects_deliberately_wrong_negative_density(self):
        wrong = np.asarray([[1.0, -0.1], [0.0, 0.0], [100000.0, 100000.0]])
        with self.assertRaisesRegex(ValueError, "nonpositive density"):
            check_state(wrong)

    def test_rejects_deliberately_wrong_negative_pressure(self):
        wrong = np.asarray([[1.0], [1000.0], [1.0]])
        with self.assertRaisesRegex(ValueError, "nonpositive or non-finite pressure"):
            check_state(wrong)

    def test_rejects_nan(self):
        wrong = np.asarray([[1.0], [0.0], [float("nan")]])
        with self.assertRaisesRegex(ValueError, "non-finite"):
            check_state(wrong)


if __name__ == "__main__":
    unittest.main()
