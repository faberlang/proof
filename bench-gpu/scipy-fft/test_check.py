"""Oracle/checker tests independent of either executable."""
import math
import unittest
from check import check, direct_dft, parse_faber


class CheckerTests(unittest.TestCase):
    def test_shifted_impulse_sign_and_order(self):
        rows = [[0, 1, 0, 0]]
        oracle = direct_dft(rows)
        check(oracle, [[1, -1j, -1, 1j]], rows)
        with self.assertRaises(ValueError):
            check([[1, 1j, -1, -1j]], oracle, rows)

    def test_constant_normalization(self):
        rows = [[2.0] * 8]
        check(direct_dft(rows), [[16] + [0] * 7], rows)
        with self.assertRaises(ValueError):
            check([[2] + [0] * 7], direct_dft(rows), rows)

    def test_malformed_output(self):
        for text in ('0,0,0,0', '0,1,0,0\n0,0,0,0', '0,0,x,0\n0,1,0,0'):
            with self.assertRaises(ValueError):
                parse_faber(text, 1, 2)

    def test_nonfinite_and_shape(self):
        for actual in ([[complex(math.nan, 0)]], [[complex(math.inf, 0)]], [], [[]]):
            with self.assertRaises(ValueError):
                check(actual, [[0j]], [[0.0]])


if __name__ == '__main__':
    unittest.main()
