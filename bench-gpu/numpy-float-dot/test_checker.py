import unittest
from fractions import Fraction

from checker import check, expected_scaled_sum, inputs_sha256, oracle, parse_value, scaled_a, scaled_b


class CheckerTests(unittest.TestCase):
    def test_manual_first_values(self):
        # Independent hand check of the first indices: qa(i) integers only.
        self.assertEqual([scaled_a(0), scaled_a(1), scaled_a(2)],
                         [12345 % 16 - 8, (1103515245 + 12345) % 16 - 8,
                          (2 * 1103515245 + 12345) % 16 - 8])
        self.assertTrue(all(-8 <= scaled_a(i) <= 7 for i in range(1000)))
        self.assertTrue(all(-8 <= scaled_b(i) <= 7 for i in range(1000)))

    def test_oracle_is_exact_sixteenth(self):
        for n in (1, 2, 8, 31, 1024):
            value = oracle(n)
            scaled = expected_scaled_sum(n)
            self.assertEqual(Fraction(value), Fraction(scaled, 16))
            self.assertTrue(abs(scaled) <= 64 * n)
        self.assertEqual(oracle(8), float(expected_scaled_sum(8)) / 16.0)

    def test_exact_domain_bound_holds(self):
        # |sum of products| <= 64·n and n <= 2^23 keeps every partial sum
        # within 29 significant bits: exact in float64 regardless of order.
        self.assertEqual(expected_scaled_sum(2 ** 23) and True, True)
        with self.assertRaises(ValueError):
            expected_scaled_sum(2 ** 23 + 1)

    def test_corrupt_and_malformed_rejected(self):
        expected = oracle(16)
        for wrong in (expected + 1.0, expected - 0.0625, float('nan'), 'x', None):
            with self.assertRaises(ValueError):
                check(wrong, expected)
        check(float(expected), expected)

    def test_parse_value_rejects_malformed(self):
        self.assertEqual(parse_value('2.75'), 2.75)
        self.assertEqual(parse_value('-2.75'), -2.75)
        for bad in ('', 'nan', 'NaN', 'inf', 'x', '1,5'):
            with self.assertRaises(ValueError):
                parse_value(bad)

    def test_invalid_size(self):
        for bad in (0, -1, True, 'n', 1.5):
            with self.assertRaises(ValueError):
                oracle(bad)

    def test_inputs_hash_is_stable_and_size_dependent(self):
        self.assertEqual(inputs_sha256(4), inputs_sha256(4))
        self.assertNotEqual(inputs_sha256(4), inputs_sha256(5))


if __name__ == '__main__':
    unittest.main()
