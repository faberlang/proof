import unittest
from fractions import Fraction

from checker import check, expected_token, oracle, parse_values, value_a, value_b


class CheckerTests(unittest.TestCase):
    def test_manual_first_values(self):
        # Independent hand check of the first three indices: integer arithmetic
        # only, no shared code with either implementation.
        self.assertEqual([value_a(0), value_a(1), value_a(2)],
                         [12345 % 8192 - 4096,
                          (1103515245 + 12345) % 8192 - 4096,
                          (2 * 1103515245 + 12345) % 8192 - 4096])
        expected = [value_a(i) + value_b(i) for i in range(3)]
        self.assertEqual(oracle(3), expected)
        for value in oracle(3):
            self.assertTrue(-8192 <= value <= 8190)

    def test_exact_dyadic_domain_holds_everywhere(self):
        # Every operand is an integer in [-4096, 4095]; every sum fits float32
        # exactly (13 significant bits), so exact equality checking is sound.
        for n in (1, 2, 31, 4096):
            for value in oracle(n):
                self.assertEqual(Fraction(value), value)

    def test_corrupt_and_malformed_rejected(self):
        good = oracle(8)
        for wrong in (good[:-1], good[1:], [v + 1 for v in good],
                      [float('nan')] + good[1:], ['x'] + good[1:]):
            with self.assertRaises(ValueError):
                check(wrong, good)
        check([float(v) for v in good], good)

    def test_parse_values_rejects_malformed_lines(self):
        good = oracle(4)
        text = '\n'.join(str(float(v)) for v in good) + '\n'
        self.assertEqual(parse_values(text, 4), [float(v) for v in good])
        with self.assertRaises(ValueError):
            parse_values(text, 5)
        with self.assertRaises(ValueError):
            parse_values('not-a-number\n' + text.splitlines()[0] + '\n', 2)

    def test_invalid_size(self):
        for bad in (0, -1, True, 'n', 1.5):
            with self.assertRaises(ValueError):
                oracle(bad)

    def test_token_is_exact(self):
        n = 16
        calls = 4
        middle = oracle(n)[n // 2]
        self.assertEqual(expected_token(n, calls), calls * float(middle))
        for bad in (0, -1, True, 'c'):
            with self.assertRaises(ValueError):
                expected_token(4, bad)


if __name__ == '__main__':
    unittest.main()
