import unittest
from checker import check, initial, oracle


class CheckerTests(unittest.TestCase):
    def test_manual_one_cell(self):
        field = [[0, 0, 0], [0, 255, 0], [0, 0, 0]]
        self.assertEqual(oracle(field, 1), [0] * 10)
        self.assertEqual(oracle(field, 0), [x for row in field for x in row])

    def test_zero_boundaries_and_rectangular_shape(self):
        field = initial(5, 7)
        output = oracle(field, 4)[4:]
        self.assertEqual(len(output), 35)
        for r in range(5):
            for c in range(7):
                if r in (0, 4) or c in (0, 6):
                    self.assertEqual(output[r*7+c], 0)

    def test_corrupt_and_malformed_rejected(self):
        for wrong in ([1, 2], [1, 3, 3], [1, 2, 4], [1.0, 2, 3]):
            with self.assertRaises(ValueError):
                check(wrong, [1, 2, 3])
        check([1, 2, 3], [1, 2, 3])

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            initial(2, 4)
        with self.assertRaises(ValueError):
            oracle(initial(3, 3), -1)


if __name__ == '__main__':
    unittest.main()
