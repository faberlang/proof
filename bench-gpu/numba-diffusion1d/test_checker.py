import unittest
from checker import check, initial, inputs_sha256, oracle, parse_output


class CheckerTests(unittest.TestCase):
    def test_manual_small_field(self):
        field = [0, 200, 100, 50, 0]
        # v[1]=(0+100)//2=50, v[2]=(200+50)//2=125, v[3]=(100+0)//2=50; sum 225.
        self.assertEqual(oracle(field, 1), [225, 0, 50, 125, 50, 0])
        self.assertEqual(oracle(field, 0), [0, 200, 100, 50, 0])
        # A lone interior cell between zero boundaries decays to zero.
        self.assertEqual(oracle([0, 200, 0], 1), [0, 0, 0, 0])

    def test_first_step_matches_hand_computation(self):
        field = initial(9)
        expected = [sum((field[i-1] + field[i+1]) // 2 for i in range(1, 8))]
        result = oracle(field, 1)
        self.assertEqual(result[0], expected[0])
        self.assertEqual(len(result), 1 + 9)

    def test_values_stay_bounded_and_boundaries_zero(self):
        field = initial(129)
        result = oracle(field, 16)
        cells = result[16:]
        self.assertEqual(len(cells), 129)
        self.assertEqual((cells[0], cells[-1]), (0, 0))
        self.assertTrue(all(0 <= value <= 255 for value in cells))

    def test_corrupt_and_malformed_rejected(self):
        good = oracle(initial(9), 4)
        for wrong in (good[:-1], [v + 1 for v in good], ['x'] + good[1:], [0.5] + good[1:]):
            with self.assertRaises(ValueError):
                check(wrong, good)
        check(list(good), good)

    def test_parse_output_rejects_malformed(self):
        good = oracle(initial(5), 2)
        text = '\n'.join(str(v) for v in good) + '\n'
        self.assertEqual(parse_output(text, 5, 2), list(good))
        with self.assertRaises(ValueError):
            parse_output(text, 6, 2)
        with self.assertRaises(ValueError):
            parse_output('1 2\n' + text, 5, 2)

    def test_invalid_input(self):
        for bad in (2, 0, -1, True, 'n'):
            with self.assertRaises(ValueError):
                initial(bad)
        with self.assertRaises(ValueError):
            oracle(initial(5), -1)

    def test_inputs_hash_is_stable_and_size_dependent(self):
        self.assertEqual(inputs_sha256(9), inputs_sha256(9))
        self.assertNotEqual(inputs_sha256(9), inputs_sha256(11))


if __name__ == '__main__':
    unittest.main()
