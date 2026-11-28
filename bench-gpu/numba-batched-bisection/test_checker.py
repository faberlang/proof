import unittest

from checker import check


GOOD = '''== summary
search,aircraft,payload_kg,distance_m,result
max_payload,quad,,1000.0,5.0
max_payload,quad,,2000.0,4.5
max_payload,quad,,3000.0,3.0
max_range,quad,1.0,,3350.0
max_range,quad,2.0,,3150.0
max_range,quad,3.0,,3000.0
max_payload,octo,,1000.0,8.5
max_payload,octo,,2000.0,8.5
max_payload,octo,,3000.0,8.0
max_range,octo,1.0,,4150.0
max_range,octo,2.0,,4000.0
max_range,octo,3.0,,3900.0
'''


class CheckerTests(unittest.TestCase):
    def test_exact_answers_pass(self):
        self.assertEqual(check(GOOD), 12)

    def test_wrong_answer_is_rejected(self):
        with self.assertRaises(ValueError):
            check(GOOD.replace('max_range,quad,1.0,,3350.0', 'max_range,quad,1.0,,3400.0'))

    def test_missing_answer_is_rejected(self):
        with self.assertRaises(ValueError):
            check(GOOD.rsplit('\n', 2)[0] + '\n')


if __name__ == '__main__':
    unittest.main()
