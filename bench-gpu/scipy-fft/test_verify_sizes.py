"""Reject malformed full-output CSV before numerical comparison."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
from verify_sizes import parse_csv


class FullOutputParserTests(unittest.TestCase):
    def parse(self, text):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[3] / 'target/scipy-fft') as directory:
            path = Path(directory) / 'output.csv'
            path.write_text(text)
            return parse_csv(path, 1, 2)

    def test_complete_complex_values(self):
        result = self.parse('0,0,1,-2\n0,1,3,4\n')
        np.testing.assert_array_equal(result, [[1-2j, 3+4j]])
        self.assertEqual(result.dtype, np.dtype(np.complex128))

    def test_missing_duplicate_or_wrong_order(self):
        for text in ('0,0,1,0\n', '0,0,1,0\n0,0,1,0\n',
                     '0,1,1,0\n0,0,1,0\n', '0.5,0,1,0\n0,1,1,0\n'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.parse(text)

    def test_nonfinite_and_extra_columns(self):
        for text in ('0,0,nan,0\n0,1,1,0\n', '0,0,1,inf\n0,1,1,0\n',
                     '0,0,1,0,7\n0,1,1,0,7\n'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.parse(text)


if __name__ == '__main__':
    unittest.main()
