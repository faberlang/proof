"""Regression checks for the standalone CSV oracle."""
import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path

import oracle_check


class OracleCheckTests(unittest.TestCase):
    def test_coupled_matches_independent_coordinate_oracle(self):
        root = Path(__file__).resolve().parents[3]
        path = root / 'bench-gpu/numba-grayscott2d/checker.py'
        spec = importlib.util.spec_from_file_location('bench_checker', path)
        checker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(checker)
        fixtures = (('smoke', 'small', 4), ('medium', 'medium', 40),
                    ('large', 'medium', 1000))
        for name, shape, steps in fixtures:
            with self.subTest(fixture=name):
                config = checker.read_input(path.parent / f'inputs/{name}.txt')
                expected = checker.oracle(config)
                u, v = oracle_check.oracle('coupled', shape, steps, 0.1)
                cols = config['cols']
                for (row, col), (eu, ev) in expected.items():
                    self.assertAlmostEqual(u[row * cols + col], eu, places=14)
                    self.assertAlmostEqual(v[row * cols + col], ev, places=14)

    def test_complete_output_and_invalid_values(self):
        rows, cols, _, _ = oracle_check.SHAPES['small']
        u, v = oracle_check.oracle('coupled', 'small', 1, 0.1)
        records = [['coupled', r, c, u[r * cols + c], v[r * cols + c]]
                   for r in range(rows) for c in range(cols)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'output.csv'

            def write():
                with path.open('w', newline='') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(['case', 'row', 'col', 'u', 'v'])
                    writer.writerows(records)

            write()
            oracle_check.check(path, 'coupled', 'small', 1, 0.1)
            records[0][3] = float('nan')
            write()
            with self.assertRaises(ValueError):
                oracle_check.check(path, 'coupled', 'small', 1, 0.1)
            records[0][3] = u[0] + 0.1
            write()
            with self.assertRaises(ValueError):
                oracle_check.check(path, 'coupled', 'small', 1, 0.1)
            records[0][3] = u[0]
            records[-1] = records[0]
            write()
            with self.assertRaises(ValueError):
                oracle_check.check(path, 'coupled', 'small', 1, 0.1)


if __name__ == '__main__':
    unittest.main()
