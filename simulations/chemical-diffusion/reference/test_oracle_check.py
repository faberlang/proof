"""Regression checks for the standalone CSV oracle and the Faber kernels."""
import csv
import importlib.util
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import oracle_check

ROOT = Path(__file__).resolve().parents[3]
SIM = ROOT / 'simulations/chemical-diffusion'
BASELINE = SIM / 'materialize'
FABER = Path(os.environ.get('FABER_BIN', ROOT / 'target/debug/faber')).resolve()
BASELINE_BINARY = BASELINE / 'target/release/chemical-diffusion-materialize'
# The measured grids, the odd ping-pong count, and the frozen 1,000-step run.
FABER_RUNS = (
    ('coupled', 'medium', 40, '0.1'),
    ('coupled', 'medium', 999, '0.1'),
    ('coupled', 'medium', 1000, '0.1'),
    ('diffusion', 'medium', 999, '0.1'),
    ('diffusion', 'medium', 1000, '0.1'),
    ('reaction', 'medium', 40, '0.1'),
    ('equilibrium', 'medium', 40, '0.1'),
    ('coupled', 'refine2', 79, '0.00625'),
    ('coupled', 'refine2', 80, '0.00625'),
    ('diffusion', 'refine2', 80, '0.00625'),
)
CHECKER_FIXTURES = (
    ('smoke', 'small', 4),
    ('medium', 'medium', 40),
    ('large', 'medium', 1000),
)


def load_bench_checker():
    path = ROOT / 'bench-gpu/numba-grayscott2d/checker.py'
    spec = importlib.util.spec_from_file_location('bench_checker', path)
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    return checker


def load_chem_baseline():
    path = SIM / 'reference/chem_baseline.py'
    spec = importlib.util.spec_from_file_location('chem_baseline', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_package(package, case, shape, steps, dt):
    command = [str(FABER), 'run', '--device', 'cpu', str(package), '--',
               case, str(steps), dt, shape]
    return subprocess.run(command, cwd=ROOT, capture_output=True, check=True).stdout


def write_csv(path, content):
    path.write_bytes(content)
    return path


class OracleCheckTests(unittest.TestCase):
    def test_relative_faber_bin_resolves_before_subprocess_changes_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / 'faber'
            binary.touch()
            reference = Path(__file__).resolve().parent
            env = dict(os.environ, FABER_BIN=os.path.relpath(binary, reference))
            result = subprocess.run(
                [sys.executable, '-c', 'import test_oracle_check; print(test_oracle_check.FABER)'],
                cwd=reference, env=env, capture_output=True, text=True, check=True)
            self.assertEqual(Path(result.stdout.strip()), binary.resolve())

    def test_coupled_matches_independent_coordinate_oracle(self):
        checker = load_bench_checker()
        path = ROOT / 'bench-gpu/numba-grayscott2d/checker.py'
        for name, shape, steps in CHECKER_FIXTURES:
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


@unittest.skipUnless(importlib.util.find_spec('numpy'), 'numpy not available')
class NumpyBaselineTests(unittest.TestCase):
    """Cross-check the stdlib oracle against the independent NumPy f64 baseline."""

    def assert_field_agrees(self, field, actual, expected, rows, cols, label):
        cells = rows * cols
        self.assertEqual(
            len(actual), cells,
            f'{field} {label}: {len(actual)} actual values, expected {cells}')
        self.assertEqual(
            len(expected), cells,
            f'{field} {label}: {len(expected)} expected values, expected {cells}')
        for i, (a, e) in enumerate(zip(actual, expected)):
            self.assertTrue(
                math.isfinite(a),
                f'{field} cell {i} of {label}: actual {a!r} is not finite')
            self.assertTrue(
                math.isfinite(e),
                f'{field} cell {i} of {label}: expected {e!r} is not finite')
            if abs(a - e) > 2e-5 + 2e-5 * abs(e):
                self.fail(f'{field} cell {i} of {label}: {a} != {e}')

    def test_cross_check_rejects_nonfinite_oracle_cells(self):
        rows, cols = 2, 3
        expected = [float(i) for i in range(rows * cols)]
        actual = list(expected)
        actual[4] = float('nan')
        with self.assertRaises(AssertionError):
            self.assert_field_agrees('u', actual, expected, rows, cols, 'fixture')

    def test_cross_check_rejects_truncated_oracle_fields(self):
        rows, cols = 2, 3
        expected = [float(i) for i in range(rows * cols)]
        actual = expected[:-1]
        with self.assertRaises(AssertionError):
            self.assert_field_agrees('u', actual, expected, rows, cols, 'fixture')

    def test_oracle_agrees_with_numpy_f64_baseline_for_all_cases(self):
        chem_baseline = load_chem_baseline()
        for case in oracle_check.CASES:
            for shape in ('small', 'medium'):
                rows, cols = oracle_check.SHAPES[shape][:2]
                for steps in (40, 999, 1000):
                    with self.subTest(case=case, shape=shape, steps=steps):
                        expected_u, expected_v = chem_baseline.simulate_numpy(
                            case, rows, cols, steps, 0.1)
                        u, v = oracle_check.oracle(case, shape, steps, 0.1)
                        label = f'{case} {shape} {steps} steps'
                        for field, actual, expected in (
                                ('u', u, expected_u.ravel().tolist()),
                                ('v', v, expected_v.ravel().tolist())):
                            self.assert_field_agrees(
                                field, actual, expected, rows, cols, label)


@unittest.skipUnless(FABER.is_file() and os.access(FABER, os.X_OK),
                     'faber binary not available')
class FaberOutputTests(unittest.TestCase):
    """Run the real kernels, not just two Python oracles."""

    def test_fused_csv_matches_retained_baseline_byte_for_byte(self):
        subprocess.run([str(FABER), 'build', '-t', 'rust', '--release', str(BASELINE)],
                       cwd=ROOT, check=True)
        for case, shape, steps, dt in FABER_RUNS:
            with self.subTest(case=case, shape=shape, steps=steps):
                fused = run_package(SIM, case, shape, steps, dt)
                baseline = subprocess.run(
                    [str(BASELINE_BINARY), case, str(steps), dt, shape],
                    cwd=ROOT, capture_output=True, check=True).stdout
                self.assertEqual(fused, baseline)

    def test_fused_csv_matches_binary64_oracle(self):
        for case, shape, steps, dt in FABER_RUNS:
            with self.subTest(case=case, shape=shape, steps=steps):
                fused = run_package(SIM, case, shape, steps, dt)
                with tempfile.TemporaryDirectory() as directory:
                    path = write_csv(Path(directory) / 'output.csv', fused)
                    oracle_check.check(path, case, shape, steps, float(dt))

    def test_fused_csv_matches_independent_bench_oracle(self):
        checker = load_bench_checker()
        inputs = ROOT / 'bench-gpu/numba-grayscott2d/inputs'
        for name, shape, steps in CHECKER_FIXTURES:
            with self.subTest(fixture=name):
                fused = run_package(SIM, 'coupled', shape, steps, '0.1')
                with tempfile.TemporaryDirectory() as directory:
                    path = write_csv(Path(directory) / 'output.csv', fused)
                    checker.check_files(path, None, inputs / f'{name}.txt')


if __name__ == '__main__':
    unittest.main()
