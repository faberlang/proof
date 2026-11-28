import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from parallel_benchmark import (_required_release_compiler, _run_one,
                                _run_environment, _write_failure,
                                configurations, parse_args,
                                parse_parallel_metadata)
from benchmark import parse_output


class ParallelBenchmarkTests(unittest.TestCase):
    def test_default_sweep_and_explicit_selection_stay_inside_the_budget(self):
        grid = configurations()
        self.assertEqual(len(grid), 6)
        self.assertEqual(grid[:4], [(1, 1), (2, 1), (4, 1), (8, 1)])
        self.assertEqual(grid[4:], [(4, 2), (4, 4)])
        self.assertEqual(configurations(4, 2), [(4, 2)])
        with self.assertRaises(ValueError):
            configurations(1, 4)
        with self.assertRaises(ValueError):
            configurations(4, None)

    def test_cli_defaults_to_two_fresh_processes_and_two_warm_samples(self):
        args = parse_args([])
        self.assertEqual((args.processes, args.samples, args.size, args.qos),
                         (2, 2, 'smoke', 'utility'))
        selected = parse_args(['--threads', '4', '--partitions', '2',
                               '--processes', '3', '--samples', '4', '--qos', 'default'])
        self.assertEqual((selected.threads, selected.partitions), (4, 2))
        self.assertEqual((selected.processes, selected.samples), (3, 4))
        self.assertEqual(selected.qos, 'default')
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parse_args(['--threads', '4'])

    def test_numba_worker_environment_carries_explicit_thread_and_qos_budgets(self):
        env = _run_environment('numba', 8, 'utility', Path('/target/heat2d/cache'))
        self.assertEqual(env['NUMBA_NUM_THREADS'], '8')
        self.assertEqual(env['PARALLEL_QOS'], 'utility')
        self.assertEqual(env['XDG_CACHE_HOME'], '/target/heat2d/cache')

    def test_release_compiler_path_never_falls_back_to_debug(self):
        with tempfile.TemporaryDirectory() as root:
            compiler = _required_release_compiler(root)
            self.assertEqual(compiler, Path(root) / 'target/release/faber')

    def test_numba_metadata_must_report_the_requested_runtime(self):
        metadata = {'numba_version': '0.61.2', 'actual_threads': 4,
                    'threading_layer': 'omp', 'parallel': True, 'fastmath': False}
        raw = 'PARALLEL_METADATA ' + json.dumps(metadata)
        self.assertEqual(parse_parallel_metadata(raw, 4), metadata)
        with self.assertRaises(ValueError):
            parse_parallel_metadata(raw, 2)
        boolean_threads = dict(metadata, actual_threads=True)
        with self.assertRaises(ValueError):
            parse_parallel_metadata('PARALLEL_METADATA ' + json.dumps(boolean_threads), 1)
        with self.assertRaises(ValueError):
            parse_parallel_metadata(raw + '\n' + raw, 4)

    def test_every_parallel_sample_output_is_checked(self):
        output = '\n'.join(('10', '3', '4', '11', '3', '4', '12', '3', '4')) + '\n'
        self.assertEqual(parse_output(output, [3, 4], 2), [10, 11, 12])
        corrupted = output.replace('12\n3\n4', '12\n3\n9')
        with self.assertRaises(ValueError):
            parse_output(corrupted, [3, 4], 2)

    def test_failure_keeps_a_named_failed_process_receipt_and_logs(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            receipt_path = target / 'receipt.json'
            receipt = {'failures': []}
            _write_failure(receipt, receipt_path, process=1, engine='faber',
                           config=(4, 2), command=['faber', 'run'],
                           error=RuntimeError('unsupported CPU device'),
                           stdout='partial output\n', stderr='device refusal\n')
            failure = receipt['failures'][0]
            self.assertEqual((failure['process'], failure['threads'],
                              failure['partitions']), (1, 4, 2))
            self.assertEqual(failure['requested_qos'], 'utility')
            self.assertEqual((target / failure['stdout_log']).read_text(),
                             'partial output\n')
            self.assertEqual((target / failure['stderr_log']).read_text(),
                             'device refusal\n')
            self.assertIn('unsupported CPU device', receipt_path.read_text())

    def test_collection_budget_expiry_is_saved_without_masking_timeout(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            receipt_path = target / 'receipt.json'
            receipt = {'failures': []}
            with patch('parallel_benchmark.snapshot', return_value={}), \
                    patch('parallel_benchmark._collection_child_limits',
                          side_effect=TimeoutError('collection deadline exhausted')), \
                    patch('parallel_benchmark.run_process_group') as run_group:
                with self.assertRaisesRegex(TimeoutError, 'collection deadline exhausted'):
                    _run_one(
                        engine='faber', command=['faber', 'run'], rows=9, cols=13,
                        steps=3, samples=2, expected=[1], expected_digest='a' * 64,
                        config=(4, 2), process_index=0, destination=target,
                        collection_deadline=0, xdg_cache=target, qos='utility',
                        receipt=receipt,
                        receipt_path=receipt_path)
            run_group.assert_not_called()
            self.assertEqual(len(receipt['failures']), 1)
            error = receipt['failures'][0]['error']
            self.assertIn('collection deadline exhausted', error)
            self.assertNotIn('AttributeError', error)


if __name__ == '__main__':
    unittest.main()
