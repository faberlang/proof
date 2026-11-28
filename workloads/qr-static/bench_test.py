#!/usr/bin/env python3
"""Focused harness checks for the transport benchmark; no compiler or build needed."""
import contextlib
import io
import importlib.util
import json
from pathlib import Path
import shutil
import statistics
import sys
import tempfile
import unittest
from unittest import mock

SPEC = importlib.util.spec_from_file_location('bench', Path(__file__).with_name('bench.py'))
bench = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bench)

REPEATS, WARMUPS = 5, 1


class FakeChildren:
    """Stands in for both native children; records every command it receives."""

    def __init__(self, mismatch=False, fail_names=(), wrong_recovery=False, no_write_names=()):
        self.mismatch = mismatch
        self.fail_names = fail_names
        self.wrong_recovery = wrong_recovery
        self.no_write_names = set(no_write_names)
        self.calls = []

    @property
    def commands(self):
        return [argv for _, argv in self.calls]

    def __call__(self, runner, name, command, cwd=None, timeout=300):
        argv = [str(part) for part in command]
        self.calls.append((name, argv))
        if name in self.fail_names:
            raise RuntimeError('%s failed as planted' % name)
        if name in self.no_write_names:
            return 0.25 + 0.01 * len(self.commands), b'', 0
        mode, source, target = argv[1], Path(argv[2]), Path(argv[4])
        if mode == 'encode':
            windows = (source.stat().st_size + bench.MANIFEST_BYTES) // bench.WINDOW_CAPACITY
            header = bench.video.HEADER.pack(b'QTV1', 1, *bench.video.PROFILE,
                                             *bench.video.PARAMETERS, windows, 1)
            samples = bench.video.PROFILE[0] * bench.video.PROFILE[1] * bench.FRAMES_PER_WINDOW * windows
            payload = bytearray(header + bytes(samples * 4))
            if self.mismatch and 'donor' in name:
                payload[-1] ^= 0xff
            target.write_bytes(bytes(payload))
        else:
            windows = (source.stat().st_size - 56) // (bench.video.PROFILE[0] * bench.video.PROFILE[1]
                                                       * bench.FRAMES_PER_WINDOW * 4)
            total = bench.workload_bytes(windows)
            target.write_bytes(b'wrong' if self.wrong_recovery else bench.fixture_bytes(total))
        return 0.25 + 0.01 * len(self.commands), b'', 0

    def measured_decodes(self):
        return [argv for name, argv in self.calls
                if argv[1] == 'decode' and not name.startswith('warmup')]


def fake_media(wire, out, runner):
    quantized = Path(out) / 'bench-quantized.qtv'
    shutil.copyfile(wire, quantized)
    return {'role': 'fake', 'mux_quantize_seconds': 0.5, 'demux_dequantize_seconds': 0.75,
            'carrier_bytes': wire.stat().st_size, 'carrier_sha256': bench.sha(wire),
            'quantized_qtv': quantized.name, 'quantized_qtv_sha256': bench.sha(quantized),
            'blocks': bench.video.parse_header(wire.read_bytes()[:56])['blocks'],
            'frames': bench.FRAMES_PER_WINDOW * bench.video.parse_header(wire.read_bytes()[:56])['blocks']}


class Harness(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.out = self.root / 'out'
        self.out.mkdir()
        (self.out / 'qr-static-video').write_bytes(b'native-stub')
        (self.out / 'bench-oracle').write_bytes(b'donor-stub')
        (self.root / 'faber-stub').write_bytes(b'compiler-stub')

    def run_bench(self, children, extra=()):
        receipt_path = self.root / 'committed-receipt.json'
        argv = ['--skip-build', '--out', str(self.out), '--faber', str(self.root / 'faber-stub'),
                '--windows', '1', '--warmups', str(WARMUPS), '--repeats', str(REPEATS),
                '--receipt', str(receipt_path), *extra]
        with mock.patch.object(bench, 'child', children), mock.patch.object(bench, 'media_conversion', fake_media):
            with contextlib.redirect_stderr(io.StringIO()):
                status = bench.main(argv)
        receipt = json.loads((self.out / 'receipt.json').read_text())
        return status, receipt, receipt_path


class Fixtures(unittest.TestCase):
    def test_fixture_fills_windows_exactly_and_is_deterministic(self):
        self.assertEqual(bench.workload_bytes(1), bench.WINDOW_CAPACITY - bench.MANIFEST_BYTES)
        for windows in (1, 8):
            first = bench.fixture_bytes(bench.workload_bytes(windows))
            directory = Path(tempfile.mkdtemp())
            self.addCleanup(shutil.rmtree, directory, True)
            path = bench.make_fixture(directory, windows)
            self.assertEqual(path.stat().st_size, bench.workload_bytes(windows))
            self.assertEqual(first, path.read_bytes(), 'fixture bytes must be deterministic')
            self.assertTrue(len(set(first)) > 1 and first[:32] != first[32:64],
                            'fixture bytes must not be degenerate')

    def test_window_count_validation(self):
        self.assertEqual(bench.window_count('1,8'), [1, 8])
        for text in ('0', '65', '1,1', 'x', '', '2,'):
            with self.assertRaises(SystemExit, msg=text):
                bench.main(['--windows', text])


class Summary(unittest.TestCase):
    def test_reports_median_spread_throughput_and_individual_samples(self):
        summary = bench.summarize([1.0, 2.0, 3.0, 4.0, 9.0], 64)
        self.assertEqual(summary['samples_seconds'], [1.0, 2.0, 3.0, 4.0, 9.0])
        self.assertEqual(summary['median_seconds'], 3.0)
        self.assertEqual(summary['min_seconds'], 1.0)
        self.assertEqual(summary['max_seconds'], 9.0)
        self.assertEqual(summary['spread_seconds'], 8.0)
        self.assertAlmostEqual(summary['stdev_seconds'], statistics.stdev([1.0, 2.0, 3.0, 4.0, 9.0]), places=5)
        self.assertEqual(summary['median_frames_per_second'], round(64 / 3.0, 3))


class AcceptanceBoundary(Harness):
    def test_accepted_benchmark_records_identities_commands_and_ratios(self):
        children = FakeChildren()
        status, receipt, receipt_path = self.run_bench(children)
        self.assertEqual(status, 0, receipt.get('failure'))
        self.assertTrue(receipt['accepted'])
        self.assertTrue(receipt_path.is_file())
        self.assertEqual(json.loads(receipt_path.read_text())['accepted'], True)
        workload = receipt['workloads'][0]
        self.assertEqual(workload['windows'], 1)
        self.assertEqual(workload['input_bytes'], bench.workload_bytes(1))
        self.assertEqual(workload['frames'], bench.FRAMES_PER_WINDOW)
        self.assertEqual(len(workload['encode_runs']), REPEATS)
        self.assertEqual(len(workload['decode_runs']), REPEATS)
        for section in ('encode', 'decode'):
            body = workload[section]
            self.assertEqual(len(body['faber']['samples_seconds']), REPEATS)
            self.assertEqual(len(body['donor']['samples_seconds']), REPEATS)
            self.assertIn('spread_seconds', body['faber'])
            self.assertIn('median_frames_per_second', body['donor'])
            self.assertIsNotNone(body['ratio_faber_over_donor_median'])
            self.assertGreater(body['ratio_faber_over_donor_median'], 0)
        self.assertEqual(workload['media']['mux_quantize_seconds'], 0.5)
        self.assertTrue(workload['encode_runs'][0]['parity_exact'])
        self.assertTrue(workload['decode_runs'][-1]['recovered_exact'])
        # Both decoders received the same quantized QTV1 file.
        decodes = children.measured_decodes()
        self.assertEqual(len(decodes), 2 * REPEATS)
        self.assertEqual({argv[2] for argv in decodes}, {str(self.out.resolve() / 'bench-quantized.qtv')})
        self.assertEqual(receipt['identities']['builds']['faber_native']['command'][1], 'build')
        self.assertIn('--release', receipt['identities']['builds']['faber_native']['command'])
        self.assertEqual(receipt['identities']['builds']['donor_rustc']['command'][0], 'rustc')
        self.assertTrue(any('tiled_main.rs' in part for part in receipt['identities']['builds']['donor_rustc']['command']))
        self.assertIn('bench.py', receipt['identities']['sources'])
        self.assertIn('serial', receipt['method']['measurement'])
        self.assertIn('file I/O', receipt['method']['measurement'])
        self.assertIn('no pass threshold', receipt['method']['acceptance'])
        self.assertNotIn('failure', receipt)

    def test_warmups_run_before_measured_repeats_and_are_excluded_from_samples(self):
        children = FakeChildren()
        self.run_bench(children)
        names = [Path(argv[-1]).name for argv in children.commands if argv[1] == 'encode']
        self.assertEqual(names[:2], ['faber-raw.qtv', 'donor-raw.qtv'])
        self.assertEqual(children.commands[0][1], 'encode')
        self.assertTrue(children.commands[0][0].endswith('qr-static-video'))
        self.assertEqual(len(children.commands), 2 * (WARMUPS + REPEATS) * 2)

    def test_planted_parity_mismatch_cannot_produce_an_accepted_benchmark(self):
        status, receipt, _ = self.run_bench(FakeChildren(mismatch=True))
        self.assertEqual(status, 1)
        self.assertFalse(receipt['accepted'])
        self.assertIn('parity', receipt['failure'])
        self.assertEqual(receipt['workloads'], [])

    def test_successful_no_write_encode_after_warmup_is_rejected(self):
        children = FakeChildren(no_write_names={'r00-faber-encode'})
        status, receipt, _ = self.run_bench(children)
        self.assertEqual(status, 1)
        self.assertFalse(receipt['accepted'])
        self.assertIn('r00-faber-encode child wrote no output', receipt['failure'])
        self.assertEqual([name for name, _ in children.calls], [
            'warmup-00-faber-encode', 'warmup-00-donor-encode', 'r00-faber-encode'])

    def test_successful_no_write_decode_after_warmup_is_rejected(self):
        children = FakeChildren(no_write_names={'r00-faber-decode'})
        status, receipt, _ = self.run_bench(children)
        self.assertEqual(status, 1)
        self.assertFalse(receipt['accepted'])
        self.assertIn('r00-faber-decode child wrote no output', receipt['failure'])
        names = [name for name, _ in children.calls]
        self.assertIn('warmup-00-faber-decode', names)
        self.assertIn('warmup-00-donor-decode', names)
        self.assertEqual(names[-1], 'r00-faber-decode')

    def test_reused_output_directory_cannot_supply_a_stale_artifact(self):
        status, receipt, _ = self.run_bench(FakeChildren())
        self.assertEqual(status, 0, receipt.get('failure'))
        self.assertTrue(receipt['accepted'])

        children = FakeChildren(no_write_names={'warmup-00-faber-encode'})
        status, receipt, _ = self.run_bench(children)
        self.assertEqual(status, 1)
        self.assertFalse(receipt['accepted'])
        self.assertIn('warmup-00-faber-encode child wrote no output', receipt['failure'])
        self.assertEqual([name for name, _ in children.calls], ['warmup-00-faber-encode'])

    def test_failed_encode_child_cannot_produce_an_accepted_benchmark(self):
        status, receipt, _ = self.run_bench(FakeChildren(fail_names={'r00-faber-encode'}))
        self.assertEqual(status, 1)
        self.assertFalse(receipt['accepted'])
        self.assertIn('r00-faber-encode', receipt['failure'])

    def test_failed_decode_child_cannot_produce_an_accepted_benchmark(self):
        status, receipt, _ = self.run_bench(FakeChildren(fail_names={'r00-donor-decode'}))
        self.assertEqual(status, 1)
        self.assertFalse(receipt['accepted'])
        self.assertIn('r00-donor-decode', receipt['failure'])

    def test_wrong_recovery_bytes_cannot_produce_an_accepted_benchmark(self):
        status, receipt, _ = self.run_bench(FakeChildren(wrong_recovery=True))
        self.assertEqual(status, 1)
        self.assertFalse(receipt['accepted'])
        self.assertIn('exact original bytes', receipt['failure'])

    def test_skip_build_requires_planted_binaries(self):
        (self.out / 'bench-oracle').unlink()
        status, receipt, _ = self.run_bench(FakeChildren())
        self.assertEqual(status, 1)
        self.assertFalse(receipt['accepted'])
        self.assertIn('--skip-build', receipt['failure'])

    def test_minimum_warmups_and_repeats_enforced(self):
        for extra in (('--repeats', '4'), ('--warmups', '0')):
            with self.assertRaises(SystemExit):
                self.run_bench(FakeChildren(), extra)


if __name__ == '__main__':
    unittest.main()
