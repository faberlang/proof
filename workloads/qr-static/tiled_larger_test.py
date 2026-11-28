#!/usr/bin/env python3
"""Driver integrity checks; no compiler or native-code build is needed."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

SPEC = importlib.util.spec_from_file_location('tiled_larger',
                                              Path(__file__).with_name('tiled_larger.py'))
tiled_larger = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tiled_larger)


def record(stage='stage', returncode=0, stdout='', argv=None, out=None):
    return {'stage': stage, 'argv': argv or [], 'returncode': returncode,
            'seconds': 0.0, 'stdout_tail': stdout, 'log': stage + '.log'}


class FakeChildren:
    """Stand-ins for both probe binaries; no process is started."""

    def __init__(self, root, diverge=False):
        self.root = root
        self.diverge = diverge
        self.stages = []

    def __call__(self, name, argv, out, cwd=None, timeout=300):
        self.stages.append(name)
        argv = [str(value) for value in argv]
        if name.startswith('encode-'):
            output = Path(argv[4])
            output.touch()
            with output.open('r+b') as handle:
                handle.truncate(tiled_larger.SAMPLE_BYTES)
            if self.diverge and name.startswith('encode-donor'):
                with output.open('r+b') as handle:
                    handle.seek(tiled_larger.SAMPLE_BYTES - 1)
                    handle.write(bytes([0xff]))
            return record(name, stdout=tiled_larger.PASS_MARKER, argv=argv)
        if name.startswith('decode-'):
            Path(argv[4]).write_bytes(tiled_larger.expected_payload())
            return record(name, stdout=tiled_larger.PASS_MARKER, argv=argv)
        if name.startswith('refuse-'):
            return record(name, returncode=1, stdout='refused', argv=argv)
        if name == 'build-donor':
            Path(argv[argv.index('-o') + 1]).write_bytes(b'donor binary')
        return record(name, argv=argv)


class Layout(unittest.TestCase):
    def test_layout_matches_probe_constants(self):
        self.assertEqual(tiled_larger.layout(), {
            'tile_side': 33, 'tiles_x': 6, 'tiles_y': 5, 'tiles': 30,
            'group_size': 5, 'groups': 6, 'shard_data_bytes': 32,
            'capacity_bytes': 476, 'dead_zone_border_pixels': 730,
            'samples_per_stream': 2_137_600, 'sample_bytes_per_stream': 8_550_400,
        })

    def test_check_layout_returns_expected(self):
        self.assertEqual(tiled_larger.check_layout(), tiled_larger.layout())

    def test_payload_is_deterministic_full_capacity(self):
        payload = tiled_larger.expected_payload()
        self.assertEqual(len(payload), 476)
        self.assertEqual(payload[:5], bytes([37, 186, 79, 228, 121]))
        self.assertEqual(payload[-1], 156)
        self.assertEqual(payload, tiled_larger.expected_payload())


class Refusal(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.destination = self.root / 'unexpected.bin'

    def test_clean_nonzero_exit_without_output_is_a_refusal(self):
        evidence = tiled_larger.require_refusal(record('refuse', returncode=1), self.destination)
        self.assertTrue(evidence['refused'])
        self.assertFalse(self.destination.exists())

    def test_successful_decode_is_not_a_refusal(self):
        with self.assertRaisesRegex(tiled_larger.ProbeFailure, 'instead of refusing'):
            tiled_larger.require_refusal(record('refuse', returncode=0), self.destination)

    def test_signal_death_is_an_infrastructure_failure(self):
        with self.assertRaises(tiled_larger.InfrastructureFailure):
            tiled_larger.require_refusal(record('refuse', returncode=-9), self.destination)

    def test_output_written_despite_refusal_fails(self):
        self.destination.write_bytes(b'unexpected payload')
        with self.assertRaisesRegex(tiled_larger.ProbeFailure, 'despite refusing'):
            tiled_larger.require_refusal(record('refuse', returncode=1), self.destination)

    def test_timeout_is_an_infrastructure_failure_not_a_refusal(self):
        with mock.patch.object(tiled_larger.subprocess, 'run',
                               side_effect=subprocess.TimeoutExpired(['child'], 1)):
            with self.assertRaises(tiled_larger.InfrastructureFailure):
                tiled_larger.execute('refuse', ['child'], self.root, timeout=1)

    def test_start_failure_is_an_infrastructure_failure(self):
        with mock.patch.object(tiled_larger.subprocess, 'run', side_effect=OSError('missing')):
            with self.assertRaises(tiled_larger.InfrastructureFailure):
                tiled_larger.execute('refuse', ['missing-child'], self.root)

    def test_require_success_rejects_failure_and_missing_marker(self):
        with self.assertRaisesRegex(tiled_larger.ProbeFailure, 'exited 1'):
            tiled_larger.require_success(record('encode', returncode=1))
        with self.assertRaisesRegex(tiled_larger.ProbeFailure, 'marker'):
            tiled_larger.require_success(record('encode', returncode=0, stdout=''))


class ProbeRun(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.out = self.root / 'out'
        self.out.mkdir()
        self.artifact = self.root / 'artifact'
        self.artifact.write_bytes(b'faber binary')
        self.faber = self.root / 'faber'
        self.faber.write_bytes(b'compiler')

    def fake_run(self, diverge=False):
        children = FakeChildren(self.root, diverge=diverge)
        patch_execute = mock.patch.object(tiled_larger, 'execute', side_effect=children)
        patch_artifact = mock.patch.object(tiled_larger, 'FABER_ARTIFACT', self.artifact)
        with patch_execute, patch_artifact:
            receipt = {'builds': {}, 'cases': []}
            tiled_larger.run_probe(self.faber, self.out, receipt)
            return receipt, children

    def test_accepted_run_covers_both_keys_and_every_stage(self):
        receipt, children = self.fake_run()
        self.assertTrue(receipt['accepted'])
        self.assertEqual([case['key'] for case in receipt['cases']],
                         list(tiled_larger.KEYS))
        for suffix in ('alpha', 'beta'):
            for stage in ('encode-faber-%s', 'encode-donor-%s',
                          'decode-faber-of-donor-%s', 'decode-donor-of-faber-%s',
                          'decode-faber-self-%s', 'decode-donor-self-%s',
                          'refuse-faber-%s', 'refuse-donor-%s'):
                self.assertIn(stage % suffix, children.stages)
        case = receipt['cases'][0]
        self.assertTrue(case['complete_raw_parity'])
        self.assertEqual(case['encode']['faber']['output_bytes'],
                         tiled_larger.SAMPLE_BYTES)
        self.assertEqual(case['decode']['faber_of_donor']['recovered_metadata'],
                         {'session_id': 1, 'index': 2, 'count': 4})
        self.assertEqual(case['decode']['donor_of_faber']['payload_sha256'],
                         receipt['payload_sha256'])
        self.assertTrue(case['wrong_key_refusals']['faber']['refused'])
        self.assertTrue(case['wrong_key_refusals']['donor']['refused'])
        self.assertIn('dead-zone', case['comparison'])
        self.assertEqual(receipt['layout'], tiled_larger.layout())

    def test_build_commands_are_recorded(self):
        receipt, _ = self.fake_run()
        self.assertEqual(receipt['builds']['faber']['command'],
                         [str(self.faber), 'build',
                          str(tiled_larger.HERE / 'src/tiled_larger_probe.fab'),
                          '--target', 'rust', '--release'])
        self.assertEqual(receipt['builds']['donor']['command'][:3],
                         ['rustc', '--edition=2024', '-O'])
        self.assertEqual(receipt['builds']['donor']['binary'],
                         str(self.out / 'tiled-larger-donor'))

    def test_raw_divergence_is_not_accepted(self):
        with self.assertRaisesRegex(tiled_larger.ProbeFailure, 'parity'):
            self.fake_run(diverge=True)

    def test_wrong_stream_length_is_not_accepted(self):
        original = tiled_larger.SAMPLE_BYTES
        children = FakeChildren(self.root)

        def short_encode(name, argv, out, cwd=None, timeout=300):
            evidence = children(name, argv, out, cwd=cwd, timeout=timeout)
            if name.startswith('encode-'):
                with Path(argv[4]).open('r+b') as handle:
                    handle.truncate(original - 4)
            return evidence

        with (mock.patch.object(tiled_larger, 'execute', side_effect=short_encode),
              mock.patch.object(tiled_larger, 'FABER_ARTIFACT', self.artifact)):
            with self.assertRaisesRegex(tiled_larger.ProbeFailure, 'instead of 8550400'):
                tiled_larger.run_probe(self.faber, self.out, {'builds': {}, 'cases': []})

    def test_recovered_payload_mismatch_is_not_accepted(self):
        children = FakeChildren(self.root)

        def corrupt_decode(name, argv, out, cwd=None, timeout=300):
            evidence = children(name, argv, out, cwd=cwd, timeout=timeout)
            if name.startswith('decode-'):
                Path(argv[4]).write_bytes(bytes(tiled_larger.CAPACITY))
            return evidence

        with (mock.patch.object(tiled_larger, 'execute', side_effect=corrupt_decode),
              mock.patch.object(tiled_larger, 'FABER_ARTIFACT', self.artifact)):
            with self.assertRaisesRegex(tiled_larger.ProbeFailure, 'payload'):
                tiled_larger.run_probe(self.faber, self.out, {'builds': {}, 'cases': []})

    def test_wrong_key_success_is_not_accepted(self):
        children = FakeChildren(self.root)

        def accepting_refusal(name, argv, out, cwd=None, timeout=300):
            evidence = children(name, argv, out, cwd=cwd, timeout=timeout)
            if name.startswith('refuse-'):
                Path(argv[4]).write_bytes(tiled_larger.expected_payload())
                evidence['returncode'] = 0
                evidence['stdout_tail'] = tiled_larger.PASS_MARKER
            return evidence

        with (mock.patch.object(tiled_larger, 'execute', side_effect=accepting_refusal),
              mock.patch.object(tiled_larger, 'FABER_ARTIFACT', self.artifact)):
            with self.assertRaisesRegex(tiled_larger.ProbeFailure, 'wrong key'):
                tiled_larger.run_probe(self.faber, self.out, {'builds': {}, 'cases': []})

    def test_missing_compiler_receipt_is_not_accepted(self):
        with contextlib.redirect_stderr(io.StringIO()) as errors:
            self.assertEqual(tiled_larger.main(['--out', str(self.root / 'receipt-out'),
                                                '--faber', str(self.root / 'missing')]), 1)
        receipt = json.loads((self.root / 'receipt-out/receipt.json').read_text())
        self.assertFalse(receipt['accepted'])
        self.assertIn('failure', receipt)
        self.assertIn('scope', receipt)
        self.assertIn('not production profile support', receipt['scope'])
        self.assertIn('not full-frame', receipt['scope'])
        self.assertTrue(errors.getvalue().startswith('FAIL:'))

    def test_receipt_records_distinctions_and_configuration(self):
        with contextlib.redirect_stderr(io.StringIO()):
            tiled_larger.main(['--out', str(self.root / 'receipt-out'),
                              '--faber', str(self.root / 'missing')])
        receipt = json.loads((self.root / 'receipt-out/receipt.json').read_text())
        self.assertEqual(receipt['method']['configuration'], tiled_larger.PROFILE)
        self.assertEqual(receipt['method']['keys'], list(tiled_larger.KEYS))
        self.assertEqual(receipt['method']['block'], {'session_id': 1, 'index': 2, 'count': 4})
        self.assertIn('no floating-point tolerance', receipt['method']['parity'])
        self.assertIn('dead-zone border noise', receipt['method']['parity'])
        joined = ' '.join(receipt['method']['limitations'])
        self.assertIn('does not calibrate', joined)
        self.assertIn('full-frame padded detector profile', joined)
        self.assertIn('single configuration', joined)


if __name__ == '__main__':
    unittest.main()
