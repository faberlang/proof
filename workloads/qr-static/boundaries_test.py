#!/usr/bin/env python3
"""Focused fixed-profile boundary harness checks; no compiler or media build needed."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location('boundaries', Path(__file__).with_name('boundaries.py'))
boundaries = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(boundaries)


class FakeRunner:
    def __init__(self, out, mode='write'):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.counter = 0
        self.timings = {}
        self.last_log = None
        self.mode = mode

    def run(self, name, command, timeout=300, check=True):
        self.counter += 1
        self.last_log = '%02d-%s.log' % (self.counter, name)
        self.timings['%02d-%s' % (self.counter, name)] = .25
        (self.out / self.last_log).write_text('child stderr\n')
        if self.mode == 'infrastructure':
            raise boundaries.video.InfrastructureFailure(name, command, self.last_log, 'planted spawn failure')
        if name == 'native-encode-capacity':
            (self.out / self.last_log).write_text(boundaries.CAPACITY_REFUSAL + '\n')
            raise boundaries.video.ChildFailure(name, command, 1, self.last_log, 'child_exit')
        if self.mode == 'write':
            Path(command[-1]).write_bytes(b'fresh result')
        return b'', 0


class FixedProfile(unittest.TestCase):
    def test_six_cases_cover_the_window_and_frame_transitions(self):
        self.assertEqual(boundaries.CASES, (0, 239, 240, 241, 18132, 18133))
        self.assertEqual([boundaries.expected_windows(n) for n in boundaries.CASES], [1, 1, 1, 2, 64, 65])
        self.assertEqual(boundaries.expected_windows(18132) * boundaries.video.PROFILE[3], 4096)
        self.assertEqual(boundaries.video.MAX_INPUT, 18132)

    def test_fixtures_are_deterministic_and_opaque_including_empty(self):
        self.assertEqual(boundaries.fixture_bytes(0), b'')
        first = boundaries.fixture_bytes(1024)
        self.assertEqual(first, boundaries.fixture_bytes(1024))
        self.assertGreater(len(set(first)), 200)
        self.assertNotEqual(first[:32], first[32:64])

    def test_linux_and_macos_peak_rss_are_normalized_to_bytes(self):
        linux = {'available': True, 'unit': 'KiB'}
        mac = {'available': True, 'unit': 'bytes'}
        self.assertEqual(boundaries.peak_rss_bytes('Maximum resident set size (kbytes): 123\n', linux), 125952)
        self.assertEqual(boundaries.peak_rss_bytes('  456 maximum resident set size\n', mac), 456)
        self.assertIsNone(boundaries.peak_rss_bytes('no measurement', linux))
        unavailable = {'available': False, 'unit': None}
        self.assertIsNone(boundaries.peak_rss_bytes('anything', unavailable))

    def test_expected_capacity_refusal_requires_child_exit_marker_and_no_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            output, log = root / 'unexpected.qtv', root / 'child.log'
            log.write_text(boundaries.CAPACITY_REFUSAL + '\n')
            error = boundaries.video.ChildFailure('native-encode-capacity', ['native', 'encode'],
                                                  1, log.name, 'child_exit')
            result = boundaries.attributable_capacity_refusal(error, output, log)
            self.assertTrue(result['accepted'])
            self.assertEqual(result['stage'], 'native-encode-capacity')
            self.assertEqual(result['category'], 'child_exit')
            for status, category, text, create_output in ((0, 'child_exit', boundaries.CAPACITY_REFUSAL, False),
                                                           (1, 'child_exit', 'unrelated panic', False),
                                                           (1, 'child_exit', boundaries.CAPACITY_REFUSAL, True),
                                                           (1, 'infrastructure_error', boundaries.CAPACITY_REFUSAL, False)):
                output.unlink(missing_ok=True)
                log.write_text(text)
                if create_output:
                    output.write_bytes(b'not fresh')
                failure = boundaries.video.ChildFailure('native-encode-capacity', ['native', 'encode'],
                                                        status, log.name, category)
                with self.subTest(status=status, category=category, text=text, create_output=create_output):
                    with self.assertRaises(boundaries.video.RejectionMismatchError):
                        boundaries.attributable_capacity_refusal(failure, output, log)

    def test_stale_file_cannot_satisfy_native_child_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            out = root / 'logs'
            out.mkdir()
            source = root / 'source.bin'
            source.write_bytes(b'input')
            destination = root / 'new-output.bin'
            destination.write_bytes(b'stale')
            meter = {'available': False, 'command_prefix': [], 'reason': 'planted unavailable meter'}
            result = boundaries.native_child(FakeRunner(out), meter, 'native-test', root / 'binary',
                                             ['encode', source, boundaries.KEY, destination], destination)
            self.assertEqual(destination.read_bytes(), b'fresh result')
            self.assertEqual(result['peak_rss'], {'bytes': None, 'unit': 'bytes',
                                                   'status': 'unavailable',
                                                   'reason': 'planted unavailable meter'})

    def test_infrastructure_failure_cannot_be_classified_as_expected_refusal(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            runner = FakeRunner(root / 'logs', mode='infrastructure')
            meter = {'available': False, 'command_prefix': [], 'reason': 'not available'}
            with self.assertRaises(boundaries.video.InfrastructureFailure):
                boundaries.run_case(18133, None, root / 'native', root / 'donor', root,
                                    runner, meter)
            self.assertFalse((root / 'case-18133/native-raw.qtv').exists())

    def test_successful_child_that_writes_nothing_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            out = root / 'logs'
            out.mkdir()
            source = root / 'source.bin'
            source.write_bytes(b'input')
            destination = root / 'empty-output.bin'
            meter = {'available': False, 'command_prefix': [], 'reason': 'not available'}
            runner = FakeRunner(out, mode='no-write')
            with self.assertRaisesRegex(ValueError, 'wrote no fresh output'):
                boundaries.native_child(runner, meter, 'native-no-write', root / 'binary',
                                         ['encode', source, boundaries.KEY, destination], destination)


if __name__ == '__main__':
    unittest.main()
