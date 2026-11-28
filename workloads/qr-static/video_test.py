#!/usr/bin/env python3
"""Adapter integrity checks; no compiler or native-code build is needed."""
import array
import contextlib
import io
import importlib.util
import json
import os
from pathlib import Path
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

SPEC = importlib.util.spec_from_file_location('video', Path(__file__).with_name('video.py'))
video = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(video)


def header(blocks=1):
    return video.HEADER.pack(b'QTV1', 1, *video.PROFILE, *video.PARAMETERS, blocks, 1)


class Integrity(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_publish_recovered_replaces_complete_file_in_sync_order(self):
        source, destination = self.root / 'recovered.bin', self.root / 'destination.bin'
        source.write_bytes(b'complete recovered payload')
        destination.write_bytes(b'old sentinel')
        events = []
        copy = video.shutil.copyfileobj
        fsync = video.os.fsync
        replace = video.os.replace

        def record_copy(*args, **kwargs):
            events.append('copy')
            return copy(*args, **kwargs)

        def record_fsync(descriptor):
            events.append('directory-sync' if stat.S_ISDIR(video.os.fstat(descriptor).st_mode)
                          else 'file-sync')
            return fsync(descriptor)

        def record_replace(staged, target):
            events.append('replace')
            return replace(staged, target)

        with (mock.patch.object(video.shutil, 'copyfileobj', side_effect=record_copy),
              mock.patch.object(video.os, 'fsync', side_effect=record_fsync),
              mock.patch.object(video.os, 'replace', side_effect=record_replace)):
            video._publish_recovered(source, destination)

        expected = ['copy', 'file-sync', 'replace']
        if os.name == 'posix':
            expected.append('directory-sync')
        self.assertEqual(events, expected)
        self.assertEqual(destination.read_bytes(), b'complete recovered payload')
        self.assertEqual(list(self.root.glob('.destination.bin.*.tmp')), [])

        absent = self.root / 'new-destination.bin'
        video._publish_recovered(source, absent)
        self.assertEqual(absent.read_bytes(), b'complete recovered payload')
        self.assertEqual(list(self.root.glob('.new-destination.bin.*.tmp')), [])

    def test_publish_pre_replace_failures_preserve_destinations_and_clean_staging(self):
        source = self.root / 'recovered.bin'
        source.write_bytes(b'complete recovered payload')

        def fail_during_copy(recovered, target, length=0):
            target.write(b'partial staged data')
            raise OSError('injected copy failure')

        failures = (
            ('copy', mock.patch.object(video.shutil, 'copyfileobj', side_effect=fail_during_copy)),
            ('file-sync', mock.patch.object(video.os, 'fsync', side_effect=OSError('injected sync failure'))),
            ('replace', mock.patch.object(video.os, 'replace', side_effect=OSError('injected replace failure'))),
        )
        for failure_name, injection in failures:
            for existed in (False, True):
                with self.subTest(failure=failure_name, existed=existed):
                    destination = self.root / ('%s-%s.bin' % (failure_name, existed))
                    sentinel = b'pre-existing destination sentinel'
                    if existed:
                        destination.write_bytes(sentinel)
                    else:
                        destination.unlink(missing_ok=True)
                    with injection, self.assertRaises(OSError):
                        video._publish_recovered(source, destination)
                    if existed:
                        self.assertEqual(destination.read_bytes(), sentinel)
                    else:
                        self.assertFalse(destination.exists())
                    self.assertEqual(list(self.root.glob('.' + destination.name + '.*.tmp')), [])

    @unittest.skipUnless(os.name == 'posix', 'directory fsync is used on POSIX')
    def test_directory_sync_failure_reports_error_after_complete_replace(self):
        source, destination = self.root / 'recovered.bin', self.root / 'destination.bin'
        source.write_bytes(b'complete recovered payload')
        destination.write_bytes(b'old sentinel')
        real_fsync = video.os.fsync

        def fail_only_for_directory(descriptor):
            if stat.S_ISDIR(video.os.fstat(descriptor).st_mode):
                raise OSError('injected directory sync failure')
            return real_fsync(descriptor)

        with mock.patch.object(video.os, 'fsync', side_effect=fail_only_for_directory):
            with self.assertRaisesRegex(OSError, 'directory sync failure'):
                video._publish_recovered(source, destination)
        self.assertEqual(destination.read_bytes(), b'complete recovered payload')
        self.assertEqual(list(self.root.glob('.destination.bin.*.tmp')), [])

    def test_publication_failure_is_not_accepted_as_invalid_carrier_refusal(self):
        runner = mock.Mock()
        runner.out = self.root
        carrier = self.root / 'carrier.mkv'
        carrier.write_bytes(b'carrier')
        destination = self.root / 'destination.bin'
        destination.write_bytes(b'keep this exact destination')

        def native_decode(_name, command, cwd=None):
            Path(command[4]).write_bytes(b'recovered payload')

        runner.run.side_effect = native_decode
        with (mock.patch.object(video, 'demux', return_value={}),
              mock.patch.object(video.os, 'replace', side_effect=OSError('injected publication failure'))):
            with self.assertRaisesRegex(OSError, 'publication failure'):
                video.rejected_decode(carrier, 'key', self.root / 'native', runner,
                                      'wrong_key', destination)
        self.assertEqual(destination.read_bytes(), b'keep this exact destination')
        self.assertEqual(list(self.root.glob('.destination.bin.*.tmp')), [])

    def test_header_exact_layout(self):
        self.assertEqual(video.HEADER.size, 56)
        info = video.parse_header(header(2))
        self.assertEqual(info['frames'], 128)
        self.assertEqual(info['samples'], 165 * 132 * 128)

    def test_invalid_header_fields(self):
        for offset, value in ((4, 2), (8, 166), (12, 133), (16, 3), (20, 65),
                              (24, 4), (28, 3), (44, 0), (44, 65), (48, 2)):
            raw = bytearray(header())
            struct.pack_into('<I', raw, offset, value)
            with self.subTest(offset=offset, value=value), self.assertRaises(ValueError):
                video.parse_header(raw)
        for offset, value in ((32, float('nan')), (36, .23), (40, 7.)):
            raw = bytearray(header())
            struct.pack_into('<f', raw, offset, value)
            with self.assertRaises(ValueError):
                video.parse_header(raw)
        for raw in (b'', header()[:-1], header() + b'x', b'FAIL' + header()[4:]):
            with self.assertRaises(ValueError):
                video.parse_header(raw)

    def test_wire_sample_count_corruption(self):
        wire = self.root / 'raw.qtv'
        for tail in (b'', b'\0' * 4, b'\0' * (165 * 132 * 64 * 4 + 4)):
            wire.write_bytes(header() + tail)
            with self.assertRaises(ValueError):
                video.validate_wire(wire)

    def test_reordering_preserves_frames_but_changes_window_order(self):
        wire, changed = self.root / 'wire.qtv', self.root / 'changed.qtv'
        size = 165 * 132 * 64 * 4
        wire.write_bytes(header(3) + b'a' * size + b'b' * size + b'c' * size)
        video.change_window_order(wire, changed)
        self.assertEqual(changed.read_bytes(), header(3) + b'b' * size + b'a' * size + b'c' * size)
        self.assertEqual(video.validate_wire(changed)[1]['blocks'], 3)

    def test_duplicate_window_preserves_frame_count(self):
        wire, changed = self.root / 'wire.qtv', self.root / 'changed.qtv'
        size = 165 * 132 * 64 * 4
        wire.write_bytes(header(2) + b'a' * size + b'b' * size)
        video.change_window_order(wire, changed, duplicate=True)
        self.assertEqual(changed.read_bytes(), header(2) + b'a' * size * 2)
        self.assertEqual(video.validate_wire(changed)[1]['blocks'], 2)

    def test_quantization_full_buffer(self):
        wire = self.root / 'raw.qtv'
        gray = self.root / 'raw.gray'
        restored = self.root / 'restored.qtv'
        count = 165 * 132 * 64
        pattern = [-2., -1., -.5, 0., .5, 1., 2.]
        values = array.array('f', (pattern[index % len(pattern)] for index in range(count)))
        if sys.byteorder != 'little':
            values.byteswap()
        wire.write_bytes(header() + values.tobytes())
        video.quantize(wire, gray)
        expected = bytes(round(min(1., max(-1., pattern[index % len(pattern)])) * 127.5 + 127.5)
                         for index in range(count))
        self.assertEqual(gray.read_bytes(), expected)
        video.dequantize(gray, restored, header())
        video.validate_wire(restored)
        actual = array.array('f')
        actual.frombytes(restored.read_bytes()[56:])
        if sys.byteorder != 'little':
            actual.byteswap()
        self.assertTrue(all(abs(value - (2. * byte / 255. - 1.)) < 1e-7
                            for value, byte in zip(actual, expected)))

    def test_nonfinite_quantization(self):
        wire, gray = self.root / 'nan.qtv', self.root / 'nan.gray'
        wire.write_bytes(header() + struct.pack('<f', float('nan')) + bytes((165 * 132 * 64 - 1) * 4))
        with self.assertRaises(ValueError):
            video.quantize(wire, gray)

    def test_demux_exact_count_required(self):
        gray, wire = self.root / 'short.gray', self.root / 'short.qtv'
        for size in (0, 165 * 132 * 64 - 1, 165 * 132 * 64 + 1):
            gray.write_bytes(bytes(size))
            with self.assertRaises(ValueError):
                video.dequantize(gray, wire, header())
        self.assertFalse(wire.exists())

    def test_probe_rejects_missing_metadata_or_wrong_codec_before_decode(self):
        runner = mock.Mock()
        for probe in ({}, {'format': {'tags': {'QTV1': header().hex()}}, 'streams': []},
                      {'format': {'tags': {'QTV1': header().hex()}},
                       'streams': [{'codec_name': 'h264', 'pix_fmt': 'gray', 'width': 165, 'height': 132}]}):
            runner.run.return_value = (json.dumps(probe).encode(), 0)
            with self.assertRaises(ValueError):
                video.demux(self.root / 'carrier.mkv', self.root / 'raw.qtv', runner)

    def test_missing_executable_is_structured_infrastructure_failure(self):
        runner = video.Runner(self.root / 'logs')
        with mock.patch.object(video.subprocess, 'Popen', side_effect=FileNotFoundError('no ffmpeg')):
            with self.assertRaises(video.InfrastructureFailure) as caught:
                runner.run('probe', ['missing-ffprobe', 'input.mkv'])
        failure = caught.exception
        self.assertEqual(failure.stage, 'probe')
        self.assertEqual(failure.argv, ['missing-ffprobe', 'input.mkv'])
        self.assertIsNone(failure.return_status)
        self.assertEqual(failure.category, 'infrastructure_error')
        self.assertTrue((runner.out / failure.log).is_file())
        with mock.patch.object(video, 'decode', side_effect=failure):
            with self.assertRaises(video.InfrastructureFailure):
                video.rejected_decode(self.root / 'carrier', 'key', self.root / 'native',
                                      mock.Mock(out=self.root), 'wrong_key')

    def test_timeout_is_not_a_rejection_exit(self):
        runner = video.Runner(self.root / 'logs')
        proc = mock.Mock(pid=123, returncode=-signal.SIGKILL)
        proc.communicate.side_effect = [subprocess.TimeoutExpired(['slow-tool'], 0.01), (b'', None)]
        with mock.patch.object(video.subprocess, 'Popen', return_value=proc), \
             mock.patch.object(video.os, 'killpg'):
            with self.assertRaises(video.ChildFailure) as caught:
                runner.run('decode', ['slow-tool'], timeout=0.01)
        self.assertEqual(caught.exception.category, 'timeout')
        self.assertEqual(caught.exception.return_status, -signal.SIGKILL)
        self.assertEqual(caught.exception.stage, 'decode')
        self.assertEqual(caught.exception.log, '01-decode.log')
        with mock.patch.object(video, 'decode', side_effect=caught.exception):
            with self.assertRaises(video.RejectionMismatchError):
                video.rejected_decode(self.root / 'carrier', 'key', self.root / 'native',
                                      mock.Mock(out=self.root), 'wrong_key')

    def test_signal_death_is_structured_child_failure(self):
        runner = video.Runner(self.root / 'logs')
        proc = mock.Mock(pid=123, returncode=-signal.SIGTERM)
        proc.communicate.return_value = (b'', None)
        with mock.patch.object(video.subprocess, 'Popen', return_value=proc):
            with self.assertRaises(video.ChildFailure) as caught:
                runner.run('native-decode', ['native', 'decode'])
        self.assertEqual(caught.exception.category, 'child_signal')
        self.assertEqual(caught.exception.return_status, -signal.SIGTERM)
        with mock.patch.object(video, 'decode', side_effect=caught.exception):
            with self.assertRaises(video.RejectionMismatchError):
                video.rejected_decode(self.root / 'carrier', 'key', self.root / 'native',
                                      mock.Mock(out=self.root), 'wrong_key')

    def test_unexpected_rejection_stage_does_not_pass(self):
        runner = mock.Mock()
        runner.out = self.root
        error = video.ChildFailure('probe', ['ffprobe'], 2, '01-probe.log', 'child_exit')
        with mock.patch.object(video, 'decode', side_effect=error):
            with self.assertRaises(video.RejectionMismatchError) as caught:
                video.rejected_decode(self.root / 'carrier', 'key', self.root / 'native',
                                      runner, 'wrong_key')
        self.assertEqual(caught.exception.evidence['stage'], 'probe')
        self.assertEqual(caught.exception.evidence['log'], '01-probe.log')

    def test_infrastructure_and_unrelated_os_errors_are_not_negative_receipts(self):
        runner = mock.Mock()
        runner.out = self.root
        for failure in (PermissionError('unrelated filesystem failure'), OSError('disk I/O failure')):
            with self.subTest(error=repr(failure)), mock.patch.object(video, 'decode', side_effect=failure):
                with self.assertRaises(OSError):
                    video.rejected_decode(self.root / 'carrier', 'key', self.root / 'native',
                                          runner, 'wrong_key')

    def test_successful_invalid_decode_does_not_count_as_rejection(self):
        runner = mock.Mock()
        runner.out = self.root
        with mock.patch.object(video, 'decode', return_value={}):
            with self.assertRaises(video.RejectionMismatchError) as caught:
                video.rejected_decode(self.root / 'carrier', 'key', self.root / 'native',
                                      runner, 'wrong_key')
        self.assertEqual(caught.exception.evidence['category'], 'unexpected_success')

    def test_refusal_preserves_absent_and_preexisting_destinations(self):
        runner = mock.Mock()
        runner.out = self.root
        carrier = self.root / 'carrier.mkv'
        carrier.write_bytes(b'carrier fixture')
        absent = self.root / 'absent.bin'
        expected = video.ChildFailure('native-decode', ['native', 'decode'], 1,
                                      '02-native-decode.log', 'child_exit')
        with (mock.patch.object(video, 'demux', return_value={}),
              mock.patch.object(runner, 'run', side_effect=expected)):
            receipt = video.rejected_decode(carrier, 'key', self.root / 'native',
                                            runner, 'wrong_key', absent)
        self.assertFalse(absent.exists())
        self.assertEqual(receipt['stage'], 'native-decode')
        self.assertEqual(receipt['log'], '02-native-decode.log')

        sentinel = self.root / 'sentinel.bin'
        sentinel.write_bytes(b'keep this exact destination')
        with (mock.patch.object(video, 'demux', return_value={}),
              mock.patch.object(runner, 'run', side_effect=expected)):
            video.rejected_decode(carrier, 'key', self.root / 'native', runner, 'wrong_key', sentinel)
        self.assertEqual(sentinel.read_bytes(), b'keep this exact destination')

        def overwrite_then_refuse(_carrier, _key, output, _binary, _runner):
            output.write_bytes(b'corrupted sentinel')
            raise expected
        with mock.patch.object(video, 'decode', side_effect=overwrite_then_refuse):
            with self.assertRaises(video.RejectionMismatchError):
                video.rejected_decode(carrier, 'key', self.root / 'native', runner,
                                      'wrong_key', sentinel)
        self.assertEqual(sentinel.read_bytes(), b'corrupted sentinel')
        sentinel.write_bytes(b'keep this exact destination')

    def test_required_negative_failure_cannot_pass(self):
        runner = mock.Mock()
        runner.out = self.root
        with mock.patch.object(video, 'decode', return_value={}):
            with self.assertRaises(video.RejectionMismatchError):
                video.rejected_decode(self.root / 'carrier', 'key', self.root / 'native', runner, 'wrong_key')

    def test_decoder_native_cwd_has_only_explicit_protocol_inputs(self):
        carrier = self.root / 'carrier.mkv'
        carrier.write_bytes(b'carrier')
        runner = mock.Mock()
        def demux(local, wire, supplied_runner, cwd=None):
            self.assertEqual(local.parent, cwd)
            wire.write_bytes(header())
            return video.parse_header(header())
        def native(name, command, cwd=None):
            self.assertEqual(name, 'native-decode')
            self.assertEqual({path.name for path in cwd.iterdir()},
                             {'carrier.mkv', 'key', 'extracted.qtv'})
            self.assertEqual(command[1:4], ['decode', cwd / 'extracted.qtv', 'secret'])
            Path(command[4]).write_bytes(b'recovered')
        runner.run.side_effect = native
        with mock.patch.object(video, 'demux', side_effect=demux):
            output = self.root / 'recovered.bin'
            video.decode(carrier, 'secret', output, self.root / 'native', runner)
        self.assertEqual(output.read_bytes(), b'recovered')

    def test_failure_receipt_is_not_accepted(self):
        out = self.root / 'receipt'
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(video.main(['acceptance', '--out', str(out), '--skip-build',
                                         '--faber', str(self.root / 'missing')]), 1)
        receipt = json.loads((out / 'receipt.json').read_text())
        self.assertFalse(receipt['accepted'])
        self.assertIn('failure', receipt)


if __name__ == '__main__':
    unittest.main()
