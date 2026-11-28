#!/usr/bin/env python3
"""Measure fixed-profile QR payload boundaries, parity, carrier recovery, and RSS."""
import argparse
import filecmp
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
_SPEC = importlib.util.spec_from_file_location('qr-static-video', HERE / 'video.py')
video = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(video)

WINDOW_CAPACITY = 284
MANIFEST_BYTES = 44
CASES = (0, 239, 240, 241, 18132, 18133)
KEY = 'qr-static-boundaries'
CHILD_TIMEOUT = 600
BUILD_TIMEOUT = 900
CAPACITY_REFUSAL = 'original exceeds 64-window capacity'


def sha(path):
    return video.sha(path)


def fixture_bytes(total):
    """Deterministic opaque bytes from a SHA-256 hash chain."""
    output = bytearray()
    block = b'qr-static/fixed-profile-boundaries\0'
    while len(output) < total:
        block = hashlib.sha256(block).digest()
        output.extend(block)
    return bytes(output[:total])


def expected_windows(size):
    return max(1, (size + MANIFEST_BYTES + WINDOW_CAPACITY - 1) // WINDOW_CAPACITY)


def rss_meter():
    """Return a supported /usr/bin/time RSS wrapper, or an explicit unavailable record."""
    executable = '/usr/bin/time'
    if not Path(executable).is_file() or not os.access(executable, os.X_OK):
        return {'available': False, 'reason': '%s is unavailable' % executable,
                'command_prefix': [], 'format': None, 'unit': None}
    if platform.system() == 'Darwin':
        return {'available': True, 'reason': None, 'command_prefix': [executable, '-l'],
                'format': 'macOS /usr/bin/time -l maximum resident set size', 'unit': 'bytes'}
    if platform.system() == 'Linux':
        return {'available': True, 'reason': None, 'command_prefix': [executable, '-v'],
                'format': 'GNU /usr/bin/time -v Maximum resident set size', 'unit': 'KiB'}
    return {'available': False, 'reason': 'no supported /usr/bin/time RSS format for %s' % platform.system(),
            'command_prefix': [], 'format': None, 'unit': None}


def peak_rss_bytes(log_text, meter):
    if not meter['available']:
        return None
    if meter['unit'] == 'bytes':
        match = re.search(r'^\s*(\d+)\s+maximum resident set size\s*$', log_text, re.MULTILINE | re.IGNORECASE)
        return int(match.group(1)) if match else None
    match = re.search(r'^\s*Maximum resident set size \(kbytes\):\s*(\d+)\s*$',
                      log_text, re.MULTILINE | re.IGNORECASE)
    return int(match.group(1)) * 1024 if match else None


def clean(path):
    path = Path(path)
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    if path.exists():
        raise ValueError('could not clear stale output before child: %s' % path)


def child_command(meter, binary, *arguments):
    return meter['command_prefix'] + [str(binary)] + [str(item) for item in arguments]


def native_child(runner, meter, name, binary, arguments, output=None, check=True):
    if output is not None:
        clean(output)
    runner.run(name, child_command(meter, binary, *arguments), timeout=CHILD_TIMEOUT, check=check)
    log_path = runner.out / runner.last_log
    key = '%02d-%s' % (runner.counter, name)
    wall = runner.timings[key]
    if output is not None and not Path(output).is_file():
        raise ValueError('%s child wrote no fresh output: %s' % (name, output))
    rss = peak_rss_bytes(log_path.read_text(errors='replace'), meter)
    if meter['available'] and rss is None:
        raise ValueError('%s: supported RSS meter did not report peak resident set size (%s)' %
                         (name, runner.last_log))
    return {'wall_seconds': round(wall, 6),
            'peak_rss': {'bytes': rss, 'unit': 'bytes',
                         'status': 'measured' if rss is not None else 'unavailable',
                         'reason': None if rss is not None else meter['reason']}}


def attributable_capacity_refusal(error, output, log_path):
    """Apply the video harness's ChildFailure/stage/category/output convention."""
    evidence = error.evidence() if isinstance(error, video.ChildFailure) else {
        'stage': getattr(error, 'stage', None), 'category': getattr(error, 'category', 'unexpected_success'),
        'argv': getattr(error, 'argv', None), 'return_status': getattr(error, 'return_status', None),
        'log': Path(log_path).name}
    evidence['log'] = Path(log_path).name
    if (not isinstance(error, video.ChildFailure) or evidence['stage'] != 'native-encode-capacity'
            or evidence['category'] != 'child_exit' or evidence['return_status'] is None
            or evidence['return_status'] <= 0):
        raise video.RejectionMismatchError('18133-byte encode was not an attributable native child exit', evidence)
    text = Path(log_path).read_text(errors='replace')
    if CAPACITY_REFUSAL not in text:
        raise video.RejectionMismatchError('18133-byte encode failure was not the fixed-profile capacity refusal', evidence)
    if Path(output).exists():
        raise video.RejectionMismatchError('18133-byte refusal wrote a new output', evidence)
    return {'accepted': True, **evidence}


def build_binaries(args, out, runner):
    native = out / 'qr-static-video'
    donor = out / 'tiled-oracle'
    records = {}
    if args.skip_build:
        if not native.is_file() or not donor.is_file():
            raise ValueError('--skip-build requires fresh/prebuilt %s and %s' % (native, donor))
        records['faber_native'] = {'skipped': True, 'binary_sha256': sha(native)}
        records['donor_rustc'] = {'skipped': True, 'binary_sha256': sha(donor)}
    else:
        generated = HERE / 'target/release/qr-static'
        clean(native)
        clean(generated)
        command = [args.faber.resolve(), 'build', HERE / 'src/video_main.fab', '--target', 'rust', '--release']
        start = time.monotonic()
        runner.run('build-faber-native', command, timeout=BUILD_TIMEOUT)
        if not generated.is_file():
            raise ValueError('native release build produced no fresh executable')
        shutil.copy2(generated, native)
        records['faber_native'] = {'command': [str(part) for part in command],
                                  'wall_seconds': round(time.monotonic() - start, 6),
                                  'binary_sha256': sha(native)}
        clean(donor)
        command = ['rustc', '--edition=2024', '-O', HERE / 'reference/tiled_main.rs', '-o', donor]
        start = time.monotonic()
        runner.run('build-donor-rustc', command, timeout=BUILD_TIMEOUT)
        if not donor.is_file():
            raise ValueError('donor build produced no fresh executable')
        records['donor_rustc'] = {'command': [str(part) for part in command],
                                  'wall_seconds': round(time.monotonic() - start, 6),
                                  'binary_sha256': sha(donor)}
    return native.resolve(), donor.resolve(), records


def source_identity(args, native, donor):
    sources = sorted(list((HERE / 'src').glob('*.fab'))
                     + list((HERE / 'reference').rglob('*.rs'))
                     + [HERE / name for name in ('boundaries.py', 'boundaries_test.py', 'video.py',
                                                   'reference/provenance.json')])
    return {'host': platform.node(), 'platform': platform.platform(), 'system': platform.system(),
            'machine': platform.machine(), 'processor': platform.processor(),
            'python': platform.python_version(), 'cpu_count': os.cpu_count(),
            'compiler_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            'tracked_dirty': bool(subprocess.check_output(['git', 'diff', 'HEAD', '--name-only'], cwd=ROOT)),
            'faber_compiler_sha256': sha(args.faber.resolve()),
            'faber_version': probe([args.faber.resolve(), '--version']),
            'rustc_version': probe(['rustc', '--version']),
            'native_binary_sha256': sha(native), 'donor_binary_sha256': sha(donor),
            'sources': {str(path.relative_to(HERE)): sha(path) for path in sources}}


def probe(command):
    try:
        result = subprocess.run([str(part) for part in command], cwd=ROOT, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=120)
        return result.stdout.decode(errors='replace').strip() or None
    except (OSError, subprocess.TimeoutExpired):
        return None


def media_conversion(raw, carrier, quantized, runner):
    clean(carrier)
    clean(quantized)
    clean(quantized.with_suffix('.gray'))
    clean(runner.out / 'mux.gray')
    start = time.monotonic()
    video.mux(raw, carrier, runner)
    mux_seconds = time.monotonic() - start
    mux_gray = runner.out / 'mux.gray'
    if mux_gray.exists():
        mux_gray.unlink()
    if not carrier.is_file() or carrier.stat().st_size == 0:
        raise ValueError('FFV1 mux wrote no fresh carrier')
    start = time.monotonic()
    info = video.demux(carrier, quantized, runner)
    demux_seconds = time.monotonic() - start
    if not quantized.is_file():
        raise ValueError('FFV1 demux wrote no fresh QTV1 output')
    return info, {'mux_seconds': round(mux_seconds, 6), 'demux_seconds': round(demux_seconds, 6),
                  'carrier_bytes': carrier.stat().st_size, 'carrier_sha256': sha(carrier),
                  'quantized_qtv_bytes': quantized.stat().st_size,
                  'quantized_qtv_sha256': sha(quantized),
                  'description': 'observed q8 quantization + lossless FFV1 Matroska mux/demux; not compared'}


def run_case(size, args, native, donor, out, runner, meter):  # noqa: C901
    expected = expected_windows(size)
    case_dir = out / ('case-%05d' % size)
    case_dir.mkdir(parents=True, exist_ok=True)
    fixture = case_dir / 'original.bin'
    fixture.write_bytes(fixture_bytes(size))
    record = {'input_bytes': size, 'input_sha256': sha(fixture), 'expected_windows': expected,
              'expected_frames': expected * video.PROFILE[3]}
    native_raw = case_dir / 'native-raw.qtv'
    donor_raw = case_dir / 'donor-raw.qtv'
    if size > video.MAX_INPUT:
        clean(native_raw)
        argv = child_command(meter, native, 'encode', fixture, KEY, native_raw)
        try:
            runner.run('native-encode-capacity', argv, timeout=CHILD_TIMEOUT)
        except video.ChildFailure as error:
            log_id = error.log
            refusal = attributable_capacity_refusal(error, native_raw, runner.out / log_id)
        else:
            evidence = {'stage': 'native-encode-capacity', 'category': 'unexpected_success',
                        'argv': [str(part) for part in argv], 'return_status': 0,
                        'log': runner.last_log}
            raise video.RejectionMismatchError('18133-byte encode succeeded; expected capacity refusal', evidence)
        log_text = (runner.out / log_id).read_text(errors='replace')
        rss = peak_rss_bytes(log_text, meter)
        if meter['available'] and rss is None:
            raise ValueError('capacity-refusal child had no RSS measurement')
        timing = runner.timings['%02d-native-encode-capacity' % runner.counter]
        record.update({'actual_windows': None, 'actual_frames': None, 'raw_bytes': None,
                       'carrier_bytes': None, 'native': {'encode': {
                           'wall_seconds': round(timing, 6),
                           'peak_rss': {'bytes': rss, 'unit': 'bytes',
                                        'status': 'measured' if rss is not None else 'unavailable',
                                        'reason': None if rss is not None else meter['reason']}}},
                       'capacity_refusal': refusal})
        return record

    native_encode = native_child(runner, meter, 'native-encode-%05d' % size, native,
                                 ['encode', fixture, KEY, native_raw], native_raw)
    donor_name = 'donor-encode-%05d' % size
    clean(donor_raw)
    runner.run(donor_name, [donor, 'encode', fixture, KEY, donor_raw], timeout=CHILD_TIMEOUT)
    if not donor_raw.is_file():
        raise ValueError('%s child wrote no fresh output' % donor_name)
    _, native_info = video.validate_wire(native_raw)
    _, donor_info = video.validate_wire(donor_raw)
    if native_info['blocks'] != expected or donor_info['blocks'] != expected:
        raise ValueError('%s-byte case emitted unexpected window count' % size)
    if native_info['frames'] != expected * video.PROFILE[3]:
        raise ValueError('%s-byte case emitted unexpected frame count' % size)
    if native_info != donor_info or not filecmp.cmp(native_raw, donor_raw, shallow=False):
        raise ValueError('%s-byte complete raw donor parity failed' % size)
    raw_bytes = native_raw.stat().st_size
    raw_hash = sha(native_raw)
    if donor_raw.stat().st_size != raw_bytes:
        raise ValueError('raw donor size differs despite byte comparison')

    carrier = case_dir / 'carrier.mkv'
    quantized = case_dir / 'quantized.qtv'
    media_info, media = media_conversion(native_raw, carrier, quantized, runner)
    if media_info['blocks'] != expected or media_info['frames'] != expected * video.PROFILE[3]:
        raise ValueError('saved carrier did not preserve expected window/frame count')
    native_raw.unlink()
    donor_raw.unlink()

    native_recovered = case_dir / 'native-recovered.bin'
    native_decode = native_child(runner, meter, 'native-decode-%05d' % size, native,
                                 ['decode', quantized, KEY, native_recovered], native_recovered)
    donor_recovered = case_dir / 'donor-recovered.bin'
    clean(donor_recovered)
    donor_decode_name = 'donor-decode-%05d' % size
    runner.run(donor_decode_name, [donor, 'decode', quantized, KEY, donor_recovered], timeout=CHILD_TIMEOUT)
    if not donor_recovered.is_file():
        raise ValueError('%s child wrote no fresh output' % donor_decode_name)
    for recovered, who in ((native_recovered, 'native'), (donor_recovered, 'donor')):
        if recovered.stat().st_size != size or not filecmp.cmp(fixture, recovered, shallow=False):
            raise ValueError('%s %s-byte decode did not recover the exact original bytes' % (who, size))
    if not filecmp.cmp(native_recovered, donor_recovered, shallow=False):
        raise ValueError('%s-byte fresh decoders disagree' % size)

    record.update({'actual_windows': native_info['blocks'], 'actual_frames': native_info['frames'],
                   'raw_bytes': raw_bytes, 'raw_sha256': raw_hash,
                   'carrier_bytes': media['carrier_bytes'], 'carrier_sha256': media['carrier_sha256'],
                   'native': {'encode': native_encode, 'decode': native_decode},
                   'donor_parity_exact': True, 'native_recovery_exact': True,
                   'donor_recovery_exact': True, 'recovered_sha256': sha(native_recovered),
                   'media': media})
    native_recovered.unlink()
    donor_recovered.unlink()
    quantized.unlink()
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE / 'out/boundaries')
    parser.add_argument('--faber', type=Path, default=ROOT / 'target/debug/faber')
    parser.add_argument('--skip-build', action='store_true')
    args = parser.parse_args(argv)
    out = args.out.resolve()
    runner = video.Runner(out)
    meter = rss_meter()
    receipt = {'schema': 1, 'kind': 'qr-static-fixed-profile-boundaries', 'accepted': False,
               'host': platform.node(), 'platform': platform.platform(), 'profile': {
                   'dimensions': video.PROFILE[:2], 'qr_version': video.PROFILE[2],
                   'frames_per_window': video.PROFILE[3], 'data_shards': video.PROFILE[4],
                   'parity_shards': video.PROFILE[5], 'parameters': video.PARAMETERS,
                   'fps': 24, 'payload_bytes_per_window': WINDOW_CAPACITY,
                   'manifest_bytes': MANIFEST_BYTES, 'max_windows': video.MAX_BLOCKS,
                   'max_input_bytes': video.MAX_INPUT},
               'resource_measurement': {'mechanism': meter['format'], 'platform': platform.system(),
                                       'reported_peak_rss_unit': meter['unit'],
                                       'normalized_peak_rss_unit': 'bytes',
                                       'available': meter['available'], 'unavailable_reason': meter['reason']},
               'expected_case_bytes': list(CASES), 'cases': [], 'identities': {}}
    start = time.monotonic()
    try:
        native, donor, builds = build_binaries(args, out, runner)
        receipt['identities'] = source_identity(args, native, donor)
        receipt['identities']['builds'] = builds
        for size in CASES:
            receipt['cases'].append(run_case(size, args, native, donor, out, runner, meter))
        receipt['accepted'] = (len(receipt['cases']) == len(CASES)
                               and [case['input_bytes'] for case in receipt['cases']] == list(CASES)
                               and all(case.get('donor_parity_exact', case.get('capacity_refusal', {}).get('accepted', False))
                                       for case in receipt['cases']))
    except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as error:
        receipt['failure'] = str(error)
        evidence = getattr(error, 'evidence', None)
        if callable(evidence):
            receipt['failure_evidence'] = evidence()
        elif evidence is not None:
            receipt['failure_evidence'] = evidence
        elif hasattr(error, 'stage') and hasattr(error, 'category'):
            receipt['failure_evidence'] = {'stage': error.stage, 'category': error.category,
                                           'argv': getattr(error, 'argv', None),
                                           'return_status': getattr(error, 'return_status', None),
                                           'log': getattr(error, 'log', None)}
        print('FAIL: ' + str(error), file=sys.stderr)
    finally:
        receipt['elapsed_seconds'] = round(time.monotonic() - start, 6)
        receipt['child_timings'] = runner.timings
        out.mkdir(parents=True, exist_ok=True)
        (out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return 0 if receipt['accepted'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
