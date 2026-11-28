#!/usr/bin/env python3
"""Repeated serial single-core QR transport benchmark against the frozen donor.

Builds the Faber native video program (release) and the frozen optimized Rust
donor outside all timed regions, recording the actual commands, tool versions,
host/platform, and binary/source hashes. Each deterministic fixture fills
exactly the requested number of 284-byte windows. Native children run strictly
sequentially: one warmup, then measured repetitions of raw-file QTV1 encode and
decode, timed separately per implementation. Both decoders receive the same
quantized QTV1 input produced by the existing lossless FFV1 media conversion,
whose durations are recorded as observed media cost and never compared; FFmpeg
is not benchmarked inside the native comparison.

Every warmup and repeat must show complete raw encode parity (Faber bytes ==
donor bytes) and exact recovered bytes. Faber/donor ratios are observations;
no speed ratio can pass or fail a benchmark. These are serial application
measurements of whole child processes including native file I/O: not isolated
kernels and not proof of CPU affinity.
"""
import argparse
import filecmp
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
_SPEC = importlib.util.spec_from_file_location('qr-static-video', HERE / 'video.py')
video = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(video)

WINDOW_CAPACITY = 284          # payload bytes per tiled window in the fixed profile
MANIFEST_BYTES = 44            # QVF1 manifest carried in front of the original bytes
FRAMES_PER_WINDOW = video.PROFILE[3]
CHILD_TIMEOUT = 300
BUILD_TIMEOUT = 600


def sha(path):
    return video.sha(path)


def line(command):
    return [str(part) for part in command]


def fixture_bytes(total):
    """Deterministic workload bytes, identical on every host and every run."""
    out = bytearray()
    block = b'qr-static/transport-bench\0'
    while len(out) < total:
        block = hashlib.sha256(block).digest()
        out += block
    return bytes(out[:total])


def workload_bytes(windows):
    """Original size that makes the encoder emit exactly `windows` full windows."""
    return windows * WINDOW_CAPACITY - MANIFEST_BYTES


def make_fixture(out, windows):
    path = out / ('fixture-%02dwin.bin' % windows)
    path.write_bytes(fixture_bytes(workload_bytes(windows)))
    return path


def window_count(text):
    values = []
    for part in text.split(','):
        part = part.strip()
        try:
            value = int(part)
        except ValueError:
            raise argparse.ArgumentTypeError('window counts must be integers, got %r' % part)
        if not 1 <= value <= video.MAX_BLOCKS:
            raise argparse.ArgumentTypeError('window counts must be 1..%d, got %s' % (video.MAX_BLOCKS, value))
        values.append(value)
    if not values:
        raise argparse.ArgumentTypeError('at least one window count is required')
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError('window counts must be distinct')
    return values


def child(runner, name, command, cwd=None, timeout=CHILD_TIMEOUT):
    """One logged, strictly sequential child run; returns (seconds, stdout, code)."""
    stdout, code = runner.run(name, command, cwd=cwd, timeout=timeout)
    return runner.timings['%02d-%s' % (runner.counter, name)], stdout, code


def child_with_output(runner, name, command, output, cwd=None, timeout=CHILD_TIMEOUT):
    """Run one child with a clean output path and require a newly written file."""
    output = Path(output)
    try:
        output.unlink()
    except FileNotFoundError:
        pass
    seconds, stdout, code = child(runner, name, command, cwd=cwd, timeout=timeout)
    if not output.is_file():
        raise ValueError('%s child wrote no output: %s' % (name, output))
    return seconds, stdout, code


def media_conversion(wire, out, runner):
    """Existing q8/FFV1 conversion: mux the raw QTV1, then demux back to f32.

    Durations are observed media cost. This is outside the native comparison;
    FFmpeg is never benchmarked against either implementation.
    """
    carrier = out / 'bench-carrier.mkv'
    quantized = out / 'bench-quantized.qtv'
    start = time.monotonic()
    info = video.mux(wire, carrier, runner)
    mux_seconds = time.monotonic() - start
    start = time.monotonic()
    video.demux(carrier, quantized, runner)
    demux_seconds = time.monotonic() - start
    return {'role': 'observed conversion cost; never compared against native runtimes',
            'mux_quantize_seconds': mux_seconds, 'demux_dequantize_seconds': demux_seconds,
            'carrier_bytes': carrier.stat().st_size, 'carrier_sha256': sha(carrier),
            'quantized_qtv': quantized.name, 'quantized_qtv_sha256': sha(quantized),
            'blocks': info['blocks'], 'frames': info['frames']}


def probe(command):
    """Best-effort tool version string; identity stays honest when absent."""
    try:
        done = subprocess.run(line(command), cwd=ROOT, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, timeout=120)
        return done.stdout.decode(errors='replace').strip() or None
    except (OSError, subprocess.TimeoutExpired):
        return None


def identities(args, receipt):
    faber = args.faber.resolve()
    sources = sorted(list((HERE / 'src').glob('*.fab')) + list((HERE / 'reference').rglob('*.rs'))
                     + [HERE / name for name in ('bench.py', 'bench_test.py', 'video.py', 'video_test.py',
                                                 'faber.toml', 'reference/provenance.json')])
    receipt['identities'] = {
        'host': platform.node(), 'platform': platform.platform(), 'machine': platform.machine(),
        'processor': platform.processor(), 'python': platform.python_version(), 'cpu_count': os.cpu_count(),
        'compiler_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'tracked_dirty': bool(subprocess.check_output(['git', 'diff', 'HEAD', '--name-only'], cwd=ROOT)),
        'faber_compiler_sha256': sha(faber),
        'faber_version': probe([faber, '--version']),
        'rustc_version': probe(['rustc', '--version']),
        'sources': {str(path.relative_to(HERE)): sha(path) for path in sources},
    }


def build_native(args, out, runner):
    """Faber native release program; build cost is recorded, never measured as runtime."""
    binary = out / 'qr-static-video'
    command = line([args.faber.resolve(), 'build', HERE / 'src/video_main.fab', '--target', 'rust', '--release'])
    record = {'command': command}
    if not args.skip_build:
        seconds, _, _ = child(runner, 'build-faber-native', command, timeout=BUILD_TIMEOUT)
        produced = HERE / 'target/release/qr-static'
        if not produced.is_file():
            raise ValueError('native release build did not produce target/release/qr-static')
        shutil.copy2(produced, binary)
        record['seconds'] = seconds
    else:
        record['skipped'] = True
    if not binary.is_file():
        raise ValueError('--skip-build requires %s' % binary)
    record['binary_sha256'] = sha(binary)
    return binary.resolve(), record


def build_donor(args, out, runner):
    """Frozen donor at optimized Rust; same build-outside-timing rule."""
    oracle = out / 'bench-oracle'
    command = line(['rustc', '--edition=2024', '-O', HERE / 'reference/tiled_main.rs', '-o', oracle])
    record = {'command': command}
    if not args.skip_build:
        seconds, _, _ = child(runner, 'build-donor-rustc', command, timeout=BUILD_TIMEOUT)
        record['seconds'] = seconds
    else:
        record['skipped'] = True
    if not oracle.is_file():
        raise ValueError('--skip-build requires %s' % oracle)
    record['binary_sha256'] = sha(oracle)
    return oracle.resolve(), record


def require_parity(wire_faber, wire_donor, windows):
    """Complete raw encode parity on the fixed profile, checked after every run."""
    _, info_faber = video.validate_wire(wire_faber)
    _, info_donor = video.validate_wire(wire_donor)
    if (info_faber['blocks'], info_donor['blocks']) != (windows, windows):
        raise ValueError('QTV1 header does not carry exactly %s windows' % windows)
    if not filecmp.cmp(wire_faber, wire_donor, shallow=False):
        raise ValueError('native and donor raw QTV1 encode parity failed')


def require_recovery(fixture, faber_out, donor_out):
    """Exact recovered bytes, checked after every decode run."""
    for path, whose in ((faber_out, 'native'), (donor_out, 'donor')):
        if not path.is_file():
            raise ValueError('%s decoder wrote no output' % whose)
        if not filecmp.cmp(fixture, path, shallow=False):
            raise ValueError('%s decode did not recover the exact original bytes' % whose)


def summarize(seconds, frames):
    median = statistics.median(seconds)
    return {'samples_seconds': [round(value, 6) for value in seconds],
            'median_seconds': round(median, 6), 'min_seconds': round(min(seconds), 6),
            'max_seconds': round(max(seconds), 6),
            'spread_seconds': round(max(seconds) - min(seconds), 6),
            'stdev_seconds': round(statistics.stdev(seconds), 6) if len(seconds) > 1 else 0.0,
            'median_frames_per_second': round(frames / median, 3)}


def bench_workload(windows, args, native, oracle, out, runner):  # noqa: C901
    fixture = make_fixture(out, windows)
    wire_faber = out / 'faber-raw.qtv'
    wire_donor = out / 'donor-raw.qtv'
    recovered_faber = out / 'faber-recovered.bin'
    recovered_donor = out / 'donor-recovered.bin'
    record = {'windows': windows, 'frames': FRAMES_PER_WINDOW * windows,
              'input_bytes': fixture.stat().st_size, 'input_sha256': sha(fixture),
              'key': args.key, 'warmups': args.warmups, 'repeats': args.repeats}

    def encode(name, binary, wire):
        seconds, _, _ = child_with_output(runner, name, [binary, 'encode', fixture, args.key, wire], wire)
        return seconds

    def decode(name, binary, quantized, recovered):
        seconds, _, _ = child_with_output(runner, name,
                                         [binary, 'decode', quantized, args.key, recovered], recovered)
        return seconds

    # Encode: warmups are never measured, but must already agree exactly.
    for index in range(args.warmups):
        encode('warmup-%02d-faber-encode' % index, native, wire_faber)
        encode('warmup-%02d-donor-encode' % index, oracle, wire_donor)
        require_parity(wire_faber, wire_donor, windows)

    samples = {'faber': {'encode': [], 'decode': []}, 'donor': {'encode': [], 'decode': []}}
    encode_runs, decode_runs, wire_hashes = [], [], set()
    for repeat in range(args.repeats):
        faber_encode = encode('r%02d-faber-encode' % repeat, native, wire_faber)
        donor_encode = encode('r%02d-donor-encode' % repeat, oracle, wire_donor)
        require_parity(wire_faber, wire_donor, windows)
        wire_hashes.add(sha(wire_faber))
        samples['faber']['encode'].append(faber_encode)
        samples['donor']['encode'].append(donor_encode)
        encode_runs.append({'repeat': repeat, 'faber_seconds': faber_encode,
                            'donor_seconds': donor_encode, 'parity_exact': True})

    # One media conversion per workload; both decoders consume this same
    # quantized QTV1 file for every warmup and measured repeat below.
    media = media_conversion(wire_faber, out, runner)
    if media['blocks'] != windows:
        raise ValueError('carrier metadata does not carry the %s-window workload' % windows)
    quantized = out / media['quantized_qtv']

    for index in range(args.warmups):
        decode('warmup-%02d-faber-decode' % index, native, quantized, recovered_faber)
        decode('warmup-%02d-donor-decode' % index, oracle, quantized, recovered_donor)
        require_recovery(fixture, recovered_faber, recovered_donor)

    for repeat in range(args.repeats):
        faber_decode = decode('r%02d-faber-decode' % repeat, native, quantized, recovered_faber)
        donor_decode = decode('r%02d-donor-decode' % repeat, oracle, quantized, recovered_donor)
        require_recovery(fixture, recovered_faber, recovered_donor)
        samples['faber']['decode'].append(faber_decode)
        samples['donor']['decode'].append(donor_decode)
        decode_runs.append({'repeat': repeat, 'faber_seconds': faber_decode,
                            'donor_seconds': donor_decode, 'recovered_exact': True})

    if len(wire_hashes) != 1:
        raise ValueError('raw encode output changed between repeats')
    record['wire_sha256'] = wire_hashes.pop()
    record['media'] = media
    record['recovered_sha256'] = sha(recovered_faber)
    frames = record['frames']
    for operation, raw in (('encode', 'raw QTV1 written by the encoder under test'),
                           ('decode', 'the same quantized QTV1 file for both decoders')):
        section = record[operation] = {'input': raw,
                                       'faber': summarize(samples['faber'][operation], frames),
                                       'donor': summarize(samples['donor'][operation], frames)}
        donor_median = section['donor']['median_seconds']
        section['ratio_faber_over_donor_median'] = (round(section['faber']['median_seconds'] / donor_median, 4)
                                                    if donor_median > 0 else None)
    record['encode_runs'] = encode_runs
    record['decode_runs'] = decode_runs
    record['accepted_workload'] = True
    return record


def benchmark(args, out, runner, receipt):
    identities(args, receipt)
    native, native_record = build_native(args, out, runner)
    oracle, donor_record = build_donor(args, out, runner)
    receipt['identities']['builds'] = {'faber_native': native_record, 'donor_rustc': donor_record}
    receipt['identities']['native_program_sha256'] = sha(native)
    receipt['identities']['donor_oracle_sha256'] = sha(oracle)
    for windows in args.windows:
        receipt['workloads'].append(bench_workload(windows, args, native, oracle, out, runner))
    receipt['accepted'] = (len(receipt['workloads']) == len(args.windows)
                           and all(workload.get('accepted_workload') for workload in receipt['workloads']))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows', type=window_count, default=[1, 8], metavar='N,N',
                        help='window counts; each workload fills its windows exactly (default 1,8)')
    parser.add_argument('--warmups', type=int, default=1, help='unmeasured warmup runs (minimum 1)')
    parser.add_argument('--repeats', type=int, default=5, help='measured repetitions per implementation and operation (minimum 5)')
    parser.add_argument('--out', type=Path, default=HERE / 'out/bench')
    parser.add_argument('--faber', type=Path, default=ROOT / 'target/debug/faber')
    parser.add_argument('--key', default='qr-static-bench')
    parser.add_argument('--skip-build', action='store_true')
    parser.add_argument('--receipt', type=Path, help='also write the final receipt here, e.g. a committed baseline path')
    args = parser.parse_args(argv)
    if args.warmups < 1:
        parser.error('--warmups must be at least 1')
    if args.repeats < 5:
        parser.error('--repeats must be at least 5 measured repetitions')
    out = args.out.resolve()
    receipt = {'schema': 1, 'kind': 'qr-transport-bench', 'accepted': False,
               'host': platform.node(), 'platform': platform.platform(),
               'compiler_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
               'tracked_dirty': bool(subprocess.check_output(['git', 'diff', 'HEAD', '--name-only'], cwd=ROOT)),
               'profile': {'dimensions': video.PROFILE, 'parameters': video.PARAMETERS, 'fps': 24,
                           'frames_per_window': FRAMES_PER_WINDOW, 'capacity_bytes_per_window': WINDOW_CAPACITY,
                           'manifest_bytes': MANIFEST_BYTES},
               'method': {'warmups': args.warmups, 'repeats': args.repeats, 'windows': args.windows,
                          'execution': 'sequential: one child process at a time, no parallelism',
                          'measurement': 'wall clock around each whole native child process, including its native file I/O; '
                                         'serial application measurements, not isolated kernels, not proof of CPU affinity',
                          'builds': 'both implementations are built outside timed regions; build cost is recorded separately',
                          'media': 'existing q8 quantize + lossless FFV1 Matroska mux, then demux back to f32 QTV1; '
                                   'durations are observed conversion cost and are never compared; '
                                   'FFmpeg is not benchmarked inside the native comparison',
                          'decode_input': 'both decoders receive the same quantized QTV1 file',
                          'acceptance': 'complete raw encode parity and exact recovered bytes on every warmup and repeat; '
                                        'Faber/donor ratios are observations with no pass threshold'},
               'workloads': [], 'identities': {}}
    runner = video.Runner(out)
    start = time.monotonic()
    try:
        benchmark(args, out, runner, receipt)
    except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as error:
        receipt['failure'] = str(error)
        print('FAIL: ' + str(error), file=sys.stderr)
    finally:
        receipt['elapsed_seconds'] = time.monotonic() - start
        if runner is not None:
            receipt['child_timings'] = runner.timings
        text = json.dumps(receipt, indent=2) + '\n'
        out.mkdir(parents=True, exist_ok=True)
        (out / 'receipt.json').write_text(text)
        if args.receipt:
            target = args.receipt if args.receipt.is_absolute() else ROOT / args.receipt
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text)
    return 0 if receipt['accepted'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
