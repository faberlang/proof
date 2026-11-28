#!/usr/bin/env python3
"""Larger tiled profile probe: 200x167 dead-zone donor parity, library-only.

Builds the existing generic tiled codec at one test-only configuration beyond
the single supported production profile (200x167, QR v4, 64 frames, D3/P2,
noise 0.42, amplitude 0.22, threshold 6.0) in both implementations: the Faber
library through a new probe entry, and the frozen Rust donor through a new
oracle main. Both binaries share the CLI `encode|decode KEY INPUT OUTPUT` and
emit or consume one complete little-endian f32 sample stream with no envelope.

For each of two fixed keys the driver requires complete raw parity (every
emitted byte, no floating-point tolerance), cross-decodes each implementation's
stream with the other decoder back to the original block metadata and all 476
payload bytes, self-decodes both streams, and requires wrong-key refusal from
both decoders with no output written. The two-pixel dead-zone borders (730
pixels outside every complete tile) survive as dead-zone noise in the emitted
buffer, which the production 165x132 profile never exercises.

This is a library probe of existing tiled APIs only. It is not production
profile support: video.py's fixed-profile QTV1 parser, the QTV1 acceptance
surface, and all file limits are unchanged. It is also not full-frame
detector-threshold calibration: tile frames still match the QR size, and the
separately omitted full-frame padded detector profile needs its own work.
Durations are single-run observations with no performance threshold.
"""
import argparse
import datetime
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

# The probe configuration: one profile, two fixed keys, one full-capacity block.
PROFILE = {'width': 200, 'height': 167, 'qr_version': 4, 'nframes': 64,
           'data_shards': 3, 'parity_shards': 2, 'noise': 0.42, 'amplitude': 0.22,
           'threshold': 6.0}
KEYS = ('tiled-larger-alpha', 'tiled-larger-beta')
BLOCK = {'session_id': 1, 'index': 2, 'count': 4}
CAPACITY = 476
SAMPLES = 2_137_600
SAMPLE_BYTES = 8_550_400
PASS_MARKER = 'tiled_larger_pass'
# The owning package's shared native artifact; every serial build overwrites it.
FABER_ARTIFACT = HERE / 'target/release/qr-static'
# Shared byte-mode QR shard widths per version 1-6 (data bytes per tile shard).
SHARD_WIDTHS = (5, 12, 22, 32, 42, 56)


class ProbeFailure(RuntimeError):
    """A probe expectation failed; the receipt records it and is not accepted."""


class InfrastructureFailure(RuntimeError):
    """A child could not start, timed out, or died from a signal."""

    def __init__(self, stage, detail):
        self.stage = stage
        self.category = 'infrastructure_error'
        super().__init__('%s: %s' % (stage, detail))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def expected_payload():
    """The deterministic full-capacity block both implementations must carry."""
    return bytes((index * 149 + 37) % 256 for index in range(CAPACITY))


def layout():
    """Tile and dead-zone arithmetic shared by both tiled implementations."""
    side = 17 + 4 * PROFILE['qr_version']
    tiles_x = PROFILE['width'] // side
    tiles_y = PROFILE['height'] // side
    tiles = tiles_x * tiles_y
    group = PROFILE['data_shards'] + PROFILE['parity_shards']
    groups = tiles // group
    shard = SHARD_WIDTHS[PROFILE['qr_version'] - 1]
    return {
        'tile_side': side,
        'tiles_x': tiles_x, 'tiles_y': tiles_y, 'tiles': tiles,
        'group_size': group, 'groups': groups,
        'shard_data_bytes': shard,
        'capacity_bytes': (groups - 1) * PROFILE['data_shards'] * shard - 4,
        'dead_zone_border_pixels': PROFILE['width'] * PROFILE['height'] - tiles * side * side,
        'samples_per_stream': PROFILE['width'] * PROFILE['height'] * PROFILE['nframes'],
        'sample_bytes_per_stream': SAMPLE_BYTES,
    }


def check_layout():
    observed = layout()
    expected = {'tile_side': 33, 'tiles_x': 6, 'tiles_y': 5, 'tiles': 30,
                'group_size': 5, 'groups': 6, 'shard_data_bytes': 32,
                'capacity_bytes': CAPACITY, 'dead_zone_border_pixels': 730,
                'samples_per_stream': SAMPLES, 'sample_bytes_per_stream': SAMPLE_BYTES}
    if observed != expected:
        raise ProbeFailure('layout arithmetic %r does not match the probe constants %r'
                           % (observed, expected))
    return observed


def sources():
    paths = sorted((HERE / 'src').glob('*.fab'))
    paths += sorted((HERE / 'reference').rglob('*.rs'))
    paths += [HERE / 'tiled_larger.py', HERE / 'tiled_larger_test.py']
    return {str(path.relative_to(HERE)): sha(path) for path in paths}


def tool_output(argv):
    try:
        done = subprocess.run([str(value) for value in argv], cwd=ROOT,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
        return done.stdout.decode(errors='replace').strip() if done.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def execute(name, argv, out, cwd=ROOT, timeout=300):
    """Run one child to completion and record identity, duration, and output."""
    argv = [str(value) for value in argv]
    log = Path(out) / ('%s.log' % name)
    started = time.monotonic()
    try:
        done = subprocess.run(argv, cwd=cwd, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, timeout=timeout)
    except subprocess.TimeoutExpired as error:
        raise InfrastructureFailure(name, 'timeout after %ss' % timeout) from error
    except OSError as error:
        raise InfrastructureFailure(name, str(error)) from error
    record = {'stage': name, 'argv': argv, 'returncode': done.returncode,
              'seconds': round(time.monotonic() - started, 6)}
    log.write_bytes(done.stdout)
    record['log'] = log.name
    record['stdout_tail'] = done.stdout.decode(errors='replace')[-500:]
    return record


def require_success(record, marker=True):
    if record['returncode'] != 0:
        raise ProbeFailure('%s exited %s: %s' % (record['stage'], record['returncode'],
                                                 record['stdout_tail']))
    if marker and PASS_MARKER not in record['stdout_tail']:
        raise ProbeFailure('%s completed without the %s marker' % (record['stage'], PASS_MARKER))
    return record


def require_refusal(record, forbidden_output):
    """A wrong-key decode must refuse without writing its destination.

    A clean nonzero exit is the expected refusal. Success, a signal death, or
    an infrastructure failure cannot be counted as one.
    """
    if record['returncode'] == 0:
        raise ProbeFailure('%s decoded with the wrong key instead of refusing' % record['stage'])
    if record['returncode'] < 0:
        raise InfrastructureFailure(record['stage'], 'wrong-key child died from signal %s'
                                    % -record['returncode'])
    output = Path(forbidden_output)
    if output.exists():
        raise ProbeFailure('%s wrote %s despite refusing' % (record['stage'], output.name))
    record['refused'] = True
    return record


def build(faber, out, records):
    """Build both probe binaries; the Faber artifact is copied before reuse."""
    faber_command = [faber, 'build', HERE / 'src/tiled_larger_probe.fab',
                     '--target', 'rust', '--release']
    faber_build = require_success(execute('build-faber', faber_command, out, timeout=600),
                                  marker=False)
    artifact = Path(FABER_ARTIFACT)
    if not artifact.is_file():
        raise ProbeFailure('faber build produced no %s' % artifact)
    faber_binary = Path(out) / 'tiled-larger-probe'
    shutil.copy2(artifact, faber_binary)
    records['faber'] = {'command': faber_build['argv'], 'build_seconds': faber_build['seconds'],
                        'binary': str(faber_binary), 'binary_sha256': sha(faber_binary),
                        'binary_bytes': faber_binary.stat().st_size}
    donor_binary = Path(out) / 'tiled-larger-donor'
    donor_command = ['rustc', '--edition=2024', '-O', HERE / 'reference/tiled_larger_main.rs',
                     '-o', donor_binary]
    donor_build = require_success(execute('build-donor', donor_command, out, timeout=600),
                                  marker=False)
    records['donor'] = {'command': donor_build['argv'], 'build_seconds': donor_build['seconds'],
                        'binary': str(donor_binary), 'binary_sha256': sha(donor_binary),
                        'binary_bytes': donor_binary.stat().st_size}
    return faber_binary, donor_binary


def encode_stream(binary, key, output, out, stage):
    record = require_success(execute(stage, [binary, 'encode', key, output, output], out))
    output = Path(output)
    if not output.is_file():
        raise ProbeFailure('%s wrote no output' % stage)
    if output.stat().st_size != SAMPLE_BYTES:
        raise ProbeFailure('%s wrote %d bytes instead of %d'
                           % (stage, output.stat().st_size, SAMPLE_BYTES))
    record['output_bytes'] = SAMPLE_BYTES
    record['output_sha256'] = sha(output)
    return record


def decode_stream(binary, key, raw, output, out, stage):
    record = require_success(execute(stage, [binary, 'decode', key, raw, output], out))
    output = Path(output)
    if not output.is_file():
        raise ProbeFailure('%s wrote no output' % stage)
    recovered = output.read_bytes()
    if recovered != expected_payload():
        raise ProbeFailure('%s did not recover the exact 476-byte block payload' % stage)
    record['payload_bytes'] = len(recovered)
    record['payload_sha256'] = sha(output)
    record['recovered_metadata'] = dict(BLOCK)
    return record


def refuse_stream(binary, wrong_key, raw, output, out, stage):
    return require_refusal(execute(stage, [binary, 'decode', wrong_key, raw, output], out),
                           output)


def probe_case(key, faber_binary, donor_binary, out, records):
    stem = key.rsplit('-', 1)[-1]
    faber_raw = Path(out) / ('faber-%s.raw' % stem)
    donor_raw = Path(out) / ('donor-%s.raw' % stem)
    case = {'key': key, 'block': dict(BLOCK), 'expected_capacity_bytes': CAPACITY,
            'encode': {}, 'decode': {}, 'wrong_key_refusals': {}}
    case['encode']['faber'] = encode_stream(faber_binary, key, faber_raw, out,
                                            'encode-faber-%s' % stem)
    case['encode']['donor'] = encode_stream(donor_binary, key, donor_raw, out,
                                            'encode-donor-%s' % stem)
    if not faber_raw.read_bytes() == donor_raw.read_bytes():
        raise ProbeFailure('%s: complete raw parity failed; the full buffers differ' % key)
    case['complete_raw_parity'] = True
    case['comparison'] = 'every little-endian f32 byte, including the 730 dead-zone border '\
                         'pixels; exact, no floating-point tolerance'
    case['decode']['faber_of_donor'] = decode_stream(
        faber_binary, key, donor_raw,
        Path(out) / ('faber-recovered-from-donor-%s.bin' % stem),
        out, 'decode-faber-of-donor-%s' % stem)
    case['decode']['donor_of_faber'] = decode_stream(
        donor_binary, key, faber_raw,
        Path(out) / ('donor-recovered-from-faber-%s.bin' % stem),
        out, 'decode-donor-of-faber-%s' % stem)
    case['decode']['faber_self'] = decode_stream(
        faber_binary, key, faber_raw, Path(out) / ('faber-recovered-self-%s.bin' % stem),
        out, 'decode-faber-self-%s' % stem)
    case['decode']['donor_self'] = decode_stream(
        donor_binary, key, donor_raw, Path(out) / ('donor-recovered-self-%s.bin' % stem),
        out, 'decode-donor-self-%s' % stem)
    case['wrong_key_refusals']['faber'] = refuse_stream(
        faber_binary, 'wrong-' + key, donor_raw,
        Path(out) / ('faber-unexpected-%s.bin' % stem), out, 'refuse-faber-%s' % stem)
    case['wrong_key_refusals']['donor'] = refuse_stream(
        donor_binary, 'wrong-' + key, faber_raw,
        Path(out) / ('donor-unexpected-%s.bin' % stem), out, 'refuse-donor-%s' % stem)
    records.append(case)


def run_probe(faber, out, receipt):
    observed_layout = check_layout()
    if len(expected_payload()) != CAPACITY:
        raise ProbeFailure('deterministic payload is not full capacity')
    receipt['builds'] = {}
    faber_binary, donor_binary = build(faber, out, receipt['builds'])
    receipt['cases'] = []
    for key in KEYS:
        probe_case(key, faber_binary, donor_binary, out, receipt['cases'])
    receipt['layout'] = observed_layout
    receipt['payload_formula'] = '(index * 149 + 37) % 256 for index in 0..476'
    receipt['payload_sha256'] = hashlib.sha256(expected_payload()).hexdigest()
    receipt['accepted'] = (len(receipt['cases']) == len(KEYS)
                           and all(case['complete_raw_parity']
                                   and case['wrong_key_refusals']['faber']['refused']
                                   and case['wrong_key_refusals']['donor']['refused']
                                   for case in receipt['cases']))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE / 'out/tiled-larger')
    parser.add_argument('--faber', type=Path, default=ROOT / 'target/debug/faber')
    parser.add_argument('--receipt', type=Path,
                        help='also write the receipt here, for example '
                             'results/tiled-larger-2026-10-31.json')
    args = parser.parse_args(argv)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    faber = args.faber.resolve()
    receipt = {
        'schema': 1, 'kind': 'qr-static-tiled-larger-probe', 'accepted': False,
        'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'host': platform.node(), 'platform': platform.platform(), 'machine': platform.machine(),
        'compiler_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                                   text=True).strip(),
        'tracked_dirty': bool(subprocess.check_output(['git', 'diff', 'HEAD', '--name-only'],
                                                      cwd=ROOT)),
        'scope': 'library probe of the existing tiled APIs at one larger test-only '
                 'configuration; not production profile support and not full-frame '
                 'detector-threshold calibration',
        'method': {
            'configuration': dict(PROFILE),
            'keys': list(KEYS),
            'block': dict(BLOCK),
            'stream_envelope': 'raw little-endian f32 samples only; %d bytes per stream'
                               % SAMPLE_BYTES,
            'parity': 'complete byte-for-byte comparison of both emitted buffers, including '
                      'dead-zone border noise; exact, no floating-point tolerance',
            'recovery': 'each decoder decodes the other implementation\'s complete stream '
                        'and its own, back to the block metadata and all %d payload '
                        'bytes' % CAPACITY,
            'wrong_key': 'both decoders must refuse a wrong key with a nonzero exit and no '
                         'output written; success, signals, and timeouts are failures',
            'limitations': ['single configuration and two fixed keys; a pass proves only this '
                            'profile',
                            'durations are single-run observations with no performance threshold',
                            'video.py\'s fixed-profile QTV1 parser, QTV1 acceptance, and file '
                            'limits are unchanged by this probe',
                            'tile frames still match the QR size; this probe does not calibrate '
                            'the separately omitted full-frame padded detector profile'],
        },
        'identities': {
            'faber_compiler_path': str(faber), 'faber_compiler_sha256': None,
            'faber_version': tool_output([faber, '--version']),
            'rustc_version': tool_output(['rustc', '--version']),
            'sources_sha256': sources(),
        },
    }
    started = time.monotonic()
    try:
        if not faber.is_file():
            raise ProbeFailure('faber compiler not found at %s; run cargo build -p faber' % faber)
        receipt['identities']['faber_compiler_sha256'] = sha(faber)
        run_probe(faber, out, receipt)
    except (ProbeFailure, InfrastructureFailure, OSError, ValueError) as error:
        receipt['failure'] = str(error)
        if hasattr(error, 'stage'):
            receipt['failure_stage'] = error.stage
            receipt['failure_category'] = getattr(error, 'category', None)
        print('FAIL: ' + str(error), file=sys.stderr)
    finally:
        receipt['elapsed_seconds'] = round(time.monotonic() - started, 6)
        text = json.dumps(receipt, indent=2) + '\n'
        (out / 'receipt.json').write_text(text)
        if args.receipt:
            target = args.receipt if args.receipt.is_absolute() else ROOT / args.receipt
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text)
    return 0 if receipt['accepted'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
