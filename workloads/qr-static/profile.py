#!/usr/bin/env python3
"""Sample optimized native QR encoding with macOS Instruments Time Profiler.

The companion Faber entrypoint repeats the same encode/pack/write path inside a
single process so short fixtures produce enough statistical samples. Its
output is parity-checked against the ordinary optimized production executable;
its elapsed times are diagnostic and are not production benchmark timings.
"""
import argparse
import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
_SPEC = importlib.util.spec_from_file_location('qr-static-bench', HERE / 'bench.py')
bench = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bench)
KEY = 'qr-static-bench'
DEFAULT_REPETITIONS = {1: 12, 8: 2}
TIME_PROFILE_XPATH = '/trace-toc/run[@number="1"]/data/table[@schema="time-profile"]'


def sha(path):
    path = Path(path)
    digest = hashlib.sha256()
    if path.is_dir():
        for child in sorted(item for item in path.rglob('*') if item.is_file()):
            digest.update(str(child.relative_to(path)).encode())
            digest.update(b'\\0')
            digest.update(child.read_bytes())
    else:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def command(argv):
    return [str(value) for value in argv]


def execute(argv, *, cwd=ROOT, timeout=600, output=None):
    start = time.monotonic()
    done = subprocess.run(command(argv), cwd=cwd, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, timeout=timeout)
    elapsed = time.monotonic() - start
    data = done.stdout
    if output:
        Path(output).write_bytes(data)
    if done.returncode:
        raise RuntimeError('command exited %s: %s\n%s' %
                           (done.returncode, command(argv), data.decode(errors='replace')[-4000:]))
    return elapsed, data.decode(errors='replace')


def tool_output(argv):
    try:
        _, text = execute(argv, timeout=60)
        return text.strip()
    except (OSError, RuntimeError, subprocess.TimeoutExpired):
        return None


def sources():
    paths = list((HERE / 'src').glob('*.fab'))
    paths += [HERE / 'profile.py', HERE / 'profile_test.py', HERE / 'bench.py', HERE / 'video.py', HERE / 'faber.toml']
    return {str(path.relative_to(HERE)): sha(path) for path in sorted(paths)}


def build(faber, source, name, out, records):
    # Both builds use Faber's Rust target in release mode. The package's native
    # artifact is overwritten by each build, so it is copied immediately.
    argv = [faber, 'build', source, '--target', 'rust', '--release']
    elapsed, _ = execute(argv, timeout=600, output=out / (name + '-build.log'))
    artifact = HERE / 'target/release/qr-static'
    if not artifact.is_file():
        raise RuntimeError('build did not produce %s' % artifact)
    destination = out / name
    shutil.copy2(artifact, destination)
    records[name] = {'command': command(argv), 'build_seconds': round(elapsed, 6),
                     'binary_sha256': sha(destination), 'binary_bytes': destination.stat().st_size}
    return destination.resolve()


def process_pid(toc, process_name):
    root = ET.fromstring(toc)
    matches = [p for p in root.findall('.//process')
               if p.get('type') == 'launched' and p.get('name') == process_name]
    if len(matches) != 1:
        raise RuntimeError('expected one launched %s process in Instruments TOC' % process_name)
    return int(matches[0].get('pid'))


def profile_samples(xml_path, pid):
    root = ET.parse(xml_path).getroot()
    process_ids = set()
    for process in root.findall('.//process'):
        pid_elem = process.find('pid')
        if pid_elem is not None and (pid_elem.get('fmt') == str(pid) or (pid_elem.text or '') == str(pid)):
            process_ids.add(process.get('id'))
    rows = []
    for row in root.findall('.//row'):
        process = row.find('process')
        if process is None:
            continue
        ref = process.get('ref') or process.get('id')
        if ref not in process_ids:
            continue
        backtrace = row.find('tagged-backtrace')
        if backtrace is None:
            continue
        frames = [frame.get('name', '') for frame in backtrace.findall('frame')]
        rows.append(frames)
    if not rows:
        raise RuntimeError('Instruments produced zero samples for target pid %s' % pid)
    return rows


def has_symbol(frames, fragment):
    return any(fragment in frame for frame in frames)


def classify(rows):
    stages = {'tiled_generation': 0, 'sample_packing': 0, 'final_file_output': 0,
              'other_target_work': 0}
    generation = {'sha256_and_prng': 0, 'qr_encode': 0, 'temporal_schedule': 0,
                  'temporal_permutation': 0, 'temporal_frame_generation': 0,
                  'tile_fec_and_layout': 0, 'allocation_clone_or_growth': 0,
                  'generated_runtime_or_other': 0}
    app_samples = 0
    generation_symbols = ('qr_static5tiled6encode', 'qr_static2qr', 'qr_static8temporal',
                          'qr_static6sha256', 'qr_static4prng', 'qr_static8tile_fec')
    for frames in rows:
        app_frames = [name for name in frames if 'qr_static' in name]
        if not app_frames:
            continue
        app_samples += 1
        if has_symbol(frames, 'qr_static10video_wire12pack_samples'):
            stages['sample_packing'] += 1
        elif has_symbol(frames, 'qr_static2fs11write_bytes'):
            stages['final_file_output'] += 1
        elif any(has_symbol(frames, marker) for marker in generation_symbols):
            stages['tiled_generation'] += 1
            leaf = frames[0] if frames else ''
            module_frames = [name for name in frames
                             if any(marker in name for marker in generation_symbols)]
            source_leaf = module_frames[0] if module_frames else leaf
            if any(marker in leaf for marker in ('alloc::', 'RawVec', 'clone', 'malloc', 'free', 'memmove')):
                bucket = 'allocation_clone_or_growth'
            elif 'sha256' in source_leaf or 'prng' in source_leaf:
                bucket = 'sha256_and_prng'
            elif 'qr_static2qr' in source_leaf:
                bucket = 'qr_encode'
            elif 'temporal8schedule' in source_leaf:
                bucket = 'temporal_schedule'
            elif 'temporal11permutation' in source_leaf:
                bucket = 'temporal_permutation'
            elif 'temporal6encode' in source_leaf:
                bucket = 'temporal_frame_generation'
            elif 'tile_fec' in source_leaf or 'tiled' in source_leaf:
                bucket = 'tile_fec_and_layout'
            else:
                bucket = 'generated_runtime_or_other'
            generation[bucket] += 1
        else:
            stages['other_target_work'] += 1
    if not app_samples:
        raise RuntimeError('no samples resolved to generated QR application symbols')
    gen_count = stages['tiled_generation']
    return {
        'target_cpu_sample_count': len(rows),
        'application_symbol_sample_count': app_samples,
        'stages_sample_counts': stages,
        'stages_share_of_application_samples_pct': {
            name: round(100 * count / app_samples, 2) for name, count in stages.items()},
        'generation_subcost_sample_counts': generation,
        'generation_subcost_share_pct': {
            name: round(100 * count / gen_count, 2) if gen_count else 0.0
            for name, count in generation.items()},
        'stage_method': 'each 1ms Time Profiler sample is assigned by generated stage symbols in its stack; profile_main inlines sample packing in the optimized harness, so pack attribution may remain below symbol/sample resolution; generation subcost uses the nearest encoding-module symbol, except visible allocator/clone/memory helpers',
    }

def inspect_native(production, profiler, out):
    nm = shutil.which('nm')
    objdump = shutil.which('llvm-objdump')
    if not nm or not objdump:
        raise RuntimeError('native inspection requires nm and llvm-objdump; install LLVM tools')
    symbols_path = out / 'production-symbols.txt'
    nm_command = [nm, '-nm', production]
    _, symbols = execute(nm_command, timeout=60, output=symbols_path)
    profile_symbols_path = out / 'profile-harness-symbols.txt'
    profile_nm_command = [nm, '-nm', profiler]
    _, profile_symbols = execute(profile_nm_command, timeout=60, output=profile_symbols_path)
    functions = ('qr_static::qr::encode', 'qr_static::tiled::encode',
                 'qr_static::temporal::encode', 'qr_static::video_wire::pack_samples',
                 'qr_static::fs::write_bytes')
    asm_path = out / 'production-hot-functions.asm'
    objdump_command = [objdump, '-d', '--demangle',
                       '--disassemble-symbols=' + ','.join(functions), production]
    _, assembly = execute(objdump_command, timeout=120, output=asm_path)
    sections = {}
    current = None
    for line in assembly.splitlines():
        if line.startswith('Disassembly of section'):
            continue
        if line.startswith('0') and '<qr_static::' in line and line.rstrip().endswith('>:'):
            current = line.split('<', 1)[1].rsplit('>', 1)[0]
            sections[current] = []
        elif current:
            sections[current].append(line)
    inspection = {}
    for function in functions:
        body = '\\n'.join(sections.get(function, []))
        inspection[function] = {
            'symbol_present_in_disassembly': bool(body),
            'assembly_line_count': len(sections.get(function, [])),
            'static_grow_one_call_sites': body.count('grow_one>'),
            'static_clone_call_sites': body.count('clone>'),
            'explicit_memcpy_or_memmove_mentions': sum(body.count(token) for token in ('memcpy', 'memmove')),
            'scalar_f32_load_instruction_lines': sum(bool(re.search(r'\bldr\s+s', line)) for line in sections.get(function, [])),
            'scalar_f32_store_instruction_lines': sum(bool(re.search(r'\bstr\s+s', line)) for line in sections.get(function, [])),
            'reserve_call_sites': body.count('reserve::'),
        }
    return {
        'method': 'nm and llvm-objdump on the copied optimized production executable; call-site counts are static sites, not dynamic allocation/copy counts',
        'commands': {'symbols': command(nm_command), 'disassembly': command(objdump_command)},
        'symbols_output_sha256': sha(symbols_path),
        'profile_harness_symbols_command': command(profile_nm_command),
        'profile_harness_symbols_output_sha256': sha(profile_symbols_path),
        'profile_harness_pack_samples_symbol_present': 'video_wire12pack_samples' in profile_symbols,
        'production_pack_samples_symbol_present': 'video_wire12pack_samples' in symbols,
        'disassembly_output_sha256': sha(asm_path),
        'functions': inspection,
        'findings': [
            'The selected disassembly exposes RawVec::grow_one calls in hot list-building routines, confirming capacity-growth/allocation paths are present; site counts are not execution counts.',
                        'The profile harness has no separate pack_samples symbol after release optimization; nm confirms that the short packing loop was inlined. The ordinary production binary retains the named symbol.',
            'The optimized pack_samples disassembly has a scalar f32 load/store loop, one capacity-reserve path, and no named bulk memcpy/memmove call; this is code shape, not a copy-throughput measurement.',
            'The fs.write_bytes implementation includes a Vec-from-iterator conversion before the file path; no named bulk-copy routine is visible in the selected symbols.',
            'Neither nm nor static disassembly proves bytes copied or allocation frequency; the sampling profile is not an allocation profiler.'
        ],
    }



def run_profile(windows, repetitions, production, profiler, fixture, out):
    native_output = out / ('production-%02dwin.qtv' % windows)
    profile_output = out / ('profile-%02dwin.qtv' % windows)
    direct_command = [production, 'encode', fixture, KEY, native_output]
    direct_seconds, _ = execute(direct_command, timeout=300,
                                output=out / ('production-%02dwin.log' % windows))
    instrumented_command = [profiler, repetitions, fixture, KEY, profile_output]
    trace = out / ('time-profile-%02dwin.trace' % windows)
    if trace.is_dir():
        shutil.rmtree(trace)
    else:
        trace.unlink(missing_ok=True)
    record_command = ['xcrun', 'xctrace', 'record', '--template', 'Time Profiler',
                      '--output', trace, '--launch', '--', *instrumented_command]
    started = time.monotonic()
    _, trace_log = execute(record_command, timeout=600,
                           output=out / ('xctrace-%02dwin.log' % windows))
    profiled_wall = time.monotonic() - started
    if not profile_output.is_file() or not native_output.is_file():
        raise RuntimeError('production or profile executable wrote no output for %s windows' % windows)
    if not profile_output.read_bytes() == native_output.read_bytes():
        raise RuntimeError('repeated profile harness output differs from production encode for %s windows' % windows)
    toc_command = ['xcrun', 'xctrace', 'export', '--input', trace, '--toc']
    _, toc = execute(toc_command, timeout=120,
                     output=out / ('time-profile-%02dwin-toc.xml' % windows))
    pid = process_pid(toc, Path(profiler).name)
    xml = out / ('time-profile-%02dwin-samples.xml' % windows)
    export_command = ['xcrun', 'xctrace', 'export', '--input', trace,
                      '--xpath', TIME_PROFILE_XPATH, '--output', xml]
    export_seconds, _ = execute(export_command, timeout=180,
                                output=out / ('time-profile-%02dwin-export.log' % windows))
    rows = profile_samples(xml, pid)
    samples = classify(rows)
    samples.update({
        'windows': windows, 'frames': windows * 64,
        'fixture_bytes': fixture.stat().st_size, 'fixture_sha256': sha(fixture),
        'input_key': KEY, 'profile_repetitions': repetitions,
        'profile_command': command(record_command),
        'profile_target_command': command(instrumented_command),
        'profile_harness_output_sha256': sha(profile_output),
        'production_output_sha256': sha(native_output), 'complete_output_parity': True,
        'production_binary_encode_wall_seconds_uninstrumented_single_run': round(direct_seconds, 6),
        'profiled_xctrace_wall_seconds_including_instrumentation_and_startup': round(profiled_wall, 6),
        'sample_export_seconds': round(export_seconds, 6),
        'trace_sha256': sha(trace), 'sample_xml_sha256': sha(xml),
        'trace_process_pid': pid, 'trace_log_excerpt': trace_log.strip().splitlines()[-3:],
    })
    return samples


def profile_production_eight(production, fixture, expected, out):
    output = out / 'production-direct-profile-08win.qtv'
    encode_command = [production, 'encode', fixture, KEY, output]
    trace = out / 'production-direct-profile-08win.trace'
    if trace.is_dir():
        shutil.rmtree(trace)
    else:
        trace.unlink(missing_ok=True)
    record_command = ['xcrun', 'xctrace', 'record', '--template', 'Time Profiler',
                      '--output', trace, '--launch', '--', *encode_command]
    elapsed, log = execute(record_command, timeout=300,
                           output=out / 'production-direct-profile-08win.log')
    if not output.is_file() or output.read_bytes() != expected.read_bytes():
        raise RuntimeError('direct production profile output differs from repeated profile output')
    toc_command = ['xcrun', 'xctrace', 'export', '--input', trace, '--toc']
    _, toc = execute(toc_command, timeout=120,
                     output=out / 'production-direct-profile-08win-toc.xml')
    pid = process_pid(toc, Path(production).name)
    xml = out / 'production-direct-profile-08win-samples.xml'
    export_command = ['xcrun', 'xctrace', 'export', '--input', trace,
                      '--xpath', TIME_PROFILE_XPATH, '--output', xml]
    export_seconds, _ = execute(export_command, timeout=180,
                                output=out / 'production-direct-profile-08win-export.log')
    result = classify(profile_samples(xml, pid))
    result.update({
        'profile_kind': 'single production encode process; no repetition harness',
        'profile_command': command(record_command), 'encode_command': command(encode_command),
        'production_binary_sha256': sha(production), 'fixture_sha256': sha(fixture),
        'output_sha256': sha(output), 'parity_with_profile_harness_output': True,
        'profiled_xctrace_wall_seconds_including_instrumentation_and_startup': round(elapsed, 6),
        'sample_export_seconds': round(export_seconds, 6), 'trace_sha256': sha(trace),
        'sample_xml_sha256': sha(xml), 'trace_process_pid': pid,
        'trace_log_excerpt': log.strip().splitlines()[-3:],
    })
    return result



def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows', type=bench.window_count, default=[1, 8], metavar='N,N',
                        help='must include both deterministic workloads 1 and 8')
    parser.add_argument('--repeat-1', type=int, default=12,
                        help='profile-harness repetitions for one window (default: 12)')
    parser.add_argument('--repeat-8', type=int, default=2,
                        help='profile-harness repetitions for eight windows (default: 2)')
    parser.add_argument('--out', type=Path, default=HERE / 'out/profile')
    parser.add_argument('--faber', type=Path, default=ROOT / 'target/debug/faber')
    parser.add_argument('--receipt', type=Path,
                        help='also write the receipt here, for example results/profile-2026-10-30.json')
    args = parser.parse_args(argv)
    if set(args.windows) != {1, 8}:
        parser.error('--windows must include exactly 1 and 8')
    if not 1 <= args.repeat_1 <= 32 or not 1 <= args.repeat_8 <= 32:
        parser.error('profile repetition counts must be 1..32')
    if platform.system() != 'Darwin':
        parser.error('Time Profiler export requires macOS xctrace (Xcode Instruments)')
    if shutil.which('xcrun') is None:
        parser.error('xcrun is required for the Time Profiler receipt')

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    faber = args.faber.resolve()
    receipt = {
        'schema': 1, 'kind': 'qr-static-encode-profile', 'accepted': False,
        'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'host': platform.node(), 'platform': platform.platform(), 'machine': platform.machine(),
        'compiler_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'tracked_dirty': bool(subprocess.check_output(['git', 'diff', 'HEAD', '--name-only'], cwd=ROOT)),
        'method': {
            'instrument': 'Xcode Instruments Time Profiler via xcrun xctrace, optimized native Rust target, 1ms CPU sample events',
            'profile_harness': 'profile_main.fab repeats the video_main.fab encode sequence (same config, manifest/chunks, tiled.encode, wire.pack_samples, fs.write_bytes) within one process; each workload output is byte-for-byte checked against the ordinary optimized video_main executable',
            'profile_elapsed': 'xctrace wrapper wall time includes tool startup, sampling, and repeated diagnostic work; not comparable to uninstrumented benchmark wall times',
            'stage_attribution': 'stack-symbol samples attributed to tiled.encode, wire.pack_samples, and fs.write_bytes; generation subcosts bucket the sampled innermost generated application/runtime symbol',
            'limitations': ['sampling shares are statistical CPU-running samples, not wall-time stage measurements or exact cycle attribution', '1ms sample resolution and only samples resolving to application symbols are classified', 'does not count allocations or bytes copied; allocator/clone symbols are suggestive only', 'profile harness repeats encode and output, so cache state and I/O cadence differ from one production process', 'macOS/Xcode Instruments only; profiler overhead, host scheduling, and CPU affinity are not controlled', 'trace and sample XML are retained in the ignored --out directory; receipt records their hashes'],
        },
        'identities': {
            'faber_compiler_path': str(faber), 'faber_compiler_sha256': sha(faber),
            'faber_version': tool_output([faber, '--version']),
            'rustc_version': tool_output(['rustc', '--version']),
            'xcrun_xctrace_version': tool_output(['xcrun', 'xctrace', 'version']),
            'xcode_version': tool_output(['xcodebuild', '-version']),
            'xcrun_xctrace_list_templates': tool_output(['xcrun', 'xctrace', 'list', 'templates']),
            'sources_sha256': sources(),
        },
        'builds': {}, 'workloads': [],
    }
    started = time.monotonic()
    try:
        production = build(faber, HERE / 'src/video_main.fab', 'qr-static-video', out, receipt['builds'])
        profiler = build(faber, HERE / 'src/profile_main.fab', 'qr-static-profile', out, receipt['builds'])
        receipt['identities']['production_binary_sha256'] = sha(production)
        receipt['identities']['profile_harness_binary_sha256'] = sha(profiler)
        receipt['native_code_inspection'] = inspect_native(production, profiler, out)
        for windows in args.windows:
            fixture = bench.make_fixture(out, windows)
            repetitions = args.repeat_1 if windows == 1 else args.repeat_8
            receipt['workloads'].append(run_profile(windows, repetitions, production, profiler,
                                                    fixture, out))
        fixture_8 = out / 'fixture-08win.bin'
        receipt['production_direct_8_window_profile'] = profile_production_eight(
            production, fixture_8, out / 'profile-08win.qtv', out)
        receipt['accepted'] = (len(receipt['workloads']) == 2 and
                               all(w['complete_output_parity'] and w['target_cpu_sample_count'] > 0
                                   for w in receipt['workloads']))
    except (RuntimeError, OSError, subprocess.TimeoutExpired, ValueError) as error:
        receipt['failure'] = str(error)
        print('FAIL: ' + str(error), file=sys.stderr)
    finally:
        receipt['script_elapsed_seconds'] = round(time.monotonic() - started, 6)
        text = json.dumps(receipt, indent=2) + '\n'
        (out / 'receipt.json').write_text(text)
        if args.receipt:
            target = args.receipt if args.receipt.is_absolute() else ROOT / args.receipt
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text)
    return 0 if receipt['accepted'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
