#!/usr/bin/env python3
"""Exploratory CPU-device parallel timing; every complete result is checked."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time
import tomllib

from benchmark import (COLLECTION_LIMIT_SECONDS, _baseline_configuration,
                       _collection_child_limits, digest, initial, oracle,
                       parse_output, parse_peak_rss, power_assessment, run,
                       run_process_group, snapshot, summarize)
from git_identity import integration_identity


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / 'target/heat2d'
CONFIGURATIONS = ((1, 1), (2, 1), (4, 1), (8, 1), (4, 2), (4, 4))
ENGINES = ('faber', 'numba')
PARALLEL_METADATA_PREFIX = 'PARALLEL_METADATA '


def parse_parallel_metadata(stderr, expected_threads):
    """Require the worker's runtime-reported thread count and Numba layer."""
    rows = [line[len(PARALLEL_METADATA_PREFIX):] for line in stderr.splitlines()
            if line.startswith(PARALLEL_METADATA_PREFIX)]
    if len(rows) != 1:
        raise ValueError('expected exactly one Numba parallel metadata record')
    try:
        metadata = json.loads(rows[0])
    except json.JSONDecodeError as error:
        raise ValueError('Numba parallel metadata is invalid JSON') from error
    if not isinstance(metadata, dict):
        raise ValueError('Numba parallel metadata must be an object')
    if (type(metadata.get('actual_threads')) is not int
            or metadata['actual_threads'] != expected_threads):
        raise ValueError('Numba runtime thread count differs from requested budget')
    if not isinstance(metadata.get('threading_layer'), str) or not metadata['threading_layer']:
        raise ValueError('Numba runtime did not report its threading layer')
    if not isinstance(metadata.get('numba_version'), str) or not metadata['numba_version']:
        raise ValueError('Numba runtime did not report its version')
    if metadata.get('parallel') is not True or metadata.get('fastmath') is not False:
        raise ValueError('Numba worker mode differs from parallel, fastmath-disabled contract')
    return metadata


def configurations(threads=None, partitions=None):
    """Return the bounded sweep, or one explicitly selected allowed pair."""
    if (threads is None) != (partitions is None):
        raise ValueError('--threads and --partitions must be provided together')
    if threads is None:
        return list(CONFIGURATIONS)
    selected = (threads, partitions)
    if selected not in CONFIGURATIONS:
        allowed = ', '.join(f'{t}:{p}' for t, p in CONFIGURATIONS)
        raise ValueError(f'unsupported CPU resource budget {threads}:{partitions}; allowed pairs: {allowed}')
    return [selected]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, choices=(1, 2, 4, 8))
    parser.add_argument('--partitions', type=int, choices=(1, 2, 4))
    parser.add_argument('--qos', choices=('utility', 'default'), default='utility')
    parser.add_argument('--size', choices=('smoke', 'medium', 'large'), default='smoke')
    parser.add_argument('--processes', type=int, default=2)
    parser.add_argument('--samples', type=int, default=2)
    args = parser.parse_args(argv)
    if not 2 <= args.processes <= 5:
        parser.error('processes must be 2..5')
    if not 2 <= args.samples <= 10:
        parser.error('samples must be 2..10')
    try:
        configurations(args.threads, args.partitions)
    except ValueError as error:
        parser.error(str(error))
    return args


def _required_release_compiler(root=ROOT):
    """Never silently replace the release compiler with target/debug/faber."""
    return Path(root) / 'target/release/faber'


def _parallel_metadata_from_stderr(engine, stderr, threads):
    if engine == 'numba':
        return parse_parallel_metadata(stderr, threads)
    return {'route': 'faber run --device cpu',
            'execution_engine': 'interpreted device MIR through the CPU lane engine',
            'worker_count_evidence': 'explicit --threads request; diagnostic stats are not enabled in timed runs',
            'requested_threads': threads}


def _run_environment(engine, threads, qos, xdg_cache):
    env = {**os.environ, 'XDG_CACHE_HOME': str(xdg_cache)}
    if engine == 'numba':
        env['NUMBA_NUM_THREADS'] = str(threads)
        env['PARALLEL_QOS'] = qos
    return env


def _text(value):
    if isinstance(value, bytes):
        return value.decode(errors='replace')
    return value or ''


def _write_failure(receipt, receipt_path, *, process, engine, config, command,
                   error, qos='utility', stdout='', stderr=''):
    stem = f"{process}-{engine}-t{config[0]}-p{config[1]}"
    (receipt_path.parent / f'{stem}-failure-stdout.txt').write_text(_text(stdout))
    (receipt_path.parent / f'{stem}-failure-stderr.txt').write_text(_text(stderr))
    receipt['failures'].append({
        'process': process, 'engine': engine,
        'threads': config[0], 'partitions': config[1],
        'requested_qos': 'utility' if engine == 'faber' else qos,
        'command': command, 'error': repr(error),
        'stdout_log': f'{stem}-failure-stdout.txt',
        'stderr_log': f'{stem}-failure-stderr.txt',
    })
    receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')


def _run_one(*, engine, command, rows, cols, steps, samples, expected,
             expected_digest, config, process_index, destination,
             collection_deadline, xdg_cache, qos, receipt, receipt_path):
    threads, partitions = config
    before = snapshot()
    wrapped = ['/usr/bin/time', '-l', *command,
               *map(str, (rows, cols, steps, samples))]
    env = _run_environment(engine, threads, qos, xdg_cache)
    try:
        child_timeout, terminate_grace = _collection_child_limits(
            collection_deadline - time.monotonic())
        result = run_process_group(wrapped, cwd=ROOT, timeout=child_timeout,
                                   env=env, terminate_grace=terminate_grace)
    except (subprocess.TimeoutExpired, TimeoutError) as error:
        _write_failure(receipt, receipt_path,
                       process=process_index, engine=engine, config=config,
                       command=wrapped, error=error, qos=qos,
                       stdout=_text(getattr(error, 'stdout', '')),
                       stderr=_text(getattr(error, 'stderr', '')))
        raise

    stem = f'{process_index}-{engine}-t{threads}-p{partitions}'
    stdout_path = destination / f'{stem}-stdout.txt'
    stderr_path = destination / f'{stem}-stderr.txt'
    stdout_path.write_text(result.stdout)
    stderr_path.write_text(result.stderr)
    try:
        if result.returncode:
            raise RuntimeError(f'{engine} failed with exit {result.returncode}: {result.stderr}')
        timings = parse_output(result.stdout, expected, samples)
        peak_rss = parse_peak_rss(result.stderr)
        metadata = _parallel_metadata_from_stderr(engine, result.stderr, threads)
    except Exception as error:
        _write_failure(receipt, receipt_path,
                       process=process_index, engine=engine, config=config,
                       command=wrapped, error=error, qos=qos,
                       stdout=result.stdout, stderr=result.stderr)
        raise
    after = snapshot()
    return {
        'process': process_index, 'engine': engine,
        'threads': threads, 'partitions': partitions,
        'resource_budget': {'faber_threads': threads,
                            'faber_partitions': partitions,
                            'numba_threads': threads,
                            'numba_partitions': None},
        'requested_qos': 'utility' if engine == 'faber' else qos,
        'command': wrapped, 'before': before, 'after': after,
        'cold_first_call_ns': timings[0], 'warm_ns': timings[1:],
        'complete_outputs_checked': len(timings),
        'expected_output_sha256': expected_digest,
        'process_peak_rss_bytes': peak_rss,
        'process_peak_rss_scope': 'whole fresh process, including startup/import/JIT',
        'runtime_metadata': metadata,
        'stdout_log': stdout_path.name, 'stderr_log': stderr_path.name,
    }


def main(argv=None):
    args = parse_args(argv)
    selected_configurations = configurations(args.threads, args.partitions)
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    destination = OUT / f'parallel-benchmark-{args.size}-{stamp}'
    destination.mkdir(parents=True)
    receipt_path = destination / 'receipt.json'
    compiler = _required_release_compiler()
    numba_python = OUT / 'venv/bin/python'
    manifest = tomllib.loads((HERE / 'case.toml').read_text())
    rows, cols, steps = (int(x) for x in manifest['perf']['sizes'][args.size]['parameters'].split())
    size = {'name': args.size, 'rows': rows, 'cols': cols, 'steps': steps}
    integration = integration_identity(ROOT)
    source_package = HERE / 'faber-parallel'
    staged_package = destination / 'parallel-package'
    receipt = {
        'kind': 'parallel-cpu-device-benchmark', 'status': 'running',
        'scenario': manifest['id'], 'size': size,
        'classification': 'exploratory',
        'classification_reasons': ['quiet host window not reserved'],
        'resource_budget_grid': [
            {'faber_threads': t, 'faber_partitions': p,
             'numba_threads': t, 'numba_partitions': None}
            for t, p in selected_configurations],
        'processes_per_configuration': args.processes,
        'warm_samples_per_process': args.samples,
        'numba_requested_qos': args.qos,
        'engines': {
            'faber': {'execution_engine': 'interpreted device MIR through the CPU lane engine',
                      'native_worker_note': 'the native worker name is an ABI label, not machine code',
                      'target': 'runner', 'device': 'cpu'},
            'numba': {'execution_engine': 'Numba parallel JIT CPU',
                      'kernel': 'njit(parallel=True), fastmath=False'},
        },
        'priority_policy': {
            'faber': 'CPU workers use macOS QOS_UTILITY',
            'numba': 'requested QoS is recorded per run; worker-reported QoS is retained in full runtime metadata',
            'coordinator': 'process nice is recorded and is not assumed equivalent to worker QoS',
        },
        'boundary': 'allocation/reset/init + all steps and sums + complete int64 result materialization; excludes printing and checking',
        'cold_boundary': 'first complete solve call; Numba JIT is included, process startup/import is excluded from the emitted solve timer',
        'warm_boundary': 'each later complete solve in the same fresh process',
        'comparison_scope': 'each resource row is summarized independently; no serial benchmark comparison or cross-row aggregate',
        'source': integration['source_commit'], 'dirty': None,
        'integrated_origin': integration['integration_commit'],
        'integration_ref': integration['integration_ref'],
        'integration_commit': integration['integration_commit'],
        'integration_ref_available': integration['integration_ref_available'],
        'integration_commit_source': integration['integration_commit_source'],
        'compiler': str(compiler), 'compiler_sha256': None,
        'source_hashes': {}, 'runs': [], 'failures': [],
        'before': None,
    }
    receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
    try:
        if not compiler.is_file() or not os.access(compiler, os.X_OK):
            raise FileNotFoundError(f'required release compiler is missing or not executable: {compiler}')
        if not numba_python.is_file():
            raise FileNotFoundError(f'pinned baseline Python is missing: {numba_python}; run baseline/setup.sh first')
        if not (source_package / 'src/main.fab').is_file():
            raise FileNotFoundError(f'parallel Faber package is missing: {source_package}')

        receipt['dirty'] = bool(run(['git', 'status', '--porcelain']))
        receipt['compiler_sha256'] = digest(compiler)
        receipt['compiler_version'] = run([str(compiler), '--version']).strip()
        receipt['platform'] = platform.platform()
        receipt['cpu'] = run(['sysctl', '-n', 'machdep.cpu.brand_string']).strip()
        receipt['logical_cpus'] = os.cpu_count()
        receipt['process_nice'] = os.getpriority(os.PRIO_PROCESS, 0)
        receipt['baseline_runtime_inspection'] = _baseline_configuration(numba_python)
        source_files = [
            source_package / 'faber.toml', source_package / 'src/main.fab',
            HERE / 'baseline/parallel.py', HERE / 'baseline/parallel_worker.py',
            HERE / 'baseline/requirements.lock', HERE / 'checker.py',
            HERE / 'case.toml', HERE / 'parallel_benchmark.py',
            HERE / 'git_identity.py',
        ]
        priority_helper = HERE / 'baseline/parallel_priority.py'
        if priority_helper.is_file():
            source_files.append(priority_helper)
        receipt['source_hashes'] = {
            str(path.relative_to(HERE)): digest(path) for path in source_files
        }
        (staged_package / 'src').mkdir(parents=True)
        shutil.copy2(source_package / 'faber.toml', staged_package / 'faber.toml')
        shutil.copy2(source_package / 'src/main.fab', staged_package / 'src/main.fab')
        expected = oracle(initial(rows, cols), steps)
        receipt['expected_output_sha256'] = hashlib.sha256(
            json.dumps(expected).encode()).hexdigest()
        receipt['input_sha256'] = hashlib.sha256(
            json.dumps(initial(rows, cols)).encode()).hexdigest()
        receipt['before'] = snapshot()
        receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')

        collection_deadline = time.monotonic() + COLLECTION_LIMIT_SECONDS
        xdg_cache = OUT / 'cache'
        summaries = {}
        for config in selected_configurations:
            threads, partitions = config
            config_records = []
            faber_command = [str(compiler), 'run', '--target', 'runner',
                             '--device', 'cpu', '--threads', str(threads),
                             '--partitions', str(partitions), str(staged_package), '--']
            numba_command = [str(numba_python), str(HERE / 'baseline/parallel_worker.py')]
            commands = {'faber': faber_command, 'numba': numba_command}
            for process_index in range(args.processes):
                order = ENGINES if process_index % 2 == 0 else tuple(reversed(ENGINES))
                for engine in order:
                    record = _run_one(
                        engine=engine, command=commands[engine], rows=rows, cols=cols,
                        steps=steps, samples=args.samples, expected=expected,
                        expected_digest=receipt['expected_output_sha256'], config=config,
                        process_index=process_index, destination=destination,
                        collection_deadline=collection_deadline,
                        xdg_cache=xdg_cache, qos=args.qos, receipt=receipt,
                        receipt_path=receipt_path)
                    config_records.append(record)
                    receipt['runs'].append(record)
                    receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
            label = f'threads={threads},partitions={partitions}'
            summaries[label] = summarize(config_records,
                                         expected_processes=args.processes,
                                         expected_samples=args.samples)

        receipt['summary_by_resource_budget'] = summaries
        receipt['after'] = snapshot()
        receipt['power_assessment'] = power_assessment(receipt['runs'])
        receipt['classification_reasons'].extend(
            receipt['power_assessment']['exploratory_reasons'])
        receipt['status'] = 'verified-exploratory'
        report = [f"# Heat2d parallel CPU device {args.size}: exploratory complete solves", '',
                  f"Source: `{receipt['source']}`. Power: {receipt['power_assessment']['label']}.",
                  'Faber runs interpreted device MIR through the CPU lane engine; its native worker name is an ABI label, not machine code.',
                  f'Faber CPU workers use Utility QoS. Numba requested QoS: {args.qos}; any worker-reported QoS is retained in per-process metadata. Coordinator process nice is not assumed equivalent.',
                  'Each row below is an independent comparison against Numba at the same worker count. Rows are not combined with the serial benchmark.', '',
                  '| CPU threads | Faber partitions | Faber warm median ms | Numba warm median ms | Faber/Numba |',
                  '| ---: | ---: | ---: | ---: | ---: |']
        for config in selected_configurations:
            threads, partitions = config
            summary = summaries[f'threads={threads},partitions={partitions}']
            faber_ns = summary['engines']['faber']['warm']['median_ns']
            numba_ns = summary['engines']['numba']['warm']['median_ns']
            report.append(f'| {threads} | {partitions} | {faber_ns / 1e6:.6f} | '
                          f'{numba_ns / 1e6:.6f} | {summary["faber_over_numba"]:.3f}× |')
        report += ['', 'Cold first-call and warm timings remain separate in the receipt.',
                   'Every complete output from every cold and warm sample was checked against the independent scalar oracle.',
                   f'Reproduce: `target/heat2d/venv/bin/python bench-gpu/numba-heat2d/parallel_benchmark.py --qos {args.qos} --size {args.size} --processes {args.processes} --samples {args.samples}`', '']
        (destination / 'report.md').write_text('\n'.join(report))
    except Exception as error:
        receipt['status'] = 'failed'
        receipt['error'] = repr(error)
        raise
    finally:
        receipt_path.write_text(json.dumps(receipt, indent=2) + '\n')
        print(receipt_path)


if __name__ == '__main__':
    main()
