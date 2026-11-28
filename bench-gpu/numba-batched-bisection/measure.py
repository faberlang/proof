#!/usr/bin/env python3
"""Measure warm mode-1 solves and calibrate launch-fixed/per-lane work separately.

Requires a built faber executable and the pinned baseline environment. Ratios are
observations only. The fixed-cost calibration is a low-work proxy: repeated probe
launches at 1 and 12 lanes are regressed against launch count; residual scenario
time after eight fixed components is normalized by its 108 actual lane probes.
"""
import argparse
import hashlib
import json
import math
import statistics
import subprocess
import sys
import time
import platform
import os
from pathlib import Path

from checker import check

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PROBE = HERE/'launch_probe.fab'


def run(command, timeout=300):
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f'{command}\n{result.stdout}\n{result.stderr}')
    return result


def slope(xs, ys):
    xm, ym = statistics.mean(xs), statistics.mean(ys)
    return sum((x-xm)*(y-ym) for x, y in zip(xs, ys)) / sum((x-xm)**2 for x in xs)


def validate_calibration(calibration):
    fixed = calibration['fixed_ns_per_launch']
    if not math.isfinite(fixed) or fixed <= 0:
        raise ValueError(f'invalid fixed-cost calibration: {fixed!r} ns/launch')
    for width, durations in calibration['probe_wall_ns'].items():
        if not durations or any(not math.isfinite(value) or value <= 0 for value in durations):
            raise ValueError(f'invalid calibration samples at width {width}: {durations!r}')
    return fixed


def validate_samples(samples, route):
    if not samples or any(not math.isfinite(value) or value <= 0 for value in samples):
        raise ValueError(f'invalid timed samples for {route}: {samples!r}')


def hardware_identity():
    if sys.platform != 'darwin':
        return {'hardware_model': platform.machine(), 'gpu_model': 'unavailable', 'gpu_cores': None}
    model = subprocess.check_output(['sysctl', '-n', 'hw.model'], text=True).strip()
    display = subprocess.check_output(['system_profiler', 'SPDisplaysDataType'], text=True)
    gpu_model = next((line.strip()[:-1] for line in display.splitlines()
                      if line.strip().startswith('Apple ') and line.strip().endswith(':')), 'unknown')
    gpu_cores = next((int(line.split(':', 1)[1]) for line in display.splitlines()
                      if line.strip().startswith('Total Number of Cores:')), None)
    return {'hardware_model': model, 'gpu_model': gpu_model, 'gpu_cores': gpu_cores,
            'cpu_logical_cores': int(subprocess.check_output(['sysctl', '-n', 'hw.ncpu'], text=True)),
            'memory_bytes': int(subprocess.check_output(['sysctl', '-n', 'hw.memsize'], text=True))}


def faber_route(faber, device, threads, reps, repetitions):
    total_reps = reps*repetitions
    command = [str(faber), 'run', '--device', device]
    if threads is not None:
        command += ['--threads', str(threads)]
    command += [str(HERE/'faber'), '--', '1', str(total_reps+1)]
    output = run(command).stdout
    check(output)
    times = []
    in_time = False
    for line in output.splitlines():
        if line == '== time':
            in_time = True
        elif in_time and line.startswith('bisect,'):
            times.append(float(line.rsplit(',', 1)[1]))
    if len(times) != total_reps+1:
        raise ValueError(f'expected {total_reps+1} Faber timing rows, found {len(times)}')
    warm = times.pop(0)
    validate_samples(times, f'faber-{device}-{threads or "default"}')
    batches = [statistics.mean(times[i:i+repetitions]) for i in range(0, total_reps, repetitions)]
    return batches, warm, times


def faber_calibration(faber, device, threads, repeats):
    xs, ys_by_width = [], {1: [], 12: []}
    for count in (256, 512, 1024):
        xs.append(count)
        for width in (1, 12):
            durations = []
            for _ in range(repeats):
                command = [str(faber), 'run', '--device', device]
                if threads is not None:
                    command += ['--threads', str(threads)]
                command += [str(PROBE), '--', str(count), str(width)]
                start = time.perf_counter_ns()
                result = run(command, timeout=300)
                duration = time.perf_counter_ns()-start
                if result.stdout.strip().splitlines()[-1] != '0.5':
                    raise AssertionError('launch calibration probe produced wrong result')
                durations.append(duration)
            ys_by_width[width].append(statistics.median(durations))
    fixed = slope(xs, ys_by_width[1])
    lane_delta = (slope(xs, ys_by_width[12])-fixed)/11.0
    calibration = {'fixed_ns_per_launch': fixed, 'incremental_ns_per_lane': lane_delta,
                   'probe_launches': xs, 'probe_wall_ns': ys_by_width,
                   'interpretation': 'fixed slope is 1-lane probe launch proxy; lane increment is (12-lane slope - 1-lane slope)/11'}
    validate_calibration(calibration)
    return calibration


def numba_samples(python, samples, threads, repetitions):
    receipt = ROOT/'target/batched-bisection/numba-benchmark.json'
    receipt.parent.mkdir(parents=True, exist_ok=True)
    command = [str(python), str(HERE/'baseline/run.py'), '--samples', str(samples),
               '--threads', str(threads), '--repetitions', str(repetitions), '--receipt', str(receipt)]
    output = run(command).stdout
    check(output)
    return json.loads(receipt.read_text())


def numba_calibration(python, threads, repeats):
    result = run([str(python), str(HERE/'baseline/launch_probe.py'), '--threads', str(threads),
                  '--repeats', str(repeats)])
    return json.loads(result.stdout)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--faber', type=Path, required=True)
    ap.add_argument('--python', type=Path, default=ROOT/'target/batched-bisection/venv/bin/python')
    ap.add_argument('--samples', type=int, default=7)
    ap.add_argument('--calibration-repeats', type=int, default=2)
    ap.add_argument('--size', choices=('smoke', 'medium', 'large'), default='smoke')
    ap.add_argument('--output', type=Path, default=ROOT/'bench-gpu/numba-batched-bisection/receipts/studio/latest.json')
    args = ap.parse_args()
    if args.samples < 2 or args.calibration_repeats < 1:
        ap.error('need at least two samples and one calibration repetition')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    repetitions = {'smoke': 1, 'medium': 16, 'large': 64}[args.size]
    results = []
    failures = []
    try:
        nb = numba_samples(args.python, args.samples, 18, repetitions)
        ncal = numba_calibration(args.python, 18, args.calibration_repeats)
        validate_calibration(ncal)
        nmedian = nb['median_s_per_solve']
        nsamples = [value/1e9 for batch in nb['samples_ns'] for value in batch]
        nbatches = [[value/1e9 for value in batch] for batch in nb['samples_ns']]
        validate_samples(nsamples, 'numba-prange')
        results.append({'route': 'numba-prange', 'threads': 18, 'samples_s': nsamples,
                        'sample_batches_s': nbatches,
                        'median_s': nmedian, 'launch_count': 8, 'lane_probes': 108,
                        'repetitions_per_sample': repetitions,
                        'calibration': ncal,
                        'estimated_lane_work_s': max(0.0, nmedian-ncal['fixed_ns_per_launch']*8/1e9)/108})
    except Exception as exc:
        failures.append({'route': 'numba-prange', 'error': repr(exc)})
    for device, threads in [('cpu', 1), ('cpu', 4), ('cpu', 18), ('metal', None)]:
        route = f'faber-{device}-{threads or "default"}'
        try:
            samples, warm, raw_samples = faber_route(args.faber, device, threads, args.samples, repetitions)
            cal = faber_calibration(args.faber, device, threads, args.calibration_repeats)
            median = statistics.median(raw_samples)
            results.append({'route': route, 'threads': threads, 'samples_s': raw_samples,
                            'sample_means_s': samples,
                            'median_s': median, 'launch_count': 8, 'lane_probes': 108,
                            'repetitions_per_sample': repetitions, 'discarded_warmup_s': warm,
                            'fixed_cost_s_per_launch': cal['fixed_ns_per_launch']/1e9,
                            'incremental_probe_lane_s': cal['incremental_ns_per_lane']/1e9,
                            'estimated_lane_work_s': max(0.0, median-8*cal['fixed_ns_per_launch']/1e9)/108,
                            'calibration': cal})
        except Exception as exc:
            failures.append({'route': route, 'error': repr(exc)})

    hardware = hardware_identity()
    receipt = {'schema': 1, 'scenario': 'numba-batched-bisection', 'size': args.size,
               'repetitions_per_sample': repetitions,
               'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               'host': platform.platform(), 'hostname': platform.node(), 'machine': platform.machine(),
               **hardware,
               'processor': platform.processor(), 'load_average_start': os.getloadavg(),
               'load_average_end': os.getloadavg(),
               'power_source': subprocess.run(['pmset', '-g', 'batt'], capture_output=True, text=True).stdout.strip()
                              if sys.platform == 'darwin' else 'unavailable on this platform',
               'python_version': platform.python_version(),
               'baseline_versions': {'numpy': __import__('numpy').__version__,
                                     'numba': __import__('numba').__version__,
                                     'llvmlite': __import__('llvmlite').__version__},
               'faber_version': run([str(args.faber), '--version']).stdout.strip(),
               'faber_sha256': hashlib.sha256(args.faber.read_bytes()).hexdigest(),
               'faber_package_sha256': hashlib.sha256(b''.join(
                   path.relative_to(HERE/'faber').as_posix().encode()+path.read_bytes()
                   for path in sorted((HERE/'faber').rglob('*')) if path.is_file())).hexdigest(),
               'scenario_sha256': hashlib.sha256((HERE/'case.toml').read_bytes()).hexdigest(),
               'baseline_lock_sha256': hashlib.sha256((HERE/'baseline/requirements.lock').read_bytes()).hexdigest(),
               'measurement_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
               'rustc_version': subprocess.check_output(['rustc', '--version'], text=True).strip(),
               'cargo_version': subprocess.check_output(['cargo', '--version'], text=True).strip(),
               'requested_samples': args.samples, 'calibration_repeats': args.calibration_repeats,
               'warmup': 'one in-process bisection discarded per timing route',
               'fixed_cost_method': 'linear slope of repeated probe launch count at width 1; lane-work estimate is remaining solve time / 108 probes; Faber process startup is an intercept in the fit',
               'ratios_are_gates': False, 'results': results, 'failures': failures}
    args.output.write_text(json.dumps(receipt, indent=2)+'\n')
    report = ['# Studio measurement report', '', 'Exploratory warm mode-1 timings; exact checks run outside each timing. Ratios are not gates.',
              f"Host: `{receipt['hostname']}` {receipt['hardware_model']}, GPU {receipt['gpu_model']} ({receipt.get('gpu_cores', 'n/a')} cores), {receipt['machine']}, {receipt['power_source']}; load average start/end: {receipt['load_average_start']} / {receipt['load_average_end']}.",
              f"Build: {receipt['faber_version']}; compiler SHA-256 `{receipt['faber_sha256']}`; source `{receipt['source_commit']}`; Numba {receipt['baseline_versions']['numba']} / NumPy {receipt['baseline_versions']['numpy']} / Python {receipt['python_version']}.",
              f"{args.samples} timed sample(s) per route, {args.calibration_repeats} calibration repeats, size `{args.size}`; 8 launches and 108 lane probes per solve.",
              f"Fixed cost is a positive width-1 launch slope; Faber uses 256/512/1024 probe launches and Numba uses the baseline probe's 8/16/32 counts. Lane-work residual is (solve median − 8 × fixed cost) / 108. All raw timings and calibration series are in `latest.json`.", '',
              '| Route | Median (ms) | launches | lane probes | fixed proxy (ms/launch) | residual work (µs/lane probe) |',
              '|---|---:|---:|---:|---:|---:|']
    for row in results:
        cal = row.get('calibration', {})
        fixed = row.get('fixed_cost_s_per_launch', cal.get('fixed_ns_per_launch', 0)/1e9)
        work = row['estimated_lane_work_s']
        report.append(f"| {row['route']} | {row['median_s']*1e3:.3f} | 8 | 108 | {fixed*1e3:.4f} | {work*1e6:.3f} |")
    report += ['', 'Route failures: ' + (json.dumps(failures) if failures else 'none'),
               f'Receipt: `{args.output.relative_to(ROOT) if args.output.is_relative_to(ROOT) else args.output}`.',
               'Fixed-cost values are a one-lane launch calibration proxy, not a cost-free launch. Residual lane work includes the larger workload kernels and host bisection overhead; both estimates are diagnostic, not gates.',
               f'Reproduction: `python {HERE.relative_to(ROOT)}/measure.py --faber {args.faber} --python {args.python} --samples {args.samples} --calibration-repeats {args.calibration_repeats} --size {args.size}`.']
    (args.output.parent/'REPORT.md').write_text('\n'.join(report)+'\n')
    print(f'Wrote {len(results)} route result(s), {len(failures)} recorded failure(s); report {args.output.parent/"REPORT.md"}')


if __name__ == '__main__':
    main()
