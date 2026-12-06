#!/usr/bin/env python3
"""Compare fluxprobe plane bits on CPU with a supplied baseline kernels.fab.

Usage: python3 reference/compare_flux_bits.py /path/to/baseline-kernels.fab
"""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PLANES = tuple(a + b for a in ('x', 'y') for b in ('fm', 'fqx', 'fqy', 'fqz', 'pl', 'pr'))


def instrument(source):
    marker = '# Dump one plane.\n'
    kernel = '''@ public
kernel bits<size R, size C>(tensor<f64, [R, C]> x, mut tensor<u64, [R, C]> out) → void {
    for from out at [i, j] thread lane let old {
        out[[i, j]] ← (x[[i, j]] ↦ b64) ↦ u64
    }
}
fn dump_bits(string tag, string plane, list<u64> flat, int R, int C) → void {
    for exclusive R let r {
        for exclusive C let c {
            print "b,§,§,§,§,§"(tag, plane, r, c, flat[r * C + c])
        }
    }
}

'''
    assert source.count(marker) == 1
    source = source.replace(marker, kernel + marker)
    marker = '    mut tensor<f64, [size R, size C]> x_mass'
    assert source.count(marker) == 1
    declarations = ''.join(f'    mut tensor<u64, [size R, size C]> b_{p} ← tensor<u64, [size R, size C]> {{}}\n' for p in PLANES)
    source = source.replace(marker, declarations + marker)
    marker = '            if mode ≡ 2 {\n                kernels.rhs_x'
    assert source.count(marker) == 1
    conversions = ''.join(f'            bits({p}, mut b_{p})\n' for p in PLANES)
    source = source.replace(marker, conversions + '\n' + marker)
    for p in PLANES:
        old = f'dump(tag, "{p}", {p}.flatten(), 6 * p, p)'
        assert source.count(old) == 1
        source = source.replace(old, f'dump_bits(tag, "{p}", b_{p}.flatten(), 6 * p, p)')
    return source


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    baseline = Path(sys.argv[1]).read_bytes()
    current = (ROOT / 'src/kernels.fab').read_bytes()
    compiler = os.environ.get('FABER_BIN', 'faber')
    with tempfile.TemporaryDirectory(prefix='flux-bits-') as directory:
        root = Path(directory)
        shutil.copytree(ROOT / 'src', root / 'src')
        shutil.copytree(ROOT / 'fluxprobe', root / 'fluxprobe')
        probe = root / 'fluxprobe/src/main.fab'
        probe.write_text(instrument(probe.read_text()))
        outputs = []
        for variant in (baseline, current):
            (root / 'src/kernels.fab').write_bytes(variant)
            run = subprocess.run([compiler, 'run', str(root / 'fluxprobe'), '--device', 'cpu'], capture_output=True, text=True, check=True)
            if 'engine: clif-jit' not in run.stderr or 'kernels: cpu' not in run.stderr:
                raise RuntimeError('unexpected device route: ' + run.stderr)
            rows = [line for line in run.stdout.splitlines() if line.startswith('b,')]
            expected = 3 * len(PLANES) * 6 * 12 * 12
            if len(rows) != expected:
                raise RuntimeError(f'expected {expected} bit values, got {len(rows)}')
            keys = set()
            for row in rows:
                _, tag, plane, r, c, value = row.split(',')
                if tag not in ('aqua', 'ridge', 'slope') or plane not in PLANES or not (0 <= int(r) < 72 and 0 <= int(c) < 12 and 0 <= int(value) < 2**64):
                    raise RuntimeError('invalid bit row: ' + row)
                keys.add((tag, plane, int(r), int(c)))
            if len(keys) != expected:
                raise RuntimeError('duplicate bit rows')
            outputs.append(rows)
        for i, (before, after) in enumerate(zip(*outputs)):
            if before != after:
                raise AssertionError(f'row {i}: {before} != {after}')
        print(f'{expected} raw f64 values, 12 planes, 3 cases: bit-identical (CPU clif-jit)')


if __name__ == '__main__':
    main()
