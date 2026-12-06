"""Compare all geometry-plane bits on the CPU route against a supplied baseline.

Usage: python3 compare_cell_geometry.py /path/to/baseline-sphere.fab
"""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

SOURCE = Path(__file__).resolve().parents[1] / "src"
MANIFEST = r"""[package]
name = "geometry-compare"
version = "0.1.0"
edition = "balbus"
[paths]
source = "src"
entry = "main.fab"
[paths.templates]
gf = "../gf"
[locale]
locale = "en"
[device]
device = "cpu"
"""
PROBE = r"""+++ toml
locale = "en"
+++ faber
import from "norma:process"
import from "§gf/params"
import from "§gf/sphere"
const int N = GRID_SIZE
@ public
kernel bits<size R, size C>(tensor<f64, [R, C]> x, mut tensor<u64, [R, C]> out) → void {
    for from out at [i, j] thread lane let old {
        out[[i, j]] ← (x[[i, j]] ↦ b64) ↦ u64
    }
}
main {
    let int n ← N
    let int p ← n + 2 * params.GHOST
    let int rows ← 6 * p
    let size R ← rows
    let size C ← p
    let list<f64> prm_list ← params.parameter_block(n, params.flip_profile(params.FLIP_DURATION_HOURS))
    let tensor<f64, [32]> prm ← prm_list ↦ tensor<f64, [32]>
    mut tensor<f64, [size R, size C]> nx ← tensor<f64, [size R, size C]> {}
    mut tensor<f64, [size R, size C]> ny ← tensor<f64, [size R, size C]> {}
    mut tensor<f64, [size R, size C]> nz ← tensor<f64, [size R, size C]> {}
    mut tensor<f64, [size R, size C]> area ← tensor<f64, [size R, size C]> {}
    mut tensor<f64, [size R, size C]> inv ← tensor<f64, [size R, size C]> {}
    mut tensor<u64, [size R, size C]> bx ← tensor<u64, [size R, size C]> {}
    mut tensor<u64, [size R, size C]> by ← tensor<u64, [size R, size C]> {}
    mut tensor<u64, [size R, size C]> bz ← tensor<u64, [size R, size C]> {}
    mut tensor<u64, [size R, size C]> ba ← tensor<u64, [size R, size C]> {}
    mut tensor<u64, [size R, size C]> bi ← tensor<u64, [size R, size C]> {}
    do device {
        sphere.cell_geometry(prm, mut nx, mut ny, mut nz, mut area, mut inv)
        bits(nx, mut bx)
        bits(ny, mut by)
        bits(nz, mut bz)
        bits(area, mut ba)
        bits(inv, mut bi)
    }
    catch err {
        print "geometry,fail"
        process.exit_process(1)
    }
    let list<u64> x ← bx.flatten()
    let list<u64> y ← by.flatten()
    let list<u64> z ← bz.flatten()
    let list<u64> a ← ba.flatten()
    let list<u64> v ← bi.flatten()
    for exclusive 6 * p * p let i {
        print "§,§,§,§,§"(x[i], y[i], z[i], a[i], v[i])
    }
}
"""


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    baseline = Path(sys.argv[1]).read_bytes()
    patched = (SOURCE / "sphere.fab").read_bytes()
    compiler = os.environ.get("FABER_BIN", "faber")
    with tempfile.TemporaryDirectory(prefix="geometry-compare-") as directory:
        root = Path(directory)
        (root / "gf").mkdir()
        (root / "probe" / "src").mkdir(parents=True)
        shutil.copyfile(SOURCE / "params.fab", root / "gf" / "params.fab")
        (root / "probe" / "faber.toml").write_text(MANIFEST)
        for n in (8, 16):
            (root / "probe" / "src" / "main.fab").write_text(PROBE.replace("GRID_SIZE", str(n)))
            outputs = []
            for variant in (baseline, patched):
                (root / "gf" / "sphere.fab").write_bytes(variant)
                run = subprocess.run([compiler, "run", str(root / "probe"), "--device", "cpu"],
                                     capture_output=True, text=True, check=True)
                if "engine: clif-jit" not in run.stderr or "kernels: cpu" not in run.stderr:
                    raise RuntimeError("unexpected device route: " + run.stderr)
                rows = run.stdout.splitlines()
                expected = 6 * (n + 4) ** 2
                try:
                    bits = [tuple(int(value) for value in row.split(",")) for row in rows]
                except ValueError as error:
                    raise RuntimeError(f"invalid C{n} geometry dump") from error
                if (len(bits) != expected or any(len(row) != 5 or any(
                        value < 0 or value >= 2**64 for value in row) for row in bits)):
                    raise RuntimeError(f"unexpected C{n} geometry dump")
                outputs.append(bits)
            for i, (old, new) in enumerate(zip(*outputs)):
                if old != new:
                    raise AssertionError(f"C{n} cell {i}: {old} != {new}")
            print(f"C{n}: {expected} cells, all five planes bit-identical (CPU clif-jit)")


if __name__ == "__main__":
    main()
