"""Worker-count sweep for the cad-slicer conversation path.

Runs the compiled binary at each worker count (0 = serial path), N reps,
median wall; verifies every count's G-code is byte-identical to the serial
run. Prints one table row per count.

  python3 sweep_workers.py <binary> <fixture.stl> [--reps N] [--counts 0,1,2,4,8]
"""
import argparse
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

STAGES_RE = re.compile(r"stage_seconds decode ([\d.e-]+) slice ([\d.e-]+) chain ([\d.e-]+)")


def run(binary, stl, workers, out, reps):
    walls = []
    stages = None
    for _ in range(reps):
        import time
        t0 = time.perf_counter()
        proc = subprocess.run([str(binary), str(stl), str(out), str(workers)],
                              capture_output=True, text=True, timeout=3600)
        walls.append(time.perf_counter() - t0)
        if proc.returncode != 0:
            sys.exit(f"workers={workers} failed: {proc.stderr[-1000:]}")
        m = STAGES_RE.search(proc.stdout)
        if m:
            stages = (float(m.group(2)), float(m.group(3)))  # slice, chain
    return statistics.median(walls), min(walls), stages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("binary", type=Path)
    ap.add_argument("stl", type=Path)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--counts", default="0,1,2,4,8,12")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as td:
        scratch = Path(td)
        base_out = scratch / "w0.gcode"
        base_wall = None
        rows = []
        for count in [int(c) for c in args.counts.split(",")]:
            out = scratch / f"w{count}.gcode"
            med, best, stages = run(args.binary, args.stl.resolve(), count, out, args.reps)
            if count == 0:
                base_out, base_wall = out, med
            if out.read_bytes() != base_out.read_bytes():
                sys.exit(f"FAIL: workers={count} output differs from serial")
            speedup = base_wall / med if base_wall else 1.0
            rows.append((count, med, best, speedup, stages))
            print(f"workers {count:2d}: wall_med {med:7.3f}s  min {best:7.3f}s  "
                  f"speedup {speedup:4.2f}x  slice {stages[0]:6.3f}  chain {stages[1]:6.3f}",
                  flush=True)
        print("identical G-code across all worker counts: verified")


if __name__ == "__main__":
    main()
