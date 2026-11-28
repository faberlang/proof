"""Performance measurement harness for the cad-slicer spike.

Runs the compiled native slicer binary N times per fixture, parses the stage
timers from its stdout, and reports per-stage medians plus process wall. The
compute-dominance ratio (in-slicer compute / process wall) is reported for
every run; a harness-dominated run is a finding, not a result.

  python3 run_perf.py <binary> <fixture.stl> [--reps N] [--json out.json]

Exit 0 = all reps completed and the median run is compute-dominated (>0.9).
"""
import argparse
import json
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

STAGE_RE = re.compile(r"stage_seconds decode ([\d.e-]+) slice ([\d.e-]+) chain ([\d.e-]+) path ([\d.e-]+) emit ([\d.e-]+) write ([\d.e-]+)")
STATS_RE = re.compile(r"triangles (\d+) layers (\d+) segments (\d+) contours (\d+) dropped_open_segments (\d+)")


def run_once(binary, stl, scratch):
    out = scratch / "out.gcode"
    t0 = time.perf_counter()
    proc = subprocess.run([str(binary), str(stl), str(out)], capture_output=True, text=True, timeout=3600)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        sys.exit(f"slicer failed on {stl}: {proc.stderr[-2000:]}")
    stages = STATS = None
    for line in proc.stdout.splitlines():
        m = STAGE_RE.search(line)
        if m:
            stages = {"decode": float(m.group(1)), "slice": float(m.group(2)),
                      "chain": float(m.group(3)), "path": float(m.group(4)),
                      "emit": float(m.group(5)), "write": float(m.group(6))}
        m = STATS_RE.search(line)
        if m:
            STATS = {"triangles": int(m.group(1)), "layers": int(m.group(2)),
                     "segments": int(m.group(3)), "contours": int(m.group(4)),
                     "dropped": int(m.group(5))}
    if stages is None or STATS is None:
        sys.exit(f"could not parse slicer output:\n{proc.stdout}")
    compute = sum(stages.values())
    return {"wall_s": wall, "stages": stages, "stats": STATS,
            "compute_dominance": compute / wall, "gcode_bytes": out.stat().st_size}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("binary", type=Path)
    ap.add_argument("stl", type=Path)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as td:
        scratch = Path(td)
        runs = [run_once(args.binary, args.stl.resolve(), scratch) for _ in range(args.reps)]

    def med(key):
        return statistics.median(r["stages"][key] for r in runs)

    wall_med = statistics.median(r["wall_s"] for r in runs)
    dom_med = statistics.median(r["compute_dominance"] for r in runs)
    best = min(runs, key=lambda r: r["wall_s"])
    report = {
        "fixture": args.stl.name,
        "sha256_note": "record separately for receipts",
        **best["stats"],
        "reps": args.reps,
        "stage_seconds_median": {k: round(med(k), 4) for k in ("decode", "slice", "chain", "path", "emit", "write")},
        "wall_seconds_median": round(wall_med, 4),
        "wall_seconds_min": round(best["wall_s"], 4),
        "compute_dominance_median": round(dom_med, 3),
        "gcode_bytes": best["gcode_bytes"],
    }
    print(json.dumps(report, indent=2))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    if dom_med < 0.9:
        print(f"FAIL: compute dominance {dom_med:.2f} < 0.9 (harness-dominated run)", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
