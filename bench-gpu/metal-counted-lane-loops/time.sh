#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/../../.." && pwd)
probe="$root/bench-gpu/metal-counted-lane-loops/probe.fab"
faber_bin=${FABER_BIN:-faber}
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT

# Check the actual probe's emitted MSL before timing it. The timing import is
# host-only and not supported by source-to-MSL re-emission, so emit the same
# two kernel definitions with a minimal host entry that dispatches each one.
python3 - "$probe" "$scratch/emission.fab" <<'PY'
import pathlib
import sys

source = pathlib.Path(sys.argv[1]).read_text()
source = source.replace('import from "norma:time" time\n', "")
kernels = source.split("fn initialize(", 1)[0]
main = '''main {
    let tensor<f32, [2048, 64]> parts ← tf32[2048, 64] {}
    let tensor<i32, [2048]> dom ← ti32[2048] {}
    mut tensor<f32, [2048]> out ← tf32[2048] {}
    combine_range(parts, dom, mut out)
    combine_unrolled(parts, dom, mut out)
}
'''
pathlib.Path(sys.argv[2]).write_text(kernels + main)
PY
"$faber_bin" emit --target metal-text "$scratch/emission.fab" > "$scratch/probe.metal"
python3 - "$scratch/probe.metal" <<'PY'
import pathlib
import sys

lines = pathlib.Path(sys.argv[1]).read_text().splitlines()
hint = "#pragma clang loop unroll_count(8)"
positions = [i for i, line in enumerate(lines) if line.strip() == hint]
if len(positions) != 1:
    raise SystemExit(f"expected one hinted counted loop, got {len(positions)}")
following = next((line.strip() for line in lines[positions[0] + 1:] if line.strip()), "")
if not following.startswith("for (") or " < 64; ++" not in following:
    raise SystemExit(f"expected the hint immediately before the counted 64-trip loop, got: {following}")
PY

# Keep the checked-in probe correctness-first; the private copy enables its
# timing branch without adding a run-time host argument/provider dependency.
sed 's/const bool BENCH = false/const bool BENCH = true/' "$probe" > "$scratch/probe.fab"
for run in 1 2 3; do
    echo "# run $run" >> "$scratch/samples"
    "$faber_bin" run --device metal "$scratch/probe.fab" >> "$scratch/samples"
done

cat "$scratch/samples"
python3 - "$scratch/samples" <<'PY'
import pathlib
import statistics
import sys

samples = {"range": [], "unrolled": []}
for line in pathlib.Path(sys.argv[1]).read_text().splitlines():
    fields = line.split(",")
    if len(fields) == 3 and fields[0] == "SAMPLE" and fields[1] in samples:
        samples[fields[1]].append(int(fields[2]))

for name, values in samples.items():
    if len(values) != 21:
        raise SystemExit(f"expected 21 {name} measurements, got {len(values)}")
    print(f"median,{name},{statistics.median(values):.0f} ns/dispatch")

medians = {name: statistics.median(values) for name, values in samples.items()}
print(f"ratio,hinted-range/unhinted-hand-unrolled,{medians['range'] / medians['unrolled']:.3f}x")
PY
