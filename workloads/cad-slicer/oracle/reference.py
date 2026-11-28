"""BambuStudio reference slicer harness for the cad-slicer spike.

Pins BambuStudio 02.08.02.61 (mac, app bundle under ~/opt/bambustudio), flattens
the machine/process/filament profiles the way the hub bambu-queue does (the CLI
applies only top-level keys), overrides the process settings to match this
spike's pinned block, slices headless, and extracts Metadata/plate_1.gcode from
the exported 3MF.

The flatten/extract logic mirrors bambu-queue's profiles.py/slice.py (same
author, same version pin, hub install currently absent — see
docs/factory/cad-slicer/GOAL.md).

Usage:
  python3 reference.py slice <model.stl> <outdir> [run-name]
  python3 reference.py selfdiff <model.stl> <outdir>
"""
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

STUDIO_VERSION = "02.08.02.61"
STUDIO_BIN = Path.home() / "opt" / "bambustudio" / STUDIO_VERSION / "BambuStudio.app" / "Contents" / "MacOS" / "BambuStudio"
VENDOR_DIR = STUDIO_BIN.parent.parent / "Resources" / "profiles" / "BBL"

MACHINE = "Bambu Lab X1 Carbon 0.4 nozzle"
PROCESS = "0.20mm Standard @BBL X1C"
FILAMENT = "Bambu PLA Basic @BBL X1C"
BED = "Textured PEI Plate"
PLATE_GCODE = "Metadata/plate_1.gcode"

# Process overrides matching the spike's pinned settings block (RESULTS.md).
# Minimal-path scope: one wall, sparse rectilinear infill, no solid shells,
# uniform 0.2 mm layers including the first.
OVERRIDES = {
    "layer_height": "0.2",
    "initial_layer_height": "0.2",
    "wall_loops": "1",
    "sparse_infill_pattern": "line",  # Bambu's UI "Rectilinear"; "rectilinear" is not a sparse enum value
    "sparse_infill_density": "10%",
    "top_shell_layers": "0",
    "bottom_shell_layers": "0",
    "initial_layer_line_width": "0.42",
    "outer_wall_line_width": "0.42",
    "sparse_infill_line_width": "0.42",
    "inner_wall_line_width": "0.42",
    "enable_arc_fitting": "0",  # keep move-level comparison meaningful
}

KINDS = ("machine", "process", "filament")
DROP = {"inherits", "include"}


def load_index(vendor_dir: Path, kind: str) -> dict:
    index = json.loads((vendor_dir.parent / f"{vendor_dir.name}.json").read_text())
    return {e["name"]: vendor_dir / e["sub_path"] for e in index[f"{kind}_list"]}


def resolve(name: str, index: dict, seen: tuple = ()) -> dict:
    if name in seen:
        raise ValueError(f"inheritance cycle: {' -> '.join(seen + (name,))}")
    if name not in index:
        raise KeyError(f"profile not found: {name!r}")
    raw = json.loads(index[name].read_text())
    merged = {}
    if parent := raw.get("inherits"):
        merged.update(resolve(parent, index, seen + (name,)))
    for template in raw.get("include", []):
        merged.update(resolve(template, index, seen + (name,)))
    merged.update({k: v for k, v in raw.items() if k not in DROP})
    return merged


def flatten(kind: str, name: str) -> dict:
    return resolve(name, load_index(VENDOR_DIR, kind))


def slice_model(model: Path, out: Path, run: str = "run-1") -> Path:
    model = model.resolve()
    out = out.resolve()
    run_dir = out / run
    profile_dir = run_dir / "profiles"
    profile_dir.mkdir(parents=True, exist_ok=True)

    machine = flatten("machine", MACHINE)
    process = flatten("process", PROCESS)
    process.update(OVERRIDES)
    filament = flatten("filament", FILAMENT)

    machine_path = profile_dir / "machine.json"
    process_path = profile_dir / "process.json"
    filament_path = profile_dir / "filament.json"
    machine_path.write_text(json.dumps(machine, indent=4, sort_keys=True) + "\n")
    process_path.write_text(json.dumps(process, indent=4, sort_keys=True) + "\n")
    filament_path.write_text(json.dumps(filament, indent=4, sort_keys=True) + "\n")

    cmd = [
        str(STUDIO_BIN), "--debug", "1",
        "--datadir", str(out / "datadir"),
        "--load-settings", f"{machine_path};{process_path}",
        "--load-filaments", str(filament_path),
        "--curr-bed-type", BED,
        "--arrange", "1", "--orient", "0",
        "--slice", "0",
        "--outputdir", str(run_dir),
        str(model),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    result_path = run_dir / "result.json"
    if not result_path.exists():
        raise RuntimeError(f"studio exited {proc.returncode} without result.json:\n{proc.stderr[-2000:]}")
    result = json.loads(result_path.read_text())
    if result.get("return_code") != 0:
        raise RuntimeError(f"slice failed: {result.get('error_string')}")

    # The mac build writes the plate gcode directly into the output dir; the
    # --export-3mf route is broken on mac (outputdir-joined path bug), and the
    # 3mf is not needed for the oracle anyway.
    gcode_path = run_dir / "plate_1.gcode"
    if not gcode_path.exists():
        raise RuntimeError(f"slice succeeded but {gcode_path} is missing")
    return gcode_path


def gcode_facts(path: Path) -> dict:
    """Cheap semantic summary used by selfdiff and later tier-2 comparison."""
    layers, cur_z, last_e, extrusions = 0, None, 0.0, 0
    for line in path.read_text().splitlines():
        if line.startswith("; layer_height") or line.startswith(";LAYER:"):
            pass
        if line.startswith("G1") or line.startswith("G0"):
            for token in line.split():
                if token.startswith("Z"):
                    z = float(token[1:])
                    if cur_z is None or z != cur_z:
                        layers += 1
                        cur_z = z
                elif token.startswith("E"):
                    e = float(token[1:])
                    if e > last_e:
                        extrusions += 1
                    last_e = e
    return {"layers_z_changes": layers, "max_e": round(last_e, 3), "extruding_moves": extrusions,
            "bytes": path.stat().st_size}


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    mode, model, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    if mode == "slice":
        run = sys.argv[4] if len(sys.argv) > 4 else "run-1"
        gcode = slice_model(model, out, run)
        print(gcode)
        print(json.dumps(gcode_facts(gcode), indent=2))
    elif mode == "selfdiff":
        a = slice_model(model, out, "self-a")
        b = slice_model(model, out, "self-b")
        ta, tb = a.read_text(), b.read_text()
        report = {
            "byte_identical": ta == tb,
            "a_sha256": hashlib.sha256(ta.encode()).hexdigest(),
            "b_sha256": hashlib.sha256(tb.encode()).hexdigest(),
            "a": gcode_facts(a),
            "b": gcode_facts(b),
        }
        (out / "selfdiff.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    else:
        sys.exit(f"unknown mode {mode!r}")


if __name__ == "__main__":
    main()
