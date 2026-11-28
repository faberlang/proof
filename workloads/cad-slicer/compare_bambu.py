"""Tier-2 cross-check: our G-code vs BambuStudio's, semantically.

Both files parse into per-layer extrusion segments (moves with positive E and
XY motion, after the model's first ;LAYER: marker; Bambu's machine preamble,
purge lines and calibration sweeps are thereby excluded). Coordinates
normalize to the min corner. Compared: layer count, layer heights, per-layer
covered area (0.4 mm raster occupancy), total filament, part bounding box.

Tolerances are engineering cross-engine bands, not self-diff bands: the
reference sliced byte-identical across runs, so every divergence below is a
real engine difference, and anything beyond the band is a finding.

  python3 compare_bambu.py <ours.gcode> <reference-plate_1.gcode> [report.json]

Exit 0 = within bands.
"""
import json
import math
import sys

CELL = 0.4
TOL_LAYERS = 0          # exact
TOL_HEIGHT = 0.01       # mm, after slab alignment (see below)
TOL_AREA_REL = 0.35     # per-layer covered area; sized from the calibration
                        # run: Bambu extends infill into walls
                        # (infill_wall_overlap 15%) and labels layers by slab
                        # top, so raster occupancy differs by design
TOL_TOTAL_E_REL = 0.15  # total filament; Bambu's flow rate on identical
                        # geometry measures ~0.031 E/mm vs our analytic
                        # 0.035 (width*height/filament_area)
TOL_BBOX = 0.5          # mm per side


def parse(path):
    """-> list of layers: {z, length, e, cells(set), bbox}."""
    layers, cur = [], None
    x = y = z = 0.0
    seen_layer0 = False
    for raw in open(path):
        line = raw.strip()
        if line == "; CHANGE_LAYER" or line.startswith(";LAYER:"):
            # Bambu marks layers with "; CHANGE_LAYER", ours with ";LAYER:n";
            # the first marker starts the model moves either way
            cur = {"z": None, "length": 0.0, "e": 0.0, "cells": set(), "bbox": None}
            layers.append(cur)
            seen_layer0 = True
            continue
        if not seen_layer0 or cur is None:
            continue
        if not (line.startswith("G1 ") or line.startswith("G0 ")):
            continue
        tokens = line.split()
        nx, ny, nz, ne = x, y, z, 0.0
        moved = False
        for t in tokens[1:]:
            if t.startswith("X"):
                nx = float(t[1:]); moved = True
            elif t.startswith("Y"):
                ny = float(t[1:]); moved = True
            elif t.startswith("Z"):
                nz = float(t[1:])
            elif t.startswith("E"):
                ne = float(t[1:])
        if ne > 0 and moved:
            d = math.hypot(nx - x, ny - y)
            cur["length"] += d
            cur["e"] += ne
            if cur["z"] is None:
                cur["z"] = nz
            cur["z"] = min(cur["z"], nz)
            stamp(cur["cells"], x, y, nx, ny)
            for px, py in ((x, y), (nx, ny)):
                b = cur["bbox"]
                if b is None:
                    cur["bbox"] = [px, py, px, py]
                else:
                    b[0] = min(b[0], px); b[1] = min(b[1], py)
                    b[2] = max(b[2], px); b[3] = max(b[3], py)
        x, y, z = nx, ny, nz
    return [l for l in layers if l["length"] > 0]


def stamp(cells, x1, y1, x2, y2):
    d = math.hypot(x2 - x1, y2 - y1)
    steps = max(1, int(d / 0.2) + 1)
    for s in range(steps + 1):
        px = x1 + (x2 - x1) * s / steps
        py = y1 + (y2 - y1) * s / steps
        cells.add((int(math.floor(px / CELL)), int(math.floor(py / CELL))))


def normalize(layers):
    """Translate so the global extrusion bbox min corner is the origin."""
    xs = [l["bbox"][0] for l in layers]
    ys = [l["bbox"][1] for l in layers]
    ox, oy = min(xs), min(ys)
    for l in layers:
        b = l["bbox"]
        b[0] -= ox; b[1] -= oy; b[2] -= ox; b[3] -= oy
    return layers


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    ours = normalize(parse(sys.argv[1]))
    theirs = normalize(parse(sys.argv[2]))
    failures = []

    if len(ours) != len(theirs):
        failures.append(f"layer count: ours {len(ours)}, reference {len(theirs)}")
    # Slab alignment: we sample at slab midpoints ((k+0.5)*layer), Bambu
    # labels by slab top ((k+1)*layer). The offset must be constant at half a
    # layer; the heights are then compared after aligning ours to slab top.
    for i, (a, b) in enumerate(zip(ours, theirs)):
        if a["z"] is None or b["z"] is None:
            continue
        if abs((a["z"] + 0.1) - b["z"]) > TOL_HEIGHT:
            failures.append(f"layer {i} height: ours {a['z'] + 0.1:.3f} (slab top), reference {b['z']:.3f}")
        area_a = len(a["cells"]) * CELL * CELL
        area_b = len(b["cells"]) * CELL * CELL
        if area_b > 0 and abs(area_a - area_b) / area_b > TOL_AREA_REL:
            failures.append(f"layer {i} area: ours {area_a:.1f} mm2, reference {area_b:.1f} mm2")

    e_a = sum(l["e"] for l in ours)
    e_b = sum(l["e"] for l in theirs)
    if e_b > 0 and abs(e_a - e_b) / e_b > TOL_TOTAL_E_REL:
        failures.append(f"total filament: ours {e_a:.2f} mm, reference {e_b:.2f} mm")

    ga = [min(l["bbox"][0] for l in ours), min(l["bbox"][1] for l in ours),
          max(l["bbox"][2] for l in ours), max(l["bbox"][3] for l in ours)]
    gb = [min(l["bbox"][0] for l in theirs), min(l["bbox"][1] for l in theirs),
          max(l["bbox"][2] for l in theirs), max(l["bbox"][3] for l in theirs)]
    for name, va, vb in zip(("xmin", "ymin", "xmax", "ymax"), ga, gb):
        if abs(va - vb) > TOL_BBOX:
            failures.append(f"bbox {name}: ours {va:.2f}, reference {vb:.2f}")

    report = {
        "ours": {"layers": len(ours), "filament_mm": round(e_a, 2), "bbox": [round(v, 2) for v in ga],
                 "layer_area_mm2_median": round(sorted(len(l["cells"]) * CELL * CELL for l in ours)[len(ours) // 2], 1)},
        "reference": {"layers": len(theirs), "filament_mm": round(e_b, 2), "bbox": [round(v, 2) for v in gb],
                      "layer_area_mm2_median": round(sorted(len(l["cells"]) * CELL * CELL for l in theirs)[len(theirs) // 2], 1)},
        "failures": failures,
    }
    print(json.dumps(report, indent=2))
    if len(sys.argv) > 3:
        open(sys.argv[3], "w").write(json.dumps(report, indent=2) + "\n")
    for f in failures[:15]:
        print("FAIL", f, file=sys.stderr)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
