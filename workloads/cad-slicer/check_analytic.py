"""Tier-1 analytic verification: our emitted G-code against closed-form truth.

Parses the slicer's G-code (absolute XYZ, relative E) into per-layer extrusion
moves and checks analytic expectations per fixture. No reference slicer is
involved; this tier is where correctness is proven.

Exactness contract: the slicer works on a micrometre integer grid, so the
strongest exact statement is equality with grid-quantized geometry. The cube
is checked against pure closed-form values (its grid coordinates are exact);
the curved fixtures are checked against an independent Python re-derivation of
the same grid quantization (STL floats -> um grid -> miter inset -> snap),
which must reproduce the slicer's numbers to float-printing precision.

  python3 check_analytic.py <ours.gcode> <fixture> [stl]
  fixture: cube-20 | cylinder-o20h20 | washer-o40i16h10

Exit 0 = every check green.
"""
import math
import re
import struct
import sys

LAYER = 0.2
WIDTH = 0.42
FIL_AREA = math.pi * (1.75 / 2) ** 2
E_PER_MM = WIDTH * LAYER / FIL_AREA
HALF = WIDTH / 2
SPACING = WIDTH / 0.10
MOVE_RE = re.compile(r"^(G0|G1) X(-?\d+\.\d+) Y(-?\d+\.\d+)(?: E(-?\d+\.\d+))?")
Z_RE = re.compile(r"^G0 Z(-?\d+\.\d+)")


class Move:
    __slots__ = ("x", "y", "e", "kind")

    def __init__(self, x, y, e, kind):
        self.x, self.y, self.e, self.kind = x, y, e, kind


def parse(path):
    """-> list of layers; each layer = [Move] with travels included."""
    layers, cur = [], None
    section = None
    for line in open(path):
        line = line.strip()
        if line.startswith(";TYPE:"):
            section = line[len(";TYPE:"):]
            continue
        if line.startswith(";LAYER:"):
            cur = []
            layers.append(cur)
            continue
        m = MOVE_RE.match(line)
        if m and cur is not None:
            kind = "travel" if m.group(1) == "G0" else section
            e = float(m.group(4) or 0.0)
            cur.append(Move(float(m.group(2)), float(m.group(3)), e, kind))
    return layers


def layer_facts(moves):
    """Per-section length and E; travels carry the position but add nothing."""
    lengths = {"OuterWall": 0.0, "SparseInfill": 0.0}
    es = {"OuterWall": 0.0, "SparseInfill": 0.0}
    px = py = None
    for mv in moves:
        if mv.e > 0 and mv.kind in lengths and px is not None:
            lengths[mv.kind] += math.hypot(mv.x - px, mv.y - py)
            es[mv.kind] += mv.e
        px, py = mv.x, mv.y
    return lengths, es


def polygon(r_in, n):
    """Regular n-gon with the given inradius and a vertex at the bottom."""
    R = r_in / math.cos(math.pi / n)
    return [(R * math.cos(-math.pi / 2 + 2 * math.pi * i / n),
             R * math.sin(-math.pi / 2 + 2 * math.pi * i / n)) for i in range(n)]


def scanline_total(polys, spacing):
    """Total inside length of horizontal lines y = ymin + k*spacing (k>=1),
    crossing the even-odd region of the polygons. Mirrors the slicer's infill
    rule but is derived from polygon math alone."""
    ys = [p[1] for poly in polys for p in poly]
    ymin, ymax = min(ys), max(ys)
    total = 0.0
    y = ymin + spacing
    while y < ymax:
        xs = []
        for poly in polys:
            n = len(poly)
            for i in range(n):
                (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
                if (y1 - y) * (y2 - y) < 0:
                    xs.append(x1 + (x2 - x1) * (y - y1) / (y2 - y1))
        xs.sort()
        for a, b in zip(xs[0::2], xs[1::2]):
            total += b - a
        y += spacing
    return total


class Checker:
    def __init__(self):
        self.failures = []
        self.checks = 0

    def eq(self, name, got, want, tol):
        self.checks += 1
        if abs(got - want) > tol:
            self.failures.append(f"{name}: got {got!r}, want {want!r} (tol {tol})")

    def exact(self, name, got, want):
        self.checks += 1
        if got != want:
            self.failures.append(f"{name}: got {got!r}, want exactly {want!r}")


def regular_polygon_perimeter(r_in, n):
    return 2.0 * n * r_in * math.tan(math.pi / n)


def r_half_even(v):
    """Round to nearest integer, ties to even (the slicer's grid snap)."""
    return round(v)


def stl_vertices(path):
    """Bottom-cap rim vertices in file order, quantized to the um grid."""
    bs = open(path, "rb").read()
    n = struct.unpack_from("<I", bs, 80)[0]
    seen = []
    for t in range(n):
        base = 84 + t * 50
        x, y, z = struct.unpack_from("<3f", bs, base + 12)
        if z < 0.5 and z > -0.5:  # bottom vertices (z == 0)
            p = (r_half_even(x * 1000.0), r_half_even(y * 1000.0))
            if p != (0, 0) and p not in seen:
                seen.append(p)
    return sorted(seen, key=lambda q: math.atan2(q[1], q[0]))


def miter_inset(pts, d):
    """Miter inset toward the material (left of travel), grid-snapped.
    Mirrors the slicer formula on the same quantized inputs."""
    n = len(pts)
    axs, ays, bxs, bys = [], [], [], []
    for i in range(n):
        j = (i + 1) % n
        dx, dy = pts[j][0] - pts[i][0], pts[j][1] - pts[i][1]
        ln = math.hypot(dx, dy)
        nx, ny = -dy / ln, dx / ln
        axs.append(r_half_even(pts[i][0] + d * nx))
        ays.append(r_half_even(pts[i][1] + d * ny))
        bxs.append(r_half_even(pts[j][0] + d * nx))
        bys.append(r_half_even(pts[j][1] + d * ny))
    out = []
    for k in range(n):
        a = (k + n - 1) % n
        ux, uy = bxs[a] - axs[a], bys[a] - ays[a]
        vx, vy = bxs[k] - axs[k], bys[k] - ays[k]
        den = ux * vy - uy * vx
        if den == 0:
            out.append((axs[k], ays[k]))
            continue
        rx, ry = axs[k] - axs[a], ays[k] - ays[a]
        sf = (rx * vy - ry * vx) / den
        out.append((r_half_even(axs[a] + ux * sf), r_half_even(ays[a] + uy * sf)))
    return out


def poly_perimeter(pts):
    n = len(pts)
    return sum(math.dist(pts[i], pts[(i + 1) % n]) for i in range(n)) / 1000.0


def scanline_total_um(polys, spacing):
    ys = [p[1] for poly in polys for p in poly]
    ymin, ymax = min(ys), max(ys)
    total = 0.0
    y = ymin + spacing
    while y < ymax:
        xs = []
        for poly in polys:
            n = len(poly)
            for i in range(n):
                (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
                if (y1 - y) * (y2 - y) < 0:
                    xs.append(r_half_even(x1 + (x2 - x1) * (y - y1) / (y2 - y1)))
        xs.sort()
        for a, b in zip(xs[0::2], xs[1::2]):
            total += (b - a) / 1000.0
        y += spacing
    return total


def main():
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    gcode_path, fixture = sys.argv[1], sys.argv[2]
    layers = parse(gcode_path)
    c = Checker()
    seg = 96
    half_pi_n = math.cos(math.pi / seg)

    if fixture == "cube-20":
        c.exact("layer count", len(layers), 100)
        want = 4 * (20.0 - 2 * HALF)
        for i, moves in enumerate(layers):
            if not any(m.e > 0 for m in moves):
                c.failures.append(f"layer {i} has no extrusion")
                continue
            lengths, es = layer_facts(moves)
            c.eq(f"layer {i} perimeter length", lengths["OuterWall"], want, 1e-6)
            c.eq(f"layer {i} infill length", lengths["SparseInfill"], want, 1e-6)
            c.eq(f"layer {i} perimeter E", es["OuterWall"], want * E_PER_MM, 1e-4)
            c.eq(f"layer {i} infill E", es["SparseInfill"], want * E_PER_MM, 1e-4)
        ex = [m for moves in layers for m in moves if m.e > 0]
        c.eq("bbox xmin", min(m.x for m in ex), HALF, 1e-9)
        c.eq("bbox xmax", max(m.x for m in ex), 20.0 - HALF, 1e-9)
        c.eq("bbox ymin", min(m.y for m in ex), HALF, 1e-9)
        c.eq("bbox ymax", max(m.y for m in ex), 20.0 - HALF, 1e-9)
        want_ys = sorted(round(HALF + SPACING * k, 3) for k in range(1, 5))
        got_ys = sorted({round(m.y, 3) for m in layers[0] if m.kind == "SparseInfill" and m.e > 0})
        c.exact("infill line y positions", got_ys, want_ys)

    elif fixture in ("cylinder-o20h20", "washer-o40i16h10"):
        if len(sys.argv) != 4:
            sys.exit(f"{fixture} needs the fixture STL path as the third argument")
        rim = stl_vertices(sys.argv[3])
        c.exact("layer count", len(layers), 100 if fixture == "cylinder-o20h20" else 50)
        if fixture == "cylinder-o20h20":
            outer = rim
            loops_in = [miter_inset(outer, 210)]
        else:
            outer = [p for p in rim if math.hypot(p[0], p[1]) > 15000]
            hole = [p for p in rim if math.hypot(p[0], p[1]) < 15000]
            loops_in = [miter_inset(outer, 210), miter_inset(hole, -210)]
        per = sum(poly_perimeter(lp) for lp in loops_in)
        fill = scanline_total_um(loops_in, 4200)
        for i, moves in enumerate(layers):
            lengths, es = layer_facts(moves)
            c.eq(f"layer {i} perimeter length", lengths["OuterWall"], per, 1e-6)
            c.eq(f"layer {i} perimeter E", es["OuterWall"], per * E_PER_MM, 1e-3)
            c.eq(f"layer {i} infill length", lengths["SparseInfill"], fill, 1e-6)
            c.eq(f"layer {i} infill E", es["SparseInfill"], fill * E_PER_MM, 1e-3)
    else:
        sys.exit(f"unknown fixture {fixture!r}")

    print(f"{fixture}: {c.checks} checks, {len(c.failures)} failures")
    for f in c.failures[:20]:
        print("  FAIL", f)
    sys.exit(1 if c.failures else 0)


if __name__ == "__main__":
    main()
