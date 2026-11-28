"""Deterministic correctness fixtures for the cad-slicer spike (binary STL, mm).

Four fixtures:
  cube-20.stl            20 mm cube, origin corner, z 0..20      — analytic ground truth
  cylinder-o20h20.stl    diameter 20, height 20, z 0..20         — circles, contour chaining
  washer-o40i16h10.stl   outer d40, bore d16, height 10, z 0..10 — through-hole, polygon nesting
  tilt-cylinder-30.stl   d20 h20 cylinder tilted 30 deg about Y  — non-axis-aligned curves

All triangles are wound counter-clockwise viewed from outside (right-hand
outward normals), the convention binary STL carries and slicers rely on.
Slicing planes sample layer midpoints: z_k = (k + 0.5) * 0.2 mm.

Usage: python3 make_fixtures.py [outdir]
"""
import math
import struct
import sys
from pathlib import Path

SEG = 96  # circle resolution for curved fixtures


def normal(a, b, c):
    ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
    length = math.sqrt(nx * nx + ny * ny + nz * nz)
    if length == 0.0:
        return 0.0, 0.0, 0.0
    return nx / length, ny / length, nz / length


def pack_stl(tris, path):
    data = bytearray()
    data += b"cad-slicer fixture v1 (deterministic)".ljust(80, b"\0")
    data += struct.pack("<I", len(tris))
    for a, b, c in tris:
        data += struct.pack("<3f", *normal(a, b, c))
        for v in (a, b, c):
            data += struct.pack("<3f", *v)
        data += struct.pack("<H", 0)
    path.write_bytes(bytes(data))
    return len(tris)


def cube(size):
    s = float(size)
    v = [(x, y, z) for z in (0.0, s) for y in (0.0, s) for x in (0.0, s)]
    # indices: bit x=1, y=2, z=4
    def idx(x, y, z):
        return x + 2 * y + 4 * z
    faces = [
        # each face wound so the right-hand normal points outward (u x w)
        (idx(0, 0, 0), idx(0, 1, 0), idx(1, 1, 0)), (idx(0, 0, 0), idx(1, 1, 0), idx(1, 0, 0)),  # bottom (-z)
        (idx(0, 0, 1), idx(1, 0, 1), idx(1, 1, 1)), (idx(0, 0, 1), idx(1, 1, 1), idx(0, 1, 1)),  # top (+z)
        (idx(0, 0, 0), idx(1, 0, 0), idx(1, 0, 1)), (idx(0, 0, 0), idx(1, 0, 1), idx(0, 0, 1)),  # front (-y)
        (idx(0, 1, 0), idx(0, 1, 1), idx(1, 1, 1)), (idx(0, 1, 0), idx(1, 1, 1), idx(1, 1, 0)),  # back (+y)
        (idx(0, 0, 0), idx(0, 0, 1), idx(0, 1, 1)), (idx(0, 0, 0), idx(0, 1, 1), idx(0, 1, 0)),  # left (-x)
        (idx(1, 0, 0), idx(1, 1, 0), idx(1, 1, 1)), (idx(1, 0, 0), idx(1, 1, 1), idx(1, 0, 1)),  # right (+x)
    ]
    return [(v[i], v[j], v[k]) for i, j, k in faces]


def signed_volume(tris):
    """Positive when the closed surface is wound outward (divergence theorem)."""
    total = 0.0
    for a, b, c in tris:
        ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
        nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        total += (a[0] * nx + a[1] * ny + a[2] * nz) / 6.0
    return total


def circle(r, z, n=SEG, start=0.0):
    return [(r * math.cos(2.0 * math.pi * (i + start) / n),
             r * math.sin(2.0 * math.pi * (i + start) / n), z) for i in range(n)]


def cylinder(radius, height, n=SEG):
    tris = []
    bot = circle(radius, 0.0, n)
    top = circle(radius, height, n)
    for i in range(n):
        j = (i + 1) % n
        # side quad, outward CCW: bottom i, bottom j, top j / bottom i, top j, top i
        tris.append((bot[i], bot[j], top[j]))
        tris.append((bot[i], top[j], top[i]))
        # bottom cap: fan CCW seen from below (-z outside) -> reversed order
        tris.append(((0.0, 0.0, 0.0), bot[j], bot[i]))
        # top cap: fan CCW seen from above
        tris.append(((0.0, 0.0, height), top[i], top[j]))
    return tris


def washer(outer_r, inner_r, height, n=SEG):
    tris = []
    obot, otop = circle(outer_r, 0.0, n), circle(outer_r, height, n)
    ibot, itop = circle(inner_r, 0.0, n), circle(inner_r, height, n)
    for i in range(n):
        j = (i + 1) % n
        tris.append((obot[i], obot[j], otop[j]))
        tris.append((obot[i], otop[j], otop[i]))
        tris.append((ibot[i], itop[j], ibot[j]))   # inner wall faces inward: reversed winding
        tris.append((ibot[i], itop[i], itop[j]))
        tris.append((obot[i], ibot[i], ibot[j]))   # bottom annulus, seen from below
        tris.append((obot[i], ibot[j], obot[j]))
        tris.append((otop[i], otop[j], itop[j]))   # top annulus, seen from above
        tris.append((otop[i], itop[j], itop[i]))
    return tris


def rotate_y(tris, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    def rot(p):
        return (c * p[0] + s * p[2], p[1], -s * p[0] + c * p[2])
    return [(rot(a_), rot(b_), rot(c_)) for a_, b_, c_ in tris]


def main():
    outdir = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    outdir.mkdir(parents=True, exist_ok=True)
    made = [
        ("cube-20.stl", cube(20.0)),
        ("cylinder-o20h20.stl", cylinder(10.0, 20.0)),
        ("washer-o40i16h10.stl", washer(20.0, 8.0, 10.0)),
        ("tilt-cylinder-30.stl", rotate_y(cylinder(10.0, 20.0), 30.0)),
    ]
    for name, tris in made:
        tris = [tuple(t) for t in tris]
        volume = signed_volume(tris)
        if volume < 0.0:
            raise SystemExit(f"{name}: negative signed volume {volume}: inward winding")
        count = pack_stl(tris, outdir / name)
        print(f"{name}: {count} triangles, volume {volume:.3f}")


if __name__ == "__main__":
    main()
