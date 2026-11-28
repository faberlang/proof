"""Parametric performance fixtures for the cad-slicer spike (binary STL, mm).

Sphere and torus meshes sized by triangle count, generated on demand (a 1M-
triangle STL is 50 MB; hashes are recorded in RESULTS.md, files are not
committed). Spheres use a UV grid plus cap fans; tori use a major x minor
quad grid. All triangles wound outward.

  python3 make_perf_fixtures.py sphere 50000 out.stl
  python3 make_perf_fixtures.py torus 1000000 out.stl
"""
import math
import struct
import sys
from pathlib import Path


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
    data += b"cad-slicer perf fixture".ljust(80, b"\0")
    data += struct.pack("<I", len(tris))
    for a, b, c in tris:
        data += struct.pack("<3f", *normal(a, b, c))
        for v in (a, b, c):
            data += struct.pack("<3f", *v)
        data += struct.pack("<H", 0)
    Path(path).write_bytes(bytes(data))
    return len(tris)


def sphere(radius, want_tris):
    # rings x segments grid; choose rings so 2*rings*segments lands near want
    segments = max(8, int(math.sqrt(want_tris / 2.0)))
    rings = max(4, int(want_tris / (2.0 * segments)))
    tris = []
    def pt(i, j):
        theta = math.pi * i / rings            # 0..pi from +z pole
        phi = 2.0 * math.pi * j / segments
        return (radius * math.sin(theta) * math.cos(phi),
                radius * math.sin(theta) * math.sin(phi),
                radius * math.cos(theta))
    north = (0.0, 0.0, radius)
    south = (0.0, 0.0, -radius)
    for j in range(segments):
        # top cap fan (outward = +z): CCW seen from outside
        tris.append((north, pt(1, j), pt(1, j + 1)))
        tris.append((south, pt(rings - 1, j + 1), pt(rings - 1, j)))
    for i in range(1, rings - 1):
        for j in range(segments):
            a, b = pt(i, j), pt(i, j + 1)
            c, d = pt(i + 1, j + 1), pt(i + 1, j)
            tris.append((a, d, b))
            tris.append((b, d, c))
    return tris


def torus(major_r, minor_r, want_tris):
    major = max(8, int(math.sqrt(want_tris / 2.0)))
    minor = max(4, int(want_tris / (2.0 * major)))
    tris = []
    def pt(i, j):
        u = 2.0 * math.pi * i / major
        v = 2.0 * math.pi * j / minor
        cx, cz = major_r * math.cos(u), major_r * math.sin(u)
        return (cx + minor_r * math.cos(v) * math.cos(u),
                minor_r * math.sin(v),
                cz + minor_r * math.cos(v) * math.sin(u))
    for i in range(major):
        for j in range(minor):
            a, b = pt(i, j), pt(i, j + 1)
            c, d = pt(i + 1, j + 1), pt(i + 1, j)
            tris.append((a, b, d))
            tris.append((b, c, d))
    return tris


def signed_volume(tris):
    total = 0.0
    for a, b, c in tris:
        ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
        nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        total += (a[0] * nx + a[1] * ny + a[2] * nz) / 6.0
    return total


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    kind, want, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    if kind == "sphere":
        tris = sphere(30.0, want)      # 60 mm tall -> 300 layers at 0.2
    elif kind == "torus":
        tris = torus(20.0, 8.0, want)  # 56 mm tall -> 280 layers
    else:
        sys.exit(f"unknown kind {kind!r}")
    volume = signed_volume(tris)
    if volume < 0.0:
        sys.exit(f"inward winding: volume {volume}")
    count = pack_stl(tris, out)
    print(f"{out}: {count} triangles, volume {volume:.1f} mm^3")


if __name__ == "__main__":
    main()
