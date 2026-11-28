#!/usr/bin/env python3
"""Independent scalar binary64 oracle for the deterministic orbit workload.

This implementation intentionally uses Python scalar arithmetic and computes
field values from the analytic prescription. It imports neither NumPy/Numba
nor the Faber package and does not call the simulation's implementation.
"""
from __future__ import annotations

import math

STEPS = 1000
DT = 0.05


def field_value(i: int, j: int, component: int) -> float:
    r = 2.0 + i / 16.0
    z = -1.0 + j / 16.0
    if component == 0:
        return -0.3 * z / r
    if component == 1:
        return 3.0 / r
    return 0.3 * (r - 3.0) / r


def initial_state(particle: int, first_id: int) -> tuple[float, ...]:
    a = (particle % 16 + first_id % 16) % 16
    b = (particle % 101 + first_id % 101) % 101
    c = (particle % 103 + first_id % 103) % 103
    d = (particle % 107 + first_id % 107) % 107
    distance = 0.001 * (first_id // 17809936)
    if particle >= 17809936 - first_id % 17809936:
        distance += 0.001
    x = 2.15 + 1.7 * a / 15.0 + distance
    vx = 0.4 * ((b * 17 % 101) / 50.0 - 1.0)
    vy = 0.4 * (((c * 29 + 7) % 103) / 51.0 - 1.0)
    vz = 0.4 * (((d * 43 + 11) % 107) / 53.0 - 1.0)
    return x, 0.0, 0.0, vx, vy, vz


def interpolate(ir: int, iz: int, component: int, u: float, w: float) -> float:
    a = field_value(ir, iz, component) * (1.0 - u) + field_value(ir + 1, iz, component) * u
    b = field_value(ir, iz + 1, component) * (1.0 - u) + field_value(ir + 1, iz + 1, component) * u
    return a * (1.0 - w) + b * w


def integrate(particle: int, first_id: int) -> dict[str, float | int]:
    x, y, z, vx, vy, vz = initial_state(particle, first_id)
    initial_speed2 = vx * vx + vy * vy + vz * vz
    wall = 0.0
    steps = 0
    while steps < STEPS and wall <= 0.0:
        radius = math.sqrt(x * x + y * y)
        qr = min(max((radius - 2.0) * 16.0, 0.0), 32.0)
        qz = min(max((z + 1.0) * 16.0, 0.0), 32.0)
        i, j = min(int(qr), 31), min(int(qz), 31)
        u, w = qr - i, qz - j
        br = interpolate(i, j, 0, u, w)
        bp = interpolate(i, j, 1, u, w)
        bz = interpolate(i, j, 2, u, w)
        tx = (br * x / radius - bp * y / radius) * DT * 0.5
        ty = (br * y / radius + bp * x / radius) * DT * 0.5
        tz = bz * DT * 0.5
        scale = 2.0 / (1.0 + tx * tx + ty * ty + tz * tz)
        ax = vx + vy * tz - vz * ty
        ay = vy + vz * tx - vx * tz
        az = vz + vx * ty - vy * tx
        vx = vx + (ay * tz - az * ty) * scale
        vy = vy + (az * tx - ax * tz) * scale
        vz = vz + (ax * ty - ay * tx) * scale
        x += vx * DT
        y += vy * DT
        z += vz * DT
        steps += 1
        radius = math.sqrt(x * x + y * y)
        if (radius - 3.0) * (radius - 3.0) + z * z >= 1.0:
            if z >= 0.0:
                wall = 1.0 if radius >= 3.0 else 2.0
            else:
                wall = 3.0 if radius < 3.0 else 4.0
    energy_error = abs((vx * vx + vy * vy + vz * vz) / initial_speed2 - 1.0)
    return {"id": first_id + particle, "wall": wall, "steps": steps,
            "x": x, "y": y, "z": z, "vx": vx, "vy": vy, "vz": vz,
            "energy_error": energy_error}


def solve_samples(particles: int, first_id: int = 0) -> list[dict[str, float | int]]:
    if particles < 1 or first_id < 0 or first_id + particles > 1_000_000_000:
        raise ValueError("invalid particle interval")
    indices = sorted({q * (particles - 1) // 7 for q in range(8)})
    return [integrate(index, first_id) for index in indices]


def solve(particles: int, first_id: int = 0) -> dict:
    if particles < 1 or first_id < 0 or first_id + particles > 1_000_000_000:
        raise ValueError("invalid particle interval")
    walls = [0, 0, 0, 0, 0]
    max_energy_drift = 0.0
    total_steps = 0
    sample_indices = {q * (particles - 1) // 7 for q in range(8)}
    samples = []
    for particle in range(particles):
        result = integrate(particle, first_id)
        walls[int(result["wall"])] += 1
        max_energy_drift = max(max_energy_drift, float(result["energy_error"]))
        total_steps += int(result["steps"])
        if particle in sample_indices:
            samples.append(result)
    return {"particles": particles, "first_id": first_id,
            "m0": walls[0], "m1": walls[1], "m2": walls[2],
            "m3": walls[3], "m4": walls[4],
            "max_energy_drift": max_energy_drift,
            "energy_nan_count": 0, "total_steps": total_steps,
            "samples": samples}


if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser()
    parser.add_argument("particles", type=int)
    parser.add_argument("first_id", type=int, nargs="?", default=0)
    args = parser.parse_args()
    print(json.dumps(solve(args.particles, args.first_id), sort_keys=True))
