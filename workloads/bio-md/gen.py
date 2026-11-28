"""Generate the synthetic trajectory and the float64 reference. No downloads, seeded.

  python gen.py --out DIR [--atoms 5000] [--frames 2000] [--seed 20261028]

Writes DIR/traj.f32   raw little-endian float32, shape [frames, atoms, 3], C order (the file
                      every variant reads), and
       DIR/ref.npz    the float64 reference computed from those same float32 values:
                      rmsd[F], rg[F], contacts[ncontact*(ncontact-1)/2] (frame counts per pair,
                      pairs in np.triu_indices order), near[...] (frames within BAND of the
                      cutoff per pair), meta.
       DIR/meta.json

Model: a compact folded chain (3.8 A bonds, a persistent random walk reflected back into a
sphere), then every frame is an Ornstein-Uhlenbeck fluctuation of each atom about the folded
start (so the contacts near the 8 A cutoff open and close) under a slowly drifting rigid
rotation + translation (so the superposition is not a no-op). Frame 0 is the folded chain.
"""
import argparse
import json
import os

import numpy as np

CUTOFF = 8.0
NCONTACT = 500
BAND = 4e-6        # |d - cutoff| <= BAND: a pair-frame inside float32 rounding of the cutoff


def folded_chain(rng, n, bond=3.8, radius=32.0):
    x = np.zeros((n, 3))
    d = rng.normal(size=3)
    d /= np.linalg.norm(d)
    for i in range(1, n):
        d = d + 0.9 * rng.normal(size=3)
        d /= np.linalg.norm(d)
        step = x[i - 1] + bond * d
        r = np.linalg.norm(step)
        if r > radius:                      # reflect inward: turn the heading toward the centre
            d = -step / r + 0.3 * rng.normal(size=3)
            d /= np.linalg.norm(d)
            step = x[i - 1] + bond * d
        x[i] = step
    return x


def rotation(rng, angle):
    ax = rng.normal(size=3)
    ax /= np.linalg.norm(ax)
    k = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def make(rng, n, f):
    x0 = folded_chain(rng, n)
    x0 -= x0.mean(0)
    out = np.empty((f, n, 3), dtype=np.float32)
    dev = np.zeros((n, 3))
    rot = np.eye(3)
    shift = np.zeros(3)
    a, sigma = 0.97, 0.45          # OU: stationary std = sigma / sqrt(1 - a^2) ~ 1.85 A per axis
    for t in range(f):
        if t > 0:
            dev = a * dev + sigma * rng.normal(size=(n, 3))
            rot = rotation(rng, 0.02) @ rot
            shift = shift + 0.15 * rng.normal(size=3)
            pos = (x0 + dev) @ rot.T + shift
        else:
            pos = x0
        out[t] = pos.astype(np.float32)
    return out


def kabsch_rmsd(p, q):
    """RMSD of p onto q after optimal superposition, by SVD and explicit rotation (float64)."""
    p = p - p.mean(0)
    q = q - q.mean(0)
    u, _, vt = np.linalg.svd(p.T @ q)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1.0, 1.0, d]) @ vt
    diff = p @ r - q
    return float(np.sqrt((diff * diff).sum() / len(p)))


def reference(x):
    f, n, _ = x.shape
    ref0 = x[0].astype(np.float64)
    rmsd = np.array([kabsch_rmsd(x[t].astype(np.float64), ref0) for t in range(f)])
    rg = np.empty(f)
    for t in range(f):
        p = x[t].astype(np.float64)
        p = p - p.mean(0)
        rg[t] = np.sqrt((p * p).sum() / n)
    iu = np.triu_indices(NCONTACT, 1)
    counts = np.zeros(len(iu[0]), dtype=np.int64)
    near = np.zeros(len(iu[0]), dtype=np.int64)
    for t in range(f):
        c = x[t, :NCONTACT].astype(np.float64)
        d = np.sqrt(((c[iu[0]] - c[iu[1]]) ** 2).sum(1))
        counts += d <= CUTOFF
        near += np.abs(d - CUTOFF) <= BAND
    return rmsd, rg, counts, near


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--atoms", type=int, default=5000)
    ap.add_argument("--frames", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261028)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    x = make(rng, a.atoms, a.frames)
    x.astype("<f4").tofile(os.path.join(a.out, "traj.f32"))
    rmsd, rg, counts, near = reference(x)
    np.savez(os.path.join(a.out, "ref.npz"), rmsd=rmsd, rg=rg, contacts=counts, near=near)
    meta = dict(atoms=a.atoms, frames=a.frames, seed=a.seed, cutoff=CUTOFF, ncontact=NCONTACT,
                band=BAND, bytes=int(x.nbytes),
                contacts_mean_fraction=float(counts.mean() / a.frames),
                near_pairframes=int(near.sum()), rmsd_max=float(rmsd.max()),
                rg_min=float(rg.min()), rg_max=float(rg.max()))
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
