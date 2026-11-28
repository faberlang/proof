"""Timed runs of the Python variants and of the Faber variants.

  bench.py py    --data DIR --out DIR [--variants numpy,mdanalysis,mdtraj,numba,numba_par] [--reps 3]
  bench.py faber --data DIR --out DIR --faber PATH --variant rust|clif|runner|metal [--reps 3]

Each variant writes OUT/<variant>.npz (rmsd, rg, contacts) for check.py and prints
`RESULT variant=.. analysis=rmsd|rg|contacts median_s=.. min_s=.. n=.. first_s=..` lines (and
`SETUP` lines for one-time costs kept out of the timed regions: trajectory wrap, jit compile).
Only the analysis is timed; the read of traj.f32 is its own line (`load`).
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time

import numpy as np

CUTOFF = 8.0
NC = 500


def timed(fn, reps):
    ts = []
    out = None
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t0)
    return out, ts


def report(variant, analysis, ts):
    print("RESULT variant=%s analysis=%s median_s=%.6f min_s=%.6f n=%d first_s=%.6f"
          % (variant, analysis, statistics.median(ts), min(ts), len(ts), ts[0]), flush=True)


def load(data):
    meta = json.load(open(os.path.join(data, "meta.json")))
    t0 = time.perf_counter()
    x = np.fromfile(os.path.join(data, "traj.f32"), dtype="<f4").reshape(meta["frames"], meta["atoms"], 3)
    print("SETUP variant=python what=np.fromfile seconds=%.4f" % (time.perf_counter() - t0), flush=True)
    return x, meta


# ---------------------------------------------------------------- natural NumPy
def numpy_rmsd(x):
    n = x.shape[1]
    ref = x[0].astype(np.float64)
    ref = ref - ref.mean(0)
    g_ref = (ref * ref).sum()
    out = np.empty(len(x))
    for f in range(len(x)):
        p = x[f].astype(np.float64)
        p = p - p.mean(0)
        h = p.T @ ref
        s = np.linalg.svd(h, compute_uv=False)
        if np.linalg.det(h) < 0:           # Kabsch reflection fix: the smallest singular value flips sign
            s[-1] = -s[-1]
        out[f] = np.sqrt(max((p * p).sum() + g_ref - 2.0 * s.sum(), 0.0) / n)
    return out


def numpy_rg(x):
    out = np.empty(len(x))
    for f in range(len(x)):
        p = x[f].astype(np.float64)
        p = p - p.mean(0)
        out[f] = np.sqrt((p * p).sum() / len(p))
    return out


def numpy_contacts(x):
    iu = np.triu_indices(NC, 1)
    counts = np.zeros(NC * (NC - 1) // 2, dtype=np.int64)
    for f in range(len(x)):
        c = x[f, :NC]                                   # float32, as stored
        d = c[:, None, :] - c[None, :, :]
        d2 = (d * d).sum(-1)
        counts += (d2[iu] <= np.float32(CUTOFF * CUTOFF))
    return counts


# ---------------------------------------------------------------- MDAnalysis
def mda_universe(x):
    import MDAnalysis as mda
    from MDAnalysis.coordinates.memory import MemoryReader
    u = mda.Universe.empty(x.shape[1], trajectory=True)
    u.load_new(x, format=MemoryReader)
    u.add_TopologyAttr("masses", np.ones(x.shape[1]))
    return u


def mda_rmsd(u):
    from MDAnalysis.analysis import rms
    r = rms.RMSD(u, u, select="all", ref_frame=0)
    r.run()
    return r.results.rmsd[:, 2].copy()


def mda_rg(u):
    return np.array([u.atoms.radius_of_gyration() for _ in u.trajectory])


def mda_contacts(u):
    from MDAnalysis.lib.distances import self_distance_array
    counts = np.zeros(NC * (NC - 1) // 2, dtype=np.int64)
    for ts in u.trajectory:
        counts += self_distance_array(ts.positions[:NC]) <= CUTOFF
    return counts


# ---------------------------------------------------------------- MDTraj
def mdtraj_traj(x):
    import mdtraj as md
    top = md.Topology()
    chain = top.add_chain()
    res = top.add_residue("ALA", chain)
    for _ in range(x.shape[1]):
        top.add_atom("CA", md.element.carbon, res)
    return md.Trajectory(x, top)      # same numbers; the "nm" label is irrelevant to RMSD / distances


def mdtraj_rmsd(t):
    import mdtraj as md
    return md.rmsd(t, t, frame=0).astype(np.float64)


def mdtraj_rg(t):
    import mdtraj as md
    return md.compute_rg(t, masses=np.ones(t.n_atoms)).astype(np.float64)


def mdtraj_contacts(t):
    import mdtraj as md
    sub = t.atom_slice(np.arange(NC))
    iu = np.triu_indices(NC, 1)
    pairs = np.stack(iu, 1)
    d = md.compute_distances(sub, pairs, periodic=False)
    return (d <= CUTOFF).sum(0).astype(np.int64)


# ---------------------------------------------------------------- Numba
def build_numba(parallel):
    import numba as nb

    @nb.njit(cache=False, fastmath=False)
    def qcp(sxx, sxy, sxz, syx, syy, syz, szx, szy, szz, e0, n):
        sxx2 = sxx * sxx; syy2 = syy * syy; szz2 = szz * szz
        sxy2 = sxy * sxy; syz2 = syz * syz; sxz2 = sxz * sxz
        syx2 = syx * syx; szy2 = szy * szy; szx2 = szx * szx
        syzszymsyyszz2 = 2.0 * (syz * szy - syy * szz)
        sxx2syy2szz2syz2szy2 = syy2 + szz2 - sxx2 + syz2 + szy2
        c2 = -2.0 * (sxx2 + syy2 + szz2 + sxy2 + syx2 + sxz2 + szx2 + syz2 + szy2)
        c1 = 8.0 * (sxx * syz * szy + syy * szx * sxz + szz * sxy * syx
                    - sxx * syy * szz - syz * szx * sxy - szy * syx * sxz)
        sxzpszx = sxz + szx; syzpszy = syz + szy; sxypsyx = sxy + syx
        syzmszy = syz - szy; sxzmszx = sxz - szx; sxymsyx = sxy - syx
        sxxpsyy = sxx + syy; sxxmsyy = sxx - syy
        sxy2sxz2syx2szx2 = sxy2 + sxz2 - syx2 - szx2
        c0 = (sxy2sxz2syx2szx2 * sxy2sxz2syx2szx2
              + (sxx2syy2szz2syz2szy2 + syzszymsyyszz2) * (sxx2syy2szz2syz2szy2 - syzszymsyyszz2)
              + (-sxzpszx * syzmszy + sxymsyx * (sxxmsyy - szz)) * (-sxzmszx * syzpszy + sxymsyx * (sxxmsyy + szz))
              + (-sxzpszx * syzpszy - sxypsyx * (sxxpsyy - szz)) * (-sxzmszx * syzmszy - sxypsyx * (sxxpsyy + szz))
              + (sxypsyx * syzpszy + sxzpszx * (sxxmsyy + szz)) * (-sxymsyx * syzmszy + sxzpszx * (sxxpsyy + szz))
              + (sxypsyx * syzmszy + sxzmszx * (sxxmsyy - szz)) * (-sxymsyx * syzpszy + sxzmszx * (sxxpsyy - szz)))
        lam = e0
        for _ in range(50):
            old = lam
            x2 = lam * lam
            b = (x2 + c2) * lam
            a = b + c1
            lam = lam - (a * lam + c0) / (2.0 * x2 * lam + b + a)
            if abs(lam - old) < 1e-11 * abs(lam):
                break
        v = 2.0 * (e0 - lam) / n
        return np.sqrt(v) if v > 0.0 else 0.0

    @nb.njit(parallel=parallel, fastmath=False)
    def rmsd(x):
        f, n, _ = x.shape
        rc = np.zeros(3)
        for i in range(n):
            for k in range(3):
                rc[k] += x[0, i, k]
        rc /= n
        ref = np.empty((n, 3))
        g1 = 0.0
        for i in range(n):
            for k in range(3):
                ref[i, k] = x[0, i, k] - rc[k]
                g1 += ref[i, k] * ref[i, k]
        out = np.empty(f)
        for t in nb.prange(f):
            c = np.zeros(3)
            for i in range(n):
                for k in range(3):
                    c[k] += x[t, i, k]
            c /= n
            s = np.zeros((3, 3))
            g2 = 0.0
            for i in range(n):
                p0 = x[t, i, 0] - c[0]; p1 = x[t, i, 1] - c[1]; p2 = x[t, i, 2] - c[2]
                g2 += p0 * p0 + p1 * p1 + p2 * p2
                for k in range(3):
                    s[0, k] += p0 * ref[i, k]
                    s[1, k] += p1 * ref[i, k]
                    s[2, k] += p2 * ref[i, k]
            out[t] = qcp(s[0, 0], s[0, 1], s[0, 2], s[1, 0], s[1, 1], s[1, 2],
                         s[2, 0], s[2, 1], s[2, 2], 0.5 * (g1 + g2), n)
        return out

    @nb.njit(parallel=parallel, fastmath=False)
    def rg(x):
        f, n, _ = x.shape
        out = np.empty(f)
        for t in nb.prange(f):
            c0 = 0.0; c1 = 0.0; c2 = 0.0
            for i in range(n):
                c0 += x[t, i, 0]; c1 += x[t, i, 1]; c2 += x[t, i, 2]
            c0 /= n; c1 /= n; c2 /= n
            s = 0.0
            for i in range(n):
                a = x[t, i, 0] - c0; b = x[t, i, 1] - c1; c = x[t, i, 2] - c2
                s += a * a + b * b + c * c
            out[t] = np.sqrt(s / n)
        return out

    @nb.njit(parallel=parallel, fastmath=False)
    def contacts(x, nc, cut2):
        f = x.shape[0]
        npair = nc * (nc - 1) // 2
        out = np.zeros(npair, dtype=np.int64)
        for i in nb.prange(nc - 1):
            base = i * nc - i * (i + 1) // 2 - i - 1      # index of pair (i, j) is base + j
            for j in range(i + 1, nc):
                cnt = 0
                for t in range(f):
                    dx = np.float64(x[t, i, 0]) - np.float64(x[t, j, 0])
                    dy = np.float64(x[t, i, 1]) - np.float64(x[t, j, 1])
                    dz = np.float64(x[t, i, 2]) - np.float64(x[t, j, 2])
                    if dx * dx + dy * dy + dz * dz <= cut2:
                        cnt += 1
                out[base + j] = cnt
        return out

    return rmsd, rg, contacts


def run_python(a):
    x, meta = load(a.data)
    os.makedirs(a.out, exist_ok=True)
    import zlib
    x_shared = x
    crc0 = zlib.crc32(x_shared)
    for variant in a.variants.split(","):
        res = {}
        # Every library gets its own copy: MDAnalysis' MemoryReader keeps a view of the array,
        # and a library that centres or converts in place would corrupt the next variant's input.
        x = x_shared.copy() if variant in ("mdanalysis", "mdtraj") else x_shared
        if variant == "numpy":
            res["rmsd"] = timed(lambda: numpy_rmsd(x), a.reps)
            res["rg"] = timed(lambda: numpy_rg(x), a.reps)
            res["contacts"] = timed(lambda: numpy_contacts(x), a.reps)
        elif variant == "mdanalysis":
            t0 = time.perf_counter()
            u = mda_universe(x)
            print("SETUP variant=mdanalysis what=Universe+MemoryReader seconds=%.4f" % (time.perf_counter() - t0), flush=True)
            res["rmsd"] = timed(lambda: mda_rmsd(u), a.reps)
            res["rg"] = timed(lambda: mda_rg(u), a.reps)
            res["contacts"] = timed(lambda: mda_contacts(u), a.reps)
        elif variant == "mdtraj":
            t0 = time.perf_counter()
            t = mdtraj_traj(x)
            print("SETUP variant=mdtraj what=Trajectory seconds=%.4f" % (time.perf_counter() - t0), flush=True)
            res["rmsd"] = timed(lambda: mdtraj_rmsd(t), a.reps)
            res["rg"] = timed(lambda: mdtraj_rg(t), a.reps)
            res["contacts"] = timed(lambda: mdtraj_contacts(t), a.reps)
        elif variant in ("numba", "numba_par"):
            t0 = time.perf_counter()
            rmsd, rg, contacts = build_numba(variant == "numba_par")
            rmsd(x[:2]); rg(x[:2]); contacts(x[:2], NC, CUTOFF * CUTOFF)      # jit compile on 2 frames
            print("SETUP variant=%s what=jit_compile seconds=%.4f" % (variant, time.perf_counter() - t0), flush=True)
            res["rmsd"] = timed(lambda: rmsd(x), a.reps)
            res["rg"] = timed(lambda: rg(x), a.reps)
            res["contacts"] = timed(lambda: contacts(x, NC, CUTOFF * CUTOFF), a.reps)
        else:
            raise SystemExit("unknown variant " + variant)
        for name in ("rmsd", "rg", "contacts"):
            report(variant, name, res[name][1])
        np.savez(os.path.join(a.out, variant + ".npz"), **{k: v[0] for k, v in res.items()})
        print("INTEGRITY variant=%s own_copy_unchanged=%s shared_unchanged=%s"
              % (variant, zlib.crc32(x) == crc0, zlib.crc32(x_shared) == crc0), flush=True)


# ---------------------------------------------------------------- Faber
FABER_ARGS = {
    "runner": lambda f, src, data: [f, "run", src, "--", data],
    "metal": lambda f, src, data: [f, "run", "--device", "metal", src, "--", data],
}


def run_faber(a):
    """The Faber program prints `time,<analysis>,<rep>,<seconds>` and `rmsd,..`, `rg,..`,
    `contact,..` lines; build time is not measured here (see README: build first, time the run)."""
    os.makedirs(a.out, exist_ok=True)
    argv = json.loads(a.argv)             # full command, with {DATA} substituted below
    argv = [s.replace("{DATA}", a.data).replace("{REPS}", str(a.reps)) for s in argv]
    t0 = time.perf_counter()
    done = subprocess.run(argv, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    open(os.path.join(a.out, a.variant + ".stdout"), "w").write(done.stdout)
    if done.returncode != 0:
        print("STATUS variant=%s state=failed exit=%d detail=%s" % (a.variant, done.returncode, done.stderr[-1500:].replace("\n", " | ")))
        raise SystemExit(1)
    times = {}
    rmsd, rg, cts = {}, {}, {}
    for line in done.stdout.splitlines():
        p = line.split(",")
        if p[0] == "time":
            times.setdefault(p[1], []).append(float(p[3]))
        elif p[0] == "rmsd":
            rmsd[int(p[1])] = float(p[2])
        elif p[0] == "rg":
            rg[int(p[1])] = float(p[2])
        elif p[0] == "contact":
            cts[(int(p[1]), int(p[2]))] = int(float(p[3]))
    print("SETUP variant=%s what=process_wall seconds=%.3f" % (a.variant, wall))
    for name, ts in times.items():
        if name == "load":
            print("SETUP variant=%s what=load seconds=%.4f" % (a.variant, ts[0]))
        else:
            report(a.variant, name, ts)
    iu = np.triu_indices(NC, 1)
    c = np.array([cts.get((int(i), int(j)), -1) for i, j in zip(*iu)], dtype=np.int64)
    np.savez(os.path.join(a.out, a.variant + ".npz"),
             rmsd=np.array([rmsd.get(i, np.nan) for i in range(len(rmsd))]),
             rg=np.array([rg.get(i, np.nan) for i in range(len(rg))]), contacts=c)
    print("STATUS variant=%s state=ok" % a.variant)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("py")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--variants", default="numpy,mdanalysis,mdtraj,numba,numba_par")
    p.add_argument("--reps", type=int, default=3)
    q = sub.add_parser("faber")
    q.add_argument("--data", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--variant", required=True)
    q.add_argument("--argv", required=True, help="JSON list: the command, with {DATA} and {REPS}")
    q.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    run_python(a) if a.mode == "py" else run_faber(a)


if __name__ == "__main__":
    main()
