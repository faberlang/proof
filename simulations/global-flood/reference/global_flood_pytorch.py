#!/usr/bin/env python3
"""Cleaned PyTorch GPU (f64, eager + torch.compile) baseline for global-flood (v1.33.0 suite).

Fixes from Review #1/#2:
  - Deleted the 3 unused clones (`bed`, `sill_x`, `sill_y`) that inflated setup VRAM.
  - Compiles the full step (`full_step`) per static rung shape (no `dynamic=True` penalty).
  - Computes CFL-stable `dt` per rung (CFL=0.4, wave speed sqrt(g*H), capped at DT_MAX=60s)
    so C1024..C8192 remain numerically stable (`mass_ppb = 0`).
  - N repetitions with median / min / max reporting for both GPU event time and wall time,
    plus optional JSON output.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time

import torch

G = 9.81
CFL = 0.4
DT_MAX = 60.0
H_DRY = 0.01
MANNING = 0.025
R_EARTH = 6371000.0
OMEGA0 = 0.000072921
DEPTH = 4000.0
GHOST = 2
POLE_LAT = -13.5
POLE_LON = 32.0
FLIP_DURATION = 24.0 * 3600.0
FLIP_CORE = FLIP_DURATION / 3.0
GAMMA = 1.0 + 0.3019 - 0.6078

FACES = [
    ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0)),
    ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)),
]


def _flip_profile():
    rad = math.pi / 180.0
    clat = math.cos(POLE_LAT * rad)
    px = clat * math.cos(POLE_LON * rad)
    py = clat * math.sin(POLE_LON * rad)
    ln = math.sqrt(py * py + px * px)
    axis = (py / ln, -px / ln, 0.0)
    angle = math.pi / 2.0 - POLE_LAT * rad
    delta = min(math.pi * FLIP_CORE / (2.0 * FLIP_DURATION), math.pi / 2.0 - 1e-6)
    power = max(0.5, -math.log(2.0) / (2.0 * math.log(math.cos(delta))))
    n = 4000
    integral = sum(math.sin(math.pi * ((i + 0.5) / n)) ** (2.0 * power) for i in range(n))
    kappa = angle / (integral * FLIP_DURATION / n)
    return axis, power, kappa


AXIS, POWER, KAPPA = _flip_profile()


def _dot3(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross3(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _frame_vecs(t, dt, theta, theta_rate):
    def rate(ts):
        if ts <= 0.0 or ts >= FLIP_DURATION:
            return 0.0
        return KAPPA * math.sin(math.pi * ts / FLIP_DURATION) ** (2.0 * POWER)

    def accel(ts):
        if ts <= 0.0 or ts >= FLIP_DURATION:
            return 0.0
        x = math.pi * ts / FLIP_DURATION
        p = 2.0 * POWER
        return KAPPA * p * (math.sin(x) ** (p - 1.0)) * math.cos(x) * math.pi / FLIP_DURATION

    def spin(th):
        c, s = math.cos(-th), math.sin(-th)
        v = (0.0, 0.0, 1.0)
        cr = _cross3(AXIS, v)
        d = _dot3(AXIS, v)
        return tuple(v[k] * c + cr[k] * s + AXIS[k] * d * (1.0 - c) for k in range(3))

    r0 = rate(t)
    r1 = rate(t + dt)
    th1 = theta + 0.5 * dt * (r0 + r1)
    s0, s1 = spin(theta), spin(th1)
    om_s = tuple(s0[k] * OMEGA0 + AXIS[k] * r0 for k in range(3))
    om_e = tuple(s1[k] * OMEGA0 + AXIS[k] * r1 for k in range(3))
    a0, a1 = accel(t), accel(t + dt)
    cs0, cs1 = _cross3(s0, AXIS), _cross3(s1, AXIS)
    al_s = tuple(AXIS[k] * a0 + cs0[k] * (r0 * OMEGA0) for k in range(3))
    al_e = tuple(AXIS[k] * a1 + cs1[k] * (r1 * OMEGA0) for k in range(3))
    return om_s, om_e, al_s, al_e, th1, r1


def mc_torch(dl: torch.Tensor, dr: torch.Tensor) -> torch.Tensor:
    same = (dl * dr) > 0.0
    m = torch.minimum(torch.minimum(2.0 * dl.abs(), 2.0 * dr.abs()), 0.5 * (dl + dr).abs())
    return torch.where(same, torch.copysign(m, dl), torch.zeros_like(dl))


def pad2d(t: torch.Tensor, left: int, right: int, top: int, bottom: int) -> torch.Tensor:
    return torch.nn.functional.pad(t.unsqueeze(0).unsqueeze(0), (left, right, top, bottom), mode="replicate").squeeze(0).squeeze(0)


def flux_axis(h, qx, qy, qz, bed, sill, nvx, nvy, nvz, flen, dim: int):
    if dim == 1:
        pad_h = pad2d(h, 2, 1, 0, 0)
        pad_b = pad2d(bed, 2, 1, 0, 0)
        pad_qx = pad2d(qx, 2, 1, 0, 0)
        pad_qy = pad2d(qy, 2, 1, 0, 0)
        pad_qz = pad2d(qz, 2, 1, 0, 0)
        ha, hb, hc, hd = pad_h[:, :-3], pad_h[:, 1:-2], pad_h[:, 2:-1], pad_h[:, 3:]
        ba, bb, bc, bd = pad_b[:, :-3], pad_b[:, 1:-2], pad_b[:, 2:-1], pad_b[:, 3:]
        qxa, qxb, qxc, qxd = pad_qx[:, :-3], pad_qx[:, 1:-2], pad_qx[:, 2:-1], pad_qx[:, 3:]
        qya, qyb, qyc, qyd = pad_qy[:, :-3], pad_qy[:, 1:-2], pad_qy[:, 2:-1], pad_qy[:, 3:]
        qza, qzb, qzc, qzd = pad_qz[:, :-3], pad_qz[:, 1:-2], pad_qz[:, 2:-1], pad_qz[:, 3:]
    else:
        pad_h = pad2d(h, 0, 0, 2, 1)
        pad_b = pad2d(bed, 0, 0, 2, 1)
        pad_qx = pad2d(qx, 0, 0, 2, 1)
        pad_qy = pad2d(qy, 0, 0, 2, 1)
        pad_qz = pad2d(qz, 0, 0, 2, 1)
        ha, hb, hc, hd = pad_h[:-3, :], pad_h[1:-2, :], pad_h[2:-1, :], pad_h[3:, :]
        ba, bb, bc, bd = pad_b[:-3, :], pad_b[1:-2, :], pad_b[2:-1, :], pad_b[3:, :]
        qxa, qxb, qxc, qxd = pad_qx[:-3, :], pad_qx[1:-2, :], pad_qx[2:-1, :], pad_qx[3:, :]
        qya, qyb, qyc, qyd = pad_qy[:-3, :], pad_qy[1:-2, :], pad_qy[2:-1, :], pad_qy[3:, :]
        qza, qzb, qzc, qzd = pad_qz[:-3, :], pad_qz[1:-2, :], pad_qz[2:-1, :], pad_qz[3:, :]

    ea, eb, ec, ed = ha + ba, hb + bb, hc + bc, hd + bd
    inva = torch.where(ha < H_DRY, 0.0, 1.0 / ha.clamp(min=H_DRY))
    invb = torch.where(hb < H_DRY, 0.0, 1.0 / hb.clamp(min=H_DRY))
    invc = torch.where(hc < H_DRY, 0.0, 1.0 / hc.clamp(min=H_DRY))
    invd = torch.where(hd < H_DRY, 0.0, 1.0 / hd.clamp(min=H_DRY))
    uax, ubx, ucx, udx = qxa * inva, qxb * invb, qxc * invc, qxd * invd
    uay, uby, ucy, udy = qya * inva, qyb * invb, qyc * invc, qyd * invd
    uaz, ubz, ucz, udz = qza * inva, qzb * invb, qzc * invc, qzd * invd

    wet_l = (ha > H_DRY) & (hb > H_DRY) & (hc > H_DRY)
    wet_r = (hb > H_DRY) & (hc > H_DRY) & (hd > H_DRY)
    sh_l = torch.where(wet_l, mc_torch(hb - ha, hc - hb), 0.0)
    se_l = torch.where(wet_l, mc_torch(eb - ea, ec - eb), 0.0)
    sux_l = torch.where(wet_l, mc_torch(ubx - uax, ucx - ubx), 0.0)
    suy_l = torch.where(wet_l, mc_torch(uby - uay, ucy - uby), 0.0)
    suz_l = torch.where(wet_l, mc_torch(ubz - uaz, ucz - ubz), 0.0)

    sh_r = torch.where(wet_r, mc_torch(hc - hb, hd - hc), 0.0)
    se_r = torch.where(wet_r, mc_torch(ec - eb, ed - ec), 0.0)
    sux_r = torch.where(wet_r, mc_torch(ucx - ubx, udx - ucx), 0.0)
    suy_r = torch.where(wet_r, mc_torch(ucy - uby, udy - ucy), 0.0)
    suz_r = torch.where(wet_r, mc_torch(ucz - ubz, udz - ucz), 0.0)

    hl = hb + 0.5 * sh_l
    zl = eb + 0.5 * se_l - hl
    hr = hc - 0.5 * sh_r
    zr = ec - 0.5 * se_r - hr
    ulx, uly, ulz = ubx + 0.5 * sux_l, uby + 0.5 * suy_l, ubz + 0.5 * suz_l
    urx, ury, urz = ucx - 0.5 * sux_r, ucy - 0.5 * suy_r, ucz - 0.5 * suz_r

    hls = torch.where(hb < H_DRY, 0.0, (hl + zl - sill).clamp(min=0.0))
    hrs = torch.where(hc < H_DRY, 0.0, (hr + zr - sill).clamp(min=0.0))
    unl = ulx * nvx + uly * nvy + ulz * nvz
    unr = urx * nvx + ury * nvy + urz * nvz

    cl = torch.sqrt(G * hls)
    cr = torch.sqrt(G * hrs)
    sl = torch.where(hls <= 0.0, unr - 2.0 * cr, torch.where(hrs <= 0.0, unl - cl, torch.minimum(unl - cl, unr - cr)))
    sr = torch.where(hrs <= 0.0, unl + 2.0 * cl, torch.where(hls <= 0.0, unr + cr, torch.maximum(unl + cl, unr + cr)))
    inv_ds = torch.where((sl < 0.0) & (sr > 0.0), 1.0 / (sr - sl).clamp(min=1e-30), 0.0)

    ml, mr = hls * unl, hrs * unr
    pxl, pxr = 0.5 * G * hls * hls, 0.5 * G * hrs * hrs

    def hll(fl, fr, ulv, urv):
        mid = (fl * sr - fr * sl + (urv - ulv) * (sl * sr)) * inv_ds
        return torch.where(sl >= 0.0, fl, torch.where(sr <= 0.0, fr, mid))

    active = (hls > 0.0) | (hrs > 0.0)
    fm = torch.where(active, flen * hll(ml, mr, hls, hrs), 0.0)
    fqx = torch.where(active, flen * hll(ml * ulx + pxl * nvx, mr * urx + pxr * nvx, hls * ulx, hrs * urx), 0.0)
    fqy = torch.where(active, flen * hll(ml * uly + pxl * nvy, mr * ury + pxr * nvy, hls * uly, hrs * uly), 0.0)
    fqz = torch.where(active, flen * hll(ml * ulz + pxl * nvz, mr * urz + pxr * nvz, hls * ulz, hrs * ulz), 0.0)
    pl = flen * 0.5 * G * (hl * hl - hls * hls)
    pr = flen * 0.5 * G * (hr * hr - hrs * hrs)
    return fm, fqx, fqy, fqz, pl, pr


def build_grid(n: int, dev: torch.device):
    p = n + 2 * GHOST
    rows, cols = 6 * p, p
    delta = math.pi / (2.0 * n)
    ri = torch.arange(rows, device=dev, dtype=torch.int64)[:, None]
    ci = torch.arange(cols, device=dev, dtype=torch.int64)[None, :]
    f = (ri // p).expand(rows, cols)
    lr = (ri - f * p - GHOST).expand(rows, cols)
    lc = (ci - GHOST).expand(rows, cols)

    cf = torch.tensor([x[0] for x in FACES], device=dev, dtype=torch.float64)
    af = torch.tensor([x[1] for x in FACES], device=dev, dtype=torch.float64)
    bf = torch.tensor([x[2] for x in FACES], device=dev, dtype=torch.float64)
    cfx, cfy, cfz = cf[f, 0], cf[f, 1], cf[f, 2]
    afx, afy, afz = af[f, 0], af[f, 1], af[f, 2]
    bfx, bfy, bfz = bf[f, 0], bf[f, 1], bf[f, 2]

    def pt(ga, gb):
        vx = cfx + ga * afx + gb * bfx
        vy = cfy + ga * afy + gb * bfy
        vz = cfz + ga * afz + gb * bfz
        inv = torch.rsqrt(vx * vx + vy * vy + vz * vz)
        return vx * inv, vy * inv, vz * inv

    def arc(ax, ay, az, bx, by, bz):
        cx, cy, cz = ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx
        return torch.atan2(torch.sqrt(cx * cx + cy * cy + cz * cz), ax * bx + ay * by + az * bz)

    def sigma(x, y):
        return torch.atan((x * y) / torch.sqrt(1.0 + x * x + y * y))

    gx = torch.tan(-math.pi / 4.0 + (lc.to(torch.float64) + 0.5) * delta)
    gy = torch.tan(-math.pi / 4.0 + (lr.to(torch.float64) + 0.5) * delta)
    nx, ny, nz = pt(gx, gy)

    x1 = torch.tan(-math.pi / 4.0 + lc.to(torch.float64) * delta)
    x2 = torch.tan(-math.pi / 4.0 + (lc.to(torch.float64) + 1.0) * delta)
    y1 = torch.tan(-math.pi / 4.0 + lr.to(torch.float64) * delta)
    y2 = torch.tan(-math.pi / 4.0 + (lr.to(torch.float64) + 1.0) * delta)
    interior = (lr >= 0) & (lr < n) & (lc >= 0) & (lc < n)
    area = torch.where(interior, (R_EARTH * R_EARTH) * (sigma(x2, y2) - sigma(x1, y2) - sigma(x2, y1) + sigma(x1, y1)), 0.0)
    p00, p10, p01, p11 = pt(x1, y1), pt(x2, y1), pt(x1, y2), pt(x2, y2)
    w_len, e_len, s_len, n_len = arc(*p00, *p01), arc(*p10, *p11), arc(*p00, *p10), arc(*p01, *p11)
    longest = R_EARTH * torch.maximum(torch.maximum(w_len, e_len), torch.maximum(s_len, n_len))
    inv_ds = torch.where(interior, longest / area.clamp(min=1e-30), 0.0)

    valid_x = (lr >= 0) & (lr < n) & (lc >= 0) & (lc <= n)
    cx = p00[1] * p01[2] - p00[2] * p01[1]
    cy = p00[2] * p01[0] - p00[0] * p01[2]
    cz = p00[0] * p01[1] - p00[1] * p01[0]
    cinv = torch.rsqrt((cx * cx + cy * cy + cz * cz).clamp(min=1e-30))
    cx, cy, cz = cx * cinv, cy * cinv, cz * cinv
    flip_x = (cx * afx + cy * afy + cz * afz) < 0.0
    xnx = torch.where(valid_x, torch.where(flip_x, -cx, cx), 0.0)
    xny = torch.where(valid_x, torch.where(flip_x, -cy, cy), 0.0)
    xnz = torch.where(valid_x, torch.where(flip_x, -cz, cz), 0.0)
    xlen = torch.where(valid_x, R_EARTH * w_len, 0.0)

    valid_y = (lc >= 0) & (lc < n) & (lr >= 0) & (lr <= n)
    cyx = p00[1] * p10[2] - p00[2] * p10[1]
    cyy = p00[2] * p10[0] - p00[0] * p10[2]
    cyz = p00[0] * p10[1] - p00[1] * p10[0]
    cyinv = torch.rsqrt((cyx * cyx + cyy * cyy + cyz * cyz).clamp(min=1e-30))
    cyx, cyy, cyz = cyx * cyinv, cyy * cyinv, cyz * cyinv
    flip_y = (cyx * bfx + cyy * bfy + cyz * bfz) < 0.0
    ynx = torch.where(valid_y, torch.where(flip_y, -cyx, cyx), 0.0)
    yny = torch.where(valid_y, torch.where(flip_y, -cyy, cyy), 0.0)
    ynz = torch.where(valid_y, torch.where(flip_y, -cyz, cyz), 0.0)
    ylen = torch.where(valid_y, R_EARTH * s_len, 0.0)

    row_out = (lr < 0) | (lr >= n)
    col_out = (lc < 0) | (lc >= n)
    edge_ghost = row_out ^ col_out
    ax, ay, az = nx.abs(), ny.abs(), nz.abs()
    owner = torch.where(
        (ax >= ay) & (ax >= az),
        torch.where(nx > 0.0, 0, 2),
        torch.where(ay >= az, torch.where(ny > 0.0, 1, 3), torch.where(nz > 0.0, 4, 5)),
    )
    od = nx * cf[owner, 0] + ny * cf[owner, 1] + nz * cf[owner, 2]
    oxa = (nx * af[owner, 0] + ny * af[owner, 1] + nz * af[owner, 2]) / od.clamp(min=1e-30)
    oyb = (nx * bf[owner, 0] + ny * bf[owner, 1] + nz * bf[owner, 2]) / od.clamp(min=1e-30)
    src_r = torch.where(edge_ghost, owner * p + GHOST + torch.floor((torch.atan(oyb) + math.pi / 4.0) / delta).to(torch.int64).clamp(0, n - 1), ri.expand(rows, cols))
    src_c = torch.where(edge_ghost, GHOST + torch.floor((torch.atan(oxa) + math.pi / 4.0) / delta).to(torch.int64).clamp(0, n - 1), ci.expand(rows, cols))
    src_flat = (src_r * cols + src_c).reshape(-1)
    max_inv_ds = float(inv_ds.max().item())
    return {
        "n": n, "p": p, "rows": rows, "cols": cols, "max_inv_ds": max_inv_ds,
        "nx": nx, "ny": ny, "nz": nz, "area": area,
        "xnx": xnx, "xny": xny, "xnz": xnz, "xlen": xlen,
        "ynx": ynx, "yny": yny, "ynz": ynz, "ylen": ylen,
        "interior": interior, "src_flat": src_flat,
    }


def rotate_half(h, qx, qy, qz, nx, ny, nz, interior, src_flat, om0: float, om1: float, om2: float, dt: float):
    th = (om0 * nx + om1 * ny + om2 * nz) * dt
    cth, sth = torch.cos(th), torch.sin(th)
    crx, cry, crz = ny * qz - nz * qy, nz * qx - nx * qz, nx * qy - ny * qx
    rx = qx * cth - crx * sth
    ry = qy * cth - cry * sth
    rz = qz * cth - crz * sth
    dd = rx * nx + ry * ny + rz * nz
    ox = torch.where(interior, rx - dd * nx, qx)
    oy = torch.where(interior, ry - dd * ny, qy)
    oz = torch.where(interior, rz - dd * nz, qz)
    oh = h.reshape(-1)[src_flat].view_as(h)
    ox = ox.reshape(-1)[src_flat].view_as(h)
    oy = oy.reshape(-1)[src_flat].view_as(h)
    oz = oz.reshape(-1)[src_flat].view_as(h)
    return oh, ox, oy, oz


def rk_stage(base_h, base_qx, base_qy, base_qz, h, qx, qy, qz, bed, sill_x, sill_y,
             nx, ny, nz, area, xnx, xny, xnz, xlen, ynx, yny, ynz, ylen,
             interior, src_flat, a0: float, a1: float, stage2: bool, al0: float, al1: float, al2: float, dt: float):
    xfm, xfqx, xfqy, xfqz, xpl, xpr = flux_axis(h, qx, qy, qz, bed, sill_x, xnx, xny, xnz, xlen, dim=1)
    yfm, yfqx, yfqy, yfqz, ypl, ypr = flux_axis(h, qx, qy, qz, bed, sill_y, ynx, yny, ynz, ylen, dim=0)

    h_pad_x = pad2d(h, 1, 1, 0, 0)
    b_pad_x = pad2d(bed, 1, 1, 0, 0)
    hW, hE = h_pad_x[:, :-2], h_pad_x[:, 2:]
    bW, bE = b_pad_x[:, :-2], b_pad_x[:, 2:]
    h_pad_y = pad2d(h, 0, 0, 1, 1)
    b_pad_y = pad2d(bed, 0, 0, 1, 1)
    hS, hN = h_pad_y[:-2, :], h_pad_y[2:, :]
    bS, bN = b_pad_y[:-2, :], b_pad_y[2:, :]

    e0 = h + bed
    wet_x = (hW > H_DRY) & (h > H_DRY) & (hE > H_DRY)
    wet_y = (hS > H_DRY) & (h > H_DRY) & (hN > H_DRY)
    sx = torch.where(wet_x, mc_torch(h - hW, hE - h), 0.0)
    se_x = torch.where(wet_x, mc_torch(e0 - (hW + bW), (hE + bE) - e0), 0.0)
    sy = torch.where(wet_y, mc_torch(h - hS, hN - h), 0.0)
    se_y = torch.where(wet_y, mc_torch(e0 - (hS + bS), (hN + bN) - e0), 0.0)
    hfw, hfe = h - 0.5 * sx, h + 0.5 * sx
    hfs, hfn = h - 0.5 * sy, h + 0.5 * sy

    def shift_p1(t, dim):
        return pad2d(t[:, 1:], 0, 1, 0, 0) if dim == 1 else pad2d(t[1:, :], 0, 0, 0, 1)

    xfm_e, xfqx_e, xfqy_e, xfqz_e, xpl_e = shift_p1(xfm, 1), shift_p1(xfqx, 1), shift_p1(xfqy, 1), shift_p1(xfqz, 1), shift_p1(xpl, 1)
    yfm_n, yfqx_n, yfqy_n, yfqz_n, ypl_n = shift_p1(yfm, 0), shift_p1(yfqx, 0), shift_p1(yfqy, 0), shift_p1(yfqz, 0), shift_p1(ypl, 0)
    xnx_e, xny_e, xnz_e, xlen_e = shift_p1(xnx, 1), shift_p1(xny, 1), shift_p1(xnz, 1), shift_p1(xlen, 1)
    ynx_n, yny_n, ynz_n, ylen_n = shift_p1(ynx, 0), shift_p1(yny, 0), shift_p1(ynz, 0), shift_p1(ylen, 0)

    pgw, pge = 0.5 * G * hfw * hfw * xlen, 0.5 * G * hfe * hfe * xlen_e
    pgs, pgn = 0.5 * G * hfs * hfs * ylen, 0.5 * G * hfn * hfn * ylen_n
    sd_x = G * 0.5 * (hfw + hfe) * se_x
    sd_y = G * 0.5 * (hfs + hfn) * se_y
    mass_rhs = xfm + yfm - xfm_e - yfm_n

    eul = torch.where(h >= H_DRY, h, 0.0) * (-R_EARTH) * area
    efx = al1 * nz - al2 * ny
    efy = al2 * nx - al0 * nz
    efz = al0 * ny - al1 * nx

    rx = (xfqx + xpr * xnx - xfqx_e - xpl_e * xnx_e + yfqx + ypr * ynx - yfqx_n - ypl_n * ynx_n
          + pge * xnx_e - pgw * xnx + pgn * ynx_n - pgs * ynx
          - sd_x * 0.5 * (xlen_e * xnx_e + xlen * xnx) - sd_y * 0.5 * (ylen_n * ynx_n + ylen * ynx) + eul * efx)
    ry = (xfqy + xpr * xny - xfqy_e - xpl_e * xny_e + yfqy + ypr * yny - yfqy_n - ypl_n * yny_n
          + pge * xny_e - pgw * xny + pgn * yny_n - pgs * yny
          - sd_x * 0.5 * (xlen_e * xny_e + xlen * xny) - sd_y * 0.5 * (ylen_n * yny_n + ylen * yny) + eul * efy)
    rz = (xfqz + xpr * xnz - xfqz_e - xpl_e * xnz_e + yfqz + ypr * ynz - yfqz_n - ypl_n * ynz_n
          + pge * xnz_e - pgw * xnz + pgn * ynz_n - pgs * ynz
          - sd_x * 0.5 * (xlen_e * xnz_e + xlen * xnz) - sd_y * 0.5 * (ylen_n * ynz_n + ylen * ynz) + eul * efz)

    inv_a = torch.where(interior, dt / area.clamp(min=1e-30), 0.0)
    hn = a0 * base_h + a1 * (h + mass_rhs * inv_a)
    qxn = a0 * base_qx + a1 * (qx + rx * inv_a)
    qyn = a0 * base_qy + a1 * (qy + ry * inv_a)
    qzn = a0 * base_qz + a1 * (qz + rz * inv_a)

    if stage2:
        vmag = torch.sqrt(qxn * qxn + qyn * qyn + qzn * qzn) / hn.clamp(min=H_DRY)
        sf = G * MANNING * MANNING * vmag / torch.pow(hn.clamp(min=H_DRY), 4.0 / 3.0)
        damp = torch.where(hn >= H_DRY, 1.0 / (1.0 + dt * sf), 1.0)
        qxn, qyn, qzn = qxn * damp, qyn * damp, qzn * damp

    dd = qxn * nx + qyn * ny + qzn * nz
    qxn, qyn, qzn = qxn - dd * nx, qyn - dd * ny, qzn - dd * nz
    hn = hn.clamp(min=0.0)
    wet = hn >= H_DRY
    qxn, qyn, qzn = torch.where(wet, qxn, 0.0), torch.where(wet, qyn, 0.0), torch.where(wet, qzn, 0.0)

    hn = torch.where(interior, hn, h)
    qxn = torch.where(interior, qxn, qx)
    qyn = torch.where(interior, qyn, qy)
    qzn = torch.where(interior, qzn, qz)
    hn = hn.reshape(-1)[src_flat].view_as(h)
    qxn = qxn.reshape(-1)[src_flat].view_as(h)
    qyn = qyn.reshape(-1)[src_flat].view_as(h)
    qzn = qzn.reshape(-1)[src_flat].view_as(h)
    return hn, qxn, qyn, qzn


def full_step(h, qx, qy, qz, bed_static, nx, ny, nz, area,
              xnx, xny, xnz, xlen, ynx, yny, ynz, ylen, interior, src_flat,
              om_s0: float, om_s1: float, om_s2: float, om_e0: float, om_e1: float, om_e2: float,
              al_s0: float, al_s1: float, al_s2: float, al_e0: float, al_e1: float, al_e2: float, dt: float):
    c2 = GAMMA * (-0.5 * R_EARTH * R_EARTH) / G
    i2 = OMEGA0 * OMEGA0
    om2 = om_s0 * om_s0 + om_s1 * om_s1 + om_s2 * om_s2
    od = om_s0 * nx + om_s1 * ny + om_s2 * nz
    idd = OMEGA0 * nz
    d = c2 * (om2 - od * od - (i2 - idd * idd))
    bed_cur = bed_static + d
    sx_cur = bed_static + 0.5 * (d + pad2d(d[:, :-1], 1, 0, 0, 0))
    sy_cur = bed_static + 0.5 * (d + pad2d(d[:-1, :], 0, 0, 1, 0))

    bh, bqx, bqy, bqz = rotate_half(h, qx, qy, qz, nx, ny, nz, interior, src_flat, om_s0, om_s1, om_s2, dt)
    mh, mqx, mqy, mqz = rk_stage(bh, bqx, bqy, bqz, bh, bqx, bqy, bqz, bed_cur, sx_cur, sy_cur,
                                 nx, ny, nz, area, xnx, xny, xnz, xlen, ynx, yny, ynz, ylen,
                                 interior, src_flat, 0.0, 1.0, False, al_s0, al_s1, al_s2, dt)
    fh, fqx, fqy, fqz = rk_stage(bh, bqx, bqy, bqz, mh, mqx, mqy, mqz, bed_cur, sx_cur, sy_cur,
                                 nx, ny, nz, area, xnx, xny, xnz, xlen, ynx, yny, ynz, ylen,
                                 interior, src_flat, 0.5, 0.5, True, al_e0, al_e1, al_e2, dt)
    return rotate_half(fh, fqx, fqy, fqz, nx, ny, nz, interior, src_flat, om_e0, om_e1, om_e2, dt)


def bench_rung(n: int, warmup: int, steps: int, reps: int, compiled: bool) -> dict:
    torch.cuda.set_device(0)
    dev = torch.device("cuda:0")
    tag = "PyTorch compile" if compiled else "PyTorch eager  "
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)
    try:
        g = build_grid(n, dev)
        bed_static = torch.full((g["rows"], g["cols"]), -DEPTH, dtype=torch.float64, device=dev)
        h = torch.full_like(bed_static, DEPTH)
        qx = torch.zeros_like(bed_static)
        qy = torch.zeros_like(bed_static)
        qz = torch.zeros_like(bed_static)

        # CFL-stable dt matching Faber's aquaplanet initial wave speed sqrt(g * DEPTH)
        c_wave = math.sqrt(G * DEPTH)
        dt = min(DT_MAX, CFL / max(1e-30, c_wave * g["max_inv_ds"]))

        if compiled:
            torch._dynamo.reset()
            step_fn = torch.compile(full_step)
        else:
            step_fn = full_step

        t, theta, theta_rate = 0.0, 0.0, 0.0
        om_s, om_e, al_s, al_e, theta, theta_rate = _frame_vecs(t, dt, theta, theta_rate)

        for _ in range(warmup):
            h, qx, qy, qz = step_fn(
                h, qx, qy, qz, bed_static, g["nx"], g["ny"], g["nz"], g["area"],
                g["xnx"], g["xny"], g["xnz"], g["xlen"], g["ynx"], g["yny"], g["ynz"], g["ylen"],
                g["interior"], g["src_flat"],
                om_s[0], om_s[1], om_s[2], om_e[0], om_e[1], om_e[2],
                al_s[0], al_s[1], al_s[2], al_e[0], al_e[1], al_e[2], dt,
            )
            t += dt
            om_s, om_e, al_s, al_e, theta, theta_rate = _frame_vecs(t, dt, theta, theta_rate)
        torch.cuda.synchronize(dev)

        gpu_samples, wall_samples = [], []
        for _ in range(reps):
            e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
            t0 = time.perf_counter()
            e0.record()
            for _ in range(steps):
                h, qx, qy, qz = step_fn(
                    h, qx, qy, qz, bed_static, g["nx"], g["ny"], g["nz"], g["area"],
                    g["xnx"], g["xny"], g["xnz"], g["xlen"], g["ynx"], g["yny"], g["ynz"], g["ylen"],
                    g["interior"], g["src_flat"],
                    om_s[0], om_s[1], om_s[2], om_e[0], om_e[1], om_e[2],
                    al_s[0], al_s[1], al_s[2], al_e[0], al_e[1], al_e[2], dt,
                )
                t += dt
                om_s, om_e, al_s, al_e, theta, theta_rate = _frame_vecs(t, dt, theta, theta_rate)
            e1.record()
            torch.cuda.synchronize(dev)
            t1 = time.perf_counter()
            gpu_samples.append(e0.elapsed_time(e1) / steps)
            wall_samples.append((t1 - t0) * 1000.0 / steps)

        med_gpu = statistics.median(gpu_samples)
        med_wall = statistics.median(wall_samples)
        cells = g["rows"] * g["cols"]
        mcells_s = (cells / (med_gpu / 1e3)) / 1e6
        peak_gb = torch.cuda.max_memory_allocated(dev) / 1e9
        sphere_area = 4.0 * math.pi * R_EARTH * R_EARTH
        mass = float((h * g["area"]).sum().item())
        mass_ppb = int(math.floor((mass / (sphere_area * DEPTH) - 1.0) * 1e9 + 0.5))
        print(
            f"  C{n:<4d} ({tag}, {cells/1e6:6.2f}M cells, dt={dt:5.2f}s, peak={peak_gb:6.2f} GB): "
            f"gpu={med_gpu:8.3f} ms [{min(gpu_samples):.3f}..{max(gpu_samples):.3f}] ({mcells_s:6.2f} Mcells/s) | wall={med_wall:8.3f} ms | mass_ppb={mass_ppb}",
            flush=True,
        )
        return {
            "rung": f"C{n}", "n": n, "cells": cells, "compiled": compiled, "status": "ok",
            "dt_s": round(dt, 4), "reps": reps, "steps": steps,
            "gpu_ms_median": round(med_gpu, 4), "gpu_ms_samples": [round(x, 4) for x in gpu_samples],
            "wall_ms_median": round(med_wall, 4), "wall_ms_samples": [round(x, 4) for x in wall_samples],
            "mcells_per_s": round(mcells_s, 3), "peak_gb": round(peak_gb, 3), "mass_error_ppb": mass_ppb,
        }
    except torch.cuda.OutOfMemoryError:
        print(f"  C{n:<4d} ({tag}): OOM", flush=True)
        return {"rung": f"C{n}", "n": n, "compiled": compiled, "status": "OOM"}
    except Exception as ex:
        msg = str(ex).splitlines()[0]
        print(f"  C{n:<4d} ({tag}): ERR {msg}", flush=True)
        return {"rung": f"C{n}", "n": n, "compiled": compiled, "status": "ERR", "error": msg}
    finally:
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rungs", default="64,256,512,1024,1536")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--skip-compile", action="store_true")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    rungs = [int(x) for x in args.rungs.split(",") if x.strip()]
    print("=== Global Flood PyTorch GPU Baseline (f64, cleaned, CFL-stable) ===", flush=True)
    recs = []
    def _save():
        if args.json_out:
            with open(args.json_out, "w") as f:
                json.dump(recs, f, indent=2)
    for n in rungs:
        print(f"  [start] C{n} (PyTorch eager)...", flush=True)
        recs.append(bench_rung(n, args.warmup, args.steps, args.reps, False))
        _save()
    if not args.skip_compile:
        for n in rungs:
            print(f"  [start] C{n} (PyTorch compile)...", flush=True)
            recs.append(bench_rung(n, args.warmup, args.steps, args.reps, True))
            _save()


if __name__ == "__main__":
    main()
