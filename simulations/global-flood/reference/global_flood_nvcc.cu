// Single-GPU hand-written native-FP64 CUDA C++ (nvcc -O3) baseline for Global Flood.
//
// Implements the exact cubed-sphere aquaplanet shallow-water step (equiangular gnomonic
// grid, MUSCL-MC reconstruction, Audusse hydrostatic reconstruction, HLL Riemann fluxes,
// Strang-split Coriolis rotation, 2-stage SSP-RK2 + Manning friction, dynamic centrifugal
// potential, and CFL-stable dt with mass conservation verification) using fused CUDA kernels.
//
// Build:
//   nvcc -O3 -arch=sm_120 global_flood_nvcc.cu -o global_flood_nvcc
// Run:
//   ./global_flood_nvcc --rungs 64,256,512,1024,1536 --reps 3 --steps 10
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

static constexpr double G = 9.81;
static constexpr double CFL = 0.4;
static constexpr double DT_MAX = 60.0;
static constexpr double H_DRY = 0.01;
static constexpr double MANNING = 0.025;
static constexpr double R_EARTH = 6371000.0;
static constexpr double OMEGA0 = 0.000072921;
static constexpr double DEPTH = 4000.0;
static constexpr int GHOST = 2;
static constexpr double PI = 3.14159265358979323846;
static constexpr double GAMMA_TIDE = 1.0 + 0.3019 - 0.6078;

#define CUDA_CHECK(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
        std::exit(1); \
    } \
} while (0)

__constant__ double c_cf[6][3] = {
    { 1, 0, 0}, { 0, 1, 0}, {-1, 0, 0}, { 0,-1, 0}, { 0, 0, 1}, { 0, 0,-1}
};
__constant__ double c_af[6][3] = {
    { 0, 1, 0}, {-1, 0, 0}, { 0,-1, 0}, { 1, 0, 0}, { 0, 1, 0}, { 0, 1, 0}
};
__constant__ double c_bf[6][3] = {
    { 0, 0, 1}, { 0, 0, 1}, { 0, 0, 1}, { 0, 0, 1}, {-1, 0, 0}, { 1, 0, 0}
};

__device__ __forceinline__ double mc_slope(double dl, double dr) {
    if (dl * dr <= 0.0) return 0.0;
    double m = fmin(fmin(2.0 * fabs(dl), 2.0 * fabs(dr)), 0.5 * fabs(dl + dr));
    return copysign(m, dl);
}

__device__ __forceinline__ void pt_face(int f, double ga, double gb, double& x, double& y, double& z) {
    double vx = c_cf[f][0] + ga * c_af[f][0] + gb * c_bf[f][0];
    double vy = c_cf[f][1] + ga * c_af[f][1] + gb * c_bf[f][1];
    double vz = c_cf[f][2] + ga * c_af[f][2] + gb * c_bf[f][2];
    double inv = rsqrt(vx * vx + vy * vy + vz * vz);
    x = vx * inv; y = vy * inv; z = vz * inv;
}

__device__ __forceinline__ double arc_len(double ax, double ay, double az, double bx, double by, double bz) {
    double cx = ay * bz - az * by, cy = az * bx - ax * bz, cz = ax * by - ay * bx;
    return atan2(sqrt(cx * cx + cy * cy + cz * cz), ax * bx + ay * by + az * bz);
}

__device__ __forceinline__ double sigma_fn(double x, double y) {
    return atan((x * y) / sqrt(1.0 + x * x + y * y));
}

__global__ void init_grid_kernel(
    int n, int p, int rows, int cols,
    double* nx, double* ny, double* nz, double* area, double* inv_ds,
    double* xnx, double* xny, double* xnz, double* xlen,
    double* ynx, double* yny, double* ynz, double* ylen,
    int* interior, int* src_flat,
    double* h, double* qx, double* qy, double* qz, double* bed_static)
{
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = int64_t(rows) * int64_t(cols);
    if (idx >= total) return;
    int r = int(idx / cols);
    int c = int(idx % cols);
    int f = r / p;
    int lr = r - f * p - GHOST;
    int lc = c - GHOST;
    double delta = (0.5 * PI) / double(n);

    double gx = tan(-0.25 * PI + (double(lc) + 0.5) * delta);
    double gy = tan(-0.25 * PI + (double(lr) + 0.5) * delta);
    double pnx, pny, pnz;
    pt_face(f, gx, gy, pnx, pny, pnz);
    nx[idx] = pnx; ny[idx] = pny; nz[idx] = pnz;

    double x1 = tan(-0.25 * PI + double(lc) * delta);
    double x2 = tan(-0.25 * PI + double(lc + 1) * delta);
    double y1 = tan(-0.25 * PI + double(lr) * delta);
    double y2 = tan(-0.25 * PI + double(lr + 1) * delta);
    int is_int = (lr >= 0 && lr < n && lc >= 0 && lc < n) ? 1 : 0;
    interior[idx] = is_int;
    double a_val = is_int ? (R_EARTH * R_EARTH) * (sigma_fn(x2, y2) - sigma_fn(x1, y2) - sigma_fn(x2, y1) + sigma_fn(x1, y1)) : 0.0;
    area[idx] = a_val;

    double p00x, p00y, p00z, p10x, p10y, p10z, p01x, p01y, p01z, p11x, p11y, p11z;
    pt_face(f, x1, y1, p00x, p00y, p00z);
    pt_face(f, x2, y1, p10x, p10y, p10z);
    pt_face(f, x1, y2, p01x, p01y, p01z);
    pt_face(f, x2, y2, p11x, p11y, p11z);
    double wl = arc_len(p00x, p00y, p00z, p01x, p01y, p01z);
    double el = arc_len(p10x, p10y, p10z, p11x, p11y, p11z);
    double sl = arc_len(p00x, p00y, p00z, p10x, p10y, p10z);
    double nl = arc_len(p01x, p01y, p01z, p11x, p11y, p11z);
    double longest = R_EARTH * fmax(fmax(wl, el), fmax(sl, nl));
    inv_ds[idx] = is_int ? (longest / fmax(a_val, 1e-30)) : 0.0;

    bool vx = (lr >= 0 && lr < n && lc >= 0 && lc <= n);
    double cx = p00y * p01z - p00z * p01y, cy = p00z * p01x - p00x * p01z, cz = p00x * p01y - p00y * p01x;
    double cinv = rsqrt(fmax(cx * cx + cy * cy + cz * cz, 1e-30));
    cx *= cinv; cy *= cinv; cz *= cinv;
    if (cx * c_af[f][0] + cy * c_af[f][1] + cz * c_af[f][2] < 0.0) { cx = -cx; cy = -cy; cz = -cz; }
    xnx[idx] = vx ? cx : 0.0; xny[idx] = vx ? cy : 0.0; xnz[idx] = vx ? cz : 0.0; xlen[idx] = vx ? R_EARTH * wl : 0.0;

    bool vy = (lc >= 0 && lc < n && lr >= 0 && lr <= n);
    double cyx = p00y * p10z - p00z * p10y, cyy = p00z * p10x - p00x * p10z, cyz = p00x * p10y - p00y * p10x;
    double cyinv = rsqrt(fmax(cyx * cyx + cyy * cyy + cyz * cyz, 1e-30));
    cyx *= cyinv; cyy *= cyinv; cyz *= cyinv;
    if (cyx * c_bf[f][0] + cyy * c_bf[f][1] + cyz * c_bf[f][2] < 0.0) { cyx = -cyx; cyy = -cyy; cyz = -cyz; }
    ynx[idx] = vy ? cyx : 0.0; yny[idx] = vy ? cyy : 0.0; ynz[idx] = vy ? cyz : 0.0; ylen[idx] = vy ? R_EARTH * sl : 0.0;

    bool row_out = (lr < 0 || lr >= n), col_out = (lc < 0 || lc >= n);
    if (row_out ^ col_out) {
        double ax = fabs(pnx), ay = fabs(pny), az = fabs(pnz);
        int owner = (ax >= ay && ax >= az) ? (pnx > 0.0 ? 0 : 2) : ((ay >= az) ? (pny > 0.0 ? 1 : 3) : (pnz > 0.0 ? 4 : 5));
        double od = fmax(pnx * c_cf[owner][0] + pny * c_cf[owner][1] + pnz * c_cf[owner][2], 1e-30);
        double oxa = (pnx * c_af[owner][0] + pny * c_af[owner][1] + pnz * c_af[owner][2]) / od;
        double oyb = (pnx * c_bf[owner][0] + pny * c_bf[owner][1] + pnz * c_bf[owner][2]) / od;
        int sr = owner * p + GHOST + min(max(int(floor((atan(oyb) + 0.25 * PI) / delta)), 0), n - 1);
        int sc = GHOST + min(max(int(floor((atan(oxa) + 0.25 * PI) / delta)), 0), n - 1);
        src_flat[idx] = sr * cols + sc;
    } else {
        src_flat[idx] = int(idx);
    }

    bed_static[idx] = -DEPTH;
    h[idx] = DEPTH;
    qx[idx] = 0.0; qy[idx] = 0.0; qz[idx] = 0.0;
}

__global__ void potential_kernel(
    int rows, int cols,
    const double* __restrict__ bed_static, const double* __restrict__ nx,
    const double* __restrict__ ny, const double* __restrict__ nz,
    double om0, double om1, double om2,
    double* __restrict__ bed, double* __restrict__ sill_x, double* __restrict__ sill_y)
{
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = int64_t(rows) * int64_t(cols);
    if (idx >= total) return;
    int r = int(idx / cols), c = int(idx % cols);
    auto pot = [&](int64_t k) {
        double c2 = GAMMA_TIDE * (-0.5 * R_EARTH * R_EARTH) / G;
        double om2_s = om0 * om0 + om1 * om1 + om2 * om2;
        double od = om0 * nx[k] + om1 * ny[k] + om2 * nz[k];
        double idd = OMEGA0 * nz[k];
        return c2 * (om2_s - od * od - (OMEGA0 * OMEGA0 - idd * idd));
    };
    double d0 = pot(idx);
    double dx = pot(r * int64_t(cols) + max(c - 1, 0));
    double dy = pot(int64_t(max(r - 1, 0)) * cols + c);
    double bs = bed_static[idx];
    bed[idx] = bs + d0;
    sill_x[idx] = bs + 0.5 * (d0 + dx);
    sill_y[idx] = bs + 0.5 * (d0 + dy);
}

__global__ void rotate_half_kernel(
    int rows, int cols,
    const double* __restrict__ h, const double* __restrict__ qx,
    const double* __restrict__ qy, const double* __restrict__ qz,
    const double* __restrict__ nx, const double* __restrict__ ny, const double* __restrict__ nz,
    const int* __restrict__ interior,
    double om0, double om1, double om2, double dt,
    double* __restrict__ oh, double* __restrict__ oqx, double* __restrict__ oqy, double* __restrict__ oqz)
{
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = int64_t(rows) * int64_t(cols);
    if (idx >= total) return;
    oh[idx] = h[idx];
    if (!interior[idx]) {
        oqx[idx] = qx[idx]; oqy[idx] = qy[idx]; oqz[idx] = qz[idx];
        return;
    }
    double lnx = nx[idx], lny = ny[idx], lnz = nz[idx];
    double lqx = qx[idx], lqy = qy[idx], lqz = qz[idx];
    double th = (om0 * lnx + om1 * lny + om2 * lnz) * dt;
    double cth = cos(th), sth = sin(th);
    double crx = lny * lqz - lnz * lqy, cry = lnz * lqx - lnx * lqz, crz = lnx * lqy - lny * lqx;
    double rx = lqx * cth - crx * sth, ry = lqy * cth - cry * sth, rz = lqz * cth - crz * sth;
    double dd = rx * lnx + ry * lny + rz * lnz;
    oqx[idx] = rx - dd * lnx; oqy[idx] = ry - dd * lny; oqz[idx] = rz - dd * lnz;
}

__global__ void ghost_gather_kernel(
    int64_t total, const int* __restrict__ src_flat,
    const double* __restrict__ ih, const double* __restrict__ iqx, const double* __restrict__ iqy, const double* __restrict__ iqz,
    double* __restrict__ oh, double* __restrict__ oqx, double* __restrict__ oqy, double* __restrict__ oqz)
{
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int s = src_flat[idx];
    oh[idx] = ih[s]; oqx[idx] = iqx[s]; oqy[idx] = iqy[s]; oqz[idx] = iqz[s];
}

template <int DIM>
__global__ void flux_kernel(
    int rows, int cols,
    const double* __restrict__ h, const double* __restrict__ qx, const double* __restrict__ qy, const double* __restrict__ qz,
    const double* __restrict__ bed, const double* __restrict__ sill,
    const double* __restrict__ nvx, const double* __restrict__ nvy, const double* __restrict__ nvz, const double* __restrict__ flen,
    double* __restrict__ fm, double* __restrict__ fqx, double* __restrict__ fqy, double* __restrict__ fqz,
    double* __restrict__ pl, double* __restrict__ pr)
{
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = int64_t(rows) * int64_t(cols);
    if (idx >= total) return;
    int r = int(idx / cols), c = int(idx % cols);
    auto at = [&](int off) -> int64_t {
        if constexpr (DIM == 1) return int64_t(r) * cols + min(max(c + off, 0), cols - 1);
        else return int64_t(min(max(r + off, 0), rows - 1)) * cols + c;
    };
    int64_t ia = at(-2), ib = at(-1), ic = idx, id = at(1);
    double ha = h[ia], hb = h[ib], hc = h[ic], hd = h[id];
    double ba = bed[ia], bb = bed[ib], bc = bed[ic], bd = bed[id];
    double ea = ha + ba, eb = hb + bb, ec = hc + bc, ed = hd + bd;
    double inva = (ha < H_DRY) ? 0.0 : 1.0 / ha, invb = (hb < H_DRY) ? 0.0 : 1.0 / hb;
    double invc = (hc < H_DRY) ? 0.0 : 1.0 / hc, invd = (hd < H_DRY) ? 0.0 : 1.0 / hd;
    double uax = qx[ia]*inva, ubx = qx[ib]*invb, ucx = qx[ic]*invc, udx = qx[id]*invd;
    double uay = qy[ia]*inva, uby = qy[ib]*invb, ucy = qy[ic]*invc, udy = qy[id]*invd;
    double uaz = qz[ia]*inva, ubz = qz[ib]*invb, ucz = qz[ic]*invc, udz = qz[id]*invd;

    bool wl = (ha > H_DRY && hb > H_DRY && hc > H_DRY);
    bool wr = (hb > H_DRY && hc > H_DRY && hd > H_DRY);
    double hl = hb + (wl ? 0.5 * mc_slope(hb - ha, hc - hb) : 0.0);
    double zl = eb + (wl ? 0.5 * mc_slope(eb - ea, ec - eb) : 0.0) - hl;
    double hr = hc - (wr ? 0.5 * mc_slope(hc - hb, hd - hc) : 0.0);
    double zr = ec - (wr ? 0.5 * mc_slope(ec - eb, ed - ec) : 0.0) - hr;
    double ulx = ubx + (wl ? 0.5 * mc_slope(ubx - uax, ucx - ubx) : 0.0);
    double uly = uby + (wl ? 0.5 * mc_slope(uby - uay, ucy - uby) : 0.0);
    double ulz = ubz + (wl ? 0.5 * mc_slope(ubz - uaz, ucz - ubz) : 0.0);
    double urx = ucx - (wr ? 0.5 * mc_slope(ucx - ubx, udx - ucx) : 0.0);
    double ury = ucy - (wr ? 0.5 * mc_slope(ucy - uby, udy - ucy) : 0.0);
    double urz = ucz - (wr ? 0.5 * mc_slope(ucz - ubz, udz - ucz) : 0.0);

    double s = sill[idx];
    double hls = (hb < H_DRY) ? 0.0 : fmax(hl + zl - s, 0.0);
    double hrs = (hc < H_DRY) ? 0.0 : fmax(hr + zr - s, 0.0);
    double lnx = nvx[idx], lny = nvy[idx], lnz = nvz[idx], fl = flen[idx];
    double unl = ulx * lnx + uly * lny + ulz * lnz;
    double unr = urx * lnx + ury * lny + urz * lnz;

    double cl = sqrt(G * hls), cr = sqrt(G * hrs);
    double sl = (hls <= 0.0) ? (unr - 2.0 * cr) : ((hrs <= 0.0) ? (unl - cl) : fmin(unl - cl, unr - cr));
    double sr = (hrs <= 0.0) ? (unl + 2.0 * cl) : ((hls <= 0.0) ? (unr + cr) : fmax(unl + cl, unr + cr));
    double inv_ds = (sl < 0.0 && sr > 0.0) ? (1.0 / fmax(sr - sl, 1e-30)) : 0.0;
    double ml = hls * unl, mr = hrs * unr;
    double pxl = 0.5 * G * hls * hls, pxr = 0.5 * G * hrs * hrs;

    auto hll = [&](double f_l, double f_r, double u_l, double u_r) {
        if (sl >= 0.0) return f_l;
        if (sr <= 0.0) return f_r;
        return (f_l * sr - f_r * sl + (u_r - u_l) * (sl * sr)) * inv_ds;
    };
    bool act = (hls > 0.0 || hrs > 0.0);
    fm[idx]  = act ? fl * hll(ml, mr, hls, hrs) : 0.0;
    fqx[idx] = act ? fl * hll(ml * ulx + pxl * lnx, mr * urx + pxr * lnx, hls * ulx, hrs * urx) : 0.0;
    fqy[idx] = act ? fl * hll(ml * uly + pxl * lny, mr * ury + pxr * lny, hls * uly, hrs * ury) : 0.0;
    fqz[idx] = act ? fl * hll(ml * ulz + pxl * lnz, mr * urz + pxr * lnz, hls * ulz, hrs * urz) : 0.0;
    pl[idx]  = fl * 0.5 * G * (hl * hl - hls * hls);
    pr[idx]  = fl * 0.5 * G * (hr * hr - hrs * hrs);
}

__global__ void rk_update_kernel(
    int rows, int cols,
    const double* __restrict__ bh, const double* __restrict__ bqx, const double* __restrict__ bqy, const double* __restrict__ bqz,
    const double* __restrict__ h, const double* __restrict__ qx, const double* __restrict__ qy, const double* __restrict__ qz,
    const double* __restrict__ bed, const double* __restrict__ nx, const double* __restrict__ ny, const double* __restrict__ nz,
    const double* __restrict__ area, const int* __restrict__ interior,
    const double* __restrict__ xnx, const double* __restrict__ xny, const double* __restrict__ xnz, const double* __restrict__ xlen,
    const double* __restrict__ ynx, const double* __restrict__ yny, const double* __restrict__ ynz, const double* __restrict__ ylen,
    const double* __restrict__ xfm, const double* __restrict__ xfqx, const double* __restrict__ xfqy, const double* __restrict__ xfqz, const double* __restrict__ xpl, const double* __restrict__ xpr,
    const double* __restrict__ yfm, const double* __restrict__ yfqx, const double* __restrict__ yfqy, const double* __restrict__ yfqz, const double* __restrict__ ypl, const double* __restrict__ ypr,
    double a0, double a1, int stage2, double al0, double al1, double al2, double dt,
    double* __restrict__ oh, double* __restrict__ oqx, double* __restrict__ oqy, double* __restrict__ oqz)
{
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = int64_t(rows) * int64_t(cols);
    if (idx >= total) return;
    if (!interior[idx]) {
        oh[idx] = h[idx]; oqx[idx] = qx[idx]; oqy[idx] = qy[idx]; oqz[idx] = qz[idx];
        return;
    }
    int r = int(idx / cols), c = int(idx % cols);
    int64_t iW = int64_t(r) * cols + max(c - 1, 0), iE = int64_t(r) * cols + min(c + 1, cols - 1);
    int64_t iS = int64_t(max(r - 1, 0)) * cols + c, iN = int64_t(min(r + 1, rows - 1)) * cols + c;

    double hc = h[idx], bc = bed[idx], e0 = hc + bc;
    double hW = h[iW], hE = h[iE], hS = h[iS], hN = h[iN];
    bool wx = (hW > H_DRY && hc > H_DRY && hE > H_DRY);
    bool wy = (hS > H_DRY && hc > H_DRY && hN > H_DRY);
    double sx = wx ? mc_slope(hc - hW, hE - hc) : 0.0;
    double sex = wx ? mc_slope(e0 - (hW + bed[iW]), (hE + bed[iE]) - e0) : 0.0;
    double sy = wy ? mc_slope(hc - hS, hN - hc) : 0.0;
    double sey = wy ? mc_slope(e0 - (hS + bed[iS]), (hN + bed[iN]) - e0) : 0.0;
    double hfw = hc - 0.5 * sx, hfe = hc + 0.5 * sx;
    double hfs = hc - 0.5 * sy, hfn = hc + 0.5 * sy;

    double pgw = 0.5 * G * hfw * hfw * xlen[idx], pge = 0.5 * G * hfe * hfe * xlen[iE];
    double pgs = 0.5 * G * hfs * hfs * ylen[idx], pgn = 0.5 * G * hfn * hfn * ylen[iN];
    double sdx = G * 0.5 * (hfw + hfe) * sex, sdy = G * 0.5 * (hfs + hfn) * sey;
    double mass_rhs = xfm[idx] + yfm[idx] - xfm[iE] - yfm[iN];

    double lnx = nx[idx], lny = ny[idx], lnz = nz[idx], ar = area[idx];
    double eul = ((hc >= H_DRY) ? hc : 0.0) * (-R_EARTH) * ar;
    double efx = al1 * lnz - al2 * lny, efy = al2 * lnx - al0 * lnz, efz = al0 * lny - al1 * lnx;

    double rx = xfqx[idx] + xpr[idx]*xnx[idx] - xfqx[iE] - xpl[iE]*xnx[iE] + yfqx[idx] + ypr[idx]*ynx[idx] - yfqx[iN] - ypl[iN]*ynx[iN]
                + pge*xnx[iE] - pgw*xnx[idx] + pgn*ynx[iN] - pgs*ynx[idx]
                - sdx*0.5*(xlen[iE]*xnx[iE] + xlen[idx]*xnx[idx]) - sdy*0.5*(ylen[iN]*ynx[iN] + ylen[idx]*ynx[idx]) + eul*efx;
    double ry = xfqy[idx] + xpr[idx]*xny[idx] - xfqy[iE] - xpl[iE]*xny[iE] + yfqy[idx] + ypr[idx]*yny[idx] - yfqy[iN] - ypl[iN]*yny[iN]
                + pge*xny[iE] - pgw*xny[idx] + pgn*yny[iN] - pgs*yny[idx]
                - sdx*0.5*(xlen[iE]*xny[iE] + xlen[idx]*xny[idx]) - sdy*0.5*(ylen[iN]*yny[iN] + ylen[idx]*yny[idx]) + eul*efy;
    double rz = xfqz[idx] + xpr[idx]*xnz[idx] - xfqz[iE] - xpl[iE]*xnz[iE] + yfqz[idx] + ypr[idx]*ynz[idx] - yfqz[iN] - ypl[iN]*ynz[iN]
                + pge*xnz[iE] - pgw*xnz[idx] + pgn*ynz[iN] - pgs*ynz[idx]
                - sdx*0.5*(xlen[iE]*xnz[iE] + xlen[idx]*xnz[idx]) - sdy*0.5*(ylen[iN]*ynz[iN] + ylen[idx]*ynz[idx]) + eul*efz;

    double inv_a = dt / fmax(ar, 1e-30);
    double hn = a0 * bh[idx] + a1 * (hc + mass_rhs * inv_a);
    double qxn = a0 * bqx[idx] + a1 * (qx[idx] + rx * inv_a);
    double qyn = a0 * bqy[idx] + a1 * (qy[idx] + ry * inv_a);
    double qzn = a0 * bqz[idx] + a1 * (qz[idx] + rz * inv_a);
    if (stage2 && hn >= H_DRY) {
        double vmag = sqrt(qxn*qxn + qyn*qyn + qzn*qzn) / hn;
        double sf = G * MANNING * MANNING * vmag / pow(hn, 4.0 / 3.0);
        double damp = 1.0 / (1.0 + dt * sf);
        qxn *= damp; qyn *= damp; qzn *= damp;
    }
    double dd = qxn * lnx + qyn * lny + qzn * lnz;
    qxn -= dd * lnx; qyn -= dd * lny; qzn -= dd * lnz;
    hn = fmax(hn, 0.0);
    if (hn < H_DRY) { qxn = 0.0; qyn = 0.0; qzn = 0.0; }
    oh[idx] = hn; oqx[idx] = qxn; oqy[idx] = qyn; oqz[idx] = qzn;
}

__global__ void reduce_sum_kernel(int64_t n, const double* __restrict__ h, const double* __restrict__ area, double* __restrict__ out) {
    __shared__ double sh[256];
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    sh[threadIdx.x] = (i < n) ? (h[i] * area[i]) : 0.0;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(out, sh[0]);
}

static double median_v(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

struct FlipProfile {
    double ax, ay, az;
    double power, kappa;
    double duration;
};

static FlipProfile make_flip_profile() {
    constexpr double POLE_LAT = -13.5, POLE_LON = 32.0;
    constexpr double FLIP_DURATION = 24.0 * 3600.0;
    constexpr double FLIP_CORE = FLIP_DURATION / 3.0;
    double rad = PI / 180.0;
    double clat = cos(POLE_LAT * rad);
    double px = clat * cos(POLE_LON * rad);
    double py = clat * sin(POLE_LON * rad);
    double ln = sqrt(px * px + py * py);
    double ax = py / ln, ay = -px / ln, az = 0.0;
    double angle = 0.5 * PI - POLE_LAT * rad;
    double delta = fmin(PI * FLIP_CORE / (2.0 * FLIP_DURATION), 0.5 * PI - 1e-6);
    double power = fmax(0.5, -log(2.0) / (2.0 * log(cos(delta))));
    int n_int = 4000;
    double integral = 0.0;
    for (int i = 0; i < n_int; ++i) {
        integral += pow(sin(PI * ((double(i) + 0.5) / double(n_int))), 2.0 * power);
    }
    double kappa = angle / (integral * FLIP_DURATION / double(n_int));
    return {ax, ay, az, power, kappa, FLIP_DURATION};
}

struct FrameStep {
    double om_s[3], om_e[3], al_s[3], al_e[3];
    double next_theta;
};

static FrameStep advance_frame(const FlipProfile& fp, double t, double dt, double theta) {
    auto rate = [&](double ts) -> double {
        if (ts <= 0.0 || ts >= fp.duration) return 0.0;
        return fp.kappa * pow(sin(PI * ts / fp.duration), 2.0 * fp.power);
    };
    auto accel = [&](double ts) -> double {
        if (ts <= 0.0 || ts >= fp.duration) return 0.0;
        double x = PI * ts / fp.duration;
        double p = 2.0 * fp.power;
        return fp.kappa * p * pow(sin(x), p - 1.0) * cos(x) * PI / fp.duration;
    };
    auto spin = [&](double th, double out[3]) {
        double c = cos(-th), s = sin(-th);
        // v = (0, 0, 1); cr = axis x v = (ay, -ax, 0); d = axis . v = az (= 0)
        double cr0 = fp.ay, cr1 = -fp.ax, cr2 = 0.0;
        double d = fp.az;
        out[0] = cr0 * s + fp.ax * d * (1.0 - c);
        out[1] = cr1 * s + fp.ay * d * (1.0 - c);
        out[2] = c + cr2 * s + fp.az * d * (1.0 - c);
    };
    double r0 = rate(t), r1 = rate(t + dt);
    double th1 = theta + 0.5 * dt * (r0 + r1);
    double s0[3], s1[3];
    spin(theta, s0);
    spin(th1, s1);
    double a0 = accel(t), a1 = accel(t + dt);
    double cs0[3] = {s0[1]*fp.az - s0[2]*fp.ay, s0[2]*fp.ax - s0[0]*fp.az, s0[0]*fp.ay - s0[1]*fp.ax};
    double cs1[3] = {s1[1]*fp.az - s1[2]*fp.ay, s1[2]*fp.ax - s1[0]*fp.az, s1[0]*fp.ay - s1[1]*fp.ax};
    double axv[3] = {fp.ax, fp.ay, fp.az};
    FrameStep fs{};
    fs.next_theta = th1;
    for (int k = 0; k < 3; ++k) {
        fs.om_s[k] = s0[k] * OMEGA0 + axv[k] * r0;
        fs.om_e[k] = s1[k] * OMEGA0 + axv[k] * r1;
        fs.al_s[k] = axv[k] * a0 + cs0[k] * (r0 * OMEGA0);
        fs.al_e[k] = axv[k] * a1 + cs1[k] * (r1 * OMEGA0);
    }
    return fs;
}

struct FrameStepper {
    FlipProfile fp;
    double t_sim;
    double theta;

    static FrameStepper init() {
        return {make_flip_profile(), 0.0, 0.0};
    }

    FrameStep next_step(double dt) {
        FrameStep fs = advance_frame(fp, t_sim, dt, theta);
        t_sim += dt;
        theta = fs.next_theta;
        return fs;
    }
};

static void bench_rung(int n, int warmup, int steps, int reps) {
    int p = n + 2 * GHOST, rows = 6 * p, cols = p;
    int64_t total = int64_t(rows) * int64_t(cols);
    size_t fb = size_t(total) * sizeof(double), ib = size_t(total) * sizeof(int);
    // 45 double planes + 2 int planes = 368 B/cell (exact count of allocated device buffers below)
    size_t est_bytes = 45ull * fb + 2ull * ib;
    size_t free_b = 0, tot_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &tot_b));
    if (est_bytes > size_t(double(free_b) * 0.94)) {
        printf("  C%-4d (nvcc -O3): OOM (needs %.2f GB, free %.2f GB)\n", n, double(est_bytes)/1e9, double(free_b)/1e9);
        printf("JSON: {\"rung\":\"C%d\",\"n\":%d,\"status\":\"OOM\"}\n", n, n);
        fflush(stdout);
        return;
    }

    auto alloc_d = [&](double*& ptr) { CUDA_CHECK(cudaMalloc(&ptr, fb)); };
    auto alloc_i = [&](int*& ptr) { CUDA_CHECK(cudaMalloc(&ptr, ib)); };
    double *nx,*ny,*nz,*area,*inv_ds,*xnx,*xny,*xnz,*xlen,*ynx,*yny,*ynz,*ylen;
    double *bed_s,*bed,*sx,*sy,*h,*qx,*qy,*qz,*bh,*bqx,*bqy,*bqz,*mh,*mqx,*mqy,*mqz,*th,*tqx,*tqy,*tqz;
    double *xfm,*xfqx,*xfqy,*xfqz,*xpl,*xpr,*yfm,*yfqx,*yfqy,*yfqz,*ypl,*ypr;
    int *interior,*src_flat;
    double *d_mass;
    alloc_d(nx); alloc_d(ny); alloc_d(nz); alloc_d(area); alloc_d(inv_ds);
    alloc_d(xnx); alloc_d(xny); alloc_d(xnz); alloc_d(xlen);
    alloc_d(ynx); alloc_d(yny); alloc_d(ynz); alloc_d(ylen);
    alloc_d(bed_s); alloc_d(bed); alloc_d(sx); alloc_d(sy);
    alloc_d(h); alloc_d(qx); alloc_d(qy); alloc_d(qz);
    alloc_d(bh); alloc_d(bqx); alloc_d(bqy); alloc_d(bqz);
    alloc_d(mh); alloc_d(mqx); alloc_d(mqy); alloc_d(mqz);
    alloc_d(th); alloc_d(tqx); alloc_d(tqy); alloc_d(tqz);
    alloc_d(xfm); alloc_d(xfqx); alloc_d(xfqy); alloc_d(xfqz); alloc_d(xpl); alloc_d(xpr);
    alloc_d(yfm); alloc_d(yfqx); alloc_d(yfqy); alloc_d(yfqz); alloc_d(ypl); alloc_d(ypr);
    alloc_i(interior); alloc_i(src_flat);
    CUDA_CHECK(cudaMalloc(&d_mass, sizeof(double)));

    size_t free_after = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_after, &tot_b));
    double peak_gb = double(free_b - free_after) / 1e9;

    int grid = int((total + 255) / 256);
    init_grid_kernel<<<grid, 256>>>(n, p, rows, cols, nx, ny, nz, area, inv_ds,
        xnx, xny, xnz, xlen, ynx, yny, ynz, ylen, interior, src_flat, h, qx, qy, qz, bed_s);
    CUDA_CHECK(cudaDeviceSynchronize());

    // CFL-stable dt matching aquaplanet wave speed + time-varying crust-flip forcing matching Faber/PyTorch
    double dx_min = (R_EARTH * (0.5 * PI) / double(n)) / sqrt(2.0);
    double dt = fmin(DT_MAX, CFL * dx_min / sqrt(G * DEPTH));
    FrameStepper stepper = FrameStepper::init();

    auto do_step = [&]() {
        FrameStep fs = stepper.next_step(dt);

        potential_kernel<<<grid, 256>>>(rows, cols, bed_s, nx, ny, nz, fs.om_s[0], fs.om_s[1], fs.om_s[2], bed, sx, sy);
        rotate_half_kernel<<<grid, 256>>>(rows, cols, h, qx, qy, qz, nx, ny, nz, interior, fs.om_s[0], fs.om_s[1], fs.om_s[2], dt, th, tqx, tqy, tqz);
        ghost_gather_kernel<<<grid, 256>>>(total, src_flat, th, tqx, tqy, tqz, bh, bqx, bqy, bqz);

        flux_kernel<1><<<grid, 256>>>(rows, cols, bh, bqx, bqy, bqz, bed, sx, xnx, xny, xnz, xlen, xfm, xfqx, xfqy, xfqz, xpl, xpr);
        flux_kernel<0><<<grid, 256>>>(rows, cols, bh, bqx, bqy, bqz, bed, sy, ynx, yny, ynz, ylen, yfm, yfqx, yfqy, yfqz, ypl, ypr);
        rk_update_kernel<<<grid, 256>>>(rows, cols, bh, bqx, bqy, bqz, bh, bqx, bqy, bqz, bed, nx, ny, nz, area, interior,
            xnx, xny, xnz, xlen, ynx, yny, ynz, ylen, xfm, xfqx, xfqy, xfqz, xpl, xpr, yfm, yfqx, yfqy, yfqz, ypl, ypr,
            0.0, 1.0, 0, fs.al_s[0], fs.al_s[1], fs.al_s[2], dt, th, tqx, tqy, tqz);
        ghost_gather_kernel<<<grid, 256>>>(total, src_flat, th, tqx, tqy, tqz, mh, mqx, mqy, mqz);

        flux_kernel<1><<<grid, 256>>>(rows, cols, mh, mqx, mqy, mqz, bed, sx, xnx, xny, xnz, xlen, xfm, xfqx, xfqy, xfqz, xpl, xpr);
        flux_kernel<0><<<grid, 256>>>(rows, cols, mh, mqx, mqy, mqz, bed, sy, ynx, yny, ynz, ylen, yfm, yfqx, yfqy, yfqz, ypl, ypr);
        rk_update_kernel<<<grid, 256>>>(rows, cols, bh, bqx, bqy, bqz, mh, mqx, mqy, mqz, bed, nx, ny, nz, area, interior,
            xnx, xny, xnz, xlen, ynx, yny, ynz, ylen, xfm, xfqx, xfqy, xfqz, xpl, xpr, yfm, yfqx, yfqy, yfqz, ypl, ypr,
            0.5, 0.5, 1, fs.al_e[0], fs.al_e[1], fs.al_e[2], dt, th, tqx, tqy, tqz);
        ghost_gather_kernel<<<grid, 256>>>(total, src_flat, th, tqx, tqy, tqz, mh, mqx, mqy, mqz);

        rotate_half_kernel<<<grid, 256>>>(rows, cols, mh, mqx, mqy, mqz, nx, ny, nz, interior, fs.om_e[0], fs.om_e[1], fs.om_e[2], dt, th, tqx, tqy, tqz);
        ghost_gather_kernel<<<grid, 256>>>(total, src_flat, th, tqx, tqy, tqz, h, qx, qy, qz);
    };

    for (int s = 0; s < warmup; ++s) do_step();
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    std::vector<double> gpu_samples, wall_samples;
    for (int r = 0; r < reps; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaEventRecord(e0));
        for (int s = 0; s < steps; ++s) do_step();
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto t1 = std::chrono::steady_clock::now();
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        gpu_samples.push_back(double(ms) / steps);
        wall_samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count() / steps);
    }

    CUDA_CHECK(cudaMemset(d_mass, 0, sizeof(double)));
    reduce_sum_kernel<<<grid, 256>>>(total, h, area, d_mass);
    double h_mass = 0.0;
    CUDA_CHECK(cudaMemcpy(&h_mass, d_mass, sizeof(double), cudaMemcpyDeviceToHost));
    double sphere_vol = 4.0 * PI * R_EARTH * R_EARTH * DEPTH;
    long long mass_ppb = llround((h_mass / sphere_vol - 1.0) * 1e9);

    double med_gpu = median_v(gpu_samples), med_wall = median_v(wall_samples);
    double min_gpu = *std::min_element(gpu_samples.begin(), gpu_samples.end());
    double max_gpu = *std::max_element(gpu_samples.begin(), gpu_samples.end());
    double mcells = (double(total) / (med_gpu / 1e3)) / 1e6;
    printf("  C%-4d (nvcc -O3, %6.2fM cells, dt=%5.2fs, peak=%6.2f GB): gpu=%8.3f ms [%.3f..%.3f] (%7.2f Mcells/s) | wall=%8.3f ms | mass_ppb=%lld\n",
           n, double(total)/1e6, dt, peak_gb, med_gpu, min_gpu, max_gpu, mcells, med_wall, mass_ppb);
    printf("JSON: {\"rung\":\"C%d\",\"n\":%d,\"cells\":%lld,\"status\":\"ok\",\"dt_s\":%.4f,\"reps\":%d,\"steps\":%d,\"gpu_ms_median\":%.4f,\"gpu_ms_min\":%.4f,\"gpu_ms_max\":%.4f,\"wall_ms_median\":%.4f,\"mcells_per_s\":%.3f,\"peak_gb\":%.3f,\"mass_error_ppb\":%lld}\n",
           n, n, (long long)total, dt, reps, steps, med_gpu, min_gpu, max_gpu, med_wall, mcells, peak_gb, mass_ppb);
    fflush(stdout);

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(nx); cudaFree(ny); cudaFree(nz); cudaFree(area); cudaFree(inv_ds);
    cudaFree(xnx); cudaFree(xny); cudaFree(xnz); cudaFree(xlen);
    cudaFree(ynx); cudaFree(yny); cudaFree(ynz); cudaFree(ylen);
    cudaFree(bed_s); cudaFree(bed); cudaFree(sx); cudaFree(sy);
    cudaFree(h); cudaFree(qx); cudaFree(qy); cudaFree(qz);
    cudaFree(bh); cudaFree(bqx); cudaFree(bqy); cudaFree(bqz);
    cudaFree(mh); cudaFree(mqx); cudaFree(mqy); cudaFree(mqz);
    cudaFree(th); cudaFree(tqx); cudaFree(tqy); cudaFree(tqz);
    cudaFree(xfm); cudaFree(xfqx); cudaFree(xfqy); cudaFree(xfqz); cudaFree(xpl); cudaFree(xpr);
    cudaFree(yfm); cudaFree(yfqx); cudaFree(yfqy); cudaFree(yfqz); cudaFree(ypl); cudaFree(ypr);
    cudaFree(interior); cudaFree(src_flat); cudaFree(d_mass);
}

static int run_frame_self_test() {
    // Exercise the exact FrameStepper::next_step(dt) used by bench_rung on consecutive
    // nonzero-forcing steps 600 (t=36000s) and 601 (t=36060s), comparing all signed omega,
    // alpha, and theta values against independent Python reference values.
    struct RefStep {
        double om_s[3], om_e[3], al_s[3], al_e[3], theta;
    };
    const RefStep ref[2] = {
        {
            {5.626851958287733e-05, -2.526749874519503e-05, 6.433517083617604e-05},
            {5.651264450397237e-05, -2.528467189436216e-05, 6.422916572104801e-05},
            {4.070905905165887e-09, -2.932805003723833e-10, -1.759201410003485e-09},
            {4.066568786133235e-09, -2.791457442616522e-10, -1.774313879932983e-09},
            4.932370797069141e-01,
        },
        {
            {5.651264450397237e-05, -2.528467189436216e-05, 6.422916572104801e-05},
            {5.675650370929675e-05, -2.530099567367163e-05, 6.412225269476189e-05},
            {4.066568786133235e-09, -2.791457442616522e-10, -1.774313879932983e-09},
            {4.062048723776216e-09, -2.649682920842317e-10, -1.789465006451966e-09},
            4.963247571895752e-01,
        },
    };
    FrameStepper stepper = FrameStepper::init();
    double max_rel_err = 0.0;
    bool all_finite = true;
    auto check_val = [&](double got, double want) {
        if (!std::isfinite(got) || !std::isfinite(want)) {
            all_finite = false;
            return;
        }
        double rel = fabs(got - want) / fmax(fabs(want), 1e-30);
        if (!std::isfinite(rel)) {
            all_finite = false;
            return;
        }
        if (rel > max_rel_err) max_rel_err = rel;
    };
    FrameStep fs600{}, fs601{};
    for (int s = 0; s <= 601; ++s) {
        FrameStep fs = stepper.next_step(60.0);
        if (s == 600 || s == 601) {
            const RefStep& r = ref[s - 600];
            for (int k = 0; k < 3; ++k) {
                check_val(fs.om_s[k], r.om_s[k]);
                check_val(fs.om_e[k], r.om_e[k]);
                check_val(fs.al_s[k], r.al_s[k]);
                check_val(fs.al_e[k], r.al_e[k]);
            }
            check_val(fs.next_theta, r.theta);
            if (s == 600) fs600 = fs; else fs601 = fs;
        }
    }
    bool continuity_ok = (fabs(fs601.om_s[0] - fs600.om_e[0]) == 0.0) && (fs600.om_s[0] != fs600.om_e[0]);
    bool ok = all_finite && (max_rel_err < 1e-12) && continuity_ok;
    printf(
        "JSON: {\"self_test\":\"dynamic_crust_flip_consecutive\",\"ok\":%s,"
        "\"checked_steps\":[600,601],\"dt_s\":60.0,\"max_rel_err\":%.3e,\"continuity_ok\":%s,"
        "\"step600_theta\":%.12f,\"step601_theta\":%.12f}\n",
        ok ? "true" : "false", max_rel_err, continuity_ok ? "true" : "false",
        fs600.next_theta, fs601.next_theta);
    return ok ? 0 : 1;
}

static bool parse_int_arg(const char* name, const char* raw, int min_val, int& out) {
    if (!raw || raw[0] == '\0') {
        fprintf(stderr, "error: %s requires an integer value\n", name);
        return false;
    }
    char* end = nullptr;
    long v = std::strtol(raw, &end, 10);
    if (*end != '\0' || v < min_val || v > 1000000000L) {
        fprintf(stderr, "error: %s must be an integer >= %d (got '%s')\n", name, min_val, raw);
        return false;
    }
    out = int(v);
    return true;
}

int main(int argc, char** argv) {
    std::string rungs_s = "64,256,512,1024,1536";
    int warmup = 3, steps = 10, reps = 3;
    bool self_test = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--rungs") == 0) {
            if (i + 1 >= argc) { fprintf(stderr, "error: --rungs requires a value\n"); return 1; }
            rungs_s = argv[++i];
        } else if (std::strcmp(argv[i], "--warmup") == 0) {
            if (i + 1 >= argc || !parse_int_arg("--warmup", argv[++i], 0, warmup)) return 1;
        } else if (std::strcmp(argv[i], "--steps") == 0) {
            if (i + 1 >= argc || !parse_int_arg("--steps", argv[++i], 1, steps)) return 1;
        } else if (std::strcmp(argv[i], "--reps") == 0) {
            if (i + 1 >= argc || !parse_int_arg("--reps", argv[++i], 1, reps)) return 1;
        } else if (std::strcmp(argv[i], "--self-test") == 0) {
            self_test = true;
        }
    }
    if (self_test) return run_frame_self_test();
    std::vector<int> rungs;
    std::stringstream ss(rungs_s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        int n = 0;
        if (!parse_int_arg("--rungs element", tok.c_str(), 1, n)) return 1;
        rungs.push_back(n);
    }
    if (rungs.empty()) {
        fprintf(stderr, "error: --rungs must contain at least one positive integer\n");
        return 1;
    }
    printf("=== Global Flood CUDA C++ Baseline (nvcc -O3, f64, reps=%d) ===\n", reps);
    for (int n : rungs) {
        bench_rung(n, warmup, steps, reps);
    }
    return 0;
}
