// Exact CUDA C++ reference port of simulations/fusion-containment/scale/src/main.fab
// Compile with:
//   nvcc -O3 -arch=sm_120 fusion_scale.cu -o fusion_scale_f32
//   nvcc -O3 --use_fast_math -arch=sm_120 fusion_scale.cu -o fusion_scale_f32_fast
//   nvcc -O3 -DUSE_F64 -arch=sm_120 fusion_scale.cu -o fusion_scale_f64

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>

#ifdef USE_F64
using Real = double;
static constexpr const char* PREC_LABEL = "f64";
#else
using Real = float;
static constexpr const char* PREC_LABEL = "f32";
#endif

#define CUDA_CHECK(expr)                                                        \
    do {                                                                        \
        cudaError_t _err = (expr);                                              \
        if (_err != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,  \
                         cudaGetErrorString(_err));                             \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

static constexpr int GRID_N = 65;
static constexpr int TABLE_LEN = GRID_N * GRID_N; // 4225

__device__ __forceinline__ uint32_t hash_u32(uint32_t p, uint32_t seed, uint32_t lane) {
    uint32_t x0 = p * 2654435761u + seed * 668265263u + lane * 374761393u;
    uint32_t x1 = x0 * 73244475u + 295559667u;
    uint32_t u2 = x1 ^ (x1 >> 16);
    uint32_t u3 = u2 * 2246822519u;
    return u3 ^ (u3 >> 13);
}

__device__ __forceinline__ Real rand_unit(uint32_t p, uint32_t seed, uint32_t lane) {
    uint32_t h = hash_u32(p, seed, lane);
    uint32_t mant = h >> 8;
    return (static_cast<Real>(mant) + static_cast<Real>(0.5)) *
           static_cast<Real>(0.000000059604644775390625);
}

__device__ __forceinline__ Real eval_psi_analytic(Real r, Real z) {
    Real r2 = r * r;
    Real d = r2 - static_cast<Real>(9.0);
    return static_cast<Real>(0.03125) * d * d +
           (static_cast<Real>(0.078125) * r2 - static_cast<Real>(0.140625)) * z * z;
}

__global__ void init_field_table(
    Real* __restrict__ tab_psi,
    Real* __restrict__ tab_pr,
    Real* __restrict__ tab_pz,
    Real* __restrict__ tab_prz) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= TABLE_LEN) return;
    const Real dr = static_cast<Real>(0.0375);
    const Real dz = static_cast<Real>(0.05625);
    const Real dr_dz = static_cast<Real>(0.002109375);
    int ir = idx / 65;
    int iz = idx % 65;
    Real r = static_cast<Real>(1.8) + static_cast<Real>(ir) * dr;
    Real z = static_cast<Real>(-1.8) + static_cast<Real>(iz) * dz;
    Real r2 = r * r;
    Real d_sol = r2 - static_cast<Real>(9.0);
    tab_psi[idx] = static_cast<Real>(0.03125) * d_sol * d_sol +
                   (static_cast<Real>(0.078125) * r2 - static_cast<Real>(0.140625)) * z * z;
    tab_pr[idx] = dr * (static_cast<Real>(0.125) * r * d_sol + static_cast<Real>(0.15625) * r * z * z);
    tab_pz[idx] = dz * ((static_cast<Real>(0.15625) * r2 - static_cast<Real>(0.28125)) * z);
    tab_prz[idx] = dr_dz * (static_cast<Real>(0.3125) * r * z);
}

__global__ void init_bank_slab(Real* __restrict__ slab, int s_len, int seed) {
    int ii = blockIdx.x * blockDim.x + threadIdx.x;
    if (ii >= s_len) return;
    const Real tau = static_cast<Real>(6.283185307179586);
    const Real u0 = static_cast<Real>(0.40);
    int p = ii >> 3;
    int c = ii & 7;
    uint32_t pu = static_cast<uint32_t>(p);
    uint32_t su = static_cast<uint32_t>(seed);
    Real u1 = rand_unit(pu, su, 0u);
    Real u2 = rand_unit(pu, su, 1u);
    Real u3 = rand_unit(pu, su, 2u);
    Real u4 = rand_unit(pu, su, 3u);
    Real u5 = rand_unit(pu, su, 4u);
    Real rho = static_cast<Real>(0.72) * std::sqrt(u1);
    Real theta = tau * u2;
    Real phi = tau * u3;
    Real r = static_cast<Real>(3.0) + rho * std::cos(theta);
    Real z = static_cast<Real>(1.35) * rho * std::sin(theta);
    Real x = r * std::cos(phi);
    Real y = r * std::sin(phi);
    Real cos_a = static_cast<Real>(1.0) - static_cast<Real>(2.0) * u4;
    Real s2_raw = static_cast<Real>(1.0) - cos_a * cos_a;
    Real sin2_a = s2_raw < static_cast<Real>(0.0) ? static_cast<Real>(0.0) : s2_raw;
    Real sin_a = std::sqrt(sin2_a);
    Real beta = tau * u5;
    Real ux = u0 * sin_a * std::cos(beta);
    Real uy = u0 * sin_a * std::sin(beta);
    Real uz = u0 * cos_a;
    Real val = static_cast<Real>(0.0);
    if (c == 0) val = x;
    else if (c == 1) val = y;
    else if (c == 2) val = z;
    else if (c == 3) val = ux;
    else if (c == 4) val = uy;
    else if (c == 5) val = uz;
    else if (c == 6) val = ux * ux + uy * uy + uz * uz;
    else val = x * uy - y * ux + eval_psi_analytic(r, z);
    slab[ii] = val;
}

__device__ __forceinline__ Real wall_metric(Real r, Real z) {
    Real wr = (r - static_cast<Real>(3.0)) * static_cast<Real>(0.9523809523809523);
    Real wz = z * static_cast<Real>(0.6756756756756757);
    Real wz2 = wz * wz;
    return wr * wr + wz2 - static_cast<Real>(0.18) * wr * wz2;
}

__device__ __forceinline__ Real wall_quadrant(Real r, Real z) {
    if (z >= static_cast<Real>(0.0))
        return r >= static_cast<Real>(3.0) ? static_cast<Real>(1.0) : static_cast<Real>(2.0);
    return r < static_cast<Real>(3.0) ? static_cast<Real>(3.0) : static_cast<Real>(4.0);
}

__device__ __forceinline__ void eval_field_xyz(
    const Real* __restrict__ tab_psi,
    const Real* __restrict__ tab_pr,
    const Real* __restrict__ tab_pz,
    const Real* __restrict__ tab_prz,
    Real mx, Real my, Real mz, Real mr, Real ripple_amp,
    Real& bx_out, Real& by_out, Real& bz_out) {
    const Real inv_dr = static_cast<Real>(26.666666666666668);
    const Real inv_dz = static_cast<Real>(17.77777777777778);
    Real qr_raw = (mr - static_cast<Real>(1.8)) * inv_dr;
    Real qr0 = qr_raw < static_cast<Real>(0.0) ? static_cast<Real>(0.0) : qr_raw;
    Real qr = qr0 > static_cast<Real>(64.0) ? static_cast<Real>(64.0) : qr0;
    Real qz_raw = (mz + static_cast<Real>(1.8)) * inv_dz;
    Real qz0 = qz_raw < static_cast<Real>(0.0) ? static_cast<Real>(0.0) : qz_raw;
    Real qz = qz0 > static_cast<Real>(64.0) ? static_cast<Real>(64.0) : qz0;
    int ir_raw = static_cast<int>(std::floor(qr));
    int ir0 = ir_raw < 0 ? 0 : ir_raw;
    int ir = ir0 > 63 ? 63 : ir0;
    int iz_raw = static_cast<int>(std::floor(qz));
    int iz0 = iz_raw < 0 ? 0 : iz_raw;
    int iz = iz0 > 63 ? 63 : iz0;
    Real u = qr - static_cast<Real>(ir);
    Real v = qz - static_cast<Real>(iz);
    int c00 = ir * 65 + iz;
    int c10 = c00 + 65;
    int c01 = c00 + 1;
    int c11 = c10 + 1;
    Real psi_r = static_cast<Real>(0.0);
    Real psi_z = static_cast<Real>(0.0);

    if (c00 >= 0 && c11 < 4225) {
        Real p00 = tab_psi[c00], p10 = tab_psi[c10], p01 = tab_psi[c01], p11 = tab_psi[c11];
        Real rx00 = tab_pr[c00], rx10 = tab_pr[c10], rx01 = tab_pr[c01], rx11 = tab_pr[c11];
        Real zx00 = tab_pz[c00], zx10 = tab_pz[c10], zx01 = tab_pz[c01], zx11 = tab_pz[c11];
        Real rz00 = tab_prz[c00], rz10 = tab_prz[c10], rz01 = tab_prz[c01], rz11 = tab_prz[c11];

        Real u2 = u * u;
        Real u3 = u2 * u;
        Real hu00 = static_cast<Real>(2.0) * u3 - static_cast<Real>(3.0) * u2 + static_cast<Real>(1.0);
        Real hu10 = u3 - static_cast<Real>(2.0) * u2 + u;
        Real hu11 = u3 - u2;
        Real du00 = static_cast<Real>(6.0) * (u2 - u);
        Real du10 = static_cast<Real>(3.0) * u2 - static_cast<Real>(4.0) * u + static_cast<Real>(1.0);
        Real du11 = static_cast<Real>(3.0) * u2 - static_cast<Real>(2.0) * u;

        Real v2 = v * v;
        Real v3 = v2 * v;
        Real hv00 = static_cast<Real>(2.0) * v3 - static_cast<Real>(3.0) * v2 + static_cast<Real>(1.0);
        Real hv10 = v3 - static_cast<Real>(2.0) * v2 + v;
        Real hv11 = v3 - v2;
        Real dv00 = static_cast<Real>(6.0) * (v2 - v);
        Real dv10 = static_cast<Real>(3.0) * v2 - static_cast<Real>(4.0) * v + static_cast<Real>(1.0);
        Real dv11 = static_cast<Real>(3.0) * v2 - static_cast<Real>(2.0) * v;

        Real dp0 = p00 - p10;
        Real dp1 = p01 - p11;
        Real dzp0 = zx00 - zx10;
        Real dzp1 = zx01 - zx11;

        Real vz0 = p10 + hu00 * dp0 + hu10 * rx00 + hu11 * rx10;
        Real vz1 = p11 + hu00 * dp1 + hu10 * rx01 + hu11 * rx11;
        Real dz0 = zx10 + hu00 * dzp0 + hu10 * rz00 + hu11 * rz10;
        Real dz1 = zx11 + hu00 * dzp1 + hu10 * rz01 + hu11 * rz11;
        Real dr0 = du00 * dp0 + du10 * rx00 + du11 * rx10;
        Real dr1 = du00 * dp1 + du10 * rx01 + du11 * rx11;
        Real drz0 = du00 * dzp0 + du10 * rz00 + du11 * rz10;
        Real drz1 = du00 * dzp1 + du10 * rz01 + du11 * rz11;

        psi_r = (dr1 + hv00 * (dr0 - dr1) + hv10 * drz0 + hv11 * drz1) * inv_dr;
        psi_z = (dv00 * (vz0 - vz1) + dv10 * dz0 + dv11 * dz1) * inv_dz;
    }

    Real inv_r = static_cast<Real>(1.0) / mr;
    Real br = -psi_z * inv_r;
    Real bphi = static_cast<Real>(3.0) * inv_r;
    Real bz = psi_r * inv_r;
    Real c1 = mx * inv_r;
    Real s1 = my * inv_r;

    if (ripple_amp > static_cast<Real>(0.0)) {
        Real c2 = c1 * c1 - s1 * s1;
        Real s2 = static_cast<Real>(2.0) * c1 * s1;
        Real c3 = c2 * c1 - s2 * s1;
        Real s3 = s2 * c1 + c2 * s1;
        Real c6 = c3 * c3 - s3 * s3;
        Real s6 = static_cast<Real>(2.0) * c3 * s3;
        Real c9 = c6 * c3 - s6 * s3;
        Real s9 = s6 * c3 + c6 * s3;
        Real c18 = c9 * c9 - s9 * s9;
        Real s18 = static_cast<Real>(2.0) * c9 * s9;
        Real ur_raw = (mr - static_cast<Real>(1.8)) * static_cast<Real>(0.4166666666666667);
        Real ur0 = ur_raw < static_cast<Real>(0.0) ? static_cast<Real>(0.0) : ur_raw;
        Real ur = ur0 > static_cast<Real>(1.0) ? static_cast<Real>(1.0) : ur0;
        Real env = ripple_amp * ur * ur * ur;
        Real bphi_base = bphi;
        bphi = bphi_base * (static_cast<Real>(1.0) + env * c18);
        br = br - static_cast<Real>(0.15) * bphi_base * env * s18;
    }

    bx_out = br * c1 - bphi * s1;
    by_out = br * s1 + bphi * c1;
    bz_out = bz;
}

__global__ void step_first_epoch(
    const Real* __restrict__ bank_slab,
    const Real* __restrict__ tab_psi,
    const Real* __restrict__ tab_pr,
    const Real* __restrict__ tab_pz,
    const Real* __restrict__ tab_prz,
    Real* __restrict__ px_out, Real* __restrict__ py_out, Real* __restrict__ pz_out,
    Real* __restrict__ ux_out, Real* __restrict__ uy_out, Real* __restrict__ uz_out,
    Real* __restrict__ wall_out, Real* __restrict__ done_out,
    Real* __restrict__ edrift_out, Real* __restrict__ pdrift_out,
    int n, int steps, Real ripple_amp, Real coll_amp, int bank_seed) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    const Real half_dt = static_cast<Real>(0.02);
    const Real inv_c2 = static_cast<Real>(0.011814744801512288);
    const Real coll_drag = static_cast<Real>(1.0) - coll_amp * static_cast<Real>(0.02);
    const Real coll_kick = coll_amp * static_cast<Real>(0.15);

    int base = p * 8;
    Real x = bank_slab[base + 0];
    Real y = bank_slab[base + 1];
    Real z = bank_slab[base + 2];
    Real ux = bank_slab[base + 3];
    Real uy = bank_slab[base + 4];
    Real uz = bank_slab[base + 5];
    Real u2_init = bank_slab[base + 6];
    Real pphi_init = bank_slab[base + 7];
    Real gamma_init = std::sqrt(static_cast<Real>(1.0) + u2_init * inv_c2);
    Real inv_k0 = (gamma_init + static_cast<Real>(1.0)) / u2_init;
    Real hd_cur = half_dt / gamma_init;
    Real wall = static_cast<Real>(0.0);
    Real max_e = static_cast<Real>(0.0);
    Real max_pphi = static_cast<Real>(0.0);
    int step = 0;
    uint32_t pu = static_cast<uint32_t>(p);
    uint32_t su = static_cast<uint32_t>(bank_seed);

    while (step < steps && wall <= static_cast<Real>(0.0)) {
        Real mx = x + hd_cur * ux;
        Real my = y + hd_cur * uy;
        Real mz = z + hd_cur * uz;
        Real mr = std::sqrt(mx * mx + my * my);
        Real fx, fy, fz;
        eval_field_xyz(tab_psi, tab_pr, tab_pz, tab_prz, mx, my, mz, mr, ripple_amp, fx, fy, fz);
        Real tx = hd_cur * fx;
        Real ty = hd_cur * fy;
        Real tz = hd_cur * fz;
        Real sfac = static_cast<Real>(2.0) / (static_cast<Real>(1.0) + tx * tx + ty * ty + tz * tz);
        Real apx = ux + uy * tz - uz * ty;
        Real apy = uy + uz * tx - ux * tz;
        Real apz = uz + ux * ty - uy * tx;
        ux = ux + (apy * tz - apz * ty) * sfac;
        uy = uy + (apz * tx - apx * tz) * sfac;
        uz = uz + (apx * ty - apy * tx) * sfac;

        if (coll_amp > static_cast<Real>(0.0)) {
            uint32_t lane_base = static_cast<uint32_t>(step) * 2u + 16u;
            Real g1 = (rand_unit(pu, su, lane_base) - static_cast<Real>(0.5)) * static_cast<Real>(2.0);
            Real g2 = (rand_unit(pu, su, lane_base + 1u) - static_cast<Real>(0.5)) * static_cast<Real>(2.0);
            Real nux = ux * coll_drag + coll_kick * (uy * g1 - uz * g2);
            Real nuy = uy * coll_drag + coll_kick * (uz * g1 - ux * g2);
            Real nuz = uz * coll_drag + coll_kick * (ux * g1 - uy * g2);
            ux = nux; uy = nuy; uz = nuz;
        }

        Real u2_b = ux * ux + uy * uy + uz * uz;
        Real gamma_b = std::sqrt(static_cast<Real>(1.0) + u2_b * inv_c2);
        hd_cur = half_dt / gamma_b;
        Real nx = mx + hd_cur * ux;
        Real ny = my + hd_cur * uy;
        Real nz = mz + hd_cur * uz;
        Real nr = std::sqrt(nx * nx + ny * ny);
        step += 1;

        if (wall_metric(nr, nz) >= static_cast<Real>(1.0)) {
            Real lo = static_cast<Real>(0.0);
            Real hi = static_cast<Real>(1.0);
            for (int it = 0; it < 12; ++it) {
                Real mid = (lo + hi) * static_cast<Real>(0.5);
                Real bx_p = x + mid * (nx - x);
                Real by_p = y + mid * (ny - y);
                Real bz_p = z + mid * (nz - z);
                Real br_p = std::sqrt(bx_p * bx_p + by_p * by_p);
                if (wall_metric(br_p, bz_p) >= static_cast<Real>(1.0)) hi = mid;
                else lo = mid;
            }
            Real frac = (lo + hi) * static_cast<Real>(0.5);
            x = x + frac * (nx - x);
            y = y + frac * (ny - y);
            z = z + frac * (nz - z);
            Real hr = std::sqrt(x * x + y * y);
            wall = wall_quadrant(hr, z);
        } else {
            x = nx; y = ny; z = nz;
            Real pphi_cur = x * uy - y * ux + eval_psi_analytic(nr, z);
            Real p_err = std::fabs(pphi_cur - pphi_init);
            if (p_err > max_pphi) max_pphi = p_err;
        }

        Real k_cur = u2_b / (gamma_b + static_cast<Real>(1.0));
        Real e_err = std::fabs(k_cur * inv_k0 - static_cast<Real>(1.0));
        if (e_err > max_e) max_e = e_err;
    }

    px_out[p] = x; py_out[p] = y; pz_out[p] = z;
    ux_out[p] = ux; uy_out[p] = uy; uz_out[p] = uz;
    wall_out[p] = wall;
    done_out[p] = static_cast<Real>(step);
    edrift_out[p] = max_e;
    pdrift_out[p] = max_pphi;
}

__global__ void step_next_epoch(
    const Real* __restrict__ bank_slab,
    const Real* __restrict__ tab_psi,
    const Real* __restrict__ tab_pr,
    const Real* __restrict__ tab_pz,
    const Real* __restrict__ tab_prz,
    const Real* __restrict__ px_in, const Real* __restrict__ py_in, const Real* __restrict__ pz_in,
    const Real* __restrict__ ux_in, const Real* __restrict__ uy_in, const Real* __restrict__ uz_in,
    const Real* __restrict__ wall_in, const Real* __restrict__ done_in,
    const Real* __restrict__ edrift_in, const Real* __restrict__ pdrift_in,
    Real* __restrict__ px_out, Real* __restrict__ py_out, Real* __restrict__ pz_out,
    Real* __restrict__ ux_out, Real* __restrict__ uy_out, Real* __restrict__ uz_out,
    Real* __restrict__ wall_out, Real* __restrict__ done_out,
    Real* __restrict__ edrift_out, Real* __restrict__ pdrift_out,
    int n, int steps, Real ripple_amp, Real coll_amp, int bank_seed, int step_offset) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    const Real half_dt = static_cast<Real>(0.02);
    const Real inv_c2 = static_cast<Real>(0.011814744801512288);
    const Real coll_drag = static_cast<Real>(1.0) - coll_amp * static_cast<Real>(0.02);
    const Real coll_kick = coll_amp * static_cast<Real>(0.15);

    int base = p * 8;
    Real u2_init = bank_slab[base + 6];
    Real pphi_init = bank_slab[base + 7];
    Real inv_k0 = (std::sqrt(static_cast<Real>(1.0) + u2_init * inv_c2) + static_cast<Real>(1.0)) / u2_init;

    Real x = px_in[p], y = py_in[p], z = pz_in[p];
    Real ux = ux_in[p], uy = uy_in[p], uz = uz_in[p];
    Real wall = wall_in[p];
    Real done0 = done_in[p];
    Real max_e = edrift_in[p];
    Real max_pphi = pdrift_in[p];
    Real u2_start = ux * ux + uy * uy + uz * uz;
    Real hd_cur = half_dt / std::sqrt(static_cast<Real>(1.0) + u2_start * inv_c2);
    int step = 0;
    uint32_t pu = static_cast<uint32_t>(p);
    uint32_t su = static_cast<uint32_t>(bank_seed);

    while (step < steps && wall <= static_cast<Real>(0.0)) {
        Real mx = x + hd_cur * ux;
        Real my = y + hd_cur * uy;
        Real mz = z + hd_cur * uz;
        Real mr = std::sqrt(mx * mx + my * my);
        Real fx, fy, fz;
        eval_field_xyz(tab_psi, tab_pr, tab_pz, tab_prz, mx, my, mz, mr, ripple_amp, fx, fy, fz);
        Real tx = hd_cur * fx;
        Real ty = hd_cur * fy;
        Real tz = hd_cur * fz;
        Real sfac = static_cast<Real>(2.0) / (static_cast<Real>(1.0) + tx * tx + ty * ty + tz * tz);
        Real apx = ux + uy * tz - uz * ty;
        Real apy = uy + uz * tx - ux * tz;
        Real apz = uz + ux * ty - uy * tx;
        ux = ux + (apy * tz - apz * ty) * sfac;
        uy = uy + (apz * tx - apx * tz) * sfac;
        uz = uz + (apx * ty - apy * tx) * sfac;

        if (coll_amp > static_cast<Real>(0.0)) {
            uint32_t lane_base = static_cast<uint32_t>(step_offset + step) * 2u + 16u;
            Real g1 = (rand_unit(pu, su, lane_base) - static_cast<Real>(0.5)) * static_cast<Real>(2.0);
            Real g2 = (rand_unit(pu, su, lane_base + 1u) - static_cast<Real>(0.5)) * static_cast<Real>(2.0);
            Real nux = ux * coll_drag + coll_kick * (uy * g1 - uz * g2);
            Real nuy = uy * coll_drag + coll_kick * (uz * g1 - ux * g2);
            Real nuz = uz * coll_drag + coll_kick * (ux * g1 - uy * g2);
            ux = nux; uy = nuy; uz = nuz;
        }

        Real u2_b = ux * ux + uy * uy + uz * uz;
        Real gamma_b = std::sqrt(static_cast<Real>(1.0) + u2_b * inv_c2);
        hd_cur = half_dt / gamma_b;
        Real nx = mx + hd_cur * ux;
        Real ny = my + hd_cur * uy;
        Real nz = mz + hd_cur * uz;
        Real nr = std::sqrt(nx * nx + ny * ny);
        step += 1;

        if (wall_metric(nr, nz) >= static_cast<Real>(1.0)) {
            Real lo = static_cast<Real>(0.0);
            Real hi = static_cast<Real>(1.0);
            for (int it = 0; it < 12; ++it) {
                Real mid = (lo + hi) * static_cast<Real>(0.5);
                Real bx_p = x + mid * (nx - x);
                Real by_p = y + mid * (ny - y);
                Real bz_p = z + mid * (nz - z);
                Real br_p = std::sqrt(bx_p * bx_p + by_p * by_p);
                if (wall_metric(br_p, bz_p) >= static_cast<Real>(1.0)) hi = mid;
                else lo = mid;
            }
            Real frac = (lo + hi) * static_cast<Real>(0.5);
            x = x + frac * (nx - x);
            y = y + frac * (ny - y);
            z = z + frac * (nz - z);
            Real hr = std::sqrt(x * x + y * y);
            wall = wall_quadrant(hr, z);
        } else {
            x = nx; y = ny; z = nz;
            Real pphi_cur = x * uy - y * ux + eval_psi_analytic(nr, z);
            Real p_err = std::fabs(pphi_cur - pphi_init);
            if (p_err > max_pphi) max_pphi = p_err;
        }

        Real k_cur = u2_b / (gamma_b + static_cast<Real>(1.0));
        Real e_err = std::fabs(k_cur * inv_k0 - static_cast<Real>(1.0));
        if (e_err > max_e) max_e = e_err;
    }

    px_out[p] = x; py_out[p] = y; pz_out[p] = z;
    ux_out[p] = ux; uy_out[p] = uy; uz_out[p] = uz;
    wall_out[p] = wall;
    done_out[p] = done0 + static_cast<Real>(step);
    edrift_out[p] = max_e;
    pdrift_out[p] = max_pphi;
}

__global__ void reduce_blocks(
    const Real* __restrict__ px, const Real* __restrict__ py, const Real* __restrict__ pz,
    const Real* __restrict__ wall, const Real* __restrict__ done,
    const Real* __restrict__ edrift, const Real* __restrict__ pdrift,
    Real* __restrict__ blk_m0, Real* __restrict__ blk_m1, Real* __restrict__ blk_m2,
    Real* __restrict__ blk_m3, Real* __restrict__ blk_m4, Real* __restrict__ blk_steps,
    Real* __restrict__ blk_max_e, Real* __restrict__ blk_max_pphi,
    Real* __restrict__ blk_fx, Real* __restrict__ blk_fy, Real* __restrict__ blk_fz,
    Real* __restrict__ blk_fw, Real* __restrict__ blk_fd,
    Real* __restrict__ blk_lx, Real* __restrict__ blk_ly, Real* __restrict__ blk_lz,
    Real* __restrict__ blk_lw, Real* __restrict__ blk_ld,
    int num_blocks) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= num_blocks) return;
    int base = b * 256;
    Real m0 = 0, m1 = 0, m2 = 0, m3 = 0, m4 = 0, s_steps = 0, me = 0, mp = 0;
    for (int k = 0; k < 256; ++k) {
        int idx = base + k;
        Real w = wall[idx];
        if (w < static_cast<Real>(0.5)) m0 += static_cast<Real>(1.0);
        else if (w < static_cast<Real>(1.5)) m1 += static_cast<Real>(1.0);
        else if (w < static_cast<Real>(2.5)) m2 += static_cast<Real>(1.0);
        else if (w < static_cast<Real>(3.5)) m3 += static_cast<Real>(1.0);
        else m4 += static_cast<Real>(1.0);
        s_steps += done[idx];
        Real e = edrift[idx];
        if (e > me) me = e;
        Real pd = pdrift[idx];
        if (pd > mp) mp = pd;
    }
    int last_idx = base + 255;
    blk_m0[b] = m0; blk_m1[b] = m1; blk_m2[b] = m2; blk_m3[b] = m3; blk_m4[b] = m4;
    blk_steps[b] = s_steps; blk_max_e[b] = me; blk_max_pphi[b] = mp;
    blk_fx[b] = px[base]; blk_fy[b] = py[base]; blk_fz[b] = pz[base];
    blk_fw[b] = wall[base]; blk_fd[b] = done[base];
    blk_lx[b] = px[last_idx]; blk_ly[b] = py[last_idx]; blk_lz[b] = pz[last_idx];
    blk_lw[b] = wall[last_idx]; blk_ld[b] = done[last_idx];
}

struct TimedStage {
    cudaEvent_t start, stop;
    int kind; // 0=tab, 1=init, 2=first, 3=next, 4=red
};

static Real* alloc_dev(size_t count) {
    Real* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, count * sizeof(Real)));
    return p;
}

static bool parse_int_arg(const char* s, int& out) {
    if (!s || *s == '\0') return false;
    char* end = nullptr;
    long v = std::strtol(s, &end, 10);
    if (*end != '\0' || v < -2147483648L || v > 2147483647L) return false;
    out = static_cast<int>(v);
    return true;
}

int main(int argc, char** argv) {
    // Defaults match simulations/fusion-containment/scale/src/main.fab (plus optional block_size=256).
    int particles = 65536;
    int steps = 250;
    int epochs = 2;
    int num_banks = 2;
    int ripple_bps = 0;
    int coll_bps = 0;
    int block_size = 256;

    if (argc > 8) {
        std::fprintf(stderr, "fusion_scale: expected at most 7 positional args: "
                             "[particles [steps [epochs [banks [ripple_bps [coll_bps [block_size]]]]]]]\n");
        return 2;
    }
    if (argc > 1 && !parse_int_arg(argv[1], particles)) { std::fprintf(stderr, "fusion_scale: invalid particles\n"); return 2; }
    if (argc > 2 && !parse_int_arg(argv[2], steps)) { std::fprintf(stderr, "fusion_scale: invalid steps\n"); return 2; }
    if (argc > 3 && !parse_int_arg(argv[3], epochs)) { std::fprintf(stderr, "fusion_scale: invalid epochs\n"); return 2; }
    if (argc > 4 && !parse_int_arg(argv[4], num_banks)) { std::fprintf(stderr, "fusion_scale: invalid banks\n"); return 2; }
    if (argc > 5 && !parse_int_arg(argv[5], ripple_bps)) { std::fprintf(stderr, "fusion_scale: invalid ripple_bps\n"); return 2; }
    if (argc > 6 && !parse_int_arg(argv[6], coll_bps)) { std::fprintf(stderr, "fusion_scale: invalid coll_bps\n"); return 2; }
    if (argc > 7 && !parse_int_arg(argv[7], block_size)) { std::fprintf(stderr, "fusion_scale: invalid block_size\n"); return 2; }

    if (particles < 2048 || (particles % 2048) != 0 || particles > 262144000) {
        std::fprintf(stderr, "fusion_scale: particles must be a multiple of 2048 in [2048, 262144000]\n");
        return 2;
    }
    if (steps < 1 || steps > 50000) {
        std::fprintf(stderr, "fusion_scale: steps per epoch must be in [1, 50000]\n");
        return 2;
    }
    if (epochs < 1 || epochs > 64) {
        std::fprintf(stderr, "fusion_scale: epochs must be in [1, 64]\n");
        return 2;
    }
    if (num_banks < 1 || num_banks > 512) {
        std::fprintf(stderr, "fusion_scale: banks must be in [1, 512]\n");
        return 2;
    }
    if (ripple_bps < 0 || ripple_bps > 1000) {
        std::fprintf(stderr, "fusion_scale: ripple_bps must be in [0, 1000]\n");
        return 2;
    }
    if (coll_bps < 0 || coll_bps > 1000) {
        std::fprintf(stderr, "fusion_scale: coll_bps must be in [0, 1000]\n");
        return 2;
    }
    if (block_size < 32 || block_size > 1024 || (block_size % 32) != 0) {
        std::fprintf(stderr, "fusion_scale: block_size must be a multiple of 32 in [32, 1024]\n");
        return 2;
    }

    // Warm up CUDA primary context outside execution_ns (matches Faber's admit vs execution_ns)
    CUDA_CHECK(cudaFree(0));

    auto t_exec_start = std::chrono::steady_clock::now();

    Real ripple_r = static_cast<Real>(static_cast<double>(ripple_bps) * 0.0001);
    Real coll_r = static_cast<Real>(static_cast<double>(coll_bps) * 0.0001);
    size_t n_u = static_cast<size_t>(particles);
    size_t s_len = n_u * 8;
    int num_blocks = particles / 256;
    size_t b_u = static_cast<size_t>(num_blocks);

    Real* tab_psi = alloc_dev(TABLE_LEN);
    Real* tab_pr = alloc_dev(TABLE_LEN);
    Real* tab_pz = alloc_dev(TABLE_LEN);
    Real* tab_prz = alloc_dev(TABLE_LEN);

    std::vector<Real*> banks(num_banks);
    for (int k = 0; k < num_banks; ++k) banks[k] = alloc_dev(s_len);

    Real *px_a = alloc_dev(n_u), *py_a = alloc_dev(n_u), *pz_a = alloc_dev(n_u);
    Real *ux_a = alloc_dev(n_u), *uy_a = alloc_dev(n_u), *uz_a = alloc_dev(n_u);
    Real *w_a = alloc_dev(n_u), *d_a = alloc_dev(n_u), *e_a = alloc_dev(n_u), *p_a = alloc_dev(n_u);

    Real *px_b = alloc_dev(n_u), *py_b = alloc_dev(n_u), *pz_b = alloc_dev(n_u);
    Real *ux_b = alloc_dev(n_u), *uy_b = alloc_dev(n_u), *uz_b = alloc_dev(n_u);
    Real *w_b = alloc_dev(n_u), *d_b = alloc_dev(n_u), *e_b = alloc_dev(n_u), *p_b = alloc_dev(n_u);

    Real *f_blk[18], *l_blk[18];
    for (int i = 0; i < 18; ++i) {
        f_blk[i] = alloc_dev(b_u);
        l_blk[i] = alloc_dev(b_u);
    }

    std::vector<TimedStage> stages;
    auto push_stage = [&](int kind) -> TimedStage& {
        TimedStage st;
        CUDA_CHECK(cudaEventCreate(&st.start));
        CUDA_CHECK(cudaEventCreate(&st.stop));
        st.kind = kind;
        stages.push_back(st);
        return stages.back();
    };

    auto t_compute_start = std::chrono::steady_clock::now();

    // 1. Field table
    {
        auto& st = push_stage(0);
        CUDA_CHECK(cudaEventRecord(st.start));
        init_field_table<<<(TABLE_LEN + block_size - 1) / block_size, block_size>>>(tab_psi, tab_pr, tab_pz, tab_prz);
        CUDA_CHECK(cudaEventRecord(st.stop));
    }

    // 2. Bank slabs
    int grid_s = static_cast<int>((s_len + block_size - 1) / block_size);
    for (int k = 0; k < num_banks; ++k) {
        int bseed = 107 + k * 13;
        auto& st = push_stage(1);
        CUDA_CHECK(cudaEventRecord(st.start));
        init_bank_slab<<<grid_s, block_size>>>(banks[k], static_cast<int>(s_len), bseed);
        CUDA_CHECK(cudaEventRecord(st.stop));
    }

    // 3. Multi-epoch integration + block reduction
    int grid_n = (particles + block_size - 1) / block_size;
    int grid_b = (num_blocks + block_size - 1) / block_size;
    int extra_epochs = epochs - 1;
    int odd_final = epochs % 2;

    for (int k = 0; k < num_banks; ++k) {
        int bseed = 107 + k * 13;
        {
            auto& st = push_stage(2);
            CUDA_CHECK(cudaEventRecord(st.start));
            step_first_epoch<<<grid_n, block_size>>>(
                banks[k], tab_psi, tab_pr, tab_pz, tab_prz,
                px_a, py_a, pz_a, ux_a, uy_a, uz_a, w_a, d_a, e_a, p_a,
                particles, steps, ripple_r, coll_r, bseed);
            CUDA_CHECK(cudaEventRecord(st.stop));
        }
        for (int ep = 0; ep < extra_epochs; ++ep) {
            int off = (ep + 1) * steps;
            auto& st = push_stage(3);
            CUDA_CHECK(cudaEventRecord(st.start));
            if (ep % 2 == 0) {
                step_next_epoch<<<grid_n, block_size>>>(
                    banks[k], tab_psi, tab_pr, tab_pz, tab_prz,
                    px_a, py_a, pz_a, ux_a, uy_a, uz_a, w_a, d_a, e_a, p_a,
                    px_b, py_b, pz_b, ux_b, uy_b, uz_b, w_b, d_b, e_b, p_b,
                    particles, steps, ripple_r, coll_r, bseed, off);
            } else {
                step_next_epoch<<<grid_n, block_size>>>(
                    banks[k], tab_psi, tab_pr, tab_pz, tab_prz,
                    px_b, py_b, pz_b, ux_b, uy_b, uz_b, w_b, d_b, e_b, p_b,
                    px_a, py_a, pz_a, ux_a, uy_a, uz_a, w_a, d_a, e_a, p_a,
                    particles, steps, ripple_r, coll_r, bseed, off);
            }
            CUDA_CHECK(cudaEventRecord(st.stop));
        }
        Real** dst = (k == 0) ? f_blk : l_blk;
        auto& st = push_stage(4);
        CUDA_CHECK(cudaEventRecord(st.start));
        if (odd_final == 1) {
            reduce_blocks<<<grid_b, block_size>>>(
                px_a, py_a, pz_a, w_a, d_a, e_a, p_a,
                dst[0], dst[1], dst[2], dst[3], dst[4], dst[5], dst[6], dst[7],
                dst[8], dst[9], dst[10], dst[11], dst[12], dst[13], dst[14], dst[15], dst[16], dst[17],
                num_blocks);
        } else {
            reduce_blocks<<<grid_b, block_size>>>(
                px_b, py_b, pz_b, w_b, d_b, e_b, p_b,
                dst[0], dst[1], dst[2], dst[3], dst[4], dst[5], dst[6], dst[7],
                dst[8], dst[9], dst[10], dst[11], dst[12], dst[13], dst[14], dst[15], dst[16], dst[17],
                num_blocks);
        }
        CUDA_CHECK(cudaEventRecord(st.stop));
    }

    // Read back bank 0 block summaries
    std::vector<Real> h_f[8];
    for (int i = 0; i < 8; ++i) {
        h_f[i].resize(b_u);
        CUDA_CHECK(cudaMemcpy(h_f[i].data(), f_blk[i], b_u * sizeof(Real), cudaMemcpyDeviceToHost));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    auto t_compute_end = std::chrono::steady_clock::now();

    int64_t sum_m[5] = {0, 0, 0, 0, 0};
    int64_t sum_steps = 0;
    double max_e_drift = 0.0, max_pphi_drift = 0.0;
    for (int b = 0; b < num_blocks; ++b) {
        for (int q = 0; q < 5; ++q) sum_m[q] += std::llround(static_cast<double>(h_f[q][b]));
        sum_steps += std::llround(static_cast<double>(h_f[5][b]));
        double eb = static_cast<double>(h_f[6][b]);
        double pb = static_cast<double>(h_f[7][b]);
        if (eb > max_e_drift) max_e_drift = eb;
        if (pb > max_pphi_drift) max_pphi_drift = pb;
    }

    auto t_exec_end = std::chrono::steady_clock::now();

    double stage_ms[5] = {0, 0, 0, 0, 0};
    double gpu_busy_ms = 0.0;
    for (auto& st : stages) {
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, st.start, st.stop));
        stage_ms[st.kind] += ms;
        gpu_busy_ms += ms;
        CUDA_CHECK(cudaEventDestroy(st.start));
        CUDA_CHECK(cudaEventDestroy(st.stop));
    }

    double exec_ms = std::chrono::duration<double, std::milli>(t_exec_end - t_exec_start).count();
    double compute_ms = std::chrono::duration<double, std::milli>(t_compute_end - t_compute_start).count();
    double tot_steps = static_cast<double>(sum_steps) * static_cast<double>(num_banks);
    double gsteps_gpu = tot_steps / (gpu_busy_ms * 1e-3) / 1e9;
    double gsteps_exec = tot_steps / (exec_ms * 1e-3) / 1e9;

    std::printf("nvcc_ref,precision,%s,particles,%d,banks,%d,epochs,%d,steps,%d,block,%d\n",
                PREC_LABEL, particles, num_banks, epochs, steps, block_size);
    std::printf("nvcc_ref,bank0_census,%lld,%lld,%lld,%lld,%lld,bank0_steps,%lld\n",
                (long long)sum_m[0], (long long)sum_m[1], (long long)sum_m[2],
                (long long)sum_m[3], (long long)sum_m[4], (long long)sum_steps);
    std::printf("nvcc_ref,conservation,max_e_drift,%.17g,max_pphi_drift,%.17g\n",
                max_e_drift, max_pphi_drift);
    std::printf("nvcc_ref,timing,gpu_busy_ms,%.3f,compute_ms,%.3f,exec_ms,%.3f,gsteps_gpu,%.3f,gsteps_exec,%.3f\n",
                gpu_busy_ms, compute_ms, exec_ms, gsteps_gpu, gsteps_exec);
    std::printf("nvcc_ref,stages_ms,tab,%.3f,init,%.3f,first,%.3f,next,%.3f,reduce,%.3f\n",
                stage_ms[0], stage_ms[1], stage_ms[2], stage_ms[3], stage_ms[4]);

    for (auto* p : banks) CUDA_CHECK(cudaFree(p));
    CUDA_CHECK(cudaFree(tab_psi)); CUDA_CHECK(cudaFree(tab_pr));
    CUDA_CHECK(cudaFree(tab_pz)); CUDA_CHECK(cudaFree(tab_prz));
    CUDA_CHECK(cudaFree(px_a)); CUDA_CHECK(cudaFree(py_a)); CUDA_CHECK(cudaFree(pz_a));
    CUDA_CHECK(cudaFree(ux_a)); CUDA_CHECK(cudaFree(uy_a)); CUDA_CHECK(cudaFree(uz_a));
    CUDA_CHECK(cudaFree(w_a)); CUDA_CHECK(cudaFree(d_a)); CUDA_CHECK(cudaFree(e_a)); CUDA_CHECK(cudaFree(p_a));
    CUDA_CHECK(cudaFree(px_b)); CUDA_CHECK(cudaFree(py_b)); CUDA_CHECK(cudaFree(pz_b));
    CUDA_CHECK(cudaFree(ux_b)); CUDA_CHECK(cudaFree(uy_b)); CUDA_CHECK(cudaFree(uz_b));
    CUDA_CHECK(cudaFree(w_b)); CUDA_CHECK(cudaFree(d_b)); CUDA_CHECK(cudaFree(e_b)); CUDA_CHECK(cudaFree(p_b));
    for (int i = 0; i < 18; ++i) { CUDA_CHECK(cudaFree(f_blk[i])); CUDA_CHECK(cudaFree(l_blk[i])); }
    return 0;
}
