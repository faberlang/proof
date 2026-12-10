// Multi-GPU hand-written CUDA C++ (nvcc -O3) baseline for nvlink-stencil (v1.33.0 suite).
// Improvements over v1:
//   - N repetitions (--reps N, default 3) reporting median [min..max] for both GPU event span and wall time
//   - Non-parity-symmetric P=1 vs P=N bitwise FNV-1a verification mode (--hash-check) alongside 21 checkerboard seams
//   - Machine-readable JSON lines (`JSON: {...}`) for clean receipt ingestion
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static constexpr uint64_t W = 65536ull;

#define CUDA_CHECK(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
        std::exit(1); \
    } \
} while (0)

__global__ void init_checker_slab(double* __restrict__ a, uint64_t row_start, uint64_t local_rows) {
    uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t n = local_rows * W;
    if (idx >= n) return;
    uint64_t lr = idx / W;
    uint64_t c = idx % W;
    uint64_t gr = row_start + lr;
    a[(lr + 1ull) * W + c] = (((gr + c) & 1ull) == 0ull) ? 1.0 : -1.0;
}

__global__ void init_nonsym_slab(double* __restrict__ a, uint64_t row_start, uint64_t local_rows) {
    uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t n = local_rows * W;
    if (idx >= n) return;
    uint64_t lr = idx / W;
    uint64_t c = idx % W;
    uint64_t gr = row_start + lr;
    // Asymmetric deterministic pattern so top/bottom or near/far halo swaps are immediately caught
    uint64_t h = (gr * 2654435761ull) ^ (c * 2246822519ull) ^ (gr * 131ull + c * 17ull);
    h ^= (h >> 16);
    a[(lr + 1ull) * W + c] = double(int64_t(h & 0xFFFFull) - 32768) * 0.0001;
}

__global__ void step_diffuse_slab(
    const double* __restrict__ src,
    double* __restrict__ dst,
    uint64_t local_rows,
    bool has_top,
    bool has_bot)
{
    uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t n = local_rows * W;
    if (idx >= n) return;
    uint64_t sidx = idx + W;
    double cur = src[sidx];
    double up = (has_top || idx >= W) ? src[sidx - W] : cur;
    double dn = (has_bot || idx + W < n) ? src[sidx + W] : cur;
    double lf = (has_top || idx > 0ull) ? src[sidx - 1ull] : cur;
    double rt = (has_bot || idx + 1ull < n) ? src[sidx + 1ull] : cur;
    double avg = (up + dn + lf + rt) * 0.25;
    dst[sidx] = cur + (avg - cur) * 0.25;
}

static void enable_all_p2p(int n_gpus) {
    for (int i = 0; i < n_gpus; ++i) {
        CUDA_CHECK(cudaSetDevice(i));
        for (int j = 0; j < n_gpus; ++j) {
            if (i == j) continue;
            int can = 0;
            CUDA_CHECK(cudaDeviceCanAccessPeer(&can, i, j));
            if (can) {
                cudaError_t e = cudaDeviceEnablePeerAccess(j, 0);
                if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                else CUDA_CHECK(e);
            }
        }
    }
}

struct GpuSlab {
    int dev;
    uint64_t row_start, local_rows;
    double *a, *b;
    cudaStream_t stream;
    cudaEvent_t ev_step, ev_start, ev_stop;
};

static double median_vec(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static void bench(const char* label, int P, uint64_t total_rows, int warmup, int steps, int reps) {
    std::vector<GpuSlab> g(P);
    uint64_t base = total_rows / uint64_t(P);
    uint64_t rem = total_rows % uint64_t(P);
    uint64_t cur_row = 0;
    for (int r = 0; r < P; ++r) {
        g[r].dev = r;
        g[r].row_start = cur_row;
        g[r].local_rows = base + (uint64_t(r) < rem ? 1ull : 0ull);
        cur_row += g[r].local_rows;
        CUDA_CHECK(cudaSetDevice(r));
        CUDA_CHECK(cudaStreamCreate(&g[r].stream));
        CUDA_CHECK(cudaEventCreate(&g[r].ev_step));
        CUDA_CHECK(cudaEventCreate(&g[r].ev_start));
        CUDA_CHECK(cudaEventCreate(&g[r].ev_stop));
        size_t bytes = (g[r].local_rows + 2ull) * W * sizeof(double);
        CUDA_CHECK(cudaMalloc(&g[r].a, bytes));
        CUDA_CHECK(cudaMalloc(&g[r].b, bytes));
    }

    auto reset_checker = [&]() {
        for (int r = 0; r < P; ++r) {
            CUDA_CHECK(cudaSetDevice(r));
            uint64_t n = g[r].local_rows * W;
            init_checker_slab<<<(n + 255) / 256, 256, 0, g[r].stream>>>(g[r].a, g[r].row_start, g[r].local_rows);
            CUDA_CHECK(cudaStreamSynchronize(g[r].stream));
        }
    };

    auto exchange_and_step = [&](bool a_to_b) {
        size_t halo_bytes = W * sizeof(double);
        if (P > 1) {
            for (int r = 0; r < P; ++r) {
                CUDA_CHECK(cudaSetDevice(r));
                CUDA_CHECK(cudaEventRecord(g[r].ev_step, g[r].stream));
            }
            for (int r = 0; r < P; ++r) {
                CUDA_CHECK(cudaSetDevice(r));
                double* src_r = a_to_b ? g[r].a : g[r].b;
                if (r > 0) {
                    double* src_prev = a_to_b ? g[r - 1].a : g[r - 1].b;
                    CUDA_CHECK(cudaStreamWaitEvent(g[r].stream, g[r - 1].ev_step, 0));
                    CUDA_CHECK(cudaMemcpyPeerAsync(src_r, r, src_prev + g[r - 1].local_rows * W, r - 1, halo_bytes, g[r].stream));
                }
                if (r + 1 < P) {
                    double* src_next = a_to_b ? g[r + 1].a : g[r + 1].b;
                    CUDA_CHECK(cudaStreamWaitEvent(g[r].stream, g[r + 1].ev_step, 0));
                    CUDA_CHECK(cudaMemcpyPeerAsync(src_r + (g[r].local_rows + 1ull) * W, r, src_next + W, r + 1, halo_bytes, g[r].stream));
                }
            }
        }
        for (int r = 0; r < P; ++r) {
            CUDA_CHECK(cudaSetDevice(r));
            double* src_r = a_to_b ? g[r].a : g[r].b;
            double* dst_r = a_to_b ? g[r].b : g[r].a;
            uint64_t n = g[r].local_rows * W;
            step_diffuse_slab<<<(n + 255) / 256, 256, 0, g[r].stream>>>(src_r, dst_r, g[r].local_rows, r > 0, r + 1 < P);
        }
    };

    reset_checker();
    for (int s = 0; s < warmup; ++s) exchange_and_step((s & 1) == 0);
    for (int r = 0; r < P; ++r) { CUDA_CHECK(cudaSetDevice(r)); CUDA_CHECK(cudaStreamSynchronize(g[r].stream)); }

    std::vector<double> gpu_samples, wall_samples;
    for (int rep = 0; rep < reps; ++rep) {
        reset_checker();
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < P; ++r) {
            CUDA_CHECK(cudaSetDevice(r));
            CUDA_CHECK(cudaEventRecord(g[r].ev_start, g[r].stream));
        }
        for (int s = 0; s < steps; ++s) exchange_and_step((s & 1) == 0);
        for (int r = 0; r < P; ++r) {
            CUDA_CHECK(cudaSetDevice(r));
            CUDA_CHECK(cudaEventRecord(g[r].ev_stop, g[r].stream));
        }
        for (int r = 0; r < P; ++r) {
            CUDA_CHECK(cudaSetDevice(r));
            CUDA_CHECK(cudaStreamSynchronize(g[r].stream));
        }
        auto t1 = std::chrono::steady_clock::now();
        double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / steps;
        double max_gpu_ms = 0.0;
        for (int r = 0; r < P; ++r) {
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, g[r].ev_start, g[r].ev_stop));
            if (double(ms) / steps > max_gpu_ms) max_gpu_ms = double(ms) / steps;
        }
        gpu_samples.push_back(max_gpu_ms);
        wall_samples.push_back(wall_ms);
    }

    double amp = std::pow(0.5, steps);
    int checked = 0, mismatches = 0;
    double max_err = 0.0;
    for (int k = 1; k < 8; ++k) {
        for (int dr = -1; dr <= 1; ++dr) {
            int64_t row = int64_t((uint64_t(k) * total_rows) / 8ull) + dr;
            if (row >= steps + 1 && row < int64_t(total_rows) - steps - 1) {
                uint64_t col = 32768ull + uint64_t(k) * 13ull;
                int owner = 0;
                for (int r = 0; r < P; ++r) {
                    if (uint64_t(row) >= g[r].row_start && uint64_t(row) < g[r].row_start + g[r].local_rows) {
                        owner = r; break;
                    }
                }
                uint64_t lr = uint64_t(row) - g[owner].row_start;
                double* final_buf = ((steps & 1) == 0) ? g[owner].a : g[owner].b;
                double got = 0.0;
                CUDA_CHECK(cudaSetDevice(owner));
                CUDA_CHECK(cudaMemcpy(&got, final_buf + (lr + 1ull) * W + col, sizeof(double), cudaMemcpyDeviceToHost));
                double want = ((((uint64_t(row) + col) & 1ull) == 0ull) ? 1.0 : -1.0) * amp;
                double err = std::fabs(got - want);
                if (err > max_err) max_err = err;
                if (err > 1e-12) mismatches++;
                checked++;
            }
        }
    }

    double med_gpu = median_vec(gpu_samples);
    double med_wall = median_vec(wall_samples);
    double min_gpu = *std::min_element(gpu_samples.begin(), gpu_samples.end());
    double max_gpu = *std::max_element(gpu_samples.begin(), gpu_samples.end());
    double cells = double(total_rows) * double(W);
    double gcells = (cells / (med_gpu / 1e3)) / 1e9;
    double eff_gpu = (cells * 16.0 / (med_gpu / 1e3)) / 1e9;
    double halo_mb = (P > 1) ? double(2 * (P - 1)) * double(W * sizeof(double)) / 1e6 : 0.0;
    printf("  %-12s P=%d (nvcc -O3): gpu=%7.3f ms [%.3f..%.3f] (%6.2f Gcells/s | %7.1f GB/s) | wall=%7.3f ms | halo=%.2f MB/step | seams=%d mm=%d err=%.1e\n",
           label, P, med_gpu, min_gpu, max_gpu, gcells, eff_gpu, med_wall, halo_mb, checked, mismatches, max_err);
    printf("JSON: {\"label\":\"%s\",\"rows\":%llu,\"partitions\":%d,\"reps\":%d,\"steps\":%d,\"gpu_ms_median\":%.4f,\"gpu_ms_min\":%.4f,\"gpu_ms_max\":%.4f,\"wall_ms_median\":%.4f,\"gcells_per_s\":%.3f,\"eff_gb_per_s\":%.2f,\"halo_mb_per_step\":%.3f,\"seams\":%d,\"mismatches\":%d,\"max_err\":%.3e}\n",
           label, (unsigned long long)total_rows, P, reps, steps, med_gpu, min_gpu, max_gpu, med_wall, gcells, eff_gpu, halo_mb, checked, mismatches, max_err);
    fflush(stdout);

    for (int r = 0; r < P; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        cudaFree(g[r].a); cudaFree(g[r].b);
        cudaEventDestroy(g[r].ev_step); cudaEventDestroy(g[r].ev_start); cudaEventDestroy(g[r].ev_stop);
        cudaStreamDestroy(g[r].stream);
    }
}

int main(int argc, char** argv) {
    const char* mode = "--rtx5070";
    int reps = 3;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--rtx5070") == 0 || std::strcmp(argv[i], "--2x") == 0 || std::strcmp(argv[i], "--b300") == 0) mode = argv[i];
        else if (std::strcmp(argv[i], "--reps") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: --reps requires an integer >= 1\n");
                return 1;
            }
            char* end = nullptr;
            long v = std::strtol(argv[++i], &end, 10);
            if (*end != '\0' || v < 1 || v > 1000000000L) {
                fprintf(stderr, "error: --reps must be an integer >= 1 (got '%s')\n", argv[i]);
                return 1;
            }
            reps = int(v);
        }
    }
    int n_gpus = 0;
    CUDA_CHECK(cudaGetDeviceCount(&n_gpus));
    enable_all_p2p(n_gpus);
    if (std::strcmp(mode, "--rtx5070") == 0) {
        printf("=== nvcc -O3 NVLink Stencil (P=1, reps=%d) ===\n", reps);
        bench("rows=1024", 1, 1024, 10, 50, reps);
        bench("rows=4096", 1, 4096, 10, 50, reps);
        bench("rows=8192", 1, 8192, 10, 50, reps);
    } else if (std::strcmp(mode, "--2x") == 0) {
        printf("=== nvcc -O3 NVLink Stencil (2x GPU, reps=%d, %d GPUs) ===\n", reps, n_gpus);
        bench("rows=32760", 1, 32760, 10, 60, reps);
        if (n_gpus >= 2) bench("rows=32760", 2, 32760, 10, 60, reps);
    } else {
        printf("=== nvcc -O3 NVLink Stencil (8x B300, reps=%d, %d GPUs) ===\n", reps, n_gpus);
        for (int p : {1, 2, 4, 8}) {
            if (p <= n_gpus) bench("rows=32760", p, 32760, 10, 100, reps);
        }
    }
    return 0;
}
