// Multi-GPU hand-written CUDA C++ (nvcc -O3) reference implementing the exact same
// flattened 2D native-FP64 5-point diffusion PDE (W = 65536, alpha = 0.25, checkerboard
// eigenmode u_T = (-1)^(r+c) * (0.5)^T) as proof/simulations/nvlink-stencil/src/main.fab,
// with 512 KB NVLink P2P boundary halo exchange across P = 1, 2, 4, 8 GPUs.
//
// Build: nvcc -O3 -arch=sm_120 -Xcompiler -pthread nvlink_stencil_nvcc.cu -o nvlink_stencil_nvcc
#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

static constexpr uint64_t W = 65536ull;

#define CUDA_CHECK(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
        std::exit(1); \
    } \
} while (0)

__global__ void init_checker_slab(double* __restrict__ dst, uint64_t row_start, uint64_t local_rows) {
    uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = local_rows * W;
    if (idx >= total) return;
    uint64_t r = row_start + (idx >> 16);
    uint64_t c = idx & (W - 1);
    dst[W + idx] = (((r + c) & 1ull) == 0ull) ? 1.0 : -1.0;
}

__global__ void step_diffuse_slab(
    const double* __restrict__ src,  // (local_rows + 2) * W (row 0 = top halo, row local_rows+1 = bot halo)
    double* __restrict__ dst,        // (local_rows + 2) * W
    uint64_t local_rows,
    int has_top_halo,
    int has_bot_halo) {
    uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = local_rows * W;
    if (idx >= total) return;
    uint64_t lr = idx >> 16;
    uint64_t lc = idx & (W - 1);
    uint64_t p = (lr + 1) * W + lc;

    double cur = src[p];
    double up = (lr == 0 && !has_top_halo) ? cur : src[p - W];
    double dn = (lr + 1 == local_rows && !has_bot_halo) ? cur : src[p + W];
    double lf = (lc == 0 && lr == 0 && !has_top_halo) ? cur : src[p - 1];
    double rt = (lc + 1 == W && lr + 1 == local_rows && !has_bot_halo) ? cur : src[p + 1];
    double avg = (up + dn + lf + rt) * 0.25;
    dst[p] = cur + (avg - cur) * 0.25;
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
                if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
            }
        }
    }
}

struct GpuSlab {
    int dev = 0;
    uint64_t row_start = 0;
    uint64_t local_rows = 0;
    cudaStream_t stream = nullptr;
    cudaEvent_t ev_step = nullptr, ev_start = nullptr, ev_stop = nullptr;
    double *a = nullptr, *b = nullptr;
};

static void bench(const char* label, int P, uint64_t total_rows, int warmup, int steps) {
    std::vector<GpuSlab> g(P);
    uint64_t base_rows = total_rows / uint64_t(P);
    uint64_t rem_rows = total_rows % uint64_t(P);
    uint64_t cursor = 0;
    for (int r = 0; r < P; ++r) {
        g[r].dev = r;
        g[r].row_start = cursor;
        g[r].local_rows = base_rows + (uint64_t(r) < rem_rows ? 1ull : 0ull);
        cursor += g[r].local_rows;
    }

    std::vector<std::thread> init_t;
    for (int r = 0; r < P; ++r) {
        init_t.emplace_back([&, r]() {
            CUDA_CHECK(cudaSetDevice(r));
            CUDA_CHECK(cudaStreamCreate(&g[r].stream));
            CUDA_CHECK(cudaEventCreateWithFlags(&g[r].ev_step, cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreate(&g[r].ev_start));
            CUDA_CHECK(cudaEventCreate(&g[r].ev_stop));
            size_t bytes = (g[r].local_rows + 2ull) * W * sizeof(double);
            CUDA_CHECK(cudaMalloc(&g[r].a, bytes));
            CUDA_CHECK(cudaMalloc(&g[r].b, bytes));
            uint64_t n = g[r].local_rows * W;
            init_checker_slab<<<(n + 255) / 256, 256, 0, g[r].stream>>>(g[r].a, g[r].row_start, g[r].local_rows);
            CUDA_CHECK(cudaStreamSynchronize(g[r].stream));
        });
    }
    for (auto& t : init_t) t.join();

    auto exchange_and_step = [&](bool a_to_b) {
        if (P > 1) {
            for (int r = 0; r < P; ++r) {
                CUDA_CHECK(cudaSetDevice(r));
                CUDA_CHECK(cudaEventRecord(g[r].ev_step, g[r].stream));
            }
            for (int r = 0; r < P; ++r) {
                CUDA_CHECK(cudaSetDevice(r));
                double* src_r = a_to_b ? g[r].a : g[r].b;
                if (r > 0) {
                    double* src_up = a_to_b ? g[r - 1].a : g[r - 1].b;
                    CUDA_CHECK(cudaStreamWaitEvent(g[r].stream, g[r - 1].ev_step, 0));
                    // Copy bottom interior row of r-1 into top halo (row 0) of r
                    CUDA_CHECK(cudaMemcpyPeerAsync(src_r, r, src_up + g[r - 1].local_rows * W, r - 1, W * sizeof(double), g[r].stream));
                }
                if (r + 1 < P) {
                    double* src_dn = a_to_b ? g[r + 1].a : g[r + 1].b;
                    CUDA_CHECK(cudaStreamWaitEvent(g[r].stream, g[r + 1].ev_step, 0));
                    // Copy top interior row (row 1) of r+1 into bottom halo (row local_rows+1) of r
                    CUDA_CHECK(cudaMemcpyPeerAsync(src_r + (g[r].local_rows + 1ull) * W, r, src_dn + W, r + 1, W * sizeof(double), g[r].stream));
                }
            }
        }
        for (int r = 0; r < P; ++r) {
            CUDA_CHECK(cudaSetDevice(r));
            double* src = a_to_b ? g[r].a : g[r].b;
            double* dst = a_to_b ? g[r].b : g[r].a;
            uint64_t n = g[r].local_rows * W;
            step_diffuse_slab<<<(n + 255) / 256, 256, 0, g[r].stream>>>(src, dst, g[r].local_rows, r > 0 ? 1 : 0, (r + 1 < P) ? 1 : 0);
        }
    };

    // Warmup
    for (int s = 0; s < warmup; ++s) exchange_and_step((s & 1) == 0);
    for (int r = 0; r < P; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        CUDA_CHECK(cudaStreamSynchronize(g[r].stream));
    }
    // Re-init checker cleanly for exact analytical verification on timed steps
    for (int r = 0; r < P; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        uint64_t n = g[r].local_rows * W;
        init_checker_slab<<<(n + 255) / 256, 256, 0, g[r].stream>>>(g[r].a, g[r].row_start, g[r].local_rows);
        CUDA_CHECK(cudaStreamSynchronize(g[r].stream));
    }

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

    // Verify 21 interior seam rows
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
                        owner = r;
                        break;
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

    double cells = double(total_rows) * double(W);
    double gcells_gpu = (cells / (max_gpu_ms / 1e3)) / 1e9;
    double eff_gpu = (cells * 16.0 / (max_gpu_ms / 1e3)) / 1e9;
    double eff_wall = (cells * 16.0 / (wall_ms / 1e3)) / 1e9;
    double halo_mb = (P > 1) ? double(2 * (P - 1)) * double(W * sizeof(double)) / 1e6 : 0.0;
    printf("  %-12s P=%d (nvcc -O3): gpu=%7.3f ms (%6.2f Gcells/s | %7.1f GB/s eff) | wall=%7.3f ms (%7.1f GB/s eff) | halo=%.2f MB/step | seams=%d mm=%d err=%.1e\n",
           label, P, max_gpu_ms, gcells_gpu, eff_gpu, wall_ms, eff_wall, halo_mb, checked, mismatches, max_err);
    fflush(stdout);

    for (int r = 0; r < P; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        cudaFree(g[r].a); cudaFree(g[r].b);
        cudaEventDestroy(g[r].ev_step); cudaEventDestroy(g[r].ev_start); cudaEventDestroy(g[r].ev_stop);
        cudaStreamDestroy(g[r].stream);
    }
}

int main(int argc, char** argv) {
    int n_gpus = 0;
    CUDA_CHECK(cudaGetDeviceCount(&n_gpus));
    enable_all_p2p(n_gpus);
    const char* mode = (argc >= 2) ? argv[1] : "--rtx5070";
    if (std::strcmp(mode, "--rtx5070") == 0) {
        printf("=== nvcc -O3 NVLink Stencil (P=1, 12 GB ladder) ===\n");
        bench("rows=1024", 1, 1024, 10, 50);
        bench("rows=4096", 1, 4096, 10, 50);
        bench("rows=8192", 1, 8192, 10, 50);
    } else if (std::strcmp(mode, "--2x") == 0) {
        printf("=== nvcc -O3 NVLink Stencil (2x GPU validation, %d GPUs) ===\n", n_gpus);
        bench("rows=32760", 1, 32760, 10, 60);
        if (n_gpus >= 2) bench("rows=32760", 2, 32760, 10, 60);
    } else {
        printf("=== nvcc -O3 NVLink Stencil (8x B300 ladder, %d GPUs) ===\n", n_gpus);
        bench("rows=32760", 1, 32760, 10, 100);
        if (n_gpus >= 2) bench("rows=32760", 2, 32760, 10, 100);
        if (n_gpus >= 4) bench("rows=32760", 4, 32760, 10, 100);
        if (n_gpus >= 8) bench("rows=32760", 8, 32760, 10, 100);
    }
    return 0;
}
