// Multi-GPU hand-written CUDA C++ (nvcc) reference implementing the exact same
// EXL3 K=4 MUL1 algorithm and 32-row warp-coalesced owned-slab layout as
// inference/exl3-trellis-slab/main.fab, with NVLink P2P activation broadcast.
//
// Build examples:
//   nvcc -O3 -arch=sm_120 -Xcompiler -pthread exl3_nvcc_ref.cu -o exl3_nvcc_ref
//   nvcc -O3 -arch=sm_100a -Xcompiler -pthread exl3_nvcc_ref.cu -o exl3_nvcc_ref
//
// Run modes:
//   ./exl3_nvcc_ref --rtx5070     # Single-GPU 12 GB ladder (6 shapes)
//   ./exl3_nvcc_ref --b300        # 8x B300 1->2->4->8 ladder + 3.85T overflow
//   ./exl3_nvcc_ref --custom <P> <rows> <layers> <warmup> <iters>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

static constexpr float MUL1_K_INV = 0.00676727294921875f;
static constexpr float MUL1_K_BIAS = -56771.453125f;
static constexpr float INV_SQRT_128 = 0.08838834764831845f;

#define CUDA_CHECK(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
        std::exit(1); \
    } \
} while (0)

__device__ __forceinline__ float decode_mul1_f32(uint32_t idx) {
    uint32_t w = idx * 2212286765u;
    uint32_t bsum = __dp4a(w, 0x01010101u, 1258291200u);
    float h = __uint_as_float(bsum);
    float y = fmaf(h, MUL1_K_INV, MUL1_K_BIAS);
    return __half2float(__float2half_rn(y));
}

__device__ __forceinline__ float had_sign(uint32_t bits, float v) {
    return (__popc(bits) & 1) ? -v : v;
}

__global__ void init_trellis_slab(uint32_t* __restrict__ w_slab, uint64_t n, uint32_t seed) {
    uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t ii = uint32_t(i);
    uint32_t x0 = ii * 2654435761u + seed * 668265263u;
    uint32_t x1 = x0 * 73244475u + 295559667u;
    uint32_t u2 = x1 ^ (x1 >> 16);
    uint32_t x2 = u2 * 2246822519u;
    w_slab[i] = x2 ^ (x2 >> 13);
}

__global__ void fwht128_pass1_pre(const float* __restrict__ x, const float* __restrict__ suh,
                                  float* __restrict__ tmp) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 16384u) return;
    uint32_t base = i & ~15u;
    uint32_t ku = i & 15u;
    float acc = 0.0f;
    #pragma unroll
    for (uint32_t j = 0; j < 16; ++j) {
        acc += had_sign(ku & j, x[base + j] * suh[base + j]);
    }
    tmp[i] = acc;
}

__global__ void fwht128_pass2_norm(const float* __restrict__ tmp, float* __restrict__ out) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 16384u) return;
    uint32_t blk = i & ~127u;
    uint32_t lo = i & 15u;
    uint32_t ku = (i >> 4) & 7u;
    float acc = 0.0f;
    #pragma unroll
    for (uint32_t j = 0; j < 8; ++j) {
        acc += had_sign(ku & j, tmp[blk + j * 16 + lo]);
    }
    out[i] = acc * INV_SQRT_128;
}

__global__ __launch_bounds__(64) void exl3_owned_slab_part(
    const uint32_t* __restrict__ w_slab,
    const float* __restrict__ x_had,
    float* __restrict__ partials,
    uint32_t B) {
    uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    uint32_t warp = b >> 5;
    uint32_t lid = b & 31u;
    uint32_t kp = warp & 15u;
    uint32_t k_base = kp * 1024u;
    uint32_t w_base = warp * 4096u;
    float acc = 0.0f;

    for (uint32_t blk = 0; blk < 64u; ++blk) {
        uint32_t j0 = w_base + blk * 64u + lid;
        uint32_t a = w_slab[j0];
        uint32_t c = w_slab[j0 + 32u];
        uint32_t m01 = __funnelshift_r(a, c, 20);
        uint32_t m10 = __funnelshift_r(c, a, 20);
        uint32_t kb = k_base + blk * 16u;
        float4 x0 = *reinterpret_cast<const float4*>(x_had + kb);
        float4 x1 = *reinterpret_cast<const float4*>(x_had + kb + 4);
        float4 x2 = *reinterpret_cast<const float4*>(x_had + kb + 8);
        float4 x3 = *reinterpret_cast<const float4*>(x_had + kb + 12);

        acc = fmaf(decode_mul1_f32(a & 0xFFFFu), x0.x, acc);
        acc = fmaf(decode_mul1_f32((a >> 4) & 0xFFFFu), x0.y, acc);
        acc = fmaf(decode_mul1_f32((a >> 8) & 0xFFFFu), x0.z, acc);
        acc = fmaf(decode_mul1_f32((a >> 12) & 0xFFFFu), x0.w, acc);
        acc = fmaf(decode_mul1_f32(a >> 16), x1.x, acc);
        acc = fmaf(decode_mul1_f32(m01 & 0xFFFFu), x1.y, acc);
        acc = fmaf(decode_mul1_f32((m01 >> 4) & 0xFFFFu), x1.z, acc);
        acc = fmaf(decode_mul1_f32((m01 >> 8) & 0xFFFFu), x1.w, acc);
        acc = fmaf(decode_mul1_f32(c & 0xFFFFu), x2.x, acc);
        acc = fmaf(decode_mul1_f32((c >> 4) & 0xFFFFu), x2.y, acc);
        acc = fmaf(decode_mul1_f32((c >> 8) & 0xFFFFu), x2.z, acc);
        acc = fmaf(decode_mul1_f32((c >> 12) & 0xFFFFu), x2.w, acc);
        acc = fmaf(decode_mul1_f32(c >> 16), x3.x, acc);
        acc = fmaf(decode_mul1_f32(m10 & 0xFFFFu), x3.y, acc);
        acc = fmaf(decode_mul1_f32((m10 >> 4) & 0xFFFFu), x3.z, acc);
        acc = fmaf(decode_mul1_f32((m10 >> 8) & 0xFFFFu), x3.w, acc);
    }
    partials[b] = acc;
}

__global__ void exl3_owned_slab_combine(const float* __restrict__ partials,
                                        float* __restrict__ y, uint32_t rows) {
    uint32_t n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= rows) return;
    uint32_t tile = n >> 5;
    uint32_t r = n & 31u;
    uint32_t base = tile * 512u + r;
    float sum = 0.0f;
    #pragma unroll
    for (uint32_t kp = 0; kp < 16u; ++kp) {
        sum += partials[base + kp * 32u];
    }
    y[n] = sum;
}

struct DevCtx {
    int dev = 0;
    cudaStream_t stream = nullptr;
    std::vector<uint32_t*> banks;
    float *x = nullptr, *suh = nullptr, *tmp = nullptr, *xhad = nullptr, *partials = nullptr, *y = nullptr;
    cudaEvent_t ev_start = nullptr, ev_stop = nullptr, ev_xhad = nullptr;
    double gpu_ms = 0.0;
};

static void enable_all_p2p(int max_gpus) {
    for (int i = 0; i < max_gpus; ++i) {
        CUDA_CHECK(cudaSetDevice(i));
        for (int j = 0; j < max_gpus; ++j) {
            if (i == j) continue;
            int can = 0;
            CUDA_CHECK(cudaDeviceCanAccessPeer(&can, i, j));
            if (can) {
                cudaError_t e = cudaDeviceEnablePeerAccess(j, 0);
                if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
                    cudaGetLastError();
                }
            }
        }
    }
}

static void bench_mp(const char* label, int P, uint32_t total_rows, uint32_t layers, int warmup, int iters) {
    uint32_t rows = total_rows / uint32_t(P);
    uint64_t b_len = uint64_t(rows) * 16ull;
    uint64_t w_len = uint64_t(rows) * 2048ull;
    std::vector<DevCtx> ctx(P);

    std::vector<std::thread> init_threads;
    for (int r = 0; r < P; ++r) {
        init_threads.emplace_back([&, r]() {
            CUDA_CHECK(cudaSetDevice(r));
            auto& c = ctx[r];
            c.dev = r;
            CUDA_CHECK(cudaStreamCreate(&c.stream));
            CUDA_CHECK(cudaEventCreate(&c.ev_start));
            CUDA_CHECK(cudaEventCreate(&c.ev_stop));
            CUDA_CHECK(cudaEventCreateWithFlags(&c.ev_xhad, cudaEventDisableTiming));
            c.banks.resize(layers, nullptr);
            for (uint32_t k = 0; k < layers; ++k) {
                CUDA_CHECK(cudaMalloc(&c.banks[k], w_len * sizeof(uint32_t)));
                if (k == 0) {
                    init_trellis_slab<<<(w_len + 255) / 256, 256, 0, c.stream>>>(c.banks[k], w_len, 107u + uint32_t(r));
                } else {
                    CUDA_CHECK(cudaMemcpyAsync(c.banks[k], c.banks[0], w_len * sizeof(uint32_t), cudaMemcpyDeviceToDevice, c.stream));
                }
            }
            CUDA_CHECK(cudaMalloc(&c.x, 16384 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&c.suh, 16384 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&c.tmp, 16384 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&c.xhad, 16384 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&c.partials, b_len * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&c.y, rows * sizeof(float)));
            CUDA_CHECK(cudaMemsetAsync(c.x, 0, 16384 * sizeof(float), c.stream));
            CUDA_CHECK(cudaMemsetAsync(c.suh, 0, 16384 * sizeof(float), c.stream));
            CUDA_CHECK(cudaStreamSynchronize(c.stream));
        });
    }
    for (auto& t : init_threads) t.join();

    auto run_step = [&]() {
        CUDA_CHECK(cudaSetDevice(0));
        fwht128_pass1_pre<<<16384 / 64, 64, 0, ctx[0].stream>>>(ctx[0].x, ctx[0].suh, ctx[0].tmp);
        fwht128_pass2_norm<<<16384 / 64, 64, 0, ctx[0].stream>>>(ctx[0].tmp, ctx[0].xhad);
        if (P > 1) {
            CUDA_CHECK(cudaEventRecord(ctx[0].ev_xhad, ctx[0].stream));
            for (int r = 1; r < P; ++r) {
                CUDA_CHECK(cudaSetDevice(r));
                CUDA_CHECK(cudaStreamWaitEvent(ctx[r].stream, ctx[0].ev_xhad, 0));
                CUDA_CHECK(cudaMemcpyPeerAsync(ctx[r].xhad, r, ctx[0].xhad, 0, 16384 * sizeof(float), ctx[r].stream));
            }
        }
        for (int r = 0; r < P; ++r) {
            CUDA_CHECK(cudaSetDevice(r));
            for (uint32_t k = 0; k < layers; ++k) {
                exl3_owned_slab_part<<<(b_len + 63) / 64, 64, 0, ctx[r].stream>>>(ctx[r].banks[k], ctx[r].xhad, ctx[r].partials, uint32_t(b_len));
                exl3_owned_slab_combine<<<(rows + 63) / 64, 64, 0, ctx[r].stream>>>(ctx[r].partials, ctx[r].y, rows);
            }
        }
    };

    for (int i = 0; i < warmup; ++i) run_step();
    for (int r = 0; r < P; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        CUDA_CHECK(cudaStreamSynchronize(ctx[r].stream));
    }

    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < P; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        CUDA_CHECK(cudaEventRecord(ctx[r].ev_start, ctx[r].stream));
    }
    for (int i = 0; i < iters; ++i) run_step();
    for (int r = 0; r < P; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        CUDA_CHECK(cudaEventRecord(ctx[r].ev_stop, ctx[r].stream));
    }
    for (int r = 0; r < P; ++r) {
        CUDA_CHECK(cudaSetDevice(r));
        CUDA_CHECK(cudaStreamSynchronize(ctx[r].stream));
    }
    auto t1 = std::chrono::steady_clock::now();
    double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;

    double max_gpu_ms = 0.0;
    for (int r = 0; r < P; ++r) {
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ctx[r].ev_start, ctx[r].ev_stop));
        ctx[r].gpu_ms = double(ms) / iters;
        if (ctx[r].gpu_ms > max_gpu_ms) max_gpu_ms = ctx[r].gpu_ms;
    }

    double rb_gb = (double(layers) * (double(total_rows) * 8192.0 + double(total_rows) * 4.0) + 65536.0) / 1e9;
    double fb_gb = (double(layers) * (double(total_rows) * 16384.0 * 2.0 + double(total_rows) * 4.0) + 65536.0) / 1e9;
    double gbs_gpu = rb_gb / (max_gpu_ms / 1e3);
    double fgbs_gpu = fb_gb / (max_gpu_ms / 1e3);
    double gbs_wall = rb_gb / (wall_ms / 1e3);
    double fgbs_wall = fb_gb / (wall_ms / 1e3);
    printf("  %-14s P=%d (nvcc -O3): gpu=%7.3f ms (%7.1f tok/s | %7.1f GB/s real | %5.2f TB/s FP16-eq) | wall=%7.3f ms (%7.1f GB/s real | %5.2f TB/s FP16-eq)\n",
           label, P, max_gpu_ms, 1000.0 / max_gpu_ms, gbs_gpu, fgbs_gpu / 1e3, wall_ms, gbs_wall, fgbs_wall / 1e3);
    fflush(stdout);

    std::vector<std::thread> free_threads;
    for (int r = 0; r < P; ++r) {
        free_threads.emplace_back([&, r]() {
            CUDA_CHECK(cudaSetDevice(r));
            auto& c = ctx[r];
            for (auto* p : c.banks) cudaFree(p);
            cudaFree(c.x); cudaFree(c.suh); cudaFree(c.tmp); cudaFree(c.xhad); cudaFree(c.partials); cudaFree(c.y);
            cudaEventDestroy(c.ev_start); cudaEventDestroy(c.ev_stop); cudaEventDestroy(c.ev_xhad);
            cudaStreamDestroy(c.stream);
        });
    }
    for (auto& t : free_threads) t.join();
}

int main(int argc, char** argv) {
    int n_gpus = 0;
    CUDA_CHECK(cudaGetDeviceCount(&n_gpus));
    enable_all_p2p(n_gpus);

    if (argc == 7 && std::strcmp(argv[1], "--custom") == 0) {
        int P = std::atoi(argv[2]);
        uint32_t rows = uint32_t(std::strtoul(argv[3], nullptr, 10));
        uint32_t layers = uint32_t(std::strtoul(argv[4], nullptr, 10));
        int warmup = std::atoi(argv[5]);
        int iters = std::atoi(argv[6]);
        if (P < 1 || P > n_gpus || rows == 0 || (rows % (32u * uint32_t(P))) != 0 || layers == 0 || iters < 1) {
            fprintf(stderr, "invalid --custom args (P in [1, %d], rows divisible by 32*P, layers >= 1, iters >= 1)\n", n_gpus);
            return 2;
        }
        bench_mp("custom", P, rows, layers, warmup, iters);
        return 0;
    }

    bool run_b300 = (argc >= 2 && std::strcmp(argv[1], "--b300") == 0) || (argc < 2 && n_gpus >= 8);
    if (!run_b300) {
        printf("=== Hand-Written CUDA C++ (nvcc -O3, P=1 12 GB ladder) ===\n");
        bench_mp("16Kx16Kx16",   1,   16384, 16, 10, 40);
        bench_mp("16Kx16Kx32",   1,   16384, 32, 10, 25);
        bench_mp("537MB_1.1B",   1,   65536,  1, 15, 100);
        bench_mp("2.15GB_4.3B",  1,  262144,  1, 10, 40);
        bench_mp("4.30GB_8.6B",  1,  262144,  2, 10, 25);
        bench_mp("8.59GB_17.2B", 1, 1048320,  1,  5, 15);
        return 0;
    }

    printf("=== Multi-GPU Hand-Written CUDA C++ (nvcc -O3, NVLink P2P, %d GPUs) ===\n", n_gpus);
    bench_mp("16Kx16Kx32",    1,   16384,  32, 10, 50);
    bench_mp("16Kx16Kx32",    8,   16384,  32, 10, 50);
    bench_mp("16Kx16Kx128",   1,   16384, 128,  5, 25);
    bench_mp("16Kx16Kx128",   8,   16384, 128,  5, 25);
    bench_mp("34.4GB_68.7B",  1, 1048320,   4,  3, 25);
    bench_mp("34.4GB_68.7B",  2, 1048320,   4,  5, 50);
    bench_mp("34.4GB_68.7B",  4, 1048320,   4,  5, 100);
    bench_mp("34.4GB_68.7B",  8, 1048320,   4,  5, 150);
    bench_mp("68.7GB_137B",   1, 1048320,   8,  3, 15);
    bench_mp("68.7GB_137B",   2, 1048320,   8,  3, 30);
    bench_mp("68.7GB_137B",   4, 1048320,   8,  5, 60);
    bench_mp("68.7GB_137B",   8, 1048320,   8,  5, 100);
    bench_mp("137.4GB_275B",  1, 1048320,  16,  2, 10);
    bench_mp("137.4GB_275B",  8, 1048320,  16,  5, 60);
    bench_mp("343.7GB_687B",  2, 1048320,  40,  2, 10);
    bench_mp("343.7GB_687B",  4, 1048320,  40,  2, 20);
    bench_mp("343.7GB_687B",  8, 1048320,  40,  3, 40);
    bench_mp("687.4GB_1.37T", 4, 1048320,  80,  2, 10);
    bench_mp("687.4GB_1.37T", 8, 1048320,  80,  2, 25);
    bench_mp("1.10TB_2.20T",  8, 1048320, 128,  2, 18);
    bench_mp("1.92TB_3.85T",  8, 1048320, 224,  2, 12);
    return 0;
}
