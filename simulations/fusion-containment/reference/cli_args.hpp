#pragma once

#include <climits>
#include <cstdlib>
#include <string>

struct FusionScaleArgs {
    int particles = 65536;
    int steps = 250;
    int epochs = 2;
    int num_banks = 2;
    int ripple_bps = 0;
    int coll_bps = 0;
    int block_size = 256;
    int partitions = 1;
};

inline bool parse_strict_int(const char* s, int& out) {
    if (!s || *s == '\0') return false;
    char* end = nullptr;
    long v = std::strtol(s, &end, 10);
    if (end == s || *end != '\0' || v < INT_MIN || v > INT_MAX) return false;
    out = static_cast<int>(v);
    return true;
}

inline bool parse_fusion_scale_args(int argc, const char* const* argv,
                                    FusionScaleArgs& out, std::string& err) {
    out = FusionScaleArgs{};
    if (argc > 9) {
        err = "fusion_scale: expected at most 8 positional args: "
              "[particles [steps [epochs [banks [ripple_bps [coll_bps [block_size [partitions]]]]]]]]";
        return false;
    }
    if (argc > 1 && !parse_strict_int(argv[1], out.particles)) {
        err = "fusion_scale: invalid particles";
        return false;
    }
    if (argc > 2 && !parse_strict_int(argv[2], out.steps)) {
        err = "fusion_scale: invalid steps";
        return false;
    }
    if (argc > 3 && !parse_strict_int(argv[3], out.epochs)) {
        err = "fusion_scale: invalid epochs";
        return false;
    }
    if (argc > 4 && !parse_strict_int(argv[4], out.num_banks)) {
        err = "fusion_scale: invalid banks";
        return false;
    }
    if (argc > 5 && !parse_strict_int(argv[5], out.ripple_bps)) {
        err = "fusion_scale: invalid ripple_bps";
        return false;
    }
    if (argc > 6 && !parse_strict_int(argv[6], out.coll_bps)) {
        err = "fusion_scale: invalid coll_bps";
        return false;
    }
    if (argc > 7 && !parse_strict_int(argv[7], out.block_size)) {
        err = "fusion_scale: invalid block_size";
        return false;
    }
    if (argc > 8 && !parse_strict_int(argv[8], out.partitions)) {
        err = "fusion_scale: invalid partitions";
        return false;
    }
    if (out.particles < 2048 || (out.particles % 2048) != 0 || out.particles > 262144000) {
        err = "fusion_scale: particles must be a multiple of 2048 in [2048, 262144000]";
        return false;
    }
    if (out.steps < 1 || out.steps > 50000) {
        err = "fusion_scale: steps per epoch must be in [1, 50000]";
        return false;
    }
    if (out.epochs < 1 || out.epochs > 64) {
        err = "fusion_scale: epochs must be in [1, 64]";
        return false;
    }
    if (out.num_banks < 1 || out.num_banks > 512) {
        err = "fusion_scale: banks must be in [1, 512]";
        return false;
    }
    if (out.ripple_bps < 0 || out.ripple_bps > 1000) {
        err = "fusion_scale: ripple_bps must be in [0, 1000]";
        return false;
    }
    if (out.coll_bps < 0 || out.coll_bps > 1000) {
        err = "fusion_scale: coll_bps must be in [0, 1000]";
        return false;
    }
    if (out.block_size < 32 || out.block_size > 1024 || (out.block_size % 32) != 0) {
        err = "fusion_scale: block_size must be a multiple of 32 in [32, 1024]";
        return false;
    }
    int num_blocks = out.particles / 256;
    if (out.partitions < 1 || out.partitions > 64 || out.partitions > num_blocks) {
        err = "fusion_scale: partitions must be in [1, min(64, particles / 256)]";
        return false;
    }
    return true;
}

inline bool check_kernel_block_limit(const char* kernel_name, int block_size,
                                     int max_threads_per_block, std::string& err) {
    if (max_threads_per_block <= 0 || block_size > max_threads_per_block) {
        err = std::string("fusion_scale: block_size ") + std::to_string(block_size) +
              " exceeds device launch limit (" + std::to_string(max_threads_per_block) +
              ") for kernel " + kernel_name;
        return false;
    }
    return true;
}

inline bool check_device_partition_count(int partitions, int device_count, std::string& err) {
    if (device_count <= 0 || partitions > device_count) {
        err = std::string("fusion_scale: requested ") + std::to_string(partitions) +
              " partitions, but only " + std::to_string(device_count) + " CUDA devices are visible";
        return false;
    }
    return true;
}

inline void partition_block_range(int num_blocks, int partitions, int part_idx,
                                  int& b_start, int& b_end) {
    long long base = static_cast<long long>(part_idx) * num_blocks / partitions;
    long long next = static_cast<long long>(part_idx + 1) * num_blocks / partitions;
    b_start = static_cast<int>(base);
    b_end = static_cast<int>(next);
}
