// CPU-only regression tests for simulations/fusion-containment/scale/reference/cli_args.hpp
// Compile & run without a GPU:
//   c++ -std=c++17 -Wall -Wextra cli_args_test.cpp -o /tmp/cli_args_test && /tmp/cli_args_test

#include "cli_args.hpp"

#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

static bool run_parse(const std::vector<const char*>& args, FusionScaleArgs& out, std::string& err) {
    return parse_fusion_scale_args(static_cast<int>(args.size()), args.data(), out, err);
}

int main() {
    FusionScaleArgs parsed;
    std::string err;

    // Defaults match simulations/fusion-containment/scale/src/main.fab (with partitions=1).
    assert(run_parse({"fs"}, parsed, err));
    assert(parsed.particles == 65536);
    assert(parsed.steps == 250);
    assert(parsed.epochs == 2);
    assert(parsed.num_banks == 2);
    assert(parsed.ripple_bps == 0);
    assert(parsed.coll_bps == 0);
    assert(parsed.block_size == 256);
    assert(parsed.partitions == 1);

    // Lower and upper valid boundaries.
    assert(run_parse({"fs", "2048", "1", "1", "1", "0", "0", "32", "1"}, parsed, err));
    assert(parsed.particles == 2048 && parsed.steps == 1 && parsed.epochs == 1 &&
           parsed.num_banks == 1 && parsed.block_size == 32 && parsed.partitions == 1);
    assert(run_parse({"fs", "2048", "1", "1", "1", "0", "0", "32", "8"}, parsed, err));
    assert(parsed.partitions == 8);
    assert(run_parse({"fs", "262144000", "50000", "64", "512", "1000", "1000", "1024", "64"}, parsed, err));
    assert(parsed.particles == 262144000 && parsed.steps == 50000 && parsed.epochs == 64 &&
           parsed.num_banks == 512 && parsed.ripple_bps == 1000 &&
           parsed.coll_bps == 1000 && parsed.block_size == 1024 && parsed.partitions == 64);

    // Reject extra arguments.
    assert(!run_parse({"fs", "65536", "250", "2", "2", "0", "0", "256", "1", "extra"}, parsed, err));

    // Reject malformed / trailing-junk / empty / overflow inputs.
    assert(!run_parse({"fs", ""}, parsed, err));
    assert(!run_parse({"fs", "65536abc"}, parsed, err));
    assert(!run_parse({"fs", "999999999999999999"}, parsed, err));
    assert(!run_parse({"fs", "65536", "bad"}, parsed, err));
    assert(!run_parse({"fs", "65536", "250", "2", "2", "0", "0", "256", "bad"}, parsed, err));

    // Reject particles alignment and range violations.
    assert(!run_parse({"fs", "0"}, parsed, err));
    assert(!run_parse({"fs", "2047"}, parsed, err));
    assert(!run_parse({"fs", "65537"}, parsed, err));
    assert(!run_parse({"fs", "262146048"}, parsed, err));

    // Reject steps, epochs, banks, ripple, coll, block_size, and partitions violations.
    assert(!run_parse({"fs", "65536", "0"}, parsed, err));
    assert(!run_parse({"fs", "65536", "50001"}, parsed, err));
    assert(!run_parse({"fs", "65536", "250", "0"}, parsed, err));
    assert(!run_parse({"fs", "65536", "250", "65"}, parsed, err));
    assert(!run_parse({"fs", "65536", "250", "2", "0"}, parsed, err));
    assert(!run_parse({"fs", "65536", "250", "2", "513"}, parsed, err));
    assert(!run_parse({"fs", "65536", "250", "2", "2", "-1"}, parsed, err));
    assert(!run_parse({"fs", "65536", "250", "2", "2", "1001"}, parsed, err));
    assert(!run_parse({"fs", "65536", "250", "2", "2", "0", "-1"}, parsed, err));
    assert(!run_parse({"fs", "65536", "250", "2", "2", "0", "1001"}, parsed, err));
    assert(!run_parse({"fs", "65536", "250", "2", "2", "0", "0", "0"}, parsed, err));
    assert(!run_parse({"fs", "65536", "250", "2", "2", "0", "0", "48"}, parsed, err));
    assert(!run_parse({"fs", "65536", "250", "2", "2", "0", "0", "1056"}, parsed, err));
    assert(!run_parse({"fs", "65536", "250", "2", "2", "0", "0", "256", "0"}, parsed, err));
    assert(!run_parse({"fs", "65536", "250", "2", "2", "0", "0", "256", "65"}, parsed, err));
    assert(!run_parse({"fs", "2048", "250", "2", "2", "0", "0", "256", "9"}, parsed, err));

    // Per-kernel device launch limit check.
    assert(check_kernel_block_limit("step_first_epoch", 256, 768, err));
    assert(check_kernel_block_limit("step_first_epoch", 768, 768, err));
    assert(!check_kernel_block_limit("step_first_epoch", 1024, 768, err));
    assert(err.find("step_first_epoch") != std::string::npos);

    // Device count check.
    assert(check_device_partition_count(1, 1, err));
    assert(check_device_partition_count(8, 8, err));
    assert(!check_device_partition_count(2, 1, err));
    assert(!check_device_partition_count(1, 0, err));

    // Partition block range coverage check (exact contiguous partition with zero gaps/overlaps).
    for (int p_cnt : {1, 2, 3, 4, 8}) {
        int nb = 1024000; // 262,144,000 / 256
        int prev_end = 0;
        for (int d = 0; d < p_cnt; ++d) {
            int s = 0, e = 0;
            partition_block_range(nb, p_cnt, d, s, e);
            assert(s == prev_end);
            assert(e > s);
            prev_end = e;
        }
        assert(prev_end == nb);
    }

    std::printf("cli_args_test: all checks passed\n");
    return 0;
}
