/* The laptop smoke crosses a real C caller before entering the Rust/Faber bridge. */
#include "bridge.h"
int32_t fuse_spike_c_request(int64_t op, int64_t handle, int64_t offset, int64_t length,
    const uint8_t *data, size_t data_len, uint8_t *output, size_t output_cap, int64_t *result,
    int64_t *words, size_t words_cap, int64_t *words_written) {
    return fuse_spike_request(op, handle, offset, length, data, data_len, output, output_cap,
        result, words, words_cap, words_written);
}

/* Exercise the create-side FUSE mode translation without libfuse headers. */
int32_t fuse_spike_c_create(int64_t parent, int64_t mode, const uint8_t *name,
    size_t name_len, int64_t *result, int64_t *words, size_t words_cap,
    int64_t *words_written) {
    return fuse_spike_c_request(1, parent, fuse_spike_create_mode(mode),
        (int64_t)name_len, name, name_len, NULL, 0, result, words, words_cap,
        words_written);
}
