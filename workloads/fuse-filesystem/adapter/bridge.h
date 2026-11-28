#ifndef FUSE_SPIKE_BRIDGE_H
#define FUSE_SPIKE_BRIDGE_H
#include <stddef.h>
#include <stdint.h>
/* Linux's FUSE_CREATE mode includes S_IFREG; daemon policy consumes only
   permission and special bits. */
static inline int64_t fuse_spike_create_mode(int64_t mode) {
    return mode & 07777;
}
/* One daemon request: [op, a, b, c, payload bytes...]. On success `result`
   carries the answer's result word, word payloads land in `words` (count in
   `words_written` when not NULL) and byte payloads in `output`. */
int32_t fuse_spike_request(int64_t op, int64_t handle, int64_t offset, int64_t length,
    const uint8_t *data, size_t data_len, uint8_t *output, size_t output_cap, int64_t *result,
    int64_t *words, size_t words_cap, int64_t *words_written);
int32_t fuse_spike_init(const uint8_t *, size_t);
uint64_t fuse_spike_request_count(void);
uint64_t fuse_spike_handle_count(void);
uint64_t fuse_spike_conversation_count(void);
/* Synchronization-effect counts: file ok, file err, directory ok, directory err. */
void fuse_spike_sync_counts(uint64_t out[4]);
#endif
