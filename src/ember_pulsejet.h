#pragma once

// ember_pulsejet.h — Pure C11 Pulsejet perceptual audio decoder (derived from
// Logicoma's MIT-licensed pulsejet v0.1 format) for the EIR PULSEJET_DECODE
// runtime intrinsic.

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define EMBER_PULSEJET_FRAME_SIZE 1024u
#define EMBER_PULSEJET_LONG_WINDOW 2048u
#define EMBER_PULSEJET_SHORT_WINDOW 256u
#define EMBER_PULSEJET_SHORT_PER_FRAME 8u
#define EMBER_PULSEJET_NUM_BANDS 20u
#define EMBER_PULSEJET_TOTAL_BINS 856u
#define EMBER_PULSEJET_HEADER_BYTES 10u
#define EMBER_PULSEJET_MAX_FRAMES 8192u

enum {
    EMBER_PJ_WIN_LONG = 0u,
    EMBER_PJ_WIN_SHORT = 1u,
    EMBER_PJ_WIN_START = 2u,
    EMBER_PJ_WIN_STOP = 3u,
};

typedef struct {
    uint8_t* mem;
    uint64_t mem_size;
    uint32_t dst_va;
    uint32_t src_va;
    int32_t src_bytes;
    int32_t dst_samples;
} EmPulsejetGuestReq;

// Validate a Pulsejet v0.1 stream header and minimum payload size (trailing
// padding bytes are permitted).
// Returns 0 on success (writing output sample count to *out_samples if non-NULL),
// or -1 on malformed, truncated, or unsupported input.
int ember_pulsejet_probe(const uint8_t* src, uint32_t src_bytes, uint32_t* out_samples);

// Decode a Pulsejet v0.1 stream into caller-provided float PCM buffer.
// Writes up to min(stream_samples, dst_samples) mono f32 samples (nominal [-1, 1]
// range, unclamped; non-finite energy overflows sanitized to 0).
// Rejects overlapping src/dst buffers.
// Returns 0 on success (writing decoded sample count to *out_decoded if non-NULL),
// or -1 on validation error.
int ember_pulsejet_decode(const uint8_t* src, uint32_t src_bytes, float* dst, uint32_t dst_samples,
                          uint32_t* out_decoded);

// Decode a Pulsejet v0.1 stream in guest flat memory (little-endian f32 output).
// Returns 0 on success, -1 on validation error.
int ember_pulsejet_decode_guest(const EmPulsejetGuestReq* req, int32_t* out_decoded);

// Shared codec primitives reused by the offline ripper encoder.
void ember_pulsejet_dct4(float* out, const float* in, uint32_t m);
float ember_pulsejet_mdct_window(uint32_t n, uint32_t size, uint8_t mode);
const uint8_t* ember_pulsejet_band_bins(void);

#ifdef __cplusplus
}
#endif
