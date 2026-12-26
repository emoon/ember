#pragma once

/*
 * ember_gsm.h — Self-contained, zero-dependency pure-C MS-GSM 6.10 (WAV49)
 * decoder for the EIR v2 GSM_DECODE runtime intrinsic (ADR 0006 / ADR 0008).
 *
 * Decodes 65-byte MS-GSM 6.10 (WAV49, wFormatTag = 0x0031) dual-frame blocks
 * into 320 signed 16-bit PCM samples per block using exact ETSI GSM 06.10
 * RPE-LTP fixed-point arithmetic.
 */

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define EMBER_GSM_BLOCK_BYTES 65u
#define EMBER_GSM_BLOCK_SAMPLES 320u
#define EMBER_GSM_FRAME_SAMPLES 160u

typedef struct {
    int16_t dp0[280];
    int16_t lar_pp[2][8];
    int16_t v[9];
    int16_t msr;
    int16_t nrp;
    int j;
} EmberGsmState;

typedef struct {
    uint8_t* mem;
    uint64_t mem_size;
    uint32_t dst_va;
    uint32_t src_va;
    int32_t src_bytes;
    int32_t dst_samples;
} EmberGsmGuestReq;

/* Reset decoder state for a new MS-GSM 6.10 stream. */
void ember_gsm_init(EmberGsmState* st);

/* Decode one 65-byte MS-GSM 6.10 (WAV49) block into 320 int16 PCM samples. */
void ember_gsm_decode_block(EmberGsmState* st, const uint8_t src[EMBER_GSM_BLOCK_BYTES],
                            int16_t dst[EMBER_GSM_BLOCK_SAMPLES]);

/* Decode a complete MS-GSM 6.10 stream in guest flat memory (ADR 0006):
 * - Rejects NULL pointers, negative lengths, out-of-range guest spans, and
 *   truncated input (src_bytes % 65 != 0).
 * - Zero-length input (src_bytes == 0) succeeds and writes 0 samples.
 * - Writes at most dst_samples little-endian int16 PCM samples at dst_va and
 *   stores the exact written sample count in *out_decoded.
 * Returns 0 on success, -1 on validation error. */
int ember_gsm_decode_guest(const EmberGsmGuestReq* req, int32_t* out_decoded);

#ifdef __cplusplus
}
#endif
