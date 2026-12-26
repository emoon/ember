#pragma once

// ember_gsm.h — Internal MS-GSM 6.10 (WAV49) decoder for the EIR GSM_DECODE
// runtime intrinsic.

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
} EmGsmState;

typedef struct {
    uint8_t* mem;
    uint64_t mem_size;
    uint32_t dst_va;
    uint32_t src_va;
    int32_t src_bytes;
    int32_t dst_samples;
} EmGsmGuestReq;

// Reset decoder state for a new MS-GSM 6.10 stream.
void ember_gsm_init(EmGsmState* st);

// Decode one 65-byte MS-GSM 6.10 (WAV49) block into 320 int16 PCM samples.
void ember_gsm_decode_block(EmGsmState* st, const uint8_t src[EMBER_GSM_BLOCK_BYTES],
                            int16_t dst[EMBER_GSM_BLOCK_SAMPLES]);

// Decode a complete MS-GSM 6.10 stream in guest flat memory.
// Returns 0 on success, -1 on validation error.
int ember_gsm_decode_guest(const EmGsmGuestReq* req, int32_t* out_decoded);

#ifdef __cplusplus
}
#endif
