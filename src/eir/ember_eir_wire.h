#pragma once

/*
 * ember_eir_wire.h — EIR packed wire codec (version 7).
 *
 * Packs a canonical EIR (version 6) payload into the compact wire format
 * (semantic imms split, int/vec regs split + optional per-class MTF, SOA
 * uleb128 function table, compact ops descriptors, relative branch target
 * deltas, optional per-base disp delta) and unpacks it back byte-for-byte to
 * canonical v6 at load time.
 *
 * Pure C, zero LLVM dependencies.
 */

#include "ember_eir.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Minimum packed v7 payload size (bytes) above which offline compression tries
 * 4-frame concatenated zstd (split at ops | int_regs | vec_regs | imms). */
#define EIR_WIRE_4FRAME_MIN_SIZE 16384u

/* Returns 1 if `pay` begins with EIR magic and EIR_VERSION_PACKED (7). */
static inline int eir_wire_is_packed(const uint8_t* pay, size_t pay_size) {
    return pay && pay_size >= 5u && pay[0] == EIR_MAGIC0 && pay[1] == EIR_MAGIC1 && pay[2] == EIR_MAGIC2
           && pay[3] == EIR_MAGIC3 && pay[4] == EIR_VERSION_PACKED;
}

typedef struct {
    uint8_t** data;
    size_t* size;
} EirWireOut;

/* Pack a validated canonical EIR (version 6) payload into packed v7 wire
 * format using `wire_flags` (subset of EIR_WIRE_FLAG_REG_MTF |
 * EIR_WIRE_FLAG_DISP_DELTA). Caller owns `*out->data` (free with free()).
 * Returns 0 on success, -1 on error. */
int eir_wire_pack(const uint8_t* v6_pay, size_t v6_size, uint8_t wire_flags, EirWireOut* out, char* err,
                   size_t errlen);

/* Unpack a packed v7 EIR payload back to canonical v6. Enforces strict
 * hostile-input bounds on header, SOA ftab, MTF positions, branch deltas,
 * stream lengths, and unpacked size cap (EIR_MAX_PAYLOAD_SIZE).
 * Caller owns `*out->data` (free with free()). Returns 0 on success, -1 on error. */
int eir_wire_unpack(const uint8_t* v7_pay, size_t v7_size, EirWireOut* out, char* err, size_t errlen);

/* Compute the 4 natural zstd frame split boundaries within a packed v7 payload:
 *   frame 0: [0, splits[0])         header + pools + tables + ftab + ops
 *   frame 1: [splits[0], splits[1]) int_regs
 *   frame 2: [splits[1], splits[2]) vec_regs
 *   frame 3: [splits[2], v7_size)   disp + int_imm + br_delta + cidx + other_imm
 * Returns 0 on success, -1 if `v7_pay` is not a valid packed v7 header/size. */
int eir_wire_frame_splits(const uint8_t* v7_pay, size_t v7_size, size_t splits[3]);

#ifdef __cplusplus
}
#endif
