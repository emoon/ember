#pragma once

// ember_eir_stream.h — shared EIR byte-stream cursor, ULEB128/SLEB128,
// escaped slot index, and immmask readers (pure C, header-only).
//
// Used by the validator (ember_eir_validate_cfg.c), reference interpreter
// (ember_eir_interp_ops.c), JIT backends (ember_eir_jit_rt.h), and
// disassembler (ember_eir_disasm.c).

#include "ember_eir.h"

#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    EIR_STREAM_OK = 0,
    EIR_STREAM_EOF = 1,
    EIR_STREAM_ULEB_OVERFLOW = 2,
    EIR_STREAM_ULEB_TOO_LONG = 3,
    EIR_STREAM_SLEB_OVERFLOW = 4,
    EIR_STREAM_SLOT_NONCANON = 5,
    EIR_STREAM_SLOT_OOB = 6,
} EirStreamErr;

typedef struct {
    const uint8_t* p;
    const uint8_t* end;
    int overrun; /* 0 (EIR_STREAM_OK) or non-zero EirStreamErr */
} EirCur;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static inline void eir_cur_init(EirCur* c, const uint8_t* base, uint32_t off, uint32_t len) {
    c->p = base + off;
    c->end = base + off + len;
    c->overrun = EIR_STREAM_OK;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static inline int eir_cur_at_end(const EirCur* c) {
    return c->p >= c->end;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static inline uint8_t eir_cur_u8(EirCur* c) {
    if (c->p >= c->end) {
        if (c->overrun == EIR_STREAM_OK) {
            c->overrun = EIR_STREAM_EOF;
        }
        return 0;
    }
    return *c->p++;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static inline uint64_t eir_cur_uleb(EirCur* c) {
    uint64_t r = 0;
    int shift = 0;
    for (;;) {
        uint8_t b = eir_cur_u8(c);
        if (c->overrun != EIR_STREAM_OK) {
            return 0;
        }
        if (shift == 63 && b > 1u) {
            c->overrun = EIR_STREAM_ULEB_OVERFLOW;
            return 0;
        }
        r |= (uint64_t)(b & 0x7fu) << shift;
        if (!(b & 0x80u)) {
            break;
        }
        shift += 7;
        if (shift > 63) {
            c->overrun = EIR_STREAM_ULEB_TOO_LONG;
            return 0;
        }
    }
    return r;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static inline int64_t eir_sleb_finish_byte10(EirCur* c, uint64_t r, uint8_t b) {
    if (b != 0x00u && b != 0x7fu) {
        c->overrun = EIR_STREAM_SLEB_OVERFLOW;
        return 0;
    }
    return (int64_t)(r | ((uint64_t)(b & 0x01u) << 63));
}

static inline int64_t eir_cur_sleb(EirCur* c) {
    uint64_t r = 0;
    int shift = 0;
    uint8_t b = 0;
    for (;;) {
        b = eir_cur_u8(c);
        if (c->overrun != EIR_STREAM_OK) {
            return 0;
        }
        if (shift == 63) {
            return eir_sleb_finish_byte10(c, r, b);
        }
        r |= (uint64_t)(b & 0x7fu) << shift;
        shift += 7;
        if (!(b & 0x80u)) {
            break;
        }
    }
    if (shift < 64 && (b & 0x40u)) {
        r |= (~UINT64_C(0)) << shift;
    }
    return (int64_t)r;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static inline unsigned eir_cur_slot_ex(EirCur* cr, uint64_t* out_esc) {
    uint8_t b = eir_cur_u8(cr);
    if (cr->overrun != EIR_STREAM_OK) {
        return 0;
    }
    if (b < EIR_SLOT_ESCAPE) {
        return (unsigned)b;
    }
    uint64_t esc = eir_cur_uleb(cr);
    if (cr->overrun != EIR_STREAM_OK) {
        return 0;
    }
    if (out_esc) {
        *out_esc = esc;
    }
    if (esc < EIR_SLOT_ESCAPE) {
        cr->overrun = EIR_STREAM_SLOT_NONCANON;
        return 0;
    }
    if (esc >= EIR_MAX_SLOTS) {
        cr->overrun = EIR_STREAM_SLOT_OOB;
        return 0;
    }
    return (unsigned)esc;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static inline unsigned eir_cur_slot(EirCur* cr) {
    return eir_cur_slot_ex(cr, NULL);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static inline void eir_cur_read_immmask(EirCur* co, unsigned count, int has_imm, uint8_t mask[8]) {
    memset(mask, 0, 8);
    if (!has_imm) {
        return;
    }
    unsigned nbytes = (count + 7u) / 8u;
    for (unsigned i = 0; i < nbytes; i++) {
        mask[i] = eir_cur_u8(co);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static inline int eir_mask_bit(const uint8_t mask[8], unsigned i) {
    return (mask[i >> 3] & (uint8_t)(1u << (i & 7u))) != 0;
}

#ifdef __cplusplus
}
#endif
