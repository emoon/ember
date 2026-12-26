#pragma once

/*
 * ember_eir2_wire_internal.h — shared growable byte buffer, varint/slot
 * encoders, MTF state, and compact-descriptor tables for ember_eir2_wire_*.c.
 */

#include "ember_eir2_stream.h"
#include "ember_eir2_wire.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint8_t* data;
    size_t len;
    size_t cap;
    int oom;
} WBuf;

static inline void wbuf_free(WBuf* b) {
    free(b->data);
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
    b->oom = 0;
}

static inline int wbuf_reserve(WBuf* b, size_t add) {
    size_t need;
    size_t nc;
    uint8_t* p;
    if (b->oom) {
        return -1;
    }
    if (add > EIR2_MAX_PAYLOAD_SIZE || b->len > EIR2_MAX_PAYLOAD_SIZE - add) {
        b->oom = 1;
        return -1;
    }
    need = b->len + add;
    if (need <= b->cap) {
        return 0;
    }
    nc = b->cap ? b->cap : 64u;
    while (nc < need) {
        nc = (nc > EIR2_MAX_PAYLOAD_SIZE / 2u) ? EIR2_MAX_PAYLOAD_SIZE : nc * 2u;
    }
    p = (uint8_t*)realloc(b->data, nc);
    if (!p) {
        b->oom = 1;
        return -1;
    }
    b->data = p;
    b->cap = nc;
    return 0;
}

static inline void wbuf_u8(WBuf* b, uint8_t v) {
    if (wbuf_reserve(b, 1u) == 0) {
        b->data[b->len++] = v;
    }
}

static inline void wbuf_bytes(WBuf* b, const void* src, size_t n) {
    if (n && wbuf_reserve(b, n) == 0) {
        memcpy(b->data + b->len, src, n);
        b->len += n;
    }
}

static inline void wbuf_uleb(WBuf* b, uint64_t v) {
    do {
        uint8_t byte = (uint8_t)(v & 0x7fu);
        v >>= 7;
        wbuf_u8(b, v ? (uint8_t)(byte | 0x80u) : byte);
    } while (v && !b->oom);
}

static inline int wbuf_sleb_done(int64_t v, uint8_t byte) {
    int sign_set = (byte & 0x40u) != 0;
    return (v == 0 && !sign_set) || (v == -1 && sign_set);
}

static inline void wbuf_sleb(WBuf* b, int64_t v) {
    for (;;) {
        uint8_t byte = (uint8_t)(v & 0x7f);
        v >>= 7;
        if (wbuf_sleb_done(v, byte)) {
            wbuf_u8(b, byte);
            return;
        }
        wbuf_u8(b, (uint8_t)(byte | 0x80u));
        if (b->oom) {
            return;
        }
    }
}

static inline void wbuf_slot(WBuf* b, unsigned s) {
    if (s < EIR2_SLOT_ESCAPE) {
        wbuf_u8(b, (uint8_t)s);
    } else {
        wbuf_u8(b, EIR2_SLOT_ESCAPE);
        wbuf_uleb(b, s);
    }
}

/* ---- Move-To-Front table for slot compression ---------------------------- */

typedef struct {
    uint16_t order[EIR2_MAX_SLOTS];
    unsigned nslots;
} Eir2Mtf;

static inline void eir2_mtf_init(Eir2Mtf* m, unsigned nslots) {
    unsigned i;
    m->nslots = nslots;
    for (i = 0; i < nslots; i++) {
        m->order[i] = (uint16_t)i;
    }
}

static inline unsigned eir2_mtf_encode(Eir2Mtf* m, unsigned slot) {
    unsigned pos;
    for (pos = 0; pos < m->nslots; pos++) {
        if (m->order[pos] == (uint16_t)slot) {
            if (pos > 0) {
                memmove(&m->order[1], &m->order[0], (size_t)pos * sizeof(uint16_t));
                m->order[0] = (uint16_t)slot;
            }
            return pos;
        }
    }
    return m->nslots; /* invalid */
}

static inline int eir2_mtf_decode(Eir2Mtf* m, unsigned pos, unsigned* out_slot) {
    uint16_t s;
    if (pos >= m->nslots) {
        return -1;
    }
    s = m->order[pos];
    if (pos > 0) {
        memmove(&m->order[1], &m->order[0], (size_t)pos * sizeof(uint16_t));
        m->order[0] = s;
    }
    *out_slot = (unsigned)s;
    return 0;
}

/* ---- Compact ops descriptor helper --------------------------------------- */

/* Returns fixed operand arity (1, 2, or 3) for non-cast, non-SELECT, non-GEP
 * FMT_VAL opcodes that use the 2-byte compact descriptor:
 *   [op] [rty | (has_imm ? 0x10 : 0) | (nnan ? 0x20 : 0)] [immmask?]
 * Returns 0 for casts, SELECT, GEP, and non-FMT_VAL opcodes. */
static inline unsigned eir2_wire_compact_val_arity(Eir2Op op) {
    static const uint8_t k_arity[EIR2_OP_COUNT] = {
        [EIR2_OP_ADD] = 2,  [EIR2_OP_SUB] = 2,      [EIR2_OP_MUL] = 2,  [EIR2_OP_AND] = 2,       [EIR2_OP_OR] = 2,
        [EIR2_OP_XOR] = 2,  [EIR2_OP_SHL] = 2,      [EIR2_OP_LSHR] = 2, [EIR2_OP_ASHR] = 2,      [EIR2_OP_FADD] = 2,
        [EIR2_OP_FSUB] = 2, [EIR2_OP_FMUL] = 2,     [EIR2_OP_FDIV] = 2, [EIR2_OP_FNEG] = 1,      [EIR2_OP_FMIN] = 2,
        [EIR2_OP_FMAX] = 2, [EIR2_OP_FSHL] = 3,     [EIR2_OP_FSHR] = 3, [EIR2_OP_UDIV] = 2,      [EIR2_OP_SDIV] = 2,
        [EIR2_OP_UREM] = 2, [EIR2_OP_SREM] = 2,     [EIR2_OP_SQRT] = 1, [EIR2_OP_FABS] = 1,      [EIR2_OP_FLOOR] = 1,
        [EIR2_OP_CEIL] = 1, [EIR2_OP_FTRUNC] = 1,   [EIR2_OP_RINT] = 1, [EIR2_OP_NEARBYINT] = 1, [EIR2_OP_ROUND] = 1,
        [EIR2_OP_FMA] = 3,  [EIR2_OP_COPYSIGN] = 2,
    };
    return ((unsigned)op < (unsigned)EIR2_OP_COUNT) ? (unsigned)k_arity[op] : 0u;
}

static inline int eir2_wire_imm_is_int(Eir2Type ty) {
    return eir2_type_class(ty) == EIR2_RC_INT;
}

/* Shared helper to write error message into caller buffer. */
static inline int eir2_wire_fail(char* err, size_t errlen, const char* msg) {
    if (err && errlen > 0) {
        size_t n = strlen(msg);
        if (n >= errlen) {
            n = errlen - 1u;
        }
        memcpy(err, msg, n);
        err[n] = '\0';
    }
    return -1;
}

/* ---- Wire v7 stream indices, layout & SOA ftab (ember_eir2_wire_hdr.c) --- */

enum {
    WS_OPS = 0,
    WS_IREGS = 1,
    WS_VREGS = 2,
    WS_DISP = 3,
    WS_IIMM = 4,
    WS_BR = 5,
    WS_CIDX = 6,
    WS_OTHER = 7,
    WS_COUNT = 8
};

typedef struct {
    size_t sig_tab_off;
    size_t sig_types_off;
    size_t prefix_len;
    size_t ftab_off;
    size_t stream_off[WS_COUNT];
} WireLayout;

typedef struct {
    uint32_t sig_idx;
    uint32_t bb_count;
    uint16_t int_slots;
    uint16_t vec_slots;
    uint32_t off[WS_COUNT];
    uint32_t len[WS_COUNT];
} UnpackFuncMeta;

int eir2_wire_validate_header(const uint8_t* v7_pay, size_t v7_size, Eir2WireHeader* wh, WireLayout* L, char* err,
                              size_t errlen);
int eir2_wire_validate_sigs(const Eir2WireHeader* wh, const uint8_t* sig_tab, char* err, size_t errlen);
int eir2_wire_decode_soa_ftab(const Eir2WireHeader* wh, const uint8_t* ftab_ptr, UnpackFuncMeta* meta, char* err,
                              size_t errlen);
