#pragma once

// ember_eir2_validate_internal.h — internal types and helpers shared across
// the ember_eir2_validate*.c translation units (pure C, zero disasm deps).
// /

#include "ember_eir2_stream.h"
#include "ember_eir2_validate.h"

#include <stddef.h>
#include <stdint.h>

// Bound per-function CFG bitset working set and edge table to prevent OOM DoS
// on crafted payloads declaring huge (bb_count * slots) or SWITCH tables.
#define EIR2_MAX_CFG_BITSET_BYTES ((uint64_t)64 << 20)
#define EIR2_MAX_CFG_EDGES 524288u

typedef Eir2Cur Cur2;

typedef struct {
    Cur2 co;
    Cur2 cr;
    Cur2 ci;
} Eir2Streams;

typedef struct {
    size_t v128_off;
    size_t f64_off;
    size_t f32_off;
    size_t sig_tab_off;
    size_t sig_types_off;
    size_t icall_tab_off;
    size_t icall_ent_off;
    size_t ftab_off;
    size_t ops_off;
    size_t regs_off;
    size_t imms_off;
} Eir2Layout;

typedef struct {
    const Eir2SectionHeader* h;
    const Eir2Layout* L;
    const uint8_t* pay;
    const Eir2DisasmSink* dis;
    char* err;
    size_t errlen;
} Eir2ValModCtx;

typedef struct {
    /* Module-wide read-only views */
    const uint8_t* sig_table;
    const uint8_t* sig_types;
    uint32_t sig_count;
    const uint8_t* icall_tables;
    uint32_t icall_table_count;
    const uint8_t* ftab;
    uint32_t func_count;
    uint32_t v128_count;
    uint32_t f64_count;
    uint32_t f32_count;

    /* Current function metadata */
    uint32_t fi;
    uint32_t cur_sig_idx;
    Eir2SigEntry cur_sig;
    uint32_t bb_count;
    uint16_t int_slots;
    uint16_t vec_slots;
    unsigned iw; /* uint64_t words for INT slots */
    unsigned vw; /* uint64_t words for VEC slots */
    unsigned tw; /* iw + vw */

    /* Decode progress */
    uint32_t cur_bb;
    int last_was_term;
    uint64_t instr_count;

    /* Per-block def-before-use summaries: each array is [bb_count * tw]. */
    uint64_t* must_in;
    uint64_t* known_def;
    uint64_t* killed;
    uint64_t* pcopy_seen; /* scratch [tw] for duplicate dst detection */
    size_t cap_nwords;
    size_t cap_tw;

    /* Reusable CFG dataflow solver buffers (persisted across functions). */
    uint64_t* cs_in_bits;
    uint64_t* cs_out_tmp;
    uint8_t* cs_visited;
    uint8_t* cs_in_queue;
    uint32_t* cs_queue;

    /* CFG successor edge list built during decode */
    uint32_t* edge_off;
    uint32_t* edge_cnt;
    uint32_t cap_bb;
    uint32_t* edges;
    size_t edge_len;
    size_t edge_cap;

    const Eir2DisasmSink* dis;
    char* err;
    size_t errlen;
    int failed;
} V2State;

/* ---- Inline bitset & cursor helpers -------------------------------------- */

static inline void cur2_init(Cur2* c, const uint8_t* base, uint32_t off, uint32_t len) {
    eir2_cur_init(c, base, off, len);
}

static inline int cur2_at_end(const Cur2* c) {
    return eir2_cur_at_end(c);
}

static inline void bs_set(uint64_t* bs, unsigned idx) {
    bs[idx >> 6] |= (UINT64_C(1) << (idx & 63u));
}

static inline void bs_clear(uint64_t* bs, unsigned idx) {
    bs[idx >> 6] &= ~(UINT64_C(1) << (idx & 63u));
}

static inline int bs_test(const uint64_t* bs, unsigned idx) {
    return (bs[idx >> 6] & (UINT64_C(1) << (idx & 63u))) != 0;
}

static inline unsigned slot_bit_index(const V2State* v, Eir2RegClass cls, unsigned slot) {
    return (cls == EIR2_RC_INT) ? slot : (v->iw * 64u + slot);
}

static inline int mask_bit(const uint8_t mask[8], unsigned i) {
    return eir2_mask_bit(mask, i);
}

/* ---- Error & primitive stream helpers (ember_eir2_validate.c) ------------ */

int eir2_val_fail(char* err, size_t errlen, const char* msg);
int eir2_val_failf(char* err, size_t errlen, const char* fmt, ...);
void eir2_v2_fail(V2State* v, const char* msg);
void eir2_v2_failf(V2State* v, const char* fmt, ...);

uint8_t eir2_v2_u8(V2State* v, Cur2* c);
uint64_t eir2_v2_uleb(V2State* v, Cur2* c);
int64_t eir2_v2_sleb(V2State* v, Cur2* c);

void eir2_val_load_sig(const uint8_t* sig_table, uint32_t si, Eir2SigEntry* out);
void eir2_val_count_sig_params(const Eir2SigEntry* se, const uint8_t* sig_types, unsigned* out_int, unsigned* out_vec);
int eir2_val_sig_equal(const uint8_t* sig_table, const uint8_t* sig_types, uint32_t si_a, uint32_t si_b);
int eir2_val_sig_returns_equal(const uint8_t* sig_table, const uint8_t* sig_types, uint32_t si_a, uint32_t si_b);

/* ---- Slot, operand & CFG helpers (ember_eir2_validate_cfg.c) ------------- */

unsigned eir2_val_read_slot(V2State* v, Cur2* cr, Eir2RegClass cls);
void eir2_val_cfg_use(V2State* v, Eir2RegClass cls, unsigned slot);
void eir2_val_cfg_def(V2State* v, Eir2RegClass cls, unsigned slot);
void eir2_val_cfg_add_edge(V2State* v, uint64_t target);

void eir2_val_check_value_type(V2State* v, Eir2Type t, const char* what);
uint64_t eir2_val_decode_imm(V2State* v, Cur2* ci, Eir2Type ty);
void eir2_val_decode_types(V2State* v, Cur2* co, Eir2Type* rty, Eir2Type* aux);
Eir2Type eir2_val_decode_single_type(V2State* v, Cur2* co, const char* what);
uint8_t eir2_val_decode_flags(V2State* v, Cur2* co, uint8_t allowed_mask, const char* what);
void eir2_val_decode_mem_base(V2State* v, Cur2* cr, Eir2Instr* ins);
uint8_t eir2_val_decode_nsrc_immmask(V2State* v, Cur2* co, Eir2Instr* ins, const char* what);
void eir2_val_read_immmask_bytes(V2State* v, Cur2* co, unsigned count, int has_imm, uint8_t mask[8]);
void eir2_val_check_unique_dsts(V2State* v, unsigned nret, const unsigned* dsts, const Eir2Type* rtypes);

int eir2_val_ensure_cfg_buffers(V2State* v);
int eir2_val_verify_cfg(V2State* v, unsigned n_int_params, unsigned n_vec_params);
void eir2_val_free_cfg(V2State* v);

/* ---- Value/compare decoders (ember_eir2_validate_val.c) ------------------ */

int eir2_val_decode_fmt_val(V2State* v, Eir2Streams* st, Eir2Instr* ins);
int eir2_val_decode_fmt_cmp(V2State* v, Eir2Streams* st, Eir2Instr* ins);
int eir2_val_decode_fmt_brcmp(V2State* v, Eir2Streams* st, Eir2Instr* ins);

/* ---- Instruction decoder (ember_eir2_validate_decode.c) ------------------ */

void eir2_val_decode_instr(V2State* v, Eir2Streams* st);
