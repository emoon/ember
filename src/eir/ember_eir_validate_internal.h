#pragma once

// ember_eir_validate_internal.h — internal types and helpers shared across
// the ember_eir_validate*.c translation units (pure C, zero disasm deps).
// /

#include "ember_arena.h"
#include "ember_eir_stream.h"
#include "ember_eir_validate.h"

#include <stddef.h>
#include <stdint.h>

// Bound per-function CFG bitset working set and edge table to prevent OOM DoS
// on crafted payloads declaring huge (bb_count * slots) or SWITCH tables.
#define EIR_MAX_CFG_BITSET_BYTES ((uint64_t)64 << 20)
#define EIR_MAX_CFG_EDGES 524288u

typedef struct {
    EirCur co;
    EirCur cr;
    EirCur ci;
} EirStreams;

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
} EirLayout;

typedef struct {
    const EirSectionHeader* h;
    const EirLayout* L;
    const uint8_t* pay;
    const EirDisasmSink* dis;
    char* err;
    size_t errlen;
} EirValModCtx;

typedef struct {
    // Module-wide read-only views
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

    // Current function metadata
    uint32_t fi;
    uint32_t cur_sig_idx;
    EirSigEntry cur_sig;
    uint32_t bb_count;
    uint16_t int_slots;
    uint16_t vec_slots;
    unsigned iw; // uint64_t words for INT slots
    unsigned vw; // uint64_t words for VEC slots
    unsigned tw; // iw + vw

    // Decode progress
    uint32_t cur_bb;
    int last_was_term;
    uint64_t instr_count;

    // Per-function CFG scratch arena (cleared between functions, destroyed once).
    EmberArena cfg_arena;

    // Per-block def-before-use summaries: each array is [bb_count * tw].
    uint64_t* must_in;
    uint64_t* known_def;
    uint64_t* killed;
    uint64_t* pcopy_seen; // scratch [tw] for duplicate dst detection

    // CFG dataflow solver buffers (allocated from cfg_arena).
    uint64_t* cs_in_bits;
    uint64_t* cs_out_tmp;
    uint8_t* cs_visited;
    uint8_t* cs_in_queue;
    uint32_t* cs_queue;

    // CFG successor edge list built during decode
    uint32_t* edge_off;
    uint32_t* edge_cnt;
    uint32_t* edges;
    size_t edge_len;
    size_t edge_cap;

    const EirDisasmSink* dis;
    char* err;
    size_t errlen;
    int failed;
} EirValState;

// ---- Inline bitset & cursor helpers --------------------------------------

static inline void cur2_init(EirCur* c, const uint8_t* base, uint32_t off, uint32_t len) {
    eir_cur_init(c, base, off, len);
}

static inline int cur2_at_end(const EirCur* c) {
    return eir_cur_at_end(c);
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

static inline unsigned slot_bit_index(const EirValState* v, EirRegClass cls, unsigned slot) {
    return (cls == EIR_RC_INT) ? slot : (v->iw * 64u + slot);
}

static inline int mask_bit(const uint8_t mask[8], unsigned i) {
    return eir_mask_bit(mask, i);
}

// ---- Error & primitive stream helpers (ember_eir_validate.c) ------------

int eir_val_fail(char* err, size_t errlen, const char* msg);
int eir_val_failf(char* err, size_t errlen, const char* fmt, ...);
void eir_vfail(EirValState* v, const char* msg);
void eir_vfailf(EirValState* v, const char* fmt, ...);

uint8_t eir_vu8(EirValState* v, EirCur* c);
uint64_t eir_vuleb(EirValState* v, EirCur* c);
int64_t eir_vsleb(EirValState* v, EirCur* c);

void eir_val_load_sig(const uint8_t* sig_table, uint32_t si, EirSigEntry* out);
void eir_val_count_sig_params(const EirSigEntry* se, const uint8_t* sig_types, unsigned* out_int, unsigned* out_vec);
int eir_val_sig_equal(const uint8_t* sig_table, const uint8_t* sig_types, uint32_t si_a, uint32_t si_b);
int eir_val_sig_returns_equal(const uint8_t* sig_table, const uint8_t* sig_types, uint32_t si_a, uint32_t si_b);

// ---- Slot, operand & CFG helpers (ember_eir_validate_cfg.c) -------------

unsigned eir_val_read_slot(EirValState* v, EirCur* cr, EirRegClass cls);
void eir_val_cfg_use(EirValState* v, EirRegClass cls, unsigned slot);
void eir_val_cfg_def(EirValState* v, EirRegClass cls, unsigned slot);
void eir_val_cfg_add_edge(EirValState* v, uint64_t target);

void eir_val_check_value_type(EirValState* v, EirType t, const char* what);
uint64_t eir_val_decode_imm(EirValState* v, EirCur* ci, EirType ty);
void eir_val_decode_types(EirValState* v, EirCur* co, EirType* rty, EirType* aux);
EirType eir_val_decode_single_type(EirValState* v, EirCur* co, const char* what);
uint8_t eir_val_decode_flags(EirValState* v, EirCur* co, uint8_t allowed_mask, const char* what);
void eir_val_decode_mem_base(EirValState* v, EirCur* cr, EirInstr* ins);
uint8_t eir_val_decode_nsrc_immmask(EirValState* v, EirCur* co, EirInstr* ins, const char* what);
void eir_val_read_immmask_bytes(EirValState* v, EirCur* co, unsigned count, int has_imm, uint8_t mask[8]);
void eir_val_check_unique_dsts(EirValState* v, unsigned nret, const unsigned* dsts, const EirType* rtypes);

int eir_val_ensure_cfg_buffers(EirValState* v);
int eir_val_verify_cfg(EirValState* v, unsigned n_int_params, unsigned n_vec_params);
void eir_val_free_cfg(EirValState* v);

// ---- Value/compare decoders (ember_eir_validate_val.c) ------------------

int eir_val_decode_fmt_val(EirValState* v, EirStreams* st, EirInstr* ins);
int eir_val_decode_fmt_cmp(EirValState* v, EirStreams* st, EirInstr* ins);
int eir_val_decode_fmt_brcmp(EirValState* v, EirStreams* st, EirInstr* ins);

// ---- Instruction decoder (ember_eir_validate_decode.c) ------------------

void eir_val_decode_instr(EirValState* v, EirStreams* st);
