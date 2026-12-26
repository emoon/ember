// ember_eir2_validate_cfg.c — EIR v2 slot/operand decode helpers and CFG
// must-def-before-use bitset verifier (pure C).
// /

#include "ember_eir2_validate_internal.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint64_t* in_bits;
    uint64_t* out_tmp;
    uint8_t* visited;
    uint8_t* in_queue;
    uint32_t* queue;
    uint32_t qhead;
    uint32_t qtail;
    uint32_t qcap;
} CfgSolver;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir2_val_fail(char* err, size_t errlen, const char* msg) {
    if (err && errlen) {
        strncpy(err, msg, errlen - 1);
        err[errlen - 1] = 0;
    }
    return -1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir2_val_failf(char* err, size_t errlen, const char* fmt, ...) {
    if (err && errlen) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(err, errlen, fmt, ap);
        va_end(ap);
    }
    return -1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir2_v2_fail(V2State* v, const char* msg) {
    if (v->failed) {
        return;
    }
    v->failed = 1;
    eir2_val_fail(v->err, v->errlen, msg);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir2_v2_failf(V2State* v, const char* fmt, ...) {
    if (v->failed) {
        return;
    }
    v->failed = 1;
    if (v->err && v->errlen) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(v->err, v->errlen, fmt, ap);
        va_end(ap);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void v2_report_stream_err(V2State* v, int err) {
    switch ((Eir2StreamErr)err) {
        case EIR2_STREAM_EOF:
            eir2_v2_fail(v, "read past end of function stream");
            break;
        case EIR2_STREAM_ULEB_OVERFLOW:
            eir2_v2_fail(v, "uleb128 overflow");
            break;
        case EIR2_STREAM_ULEB_TOO_LONG:
            eir2_v2_fail(v, "uleb128 too long");
            break;
        case EIR2_STREAM_SLEB_OVERFLOW:
            eir2_v2_fail(v, "sleb128 overflow");
            break;
        default:
            break;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

uint8_t eir2_v2_u8(V2State* v, Cur2* c) {
    if (v->failed) {
        return 0;
    }
    uint8_t b = eir2_cur_u8(c);
    if (c->overrun != EIR2_STREAM_OK) {
        v2_report_stream_err(v, c->overrun);
        return 0;
    }
    return b;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

uint64_t eir2_v2_uleb(V2State* v, Cur2* c) {
    if (v->failed) {
        return 0;
    }
    uint64_t r = eir2_cur_uleb(c);
    if (c->overrun != EIR2_STREAM_OK) {
        v2_report_stream_err(v, c->overrun);
        return 0;
    }
    return r;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int64_t eir2_v2_sleb(V2State* v, Cur2* c) {
    if (v->failed) {
        return 0;
    }
    int64_t r = eir2_cur_sleb(c);
    if (c->overrun != EIR2_STREAM_OK) {
        v2_report_stream_err(v, c->overrun);
        return 0;
    }
    return r;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir2_val_load_sig(const uint8_t* sig_table, uint32_t si, Eir2SigEntry* out) {
    memcpy(out, sig_table + (size_t)si * sizeof(Eir2SigEntry), sizeof(Eir2SigEntry));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir2_val_count_sig_params(const Eir2SigEntry* se, const uint8_t* sig_types, unsigned* out_int, unsigned* out_vec) {
    unsigned ni = 0;
    unsigned nv = 0;
    unsigned pi;
    for (pi = 0; pi < se->param_count; pi++) {
        if (eir2_type_class((Eir2Type)sig_types[se->types_off + pi]) == EIR2_RC_VEC) {
            nv++;
        } else {
            ni++;
        }
    }
    *out_int = ni;
    *out_vec = nv;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir2_val_sig_equal(const uint8_t* sig_table, const uint8_t* sig_types, uint32_t si_a, uint32_t si_b) {
    Eir2SigEntry a;
    Eir2SigEntry b;
    size_t n;
    if (si_a == si_b) {
        return 1;
    }
    eir2_val_load_sig(sig_table, si_a, &a);
    eir2_val_load_sig(sig_table, si_b, &b);
    if (a.param_count != b.param_count || a.ret_count != b.ret_count) {
        return 0;
    }
    n = (size_t)a.param_count + (size_t)a.ret_count;
    return n == 0 || memcmp(sig_types + a.types_off, sig_types + b.types_off, n) == 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir2_val_sig_returns_equal(const uint8_t* sig_table, const uint8_t* sig_types, uint32_t si_a, uint32_t si_b) {
    Eir2SigEntry a;
    Eir2SigEntry b;
    if (si_a == si_b) {
        return 1;
    }
    eir2_val_load_sig(sig_table, si_a, &a);
    eir2_val_load_sig(sig_table, si_b, &b);
    if (a.ret_count != b.ret_count) {
        return 0;
    }
    return a.ret_count == 0
           || memcmp(sig_types + a.types_off + a.param_count, sig_types + b.types_off + b.param_count, a.ret_count)
                  == 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static unsigned decode_raw_slot(V2State* v, Cur2* cr) {
    if (v->failed) {
        return 0;
    }
    uint64_t esc = 0;
    unsigned slot = eir2_cur_slot_ex(cr, &esc);
    if (cr->overrun == EIR2_STREAM_SLOT_NONCANON) {
        eir2_v2_failf(v, "non-canonical slot escape %llu (< 255)", (unsigned long long)esc);
        return 0;
    }
    if (cr->overrun == EIR2_STREAM_SLOT_OOB) {
        eir2_v2_failf(v, "escaped slot index %llu exceeds maximum %u", (unsigned long long)esc, EIR2_MAX_SLOTS);
        return 0;
    }
    if (cr->overrun != EIR2_STREAM_OK) {
        v2_report_stream_err(v, cr->overrun);
        return 0;
    }
    return slot;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void check_slot_bounds(V2State* v, Eir2RegClass cls, unsigned s) {
    if (cls != EIR2_RC_INT && cls != EIR2_RC_VEC) {
        eir2_v2_fail(v, "slot with invalid register class");
        return;
    }
    if (cls == EIR2_RC_INT && s >= v->int_slots) {
        eir2_v2_failf(v, "INT slot %u out of range (int_slots=%u)", s, v->int_slots);
    } else if (cls == EIR2_RC_VEC && s >= v->vec_slots) {
        eir2_v2_failf(v, "VEC slot %u out of range (vec_slots=%u)", s, v->vec_slots);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

unsigned eir2_val_read_slot(V2State* v, Cur2* cr, Eir2RegClass cls) {
    unsigned s = decode_raw_slot(v, cr);
    if (v->failed) {
        return 0;
    }
    check_slot_bounds(v, cls, s);
    return v->failed ? 0 : s;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir2_val_cfg_use(V2State* v, Eir2RegClass cls, unsigned slot) {
    size_t base;
    unsigned bit;
    if (v->failed || v->tw == 0) {
        return;
    }
    base = (size_t)v->cur_bb * v->tw;
    bit = slot_bit_index(v, cls, slot);
    if (bs_test(v->known_def + base, bit)) {
        return;
    }
    if (bs_test(v->killed + base, bit)) {
        eir2_v2_failf(v, "func %u bb %u: %s slot %u read after being clobbered by call", v->fi, v->cur_bb,
                 cls == EIR2_RC_INT ? "INT" : "VEC", slot);
        return;
    }
    bs_set(v->must_in + base, bit);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir2_val_cfg_def(V2State* v, Eir2RegClass cls, unsigned slot) {
    size_t base;
    unsigned bit;
    if (v->failed || v->tw == 0) {
        return;
    }
    base = (size_t)v->cur_bb * v->tw;
    bit = slot_bit_index(v, cls, slot);
    bs_set(v->known_def + base, bit);
    bs_clear(v->killed + base, bit);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int cfg_grow_edges(V2State* v) {
    size_t ncap = v->edge_cap ? v->edge_cap * 2u : 64u;
    if (ncap > EIR2_MAX_CFG_EDGES) {
        ncap = EIR2_MAX_CFG_EDGES;
    }
    uint32_t* grown = (uint32_t*)realloc(v->edges, ncap * sizeof(uint32_t));
    if (!grown) {
        eir2_v2_fail(v, "out of memory recording CFG edges");
        return -1;
    }
    v->edges = grown;
    v->edge_cap = ncap;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir2_val_cfg_add_edge(V2State* v, uint64_t target) {
    if (v->failed) {
        return;
    }
    if (target >= v->bb_count) {
        eir2_v2_failf(v, "branch target %llu >= bb_count %u", (unsigned long long)target, v->bb_count);
        return;
    }
    if (v->edge_len >= EIR2_MAX_CFG_EDGES) {
        eir2_v2_failf(v, "function CFG edge count exceeds maximum %u", EIR2_MAX_CFG_EDGES);
        return;
    }
    if (v->edge_len == v->edge_cap && cfg_grow_edges(v) != 0) {
        return;
    }
    v->edges[v->edge_len++] = (uint32_t)target;
    v->edge_cnt[v->cur_bb]++;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir2_val_check_value_type(V2State* v, Eir2Type t, const char* what) {
    if (!v->failed && !eir2_type_is_valid_value(t)) {
        eir2_v2_failf(v, "invalid %s type %u", what, (unsigned)t);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void check_pool(V2State* v, uint64_t idx, uint32_t count, const char* what) {
    if (!v->failed && idx >= count) {
        eir2_v2_failf(v, "%s pool index %llu out of range (count=%u)", what, (unsigned long long)idx, count);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

uint64_t eir2_val_decode_imm(V2State* v, Cur2* ci, Eir2Type ty) {
    uint64_t idx;
    if (eir2_type_is_vec(ty)) {
        idx = eir2_v2_uleb(v, ci);
        check_pool(v, idx, v->v128_count, "v128");
        return idx;
    }
    if (ty == EIR2_T_F32) {
        idx = eir2_v2_uleb(v, ci);
        check_pool(v, idx, v->f32_count, "f32");
        return idx;
    }
    if (ty == EIR2_T_F64) {
        idx = eir2_v2_uleb(v, ci);
        check_pool(v, idx, v->f64_count, "f64");
        return idx;
    }
    return (uint64_t)eir2_v2_sleb(v, ci);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir2_val_decode_types(V2State* v, Cur2* co, Eir2Type* rty, Eir2Type* aux) {
    uint8_t tb = eir2_v2_u8(v, co);
    *rty = (Eir2Type)(tb & 0x0fu);
    *aux = (Eir2Type)(tb >> 4);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

Eir2Type eir2_val_decode_single_type(V2State* v, Cur2* co, const char* what) {
    uint8_t tb = eir2_v2_u8(v, co);
    Eir2Type t = (Eir2Type)(tb & 0x0fu);
    if (!v->failed && (tb & 0xf0u) != 0) {
        eir2_v2_failf(v, "non-zero reserved high nibble in %s type byte", what);
    }
    eir2_val_check_value_type(v, t, what);
    return t;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

uint8_t eir2_val_decode_flags(V2State* v, Cur2* co, uint8_t allowed_mask, const char* what) {
    uint8_t fl = eir2_v2_u8(v, co);
    if (!v->failed && (fl & (uint8_t)~allowed_mask) != 0) {
        eir2_v2_failf(v, "non-zero reserved bits in %s flags", what);
    }
    return fl;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir2_val_decode_mem_base(V2State* v, Cur2* cr, Eir2Instr* ins) {
    if (ins->flags & EIR2_MEM_HAS_BASE) {
        ins->has_base = 1;
        ins->base_slot = eir2_val_read_slot(v, cr, EIR2_RC_INT);
        eir2_val_cfg_use(v, EIR2_RC_INT, ins->base_slot);
    }
    if (ins->flags & EIR2_MEM_HAS_INDEX) {
        ins->has_index = 1;
        ins->mem_scale = (uint8_t)((ins->flags & EIR2_MEM_SCALE_MASK) >> EIR2_MEM_SCALE_SHIFT);
        ins->idx_slot = eir2_val_read_slot(v, cr, EIR2_RC_INT);
        eir2_val_cfg_use(v, EIR2_RC_INT, ins->idx_slot);
    } else if (!v->failed && (ins->flags & EIR2_MEM_SCALE_MASK) != 0) {
        eir2_v2_fail(v, "non-zero memory scale without index slot");
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void check_immmask_byte(V2State* v, unsigned nsrc, uint8_t immmask_byte, const char* what) {
    uint8_t valid;
    if (v->failed) {
        return;
    }
    valid = (nsrc >= 8u) ? 0xffu : (uint8_t)((1u << nsrc) - 1u);
    if ((immmask_byte & (uint8_t)~valid) != 0) {
        eir2_v2_failf(v, "%s immmask has bits set beyond operand count", what);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

uint8_t eir2_val_decode_nsrc_immmask(V2State* v, Cur2* co, Eir2Instr* ins, const char* what) {
    uint8_t nsrcf = eir2_v2_u8(v, co);
    uint8_t immmask_byte = 0;
    if (!v->failed && (nsrcf & EIR2_VAL_RESERVED_MASK) != 0) {
        eir2_v2_failf(v, "non-zero reserved bits in %s nsrc byte", what);
    }
    ins->flags = nsrcf & (EIR2_VAL_FLAG_NNAN | EIR2_VAL_FLAG_IN_RANGE);
    ins->nsrc = nsrcf & EIR2_VAL_NSRC_MASK;
    if (!(nsrcf & EIR2_VAL_HAS_IMM)) {
        return 0;
    }
    if (ins->nsrc == 0) {
        eir2_v2_failf(v, "%s has immediate flag with zero operands", what);
    }
    immmask_byte = eir2_v2_u8(v, co);
    ins->immmask[0] = immmask_byte;
    check_immmask_byte(v, ins->nsrc, immmask_byte, what);
    return immmask_byte;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir2_val_read_immmask_bytes(V2State* v, Cur2* co, unsigned count, int has_imm, uint8_t mask[8]) {
    unsigned nbytes;
    unsigned i;
    memset(mask, 0, 8);
    if (v->failed || !has_imm) {
        return;
    }
    if (count == 0) {
        eir2_v2_fail(v, "immmask flag set for zero-operand instruction");
        return;
    }
    nbytes = (count + 7u) / 8u;
    for (i = 0; i < nbytes && !v->failed; i++) {
        mask[i] = eir2_v2_u8(v, co);
    }
    if (!v->failed && (count & 7u) != 0) {
        uint8_t valid = (uint8_t)((1u << (count & 7u)) - 1u);
        if ((mask[nbytes - 1u] & (uint8_t)~valid) != 0) {
            eir2_v2_fail(v, "immmask has unused high bits set");
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir2_val_check_unique_dsts(V2State* v, unsigned nret, const unsigned* dsts, const Eir2Type* rtypes) {
    unsigned i;
    unsigned j;
    if (v->failed) {
        return;
    }
    for (i = 0; i < nret; i++) {
        Eir2RegClass ci = eir2_type_class(rtypes[i]);
        for (j = i + 1; j < nret; j++) {
            if (dsts[i] == dsts[j] && ci == eir2_type_class(rtypes[j])) {
                eir2_v2_failf(v, "duplicate call return destination slot %u", dsts[i]);
                return;
            }
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void cfg_solver_init(CfgSolver* cs, V2State* v) {
    uint32_t nbb = v->bb_count;
    size_t nwords = (size_t)nbb * v->tw;
    cs->in_bits = v->cs_in_bits;
    cs->out_tmp = v->cs_out_tmp;
    cs->visited = v->cs_visited;
    cs->in_queue = v->cs_in_queue;
    cs->queue = v->cs_queue;
    cs->qhead = 0;
    cs->qtail = 0;
    cs->qcap = nbb + 1u;
    memset(cs->in_bits, 0, nwords * sizeof(uint64_t));
    memset(cs->visited, 0, nbb);
    memset(cs->in_queue, 0, nbb);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint32_t cfg_solver_pop(CfgSolver* cs) {
    uint32_t b = cs->queue[cs->qhead++];
    if (cs->qhead == cs->qcap) {
        cs->qhead = 0;
    }
    cs->in_queue[b] = 0;
    return b;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void cfg_solver_enqueue(CfgSolver* cs, uint32_t s) {
    if (cs->in_queue[s]) {
        return;
    }
    cs->in_queue[s] = 1;
    cs->queue[cs->qtail++] = s;
    if (cs->qtail == cs->qcap) {
        cs->qtail = 0;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int cfg_solver_intersect(uint64_t* dst, const uint64_t* src, unsigned tw) {
    int changed = 0;
    unsigned w;
    for (w = 0; w < tw; w++) {
        uint64_t next = dst[w] & src[w];
        if (next != dst[w]) {
            dst[w] = next;
            changed = 1;
        }
    }
    return changed;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void cfg_solver_merge_succ(CfgSolver* cs, unsigned tw, uint32_t s) {
    size_t sbase = (size_t)s * tw;
    int changed;
    if (!cs->visited[s]) {
        cs->visited[s] = 1;
        memcpy(cs->in_bits + sbase, cs->out_tmp, (size_t)tw * sizeof(uint64_t));
        changed = 1;
    } else {
        changed = cfg_solver_intersect(cs->in_bits + sbase, cs->out_tmp, tw);
    }
    if (changed) {
        cfg_solver_enqueue(cs, s);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void cfg_solver_step_block(CfgSolver* cs, const V2State* v, uint32_t b) {
    unsigned tw = v->tw;
    size_t bbase = (size_t)b * tw;
    uint32_t eoff = v->edge_off[b];
    uint32_t ecnt = v->edge_cnt[b];
    unsigned w;
    uint32_t ei;
    for (w = 0; w < tw; w++) {
        cs->out_tmp[w] = (cs->in_bits[bbase + w] & ~v->killed[bbase + w]) | v->known_def[bbase + w];
    }
    for (ei = 0; ei < ecnt; ei++) {
        cfg_solver_merge_succ(cs, tw, v->edges[eoff + ei]);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int cfg_report_missing_slot(V2State* v, uint32_t bi, unsigned w, uint64_t missing) {
    unsigned bit = 0;
    while (((missing >> bit) & 1u) == 0) {
        bit++;
    }
    if (w < v->iw) {
        return eir2_val_failf(v->err, v->errlen, "func %u bb %u: INT slot %u used before being defined on all paths",
                              v->fi, bi, w * 64u + bit);
    }
    return eir2_val_failf(v->err, v->errlen, "func %u bb %u: VEC slot %u used before being defined on all paths", v->fi,
                          bi, (w - v->iw) * 64u + bit);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int cfg_check_block_uses(V2State* v, const uint64_t* in_bits, uint32_t bi) {
    size_t bbase = (size_t)bi * v->tw;
    unsigned w;
    for (w = 0; w < v->tw; w++) {
        uint64_t missing = v->must_in[bbase + w] & ~in_bits[bbase + w];
        if (missing != 0) {
            return cfg_report_missing_slot(v, bi, w, missing);
        }
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void cfg_seed_entry_params(const V2State* v, CfgSolver* cs, unsigned n_int_params, unsigned n_vec_params) {
    unsigned p;
    for (p = 0; p < n_int_params; p++) {
        bs_set(cs->in_bits, slot_bit_index(v, EIR2_RC_INT, p));
    }
    for (p = 0; p < n_vec_params; p++) {
        bs_set(cs->in_bits, slot_bit_index(v, EIR2_RC_VEC, p));
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir2_val_verify_cfg(V2State* v, unsigned n_int_params, unsigned n_vec_params) {
    CfgSolver cs;
    uint32_t bi;
    int rc = 0;

    if (v->tw == 0) {
        return 0;
    }
    cfg_solver_init(&cs, v);

    cfg_seed_entry_params(v, &cs, n_int_params, n_vec_params);
    cs.visited[0] = 1;
    cfg_solver_enqueue(&cs, 0);

    while (cs.qhead != cs.qtail) {
        uint32_t b = cfg_solver_pop(&cs);
        cfg_solver_step_block(&cs, v, b);
    }

    for (bi = 0; bi < v->bb_count; bi++) {
        if (cfg_check_block_uses(v, cs.in_bits, bi) != 0) {
            rc = -1;
            break;
        }
    }

    return rc;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static size_t next_pow2_cap(size_t cur, size_t need, size_t init_cap) {
    size_t nc = cur ? cur : init_cap;
    while (nc < need) {
        nc = (nc <= SIZE_MAX / 2u) ? (nc * 2u) : need;
    }
    return nc;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int grow_scratch_array(void** ptr, size_t nbytes) {
    void* p = realloc(*ptr, nbytes ? nbytes : 1u);
    if (!p) {
        return -1;
    }
    *ptr = p;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int grow_v2_word_arrays(V2State* v, size_t nwords) {
    if (nwords <= v->cap_nwords) {
        return 0;
    }
    size_t nc = next_pow2_cap(v->cap_nwords, nwords, 64u);
    size_t bytes = nc * sizeof(uint64_t);
    void** targets[4] = { (void**)&v->must_in, (void**)&v->known_def, (void**)&v->killed, (void**)&v->cs_in_bits };
    for (int i = 0; i < 4; i++) {
        if (grow_scratch_array(targets[i], bytes) != 0) {
            return -1;
        }
    }
    v->cap_nwords = nc;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int grow_v2_tw_arrays(V2State* v) {
    if (v->tw <= v->cap_tw) {
        return 0;
    }
    size_t bytes = (size_t)v->tw * sizeof(uint64_t);
    if (grow_scratch_array((void**)&v->pcopy_seen, bytes) != 0
        || grow_scratch_array((void**)&v->cs_out_tmp, bytes) != 0) {
        return -1;
    }
    v->cap_tw = v->tw;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int ensure_v2_cfg_bitsets(V2State* v) {
    size_t nwords = (size_t)v->bb_count * v->tw;
    if (grow_v2_word_arrays(v, nwords) != 0 || grow_v2_tw_arrays(v) != 0) {
        return eir2_val_fail(v->err, v->errlen, "out of memory allocating CFG bitsets");
    }
    memset(v->must_in, 0, nwords * sizeof(uint64_t));
    memset(v->known_def, 0, nwords * sizeof(uint64_t));
    memset(v->killed, 0, nwords * sizeof(uint64_t));
    memset(v->pcopy_seen, 0, (size_t)v->tw * sizeof(uint64_t));
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int grow_v2_bb_arrays(V2State* v) {
    if (v->bb_count <= v->cap_bb) {
        return 0;
    }
    uint32_t nc = (uint32_t)next_pow2_cap(v->cap_bb, v->bb_count, 32u);
    struct {
        void** ptr;
        size_t bytes;
    } specs[5] = {
        { (void**)&v->edge_off, (size_t)nc * sizeof(uint32_t) },
        { (void**)&v->edge_cnt, (size_t)nc * sizeof(uint32_t) },
        { (void**)&v->cs_visited, (size_t)nc },
        { (void**)&v->cs_in_queue, (size_t)nc },
        { (void**)&v->cs_queue, ((size_t)nc + 1u) * sizeof(uint32_t) },
    };
    for (int i = 0; i < 5; i++) {
        if (grow_scratch_array(specs[i].ptr, specs[i].bytes) != 0) {
            return -1;
        }
    }
    v->cap_bb = nc;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir2_val_ensure_cfg_buffers(V2State* v) {
    uint64_t bs_bytes = (uint64_t)v->bb_count * (uint64_t)v->tw * sizeof(uint64_t) * 4u;
    if (bs_bytes > EIR2_MAX_CFG_BITSET_BYTES) {
        return eir2_val_failf(v->err, v->errlen, "func %u CFG verification working set exceeds limit", v->fi);
    }
    if (grow_v2_bb_arrays(v) != 0) {
        return eir2_val_fail(v->err, v->errlen, "out of memory allocating CFG edge tables");
    }
    memset(v->edge_off, 0, (size_t)v->bb_count * sizeof(uint32_t));
    memset(v->edge_cnt, 0, (size_t)v->bb_count * sizeof(uint32_t));
    return v->tw > 0 ? ensure_v2_cfg_bitsets(v) : 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir2_val_free_cfg(V2State* v) {
    free(v->must_in);
    free(v->known_def);
    free(v->killed);
    free(v->pcopy_seen);
    free(v->cs_in_bits);
    free(v->cs_out_tmp);
    free(v->cs_visited);
    free(v->cs_in_queue);
    free(v->cs_queue);
    free(v->edge_off);
    free(v->edge_cnt);
    free(v->edges);
}
