// ember_eir_jit_liveness.c — ISA-independent per-function call-site liveness
// analysis for the EIR JIT backends. Computes exact 64-bit INT and VEC
// live-across masks for every non-tail call instruction without storing live
// masks on the wire.

#include "ember_eir_jit_rt.h"

#include <stdlib.h>
#include <string.h>

#define EIR_LIVE_MAX_EDGES 524288u

typedef struct {
    uint64_t use_i;
    uint64_t use_v;
    uint64_t def_i;
    uint64_t def_v;
    int32_t call_idx;
} LiveIns;

typedef struct {
    uint32_t ins_start;
    uint32_t ins_count;
    uint32_t edge_start;
    uint32_t edge_count;
    uint64_t use_i;
    uint64_t use_v;
    uint64_t def_i;
    uint64_t def_v;
    uint64_t live_in_i;
    uint64_t live_in_v;
    uint64_t live_out_i;
    uint64_t live_out_v;
    int has_call;
} LiveBb;

typedef struct {
    const EirModule* m;
    EirJitCur co;
    EirJitCur cr;
    EirJitCur ci;
    LiveIns* ins;
    size_t ins_len;
    size_t ins_cap;
    uint32_t* edges;
    size_t edge_len;
    size_t edge_cap;
    LiveBb* bbs;
    uint32_t bb_count;
    uint32_t cur_bb;
    uint32_t call_count;
    EirSigEntry cur_sig;
    const EirJitFuncRegalloc* ra;
    unsigned nint_reg;
    unsigned nvec_reg;
    int failed;
} LiveCtx;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static inline uint64_t slot_bit(unsigned slot) {
    return (slot < EIR_LIVE_MASK_BITS) ? (UINT64_C(1) << slot) : 0u;
}

static inline uint64_t map_loc_bit(const uint16_t* locs, uint32_t count, unsigned nreg, unsigned slot) {
    if (slot >= count) {
        return 0u;
    }
    unsigned p = locs[slot];
    return (p < nreg) ? slot_bit(p) : 0u;
}

static inline uint64_t map_slot_bit(const LiveCtx* lv, EirRegClass cls, unsigned slot) {
    if (!lv->ra) {
        return slot_bit(slot);
    }
    if (cls == EIR_RC_VEC) {
        return map_loc_bit(lv->ra->vec_loc, lv->ra->vec_slot_count, lv->nvec_reg, slot);
    }
    if (cls == EIR_RC_INT) {
        return map_loc_bit(lv->ra->int_loc, lv->ra->int_slot_count, lv->nint_reg, slot);
    }
    return 0u;
}

static inline void mark_use(const LiveCtx* lv, LiveIns* li, EirRegClass cls, unsigned slot) {
    if (cls == EIR_RC_VEC) {
        li->use_v |= map_slot_bit(lv, cls, slot);
    } else if (cls == EIR_RC_INT) {
        li->use_i |= map_slot_bit(lv, cls, slot);
    }
}

static inline void mark_def(const LiveCtx* lv, LiveIns* li, EirRegClass cls, unsigned slot) {
    if (cls == EIR_RC_VEC) {
        li->def_v |= map_slot_bit(lv, cls, slot);
    } else if (cls == EIR_RC_INT) {
        li->def_i |= map_slot_bit(lv, cls, slot);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void skip_imm(LiveCtx* lv, EirType ty) {
    if (eir_type_is_vec(ty) || ty == EIR_T_F32 || ty == EIR_T_F64) {
        (void)eir_jit_cur_uleb(&lv->ci);
    } else {
        (void)eir_jit_cur_sleb(&lv->ci);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static inline int live_overrun(const LiveCtx* lv) {
    return lv->failed || lv->co.overrun != EIR_STREAM_OK || lv->cr.overrun != EIR_STREAM_OK
           || lv->ci.overrun != EIR_STREAM_OK;
}

static void add_edge(LiveCtx* lv, uint64_t tgt) {
    if (live_overrun(lv) || tgt >= lv->bb_count || lv->edge_len >= EIR_LIVE_MAX_EDGES) {
        lv->failed = 1;
        return;
    }
    if (lv->edge_len == lv->edge_cap) {
        size_t ncap = lv->edge_cap ? lv->edge_cap * 2u : 64u;
        uint32_t* g = (uint32_t*)realloc(lv->edges, ncap * sizeof(uint32_t));
        if (!g) {
            lv->failed = 1;
            return;
        }
        lv->edges = g;
        lv->edge_cap = ncap;
    }
    lv->edges[lv->edge_len++] = (uint32_t)tgt;
    lv->bbs[lv->cur_bb].edge_count++;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void load_sig(const EirModule* m, uint32_t si, EirSigEntry* out) {
    memcpy(out, m->sig_table + (size_t)si * sizeof(EirSigEntry), sizeof(EirSigEntry));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void scan_fmt_val(LiveCtx* lv, EirOp op, LiveIns* li) {
    uint8_t tb = eir_jit_cur_u8(&lv->co);
    EirType rty = (EirType)(tb & 0x0fu);
    EirType aux = (EirType)(tb >> 4);
    uint8_t nsrcf = eir_jit_cur_u8(&lv->co);
    unsigned nsrc = nsrcf & EIR_VAL_NSRC_MASK;
    uint8_t immmask = (nsrcf & EIR_VAL_HAS_IMM) ? eir_jit_cur_u8(&lv->co) : 0;
    unsigned dst = eir_jit_cur_slot(&lv->cr);
    mark_def(lv, li, eir_type_class(rty), dst);
    for (unsigned k = 0; k < nsrc; k++) {
        if ((immmask >> k) & 1u) {
            skip_imm(lv, aux);
        } else {
            mark_use(lv, li, eir_val_src_class(op, rty, aux, k), eir_jit_cur_slot(&lv->cr));
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void scan_mem_addr(LiveCtx* lv, uint8_t flags, LiveIns* li) {
    if (flags & EIR_MEM_HAS_BASE) {
        mark_use(lv, li, EIR_RC_INT, eir_jit_cur_slot(&lv->cr));
    }
    if (flags & EIR_MEM_HAS_INDEX) {
        mark_use(lv, li, EIR_RC_INT, eir_jit_cur_slot(&lv->cr));
    }
    (void)eir_jit_cur_sleb(&lv->ci);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void scan_fmt_load(LiveCtx* lv, LiveIns* li) {
    EirType rty = (EirType)(eir_jit_cur_u8(&lv->co) & 0x0fu);
    uint8_t flags = eir_jit_cur_u8(&lv->co);
    mark_def(lv, li, eir_type_class(rty), eir_jit_cur_slot(&lv->cr));
    scan_mem_addr(lv, flags, li);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void scan_fmt_store(LiveCtx* lv, LiveIns* li) {
    EirType vty = (EirType)(eir_jit_cur_u8(&lv->co) & 0x0fu);
    uint8_t flags = eir_jit_cur_u8(&lv->co);
    if (!(flags & EIR_STORE_VAL_IMM)) {
        mark_use(lv, li, eir_type_class(vty), eir_jit_cur_slot(&lv->cr));
    }
    scan_mem_addr(lv, flags, li);
    if (flags & EIR_STORE_VAL_IMM) {
        skip_imm(lv, vty);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void scan_fmt_cmp(LiveCtx* lv, LiveIns* li, int is_brcmp) {
    uint8_t tb = eir_jit_cur_u8(&lv->co);
    EirType rty = is_brcmp ? EIR_T_VOID : (EirType)(tb & 0x0fu);
    EirType oty = is_brcmp ? (EirType)(tb & 0x0fu) : (EirType)(tb >> 4);
    (void)eir_jit_cur_u8(&lv->co); /* pred */
    uint8_t flags = eir_jit_cur_u8(&lv->co);
    if (!is_brcmp) {
        mark_def(lv, li, eir_type_class(rty), eir_jit_cur_slot(&lv->cr));
    }
    mark_use(lv, li, eir_type_class(oty), eir_jit_cur_slot(&lv->cr));
    if (flags & EIR_CMP_B_IMM) {
        skip_imm(lv, oty);
    } else {
        mark_use(lv, li, eir_type_class(oty), eir_jit_cur_slot(&lv->cr));
    }
    if (is_brcmp) {
        add_edge(lv, eir_jit_cur_uleb(&lv->ci));
        add_edge(lv, eir_jit_cur_uleb(&lv->ci));
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void scan_fmt_switch(LiveCtx* lv, LiveIns* li) {
    (void)eir_jit_cur_u8(&lv->co);
    mark_use(lv, li, EIR_RC_INT, eir_jit_cur_slot(&lv->cr));
    uint64_t ncases = eir_jit_cur_uleb(&lv->ci);
    if (live_overrun(lv) || ncases >= EIR_LIVE_MAX_EDGES) {
        lv->failed = 1;
        return;
    }
    add_edge(lv, eir_jit_cur_uleb(&lv->ci));
    for (uint64_t k = 0; k < ncases && !live_overrun(lv); k++) {
        (void)eir_jit_cur_sleb(&lv->ci);
        add_edge(lv, eir_jit_cur_uleb(&lv->ci));
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void scan_fmt_ret(LiveCtx* lv, LiveIns* li) {
    unsigned nret = lv->cur_sig.ret_count;
    if (nret == 0) {
        return;
    }
    uint8_t flags = eir_jit_cur_u8(&lv->co);
    uint8_t mask[8] = { 0 };
    eir_jit_read_immmask(&lv->co, nret, (flags & EIR_RET_HAS_IMM) != 0, mask);
    const uint8_t* rtypes = lv->m->sig_types + lv->cur_sig.types_off + lv->cur_sig.param_count;
    for (unsigned i = 0; i < nret; i++) {
        EirType rt = (EirType)rtypes[i];
        if (eir_jit_mask_bit(mask, i)) {
            skip_imm(lv, rt);
        } else {
            mark_use(lv, li, eir_type_class(rt), eir_jit_cur_slot(&lv->cr));
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void scan_fmt_pcopy(LiveCtx* lv, LiveIns* li) {
    uint64_t n = eir_jit_cur_uleb(&lv->ci);
    if (live_overrun(lv) || n == 0 || n > EIR_MAX_PCOPY_MOVES) {
        lv->failed = 1;
        return;
    }
    for (uint64_t k = 0; k < n && !live_overrun(lv); k++) {
        uint8_t desc = eir_jit_cur_u8(&lv->co);
        EirType mt = (EirType)(desc & 0x0fu);
        EirRegClass cls = eir_type_class(mt);
        mark_def(lv, li, cls, eir_jit_cur_slot(&lv->cr));
        if (desc & EIR_PCOPY_IS_IMM) {
            skip_imm(lv, mt);
        } else {
            mark_use(lv, li, cls, eir_jit_cur_slot(&lv->cr));
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void scan_fmt_call_math(LiveCtx* lv, LiveIns* li) {
    (void)eir_jit_cur_u8(&lv->co); /* callee */
    EirType rty = (EirType)(eir_jit_cur_u8(&lv->co) & 0x0fu);
    uint8_t nsrcf = eir_jit_cur_u8(&lv->co);
    unsigned nsrc = nsrcf & EIR_VAL_NSRC_MASK;
    uint8_t immmask = (nsrcf & EIR_VAL_HAS_IMM) ? eir_jit_cur_u8(&lv->co) : 0;
    mark_def(lv, li, EIR_RC_VEC, eir_jit_cur_slot(&lv->cr));
    for (unsigned k = 0; k < nsrc; k++) {
        if ((immmask >> k) & 1u) {
            skip_imm(lv, rty);
        } else {
            mark_use(lv, li, EIR_RC_VEC, eir_jit_cur_slot(&lv->cr));
        }
    }
    li->call_idx = (int32_t)(lv->call_count++);
    lv->bbs[lv->cur_bb].has_call = 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void scan_typed_call(LiveCtx* lv, LiveIns* li, const EirType* ptypes, unsigned nparam, const EirType* rtypes,
                            unsigned nret, int is_tail, int is_indirect, uint8_t flags) {
    uint8_t mask[8] = { 0 };
    eir_jit_read_immmask(&lv->co, nparam, (flags & EIR_CALL_HAS_IMM) != 0, mask);
    if (!is_tail) {
        for (unsigned i = 0; i < nret; i++) {
            mark_def(lv, li, eir_type_class(rtypes[i]), eir_jit_cur_slot(&lv->cr));
        }
    }
    if (is_indirect) {
        mark_use(lv, li, EIR_RC_INT, eir_jit_cur_slot(&lv->cr));
    }
    for (unsigned i = 0; i < nparam; i++) {
        if (eir_jit_mask_bit(mask, i)) {
            skip_imm(lv, ptypes[i]);
        } else {
            mark_use(lv, li, eir_type_class(ptypes[i]), eir_jit_cur_slot(&lv->cr));
        }
    }
    if (!is_tail) {
        li->call_idx = (int32_t)(lv->call_count++);
        lv->bbs[lv->cur_bb].has_call = 1;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void scan_sig_call(LiveCtx* lv, LiveIns* li, uint32_t sig_idx, int is_tail, int is_indirect, uint8_t flags) {
    EirSigEntry se;
    EirType ptypes[EIR_MAX_PARAMS];
    EirType rtypes[EIR_MAX_RETURNS];
    if (sig_idx >= lv->m->sig_count) {
        lv->failed = 1;
        return;
    }
    load_sig(lv->m, sig_idx, &se);
    if (se.param_count > EIR_MAX_PARAMS || se.ret_count > EIR_MAX_RETURNS) {
        lv->failed = 1;
        return;
    }
    for (unsigned i = 0; i < se.param_count; i++) {
        ptypes[i] = (EirType)lv->m->sig_types[se.types_off + i];
    }
    for (unsigned i = 0; i < se.ret_count; i++) {
        rtypes[i] = (EirType)lv->m->sig_types[se.types_off + se.param_count + i];
    }
    scan_typed_call(lv, li, ptypes, se.param_count, rtypes, se.ret_count, is_tail, is_indirect, flags);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void scan_fmt_shuffle(LiveCtx* lv, LiveIns* li) {
    EirType rty = (EirType)(eir_jit_cur_u8(&lv->co) & 0x0fu);
    uint8_t flags = eir_jit_cur_u8(&lv->co);
    mark_def(lv, li, EIR_RC_VEC, eir_jit_cur_slot(&lv->cr));
    if (flags & EIR_SHUF_SRC0_IMM) {
        (void)eir_jit_cur_uleb(&lv->ci);
    } else {
        mark_use(lv, li, EIR_RC_VEC, eir_jit_cur_slot(&lv->cr));
    }
    if (flags & EIR_SHUF_HAS_SRC1) {
        if (flags & EIR_SHUF_SRC1_IMM) {
            (void)eir_jit_cur_uleb(&lv->ci);
        } else {
            mark_use(lv, li, EIR_RC_VEC, eir_jit_cur_slot(&lv->cr));
        }
    }
    uint64_t nlanes = eir_jit_cur_uleb(&lv->ci);
    if (live_overrun(lv) || nlanes != eir_vec_lanes(rty)) {
        lv->failed = 1;
        return;
    }
    for (uint64_t l = 0; l < nlanes && !live_overrun(lv); l++) {
        (void)eir_jit_cur_uleb(&lv->ci);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void scan_fmt_insertelt(LiveCtx* lv, LiveIns* li) {
    uint8_t tb = eir_jit_cur_u8(&lv->co);
    EirType ety = (EirType)(tb >> 4);
    uint8_t flags = eir_jit_cur_u8(&lv->co);
    mark_def(lv, li, EIR_RC_VEC, eir_jit_cur_slot(&lv->cr));
    if (flags & EIR_INS_BASE_IMM) {
        (void)eir_jit_cur_uleb(&lv->ci);
    } else if (!(flags & (EIR_INS_BASE_ZERO | EIR_INS_BASE_POISON))) {
        mark_use(lv, li, EIR_RC_VEC, eir_jit_cur_slot(&lv->cr));
    }
    (void)eir_jit_cur_uleb(&lv->ci); /* lane */
    if (flags & EIR_INS_ELT_IMM) {
        skip_imm(lv, ety);
    } else {
        mark_use(lv, li, eir_type_class(ety), eir_jit_cur_slot(&lv->cr));
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void scan_call_dispatch(LiveCtx* lv, EirFmt fmt, LiveIns* li) {
    if (fmt == EIR_FMT_CALL_MATH) {
        scan_fmt_call_math(lv, li);
        return;
    }
    uint8_t flags = eir_jit_cur_u8(&lv->co);
    if (fmt == EIR_FMT_CALL_RUNTIME) {
        const EirIntrinsicSig* isig = eir_intrinsic_sig(eir_jit_cur_uleb(&lv->ci));
        if (live_overrun(lv) || !isig) {
            lv->failed = 1;
            return;
        }
        scan_typed_call(lv, li, isig->param_types, isig->param_count, isig->ret_types, isig->ret_count, 0, 0, flags);
        return;
    }
    int is_tail = (fmt == EIR_FMT_TAIL_CALL || fmt == EIR_FMT_TAIL_CALL_INDIRECT);
    int is_ind = (fmt == EIR_FMT_CALL_INDIRECT || fmt == EIR_FMT_TAIL_CALL_INDIRECT);
    uint64_t primary = eir_jit_cur_uleb(&lv->ci);
    uint32_t sig_idx;
    if (is_ind) {
        sig_idx = (uint32_t)eir_jit_cur_uleb(&lv->ci);
    } else {
        if (live_overrun(lv) || primary >= lv->m->func_count) {
            lv->failed = 1;
            return;
        }
        EirFuncEntry cfe;
        memcpy(&cfe, lv->m->ftab + (size_t)primary * sizeof(EirFuncEntry), sizeof(cfe));
        sig_idx = cfe.sig_idx;
    }
    if (live_overrun(lv)) {
        lv->failed = 1;
        return;
    }
    scan_sig_call(lv, li, sig_idx, is_tail, is_ind, flags);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void scan_fmt_memset(LiveCtx* lv, EirOp op, LiveIns* li) {
    (void)op;
    scan_mem_addr(lv, eir_jit_cur_u8(&lv->co), li);
    (void)eir_jit_cur_sleb(&lv->ci);
    (void)eir_jit_cur_uleb(&lv->ci);
}

static void scan_fmt_alloca(LiveCtx* lv, EirOp op, LiveIns* li) {
    (void)op;
    mark_def(lv, li, EIR_RC_INT, eir_jit_cur_slot(&lv->cr));
    (void)eir_jit_cur_uleb(&lv->ci);
    (void)eir_jit_cur_uleb(&lv->ci);
}

static void scan_fmt_br(LiveCtx* lv, EirOp op, LiveIns* li) {
    (void)op;
    (void)li;
    add_edge(lv, eir_jit_cur_uleb(&lv->ci));
}

static void scan_fmt_br_cond(LiveCtx* lv, EirOp op, LiveIns* li) {
    (void)op;
    mark_use(lv, li, EIR_RC_INT, eir_jit_cur_slot(&lv->cr));
    add_edge(lv, eir_jit_cur_uleb(&lv->ci));
    add_edge(lv, eir_jit_cur_uleb(&lv->ci));
}

static void scan_fmt_nullary(LiveCtx* lv, EirOp op, LiveIns* li) {
    (void)lv;
    (void)op;
    (void)li;
}

static void scan_fmt_mov(LiveCtx* lv, EirOp op, LiveIns* li) {
    (void)op;
    EirRegClass cls = eir_type_class((EirType)(eir_jit_cur_u8(&lv->co) & 0x0fu));
    mark_def(lv, li, cls, eir_jit_cur_slot(&lv->cr));
    mark_use(lv, li, cls, eir_jit_cur_slot(&lv->cr));
}

static void scan_fmt_mov_imm(LiveCtx* lv, EirOp op, LiveIns* li) {
    (void)op;
    EirType rty = (EirType)(eir_jit_cur_u8(&lv->co) & 0x0fu);
    mark_def(lv, li, eir_type_class(rty), eir_jit_cur_slot(&lv->cr));
    skip_imm(lv, rty);
}

static void scan_fmt_extractelt(LiveCtx* lv, EirOp op, LiveIns* li) {
    (void)op;
    EirType ety = (EirType)(eir_jit_cur_u8(&lv->co) & 0x0fu);
    mark_def(lv, li, eir_type_class(ety), eir_jit_cur_slot(&lv->cr));
    mark_use(lv, li, EIR_RC_VEC, eir_jit_cur_slot(&lv->cr));
    (void)eir_jit_cur_uleb(&lv->ci);
}

static void scan_fmt_load_op(LiveCtx* lv, EirOp op, LiveIns* li) {
    (void)op;
    scan_fmt_load(lv, li);
}

static void scan_fmt_store_op(LiveCtx* lv, EirOp op, LiveIns* li) {
    (void)op;
    scan_fmt_store(lv, li);
}

static void scan_fmt_cmp_op(LiveCtx* lv, EirOp op, LiveIns* li) {
    (void)op;
    scan_fmt_cmp(lv, li, 0);
}

static void scan_fmt_brcmp_op(LiveCtx* lv, EirOp op, LiveIns* li) {
    (void)op;
    scan_fmt_cmp(lv, li, 1);
}

static void scan_fmt_switch_op(LiveCtx* lv, EirOp op, LiveIns* li) {
    (void)op;
    scan_fmt_switch(lv, li);
}

static void scan_fmt_ret_op(LiveCtx* lv, EirOp op, LiveIns* li) {
    (void)op;
    scan_fmt_ret(lv, li);
}

static void scan_fmt_pcopy_op(LiveCtx* lv, EirOp op, LiveIns* li) {
    (void)op;
    scan_fmt_pcopy(lv, li);
}

static void scan_fmt_call_op(LiveCtx* lv, EirOp op, LiveIns* li) {
    scan_call_dispatch(lv, eir_op_fmt(op), li);
}

static void scan_fmt_shuffle_op(LiveCtx* lv, EirOp op, LiveIns* li) {
    (void)op;
    scan_fmt_shuffle(lv, li);
}

static void scan_fmt_insertelt_op(LiveCtx* lv, EirOp op, LiveIns* li) {
    (void)op;
    scan_fmt_insertelt(lv, li);
}

typedef void (*LiveFmtFn)(LiveCtx* lv, EirOp op, LiveIns* li);

static const LiveFmtFn s_live_fmt_fns[] = {
    [EIR_FMT_VAL] = scan_fmt_val,
    [EIR_FMT_LOAD] = scan_fmt_load_op,
    [EIR_FMT_STORE] = scan_fmt_store_op,
    [EIR_FMT_MEMSET] = scan_fmt_memset,
    [EIR_FMT_ALLOCA] = scan_fmt_alloca,
    [EIR_FMT_CMP] = scan_fmt_cmp_op,
    [EIR_FMT_BR] = scan_fmt_br,
    [EIR_FMT_BR_COND] = scan_fmt_br_cond,
    [EIR_FMT_BR_CMP] = scan_fmt_brcmp_op,
    [EIR_FMT_SWITCH] = scan_fmt_switch_op,
    [EIR_FMT_RET] = scan_fmt_ret_op,
    [EIR_FMT_NULLARY] = scan_fmt_nullary,
    [EIR_FMT_MOV] = scan_fmt_mov,
    [EIR_FMT_MOV_IMM] = scan_fmt_mov_imm,
    [EIR_FMT_PCOPY] = scan_fmt_pcopy_op,
    [EIR_FMT_CALL_MATH] = scan_fmt_call_op,
    [EIR_FMT_CALL_RUNTIME] = scan_fmt_call_op,
    [EIR_FMT_CALL_INTERNAL] = scan_fmt_call_op,
    [EIR_FMT_TAIL_CALL] = scan_fmt_call_op,
    [EIR_FMT_CALL_INDIRECT] = scan_fmt_call_op,
    [EIR_FMT_TAIL_CALL_INDIRECT] = scan_fmt_call_op,
    [EIR_FMT_SHUFFLE] = scan_fmt_shuffle_op,
    [EIR_FMT_INSERTELT] = scan_fmt_insertelt_op,
    [EIR_FMT_EXTRACTELT] = scan_fmt_extractelt,
};

static void scan_one_instr(LiveCtx* lv, EirOp op, LiveIns* li) {
    s_live_fmt_fns[eir_op_fmt(op)](lv, op, li);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int append_ins(LiveCtx* lv, const LiveIns* li) {
    if (lv->ins_len == lv->ins_cap) {
        size_t ncap = lv->ins_cap ? lv->ins_cap * 2u : 128u;
        LiveIns* g = (LiveIns*)realloc(lv->ins, ncap * sizeof(LiveIns));
        if (!g) {
            lv->failed = 1;
            return -1;
        }
        lv->ins = g;
        lv->ins_cap = ncap;
    }
    lv->ins[lv->ins_len++] = *li;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int scan_function_blocks(LiveCtx* lv) {
    for (uint32_t bi = 0; bi < lv->bb_count && !live_overrun(lv); bi++) {
        lv->cur_bb = bi;
        LiveBb* bb = &lv->bbs[bi];
        bb->ins_start = (uint32_t)lv->ins_len;
        bb->edge_start = (uint32_t)lv->edge_len;
        for (;;) {
            uint8_t opb = eir_jit_cur_u8(&lv->co);
            if (live_overrun(lv) || opb >= EIR_OP_COUNT) {
                lv->failed = 1;
                return -1;
            }
            EirOp op = (EirOp)opb;
            LiveIns li = { 0, 0, 0, 0, -1 };
            scan_one_instr(lv, op, &li);
            if (live_overrun(lv)) {
                lv->failed = 1;
                return -1;
            }
            bb->use_i |= li.use_i & ~bb->def_i;
            bb->use_v |= li.use_v & ~bb->def_v;
            bb->def_i |= li.def_i;
            bb->def_v |= li.def_v;
            if (append_ins(lv, &li) != 0) {
                return -1;
            }
            bb->ins_count++;
            if (eir_op_is_terminator(op)) {
                break;
            }
        }
    }
    return live_overrun(lv) ? -1 : 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int update_bb_liveness(LiveBb* bb, uint64_t out_i, uint64_t out_v) {
    uint64_t in_i = bb->use_i | (out_i & ~bb->def_i);
    uint64_t in_v = bb->use_v | (out_v & ~bb->def_v);
    int out_diff = (out_i != bb->live_out_i) | (out_v != bb->live_out_v);
    int in_diff = (in_i != bb->live_in_i) | (in_v != bb->live_in_v);
    if (!(out_diff | in_diff)) {
        return 0;
    }
    bb->live_out_i = out_i;
    bb->live_out_v = out_v;
    bb->live_in_i = in_i;
    bb->live_in_v = in_v;
    return 1;
}

static void solve_dataflow(LiveCtx* lv) {
    int changed = 1;
    while (changed) {
        changed = 0;
        for (uint32_t bi = lv->bb_count; bi > 0; bi--) {
            LiveBb* bb = &lv->bbs[bi - 1u];
            uint64_t out_i = 0;
            uint64_t out_v = 0;
            for (uint32_t e = 0; e < bb->edge_count; e++) {
                uint32_t s = lv->edges[bb->edge_start + e];
                out_i |= lv->bbs[s].live_in_i;
                out_v |= lv->bbs[s].live_in_v;
            }
            if (update_bb_liveness(bb, out_i, out_v)) {
                changed = 1;
            }
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void populate_call_masks(const LiveCtx* lv, EirJitCallLive* calls) {
    for (uint32_t bi = 0; bi < lv->bb_count; bi++) {
        const LiveBb* bb = &lv->bbs[bi];
        if (!bb->has_call) {
            continue;
        }
        uint64_t live_i = bb->live_out_i;
        uint64_t live_v = bb->live_out_v;
        for (uint32_t k = bb->ins_count; k > 0; k--) {
            const LiveIns* li = &lv->ins[bb->ins_start + k - 1u];
            live_i &= ~li->def_i;
            live_v &= ~li->def_v;
            if (li->call_idx >= 0) {
                calls[li->call_idx].int_mask = live_i;
                calls[li->call_idx].vec_mask = live_v;
            }
            live_i |= li->use_i;
            live_v |= li->use_v;
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir_jit_compute_call_liveness(const EirModule* m, uint32_t fi, const EirJitFuncRegalloc* ra, unsigned nint_reg,
                                   unsigned nvec_reg, EirJitFuncLiveness* out) {
    EirFuncEntry fe;
    memcpy(&fe, m->ftab + (size_t)fi * sizeof(EirFuncEntry), sizeof(fe));

    out->count = 0;
    if (fe.bb_count == 0) {
        return 0;
    }
    if (fe.sig_idx >= m->sig_count) {
        return -1;
    }
    LiveCtx lv;
    memset(&lv, 0, sizeof(lv));
    lv.m = m;
    lv.bb_count = fe.bb_count;
    lv.ra = ra;
    lv.nint_reg = nint_reg;
    lv.nvec_reg = nvec_reg;
    load_sig(m, fe.sig_idx, &lv.cur_sig);
    if (lv.cur_sig.ret_count > EIR_MAX_RETURNS || lv.cur_sig.param_count > EIR_MAX_PARAMS) {
        return -1;
    }
    eir_jit_cur_init(&lv.co, m->ops, fe.ops_off, fe.ops_len);
    eir_jit_cur_init(&lv.cr, m->regs, fe.regs_off, fe.regs_len);
    eir_jit_cur_init(&lv.ci, m->imms, fe.imms_off, fe.imms_len);

    lv.bbs = (LiveBb*)calloc(fe.bb_count, sizeof(LiveBb));
    if (!lv.bbs) {
        return -1;
    }

    int rc = scan_function_blocks(&lv);
    if (rc == 0 && lv.call_count > 0) {
        if (lv.call_count > out->cap) {
            EirJitCallLive* g = (EirJitCallLive*)realloc(out->calls, lv.call_count * sizeof(EirJitCallLive));
            if (!g) {
                rc = -1;
            } else {
                out->calls = g;
                out->cap = lv.call_count;
            }
        }
        if (rc == 0) {
            solve_dataflow(&lv);
            populate_call_masks(&lv, out->calls);
            out->count = lv.call_count;
        }
    }

    free(lv.bbs);
    free(lv.ins);
    free(lv.edges);
    return rc;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir_jit_func_liveness_free(EirJitFuncLiveness* lv) {
    free(lv->calls);
    lv->calls = NULL;
    lv->count = 0;
    lv->cap = 0;
}
