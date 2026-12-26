// ember_eir2_jit_licm.c — shared loop-scoped LICM and 32-bit base narrowing
// analysis for the EIR v2 JIT backends (AArch64 immediate encodability rules
// are gated behind abi.hoist_ints / abi.hoist_v128).
//
// In a single linear decode of each function, this pass:
//   1. Computes function-wide narrow32_int_mask (x86-64 codegen consumes the
//      per-block bb_narrow32_in masks computed in ember_eir2_jit_regalloc.c).
//   2. Builds the CFG and computes natural loop nesting depth via Cooper-Harvey-
//      Kennedy immediate dominators.
//   3. Aggregates loop-weighted frequencies of constant-VA 4 KiB memory pages,
//      non-encodable integer constants, scalar FP pool constants, and v128
//      pool constants, greedily assigning profitable candidates to free
//      hardware registers.

#include "ember_eir2_jit_licm.h"

#include <stdlib.h>
#include <string.h>

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

typedef struct {
    Eir2Op op;
    Eir2Type rty;
    Eir2Type aux;
    unsigned k;
    uint8_t immmask;
    int64_t raw;
} ValIntImm;

static int val_imm_is_rhs(Eir2Op op, unsigned k, uint8_t immmask) {
    if (k == 1u) {
        return 1;
    }
    return op != EIR2_OP_SUB && k == 0u && (immmask & 2u) == 0u;
}

static void record_val_addsub_imm(LicmCtx* c, const ValIntImm* v) {
    unsigned wb = eir2_type_bits(v->rty);
    int sf = (wb > 32u);
    if (val_imm_is_rhs(v->op, v->k, v->immmask)) {
        uint64_t u = sf ? (uint64_t)v->raw : ((uint64_t)v->raw & 0xffffffffull);
        if (!a64_addsub_imm_ok(u, sf)) {
            record_int_use(c, u, 0u);
        }
        return;
    }
    uint64_t u = (uint64_t)v->raw & eir2_jit_width_mask(wb);
    record_int_use(c, u, 0u);
}

static int val_logic_imm_encodable(Eir2Op op, uint64_t u, int sf) {
    uint64_t all = sf ? ~UINT64_C(0) : UINT64_C(0xffffffff);
    uint32_t enc = 0;
    if (op != EIR2_OP_XOR && u == all) {
        return 1;
    }
    return a64_try_encode_bitmask_imm(u, sf, &enc);
}

static void record_val_logic_imm(LicmCtx* c, const ValIntImm* v) {
    unsigned wb = eir2_type_bits(v->rty);
    int sf = (wb > 32u);
    uint64_t u = (uint64_t)v->raw & eir2_jit_width_mask(wb);
    if (val_imm_is_rhs(v->op, v->k, v->immmask) && val_logic_imm_encodable(v->op, u, sf)) {
        return;
    }
    record_int_use(c, u, 0u);
}

static void record_val_mul_imm(LicmCtx* c, const ValIntImm* v) {
    uint64_t u = (uint64_t)v->raw & eir2_jit_width_mask(eir2_type_bits(v->rty));
    record_int_use(c, u, 0u);
}

static void record_val_select_imm(LicmCtx* c, const ValIntImm* v) {
    if (v->k != 0u) {
        record_val_mul_imm(c, v);
    }
}

static void record_val_shift_imm(LicmCtx* c, const ValIntImm* v) {
    if (v->k != 0u) {
        return;
    }
    unsigned wb = eir2_type_bits(v->rty);
    int fast_imm = ((v->immmask & 2u) != 0u) && (wb == 32u || wb == 64u);
    if (fast_imm || v->op == EIR2_OP_SHL || wb == 64u) {
        record_val_mul_imm(c, v);
        return;
    }
    uint64_t u = (v->op == EIR2_OP_ASHR) ? eir2_jit_sext_u64((uint64_t)v->raw, wb)
                                         : ((uint64_t)v->raw & eir2_jit_width_mask(wb));
    record_int_mov_use(c, u);
}

static void record_val_sdiv_imm(LicmCtx* c, const ValIntImm* v) {
    record_int_mov_use(c, eir2_jit_sext_u64((uint64_t)v->raw, eir2_type_bits(v->rty)));
}

static void record_val_udiv_imm(LicmCtx* c, const ValIntImm* v) {
    record_int_mov_use(c, (uint64_t)v->raw & eir2_jit_width_mask(eir2_type_bits(v->rty)));
}

static void record_val_sext_imm(LicmCtx* c, const ValIntImm* v) {
    record_int_mov_use(c, eir2_jit_sext_u64((uint64_t)v->raw, eir2_type_bits(v->aux)));
}

static void record_val_zext_imm(LicmCtx* c, const ValIntImm* v) {
    unsigned wb = eir2_type_bits(v->rty);
    unsigned ab = eir2_type_bits(v->aux);
    record_int_mov_use(c, (uint64_t)v->raw & eir2_jit_width_mask(ab < wb ? ab : wb));
}

static void record_val_bitcast_imm(LicmCtx* c, const ValIntImm* v) {
    if (eir2_type_class(v->rty) == EIR2_RC_INT) {
        record_val_zext_imm(c, v);
    }
}

typedef void (*ValIntImmFn)(LicmCtx* c, const ValIntImm* v);

static const ValIntImmFn s_val_int_imm_fns[EIR2_OP_COUNT] = {
    [EIR2_OP_ADD] = record_val_addsub_imm, [EIR2_OP_SUB] = record_val_addsub_imm,
    [EIR2_OP_AND] = record_val_logic_imm,  [EIR2_OP_OR] = record_val_logic_imm,
    [EIR2_OP_XOR] = record_val_logic_imm,  [EIR2_OP_MUL] = record_val_mul_imm,
    [EIR2_OP_SELECT] = record_val_select_imm, [EIR2_OP_SHL] = record_val_shift_imm,
    [EIR2_OP_LSHR] = record_val_shift_imm, [EIR2_OP_ASHR] = record_val_shift_imm,
    [EIR2_OP_UDIV] = record_val_udiv_imm,  [EIR2_OP_SDIV] = record_val_sdiv_imm,
    [EIR2_OP_UREM] = record_val_udiv_imm,  [EIR2_OP_SREM] = record_val_sdiv_imm,
    [EIR2_OP_SEXT] = record_val_sext_imm,  [EIR2_OP_ZEXT] = record_val_zext_imm,
    [EIR2_OP_TRUNC] = record_val_udiv_imm, [EIR2_OP_PTRTOINT] = record_val_zext_imm,
    [EIR2_OP_INTTOPTR] = record_val_zext_imm, [EIR2_OP_BITCAST] = record_val_bitcast_imm,
};

static int is_vec_splat_shift_imm(LicmCtx* c, Eir2Op op, Eir2Type aux, unsigned k, uint64_t idx) {
    if (k != 1u) {
        return 0;
    }
    if (op != EIR2_OP_SHL && op != EIR2_OP_LSHR && op != EIR2_OP_ASHR) {
        return 0;
    }
    Eir2JitV128 v;
    uint64_t splat = 0;
    unsigned ebits = eir2_type_bits(eir2_vec_elem(aux));
    return read_v128_pool_val(c, aux, idx, &v) < 0 || eir2_jit_vec_imm_splat_u64(v, ebits, &splat);
}

static void consume_val_vec_imm(LicmCtx* c, Eir2Op op, Eir2Type aux, unsigned k) {
    uint64_t idx = eir2_jit_cur_uleb(&c->ci);
    if (licm_overrun(c) || !c->abi.hoist_v128) {
        return;
    }
    if (!is_vec_splat_shift_imm(c, op, aux, k, idx)) {
        record_v128_use(c, aux, idx);
    }
}

static void record_gep_isum(LicmCtx* c, uint32_t isum, int has_reg) {
    if (!c->abi.hoist_ints || isum == 0u) {
        return;
    }
    if (!has_reg) {
        record_int_mov_use(c, isum);
    } else if (!a64_addsub_imm_ok(isum, 0)) {
        record_int_use(c, isum, 0u);
    }
}

static void scan_fmt_gep(LicmCtx* c, unsigned nsrc, uint8_t immmask) {
    uint32_t isum = 0;
    int has_reg = 0;
    for (unsigned k = 0; k < nsrc; k++) {
        if ((immmask >> k) & 1u) {
            isum += (uint32_t)(uint64_t)eir2_jit_cur_sleb(&c->ci);
        } else {
            (void)eir2_jit_cur_slot(&c->cr);
            has_reg = 1;
        }
    }
    if (!licm_overrun(c)) {
        record_gep_isum(c, isum, has_reg);
    }
}

static int read_pool_lo_bits(LicmCtx* c, Eir2Type aux, uint64_t idx, uint64_t* out_lo) {
    if (eir2_type_is_vec(aux)) {
        Eir2JitV128 v;
        if (read_v128_pool_val(c, aux, idx, &v) < 0) {
            return -1;
        }
        *out_lo = v.lo;
        return 0;
    }
    return read_fp_pool_bits(c, aux, idx, out_lo);
}

static void scan_bitcast_pool_imm(LicmCtx* c, Eir2Type rty, Eir2Type aux) {
    uint64_t idx = eir2_jit_cur_uleb(&c->ci);
    if (licm_overrun(c)) {
        return;
    }
    if (eir2_type_class(rty) == EIR2_RC_INT) {
        uint64_t lo = 0;
        if (read_pool_lo_bits(c, aux, idx, &lo) == 0) {
            record_int_mov_use(c, lo & eir2_jit_width_mask(eir2_type_bits(rty)));
        }
        return;
    }
    int r_vec = eir2_type_is_vec(rty);
    if (r_vec == eir2_type_is_vec(aux)) {
        record_pool_imm(c, rty, idx, 1);
    }
}

static void scan_val_src_imm(LicmCtx* c, Eir2Op op, Eir2Type rty, Eir2Type aux, unsigned k, uint8_t immmask) {
    if (op == EIR2_OP_BITCAST && eir2_type_class(aux) == EIR2_RC_VEC) {
        scan_bitcast_pool_imm(c, rty, aux);
        return;
    }
    if (eir2_type_is_vec(aux)) {
        consume_val_vec_imm(c, op, aux, k);
        return;
    }
    if (aux == EIR2_T_F32 || aux == EIR2_T_F64) {
        consume_imm(c, aux, 1);
        return;
    }
    int64_t raw = eir2_jit_cur_sleb(&c->ci);
    if (!c->abi.hoist_ints || licm_overrun(c)) {
        return;
    }
    ValIntImmFn fn = ((unsigned)op < EIR2_OP_COUNT) ? s_val_int_imm_fns[op] : NULL;
    if (fn) {
        ValIntImm v = { op, rty, aux, k, immmask, raw };
        fn(c, &v);
    }
}

static void scan_fmt_val(LicmCtx* c, Eir2Op op) {
    uint8_t tb = eir2_jit_cur_u8(&c->co);
    Eir2Type rty = (Eir2Type)(tb & 0x0fu);
    Eir2Type aux = (Eir2Type)(tb >> 4);
    uint8_t nsrcf = eir2_jit_cur_u8(&c->co);
    unsigned nsrc = nsrcf & EIR2_VAL_NSRC_MASK;
    uint8_t immmask = (nsrcf & EIR2_VAL_HAS_IMM) ? eir2_jit_cur_u8(&c->co) : 0;
    note_int_def(c, rty, eir2_jit_cur_slot(&c->cr));
    if (op == EIR2_OP_GEP) {
        scan_fmt_gep(c, nsrc, immmask);
        return;
    }
    for (unsigned k = 0; k < nsrc; k++) {
        if ((immmask >> k) & 1u) {
            scan_val_src_imm(c, op, rty, aux, k, immmask);
        } else {
            (void)eir2_jit_cur_slot(&c->cr);
        }
    }
}

static void scan_mem_addr(LicmCtx* c, uint8_t flags, int track_page, Eir2Type ty) {
    if (flags & EIR2_MEM_HAS_BASE) {
        (void)eir2_jit_cur_slot(&c->cr);
    }
    if (flags & EIR2_MEM_HAS_INDEX) {
        (void)eir2_jit_cur_slot(&c->cr);
    }
    int64_t disp = eir2_jit_cur_sleb(&c->ci);
    if (!track_page || licm_overrun(c)) {
        return;
    }
    uint32_t d32 = (uint32_t)(uint64_t)disp;
    if (!(flags & (EIR2_MEM_HAS_BASE | EIR2_MEM_HAS_INDEX))) {
        record_page_use(c, d32, ty);
    } else if (c->abi.hoist_ints && d32 != 0u && !a64_addsub_imm_ok(d32, 0)) {
        record_int_use(c, (uint64_t)d32, 0u);
    }
}

static void scan_fmt_load(LicmCtx* c, Eir2Op op) {
    (void)op;
    Eir2Type rty = (Eir2Type)(eir2_jit_cur_u8(&c->co) & 0x0fu);
    uint8_t flags = eir2_jit_cur_u8(&c->co);
    note_int_def(c, rty, eir2_jit_cur_slot(&c->cr));
    scan_mem_addr(c, flags, 1, rty);
}

static void scan_fmt_store(LicmCtx* c, Eir2Op op) {
    (void)op;
    Eir2Type vty = (Eir2Type)(eir2_jit_cur_u8(&c->co) & 0x0fu);
    uint8_t flags = eir2_jit_cur_u8(&c->co);
    if (!(flags & EIR2_STORE_VAL_IMM)) {
        (void)eir2_jit_cur_slot(&c->cr);
    }
    scan_mem_addr(c, flags, 1, vty);
    if (flags & EIR2_STORE_VAL_IMM) {
        consume_imm(c, vty, 1);
    }
}

static void scan_fmt_memset(LicmCtx* c, Eir2Op op) {
    (void)op;
    scan_mem_addr(c, eir2_jit_cur_u8(&c->co), 0, EIR2_T_I8);
    (void)eir2_jit_cur_sleb(&c->ci);
    (void)eir2_jit_cur_uleb(&c->ci);
}

static void scan_fmt_alloca(LicmCtx* c, Eir2Op op) {
    (void)op;
    (void)eir2_jit_cur_slot(&c->cr);
    (void)eir2_jit_cur_uleb(&c->ci);
    (void)eir2_jit_cur_uleb(&c->ci);
}

static void bump_c_calls(LicmCtx* c) {
    if (c->bbs[c->cur_bb].c_calls < UINT16_MAX) {
        c->bbs[c->cur_bb].c_calls++;
    }
}

static void bump_int_calls(LicmCtx* c) {
    if (c->bbs[c->cur_bb].int_calls < UINT16_MAX) {
        c->bbs[c->cur_bb].int_calls++;
    }
}

static void consume_cmp_int_imm(LicmCtx* c, Eir2Type oty, uint8_t pred) {
    int64_t raw = eir2_jit_cur_sleb(&c->ci);
    if (!c->abi.hoist_ints || licm_overrun(c)) {
        return;
    }
    unsigned obits = eir2_type_bits(oty);
    int is_signed = (pred >= EIR2_ICMP_SGT && pred <= EIR2_ICMP_SLE);
    int sf = (obits == 64u) || (obits < 32u && is_signed);
    uint64_t u = (obits < 32u && is_signed) ? eir2_jit_sext_u64((uint64_t)raw, obits)
                                            : ((uint64_t)raw & eir2_jit_width_mask(obits));
    if (u != 0u && !a64_addsub_imm_ok(u, sf)) {
        record_int_use(c, u, 0u);
    }
}

static void scan_cmp_rhs(LicmCtx* c, Eir2Type oty, uint8_t pred, uint8_t flags) {
    if (!(flags & EIR2_CMP_B_IMM)) {
        (void)eir2_jit_cur_slot(&c->cr);
        return;
    }
    if (eir2_type_class(oty) == EIR2_RC_INT) {
        consume_cmp_int_imm(c, oty, pred);
    } else {
        consume_imm(c, oty, 1);
    }
}

static void scan_fmt_cmp(LicmCtx* c, Eir2Op op) {
    int is_brcmp = (eir2_op_fmt(op) == EIR2_FMT_BR_CMP);
    uint8_t tb = eir2_jit_cur_u8(&c->co);
    Eir2Type oty = is_brcmp ? (Eir2Type)(tb & 0x0fu) : (Eir2Type)(tb >> 4);
    uint8_t pred = eir2_jit_cur_u8(&c->co);
    uint8_t flags = eir2_jit_cur_u8(&c->co);
    if (!is_brcmp) {
        note_int_def(c, (Eir2Type)(tb & 0x0fu), eir2_jit_cur_slot(&c->cr));
    }
    (void)eir2_jit_cur_slot(&c->cr);
    scan_cmp_rhs(c, oty, pred, flags);
    if (is_brcmp) {
        add_edge(c, eir2_jit_cur_uleb(&c->ci));
        add_edge(c, eir2_jit_cur_uleb(&c->ci));
    }
}

static void scan_fmt_br(LicmCtx* c, Eir2Op op) {
    (void)op;
    add_edge(c, eir2_jit_cur_uleb(&c->ci));
}

static void scan_fmt_br_cond(LicmCtx* c, Eir2Op op) {
    (void)op;
    (void)eir2_jit_cur_slot(&c->cr);
    add_edge(c, eir2_jit_cur_uleb(&c->ci));
    add_edge(c, eir2_jit_cur_uleb(&c->ci));
}

static void scan_fmt_switch(LicmCtx* c, Eir2Op op) {
    (void)op;
    (void)eir2_jit_cur_u8(&c->co);
    (void)eir2_jit_cur_slot(&c->cr);
    uint64_t ncases = eir2_jit_cur_uleb(&c->ci);
    if (licm_overrun(c) || ncases >= LICM_MAX_EDGES) {
        c->failed = 1;
        return;
    }
    add_edge(c, eir2_jit_cur_uleb(&c->ci));
    for (uint64_t k = 0; k < ncases && !licm_overrun(c); k++) {
        (void)eir2_jit_cur_sleb(&c->ci);
        add_edge(c, eir2_jit_cur_uleb(&c->ci));
    }
}

static void scan_fmt_ret(LicmCtx* c, Eir2Op op) {
    (void)op;
    unsigned nret = c->cur_sig.ret_count;
    if (nret == 0) {
        return;
    }
    uint8_t flags = eir2_jit_cur_u8(&c->co);
    uint8_t mask[8] = { 0 };
    eir2_jit_read_immmask(&c->co, nret, (flags & EIR2_RET_HAS_IMM) != 0, mask);
    const uint8_t* rtypes = c->m->sig_types + c->cur_sig.types_off + c->cur_sig.param_count;
    for (unsigned i = 0; i < nret; i++) {
        Eir2Type rt = (Eir2Type)rtypes[i];
        if (eir2_jit_mask_bit(mask, i)) {
            consume_imm(c, rt, 0);
        } else {
            (void)eir2_jit_cur_slot(&c->cr);
        }
    }
}

static void scan_fmt_nullary(LicmCtx* c, Eir2Op op) {
    (void)c;
    (void)op;
}

static void scan_fmt_mov(LicmCtx* c, Eir2Op op) {
    (void)op;
    Eir2Type ty = (Eir2Type)(eir2_jit_cur_u8(&c->co) & 0x0fu);
    note_int_def(c, ty, eir2_jit_cur_slot(&c->cr));
    (void)eir2_jit_cur_slot(&c->cr);
}

static void scan_fmt_mov_imm(LicmCtx* c, Eir2Op op) {
    (void)op;
    Eir2Type rty = (Eir2Type)(eir2_jit_cur_u8(&c->co) & 0x0fu);
    note_int_def(c, rty, eir2_jit_cur_slot(&c->cr));
    consume_imm(c, rty, 2);
}

static void scan_fmt_pcopy(LicmCtx* c, Eir2Op op) {
    (void)op;
    uint64_t n = eir2_jit_cur_uleb(&c->ci);
    if (licm_overrun(c) || n == 0 || n > EIR2_MAX_PCOPY_MOVES) {
        c->failed = 1;
        return;
    }
    for (uint64_t k = 0; k < n && !licm_overrun(c); k++) {
        uint8_t desc = eir2_jit_cur_u8(&c->co);
        Eir2Type mt = (Eir2Type)(desc & 0x0fu);
        note_int_def(c, mt, eir2_jit_cur_slot(&c->cr));
        if (desc & EIR2_PCOPY_IS_IMM) {
            consume_imm(c, mt, 0);
        } else {
            (void)eir2_jit_cur_slot(&c->cr);
        }
    }
}

static int scan_call_math_arg(LicmCtx* c, Eir2Type rty, unsigned k, int is_imm) {
    if (!is_imm) {
        (void)eir2_jit_cur_slot(&c->cr);
        return 0;
    }
    if (k == 1u && rty == EIR2_T_F64) {
        uint64_t idx = eir2_jit_cur_uleb(&c->ci);
        return !licm_overrun(c) && eir2_jit_f64_pool_is_pm_one(c->m, idx);
    }
    consume_imm(c, rty, 0);
    return 0;
}

static void scan_fmt_call_math(LicmCtx* c, Eir2Op op) {
    (void)op;
    uint8_t callee = eir2_jit_cur_u8(&c->co);
    Eir2Type rty = (Eir2Type)(eir2_jit_cur_u8(&c->co) & 0x0fu);
    uint8_t nsrcf = eir2_jit_cur_u8(&c->co);
    unsigned nsrc = nsrcf & EIR2_VAL_NSRC_MASK;
    uint8_t immmask = (nsrcf & EIR2_VAL_HAS_IMM) ? eir2_jit_cur_u8(&c->co) : 0;
    (void)eir2_jit_cur_slot(&c->cr);
    int arg1_pm_one = 0;
    for (unsigned k = 0; k < nsrc; k++) {
        arg1_pm_one |= scan_call_math_arg(c, rty, k, (immmask >> k) & 1u);
    }
    if (!eir2_jit_call_math_is_inlined(c->abi.inline_math_caps, callee, rty, nsrc, arg1_pm_one)) {
        bump_c_calls(c);
    }
}

static void scan_call_ret_defs(LicmCtx* c, const Eir2Type* rtypes, unsigned nret) {
    for (unsigned i = 0; i < nret; i++) {
        note_int_def(c, rtypes[i], eir2_jit_cur_slot(&c->cr));
    }
}

static void scan_call_params(LicmCtx* c, const Eir2Type* ptypes, unsigned nparam, const uint8_t mask[8]) {
    for (unsigned i = 0; i < nparam; i++) {
        if (eir2_jit_mask_bit(mask, i)) {
            consume_imm(c, ptypes[i], 0);
        } else {
            (void)eir2_jit_cur_slot(&c->cr);
        }
    }
}

static void scan_typed_call_body(LicmCtx* c, const Eir2Type* ptypes, unsigned nparam, const Eir2Type* rtypes,
                                 unsigned nret, int is_tail, int is_indirect, uint8_t flags) {
    uint8_t mask[8] = { 0 };
    eir2_jit_read_immmask(&c->co, nparam, (flags & EIR2_CALL_HAS_IMM) != 0, mask);
    if (!is_tail) {
        scan_call_ret_defs(c, rtypes, nret);
    }
    if (is_indirect) {
        (void)eir2_jit_cur_slot(&c->cr);
    }
    scan_call_params(c, ptypes, nparam, mask);
}

static void scan_sig_call(LicmCtx* c, uint64_t sig_idx, int is_tail, int is_indirect, uint8_t flags) {
    if (sig_idx >= c->m->sig_count) {
        c->failed = 1;
        return;
    }
    Eir2SigEntry se;
    load_sig(c->m, (uint32_t)sig_idx, &se);
    if (se.param_count > EIR2_MAX_PARAMS || se.ret_count > EIR2_MAX_RETURNS) {
        c->failed = 1;
        return;
    }
    Eir2Type ptypes[EIR2_MAX_PARAMS] = { 0 };
    Eir2Type rtypes[EIR2_MAX_RETURNS] = { 0 };
    for (unsigned i = 0; i < se.param_count; i++) {
        ptypes[i] = (Eir2Type)c->m->sig_types[se.types_off + i];
    }
    for (unsigned i = 0; i < se.ret_count; i++) {
        rtypes[i] = (Eir2Type)c->m->sig_types[se.types_off + se.param_count + i];
    }
    scan_typed_call_body(c, ptypes, se.param_count, rtypes, se.ret_count, is_tail, is_indirect, flags);
    if (!is_tail) {
        bump_int_calls(c);
    }
}

static uint64_t resolve_direct_sig(LicmCtx* c, uint64_t target) {
    if (licm_overrun(c) || target >= c->m->func_count) {
        c->failed = 1;
        return 0;
    }
    Eir2FuncEntry cfe;
    memcpy(&cfe, c->m->ftab + (size_t)target * sizeof(Eir2FuncEntry), sizeof(cfe));
    return cfe.sig_idx;
}

static void scan_fmt_call_runtime(LicmCtx* c, uint8_t flags) {
    const Eir2IntrinsicSig* isig = eir2_intrinsic_sig(eir2_jit_cur_uleb(&c->ci));
    if (licm_overrun(c) || !isig) {
        c->failed = 1;
        return;
    }
    scan_typed_call_body(c, isig->param_types, isig->param_count, isig->ret_types, isig->ret_count, 0, 0, flags);
    bump_c_calls(c);
}

static void scan_fmt_call(LicmCtx* c, Eir2Op op) {
    Eir2Fmt fmt = eir2_op_fmt(op);
    if (fmt == EIR2_FMT_CALL_MATH) {
        scan_fmt_call_math(c, op);
        return;
    }
    uint8_t flags = eir2_jit_cur_u8(&c->co);
    if (fmt == EIR2_FMT_CALL_RUNTIME) {
        scan_fmt_call_runtime(c, flags);
        return;
    }
    int is_tail = (fmt == EIR2_FMT_TAIL_CALL || fmt == EIR2_FMT_TAIL_CALL_INDIRECT);
    int is_ind = (fmt == EIR2_FMT_CALL_INDIRECT || fmt == EIR2_FMT_TAIL_CALL_INDIRECT);
    uint64_t primary = eir2_jit_cur_uleb(&c->ci);
    uint64_t sig_idx = is_ind ? eir2_jit_cur_uleb(&c->ci) : resolve_direct_sig(c, primary);
    if (!licm_overrun(c)) {
        scan_sig_call(c, sig_idx, is_tail, is_ind, flags);
    }
}

static uint64_t scan_shuffle_src_idx(LicmCtx* c, int is_imm) {
    if (!is_imm) {
        (void)eir2_jit_cur_slot(&c->cr);
        return 0;
    }
    return eir2_jit_cur_uleb(&c->ci);
}

typedef struct {
    Eir2Type rty;
    Eir2Type sty;
    uint64_t i0;
    uint64_t i1;
    uint64_t sel[4];
    unsigned nlanes;
    int s0_imm;
    int s1_imm;
    int u0;
    int u1;
} LicmShuffle;

static void record_shuffle_folded(LicmCtx* c, const LicmShuffle* sh) {
    Eir2JitV128 s0 = { 0, 0 }, s1 = { 0, 0 }, res = { 0, 0 };
    if (sh->u0 && read_v128_pool_val(c, sh->sty, sh->i0, &s0) < 0) {
        return;
    }
    if (sh->u1 && read_v128_pool_val(c, sh->sty, sh->i1, &s1) < 0) {
        return;
    }
    unsigned eb = eir2_type_bits(eir2_vec_elem(sh->rty));
    unsigned slanes = eir2_vec_lanes(sh->sty);
    for (unsigned l = 0; l < sh->nlanes; l++) {
        uint64_t s = sh->sel[l];
        if (s != EIR2_SHUF_UNDEF) {
            uint64_t bits = (s < slanes) ? licm_v128_get_lane(s0, eb, (unsigned)s)
                                         : licm_v128_get_lane(s1, eb, (unsigned)(s - slanes));
            licm_v128_put_lane(&res, eb, l, bits);
        }
    }
    record_v128_val(c, res);
}

static void scan_shuffle_sels(LicmCtx* c, LicmShuffle* sh) {
    unsigned slanes = eir2_vec_lanes(sh->sty);
    for (unsigned l = 0; l < sh->nlanes && !licm_overrun(c); l++) {
        uint64_t s = eir2_jit_cur_uleb(&c->ci);
        sh->sel[l] = s;
        if (s != EIR2_SHUF_UNDEF) {
            sh->u0 |= (s < slanes);
            sh->u1 |= (s >= slanes);
        }
    }
}

static void record_shuffle_uses(LicmCtx* c, const LicmShuffle* sh) {
    int f0 = !sh->u0 || sh->s0_imm;
    int f1 = !sh->u1 || sh->s1_imm;
    if (f0 && f1) {
        record_shuffle_folded(c, sh);
        return;
    }
    if (sh->u0 && sh->s0_imm) {
        record_v128_use(c, sh->sty, sh->i0);
    }
    if (sh->u1 && sh->s1_imm) {
        record_v128_use(c, sh->sty, sh->i1);
    }
}

static void scan_fmt_shuffle(LicmCtx* c, Eir2Op op) {
    (void)op;
    uint8_t tb = eir2_jit_cur_u8(&c->co);
    uint8_t flags = eir2_jit_cur_u8(&c->co);
    LicmShuffle sh = { 0 };
    sh.rty = (Eir2Type)(tb & 0x0fu);
    sh.sty = (Eir2Type)(tb >> 4);
    sh.s0_imm = (flags & EIR2_SHUF_SRC0_IMM) != 0;
    int has_s1 = (flags & EIR2_SHUF_HAS_SRC1) != 0;
    sh.s1_imm = has_s1 && (flags & EIR2_SHUF_SRC1_IMM) != 0;
    (void)eir2_jit_cur_slot(&c->cr);
    sh.i0 = scan_shuffle_src_idx(c, sh.s0_imm);
    sh.i1 = has_s1 ? scan_shuffle_src_idx(c, sh.s1_imm) : 0;
    uint64_t nlanes = eir2_jit_cur_uleb(&c->ci);
    if (licm_overrun(c) || nlanes != eir2_vec_lanes(sh.rty) || nlanes > 4u) {
        c->failed = 1;
        return;
    }
    sh.nlanes = (unsigned)nlanes;
    scan_shuffle_sels(c, &sh);
    if (!licm_overrun(c) && c->abi.hoist_v128) {
        record_shuffle_uses(c, &sh);
    }
}

static int read_insertelt_imm_bits(LicmCtx* c, Eir2Type ety, uint64_t* out_bits) {
    if (eir2_type_class(ety) == EIR2_RC_VEC) {
        uint64_t pidx = eir2_jit_cur_uleb(&c->ci);
        return licm_overrun(c) ? -1 : read_fp_pool_bits(c, ety, pidx, out_bits);
    }
    *out_bits = (uint64_t)eir2_jit_cur_sleb(&c->ci);
    return licm_overrun(c) ? -1 : 0;
}

static void record_insertelt_folded(LicmCtx* c, Eir2Type rty, Eir2Type ety, int base_imm, uint64_t bidx,
                                    uint64_t lane) {
    uint64_t ebits_val = 0;
    if (read_insertelt_imm_bits(c, ety, &ebits_val) < 0 || !c->abi.hoist_v128) {
        return;
    }
    Eir2JitV128 res = { 0, 0 };
    if (base_imm && read_v128_pool_val(c, rty, bidx, &res) < 0) {
        return;
    }
    unsigned eb = eir2_type_bits(ety);
    if (lane < eir2_vec_lanes(rty)) {
        licm_v128_put_lane(&res, eb, (unsigned)lane, ebits_val & eir2_jit_width_mask(eb));
    }
    record_v128_val(c, res);
}

static void scan_insertelt_unfolded(LicmCtx* c, Eir2Type rty, Eir2Type ety, int base_imm, uint64_t bidx, int elt_imm) {
    if (base_imm && !licm_overrun(c)) {
        record_v128_use(c, rty, bidx);
    }
    if (elt_imm) {
        consume_imm(c, ety, eir2_type_class(ety) == EIR2_RC_INT ? 1 : 0);
    } else {
        (void)eir2_jit_cur_slot(&c->cr);
    }
}

static void scan_fmt_insertelt(LicmCtx* c, Eir2Op op) {
    (void)op;
    uint8_t tb = eir2_jit_cur_u8(&c->co);
    Eir2Type rty = (Eir2Type)(tb & 0x0fu);
    Eir2Type ety = (Eir2Type)(tb >> 4);
    uint8_t flags = eir2_jit_cur_u8(&c->co);
    int base_imm = (flags & EIR2_INS_BASE_IMM) != 0;
    int base_zp = (flags & (EIR2_INS_BASE_ZERO | EIR2_INS_BASE_POISON)) != 0;
    int elt_imm = (flags & EIR2_INS_ELT_IMM) != 0;
    (void)eir2_jit_cur_slot(&c->cr);
    uint64_t bidx = base_imm ? eir2_jit_cur_uleb(&c->ci) : 0;
    if (!base_imm && !base_zp) {
        (void)eir2_jit_cur_slot(&c->cr);
    }
    uint64_t lane = eir2_jit_cur_uleb(&c->ci);
    if ((base_zp || base_imm) && elt_imm) {
        record_insertelt_folded(c, rty, ety, base_imm, bidx, lane);
    } else {
        scan_insertelt_unfolded(c, rty, ety, base_imm, bidx, elt_imm);
    }
}

static void scan_fmt_extractelt(LicmCtx* c, Eir2Op op) {
    (void)op;
    Eir2Type ety = (Eir2Type)(eir2_jit_cur_u8(&c->co) & 0x0fu);
    note_int_def(c, ety, eir2_jit_cur_slot(&c->cr));
    (void)eir2_jit_cur_slot(&c->cr);
    (void)eir2_jit_cur_uleb(&c->ci);
}

typedef void (*LicmFmtFn)(LicmCtx* c, Eir2Op op);

static const LicmFmtFn s_licm_fmt_fns[] = {
    [EIR2_FMT_VAL] = scan_fmt_val,          [EIR2_FMT_LOAD] = scan_fmt_load,
    [EIR2_FMT_STORE] = scan_fmt_store,      [EIR2_FMT_MEMSET] = scan_fmt_memset,
    [EIR2_FMT_ALLOCA] = scan_fmt_alloca,    [EIR2_FMT_CMP] = scan_fmt_cmp,
    [EIR2_FMT_BR] = scan_fmt_br,            [EIR2_FMT_BR_COND] = scan_fmt_br_cond,
    [EIR2_FMT_BR_CMP] = scan_fmt_cmp,       [EIR2_FMT_SWITCH] = scan_fmt_switch,
    [EIR2_FMT_RET] = scan_fmt_ret,          [EIR2_FMT_NULLARY] = scan_fmt_nullary,
    [EIR2_FMT_MOV] = scan_fmt_mov,          [EIR2_FMT_MOV_IMM] = scan_fmt_mov_imm,
    [EIR2_FMT_PCOPY] = scan_fmt_pcopy,      [EIR2_FMT_CALL_MATH] = scan_fmt_call,
    [EIR2_FMT_CALL_RUNTIME] = scan_fmt_call, [EIR2_FMT_CALL_INTERNAL] = scan_fmt_call,
    [EIR2_FMT_TAIL_CALL] = scan_fmt_call,   [EIR2_FMT_CALL_INDIRECT] = scan_fmt_call,
    [EIR2_FMT_TAIL_CALL_INDIRECT] = scan_fmt_call, [EIR2_FMT_SHUFFLE] = scan_fmt_shuffle,
    [EIR2_FMT_INSERTELT] = scan_fmt_insertelt, [EIR2_FMT_EXTRACTELT] = scan_fmt_extractelt,
};

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int scan_one_block(LicmCtx* c) {
    for (;;) {
        uint8_t opb = eir2_jit_cur_u8(&c->co);
        if (licm_overrun(c) || opb >= EIR2_OP_COUNT) {
            c->failed = 1;
            return -1;
        }
        Eir2Op op = (Eir2Op)opb;
        s_licm_fmt_fns[eir2_op_fmt(op)](c, op);
        if (licm_overrun(c)) {
            return -1;
        }
        if (eir2_op_is_terminator(op)) {
            return 0;
        }
    }
}

static int scan_function_blocks(LicmCtx* c) {
    for (uint32_t bi = 0; bi < c->bb_count; bi++) {
        c->cur_bb = bi;
        c->bbs[bi].cfg.edge_start = (uint32_t)c->edge_len;
        if (scan_one_block(c) < 0) {
            return -1;
        }
    }
    return 0;
}

static int compute_loop_depths(const LicmCtx* c, uint32_t* out_weights) {
    Eir2JitCfgBlock* blks = (Eir2JitCfgBlock*)malloc(c->bb_count * sizeof(Eir2JitCfgBlock));
    if (!blks) {
        return -1;
    }
    for (uint32_t b = 0; b < c->bb_count; b++) {
        blks[b] = c->bbs[b].cfg;
    }
    int rc = eir2_jit_compute_loop_weights(blks, c->bb_count, c->edges, c->edge_len, out_weights);
    free(blks);
    return rc;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void note_param_narrow32(LicmCtx* c) {
    unsigned ii = 0;
    for (unsigned i = 0; i < c->cur_sig.param_count; i++) {
        Eir2Type pt = (Eir2Type)c->m->sig_types[c->cur_sig.types_off + i];
        if (eir2_type_class(pt) == EIR2_RC_INT) {
            note_int_def(c, pt, ii);
            ii++;
        }
    }
}

static void sum_call_weights(const LicmCtx* c, const uint32_t* bb_w, uint64_t* out_int_w, uint64_t* out_c_w) {
    uint64_t iw = 0, cw = 0;
    for (uint32_t b = 0; b < c->bb_count; b++) {
        iw += (uint64_t)c->bbs[b].int_calls * bb_w[b];
        cw += (uint64_t)c->bbs[b].c_calls * bb_w[b];
    }
    *out_int_w = iw;
    *out_c_w = cw;
}

static int init_licm_func(const Eir2Module* m, uint32_t fi, const Eir2JitLicmAbi* abi, Eir2FuncEntry* fe, LicmCtx* c) {
    if (!m || !abi || fi >= m->func_count) {
        return -1;
    }
    memcpy(fe, m->ftab + (size_t)fi * sizeof(Eir2FuncEntry), sizeof(*fe));
    if (fe->sig_idx >= m->sig_count) {
        return -1;
    }
    c->m = m;
    c->abi = *abi;
    c->bb_count = fe->bb_count;
    c->narrow32_mask = ~UINT64_C(0);
    load_sig(m, fe->sig_idx, &c->cur_sig);
    if (c->cur_sig.param_count > EIR2_MAX_PARAMS || c->cur_sig.ret_count > EIR2_MAX_RETURNS) {
        return -1;
    }
    note_param_narrow32(c);
    eir2_jit_cur_init(&c->co, m->ops, fe->ops_off, fe->ops_len);
    eir2_jit_cur_init(&c->cr, m->regs, fe->regs_off, fe->regs_len);
    eir2_jit_cur_init(&c->ci, m->imms, fe->imms_off, fe->imms_len);
    return 0;
}

static uint64_t licm_used_mask_from_count(unsigned count, unsigned nreg) {
    unsigned n = count < nreg ? count : nreg;
    if (n == 0) {
        return 0u;
    }
    return (n >= 64u) ? ~UINT64_C(0) : ((UINT64_C(1) << n) - 1u);
}

static void run_licm_hoist(const LicmCtx* c, const Eir2FuncEntry* fe, const Eir2JitLicmAbi* abi,
                           const Eir2JitFuncRegalloc* ra, const uint32_t* bb_w, Eir2JitFuncLicm* out) {
    uint64_t call_int_w = 0, call_c_w = 0;
    sum_call_weights(c, bb_w, &call_int_w, &call_c_w);
    uint64_t used_i = ra ? ra->used_hw_int_mask : licm_used_mask_from_count(fe->int_slots, abi->nint_reg);
    uint64_t used_v = ra ? ra->used_hw_vec_mask : licm_used_mask_from_count(fe->vec_slots, abi->nvec_reg);
    select_hoist_ints(c, bb_w, used_i, call_int_w, call_c_w, out);
    select_hoist_vecs(c, bb_w, used_v, call_int_w, call_c_w, out);
}

static const uint32_t* shared_loop_weights(const Eir2JitFuncRegalloc* ra, uint32_t bb_count) {
    return (ra && ra->bb_weights && ra->bb_count == bb_count) ? ra->bb_weights : NULL;
}

static int licm_has_any_uses(const LicmCtx* c) {
    return (c->page_len | c->int_len | c->fp_len | c->v128_len) != 0;
}

static void maybe_hoist_candidates(const LicmCtx* c, const Eir2FuncEntry* fe, const Eir2JitFuncRegalloc* ra,
                                   const uint32_t* shared_w, uint32_t* own_w, Eir2JitFuncLicm* out) {
    if (!licm_has_any_uses(c)) {
        return;
    }
    const uint32_t* bb_w = shared_w;
    if (!bb_w && compute_loop_depths(c, own_w) == 0) {
        bb_w = own_w;
    }
    if (bb_w) {
        run_licm_hoist(c, fe, &c->abi, ra, bb_w, out);
    }
}

int eir2_jit_compute_licm(const Eir2Module* m, uint32_t fi, const Eir2JitLicmAbi* abi, const Eir2JitFuncRegalloc* ra,
                          Eir2JitFuncLicm* out) {
    memset(out, 0, sizeof(*out));
    Eir2FuncEntry fe = { 0 };
    LicmCtx c = { 0 };
    if (init_licm_func(m, fi, abi, &fe, &c) < 0) {
        return -1;
    }
    if (fe.bb_count == 0) {
        return 0;
    }
    const uint32_t* shared_w = shared_loop_weights(ra, fe.bb_count);
    c.skip_edges = (shared_w != NULL);
    c.bbs = (LicmBb*)calloc(fe.bb_count, sizeof(LicmBb));
    uint32_t* own_w = shared_w ? NULL : (uint32_t*)malloc(fe.bb_count * sizeof(uint32_t));
    int alloc_ok = c.bbs && (shared_w || own_w);
    int rc = alloc_ok ? scan_function_blocks(&c) : -1;
    if (rc == 0) {
        out->narrow32_int_mask = c.narrow32_mask;
        maybe_hoist_candidates(&c, &fe, ra, shared_w, own_w, out);
    }
    free(own_w);
    free(c.bbs);
    free(c.edges);
    free(c.page_uses);
    free(c.int_uses);
    free(c.fp_uses);
    free(c.v128_uses);
    return rc;
}
