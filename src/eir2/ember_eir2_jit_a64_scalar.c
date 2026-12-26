// ember_eir2_jit_a64_scalar.c — scalar integer ALU, shifts, funnel shifts,
// divide/remainder, scalar FP binop/fneg, SELECT, GEP, and FMT_VAL dispatch
// for the EIR v2 AArch64 JIT backend.
// /

#include "ember_eir2_jit_a64_internal.h"

/* ---- Shared scalar operand materializers --------------------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int a64_jit_scalar_int_reg(A64Ctx* c, const A64ScalarSrc* s, int scratch, uint64_t mask) {
    if (s->is_imm) {
        return a64_jit_int_const_reg(c, mask ? (s->ival & mask) : s->ival, scratch);
    }
    return a64_jit_int_operand(c, s->slot, scratch);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int a64_jit_scalar_fp_reg(A64Ctx* c, const A64ScalarSrc* s, int is32, int scratch) {
    if (s->is_imm) {
        int hr = a64_jit_hoist_fp_reg(c, s->fbits, is32);
        if (hr >= 0) {
            return hr;
        }
        a64_jit_set_fp_const(c, scratch, s->fbits, is32);
        return scratch;
    }
    return a64_jit_vec_operand(c, s->slot, scratch);
}

/* ---- Scalar integer ALU, shifts, funnel shifts, div/rem ------------------ */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_scalar_alu_rr(A64Ctx* c, Eir2Op op, int sf, int r, int ap, int bp) {
    static const uint8_t k_logic_opc[3] = { 0, 1, 2 };
    if (op == EIR2_OP_ADD || op == EIR2_OP_SUB) {
        a64_addsub_reg(&c->a, sf, op == EIR2_OP_SUB, 0, r, ap, bp, 0, 0);
    } else if (op == EIR2_OP_MUL) {
        a64_madd(&c->a, sf, r, ap, bp, A64_ZR, 0);
    } else {
        a64_logic_reg(&c->a, sf, k_logic_opc[op - EIR2_OP_AND], r, ap, bp);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int scalar_alu_is_comm(Eir2Op op) {
    return op == EIR2_OP_ADD || op == EIR2_OP_AND || op == EIR2_OP_OR || op == EIR2_OP_XOR;
}

static int scalar_alu_is_logic(Eir2Op op) {
    return op == EIR2_OP_AND || op == EIR2_OP_OR || op == EIR2_OP_XOR;
}

static int is_zero_sub_lhs(Eir2Op op, const A64ScalarSrc* s0, const A64ScalarSrc* s1, unsigned wbits) {
    if (op != EIR2_OP_SUB) {
        return 0;
    }
    if (!s0->is_imm || s1->is_imm) {
        return 0;
    }
    return (s0->ival & eir2_jit_width_mask(wbits)) == 0u;
}

static void emit_scalar_alu_rhs(A64Ctx* c, Eir2Op op, unsigned wbits, int r, int ap, const A64ScalarSrc* s1) {
    int sf = (wbits > 32u);
    if (s1->is_imm && (op == EIR2_OP_ADD || op == EIR2_OP_SUB)) {
        A64AddSubImm imm_op = { sf, op == EIR2_OP_SUB, r, ap, A64_S1G };
        a64_jit_emit_addsub_imm_val(c, &imm_op, s1->ival);
        return;
    }
    if (s1->is_imm && scalar_alu_is_logic(op)) {
        A64LogicImm lop = { sf, (int)(op - EIR2_OP_AND), r, ap, A64_S1G };
        a64_jit_emit_logic_imm(c, &lop, s1->ival & eir2_jit_width_mask(wbits));
        return;
    }
    int bp = a64_jit_scalar_int_reg(c, s1, A64_S1G, eir2_jit_width_mask(wbits));
    emit_scalar_alu_rr(c, op, sf, r, ap, bp);
}

static int lower_scalar_alu(A64Ctx* c, Eir2Op op, unsigned wbits, unsigned dst, const A64ScalarSrc* src) {
    int sf = (wbits > 32u);
    uint64_t wmask = eir2_jit_width_mask(wbits);
    int r = a64_jit_int_result_reg(c, dst);
    const A64ScalarSrc* s0 = &src[0];
    const A64ScalarSrc* s1 = &src[1];
    if (s0->is_imm && !s1->is_imm && scalar_alu_is_comm(op)) {
        s0 = &src[1];
        s1 = &src[0];
    }
    if (is_zero_sub_lhs(op, s0, s1, wbits)) {
        int bp = a64_jit_scalar_int_reg(c, s1, A64_S1G, wmask);
        a64_addsub_reg(&c->a, sf, 1, 0, r, A64_ZR, bp, 0, 0);
    } else {
        int ap = a64_jit_scalar_int_reg(c, s0, A64_S0G, wmask);
        emit_scalar_alu_rhs(c, op, wbits, r, ap, s1);
    }
    if (wbits < 32u) {
        a64_jit_mask_reg(c, r, wbits);
    }
    a64_jit_int_result_store(c, dst, r);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_scalar_shift_imm(A64Ctx* c, Eir2Op op, int r, int ap, unsigned cnt) {
    if (op == EIR2_OP_SHL) {
        a64_lsl_imm(&c->a, r, ap, cnt);
    } else if (op == EIR2_OP_LSHR) {
        a64_lsr_imm(&c->a, r, ap, cnt);
    } else {
        a64_asr_imm(&c->a, r, ap, cnt);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_scalar_shift_imm32(A64Ctx* c, Eir2Op op, int r, int ap, unsigned cnt) {
    if (op == EIR2_OP_SHL) {
        a64_lsl_imm32(&c->a, r, ap, cnt);
    } else if (op == EIR2_OP_LSHR) {
        a64_lsr_imm32(&c->a, r, ap, cnt);
    } else {
        a64_asr_imm32(&c->a, r, ap, cnt);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int try_lower_scalar_shift_fast_imm(A64Ctx* c, Eir2Op op, unsigned wbits, unsigned dst, int r,
                                           const A64ScalarSrc* src) {
    if (!src[1].is_imm || (wbits != 32u && wbits != 64u)) {
        return 0;
    }
    unsigned cnt = (unsigned)((src[1].ival & eir2_jit_width_mask(wbits)) & 63u);
    if (wbits == 32u && cnt >= 32u) {
        return 0;
    }
    int ap = a64_jit_scalar_int_reg(c, &src[0], A64_S0G, eir2_jit_width_mask(wbits));
    if (wbits == 32u) {
        emit_scalar_shift_imm32(c, op, r, ap, cnt);
    } else {
        emit_scalar_shift_imm(c, op, r, ap, cnt);
    }
    a64_jit_int_result_store(c, dst, r);
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_scalar_shift(A64Ctx* c, Eir2Op op, unsigned wbits, unsigned dst, const A64ScalarSrc* src) {
    int r = a64_jit_int_result_reg(c, dst);
    if (try_lower_scalar_shift_fast_imm(c, op, wbits, dst, r, src)) {
        return 0;
    }
    unsigned lhs_bits = (op == EIR2_OP_SHL) ? 64u : wbits;
    int ap = A64_S0G;
    if (lhs_bits == 64u) {
        ap = a64_jit_scalar_int_reg(c, &src[0], A64_S0G, eir2_jit_width_mask(wbits));
    } else {
        a64_jit_load_int_src_ext(c, A64_S0G, &src[0], lhs_bits, op == EIR2_OP_ASHR);
    }
    if (src[1].is_imm) {
        unsigned cnt = (unsigned)((src[1].ival & eir2_jit_width_mask(wbits)) & 63u);
        emit_scalar_shift_imm(c, op, r, ap, cnt);
    } else {
        int bp = a64_jit_int_operand(c, src[1].slot, A64_S1G);
        if (wbits < 64u) {
            a64_ubfx_w(&c->a, A64_S1G, bp, wbits);
            bp = A64_S1G;
        }
        int op2 = (op == EIR2_OP_SHL) ? 0 : (op == EIR2_OP_LSHR) ? 1 : 2;
        a64_shiftv(&c->a, 1, r, ap, bp, op2);
    }
    if (op != EIR2_OP_LSHR || wbits < 64u) {
        a64_jit_mask_reg(c, r, wbits);
    }
    a64_jit_int_result_store(c, dst, r);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void load_funnel_shift_count(A64Ctx* c, const A64ScalarSrc* s, unsigned w) {
    if (s->is_imm) {
        a64_mov_ri(&c->a, A64_S1G, s->ival & (w - 1u));
        return;
    }
    a64_jit_load_int_slot(c, A64_S1G, s->slot);
    A64LogicImm lop = { 1, 0, A64_S1G, A64_S1G, A64_S3G };
    a64_jit_emit_logic_imm(c, &lop, w - 1u);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_scalar_funnel(A64Ctx* c, Eir2Op op, unsigned wbits, unsigned dst, const A64ScalarSrc* src) {
    unsigned w = wbits ? wbits : 1u;
    a64_jit_load_int_src_ext(c, A64_S0G, &src[0], w, 0);
    a64_jit_load_int_src_ext(c, A64_S2G, &src[1], w, 0);
    int is_left = (op == EIR2_OP_FSHL);
    if (w == 1u) {
        a64_jit_store_int_slot(c, dst, is_left ? A64_S0G : A64_S2G);
        return 0;
    }
    load_funnel_shift_count(c, &src[2], w);
    size_t cbz_at = a64_hole(&c->a);
    a64_mov_ri(&c->a, A64_S3G, w);
    a64_addsub_reg(&c->a, 1, 1, 0, A64_S3G, A64_S3G, A64_S1G, 0, 0);
    int pri = is_left ? A64_S0G : A64_S2G;
    int oth = is_left ? A64_S2G : A64_S0G;
    a64_shiftv(&c->a, 1, pri, pri, A64_S1G, is_left ? 0 : 1);
    a64_shiftv(&c->a, 1, oth, oth, A64_S3G, is_left ? 1 : 0);
    a64_logic_reg(&c->a, 1, 1, pri, pri, oth);
    a64_patch_cbz(&c->a, cbz_at, 1, 0, A64_S1G);
    a64_jit_mask_reg(c, pri, wbits);
    a64_jit_store_int_slot(c, dst, pri);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_scalar_divrem(A64Ctx* c, Eir2Op op, unsigned wbits, unsigned dst, const A64ScalarSrc* src) {
    int sgn = (op == EIR2_OP_SDIV || op == EIR2_OP_SREM);
    int want_rem = (op == EIR2_OP_UREM || op == EIR2_OP_SREM);
    a64_jit_load_int_src_ext(c, A64_S0G, &src[0], wbits, sgn);
    a64_jit_load_int_src_ext(c, A64_S1G, &src[1], wbits, sgn);
    int r = a64_jit_int_result_reg(c, dst);
    if (!want_rem) {
        a64_divr(&c->a, 1, r, A64_S0G, A64_S1G, sgn);
    } else {
        a64_divr(&c->a, 1, A64_S2G, A64_S0G, A64_S1G, sgn);
        a64_madd(&c->a, 1, A64_S0G, A64_S2G, A64_S1G, A64_S0G, 1);
        a64_addsub_imm(&c->a, 1, 1, 1, A64_ZR, A64_S1G, 0, 0);
        a64_csel(&c->a, 1, r, A64_S0G, A64_ZR, A64_CC_NE, 0);
    }
    a64_jit_mask_reg(c, r, wbits);
    a64_jit_int_result_store(c, dst, r);
    return 0;
}

/* ---- Scalar FP binop, FNEG, SELECT & GEP --------------------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_scalar_fneg(A64Ctx* c, Eir2Type rty, unsigned dst, const A64ScalarSrc* src) {
    int is32 = (rty == EIR2_T_F32);
    int dx = a64_jit_vec_result_reg(c, dst, A64_S0X);
    if (src[0].is_imm) {
        uint64_t sign = is32 ? UINT64_C(0x80000000) : UINT64_C(0x8000000000000000);
        a64_jit_set_fp_const(c, dx, src[0].fbits ^ sign, is32);
    } else {
        int sx = a64_jit_vec_operand(c, src[0].slot, A64_S0X);
        a64_fp1(&c->a, is32 ? A64_FP_S : A64_FP_D, A64_FP1_FNEG, dx, sx);
    }
    a64_jit_vec_result_store(c, dst, dx);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_scalar_fp_binop(A64Ctx* c, Eir2Op op, Eir2Type rty, unsigned dst, const A64ScalarSrc* src) {
    static const int k_fp2_op[4] = { A64_FP2_FADD, A64_FP2_FSUB, A64_FP2_FMUL, A64_FP2_FDIV };
    int is32 = (rty == EIR2_T_F32);
    int ftype = is32 ? A64_FP_S : A64_FP_D;
    int ax = a64_jit_scalar_fp_reg(c, &src[0], is32, A64_S0X);
    int bx = a64_jit_scalar_fp_reg(c, &src[1], is32, A64_S1X);
    int dx = a64_jit_vec_result_reg(c, dst, A64_S2X);
    if (op == EIR2_OP_FMIN || op == EIR2_OP_FMAX) {
        a64_fcmp_rr(&c->a, ftype, ax, bx);
        a64_fcsel(&c->a, ftype, dx, ax, bx, op == EIR2_OP_FMIN ? A64_CC_MI : A64_CC_GT);
    } else {
        a64_fp2(&c->a, ftype, k_fp2_op[op - EIR2_OP_FADD], dx, ax, bx);
    }
    a64_jit_vec_result_store(c, dst, dx);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_scalar_select_fp(A64Ctx* c, Eir2Type rty, unsigned dst, const A64ScalarSrc* src, int cc) {
    int is32 = (rty == EIR2_T_F32);
    int tx = a64_jit_scalar_fp_reg(c, &src[1], is32, A64_S0X);
    int fx = a64_jit_scalar_fp_reg(c, &src[2], is32, A64_S1X);
    int dx = a64_jit_vec_result_reg(c, dst, A64_S2X);
    a64_fcsel(&c->a, is32 ? A64_FP_S : A64_FP_D, dx, tx, fx, cc);
    a64_jit_vec_result_store(c, dst, dx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int select_int_val_reg(A64Ctx* c, const A64ScalarSrc* s, int scratch, uint64_t m) {
    if (s->is_imm && (s->ival & m) == 0u) {
        return A64_ZR;
    }
    return a64_jit_scalar_int_reg(c, s, scratch, m);
}

static void emit_scalar_select_int(A64Ctx* c, unsigned wbits, unsigned dst, const A64ScalarSrc* src, int cc) {
    uint64_t m = eir2_jit_width_mask(wbits);
    int sf = (wbits > 32u);
    int tr = select_int_val_reg(c, &src[1], A64_S0G, m);
    int fr = select_int_val_reg(c, &src[2], A64_S1G, m);
    int r = a64_jit_int_result_reg(c, dst);
    a64_csel(&c->a, sf, r, tr, fr, cc, 0);
    if (wbits < 32u) {
        a64_jit_mask_reg(c, r, wbits);
    }
    a64_jit_int_result_store(c, dst, r);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int select_val_reads_loc(const A64Ctx* c, Eir2Type rty, const A64ScalarSrc* src, unsigned loc) {
    if (eir2_type_class(rty) != EIR2_RC_INT) {
        return 0;
    }
    return (!src[1].is_imm && a64_int_loc(c, src[1].slot) == loc)
           || (!src[2].is_imm && a64_int_loc(c, src[2].slot) == loc);
}

static void maybe_rewind_dead_cset(A64Ctx* c, const A64LowerCur* lc, Eir2Type rty, unsigned dst,
                                   const A64ScalarSrc* src) {
    if (a64_phys_int_reg(c->flags.loc) < 0 || c->a.len != c->flags.cset_at + 4u || c->a.oom) {
        return;
    }
    if (select_val_reads_loc(c, rty, src, c->flags.loc)) {
        return;
    }
    int overwrites_cond = (eir2_type_class(rty) == EIR2_RC_INT && a64_int_loc(c, dst) == c->flags.loc);
    if (overwrites_cond || a64_jit_loc_dead_in_block(c, lc, c->flags.loc)) {
        a64_jit_flags_rewind_cset(c);
    }
}

static int lower_scalar_select(A64Ctx* c, const A64LowerCur* lc, Eir2Type rty, unsigned dst, const A64ScalarSrc* src) {
    int cc = A64_CC_NE;
    if (!src[0].is_imm && a64_jit_flags_match_slot(c, src[0].slot, &cc)) {
        maybe_rewind_dead_cset(c, lc, rty, dst, src);
    } else {
        int cp = a64_jit_scalar_int_reg(c, &src[0], A64_S2G, 0);
        a64_tst_bit0(&c->a, cp);
    }
    if (eir2_type_class(rty) == EIR2_RC_VEC) {
        emit_scalar_select_fp(c, rty, dst, src, cc);
    } else {
        emit_scalar_select_int(c, eir2_type_bits(rty), dst, src, cc);
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void accumulate_gep_term(A64Ctx* c, const A64ScalarSrc* term, int* run, int* did_w, uint32_t* isum) {
    if (term->is_imm) {
        *isum += (uint32_t)term->ival;
        return;
    }
    int sp = a64_jit_int_operand(c, term->slot, (*run < 0) ? A64_S0G : A64_S1G);
    if (*run < 0) {
        *run = sp;
    } else {
        a64_addsub_reg(&c->a, 0, 0, 0, A64_S0G, *run, sp, 0, 0);
        *run = A64_S0G;
        *did_w = 1;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_scalar_gep(A64Ctx* c, unsigned dst, unsigned nsrc, const A64ScalarSrc* src) {
    uint32_t isum = 0;
    int run = -1;
    int did_w = 0;
    for (unsigned k = 0; k < nsrc; k++) {
        accumulate_gep_term(c, &src[k], &run, &did_w, &isum);
    }
    int r = a64_jit_int_result_reg(c, dst);
    if (run < 0) {
        a64_jit_set_int_const(c, r, isum);
    } else if (isum != 0) {
        a64_jit_emit_add_u32_imm(c, r, run, isum, A64_S1G);
    } else if (!did_w || r != run) {
        a64_mov_rr(&c->a, 0, r, run);
    }
    a64_jit_int_result_store(c, dst, r);
    return 0;
}

/* ---- Scalar FMT_VAL dispatch table & decoder ----------------------------- */

typedef struct {
    Eir2Op op;
    Eir2Type rty;
    Eir2Type aux;
    unsigned dst;
    unsigned nsrc;
    uint8_t val_flags;
    const A64LowerCur* lc;
} ScalarValArgs;

typedef int (*ScalarValFn)(A64Ctx* c, const ScalarValArgs* a, const A64ScalarSrc* src);

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int sv_alu(A64Ctx* c, const ScalarValArgs* a, const A64ScalarSrc* src) {
    return lower_scalar_alu(c, a->op, eir2_type_bits(a->rty), a->dst, src);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int sv_shift(A64Ctx* c, const ScalarValArgs* a, const A64ScalarSrc* src) {
    return lower_scalar_shift(c, a->op, eir2_type_bits(a->rty), a->dst, src);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int sv_funnel(A64Ctx* c, const ScalarValArgs* a, const A64ScalarSrc* src) {
    return lower_scalar_funnel(c, a->op, eir2_type_bits(a->rty), a->dst, src);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int sv_divrem(A64Ctx* c, const ScalarValArgs* a, const A64ScalarSrc* src) {
    return lower_scalar_divrem(c, a->op, eir2_type_bits(a->rty), a->dst, src);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int sv_fp_binop(A64Ctx* c, const ScalarValArgs* a, const A64ScalarSrc* src) {
    return lower_scalar_fp_binop(c, a->op, a->rty, a->dst, src);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int sv_fneg(A64Ctx* c, const ScalarValArgs* a, const A64ScalarSrc* src) {
    return lower_scalar_fneg(c, a->rty, a->dst, src);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int sv_select(A64Ctx* c, const ScalarValArgs* a, const A64ScalarSrc* src) {
    return lower_scalar_select(c, a->lc, a->rty, a->dst, src);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int sv_gep(A64Ctx* c, const ScalarValArgs* a, const A64ScalarSrc* src) {
    return lower_scalar_gep(c, a->dst, a->nsrc, src);
}

static int sv_unary_fp(A64Ctx* c, const ScalarValArgs* a, const A64ScalarSrc* src) {
    a64_jit_emit_unary_fp_scalar(c, a->op, a->rty, a->dst, src);
    return 0;
}

static int sv_fma(A64Ctx* c, const ScalarValArgs* a, const A64ScalarSrc* src) {
    a64_jit_emit_fma_scalar(c, a->rty, a->dst, src);
    return 0;
}

static int sv_copysign(A64Ctx* c, const ScalarValArgs* a, const A64ScalarSrc* src) {
    a64_jit_emit_copysign_scalar(c, a->rty, a->dst, src);
    return 0;
}

static const ScalarValFn s_scalar_val_fn[EIR2_OP_COUNT] = {
    [EIR2_OP_ADD] = sv_alu,
    [EIR2_OP_SUB] = sv_alu,
    [EIR2_OP_MUL] = sv_alu,
    [EIR2_OP_AND] = sv_alu,
    [EIR2_OP_OR] = sv_alu,
    [EIR2_OP_XOR] = sv_alu,
    [EIR2_OP_SHL] = sv_shift,
    [EIR2_OP_LSHR] = sv_shift,
    [EIR2_OP_ASHR] = sv_shift,
    [EIR2_OP_FSHL] = sv_funnel,
    [EIR2_OP_FSHR] = sv_funnel,
    [EIR2_OP_UDIV] = sv_divrem,
    [EIR2_OP_SDIV] = sv_divrem,
    [EIR2_OP_UREM] = sv_divrem,
    [EIR2_OP_SREM] = sv_divrem,
    [EIR2_OP_FADD] = sv_fp_binop,
    [EIR2_OP_FSUB] = sv_fp_binop,
    [EIR2_OP_FMUL] = sv_fp_binop,
    [EIR2_OP_FDIV] = sv_fp_binop,
    [EIR2_OP_FMIN] = sv_fp_binop,
    [EIR2_OP_FMAX] = sv_fp_binop,
    [EIR2_OP_FNEG] = sv_fneg,
    [EIR2_OP_SELECT] = sv_select,
    [EIR2_OP_GEP] = sv_gep,
    [EIR2_OP_SQRT] = sv_unary_fp,
    [EIR2_OP_FABS] = sv_unary_fp,
    [EIR2_OP_FLOOR] = sv_unary_fp,
    [EIR2_OP_CEIL] = sv_unary_fp,
    [EIR2_OP_FTRUNC] = sv_unary_fp,
    [EIR2_OP_RINT] = sv_unary_fp,
    [EIR2_OP_NEARBYINT] = sv_unary_fp,
    [EIR2_OP_ROUND] = sv_unary_fp,
    [EIR2_OP_FMA] = sv_fma,
    [EIR2_OP_COPYSIGN] = sv_copysign,
};

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_scalar_val(A64Ctx* c, const ScalarValArgs* a, const A64ScalarSrc* src) {
    ScalarValFn fn = ((unsigned)a->op < EIR2_OP_COUNT) ? s_scalar_val_fn[a->op] : NULL;
    if (fn) {
        return fn(c, a, src);
    }
    return a64_jit_lower_scalar_cast(c, a->op, a->rty, a->aux, a->dst, a->val_flags, src);
}

typedef struct {
    Eir2Type rty;
    Eir2Type aux;
    unsigned dst;
    unsigned nsrc;
    uint8_t immmask;
    uint8_t val_flags;
} ValHead;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_vec_val_srcs(A64Ctx* c, A64LowerCur* lc, Eir2Type aux, unsigned nsrc, uint8_t immmask,
                                A64VecSrc* out) {
    memset(out, 0, sizeof(A64VecSrc) * EIR2_MAX_OP_SRCS);
    for (unsigned k = 0; k < nsrc; k++) {
        if ((immmask >> k) & 1u) {
            out[k].is_imm = 1;
            out[k].vimm = a64_jit_read_imm_v128(c, &lc->ci, aux);
        } else {
            out[k].slot = eir2_jit_cur_slot(&lc->cr);
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_scalar_val_srcs(A64Ctx* c, A64LowerCur* lc, Eir2Type aux, unsigned nsrc, uint8_t immmask,
                                   A64ScalarSrc* out) {
    memset(out, 0, sizeof(A64ScalarSrc) * EIR2_MAX_OP_SRCS);
    for (unsigned k = 0; k < nsrc; k++) {
        int is_imm = (immmask >> k) & 1u;
        out[k].is_imm = is_imm;
        if (!is_imm) {
            out[k].slot = eir2_jit_cur_slot(&lc->cr);
            continue;
        }
        if (eir2_type_class(aux) == EIR2_RC_VEC) {
            Eir2JitV128 fv = a64_jit_read_imm_vec_or_fp(c, &lc->ci, aux);
            out[k].fbits = fv.lo;
            out[k].ival = fv.lo;
        } else {
            out[k].ival = (uint64_t)eir2_jit_cur_sleb(&lc->ci);
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_val_vec(A64Ctx* c, Eir2Op op, A64LowerCur* lc, const ValHead* vh) {
    A64VecSrc vsrc[EIR2_MAX_OP_SRCS];
    decode_vec_val_srcs(c, lc, vh->aux, vh->nsrc, vh->immmask, vsrc);
    if (a64_cur_overrun(lc)) {
        return a64_jit_fail(c, "EIR v2 vector value op ran past stream end");
    }
    return lc->emit ? a64_jit_lower_vec_val(c, op, vh->rty, vh->aux, vh->dst, vh->val_flags, vsrc) : 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int a64_jit_lower_val(A64Ctx* c, A64LowerCur* lc) {
    Eir2Op op = lc->op;
    uint8_t tb = eir2_jit_cur_u8(&lc->co);
    uint8_t nsrcf = eir2_jit_cur_u8(&lc->co);
    ValHead vh;
    vh.rty = (Eir2Type)(tb & 0x0fu);
    vh.aux = (Eir2Type)(tb >> 4);
    vh.nsrc = nsrcf & EIR2_VAL_NSRC_MASK;
    vh.val_flags = nsrcf & EIR2_VAL_FLAG_IN_RANGE;
    vh.immmask = (nsrcf & EIR2_VAL_HAS_IMM) ? eir2_jit_cur_u8(&lc->co) : 0;
    vh.dst = eir2_jit_cur_slot(&lc->cr);

    if (op == EIR2_OP_BITCAST) {
        return a64_jit_lower_bitcast(c, lc, vh.rty, vh.aux, vh.immmask, vh.dst);
    }
    if (eir2_type_is_vec(vh.rty)) {
        return lower_val_vec(c, op, lc, &vh);
    }
    A64ScalarSrc src[EIR2_MAX_OP_SRCS];
    decode_scalar_val_srcs(c, lc, vh.aux, vh.nsrc, vh.immmask, src);
    if (a64_cur_overrun(lc)) {
        return a64_jit_fail(c, "EIR v2 value op ran past stream end");
    }
    if (!lc->emit) {
        return 0;
    }
    ScalarValArgs a = { op, vh.rty, vh.aux, vh.dst, vh.nsrc, vh.val_flags, lc };
    return lower_scalar_val(c, &a, src);
}
