// ember_eir2_jit_a64_cmp.c — ICMP, FCMP (scalar & NEON packed), NEON blend,
// and fused BR_CMP lowering for the EIR v2 AArch64 JIT backend.
// /

#include "ember_eir2_jit_a64_internal.h"

/* ---- Compare predicate tables -------------------------------------------- */

typedef struct {
    uint8_t cc;
    uint8_t is_signed;
    uint8_t v_u;
    uint8_t v_opc;
    uint8_t v_swap;
    uint8_t v_neg;
} IcmpInfo;

static const IcmpInfo s_icmp_info[10] = {
    [EIR2_ICMP_EQ] = { A64_CC_EQ, 0, A64_VCM_EQ_U, A64_VCM_EQ_OPC, 0, 0 },
    [EIR2_ICMP_NE] = { A64_CC_NE, 0, A64_VCM_EQ_U, A64_VCM_EQ_OPC, 0, 1 },
    [EIR2_ICMP_UGT] = { A64_CC_HI, 0, A64_VCM_HI_U, A64_VCM_HI_OPC, 0, 0 },
    [EIR2_ICMP_UGE] = { A64_CC_HS, 0, A64_VCM_HS_U, A64_VCM_HS_OPC, 0, 0 },
    [EIR2_ICMP_ULT] = { A64_CC_LO, 0, A64_VCM_HI_U, A64_VCM_HI_OPC, 1, 0 },
    [EIR2_ICMP_ULE] = { A64_CC_LS, 0, A64_VCM_HS_U, A64_VCM_HS_OPC, 1, 0 },
    [EIR2_ICMP_SGT] = { A64_CC_GT, 1, A64_VCM_GT_U, A64_VCM_GT_OPC, 0, 0 },
    [EIR2_ICMP_SGE] = { A64_CC_GE, 1, A64_VCM_GE_U, A64_VCM_GE_OPC, 0, 0 },
    [EIR2_ICMP_SLT] = { A64_CC_LT, 1, A64_VCM_GT_U, A64_VCM_GT_OPC, 1, 0 },
    [EIR2_ICMP_SLE] = { A64_CC_LE, 1, A64_VCM_GE_U, A64_VCM_GE_OPC, 1, 0 },
};

typedef struct {
    int8_t cc; /* single NZCV condition, or -1 if cc_a|cc_b or constval */
    int8_t cc_a;
    int8_t cc_b;
    int8_t constval; /* 0/1 or -1 */
    uint8_t v_op1;
    uint8_t v_swap1;
    uint8_t v_op2;
    uint8_t v_swap2;
    uint8_t v_has2;
    uint8_t v_neg;
} FcmpInfo;

static const FcmpInfo s_fcmp_info[16] = {
    [EIR2_FCMP_FALSE - EIR2_FCMP_FALSE] = { -1, -1, -1, 0, 0, 0, 0, 0, 0, 0 },
    [EIR2_FCMP_OEQ - EIR2_FCMP_FALSE] = { A64_CC_EQ, -1, -1, -1, 0, 0, 0, 0, 0, 0 },
    [EIR2_FCMP_OGT - EIR2_FCMP_FALSE] = { A64_CC_GT, -1, -1, -1, 1, 0, 0, 0, 0, 0 },
    [EIR2_FCMP_OGE - EIR2_FCMP_FALSE] = { A64_CC_GE, -1, -1, -1, 2, 0, 0, 0, 0, 0 },
    [EIR2_FCMP_OLT - EIR2_FCMP_FALSE] = { A64_CC_MI, -1, -1, -1, 1, 1, 0, 0, 0, 0 },
    [EIR2_FCMP_OLE - EIR2_FCMP_FALSE] = { A64_CC_LS, -1, -1, -1, 2, 1, 0, 0, 0, 0 },
    [EIR2_FCMP_ONE - EIR2_FCMP_FALSE] = { -1, A64_CC_MI, A64_CC_GT, -1, 1, 0, 1, 1, 1, 0 },
    [EIR2_FCMP_ORD - EIR2_FCMP_FALSE] = { A64_CC_VC, -1, -1, -1, 2, 0, 1, 1, 1, 0 },
    [EIR2_FCMP_UNO - EIR2_FCMP_FALSE] = { A64_CC_VS, -1, -1, -1, 2, 0, 1, 1, 1, 1 },
    [EIR2_FCMP_UEQ - EIR2_FCMP_FALSE] = { -1, A64_CC_EQ, A64_CC_VS, -1, 1, 0, 1, 1, 1, 1 },
    [EIR2_FCMP_UGT - EIR2_FCMP_FALSE] = { A64_CC_HI, -1, -1, -1, 2, 1, 0, 0, 0, 1 },
    [EIR2_FCMP_UGE - EIR2_FCMP_FALSE] = { A64_CC_PL, -1, -1, -1, 1, 1, 0, 0, 0, 1 },
    [EIR2_FCMP_ULT - EIR2_FCMP_FALSE] = { A64_CC_LT, -1, -1, -1, 2, 0, 0, 0, 0, 1 },
    [EIR2_FCMP_ULE - EIR2_FCMP_FALSE] = { A64_CC_LE, -1, -1, -1, 1, 0, 0, 0, 0, 1 },
    [EIR2_FCMP_UNE - EIR2_FCMP_FALSE] = { A64_CC_NE, -1, -1, -1, 0, 0, 0, 0, 0, 1 },
    [EIR2_FCMP_TRUE - EIR2_FCMP_FALSE] = { -1, -1, -1, 1, 0, 0, 0, 0, 0, 0 },
};

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static const IcmpInfo* icmp_info(uint8_t pred) {
    return &s_icmp_info[(pred <= EIR2_ICMP_SLE) ? pred : 0u];
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static const FcmpInfo* fcmp_info(uint8_t pred) {
    if (pred < EIR2_FCMP_FALSE || pred > EIR2_FCMP_TRUE) {
        return NULL;
    }
    return &s_fcmp_info[pred - EIR2_FCMP_FALSE];
}

/* ---- Shared integer load-and-extend & NEON blend helpers ----------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_load_int_src_ext(A64Ctx* c, int dst_g, const A64ScalarSrc* s, unsigned bits, int is_signed) {
    if (s->is_imm) {
        uint64_t v = is_signed ? eir2_jit_sext_u64(s->ival, bits) : (s->ival & eir2_jit_width_mask(bits));
        a64_jit_set_int_const(c, dst_g, v);
        return;
    }
    a64_jit_load_int_slot(c, dst_g, s->slot);
    if (is_signed) {
        a64_jit_sext_reg(c, dst_g, bits);
    } else {
        a64_jit_zext_reg(c, dst_g, bits);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_emit_blend(A64Ctx* c, int Q, int dx, int m, int ar, int br) {
    if (m == dx) {
        a64_vbsl(&c->a, Q, dx, ar, br);
    } else if (dx == ar) {
        a64_vbif(&c->a, Q, dx, br, m);
    } else if (dx == br) {
        a64_vbit(&c->a, Q, dx, ar, m);
    } else {
        a64_vmov(&c->a, Q, dx, m);
        a64_vbsl(&c->a, Q, dx, ar, br);
    }
}

/* ---- Scalar ICMP / FCMP flag emitters ------------------------------------ */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_icmp_flags_word(A64Ctx* c, int sf, unsigned a_slot, const A64ScalarSrc* b) {
    int ap = a64_jit_int_operand(c, a_slot, A64_S0G);
    if (b->is_imm) {
        a64_jit_emit_cmp_imm(c, sf, ap, b->ival, A64_S1G);
        return;
    }
    int bp = a64_jit_int_operand(c, b->slot, A64_S1G);
    a64_addsub_reg(&c->a, sf, 1, 1, A64_ZR, ap, bp, 0, 0);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int load_narrow_cmp_reg(A64Ctx* c, unsigned slot, int scratch, unsigned bits, int is_signed) {
    int p = a64_jit_int_operand(c, slot, scratch);
    if (is_signed) {
        a64_sbfx_w(&c->a, scratch, p, bits);
        return scratch;
    }
    if (!a64_gpr_is_zext(&c->a, p, bits)) {
        a64_ubfx_w(&c->a, scratch, p, bits);
        return scratch;
    }
    return p;
}

static void emit_icmp_flags_narrow(A64Ctx* c, unsigned oty_bits, int is_signed, unsigned a_slot,
                                   const A64ScalarSrc* b) {
    int sf = is_signed ? 1 : 0;
    int ap = load_narrow_cmp_reg(c, a_slot, A64_S0G, oty_bits, is_signed);
    if (b->is_imm) {
        uint64_t imm = is_signed ? eir2_jit_sext_u64(b->ival, oty_bits) : (b->ival & eir2_jit_width_mask(oty_bits));
        a64_jit_emit_cmp_imm(c, sf, ap, imm, A64_S1G);
        return;
    }
    int bp = load_narrow_cmp_reg(c, b->slot, A64_S1G, oty_bits, is_signed);
    a64_addsub_reg(&c->a, sf, 1, 1, A64_ZR, ap, bp, 0, 0);
}

static int emit_icmp_flags(A64Ctx* c, uint8_t pred, unsigned oty_bits, unsigned a_slot, const A64ScalarSrc* b) {
    const IcmpInfo* ii = icmp_info(pred);
    if (oty_bits == 32u || oty_bits == 64u) {
        emit_icmp_flags_word(c, oty_bits == 64u, a_slot, b);
    } else {
        emit_icmp_flags_narrow(c, oty_bits, ii->is_signed, a_slot, b);
    }
    return ii->cc;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_cset_and_track(A64Ctx* c, unsigned dst_slot, int r, int cc) {
    uint8_t prev_z = ((unsigned)r < 31u) ? c->a.gpr_zext[r] : 0u;
    size_t cset_at = c->a.len;
    a64_cset(&c->a, r, cc);
    a64_jit_int_result_store(c, dst_slot, r);
    a64_jit_flags_set(c, dst_slot, cc, cset_at, prev_z);
}

static void emit_fcmp_bool(A64Ctx* c, unsigned dst_slot, uint8_t pred, int is32, int lhs_x, int rhs_x, int dst_g) {
    const FcmpInfo* fi = fcmp_info(pred);
    if (!fi) {
        a64_jit_fail(c, "unhandled fcmp predicate");
        return;
    }
    if (fi->constval >= 0) {
        c->flags.valid = 0;
        a64_mov_ri(&c->a, dst_g, (uint64_t)(unsigned)fi->constval);
        a64_jit_int_result_store(c, dst_slot, dst_g);
        return;
    }
    if (rhs_x < 0) {
        a64_fcmp_zero(&c->a, is32 ? A64_FP_S : A64_FP_D, lhs_x);
    } else {
        a64_fcmp_rr(&c->a, is32 ? A64_FP_S : A64_FP_D, lhs_x, rhs_x);
    }
    if (fi->cc >= 0) {
        emit_cset_and_track(c, dst_slot, dst_g, fi->cc);
        return;
    }
    /* Compound predicates (ONE, UEQ) cannot be represented by a single NZCV cc; keep cset. */
    c->flags.valid = 0;
    a64_cset(&c->a, dst_g, fi->cc_a);
    a64_cset(&c->a, A64_S1G, fi->cc_b);
    a64_logic_reg(&c->a, 1, 1, dst_g, dst_g, A64_S1G);
    a64_jit_int_result_store(c, dst_slot, dst_g);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

typedef struct {
    int Q;
    int dbl;
    int ax;
    int bx;
} VfcmpCtx;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vfcmp_one(A64Asm* a, const VfcmpCtx* vc, int which, int swap, int Rd) {
    int Rn = swap ? vc->bx : vc->ax;
    int Rm = swap ? vc->ax : vc->bx;
    if (which == 0) {
        a64_vfcmeq(a, vc->Q, vc->dbl, Rd, Rn, Rm);
    } else if (which == 1) {
        a64_vfcmgt(a, vc->Q, vc->dbl, Rd, Rn, Rm);
    } else {
        a64_vfcmge(a, vc->Q, vc->dbl, Rd, Rn, Rm);
    }
}

/* ---- FMT_CMP lowering ---------------------------------------------------- */

typedef struct {
    Eir2Type oty;
    uint8_t pred;
    int b_imm;
    unsigned dst;
    unsigned lhs;
    unsigned rhs;
    uint64_t iimm;
    Eir2JitV128 vimm;
} CmpOp;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vec_fcmp_const(A64Ctx* c, unsigned dst, int constval) {
    uint64_t all = constval ? ~UINT64_C(0) : 0;
    int dx = a64_jit_vec_result_reg(c, dst, A64_S2X);
    a64_jit_set_vec_const(c, dx, (Eir2JitV128) { all, all });
    a64_jit_vec_result_store(c, dst, dx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vec_fcmp_body(A64Ctx* c, const FcmpInfo* fi, const VfcmpCtx* vc, int half) {
    emit_vfcmp_one(&c->a, vc, fi->v_op1, fi->v_swap1, A64_S2X);
    if (fi->v_has2) {
        emit_vfcmp_one(&c->a, vc, fi->v_op2, fi->v_swap2, A64_S3X);
        a64_vorr(&c->a, vc->Q, A64_S2X, A64_S2X, A64_S3X);
    }
    if (fi->v_neg) {
        a64_vnot(&c->a, vc->Q, A64_S2X, A64_S2X);
    }
    if (half) {
        a64_vperm(&c->a, 1, 2, A64_PERM_ZIP1, A64_S2X, A64_S2X, A64_S2X);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_vec_fcmp(A64Ctx* c, const CmpOp* cm) {
    const FcmpInfo* fi = fcmp_info(cm->pred);
    if (!fi) {
        return a64_jit_fail(c, "unhandled vector fcmp predicate");
    }
    if (fi->constval >= 0) {
        emit_vec_fcmp_const(c, cm->dst, fi->constval);
        return 0;
    }
    int half = (cm->oty == EIR2_T_V2F32);
    A64VecSrc bsrc = { cm->b_imm, cm->rhs, cm->vimm };
    VfcmpCtx vc = {
        half ? 0 : 1,
        eir2_type_bits(eir2_vec_elem(cm->oty)) == 64u,
        a64_jit_vec_operand(c, cm->lhs, A64_S0X),
        a64_jit_vec_src_reg(c, &bsrc, A64_S1X),
    };
    emit_vec_fcmp_body(c, fi, &vc, half);
    a64_jit_store_vec_slot(c, cm->dst, A64_S2X);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_vec_icmp(A64Ctx* c, const CmpOp* cm) {
    if (cm->pred > EIR2_ICMP_SLE) {
        return a64_jit_fail(c, "unhandled vector icmp predicate");
    }
    const IcmpInfo* ii = &s_icmp_info[cm->pred];
    int size = (eir2_type_bits(eir2_vec_elem(cm->oty)) == 64u) ? 3 : 2;
    A64VecSrc bsrc = { cm->b_imm, cm->rhs, cm->vimm };
    int ax = a64_jit_vec_operand(c, cm->lhs, A64_S0X);
    int bx = a64_jit_vec_src_reg(c, &bsrc, A64_S1X);
    int dx = a64_jit_vec_result_reg(c, cm->dst, A64_S2X);
    a64_simd3(&c->a, 1, ii->v_u, size, ii->v_opc, dx, ii->v_swap ? bx : ax, ii->v_swap ? ax : bx);
    if (ii->v_neg) {
        a64_vnot(&c->a, 1, dx, dx);
    }
    a64_jit_vec_result_store(c, cm->dst, dx);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int fcmp_rhs_is_pos_zero(const CmpOp* cm, int is32) {
    if (!cm->b_imm) {
        return 0;
    }
    uint64_t lo = is32 ? (cm->vimm.lo & 0xffffffffull) : cm->vimm.lo;
    return lo == 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_scalar_fcmp_val(A64Ctx* c, const CmpOp* cm, int r) {
    int is32 = (cm->oty == EIR2_T_F32);
    int ax = a64_jit_vec_operand(c, cm->lhs, A64_S0X);
    if (fcmp_rhs_is_pos_zero(cm, is32)) {
        emit_fcmp_bool(c, cm->dst, cm->pred, is32, ax, -1, r);
        return;
    }
    A64ScalarSrc bsrc = { cm->b_imm, cm->rhs, 0, cm->vimm.lo };
    int bx = a64_jit_scalar_fp_reg(c, &bsrc, is32, A64_S1X);
    emit_fcmp_bool(c, cm->dst, cm->pred, is32, ax, bx, r);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_scalar_cmp(A64Ctx* c, Eir2Op op, const CmpOp* cm) {
    int r = a64_jit_int_result_reg(c, cm->dst);
    if (op == EIR2_OP_ICMP) {
        A64ScalarSrc b = { cm->b_imm, cm->rhs, cm->iimm, 0 };
        int cc = emit_icmp_flags(c, cm->pred, eir2_type_bits(cm->oty), cm->lhs, &b);
        emit_cset_and_track(c, cm->dst, r, cc);
    } else {
        emit_scalar_fcmp_val(c, cm, r);
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_cmp_rhs_imm(A64Ctx* c, A64LowerCur* lc, Eir2Type oty, int is_vec_class, CmpOp* cm) {
    if (!cm->b_imm) {
        return;
    }
    if (is_vec_class) {
        cm->vimm = a64_jit_read_imm_vec_or_fp(c, &lc->ci, oty);
    } else {
        cm->iimm = (uint64_t)eir2_jit_cur_sleb(&lc->ci);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int a64_jit_lower_cmp(A64Ctx* c, A64LowerCur* lc) {
    Eir2Op op = lc->op;
    CmpOp cm = { 0 };
    uint8_t tb = eir2_jit_cur_u8(&lc->co);
    cm.oty = (Eir2Type)(tb >> 4);
    cm.pred = eir2_jit_cur_u8(&lc->co);
    cm.b_imm = (eir2_jit_cur_u8(&lc->co) & EIR2_CMP_B_IMM) != 0;
    cm.dst = eir2_jit_cur_slot(&lc->cr);
    cm.lhs = eir2_jit_cur_slot(&lc->cr);
    cm.rhs = cm.b_imm ? 0 : eir2_jit_cur_slot(&lc->cr);
    decode_cmp_rhs_imm(c, lc, cm.oty, eir2_type_class(cm.oty) == EIR2_RC_VEC, &cm);
    if (a64_cur_overrun(lc)) {
        return a64_jit_fail(c, "EIR v2 cmp ran past stream end");
    }
    if (!lc->emit) {
        return 0;
    }
    if (eir2_type_is_vec(cm.oty)) {
        return (op == EIR2_OP_FCMP) ? emit_vec_fcmp(c, &cm) : emit_vec_icmp(c, &cm);
    }
    return emit_scalar_cmp(c, op, &cm);
}

/* ---- FMT_BR_CMP lowering ------------------------------------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_br_fcmp_cc(A64Ctx* c, const FcmpInfo* fi, uint32_t t, uint32_t fl, uint32_t blk) {
    if (fi->cc >= 0) {
        a64_jit_emit_branch_pair(c, fi->cc, t, fl, blk);
        return;
    }
    a64_jit_emit_branch(c, fi->cc_a, t);
    a64_jit_emit_branch_pair(c, fi->cc_b, t, fl, blk);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_br_fcmp(A64Ctx* c, const CmpOp* cm, uint32_t t, uint32_t fl, uint32_t blk) {
    const FcmpInfo* fi = fcmp_info(cm->pred);
    if (!fi) {
        return a64_jit_fail(c, "unhandled fcmp predicate in br_cmp");
    }
    if (fi->constval >= 0) {
        uint32_t tgt = fi->constval ? t : fl;
        if (tgt != blk + 1u) {
            a64_jit_emit_branch(c, A64_BR_UNCOND, tgt);
        }
        return 1;
    }
    int is32 = (cm->oty == EIR2_T_F32);
    int ax = a64_jit_vec_operand(c, cm->lhs, A64_S0X);
    if (fcmp_rhs_is_pos_zero(cm, is32)) {
        a64_fcmp_zero(&c->a, is32 ? A64_FP_S : A64_FP_D, ax);
    } else {
        A64ScalarSrc bsrc = { cm->b_imm, cm->rhs, 0, cm->vimm.lo };
        int bx = a64_jit_scalar_fp_reg(c, &bsrc, is32, A64_S1X);
        a64_fcmp_rr(&c->a, is32 ? A64_FP_S : A64_FP_D, ax, bx);
    }
    emit_br_fcmp_cc(c, fi, t, fl, blk);
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int try_emit_br_icmp_cbz(A64Ctx* c, const CmpOp* cm, uint32_t t, uint32_t fl, uint32_t blk) {
    if (!cm->b_imm || (cm->pred != EIR2_ICMP_EQ && cm->pred != EIR2_ICMP_NE)) {
        return 0;
    }
    unsigned obits = eir2_type_bits(cm->oty);
    if ((cm->iimm & eir2_jit_width_mask(obits)) != 0u) {
        return 0;
    }
    int ap = (obits < 32u) ? load_narrow_cmp_reg(c, cm->lhs, A64_S0G, obits, 0)
                           : a64_jit_int_operand(c, cm->lhs, A64_S0G);
    int nz = (cm->pred == EIR2_ICMP_NE);
    int cbz_kind = (obits == 64u) ? (nz ? A64_BR_CBNZ64 : A64_BR_CBZ64) : (nz ? A64_BR_CBNZ32 : A64_BR_CBZ32);
    a64_jit_emit_cbz_branch_pair(c, cbz_kind, ap, t, fl, blk);
    return 1;
}

int a64_jit_lower_br_cmp(A64Ctx* c, A64LowerCur* lc) {
    CmpOp cm = { 0 };
    uint8_t tb = eir2_jit_cur_u8(&lc->co);
    cm.oty = (Eir2Type)(tb & 0x0fu);
    int is_fcmp = (tb & EIR2_BRCMP_IS_FCMP) != 0;
    cm.pred = eir2_jit_cur_u8(&lc->co);
    cm.b_imm = (eir2_jit_cur_u8(&lc->co) & EIR2_CMP_B_IMM) != 0;
    cm.lhs = eir2_jit_cur_slot(&lc->cr);
    cm.rhs = cm.b_imm ? 0 : eir2_jit_cur_slot(&lc->cr);
    decode_cmp_rhs_imm(c, lc, cm.oty, is_fcmp, &cm);
    uint64_t t = eir2_jit_cur_uleb(&lc->ci);
    uint64_t fl = eir2_jit_cur_uleb(&lc->ci);
    if (a64_cur_overrun(lc)) {
        return a64_jit_fail(c, "EIR v2 br_cmp ran past stream end");
    }
    lc->is_term = 1;
    if (!lc->emit) {
        return 1;
    }
    if (!is_fcmp) {
        if (try_emit_br_icmp_cbz(c, &cm, (uint32_t)t, (uint32_t)fl, lc->blk)) {
            return 1;
        }
        A64ScalarSrc b = { cm.b_imm, cm.rhs, cm.iimm, 0 };
        int cc = emit_icmp_flags(c, cm.pred, eir2_type_bits(cm.oty), cm.lhs, &b);
        a64_jit_emit_branch_pair(c, cc, (uint32_t)t, (uint32_t)fl, lc->blk);
        return 1;
    }
    return emit_br_fcmp(c, &cm, (uint32_t)t, (uint32_t)fl, lc->blk);
}
