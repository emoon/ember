// ember_eir2_jit_a64_cast.c — exact scalar FP->INT conversions, BITCAST,
// integer casts (SEXT/ZEXT/TRUNC/PTRTOINT/INTTOPTR) and FP casts
// for the EIR v2 AArch64 JIT backend.
// /

#include "ember_eir2_jit_a64_internal.h"

/* ---- Exact scalar FP -> INT conversions (matching ember_eir2_interp.c) --- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_fptoi_select_oob(A64Ctx* c, int dst_g, int wide, int is_unsigned) {
    if (is_unsigned) {
        a64_csel(&c->a, 1, dst_g, dst_g, A64_ZR, A64_CC_MI, 0);
        return;
    }
    a64_mov_ri(&c->a, A64_S2G, wide ? UINT64_C(0x8000000000000000) : UINT64_C(0x80000000));
    a64_csel(&c->a, 1, dst_g, dst_g, A64_S2G, A64_CC_MI, 0);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_emit_fptoi_scalar(A64Ctx* c, int dst_g, int src_x, int is32, unsigned wbits, int is_unsigned) {
    int dx = src_x;
    if (is32) {
        a64_fp1(&c->a, A64_FP_S, A64_FP1_FCVT_D, A64_S3X, src_x);
        dx = A64_S3X;
    }
    int wide = (wbits > 32u);
    double dhi
        = is_unsigned ? (wide ? 18446744073709551616.0 : 4294967296.0) : (wide ? 9223372036854775808.0 : 2147483648.0);
    uint64_t bhi = 0;
    memcpy(&bhi, &dhi, 8);

    /* AArch64 FCVTZS/FCVTZU already saturate below-range inputs (-Inf, < -2^(w-1)
     * or < 0) to the exact EIR/x86 OOB sentinel (INT_MIN / 0). Only inputs >= +hi
     * or NaN differ, which is !(dx < +hi), i.e. A64_CC_MI selects the FCVTZ result. */
    a64_jit_set_fp_const(c, A64_S1X, bhi, 0);
    a64_fcmp_rr(&c->a, A64_FP_D, dx, A64_S1X);
    a64_fpint(&c->a, wide, A64_FP_D, 3, is_unsigned, dst_g, dx);
    emit_fptoi_select_oob(c, dst_g, wide, is_unsigned);
    if (wbits < 32u) {
        a64_jit_mask_reg(c, dst_g, wbits);
    }
}

/* ---- BITCAST lowering ---------------------------------------------------- */

typedef struct {
    Eir2Type rty;
    Eir2Type aux;
    unsigned dst;
    int is_imm;
    unsigned s_slot;
    uint64_t ilo;
    Eir2JitV128 iv;
} BitcastOp;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_bitcast_vec_to_vec(A64Ctx* c, const BitcastOp* bc, int dx, unsigned rbits) {
    if (bc->is_imm) {
        if (eir2_type_is_vec(bc->rty)) {
            a64_jit_set_vec_const(c, dx, (Eir2JitV128) { bc->iv.lo, rbits == 128u ? bc->iv.hi : 0 });
        } else {
            a64_jit_set_fp_const(c, dx, bc->iv.lo, rbits == 32u);
        }
        return;
    }
    int sx = a64_jit_vec_operand(c, bc->s_slot, A64_S0X);
    if (rbits == 32u) {
        a64_fp1(&c->a, A64_FP_S, A64_FP1_FMOV, dx, sx);
    } else {
        a64_vmov(&c->a, rbits == 64u ? 0 : 1, dx, sx);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_bitcast_int_to_vec(A64Ctx* c, const BitcastOp* bc, int dx, unsigned rbits) {
    if (bc->is_imm) {
        a64_jit_set_fp_const(c, dx, bc->ilo, rbits == 32u);
        return;
    }
    int sp = a64_jit_int_operand(c, bc->s_slot, A64_S0G);
    if (rbits == 32u) {
        a64_fmov_w_to_s(&c->a, dx, sp);
    } else {
        a64_fmov_x_to_d(&c->a, dx, sp);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_bitcast_to_vec(A64Ctx* c, const BitcastOp* bc, int avec) {
    unsigned rbits = eir2_type_bits(bc->rty);
    int dx = a64_jit_vec_result_reg(c, bc->dst, A64_S0X);
    if (avec) {
        emit_bitcast_vec_to_vec(c, bc, dx, rbits);
    } else {
        emit_bitcast_int_to_vec(c, bc, dx, rbits);
    }
    a64_jit_vec_result_store(c, bc->dst, dx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_bitcast_vec_to_int(A64Ctx* c, const BitcastOp* bc, int r, unsigned rbits) {
    if (bc->is_imm) {
        a64_jit_set_int_const(c, r, bc->iv.lo & eir2_jit_width_mask(rbits));
    } else {
        int sx = a64_jit_vec_operand(c, bc->s_slot, A64_S0X);
        if (rbits == 32u) {
            a64_fmov_s_to_w(&c->a, r, sx);
        } else {
            a64_fmov_d_to_x(&c->a, r, sx);
        }
    }
    if (rbits < 32u) {
        a64_jit_mask_reg(c, r, rbits);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_bitcast_to_int(A64Ctx* c, const BitcastOp* bc, int avec) {
    unsigned rbits = eir2_type_bits(bc->rty);
    int r = a64_jit_int_result_reg(c, bc->dst);
    if (avec) {
        emit_bitcast_vec_to_int(c, bc, r, rbits);
    } else if (bc->is_imm) {
        a64_jit_set_int_const(c, r, bc->ilo & eir2_jit_width_mask(rbits));
    } else if (rbits == 32u) {
        a64_jit_load_int_slot32(c, r, bc->s_slot);
    } else {
        a64_jit_load_int_slot(c, r, bc->s_slot);
        a64_jit_mask_reg(c, r, rbits);
    }
    a64_jit_int_result_store(c, bc->dst, r);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int a64_jit_lower_bitcast(A64Ctx* c, A64LowerCur* lc, Eir2Type rty, Eir2Type aux, uint8_t immmask, unsigned dst) {
    BitcastOp bc = { 0 };
    bc.rty = rty;
    bc.aux = aux;
    bc.dst = dst;
    bc.is_imm = (immmask & 1u) != 0;
    bc.s_slot = bc.is_imm ? 0 : eir2_jit_cur_slot(&lc->cr);
    int avec = (eir2_type_class(aux) == EIR2_RC_VEC);
    if (bc.is_imm) {
        if (avec) {
            bc.iv = a64_jit_read_imm_vec_or_fp(c, &lc->ci, aux);
        } else {
            bc.ilo = (uint64_t)eir2_jit_cur_sleb(&lc->ci) & eir2_jit_width_mask(eir2_type_bits(aux));
        }
    }
    if (a64_cur_overrun(lc)) {
        return a64_jit_fail(c, "EIR v2 bitcast ran past stream end");
    }
    if (!lc->emit) {
        return 0;
    }
    if (eir2_type_class(rty) == EIR2_RC_VEC) {
        emit_bitcast_to_vec(c, &bc, avec);
    } else {
        emit_bitcast_to_int(c, &bc, avec);
    }
    return 0;
}

/* ---- Scalar int/fp casts ------------------------------------------------- */

typedef struct {
    Eir2Op op;
    Eir2Type rty;
    Eir2Type aux;
    unsigned dst;
    uint8_t val_flags;
} CastArgs;

typedef int (*CastFn)(A64Ctx* c, const CastArgs* a, const A64ScalarSrc* src);

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_zext_slot(A64Ctx* c, int r, unsigned slot, unsigned bits) {
    if (bits == 32u) {
        a64_jit_load_int_slot32(c, r, slot);
        return;
    }
    int sp = a64_jit_int_operand(c, slot, r);
    if (a64_gpr_is_zext(&c->a, sp, bits)) {
        a64_mov_rr(&c->a, 1, r, sp);
    } else {
        a64_ubfx_w(&c->a, r, sp, bits);
    }
}

static int cast_sext_zext(A64Ctx* c, const CastArgs* a, const A64ScalarSrc* src) {
    int r = a64_jit_int_result_reg(c, a->dst);
    unsigned abits = eir2_type_bits(a->aux);
    int sgn = (a->op == EIR2_OP_SEXT);
    if (src[0].is_imm) {
        a64_jit_load_int_src_ext(c, r, &src[0], abits, sgn);
    } else if (sgn) {
        int sp = a64_jit_int_operand(c, src[0].slot, r);
        a64_sbfx_w(&c->a, r, sp, abits);
    } else {
        emit_zext_slot(c, r, src[0].slot, abits);
    }
    if (sgn) {
        a64_jit_mask_reg(c, r, eir2_type_bits(a->rty));
    }
    a64_jit_int_result_store(c, a->dst, r);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int cast_trunc_ptr(A64Ctx* c, const CastArgs* a, const A64ScalarSrc* src) {
    unsigned wbits = eir2_type_bits(a->rty);
    unsigned abits = eir2_type_bits(a->aux);
    unsigned mask_bits = (a->op == EIR2_OP_TRUNC) ? wbits : (abits < wbits ? abits : wbits);
    int r = a64_jit_int_result_reg(c, a->dst);
    if (src[0].is_imm) {
        a64_jit_set_int_const(c, r, src[0].ival & eir2_jit_width_mask(mask_bits));
    } else {
        emit_zext_slot(c, r, src[0].slot, mask_bits);
    }
    a64_jit_int_result_store(c, a->dst, r);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int cast_fp_ext_trunc(A64Ctx* c, const CastArgs* a, const A64ScalarSrc* src) {
    int is_ext = (a->op == EIR2_OP_FPEXT);
    int dx = a64_jit_vec_result_reg(c, a->dst, A64_S0X);
    int sx = a64_jit_scalar_fp_reg(c, &src[0], is_ext, A64_S0X);
    a64_fp1(&c->a, is_ext ? A64_FP_S : A64_FP_D, is_ext ? A64_FP1_FCVT_D : A64_FP1_FCVT_S, dx, sx);
    a64_jit_vec_result_store(c, a->dst, dx);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int load_itofp_src(A64Ctx* c, const A64ScalarSrc* src, unsigned abits, int is_unsigned, int* out_sf) {
    if (!src->is_imm && (abits == 64u || abits == 32u)) {
        *out_sf = (abits == 64u) ? 1 : 0;
        return a64_jit_int_operand(c, src->slot, A64_S0G);
    }
    if (!src->is_imm && is_unsigned && abits < 32u) {
        int p = a64_jit_int_operand(c, src->slot, A64_S0G);
        if (!a64_gpr_is_zext(&c->a, p, abits)) {
            a64_ubfx_w(&c->a, A64_S0G, p, abits);
            p = A64_S0G;
        }
        *out_sf = 0;
        return p;
    }
    *out_sf = 1;
    a64_jit_load_int_src_ext(c, A64_S0G, src, abits, !is_unsigned);
    return A64_S0G;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int cast_itofp(A64Ctx* c, const CastArgs* a, const A64ScalarSrc* src) {
    int is_unsigned = (a->op == EIR2_OP_UITOFP);
    int ftype = (a->rty == EIR2_T_F32) ? A64_FP_S : A64_FP_D;
    int dx = a64_jit_vec_result_reg(c, a->dst, A64_S0X);
    int sf = 1;
    int sx = load_itofp_src(c, &src[0], eir2_type_bits(a->aux), is_unsigned, &sf);
    a64_fpint(&c->a, sf, ftype, 0, is_unsigned ? 3 : 2, dx, sx);
    a64_jit_vec_result_store(c, a->dst, dx);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int cast_fptoi(A64Ctx* c, const CastArgs* a, const A64ScalarSrc* src) {
    int is32 = (a->aux == EIR2_T_F32);
    int sx = a64_jit_scalar_fp_reg(c, &src[0], is32, A64_S0X);
    int r = a64_jit_int_result_reg(c, a->dst);
    unsigned wbits = eir2_type_bits(a->rty);
    int is_unsigned = (a->op == EIR2_OP_FPTOUI);
    if (a->val_flags & EIR2_VAL_FLAG_IN_RANGE) {
        a64_fpint(&c->a, wbits > 32u ? 1 : 0, is32 ? A64_FP_S : A64_FP_D, 3, is_unsigned, r, sx);
        if (wbits < 32u) {
            a64_jit_mask_reg(c, r, wbits);
        }
    } else {
        a64_jit_emit_fptoi_scalar(c, r, sx, is32, wbits, is_unsigned);
    }
    a64_jit_int_result_store(c, a->dst, r);
    return 0;
}

static const CastFn s_cast_fn[EIR2_OP_COUNT] = {
    [EIR2_OP_SEXT] = cast_sext_zext,       [EIR2_OP_ZEXT] = cast_sext_zext,     [EIR2_OP_TRUNC] = cast_trunc_ptr,
    [EIR2_OP_PTRTOINT] = cast_trunc_ptr,   [EIR2_OP_INTTOPTR] = cast_trunc_ptr, [EIR2_OP_FPEXT] = cast_fp_ext_trunc,
    [EIR2_OP_FPTRUNC] = cast_fp_ext_trunc, [EIR2_OP_SITOFP] = cast_itofp,       [EIR2_OP_UITOFP] = cast_itofp,
    [EIR2_OP_FPTOSI] = cast_fptoi,         [EIR2_OP_FPTOUI] = cast_fptoi,
};

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int a64_jit_lower_scalar_cast(A64Ctx* c, Eir2Op op, Eir2Type rty, Eir2Type aux, unsigned dst, uint8_t val_flags,
                              const A64ScalarSrc* src) {
    CastFn fn = ((unsigned)op < EIR2_OP_COUNT) ? s_cast_fn[op] : NULL;
    if (!fn) {
        return a64_jit_fail(c, "unhandled EIR v2 scalar op in a64 backend");
    }
    CastArgs a = { op, rty, aux, dst, val_flags };
    return fn(c, &a, src);
}
