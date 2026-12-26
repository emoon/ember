// ember_eir2_jit_a64_vec.c — packed NEON vector arithmetic, shifts, select,
// and float/int conversion lowering for the EIR v2 AArch64 JIT backend.
// /

#include "ember_eir2_jit_a64_internal.h"

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int a64_jit_vec_src_reg(A64Ctx* c, const A64VecSrc* s, int scratch) {
    if (s->is_imm) {
        return a64_jit_vec_const_reg(c, s->vimm, scratch);
    }
    return a64_jit_vec_operand(c, s->slot, scratch);
}

typedef struct {
    Eir2Op op;
    Eir2Type rty;
    Eir2Type aux;
    unsigned dst;
    unsigned lanes;
    unsigned ebits;
    int half;
    int Q;
    int dbl;
    int dx;
    uint8_t val_flags;
} VecArgs;

typedef int (*VecFn)(A64Ctx* c, const VecArgs* a, const A64VecSrc* src);

/* ---- FP binop, FNEG, int add/sub/mul/shift, bitwise, select -------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vec_fp_minmax(A64Ctx* c, const VecArgs* a, int ar, int br) {
    int m = (a->dx != ar && a->dx != br) ? a->dx : A64_S3X;
    if (a->op == EIR2_OP_FMIN) {
        a64_vfcmgt(&c->a, a->Q, a->dbl, m, br, ar); /* a < b */
    } else {
        a64_vfcmgt(&c->a, a->Q, a->dbl, m, ar, br); /* a > b */
    }
    a64_jit_emit_blend(c, a->Q, a->dx, m, ar, br);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vec_fp_arith(A64Ctx* c, const VecArgs* a, int ar, int br) {
    if (a->op == EIR2_OP_FADD) {
        a64_vfadd(&c->a, a->Q, a->dbl, a->dx, ar, br);
    } else if (a->op == EIR2_OP_FSUB) {
        a64_vfsub(&c->a, a->Q, a->dbl, a->dx, ar, br);
    } else if (a->op == EIR2_OP_FMUL) {
        a64_vfmul(&c->a, a->Q, a->dbl, a->dx, ar, br);
    } else {
        a64_vfdiv(&c->a, a->Q, a->dbl, a->dx, ar, br);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vec_int_addsub_op(A64Ctx* c, const VecArgs* a, int ar, int br) {
    int size = a->dbl ? 3 : 2;
    if (a->op == EIR2_OP_ADD) {
        a64_vadd(&c->a, 1, size, a->dx, ar, br);
    } else {
        a64_vsub(&c->a, 1, size, a->dx, ar, br);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vec_bitwise_op(A64Ctx* c, const VecArgs* a, int ar, int br) {
    if (a->op == EIR2_OP_AND) {
        a64_vand(&c->a, a->Q, a->dx, ar, br);
    } else if (a->op == EIR2_OP_OR) {
        a64_vorr(&c->a, a->Q, a->dx, ar, br);
    } else {
        a64_veor(&c->a, a->Q, a->dx, ar, br);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int vv_binop(A64Ctx* c, const VecArgs* a, const A64VecSrc* src) {
    int ar = a64_jit_vec_src_reg(c, &src[0], A64_S0X);
    int br = a64_jit_vec_src_reg(c, &src[1], A64_S1X);
    if (a->op == EIR2_OP_ADD || a->op == EIR2_OP_SUB) {
        emit_vec_int_addsub_op(c, a, ar, br);
    } else if (a->op == EIR2_OP_AND || a->op == EIR2_OP_OR || a->op == EIR2_OP_XOR) {
        emit_vec_bitwise_op(c, a, ar, br);
    } else if (a->op == EIR2_OP_FMIN || a->op == EIR2_OP_FMAX) {
        emit_vec_fp_minmax(c, a, ar, br);
    } else {
        emit_vec_fp_arith(c, a, ar, br);
    }
    a64_jit_vec_result_store(c, a->dst, a->dx);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int vv_fneg(A64Ctx* c, const VecArgs* a, const A64VecSrc* src) {
    int ar = a64_jit_vec_src_reg(c, &src[0], A64_S0X);
    a64_vfneg(&c->a, a->Q, a->dbl, a->dx, ar);
    a64_jit_vec_result_store(c, a->dst, a->dx);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vec_mul64_lanes(A64Ctx* c, int outx, int ar, int br) {
    for (unsigned l = 0; l < 2u; l++) {
        a64_umov(&c->a, 64u, A64_S0G, ar, l);
        a64_umov(&c->a, 64u, A64_S1G, br, l);
        a64_madd(&c->a, 1, A64_S0G, A64_S0G, A64_S1G, A64_ZR, 0);
        a64_ins_gpr(&c->a, 64u, outx, l, A64_S0G);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int vv_int_mul(A64Ctx* c, const VecArgs* a, const A64VecSrc* src) {
    int ar = a64_jit_vec_src_reg(c, &src[0], A64_S0X);
    int br = a64_jit_vec_src_reg(c, &src[1], A64_S1X);
    if (!a->dbl) {
        a64_vmul_4s(&c->a, a->dx, ar, br);
        a64_jit_vec_result_store(c, a->dst, a->dx);
        return 0;
    }
    int outx = (a->dx != ar && a->dx != br) ? a->dx : A64_S2X;
    emit_vec_mul64_lanes(c, outx, ar, br);
    a64_jit_vec_result_store(c, a->dst, outx);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vec_shift_lane(A64Ctx* c, const VecArgs* a, int ar, int br, int outx, unsigned l) {
    int sf = a->dbl ? 1 : 0;
    int op2 = (a->op == EIR2_OP_SHL) ? 0 : (a->op == EIR2_OP_LSHR) ? 1 : 2;
    a64_umov(&c->a, a->ebits, A64_S0G, ar, l);
    a64_umov(&c->a, a->ebits, A64_S1G, br, l);
    a64_shiftv(&c->a, sf, A64_S2G, A64_S0G, A64_S1G, op2);
    if (a->op == EIR2_OP_ASHR) {
        if (!a->dbl) {
            a64_sbfx_w(&c->a, A64_S0G, A64_S0G, 32u);
        }
        a64_asr_imm(&c->a, A64_S0G, A64_S0G, 63u);
    } else {
        a64_mov_ri(&c->a, A64_S0G, 0);
    }
    a64_jit_emit_cmp_imm(c, sf, A64_S1G, a->ebits, A64_S3G);
    a64_csel(&c->a, sf, A64_S0G, A64_S2G, A64_S0G, A64_CC_LO, 0);
    a64_ins_gpr(&c->a, a->ebits, outx, l, A64_S0G);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int try_vv_int_splat_shift(A64Ctx* c, const VecArgs* a, const A64VecSrc* src) {
    uint64_t k = 0;
    if (!src[1].is_imm || !eir2_jit_vec_imm_splat_u64(src[1].vimm, a->ebits, &k)) {
        return 0;
    }
    if (k >= a->ebits && a->op != EIR2_OP_ASHR) {
        a64_vzero(&c->a, a->dx);
        a64_jit_vec_result_store(c, a->dst, a->dx);
        return 1;
    }
    int ar = a64_jit_vec_src_reg(c, &src[0], A64_S0X);
    if (k == 0) {
        a64_vmov(&c->a, a->Q, a->dx, ar);
    } else if (a->op == EIR2_OP_SHL) {
        a64_vshl_imm(&c->a, a->ebits, a->dx, ar, (unsigned)k);
    } else if (a->op == EIR2_OP_LSHR) {
        a64_vushr_imm(&c->a, a->ebits, a->dx, ar, (unsigned)k);
    } else {
        unsigned sh = (k >= a->ebits) ? (a->ebits - 1u) : (unsigned)k;
        a64_vsshr_imm(&c->a, a->ebits, a->dx, ar, sh);
    }
    a64_jit_vec_result_store(c, a->dst, a->dx);
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int vv_int_shift(A64Ctx* c, const VecArgs* a, const A64VecSrc* src) {
    if (try_vv_int_splat_shift(c, a, src)) {
        return 0;
    }
    int ar = a64_jit_vec_src_reg(c, &src[0], A64_S0X);
    int br = a64_jit_vec_src_reg(c, &src[1], A64_S1X);
    int outx = (a->dx != ar && a->dx != br) ? a->dx : A64_S2X;
    for (unsigned l = 0; l < a->lanes; l++) {
        emit_vec_shift_lane(c, a, ar, br, outx, l);
    }
    a64_jit_vec_result_store(c, a->dst, outx);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int vv_select(A64Ctx* c, const VecArgs* a, const A64VecSrc* src) {
    int ar = a64_jit_vec_src_reg(c, &src[1], A64_S0X);
    int br = a64_jit_vec_src_reg(c, &src[2], A64_S1X);
    int mr = a64_jit_vec_src_reg(c, &src[0], A64_S3X);
    if (a->half) {
        a64_vperm(&c->a, 1, 2, A64_PERM_UZP1, A64_S3X, mr, mr);
        mr = A64_S3X;
    }
    a64_jit_emit_blend(c, a->Q, a->dx, mr, ar, br);
    a64_jit_vec_result_store(c, a->dst, a->dx);
    return 0;
}

/* ---- Vector conversions -------------------------------------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int vv_fpext(A64Ctx* c, const VecArgs* a, const A64VecSrc* src) {
    if (a->aux != EIR2_T_V2F32 || a->rty != EIR2_T_V2F64) {
        return a64_jit_fail(c, "EIR v2 packed fpext unexpected types");
    }
    int ar = a64_jit_vec_src_reg(c, &src[0], A64_S0X);
    a64_vfcvtl_2d(&c->a, a->dx, ar);
    a64_jit_vec_result_store(c, a->dst, a->dx);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int vv_fptrunc(A64Ctx* c, const VecArgs* a, const A64VecSrc* src) {
    if (a->aux != EIR2_T_V2F64 || a->rty != EIR2_T_V2F32) {
        return a64_jit_fail(c, "EIR v2 packed fptrunc unexpected types");
    }
    int ar = a64_jit_vec_src_reg(c, &src[0], A64_S0X);
    a64_vfcvtn_2s(&c->a, a->dx, ar);
    a64_jit_vec_result_store(c, a->dst, a->dx);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vec_itofp_cross(A64Ctx* c, const VecArgs* a, unsigned src_ebits, int is_u, int ar) {
    int outx = (a->dx != ar) ? a->dx : A64_S2X;
    a64_vzero(&c->a, outx);
    int ftype = a->dbl ? A64_FP_D : A64_FP_S;
    int sf = (src_ebits == 64u) ? 1 : 0;
    for (unsigned l = 0; l < a->lanes; l++) {
        a64_umov(&c->a, src_ebits, A64_S0G, ar, l);
        a64_fpint(&c->a, sf, ftype, 0, is_u ? 3 : 2, A64_S1X, A64_S0G);
        a64_ins_elt(&c->a, a->ebits, outx, l, A64_S1X, 0);
    }
    if (a->half) {
        a64_vmov(&c->a, 0, outx, outx);
    }
    a64_jit_vec_result_store(c, a->dst, outx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int vv_itofp(A64Ctx* c, const VecArgs* a, const A64VecSrc* src) {
    int is_u = (a->op == EIR2_OP_UITOFP);
    unsigned src_ebits = eir2_type_bits(eir2_vec_elem(a->aux));
    int ar = a64_jit_vec_src_reg(c, &src[0], A64_S0X);
    if (src_ebits == a->ebits && !a->half) {
        if (is_u) {
            a64_vucvtf(&c->a, 1, a->dbl, a->dx, ar);
        } else {
            a64_vscvtf(&c->a, 1, a->dbl, a->dx, ar);
        }
        a64_jit_vec_result_store(c, a->dst, a->dx);
        return 0;
    }
    emit_vec_itofp_cross(c, a, src_ebits, is_u, ar);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void compute_vec_fptoi_bounds(int dbl, int is_unsigned, Eir2JitV128* vlo, Eir2JitV128* vhi) {
    if (dbl) {
        double dlo = is_unsigned ? 0.0 : -9223372036854775808.0;
        double dhi = is_unsigned ? 18446744073709551616.0 : 9223372036854775808.0;
        memcpy(&vlo->lo, &dlo, 8);
        vlo->hi = vlo->lo;
        memcpy(&vhi->lo, &dhi, 8);
        vhi->hi = vhi->lo;
        return;
    }
    float flo = is_unsigned ? 0.0f : -2147483648.0f;
    float fhi = is_unsigned ? 4294967296.0f : 2147483648.0f;
    uint32_t u32 = 0;
    memcpy(&u32, &flo, 4);
    vlo->lo = vlo->hi = ((uint64_t)u32 << 32) | u32;
    memcpy(&u32, &fhi, 4);
    vhi->lo = vhi->hi = ((uint64_t)u32 << 32) | u32;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vec_fptoi_select_result(A64Ctx* c, int dbl, int ar, int is_unsigned) {
    if (is_unsigned) {
        a64_vfcvtzu(&c->a, 1, dbl, A64_S1X, ar);
        a64_vand(&c->a, 1, A64_S2X, A64_S1X, A64_S2X);
        return;
    }
    Eir2JitV128 vind;
    vind.lo = vind.hi = dbl ? UINT64_C(0x8000000000000000) : UINT64_C(0x8000000080000000);
    a64_vfcvtzs(&c->a, 1, dbl, A64_S1X, ar);
    a64_jit_set_vec_const(c, A64_S3X, vind);
    a64_vbsl(&c->a, 1, A64_S2X, A64_S1X, A64_S3X);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vec_fptoi_same_width(A64Ctx* c, const VecArgs* a, int ar, int is_unsigned) {
    if (a->val_flags & EIR2_VAL_FLAG_IN_RANGE) {
        if (is_unsigned) {
            a64_vfcvtzu(&c->a, 1, a->dbl, a->dx, ar);
        } else {
            a64_vfcvtzs(&c->a, 1, a->dbl, a->dx, ar);
        }
        a64_jit_vec_result_store(c, a->dst, a->dx);
        return;
    }
    Eir2JitV128 vlo = { 0, 0 }, vhi = { 0, 0 };
    compute_vec_fptoi_bounds(a->dbl, is_unsigned, &vlo, &vhi);
    if (is_unsigned) {
        a64_vzero(&c->a, A64_S1X);
    } else {
        a64_jit_set_vec_const(c, A64_S1X, vlo);
    }
    a64_vfcmge(&c->a, 1, a->dbl, A64_S2X, ar, A64_S1X);
    a64_jit_set_vec_const(c, A64_S1X, vhi);
    a64_vfcmgt(&c->a, 1, a->dbl, A64_S3X, A64_S1X, ar);
    a64_vand(&c->a, 1, A64_S2X, A64_S2X, A64_S3X);
    emit_vec_fptoi_select_result(c, a->dbl, ar, is_unsigned);
    a64_jit_store_vec_slot(c, a->dst, A64_S2X);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vec_fptoi_cross(A64Ctx* c, const VecArgs* a, unsigned src_ebits, int ar, int is_unsigned) {
    int outx = (a->dx != ar) ? a->dx : A64_S2X;
    for (unsigned l = 0; l < a->lanes; l++) {
        a64_dup_scalar(&c->a, src_ebits, A64_S3X, ar, l);
        a64_jit_emit_fptoi_scalar(c, A64_S0G, A64_S3X, src_ebits == 32u, a->ebits, is_unsigned);
        a64_ins_gpr(&c->a, a->ebits, outx, l, A64_S0G);
    }
    a64_jit_vec_result_store(c, a->dst, outx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int vv_fptoi(A64Ctx* c, const VecArgs* a, const A64VecSrc* src) {
    int is_unsigned = (a->op == EIR2_OP_FPTOUI);
    unsigned src_ebits = eir2_type_bits(eir2_vec_elem(a->aux));
    int ar = a64_jit_vec_src_reg(c, &src[0], A64_S0X);
    if (a->aux == EIR2_T_V2F32 && a->rty == EIR2_T_V2I64) {
        a64_vfcvtl_2d(&c->a, A64_S0X, ar);
        ar = A64_S0X;
        src_ebits = 64u;
    }
    if (src_ebits == a->ebits) {
        emit_vec_fptoi_same_width(c, a, ar, is_unsigned);
    } else {
        emit_vec_fptoi_cross(c, a, src_ebits, ar, is_unsigned);
    }
    return 0;
}

static int vv_unary_fp(A64Ctx* c, const VecArgs* a, const A64VecSrc* src) {
    a64_jit_emit_unary_fp_vec(c, a->op, a->rty, a->dst, src);
    return 0;
}

static int vv_fma(A64Ctx* c, const VecArgs* a, const A64VecSrc* src) {
    a64_jit_emit_fma_vec(c, a->rty, a->dst, src);
    return 0;
}

static int vv_copysign(A64Ctx* c, const VecArgs* a, const A64VecSrc* src) {
    a64_jit_emit_copysign_vec(c, a->rty, a->dst, src);
    return 0;
}

static const VecFn s_vec_fn[EIR2_OP_COUNT] = {
    [EIR2_OP_FADD] = vv_binop,     [EIR2_OP_FSUB] = vv_binop,         [EIR2_OP_FMUL] = vv_binop,
    [EIR2_OP_FDIV] = vv_binop,     [EIR2_OP_FMIN] = vv_binop,         [EIR2_OP_FMAX] = vv_binop,
    [EIR2_OP_FNEG] = vv_fneg,      [EIR2_OP_SQRT] = vv_unary_fp,      [EIR2_OP_FABS] = vv_unary_fp,
    [EIR2_OP_FLOOR] = vv_unary_fp, [EIR2_OP_CEIL] = vv_unary_fp,      [EIR2_OP_FTRUNC] = vv_unary_fp,
    [EIR2_OP_RINT] = vv_unary_fp,  [EIR2_OP_NEARBYINT] = vv_unary_fp, [EIR2_OP_ROUND] = vv_unary_fp,
    [EIR2_OP_FMA] = vv_fma,        [EIR2_OP_COPYSIGN] = vv_copysign,  [EIR2_OP_ADD] = vv_binop,
    [EIR2_OP_SUB] = vv_binop,      [EIR2_OP_MUL] = vv_int_mul,        [EIR2_OP_SHL] = vv_int_shift,
    [EIR2_OP_LSHR] = vv_int_shift, [EIR2_OP_ASHR] = vv_int_shift,     [EIR2_OP_AND] = vv_binop,
    [EIR2_OP_OR] = vv_binop,       [EIR2_OP_XOR] = vv_binop,          [EIR2_OP_SELECT] = vv_select,
    [EIR2_OP_FPEXT] = vv_fpext,    [EIR2_OP_FPTRUNC] = vv_fptrunc,    [EIR2_OP_SITOFP] = vv_itofp,
    [EIR2_OP_UITOFP] = vv_itofp,   [EIR2_OP_FPTOSI] = vv_fptoi,       [EIR2_OP_FPTOUI] = vv_fptoi,
};

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int a64_jit_lower_vec_val(A64Ctx* c, Eir2Op op, Eir2Type rty, Eir2Type aux, unsigned dst, uint8_t val_flags,
                          const A64VecSrc* src) {
    VecFn fn = ((unsigned)op < EIR2_OP_COUNT) ? s_vec_fn[op] : NULL;
    if (!fn) {
        return a64_jit_fail(c, "unhandled EIR v2 vector op in a64 backend");
    }
    unsigned ebits = eir2_type_bits(eir2_vec_elem(rty));
    int half = (rty == EIR2_T_V2F32);
    VecArgs a = {
        op,        rty,  aux,          dst,          eir2_vec_lanes(rty),
        ebits,     half, half ? 0 : 1, ebits == 64u, a64_jit_vec_result_reg(c, dst, A64_S2X),
        val_flags,
    };
    return fn(c, &a, src);
}
