// ember_eir2_jit_a64_math.c — CALL_MATH lowering (inline NEON/scalar rounding,
// sqrt, fabs, fmod-by-1.0, and out-of-line C math callouts) for the EIR v2
// AArch64 JIT backend.
// /

#include "ember_eir2_jit_a64_internal.h"

typedef struct {
    int8_t fp1_op;
    uint8_t vU;
    uint8_t vsize_hi;
    uint8_t vopc;
} RoundOpInfo;

typedef struct {
    uint8_t callee;
    Eir2Type rty;
    unsigned nsrc;
    uint64_t int_live_mask;
    uint64_t vec_live_mask;
    unsigned dst;
    int vec_call;
    const RoundOpInfo* rop;
    int is_fmod_one;
    uint32_t stub_target;
    struct {
        int is_imm;
        unsigned slot;
        Eir2JitV128 vbits;
    } arg[2];
} MathCall;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static const RoundOpInfo* round_op_for_callee(uint8_t callee) {
    static const RoundOpInfo k_round_ops[EIR2_MATH_COUNT] = {
        [EIR2_MATH_FLOOR] = { A64_FP1_FRINTM, A64_VFRINTM_U, A64_VFRINTM_SZHI, A64_VFRINTM_OPC },
        [EIR2_MATH_CEIL] = { A64_FP1_FRINTP, A64_VFRINTP_U, A64_VFRINTP_SZHI, A64_VFRINTP_OPC },
        [EIR2_MATH_TRUNC] = { A64_FP1_FRINTZ, A64_VFRINTZ_U, A64_VFRINTZ_SZHI, A64_VFRINTZ_OPC },
        [EIR2_MATH_ROUND] = { A64_FP1_FRINTA, A64_VFRINTA_U, A64_VFRINTA_SZHI, A64_VFRINTA_OPC },
        [EIR2_MATH_NEARBYINT] = { A64_FP1_FRINTI, A64_VFRINTI_U, A64_VFRINTI_SZHI, A64_VFRINTI_OPC },
        [EIR2_MATH_RINT] = { A64_FP1_FRINTI, A64_VFRINTI_U, A64_VFRINTI_SZHI, A64_VFRINTI_OPC },
    };
    if (callee >= EIR2_MATH_COUNT || k_round_ops[callee].fp1_op == 0) {
        return NULL;
    }
    return &k_round_ops[callee];
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_math_arg(A64Ctx* c, A64LowerCur* lc, MathCall* mc, unsigned k, int is_imm) {
    if (is_imm) {
        Eir2JitV128 v = a64_jit_read_imm_vec_or_fp(c, &lc->ci, mc->rty);
        if (k < 2u) {
            mc->arg[k].is_imm = 1;
            mc->arg[k].vbits = v;
        }
        return;
    }
    unsigned s = eir2_jit_cur_slot(&lc->cr);
    if (k < 2u) {
        mc->arg[k].slot = s;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int math_is_fmod_one(const MathCall* mc) {
    if (mc->vec_call || mc->callee != EIR2_MATH_FMOD || mc->rty != EIR2_T_F64) {
        return 0;
    }
    return mc->nsrc == 2u && mc->arg[1].is_imm && eir2_jit_is_f64_pm_one(mc->arg[1].vbits.lo);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint32_t select_math_stub_target(const MathCall* mc) {
    if (mc->vec_call || mc->rty != EIR2_T_F64 || mc->nsrc != 1u) {
        return 0u;
    }
    static const uint32_t k_targets[EIR2_MATH_COUNT] = {
        [EIR2_MATH_EXP2] = A64_STUB_TARGET(A64_STUB_EXP2),
        [EIR2_MATH_SIN] = A64_STUB_TARGET(A64_STUB_SIN),
        [EIR2_MATH_COS] = A64_STUB_TARGET(A64_STUB_COS),
    };
    return k_targets[mc->callee];
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_call_math(A64Ctx* c, A64LowerCur* lc, MathCall* mc) {
    memset(mc, 0, sizeof(*mc));
    mc->callee = eir2_jit_cur_u8(&lc->co);
    mc->rty = (Eir2Type)(eir2_jit_cur_u8(&lc->co) & 0x0fu);
    uint8_t nsrcf = eir2_jit_cur_u8(&lc->co);
    mc->nsrc = nsrcf & EIR2_VAL_NSRC_MASK;
    uint8_t immmask = (nsrcf & EIR2_VAL_HAS_IMM) ? eir2_jit_cur_u8(&lc->co) : 0;
    if (c->call_idx >= c->liveness.count) {
        return a64_jit_fail(c, "EIR v2 call_math liveness index out of range");
    }
    mc->int_live_mask = c->liveness.calls[c->call_idx].int_mask | c->cur_licm.hoist_int_mask;
    mc->vec_live_mask = c->liveness.calls[c->call_idx].vec_mask | c->cur_licm.hoist_vec_mask;
    c->call_idx++;
    mc->dst = eir2_jit_cur_slot(&lc->cr);
    mc->vec_call = eir2_type_is_vec(mc->rty);

    for (unsigned k = 0; k < mc->nsrc; k++) {
        decode_math_arg(c, lc, mc, k, (immmask >> k) & 1u);
    }
    if (a64_cur_overrun(lc)) {
        return a64_jit_fail(c, "EIR v2 call_math ran past stream end");
    }
    if (mc->callee >= EIR2_MATH_COUNT) {
        return a64_jit_fail(c, "unknown EIR v2 math callee");
    }
    mc->rop = round_op_for_callee(mc->callee);
    mc->is_fmod_one = math_is_fmod_one(mc);
    mc->stub_target = select_math_stub_target(mc);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int math_is_inlined(const MathCall* mc) {
    if (mc->is_fmod_one) {
        return 1;
    }
    if (mc->nsrc != 1u) {
        return 0;
    }
    return mc->callee == EIR2_MATH_SQRT || mc->callee == EIR2_MATH_FABS || mc->rop != NULL;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_math_inline_vec(A64Ctx* c, const MathCall* mc) {
    int Q = (mc->rty == EIR2_T_V2F32) ? 0 : 1;
    int dbl = (mc->rty == EIR2_T_V2F64);
    A64VecSrc vs = { mc->arg[0].is_imm, mc->arg[0].slot, mc->arg[0].vbits };
    int sx = a64_jit_vec_src_reg(c, &vs, A64_S0X);
    int dx = a64_jit_vec_result_reg(c, mc->dst, A64_S1X);
    if (mc->callee == EIR2_MATH_SQRT) {
        a64_vfsqrt(&c->a, Q, dbl, dx, sx);
    } else if (mc->callee == EIR2_MATH_FABS) {
        a64_vfabs(&c->a, Q, dbl, dx, sx);
    } else {
        a64_simd2(&c->a, Q, mc->rop->vU, mc->rop->vsize_hi | dbl, mc->rop->vopc, dx, sx);
    }
    a64_jit_vec_result_store(c, mc->dst, dx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_math_fmod_one(A64Ctx* c, int dx, int sx) {
    /* fmod(x, +-1.0) = copysign(x - trunc(x), x) (bit-exact incl. -0.0/Inf/NaN).
     * Keep sign-bit merge in NEON via BIT to avoid FP<->GPR fmov stalls. */
    int out = (dx != sx) ? dx : A64_S2X;
    a64_fp1(&c->a, A64_FP_D, A64_FP1_FRINTZ, out, sx);
    a64_fp2(&c->a, A64_FP_D, A64_FP2_FSUB, out, sx, out);
    a64_jit_pool_ldr(c, 1, A64_S3X, (Eir2JitV128) { UINT64_C(0x8000000000000000), 0 });
    a64_vbit(&c->a, 0, out, sx, A64_S3X);
    if (out != dx) {
        a64_vmov(&c->a, 0, dx, out);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_math_inline_scalar(A64Ctx* c, const MathCall* mc) {
    int is32 = (mc->rty == EIR2_T_F32);
    int ftype = is32 ? A64_FP_S : A64_FP_D;
    A64ScalarSrc ss = { mc->arg[0].is_imm, mc->arg[0].slot, 0, mc->arg[0].vbits.lo };
    int sx = a64_jit_scalar_fp_reg(c, &ss, is32, A64_S0X);
    int dx = a64_jit_vec_result_reg(c, mc->dst, A64_S1X);
    if (mc->is_fmod_one) {
        emit_math_fmod_one(c, dx, sx);
    } else if (mc->callee == EIR2_MATH_SQRT) {
        a64_fp1(&c->a, ftype, A64_FP1_FSQRT, dx, sx);
    } else if (mc->callee == EIR2_MATH_FABS) {
        a64_fp1(&c->a, ftype, A64_FP1_FABS, dx, sx);
    } else {
        a64_fp1(&c->a, ftype, mc->rop->fp1_op, dx, sx);
    }
    a64_jit_vec_result_store(c, mc->dst, dx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int load_math_stage_arg(A64Ctx* c, const MathCall* mc, unsigned k) {
    if (!mc->arg[k].is_imm) {
        return a64_jit_vec_operand(c, mc->arg[k].slot, A64_S0X);
    }
    return a64_jit_vec_const_reg(c, mc->arg[k].vbits, A64_S0X);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void stage_math_args_to_vtmp(A64Ctx* c, const MathCall* mc) {
    for (unsigned k = 0; k < mc->nsrc && k < 2u; k++) {
        int sx = load_math_stage_arg(c, mc, k);
        a64_jit_str_sp(&c->a, A64_LDST_Q, sx, c->vtmp_off + (int32_t)(k * 16u));
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_math_vec_lane_call(A64Ctx* c, const MathCall* mc, A64LdstKind ldk, void* fn, unsigned esz,
                                    unsigned lane) {
    for (unsigned k = 0; k < 2u; k++) {
        if (k < mc->nsrc) {
            int32_t off = c->vtmp_off + (int32_t)(k * 16u) + (int32_t)(lane * esz);
            a64_jit_ldr_sp(&c->a, ldk, (int)k, off);
        } else {
            a64_vzero(&c->a, (int)k);
        }
    }
    a64_mov_ri(&c->a, 0, mc->callee);
    a64_jit_emit_call_abs(c, fn);
    a64_jit_str_sp(&c->a, ldk, 0, c->vtmp_off + 32 + (int32_t)(lane * esz));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_math_callout_vec(A64Ctx* c, const MathCall* mc) {
    unsigned lanes = eir2_vec_lanes(mc->rty);
    unsigned ebits = eir2_type_bits(eir2_vec_elem(mc->rty));
    unsigned esz = ebits / 8u;
    A64LdstKind ldk = (ebits == 32u) ? A64_LDST_S : A64_LDST_D;
    void* fn = (ebits == 32u) ? (void*)eir2_jit_math_f32 : (void*)eir2_jit_math_f64;

    a64_vzero(&c->a, A64_S0X);
    a64_jit_str_sp(&c->a, A64_LDST_Q, A64_S0X, c->vtmp_off + 32);
    for (unsigned l = 0; l < lanes; l++) {
        emit_math_vec_lane_call(c, mc, ldk, fn, esz, l);
    }
    unsigned dloc = a64_vec_loc(c, mc->dst);
    uint32_t skip_v = (dloc < A64_NVEC_REG) ? (1u << dloc) : 0u;
    a64_jit_restore_live_mask(c, mc->int_live_mask, mc->vec_live_mask, 0, skip_v, 1);
    a64_jit_ldr_sp(&c->a, A64_LDST_Q, A64_S0X, c->vtmp_off + 32);
    a64_jit_store_vec_slot(c, mc->dst, A64_S0X);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void load_scalar_math_arg_direct(A64Ctx* c, const MathCall* mc, unsigned k, int into, int is32) {
    if (k >= mc->nsrc) {
        a64_vzero(&c->a, into);
    } else if (mc->arg[k].is_imm) {
        a64_jit_set_fp_const(c, into, mc->arg[k].vbits.lo, is32);
    } else {
        a64_jit_load_vec_slot(c, into, mc->arg[k].slot);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int scalar_math_arg1_is_v0(const A64Ctx* c, const MathCall* mc, int is32) {
    if (mc->nsrc < 2u) {
        return 0;
    }
    if (mc->arg[1].is_imm) {
        return a64_jit_hoist_fp_reg(c, mc->arg[1].vbits.lo, is32) == 0;
    }
    return a64_vec_slot_phys(c, mc->arg[1].slot) == 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void load_scalar_math_callout_args(A64Ctx* c, const MathCall* mc, int is32) {
    int save_v0 = scalar_math_arg1_is_v0(c, mc, is32);
    if (save_v0) {
        a64_vmov(&c->a, 1, A64_S0X, 0);
    }
    load_scalar_math_arg_direct(c, mc, 0, 0, is32);
    if (save_v0) {
        a64_vmov(&c->a, 1, 1, A64_S0X);
    } else {
        load_scalar_math_arg_direct(c, mc, 1, 1, is32);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_math_callout_scalar(A64Ctx* c, const MathCall* mc) {
    int is32 = (mc->rty == EIR2_T_F32);
    load_scalar_math_callout_args(c, mc, is32);
    a64_mov_ri(&c->a, 0, mc->callee);
    a64_jit_emit_call_abs(c, is32 ? (void*)eir2_jit_math_f32 : (void*)eir2_jit_math_f64);
    a64_fp1(&c->a, is32 ? A64_FP_S : A64_FP_D, A64_FP1_FMOV, A64_S0X, 0);
    unsigned dloc = a64_vec_loc(c, mc->dst);
    uint32_t skip_v = (dloc < A64_NVEC_REG) ? (1u << dloc) : 0u;
    a64_jit_restore_live_mask(c, mc->int_live_mask, mc->vec_live_mask, 0, skip_v, 1);
    a64_jit_store_vec_slot(c, mc->dst, A64_S0X);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void scan_call_math_frame(A64Ctx* c, const MathCall* mc, int inlined) {
    if (inlined) {
        return;
    }
    c->has_any_call = 1;
    c->fn_csave_int_mask |= (uint32_t)(mc->int_live_mask & A64_AAPCS_CALLER_INT_MASK);
    c->fn_csave_vec_mask |= (uint32_t)(mc->vec_live_mask & A64_ALL_HW_VEC_MASK)
                            & ~(A64_AAPCS_CALLEE_VEC_SCALAR_MASK & c->cur_scalar_vec_hw_mask);
    if (mc->vec_call) {
        c->need_vtmp = 1;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_math_inline_dispatch(A64Ctx* c, const MathCall* mc) {
    if (mc->vec_call) {
        emit_math_inline_vec(c, mc);
    } else {
        emit_math_inline_scalar(c, mc);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_math_callout_dispatch(A64Ctx* c, const MathCall* mc) {
    a64_jit_save_live_mask(c, mc->int_live_mask, mc->vec_live_mask, 1);
    if (mc->vec_call) {
        stage_math_args_to_vtmp(c, mc);
        emit_math_callout_vec(c, mc);
    } else {
        emit_math_callout_scalar(c, mc);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_exp2_horner_body(A64Ctx* c) {
    /* d30 = xf, v28 = {x2, x2}, v29 = {even, odd}, v31 = coeff scratch. */
    a64_fp2(&c->a, A64_FP_D, A64_FP2_FMUL, A64_S0X, A64_S2X, A64_S2X);
    a64_vdup_elt(&c->a, 1, 64u, A64_S0X, A64_S0X, 0u);
    Eir2JitV128 pair;
    eir2_jit_exp2_coeff_pair(0u, &pair);
    a64_jit_pool_ldr(c, 2, A64_S1X, pair);
    for (unsigned i = 1u; i < 7u; i++) {
        eir2_jit_exp2_coeff_pair(i, &pair);
        a64_vfmul(&c->a, 1, 1, A64_S1X, A64_S1X, A64_S0X);
        a64_jit_pool_ldr(c, 2, A64_S3X, pair);
        a64_vfadd(&c->a, 1, 1, A64_S1X, A64_S3X, A64_S1X);
    }
    a64_dup_scalar(&c->a, 64u, A64_S3X, A64_S1X, 1u);
    a64_fp2(&c->a, A64_FP_D, A64_FP2_FMUL, A64_S3X, A64_S3X, A64_S2X);
    a64_fp2(&c->a, A64_FP_D, A64_FP2_FADD, A64_S1X, A64_S1X, A64_S3X);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_emit_exp2_stub(A64Ctx* c) {
    /* Zero-clobber scalar exp2.f64 stub matching eir_inline_exp2: input/output
     * in A64_S0X (d28); touches only A64_S0X..S3X, A64_S0G (x16), A64_S3G (x15),
     * and NZCV (caller's bl writes x30/LR, so callers set has_any_call = 1);
     * preserves all 24 EIR2 INT and 28 EIR2 VEC hardware slots. */
    a64_jit_pool_ldr(c, 1, A64_S3X, (Eir2JitV128) { eir2_jit_f64_to_u64(-1023.0), 0 });
    a64_fcmp_rr(&c->a, A64_FP_D, A64_S0X, A64_S3X);
    size_t br_nan = a64_hole(&c->a);
    size_t br_lo = a64_hole(&c->a);
    a64_jit_pool_ldr(c, 1, A64_S3X, (Eir2JitV128) { eir2_jit_f64_to_u64(1024.0), 0 });
    a64_fcmp_rr(&c->a, A64_FP_D, A64_S0X, A64_S3X);
    size_t br_hi = a64_hole(&c->a);

    a64_fp1(&c->a, A64_FP_D, A64_FP1_FRINTM, A64_S1X, A64_S0X);
    a64_fp2(&c->a, A64_FP_D, A64_FP2_FSUB, A64_S2X, A64_S0X, A64_S1X);
    a64_fpint(&c->a, 1, A64_FP_D, 3, 0, A64_S0G, A64_S1X);
    a64_addsub_imm(&c->a, 1, 0, 0, A64_S0G, A64_S0G, 1023u, 0);
    a64_lsl_imm(&c->a, A64_S0G, A64_S0G, 52u);
    emit_exp2_horner_body(c);
    a64_fmov_x_to_d(&c->a, A64_S0X, A64_S0G);
    a64_fp2(&c->a, A64_FP_D, A64_FP2_FMUL, A64_S0X, A64_S1X, A64_S0X);
    a64_ret(&c->a);

    a64_patch_bcond(&c->a, br_lo, A64_CC_LE);
    a64_vzero(&c->a, A64_S0X);
    a64_ret(&c->a);

    a64_patch_bcond(&c->a, br_hi, A64_CC_GE);
    a64_jit_pool_ldr(c, 1, A64_S0X, (Eir2JitV128) { UINT64_C(0x7ff0000000000000), 0 });

    a64_patch_bcond(&c->a, br_nan, A64_CC_VS);
    a64_ret(&c->a);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static Eir2JitV128 a64_sin_sc_v128(unsigned id) {
    return (Eir2JitV128) { eir2_jit_sin_scalar_const(id), 0 };
}

static size_t emit_a64_sincos_cancel_check(A64Ctx* c, int* out_use_tls) {
#if defined(__aarch64__) || defined(_M_ARM64)
    int64_t tls_off = 0;
    *out_use_tls = eir2_jit_rt_tls_cancel_offset(&tls_off);
    if (*out_use_tls) {
        a64_mrs_tpidr_el0(&c->a, A64_S0G);
        a64_ldst_uimm(&c->a, 3, 0, 1, A64_S0G, A64_S0G, (uint32_t)(tls_off / 8));
        size_t br_null = a64_hole(&c->a);
        a64_ldst_uimm(&c->a, 2, 0, 1, A64_S0G, A64_S0G, 0);
        size_t br_cold = a64_hole(&c->a);
        a64_patch_cbz(&c->a, br_null, 1, 0, A64_S0G);
        return br_cold;
    }
#else
    /* Cross-compiled AArch64 (e.g. Unicorn test harness): check TPIDR_EL0 != 0
     * before dereferencing unless TLS override forces the armed-pointer fallback. */
    *out_use_tls = !eir2_jit_rt_tls_cancel_disabled();
    if (*out_use_tls) {
        a64_mrs_tpidr_el0(&c->a, A64_S0G);
        size_t br_tp0 = a64_hole(&c->a);
        a64_ldst_uimm(&c->a, 3, 0, 1, A64_S0G, A64_S0G, 0);
        size_t br_null = a64_hole(&c->a);
        a64_ldst_uimm(&c->a, 2, 0, 1, A64_S0G, A64_S0G, 0);
        size_t br_cold = a64_hole(&c->a);
        a64_patch_cbz(&c->a, br_tp0, 1, 0, A64_S0G);
        a64_patch_cbz(&c->a, br_null, 1, 0, A64_S0G);
        return br_cold;
    }
#endif
    a64_mov_ri(&c->a, A64_S0G, (uint64_t)(uintptr_t)eir2_jit_rt_cancel_armed_ptr());
    a64_ldst_uimm(&c->a, 2, 0, 1, A64_S0G, A64_S0G, 0);
    return a64_hole(&c->a);
}

static void emit_sincos_cancel_regs(A64Asm* a, int is_load) {
    for (int r = 0; r < 14; r += 2) {
        a64_ldp_stp64_sp(a, 0, is_load, r, r + 1, r * 8);
    }
    a64_jit_ldst_sp(a, A64_LDST_X, is_load, 30, 112);
    for (int v = 0; v < 28; v += 2) {
        a64_ldp_stp128_sp(a, is_load, v, v + 1, 128 + v * 16);
    }
    a64_jit_ldst_sp(a, A64_LDST_Q, is_load, A64_S0X, 128 + 28 * 16);
}

static void emit_a64_sincos_cancel_cold(A64Ctx* c, int use_tls, size_t br_cold, size_t resume_at) {
    a64_patch_cbz(&c->a, br_cold, 0, 1, A64_S0G);
    if (use_tls) {
        a64_jit_emit_call_abs(c, (void*)eir2_jit_rt_cancel_abort);
        return;
    }
    const uint32_t frame = 592u; /* 14*8 (x0..x13) + 16 (lr) + 29*16 (q0..q28) */
    a64_adjust_sp(&c->a, 1, frame, A64_S3G);
    emit_sincos_cancel_regs(&c->a, 0);
    a64_jit_emit_call_abs(c, (void*)eir2_jit_rt_check_cancel);
    emit_sincos_cancel_regs(&c->a, 1);
    a64_adjust_sp(&c->a, 0, frame, A64_S3G);
    int64_t back = ((int64_t)resume_at - (int64_t)c->a.len) / 4;
    if (!a64_fits_signed(back, 26)) {
        c->a.range_err = 1;
    }
    a64_e32(&c->a, a64_enc_b((int32_t)back));
}

static void emit_a64_sin_reduce(A64Ctx* c) {
    a64_jit_pool_ldr(c, 1, A64_S1X, a64_sin_sc_v128(EIR2_SIN_C_INV_2PI));
    a64_fp2(&c->a, A64_FP_D, A64_FP2_FMUL, A64_S1X, A64_S0X, A64_S1X);
    a64_jit_set_fp_const_raw(c, A64_S2X, eir2_jit_f64_to_u64(0.5), 0);
    a64_jit_pool_ldr(c, 1, A64_S3X, (Eir2JitV128) { UINT64_C(0x8000000000000000), 0 });
    a64_vbit(&c->a, 0, A64_S2X, A64_S1X, A64_S3X);
    a64_fp2(&c->a, A64_FP_D, A64_FP2_FADD, A64_S1X, A64_S1X, A64_S2X);
    a64_fp1(&c->a, A64_FP_D, A64_FP1_FRINTZ, A64_S1X, A64_S1X);
    a64_jit_pool_ldr(c, 1, A64_S2X, a64_sin_sc_v128(EIR2_SIN_C_TWO_PI_HI));
    a64_fp2(&c->a, A64_FP_D, A64_FP2_FMUL, A64_S2X, A64_S1X, A64_S2X);
    a64_fp2(&c->a, A64_FP_D, A64_FP2_FSUB, A64_S0X, A64_S0X, A64_S2X);
    a64_jit_pool_ldr(c, 1, A64_S2X, a64_sin_sc_v128(EIR2_SIN_C_TWO_PI_LO));
    a64_fp2(&c->a, A64_FP_D, A64_FP2_FMUL, A64_S2X, A64_S1X, A64_S2X);
    a64_fp2(&c->a, A64_FP_D, A64_FP2_FSUB, A64_S0X, A64_S0X, A64_S2X);

    a64_jit_pool_ldr(c, 1, A64_S1X, a64_sin_sc_v128(EIR2_SIN_C_HALF_PI));
    a64_fcmp_rr(&c->a, A64_FP_D, A64_S0X, A64_S1X);
    size_t br_lo = a64_hole(&c->a);
    a64_jit_pool_ldr(c, 1, A64_S2X, a64_sin_sc_v128(EIR2_SIN_C_PI));
    a64_fp2(&c->a, A64_FP_D, A64_FP2_FSUB, A64_S0X, A64_S2X, A64_S0X);
    size_t br_done = a64_hole(&c->a);
    a64_patch_bcond(&c->a, br_lo, A64_CC_LE);
    a64_fp1(&c->a, A64_FP_D, A64_FP1_FNEG, A64_S1X, A64_S1X);
    a64_fcmp_rr(&c->a, A64_FP_D, A64_S0X, A64_S1X);
    size_t br_done2 = a64_hole(&c->a);
    a64_jit_pool_ldr(c, 1, A64_S2X, a64_sin_sc_v128(EIR2_SIN_C_NEG_PI));
    a64_fp2(&c->a, A64_FP_D, A64_FP2_FSUB, A64_S0X, A64_S2X, A64_S0X);
    a64_patch_b(&c->a, br_done);
    a64_patch_bcond(&c->a, br_done2, A64_CC_PL);
}

static void emit_a64_sin_poly(A64Ctx* c) {
    Eir2JitV128 p[4];
    for (unsigned i = 0; i < 4u; i++) {
        eir2_jit_sin_coeff_pair(i, &p[i]);
    }
    a64_fmov_d_to_x(&c->a, A64_S0G, A64_S0X);
    a64_fp2(&c->a, A64_FP_D, A64_FP2_FMUL, A64_S0X, A64_S0X, A64_S0X);
    a64_vdup_elt(&c->a, 1, 64u, A64_S0X, A64_S0X, 0u);
    a64_jit_pool_ldr(c, 2, A64_S1X, p[0]);
    a64_vfmul(&c->a, 1, 1, A64_S1X, A64_S1X, A64_S0X);
    a64_jit_pool_ldr(c, 2, A64_S3X, p[1]);
    a64_vfadd(&c->a, 1, 1, A64_S1X, A64_S3X, A64_S1X);
    a64_jit_pool_ldr(c, 2, A64_S2X, p[2]);
    a64_vfmul(&c->a, 1, 1, A64_S2X, A64_S2X, A64_S0X);
    a64_jit_pool_ldr(c, 2, A64_S3X, p[3]);
    a64_vfadd(&c->a, 1, 1, A64_S2X, A64_S3X, A64_S2X);
    a64_jit_pool_ldr(c, 1, A64_S3X, a64_sin_sc_v128(EIR2_SIN_C_C9));
    a64_fp2(&c->a, A64_FP_D, A64_FP2_FMUL, A64_S3X, A64_S3X, A64_S0X);
    a64_vfmul(&c->a, 1, 1, A64_S0X, A64_S0X, A64_S0X);
    a64_vfmul(&c->a, 1, 1, A64_S2X, A64_S2X, A64_S0X);
    a64_vfadd(&c->a, 1, 1, A64_S1X, A64_S1X, A64_S2X);
    a64_jit_pool_ldr(c, 1, A64_S2X, a64_sin_sc_v128(EIR2_SIN_C_C8));
    a64_fp2(&c->a, A64_FP_D, A64_FP2_FADD, A64_S3X, A64_S2X, A64_S3X);
    a64_fp2(&c->a, A64_FP_D, A64_FP2_FMUL, A64_S0X, A64_S0X, A64_S0X);
    a64_fp2(&c->a, A64_FP_D, A64_FP2_FMUL, A64_S3X, A64_S3X, A64_S0X);
    a64_dup_scalar(&c->a, 64u, A64_S2X, A64_S1X, 1u);
    a64_fp2(&c->a, A64_FP_D, A64_FP2_FADD, A64_S3X, A64_S2X, A64_S3X);
    a64_fp2(&c->a, A64_FP_D, A64_FP2_FMUL, A64_S3X, A64_S3X, A64_S0X);
    a64_fp2(&c->a, A64_FP_D, A64_FP2_FADD, A64_S3X, A64_S1X, A64_S3X);
    a64_fmov_x_to_d(&c->a, A64_S0X, A64_S0G);
    a64_fp2(&c->a, A64_FP_D, A64_FP2_FMUL, A64_S0X, A64_S0X, A64_S3X);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_emit_sincos_stub(A64Ctx* c) {
    /* Zero-clobber scalar sin.f64 / cos.f64 stub matching eir_inline_sin_body:
     * input/output in A64_S0X (d28); touches only A64_S0X..S3X, A64_S0G (x16),
     * A64_S3G (x15), and NZCV; preserves all 24 EIR2 INT and 28 EIR2 VEC slots. */
    if (c->math_stubs_used & A64_STUB_BIT(A64_STUB_COS)) {
        c->math_stub_off[A64_STUB_COS] = c->a.len;
        a64_jit_pool_ldr(c, 1, A64_S1X, a64_sin_sc_v128(EIR2_SIN_C_HALF_PI));
        a64_fp2(&c->a, A64_FP_D, A64_FP2_FADD, A64_S0X, A64_S0X, A64_S1X);
    }
    c->math_stub_off[A64_STUB_SIN] = c->a.len;
    int use_tls = 0;
    size_t br_cold = emit_a64_sincos_cancel_check(c, &use_tls);
    size_t resume_at = c->a.len;
    emit_a64_sin_reduce(c);
    emit_a64_sin_poly(c);
    a64_ret(&c->a);
    emit_a64_sincos_cancel_cold(c, use_tls, br_cold, resume_at);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_math_stub_call(A64Ctx* c, const MathCall* mc) {
    A64ScalarSrc ss = { mc->arg[0].is_imm, mc->arg[0].slot, 0, mc->arg[0].vbits.lo };
    int sx = a64_jit_scalar_fp_reg(c, &ss, 0, A64_S0X);
    if (sx != A64_S0X) {
        a64_fp1(&c->a, A64_FP_D, A64_FP1_FMOV, A64_S0X, sx);
    }
    c->math_stubs_used |= A64_STUB_BIT(0xffffffffu - mc->stub_target);
    a64_jit_add_call_fixup(c, c->a.len, mc->stub_target, 0);
    a64_e32(&c->a, 0); /* bl math_stub */
    a64_track_reset(&c->a);
    c->flags.valid = 0;
    a64_jit_vec_result_store(c, mc->dst, A64_S0X);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int a64_jit_lower_call_math(A64Ctx* c, A64LowerCur* lc) {
    MathCall mc;
    if (decode_call_math(c, lc, &mc) < 0) {
        return -1;
    }
    int inlined = math_is_inlined(&mc);
    if (!lc->emit) {
        if (mc.stub_target != 0u) {
            c->has_any_call = 1;
        } else {
            scan_call_math_frame(c, &mc, inlined);
        }
        return 0;
    }
    if (mc.stub_target != 0u) {
        emit_math_stub_call(c, &mc);
    } else if (inlined) {
        emit_math_inline_dispatch(c, &mc);
    } else {
        emit_math_callout_dispatch(c, &mc);
    }
    return 0;
}

/* ---- FMT_VAL unary FP math, COPYSIGN, and FMA ---------------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint8_t unary_op_to_math_callee(Eir2Op op) {
    static const uint8_t k_map[8] = {
        EIR2_MATH_SQRT,  EIR2_MATH_FABS, EIR2_MATH_FLOOR,     EIR2_MATH_CEIL,
        EIR2_MATH_TRUNC, EIR2_MATH_RINT, EIR2_MATH_NEARBYINT, EIR2_MATH_ROUND,
    };
    return k_map[op - EIR2_OP_SQRT];
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_emit_unary_fp_scalar(A64Ctx* c, Eir2Op op, Eir2Type rty, unsigned dst, const A64ScalarSrc* src) {
    uint8_t callee = unary_op_to_math_callee(op);
    int is32 = (rty == EIR2_T_F32);
    int ftype = is32 ? A64_FP_S : A64_FP_D;
    int sx = a64_jit_scalar_fp_reg(c, &src[0], is32, A64_S0X);
    int dx = a64_jit_vec_result_reg(c, dst, A64_S0X);
    if (op == EIR2_OP_SQRT) {
        a64_fp1(&c->a, ftype, A64_FP1_FSQRT, dx, sx);
    } else if (op == EIR2_OP_FABS) {
        a64_fp1(&c->a, ftype, A64_FP1_FABS, dx, sx);
    } else {
        const RoundOpInfo* rop = round_op_for_callee(callee);
        a64_fp1(&c->a, ftype, rop->fp1_op, dx, sx);
    }
    a64_jit_vec_result_store(c, dst, dx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_emit_unary_fp_vec(A64Ctx* c, Eir2Op op, Eir2Type rty, unsigned dst, const A64VecSrc* src) {
    uint8_t callee = unary_op_to_math_callee(op);
    int Q = (rty == EIR2_T_V2F32) ? 0 : 1;
    int dbl = (rty == EIR2_T_V2F64);
    int sx = a64_jit_vec_src_reg(c, &src[0], A64_S0X);
    int dx = a64_jit_vec_result_reg(c, dst, A64_S0X);
    if (op == EIR2_OP_SQRT) {
        a64_vfsqrt(&c->a, Q, dbl, dx, sx);
    } else if (op == EIR2_OP_FABS) {
        a64_vfabs(&c->a, Q, dbl, dx, sx);
    } else {
        const RoundOpInfo* rop = round_op_for_callee(callee);
        a64_simd2(&c->a, Q, rop->vU, rop->vsize_hi | dbl, rop->vopc, dx, sx);
    }
    a64_jit_vec_result_store(c, dst, dx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_emit_fma_scalar(A64Ctx* c, Eir2Type rty, unsigned dst, const A64ScalarSrc* src) {
    int is32 = (rty == EIR2_T_F32);
    int ftype = is32 ? A64_FP_S : A64_FP_D;
    int ax = a64_jit_scalar_fp_reg(c, &src[0], is32, A64_S0X);
    int bx = a64_jit_scalar_fp_reg(c, &src[1], is32, A64_S1X);
    int cx = a64_jit_scalar_fp_reg(c, &src[2], is32, A64_S2X);
    int dx = a64_jit_vec_result_reg(c, dst, A64_S3X);
    a64_fmadd(&c->a, ftype, dx, ax, bx, cx);
    a64_jit_vec_result_store(c, dst, dx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_emit_fma_vec(A64Ctx* c, Eir2Type rty, unsigned dst, const A64VecSrc* src) {
    int Q = (rty == EIR2_T_V2F32) ? 0 : 1;
    int dbl = (rty == EIR2_T_V2F64);
    int ax = a64_jit_vec_src_reg(c, &src[0], A64_S0X);
    int bx = a64_jit_vec_src_reg(c, &src[1], A64_S1X);
    int cx = a64_jit_vec_src_reg(c, &src[2], A64_S2X);
    int dx = a64_jit_vec_result_reg(c, dst, A64_S3X);
    int acc = (dx != ax && dx != bx) ? dx : A64_S3X;
    if (acc != cx || !Q) {
        a64_vmov(&c->a, Q, acc, cx);
    }
    a64_vfmla(&c->a, Q, dbl, acc, ax, bx);
    a64_jit_vec_result_store(c, dst, acc);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static Eir2JitV128 a64_fp_sign_mask(Eir2Type ty) {
    if (ty == EIR2_T_F32) {
        return (Eir2JitV128) { UINT64_C(0x80000000), 0 };
    }
    if (ty == EIR2_T_F64) {
        return (Eir2JitV128) { UINT64_C(0x8000000000000000), 0 };
    }
    uint64_t lo = (ty == EIR2_T_V2F64) ? UINT64_C(0x8000000000000000) : UINT64_C(0x8000000080000000);
    return (Eir2JitV128) { lo, (ty == EIR2_T_V2F32) ? 0 : lo };
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_emit_copysign_scalar(A64Ctx* c, Eir2Type rty, unsigned dst, const A64ScalarSrc* src) {
    int is32 = (rty == EIR2_T_F32);
    int mx = a64_jit_scalar_fp_reg(c, &src[0], is32, A64_S0X);
    int sx = a64_jit_scalar_fp_reg(c, &src[1], is32, A64_S1X);
    int dx = a64_jit_vec_result_reg(c, dst, A64_S2X);
    int out = (dx != mx && dx != sx) ? dx : A64_S2X;
    a64_jit_set_fp_const(c, out, a64_fp_sign_mask(rty).lo, is32);
    a64_vbsl(&c->a, 0, out, sx, mx);
    a64_jit_vec_result_store(c, dst, out);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_emit_copysign_vec(A64Ctx* c, Eir2Type rty, unsigned dst, const A64VecSrc* src) {
    int Q = (rty == EIR2_T_V2F32) ? 0 : 1;
    int mx = a64_jit_vec_src_reg(c, &src[0], A64_S0X);
    int sx = a64_jit_vec_src_reg(c, &src[1], A64_S1X);
    int dx = a64_jit_vec_result_reg(c, dst, A64_S2X);
    int out = (dx != mx && dx != sx) ? dx : A64_S2X;
    a64_jit_set_vec_const(c, out, a64_fp_sign_mask(rty));
    a64_vbsl(&c->a, Q, out, sx, mx);
    a64_jit_vec_result_store(c, dst, out);
}
