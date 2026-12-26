// ember_eir2_jit_x64_math.c — CALL_MATH lowering (inline SSE2/SSE4.1 rounding,
// sqrt, fabs, fmod-by-1.0, and out-of-line C math callouts) for the EIR v2
// x86-64 JIT backend.
// /

#include "ember_eir2_jit_x64_internal.h"

typedef struct {
    uint8_t callee;
    Eir2Type rty;
    unsigned nsrc;
    uint64_t int_live_mask;
    uint64_t vec_live_mask;
    unsigned dst;
    int vec_call;
    int rmode;
    int is_fmod_one;
    uint32_t stub_target;
    struct {
        int is_imm;
        unsigned slot;
        Eir2JitV128 vbits;
    } arg[2];
} MathCall;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int round_mode_for_callee(uint8_t callee) {
    static const int8_t k_rmode[EIR2_MATH_COUNT] = {
        [EIR2_MATH_FLOOR] = 0x9,     [EIR2_MATH_CEIL] = 0xA, [EIR2_MATH_TRUNC] = 0xB,
        [EIR2_MATH_NEARBYINT] = 0xC, [EIR2_MATH_RINT] = 0xC,
    };
    if (callee >= EIR2_MATH_COUNT || k_rmode[callee] == 0) {
        return -1;
    }
    return k_rmode[callee];
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_math_arg(X64Ctx* c, X64LowerCur* lc, MathCall* mc, unsigned k, int is_imm) {
    if (is_imm) {
        Eir2JitV128 v = x64_jit_read_imm_vec_or_fp(c, &lc->ci, mc->rty);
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
    if (mc->nsrc != 2u || !mc->arg[1].is_imm) {
        return 0;
    }
    return eir2_jit_is_f64_pm_one(mc->arg[1].vbits.lo) && x64_jit_host_has_sse41();
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint32_t select_math_stub_target(const MathCall* mc) {
    if (mc->vec_call || mc->rty != EIR2_T_F64) {
        return 0u;
    }
    if (mc->nsrc != 1u || !x64_jit_host_has_sse41()) {
        return 0u;
    }
    static const uint32_t k_targets[EIR2_MATH_COUNT] = {
        [EIR2_MATH_EXP2] = X64_STUB_TARGET(X64_STUB_EXP2),
        [EIR2_MATH_SIN] = X64_STUB_TARGET(X64_STUB_SIN),
        [EIR2_MATH_COS] = X64_STUB_TARGET(X64_STUB_COS),
    };
    return k_targets[mc->callee];
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_call_math(X64Ctx* c, X64LowerCur* lc, MathCall* mc) {
    memset(mc, 0, sizeof(*mc));
    mc->callee = eir2_jit_cur_u8(&lc->co);
    mc->rty = (Eir2Type)(eir2_jit_cur_u8(&lc->co) & 0x0fu);
    uint8_t nsrcf = eir2_jit_cur_u8(&lc->co);
    mc->nsrc = nsrcf & EIR2_VAL_NSRC_MASK;
    uint8_t immmask = (nsrcf & EIR2_VAL_HAS_IMM) ? eir2_jit_cur_u8(&lc->co) : 0;
    if (c->call_idx >= c->liveness.count) {
        return x64_jit_fail(c, "EIR v2 call_math liveness index out of range");
    }
    mc->int_live_mask = c->liveness.calls[c->call_idx].int_mask;
    mc->vec_live_mask = c->liveness.calls[c->call_idx].vec_mask;
    c->call_idx++;
    mc->dst = eir2_jit_cur_slot(&lc->cr);
    mc->vec_call = eir2_type_is_vec(mc->rty);

    for (unsigned k = 0; k < mc->nsrc; k++) {
        decode_math_arg(c, lc, mc, k, (immmask >> k) & 1u);
    }
    if (x64_cur_overrun(lc)) {
        return x64_jit_fail(c, "EIR v2 call_math ran past stream end");
    }
    if (mc->callee >= EIR2_MATH_COUNT) {
        return x64_jit_fail(c, "unknown EIR v2 math callee");
    }
    mc->rmode = round_mode_for_callee(mc->callee);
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
    if (mc->callee == EIR2_MATH_SQRT || mc->callee == EIR2_MATH_FABS) {
        return 1;
    }
    return mc->rmode >= 0 && x64_jit_host_has_sse41();
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void load_math_vec_arg0(X64Ctx* c, const MathCall* mc, int reg) {
    if (mc->arg[0].is_imm) {
        x64_jit_set_xmm_v128(c, reg, mc->arg[0].vbits);
    } else {
        x64_jit_load_vec_slot(c, reg, mc->arg[0].slot);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_math_vec_fabs(X64Ctx* c, int dx, int f64lane, int half) {
    Eir2JitV128 mask;
    mask.lo = f64lane ? UINT64_C(0x7fffffffffffffff) : UINT64_C(0x7fffffff7fffffff);
    mask.hi = half ? 0 : mask.lo;
    x64_jit_sse_pool(c, 0x00, 0x54, dx, mask);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_math_vec_op(X64Ctx* c, const MathCall* mc, int dx, int f64lane, int half) {
    if (mc->callee == EIR2_MATH_SQRT) {
        x64_sse_rr(&c->a, f64lane ? 0x66 : 0x00, 0, 0x51, dx, X64_S0X);
    } else if (mc->callee == EIR2_MATH_FABS) {
        emit_math_vec_fabs(c, dx, f64lane, half);
    } else {
        x64_round(&c->a, f64lane ? 0x09 : 0x08, dx, X64_S0X, (uint8_t)mc->rmode);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_math_inline_vec(X64Ctx* c, const MathCall* mc) {
    int f64lane = (mc->rty == EIR2_T_V2F64);
    int half = (mc->rty == EIR2_T_V2F32);
    int dx = x64_jit_vec_result_reg(c, mc->dst, X64_S0X);
    load_math_vec_arg0(c, mc, (mc->callee == EIR2_MATH_FABS) ? dx : X64_S0X);
    emit_math_vec_op(c, mc, dx, f64lane, half);
    if (half) {
        x64_movq_clear_hi(&c->a, dx, dx);
    }
    x64_jit_vec_result_store(c, mc->dst, dx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_math_fmod_one(X64Ctx* c, int dx, int sx) {
    Eir2JitV128 smask = { UINT64_C(0x8000000000000000), 0 };
    if (x64_jit_host_has_avx()) {
        x64_jit_vex_pool(c, 0x00, 0x54, X64_S1X, sx, smask);
        x64_vex_rr_imm(&c->a, (X64VexOp) { 0x66, 3, 0, 0x0B }, X64_S2X, sx, sx, 0xB);
        x64_vex_rr(&c->a, (X64VexOp) { 0xF2, 1, 0, 0x5C }, X64_S2X, sx, X64_S2X);
        x64_vex_rr(&c->a, (X64VexOp) { 0x00, 1, 0, 0x56 }, dx, X64_S2X, X64_S1X);
        return;
    }
    if (dx != sx) {
        x64_movaps_rr(&c->a, dx, sx);
    }
    x64_movaps_rr(&c->a, X64_S1X, dx);
    x64_jit_sse_pool(c, 0x66, 0x54, X64_S1X, smask);
    /* Use S2X (never S0X!) because dx == S0X whenever dst is frame-backed.
     * Zero S2X first to break partial-register false dependencies on roundsd. */
    x64_pxor_rr(&c->a, X64_S2X, X64_S2X);
    x64_round(&c->a, 0x0B, X64_S2X, dx, 0xB);
    x64_sse_rr(&c->a, 0xF2, 0, 0x5C, dx, X64_S2X);
    x64_sse_rr(&c->a, 0x66, 0, 0x56, dx, X64_S1X);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_math_fabs_scalar(X64Ctx* c, int dx, int sx, int is32) {
    Eir2JitV128 mask = { is32 ? UINT64_C(0x000000007fffffff) : UINT64_C(0x7fffffffffffffff), 0 };
    if (x64_jit_host_has_avx()) {
        x64_jit_vex_pool(c, 0x00, 0x54, dx, sx, mask);
        return;
    }
    if (dx != sx) {
        x64_movaps_rr(&c->a, dx, sx);
    }
    x64_jit_sse_pool(c, 0x00, 0x54, dx, mask);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int load_math_scalar_arg0(X64Ctx* c, const MathCall* mc, int is32) {
    if (mc->arg[0].is_imm) {
        x64_jit_set_xmm_const(c, X64_S0X, mc->arg[0].vbits.lo, is32);
        return X64_S0X;
    }
    return x64_jit_vec_operand(c, mc->arg[0].slot, X64_S0X);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void break_scalar_false_dep(X64Ctx* c, int dx, int sx) {
    if (dx != sx) {
        x64_pxor_rr(&c->a, dx, dx);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_math_sqrt_scalar(X64Ctx* c, int dx, int sx, int is32) {
    uint8_t pfx = is32 ? 0xF3 : 0xF2;
    if (x64_jit_host_has_avx()) {
        X64VexOp vop = { pfx, 1, 0, 0x51 };
        x64_vex_rr(&c->a, vop, dx, sx, sx);
        return;
    }
    break_scalar_false_dep(c, dx, sx);
    x64_sse_rr(&c->a, pfx, 0, 0x51, dx, sx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_math_round_scalar(X64Ctx* c, int dx, int sx, int is32, uint8_t rmode) {
    uint8_t opc = is32 ? 0x0A : 0x0B;
    if (x64_jit_host_has_avx()) {
        X64VexOp vop = { 0x66, 3, 0, opc };
        x64_vex_rr_imm(&c->a, vop, dx, sx, sx, rmode);
        return;
    }
    break_scalar_false_dep(c, dx, sx);
    x64_round(&c->a, opc, dx, sx, rmode);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_math_inline_scalar(X64Ctx* c, const MathCall* mc) {
    int is32 = (mc->rty == EIR2_T_F32);
    int dx = x64_jit_vec_result_reg(c, mc->dst, X64_S0X);
    int sx = load_math_scalar_arg0(c, mc, is32);
    if (mc->is_fmod_one) {
        emit_math_fmod_one(c, dx, sx);
    } else if (mc->callee == EIR2_MATH_SQRT) {
        emit_math_sqrt_scalar(c, dx, sx, is32);
    } else if (mc->callee == EIR2_MATH_FABS) {
        emit_math_fabs_scalar(c, dx, sx, is32);
    } else {
        emit_math_round_scalar(c, dx, sx, is32, (uint8_t)mc->rmode);
    }
    x64_jit_vec_result_store(c, mc->dst, dx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int load_math_stage_arg(X64Ctx* c, const MathCall* mc, unsigned k) {
    if (!mc->arg[k].is_imm) {
        return x64_jit_vec_operand(c, mc->arg[k].slot, X64_S0X);
    }
    x64_jit_set_xmm_v128(c, X64_S0X, mc->arg[k].vbits);
    return X64_S0X;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void stage_math_args_to_vtmp(X64Ctx* c, const MathCall* mc) {
    for (unsigned k = 0; k < mc->nsrc && k < 2u; k++) {
        int sx = load_math_stage_arg(c, mc, k);
        x64_movups_store_rsp(&c->a, sx, c->vtmp_off + (int32_t)(k * 16u));
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_math_vec_lane_call(X64Ctx* c, const MathCall* mc, uint8_t pfx, void* fn, unsigned esz, unsigned lane) {
    for (unsigned k = 0; k < 2u; k++) {
        if (k < mc->nsrc) {
            int32_t off = c->vtmp_off + (int32_t)(k * 16u) + (int32_t)(lane * esz);
            x64_sse_rsp(&c->a, pfx, 0, 0x10, (int)k, off);
        } else {
            x64_pxor_rr(&c->a, (int)k, (int)k);
        }
    }
    x64_mov_ri(&c->a, 0, 7, mc->callee);
    x64_jit_emit_call_abs(c, fn);
    x64_sse_rsp(&c->a, pfx, 0, 0x11, 0, c->vtmp_off + 32 + (int32_t)(lane * esz));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_math_callout_vec(X64Ctx* c, const MathCall* mc) {
    unsigned lanes = eir2_vec_lanes(mc->rty);
    unsigned ebits = eir2_type_bits(eir2_vec_elem(mc->rty));
    unsigned esz = ebits / 8u;
    uint8_t pfx = (ebits == 32u) ? 0xF3 : 0xF2;
    void* fn = (ebits == 32u) ? (void*)eir2_jit_math_f32 : (void*)eir2_jit_math_f64;

    x64_pxor_rr(&c->a, 0, 0);
    x64_movups_store_rsp(&c->a, 0, c->vtmp_off + 32);
    for (unsigned l = 0; l < lanes; l++) {
        emit_math_vec_lane_call(c, mc, pfx, fn, esz, l);
    }
    unsigned dloc = x64_vec_loc(c, mc->dst);
    uint16_t skip_v = (dloc < X64_NVEC_REG) ? (uint16_t)(1u << dloc) : 0;
    x64_jit_restore_live_mask(c, mc->int_live_mask, mc->vec_live_mask, 0, skip_v, 1);
    x64_movups_load_rsp(&c->a, X64_S0X, c->vtmp_off + 32);
    x64_jit_store_vec_slot(c, mc->dst, X64_S0X);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void load_scalar_math_arg_direct(X64Ctx* c, const MathCall* mc, unsigned k, int into, int is32) {
    if (mc->arg[k].is_imm) {
        x64_jit_set_xmm_const(c, into, mc->arg[k].vbits.lo, is32);
    } else {
        x64_jit_load_vec_slot(c, into, mc->arg[k].slot);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void load_scalar_math_callout_args(X64Ctx* c, const MathCall* mc, int is32, unsigned nargs_m) {
    int arg1_in_xmm0
        = (nargs_m >= 2u && mc->nsrc >= 2u && !mc->arg[1].is_imm && x64_vec_slot_phys(c, mc->arg[1].slot) == 0);
    if (arg1_in_xmm0) {
        x64_movaps_rr(&c->a, X64_S0X, 0);
    }
    if (mc->nsrc >= 1u) {
        load_scalar_math_arg_direct(c, mc, 0, 0, is32);
    } else {
        x64_pxor_rr(&c->a, 0, 0);
    }
    if (nargs_m >= 2u) {
        if (arg1_in_xmm0) {
            x64_movaps_rr(&c->a, 1, X64_S0X);
        } else if (mc->nsrc >= 2u) {
            load_scalar_math_arg_direct(c, mc, 1, 1, is32);
        } else {
            x64_pxor_rr(&c->a, 1, 1);
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_math_callout_scalar(X64Ctx* c, const MathCall* mc) {
    int is32 = (mc->rty == EIR2_T_F32);
    int is_sincos = (mc->callee == EIR2_MATH_SIN || mc->callee == EIR2_MATH_COS);
    int direct_unary = !is32 && is_sincos && mc->nsrc == 1u;
    load_scalar_math_callout_args(c, mc, is32, direct_unary ? 1u : 2u);
    if (direct_unary) {
        x64_jit_emit_call_abs(
            c, (mc->callee == EIR2_MATH_SIN) ? (void*)eir2_jit_call_sin_f64 : (void*)eir2_jit_call_cos_f64);
    } else {
        x64_mov_ri(&c->a, 0, 7, mc->callee);
        x64_jit_emit_call_abs(c, is32 ? (void*)eir2_jit_math_f32 : (void*)eir2_jit_math_f64);
    }
    x64_movaps_rr(&c->a, X64_S0X, 0);
    unsigned dloc = x64_vec_loc(c, mc->dst);
    uint16_t skip_v = (dloc < X64_NVEC_REG) ? (uint16_t)(1u << dloc) : 0;
    x64_jit_restore_live_mask(c, mc->int_live_mask, mc->vec_live_mask, 0, skip_v, 1);
    x64_jit_store_vec_slot(c, mc->dst, X64_S0X);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void scan_call_math_frame(X64Ctx* c, const MathCall* mc, int inlined) {
    if (inlined) {
        return;
    }
    c->has_any_call = 1;
    c->fn_csave_int_mask |= (uint16_t)(mc->int_live_mask & X64_SYSV_CALLER_INT_MASK);
    c->fn_csave_vec_mask |= (uint16_t)(mc->vec_live_mask & 0xFFFu);
    if (mc->vec_call) {
        c->need_vtmp = 1;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_math_callout_dispatch(X64Ctx* c, const MathCall* mc) {
    x64_jit_save_live_mask(c, mc->int_live_mask, mc->vec_live_mask, 1);
    if (mc->vec_call) {
        stage_math_args_to_vtmp(c, mc);
        emit_math_callout_vec(c, mc);
    } else {
        emit_math_callout_scalar(c, mc);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_math_inline_dispatch(X64Ctx* c, const MathCall* mc) {
    if (mc->vec_call) {
        emit_math_inline_vec(c, mc);
    } else {
        emit_math_inline_scalar(c, mc);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_math_stub_call(X64Ctx* c, const MathCall* mc) {
    load_scalar_math_arg_direct(c, mc, 0u, X64_S0X, 0);
    c->math_stubs_used |= X64_STUB_BIT(0xffffffffu - mc->stub_target);
    x64_e8(&c->a, 0xE8);
    x64_jit_add_call_fixup(c, c->a.len, mc->stub_target);
    x64_e32(&c->a, 0);
    x64_jit_store_vec_slot(c, mc->dst, X64_S0X);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int x64_jit_lower_call_math(X64Ctx* c, X64LowerCur* lc) {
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

static Eir2JitV128 fp_sign_mask(Eir2Type ty) {
    int f64 = (ty == EIR2_T_F64 || ty == EIR2_T_V2F64);
    int half = (ty == EIR2_T_V2F32);
    if (ty == EIR2_T_F32) {
        return (Eir2JitV128) { UINT64_C(0x80000000), 0 };
    }
    if (ty == EIR2_T_F64) {
        return (Eir2JitV128) { UINT64_C(0x8000000000000000), 0 };
    }
    uint64_t lo = f64 ? UINT64_C(0x8000000000000000) : UINT64_C(0x8000000080000000);
    return (Eir2JitV128) { lo, half ? 0 : lo };
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static Eir2JitV128 fp_half_const(Eir2Type ty) {
    /* Exact 0.5 to match eir_round_llvm_x86_f32/f64 (trunc(x + copysign(0.5, x))) bit-for-bit. */
    int f64 = (ty == EIR2_T_F64 || ty == EIR2_T_V2F64);
    int half = (ty == EIR2_T_V2F32);
    if (ty == EIR2_T_F32) {
        return (Eir2JitV128) { UINT64_C(0x3f000000), 0 };
    }
    if (ty == EIR2_T_F64) {
        return (Eir2JitV128) { UINT64_C(0x3fe0000000000000), 0 };
    }
    uint64_t lo = f64 ? UINT64_C(0x3fe0000000000000) : UINT64_C(0x3f0000003f000000);
    return (Eir2JitV128) { lo, half ? 0 : lo };
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_round_inline_scalar(X64Ctx* c, int dx, int sx, int is32) {
    Eir2Type ty = is32 ? EIR2_T_F32 : EIR2_T_F64;
    Eir2JitV128 smask = fp_sign_mask(ty);
    Eir2JitV128 half = fp_half_const(ty);
    uint8_t add_pfx = is32 ? 0xF3 : 0xF2;
    if (x64_jit_host_has_avx()) {
        x64_jit_vex_pool(c, 0x00, 0x54, X64_S1X, sx, smask);
        x64_jit_vex_pool(c, 0x00, 0x56, X64_S1X, X64_S1X, half);
        X64VexOp add_op = { add_pfx, 1, 0, 0x58 };
        x64_vex_rr(&c->a, add_op, X64_S2X, sx, X64_S1X);
        emit_math_round_scalar(c, dx, X64_S2X, is32, 0xB);
        return;
    }
    x64_movaps_rr(&c->a, X64_S1X, sx);
    x64_jit_sse_pool(c, 0x00, 0x54, X64_S1X, smask);
    x64_jit_sse_pool(c, 0x00, 0x56, X64_S1X, half);
    x64_movaps_rr(&c->a, X64_S2X, sx);
    x64_sse_rr(&c->a, add_pfx, 0, 0x58, X64_S2X, X64_S1X);
    emit_math_round_scalar(c, dx, X64_S2X, is32, 0xB);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_round_inline_vec(X64Ctx* c, int dx, int sx, Eir2Type rty) {
    int f64lane = (rty == EIR2_T_V2F64);
    Eir2JitV128 smask = fp_sign_mask(rty);
    Eir2JitV128 half = fp_half_const(rty);
    uint8_t add_pfx = f64lane ? 0x66 : 0x00;
    if (x64_jit_host_has_avx()) {
        x64_jit_vex_pool(c, 0x00, 0x54, X64_S1X, sx, smask);
        x64_jit_vex_pool(c, 0x00, 0x56, X64_S1X, X64_S1X, half);
        X64VexOp add_op = { add_pfx, 1, 0, 0x58 };
        x64_vex_rr(&c->a, add_op, X64_S2X, sx, X64_S1X);
        X64VexOp rnd_op = { 0x66, 3, 0, f64lane ? 0x09 : 0x08 };
        x64_vex_rr_imm(&c->a, rnd_op, dx, 0, X64_S2X, 0xB);
        return;
    }
    x64_movaps_rr(&c->a, X64_S1X, sx);
    x64_jit_sse_pool(c, 0x00, 0x54, X64_S1X, smask);
    x64_jit_sse_pool(c, 0x00, 0x56, X64_S1X, half);
    x64_movaps_rr(&c->a, X64_S2X, sx);
    x64_sse_rr(&c->a, add_pfx, 0, 0x58, X64_S2X, X64_S1X);
    x64_round(&c->a, f64lane ? 0x09 : 0x08, dx, X64_S2X, 0xB);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_emit_unary_fp_scalar(X64Ctx* c, Eir2Op op, Eir2Type rty, unsigned dst, const X64ScalarSrc* src) {
    uint8_t callee = unary_op_to_math_callee(op);
    int is32 = (rty == EIR2_T_F32);
    if (op != EIR2_OP_SQRT && op != EIR2_OP_FABS && !x64_jit_host_has_sse41()) {
        MathCall mc;
        memset(&mc, 0, sizeof(mc));
        mc.callee = callee;
        mc.rty = rty;
        mc.nsrc = 1u;
        mc.int_live_mask = ~UINT64_C(0);
        mc.vec_live_mask = ~UINT64_C(0);
        mc.dst = dst;
        mc.arg[0].is_imm = src[0].is_imm;
        mc.arg[0].slot = src[0].slot;
        mc.arg[0].vbits.lo = src[0].fbits;
        emit_math_callout_dispatch(c, &mc);
        return;
    }
    int dx = x64_jit_vec_result_reg(c, dst, X64_S0X);
    int sx;
    if (src[0].is_imm) {
        x64_jit_set_xmm_const(c, X64_S0X, src[0].fbits, is32);
        sx = X64_S0X;
    } else {
        sx = x64_jit_vec_operand(c, src[0].slot, X64_S0X);
    }
    if (op == EIR2_OP_SQRT) {
        emit_math_sqrt_scalar(c, dx, sx, is32);
    } else if (op == EIR2_OP_FABS) {
        emit_math_fabs_scalar(c, dx, sx, is32);
    } else if (op == EIR2_OP_ROUND) {
        emit_round_inline_scalar(c, dx, sx, is32);
    } else {
        emit_math_round_scalar(c, dx, sx, is32, (uint8_t)round_mode_for_callee(callee));
    }
    x64_jit_vec_result_store(c, dst, dx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_emit_unary_fp_vec(X64Ctx* c, Eir2Op op, Eir2Type rty, unsigned dst, const X64VecSrc* src) {
    uint8_t callee = unary_op_to_math_callee(op);
    if (op != EIR2_OP_SQRT && op != EIR2_OP_FABS && !x64_jit_host_has_sse41()) {
        MathCall mc;
        memset(&mc, 0, sizeof(mc));
        mc.callee = callee;
        mc.rty = rty;
        mc.nsrc = 1u;
        mc.int_live_mask = ~UINT64_C(0);
        mc.vec_live_mask = ~UINT64_C(0);
        mc.dst = dst;
        mc.vec_call = 1;
        mc.arg[0].is_imm = src[0].is_imm;
        mc.arg[0].slot = src[0].slot;
        mc.arg[0].vbits = src[0].vimm;
        emit_math_callout_dispatch(c, &mc);
        return;
    }
    int f64lane = (rty == EIR2_T_V2F64);
    int half = (rty == EIR2_T_V2F32);
    int dx = x64_jit_vec_result_reg(c, dst, X64_S0X);
    int sx;
    if (src[0].is_imm) {
        x64_jit_set_xmm_v128(c, X64_S0X, src[0].vimm);
        sx = X64_S0X;
    } else {
        sx = x64_jit_vec_operand(c, src[0].slot, X64_S0X);
    }
    if (op == EIR2_OP_SQRT) {
        x64_sse_rr(&c->a, f64lane ? 0x66 : 0x00, 0, 0x51, dx, sx);
    } else if (op == EIR2_OP_FABS) {
        if (dx != sx) {
            x64_movaps_rr(&c->a, dx, sx);
        }
        emit_math_vec_fabs(c, dx, f64lane, half);
    } else if (op == EIR2_OP_ROUND) {
        emit_round_inline_vec(c, dx, sx, rty);
    } else {
        x64_round(&c->a, f64lane ? 0x09 : 0x08, dx, sx, (uint8_t)round_mode_for_callee(callee));
    }
    if (half) {
        x64_movq_clear_hi(&c->a, dx, dx);
    }
    x64_jit_vec_result_store(c, dst, dx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_copysign_regs(X64Ctx* c, int dx, int mx, int sx, Eir2Type ty) {
    Eir2JitV128 smask = fp_sign_mask(ty);
    if (x64_jit_host_has_avx()) {
        /* S2X = ~smask & mx (vandnps: dst = (~nds) & rm); S3X = smask & sx; dx = S2X | S3X */
        x64_jit_set_xmm_v128(c, X64_S2X, smask);
        X64VexOp andn_op = { 0x00, 1, 0, 0x55 };
        x64_vex_rr(&c->a, andn_op, X64_S3X, X64_S2X, mx);
        X64VexOp and_op = { 0x00, 1, 0, 0x54 };
        x64_vex_rr(&c->a, and_op, X64_S2X, X64_S2X, sx);
        X64VexOp or_op = { 0x00, 1, 0, 0x56 };
        x64_vex_rr(&c->a, or_op, dx, X64_S3X, X64_S2X);
        return;
    }
    x64_jit_set_xmm_v128(c, X64_S2X, smask);
    x64_movaps_rr(&c->a, X64_S3X, X64_S2X);
    x64_sse_rr(&c->a, 0x00, 0, 0x55, X64_S3X, mx); /* andnps S3X, mx */
    x64_sse_rr(&c->a, 0x00, 0, 0x54, X64_S2X, sx); /* andps  S2X, sx */
    x64_movaps_rr(&c->a, dx, X64_S3X);
    x64_sse_rr(&c->a, 0x00, 0, 0x56, dx, X64_S2X); /* orps dx, S2X */
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_emit_copysign_scalar(X64Ctx* c, Eir2Type rty, unsigned dst, const X64ScalarSrc* src) {
    int is32 = (rty == EIR2_T_F32);
    int mx = src[0].is_imm ? (x64_jit_set_xmm_const(c, X64_S0X, src[0].fbits, is32), X64_S0X)
                           : x64_jit_vec_operand(c, src[0].slot, X64_S0X);
    int sx = src[1].is_imm ? (x64_jit_set_xmm_const(c, X64_S1X, src[1].fbits, is32), X64_S1X)
                           : x64_jit_vec_operand(c, src[1].slot, X64_S1X);
    int dx = x64_jit_vec_result_reg(c, dst, X64_S0X);
    emit_copysign_regs(c, dx, mx, sx, rty);
    x64_jit_vec_result_store(c, dst, dx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_emit_copysign_vec(X64Ctx* c, Eir2Type rty, unsigned dst, const X64VecSrc* src) {
    int mx = src[0].is_imm ? (x64_jit_set_xmm_v128(c, X64_S0X, src[0].vimm), X64_S0X)
                           : x64_jit_vec_operand(c, src[0].slot, X64_S0X);
    int sx = src[1].is_imm ? (x64_jit_set_xmm_v128(c, X64_S1X, src[1].vimm), X64_S1X)
                           : x64_jit_vec_operand(c, src[1].slot, X64_S1X);
    int dx = x64_jit_vec_result_reg(c, dst, X64_S0X);
    emit_copysign_regs(c, dx, mx, sx, rty);
    if (rty == EIR2_T_V2F32) {
        x64_movq_clear_hi(&c->a, dx, dx);
    }
    x64_jit_vec_result_store(c, dst, dx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

typedef struct {
    int w;
    uint8_t opc231;
    uint8_t opc213;
    int dx;
    int ax;
    int bx;
    int cx;
} FmaVexArgs;

static void emit_fma_vex_regs(X64Ctx* c, FmaVexArgs a) {
    if (a.dx == a.cx) {
        x64_vex_fma(&c->a, a.w, a.opc231, a.dx, a.ax, a.bx);
    } else if (a.dx == a.ax) {
        x64_vex_fma(&c->a, a.w, a.opc213, a.dx, a.bx, a.cx);
    } else if (a.dx == a.bx) {
        x64_vex_fma(&c->a, a.w, a.opc213, a.dx, a.ax, a.cx);
    } else {
        x64_movaps_rr(&c->a, a.dx, a.cx);
        x64_vex_fma(&c->a, a.w, a.opc231, a.dx, a.ax, a.bx);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int load_scalar_fp_src(X64Ctx* c, const X64ScalarSrc* s, int scratch, int is32) {
    if (s->is_imm) {
        x64_jit_set_xmm_const(c, scratch, s->fbits, is32);
        return scratch;
    }
    return x64_jit_vec_operand(c, s->slot, scratch);
}

static int load_vec_fp_src(X64Ctx* c, const X64VecSrc* s, int scratch) {
    if (s->is_imm) {
        x64_jit_set_xmm_v128(c, scratch, s->vimm);
        return scratch;
    }
    return x64_jit_vec_operand(c, s->slot, scratch);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_emit_fma_scalar(X64Ctx* c, Eir2Type rty, unsigned dst, const X64ScalarSrc* src) {
    int is32 = (rty == EIR2_T_F32);
    if (x64_jit_host_has_fma()) {
        int ax = load_scalar_fp_src(c, &src[0], X64_S0X, is32);
        int bx = load_scalar_fp_src(c, &src[1], X64_S1X, is32);
        int cx = load_scalar_fp_src(c, &src[2], X64_S2X, is32);
        int dx = x64_jit_vec_result_reg(c, dst, X64_S3X);
        emit_fma_vex_regs(c, (FmaVexArgs) { is32 ? 0 : 1, 0xB9, 0xA9, dx, ax, bx, cx });
        x64_jit_vec_result_store(c, dst, dx);
        return;
    }
    x64_jit_save_live_mask(c, ~UINT64_C(0), ~UINT64_C(0), 1);
    for (unsigned k = 0; k < 3u; k++) {
        int sx = load_scalar_fp_src(c, &src[k], X64_S0X, is32);
        x64_movups_store_rsp(&c->a, sx, c->vtmp_off + (int32_t)(k * 16u));
    }
    for (unsigned k = 0; k < 3u; k++) {
        x64_movups_load_rsp(&c->a, (int)k, c->vtmp_off + (int32_t)(k * 16u));
    }
    x64_jit_emit_call_abs(c, is32 ? (void*)eir2_jit_fma_f32 : (void*)eir2_jit_fma_f64);
    x64_movaps_rr(&c->a, X64_S0X, 0);
    unsigned dloc = x64_vec_loc(c, dst);
    uint16_t skip_v = (dloc < X64_NVEC_REG) ? (uint16_t)(1u << dloc) : 0;
    x64_jit_restore_live_mask(c, ~UINT64_C(0), ~UINT64_C(0), 0, skip_v, 1);
    x64_jit_store_vec_slot(c, dst, X64_S0X);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_fma_vec_fallback(X64Ctx* c, Eir2Type rty, unsigned dst, const X64VecSrc* src) {
    int f64lane = (rty == EIR2_T_V2F64);
    unsigned lanes = eir2_vec_lanes(rty);
    unsigned esz = f64lane ? 8u : 4u;
    uint8_t pfx = f64lane ? 0xF2 : 0xF3;
    void* fn = f64lane ? (void*)eir2_jit_fma_f64 : (void*)eir2_jit_fma_f32;
    x64_jit_save_live_mask(c, ~UINT64_C(0), ~UINT64_C(0), 1);
    for (unsigned k = 0; k < 3u; k++) {
        int sx = load_vec_fp_src(c, &src[k], X64_S0X);
        x64_movups_store_rsp(&c->a, sx, c->vtmp_off + (int32_t)(k * 16u));
    }
    x64_pxor_rr(&c->a, 0, 0);
    x64_movups_store_rsp(&c->a, 0, c->vtmp_off + 48);
    for (unsigned l = 0; l < lanes; l++) {
        for (unsigned k = 0; k < 3u; k++) {
            x64_sse_rsp(&c->a, pfx, 0, 0x10, (int)k, c->vtmp_off + (int32_t)(k * 16u + l * esz));
        }
        x64_jit_emit_call_abs(c, fn);
        x64_sse_rsp(&c->a, pfx, 0, 0x11, 0, c->vtmp_off + 48 + (int32_t)(l * esz));
    }
    unsigned dloc = x64_vec_loc(c, dst);
    uint16_t skip_v = (dloc < X64_NVEC_REG) ? (uint16_t)(1u << dloc) : 0;
    x64_jit_restore_live_mask(c, ~UINT64_C(0), ~UINT64_C(0), 0, skip_v, 1);
    x64_movups_load_rsp(&c->a, X64_S0X, c->vtmp_off + 48);
    x64_jit_store_vec_slot(c, dst, X64_S0X);
}

void x64_jit_emit_fma_vec(X64Ctx* c, Eir2Type rty, unsigned dst, const X64VecSrc* src) {
    if (!x64_jit_host_has_fma()) {
        emit_fma_vec_fallback(c, rty, dst, src);
        return;
    }
    int f64lane = (rty == EIR2_T_V2F64);
    int ax = load_vec_fp_src(c, &src[0], X64_S0X);
    int bx = load_vec_fp_src(c, &src[1], X64_S1X);
    int cx = load_vec_fp_src(c, &src[2], X64_S2X);
    int dx = x64_jit_vec_result_reg(c, dst, X64_S3X);
    emit_fma_vex_regs(c, (FmaVexArgs) { f64lane ? 1 : 0, 0xB8, 0xA8, dx, ax, bx, cx });
    if (rty == EIR2_T_V2F32) {
        x64_movq_clear_hi(&c->a, dx, dx);
    }
    x64_jit_vec_result_store(c, dst, dx);
}
