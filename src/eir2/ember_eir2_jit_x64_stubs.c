// ember_eir2_jit_x64_stubs.c — zero-clobber scalar math JIT stubs (exp2.f64,
// sin.f64, cos.f64) for the EIR v2 x86-64 JIT backend.
// /

#include "ember_eir2_jit_x64_internal.h"

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static size_t emit_jcc32_hole(X64Ctx* c, uint8_t cc) {
    x64_e8(&c->a, 0x0F);
    x64_e8(&c->a, (uint8_t)(0x80u + (cc & 0xFu)));
    size_t at = c->a.len;
    x64_e32(&c->a, 0);
    return at;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_exp2_horner_body(X64Ctx* c) {
    /* xmm14 = xf, xmm15 = {x2, x2}, xmm12 = {even, odd}. */
    x64_movaps_rr(&c->a, X64_S1X, X64_S0X);
    x64_sse_rr(&c->a, 0xF2, 0, 0x59, X64_S1X, X64_S1X);
    x64_sse_rr(&c->a, 0x66, 0, 0x14, X64_S1X, X64_S1X);
    Eir2JitV128 pair;
    eir2_jit_exp2_coeff_pair(0u, &pair);
    x64_jit_sse_pool(c, 0x66, 0x28, X64_S2X, pair);
    for (unsigned i = 1u; i < 7u; i++) {
        eir2_jit_exp2_coeff_pair(i, &pair);
        x64_sse_rr(&c->a, 0x66, 0, 0x59, X64_S2X, X64_S1X);
        x64_jit_sse_pool(c, 0x66, 0x58, X64_S2X, pair);
    }
    x64_pshufd(&c->a, X64_S3X, X64_S2X, 0xEEu);
    x64_sse_rr(&c->a, 0xF2, 0, 0x59, X64_S3X, X64_S0X);
    x64_sse_rr(&c->a, 0xF2, 0, 0x58, X64_S2X, X64_S3X);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_emit_exp2_stub(X64Ctx* c) {
    /* Zero-clobber scalar exp2.f64 stub matching eir_inline_exp2: input/output
     * in X64_S0X (xmm14); touches only X64_S0X..S3X, X64_S0G (r11), RFLAGS. */
    x64_jit_sse_pool(c, 0x66, 0x2E, X64_S0X, (Eir2JitV128) { eir2_jit_f64_to_u64(-1023.0), 0 });
    size_t j_nan = emit_jcc32_hole(c, 0xAu);
    size_t j_lo = emit_jcc32_hole(c, 0x6u);
    x64_jit_sse_pool(c, 0x66, 0x2E, X64_S0X, (Eir2JitV128) { eir2_jit_f64_to_u64(1024.0), 0 });
    size_t j_hi = emit_jcc32_hole(c, 0x3u);

    x64_pxor_rr(&c->a, X64_S1X, X64_S1X);
    x64_round(&c->a, 0x0B, X64_S1X, X64_S0X, 0x9u);
    x64_sse_rr(&c->a, 0xF2, 0, 0x5C, X64_S0X, X64_S1X);
    x64_sse_rr(&c->a, 0xF2, 1, 0x2C, X64_S0G, X64_S1X);
    x64_alu_ri(&c->a, 1, 0, X64_S0G, 1023u);
    x64_shift_imm(&c->a, 1, 4, X64_S0G, 52u);
    emit_exp2_horner_body(c);
    x64_movq_x_g(&c->a, X64_S0X, X64_S0G);
    x64_sse_rr(&c->a, 0xF2, 0, 0x59, X64_S0X, X64_S2X);
    x64_e8(&c->a, 0xC3);

    if (c->a.oom || c->failed || x64_jit_patch_rel32(c, j_lo, c->a.len, j_lo + 4u, "exp2 stub branch") < 0) {
        return;
    }
    x64_pxor_rr(&c->a, X64_S0X, X64_S0X);
    x64_e8(&c->a, 0xC3);

    if (c->a.oom || c->failed || x64_jit_patch_rel32(c, j_hi, c->a.len, j_hi + 4u, "exp2 stub branch") < 0) {
        return;
    }
    x64_jit_sse_pool(c, 0xF2, 0x10, X64_S0X, (Eir2JitV128) { UINT64_C(0x7ff0000000000000), 0 });

    if (c->a.oom || c->failed || x64_jit_patch_rel32(c, j_nan, c->a.len, j_nan + 4u, "exp2 stub branch") < 0) {
        return;
    }
    x64_e8(&c->a, 0xC3);
}

/* ---- Zero-clobber sin.f64 / cos.f64 stub --------------------------------- */

static size_t emit_x64_sincos_cancel_check(X64Ctx* c, int* out_use_tls) {
    int64_t tls_off = 0;
    *out_use_tls = eir2_jit_rt_tls_cancel_offset(&tls_off);
    if (*out_use_tls) {
        x64_mov_r64_fs_disp32(&c->a, X64_S0G, (int32_t)tls_off);
        x64_test_rr(&c->a, 1, X64_S0G);
        size_t j_null = x64_jcc8(&c->a, 4u);
        x64_cmp_m32_imm8(&c->a, X64_S0G, 0u);
        size_t j_cold = emit_jcc32_hole(c, 5u);
        x64_patch_rel8(&c->a, j_null);
        return j_cold;
    }
    x64_mov_ri(&c->a, 1, X64_S0G, (uint64_t)(uintptr_t)eir2_jit_rt_cancel_armed_ptr());
    x64_cmp_m32_imm8(&c->a, X64_S0G, 0u);
    return emit_jcc32_hole(c, 5u);
}

static void stub_movups_rsp(X64Asm* a, int is_load, int reg, int32_t off) {
    if (is_load) {
        x64_movups_load_rsp(a, reg, off);
    } else {
        x64_movups_store_rsp(a, reg, off);
    }
}

static void emit_stub_caller_regs(X64Ctx* c, int is_load) {
    int32_t goff = 0;
    for (unsigned s = 0; s < X64_NINT_REG; s++) {
        if ((X64_SYSV_CALLER_INT_MASK >> s) & 1u) {
            x64_gpr_rsp(&c->a, 1, is_load ? 0x8B : 0x89, x64_int_slot[s], goff);
            goff += 8;
        }
    }
    for (unsigned i = 0; i < X64_NVEC_REG; i++) {
        stub_movups_rsp(&c->a, is_load, (int)i, 64 + (int32_t)(i * 16u));
    }
    stub_movups_rsp(&c->a, is_load, X64_S0X, 64 + (int32_t)(X64_NVEC_REG * 16u));
}

static void emit_x64_sincos_cancel_cold(X64Ctx* c, int use_tls, size_t j_cold, size_t resume_at) {
    if (c->a.oom || c->failed || x64_jit_patch_rel32(c, j_cold, c->a.len, j_cold + 4u, "sincos cancel branch") < 0) {
        return;
    }
    if (use_tls) {
        x64_adjust_rsp(&c->a, 1, 8u);
        x64_jit_emit_call_abs(c, (void*)eir2_jit_rt_cancel_abort);
        return;
    }
    const uint32_t frame = 280u;
    x64_adjust_rsp(&c->a, 1, frame);
    emit_stub_caller_regs(c, 0);
    x64_jit_emit_call_abs(c, (void*)eir2_jit_rt_check_cancel);
    emit_stub_caller_regs(c, 1);
    x64_adjust_rsp(&c->a, 0, frame);
    x64_e8(&c->a, 0xE9);
    size_t jmp_at = c->a.len;
    x64_e32(&c->a, 0);
    (void)x64_jit_patch_rel32(c, jmp_at, resume_at, jmp_at + 4u, "sincos cancel resume");
}

typedef struct {
    int reg;
    Eir2JitV128 val;
} X64StubSrc;

static X64StubSrc src_reg(int r) {
    return (X64StubSrc) { r, { 0, 0 } };
}

static X64StubSrc src_sc(unsigned cid) {
    return (X64StubSrc) { -1, { eir2_jit_sin_scalar_const(cid), 0 } };
}

static X64StubSrc src_v128(Eir2JitV128 v) {
    return (X64StubSrc) { -1, v };
}

static void stub_alu(X64Ctx* c, uint16_t pfx_opc, int dst, int lhs, X64StubSrc src) {
    uint8_t pfx = (uint8_t)(pfx_opc >> 8);
    uint8_t opc = (uint8_t)(pfx_opc & 0xffu);
    if (x64_jit_host_has_avx()) {
        int nds = lhs < 0 ? 0 : lhs;
        if (src.reg >= 0) {
            x64_vex_rr(&c->a, (X64VexOp) { pfx, 1, 0, opc }, dst, nds, src.reg);
        } else {
            x64_jit_vex_pool(c, pfx, opc, dst, nds, src.val);
        }
        return;
    }
    if (lhs >= 0 && dst != lhs) {
        x64_movaps_rr(&c->a, dst, lhs);
    }
    if (src.reg >= 0) {
        x64_sse_rr(&c->a, pfx, 0, opc, dst, src.reg);
    } else {
        x64_jit_sse_pool(c, pfx, opc, dst, src.val);
    }
}

static void stub_sub_from_const(X64Ctx* c, unsigned cid) {
    stub_alu(c, 0xF210u, X64_S1X, -1, src_sc(cid));
    if (x64_jit_host_has_avx()) {
        x64_vex_rr(&c->a, (X64VexOp) { 0xF2, 1, 0, 0x5C }, X64_S0X, X64_S1X, X64_S0X);
    } else {
        x64_sse_rr(&c->a, 0xF2, 0, 0x5C, X64_S1X, X64_S0X);
        x64_movaps_rr(&c->a, X64_S0X, X64_S1X);
    }
}

static void emit_x64_sin_reduce(X64Ctx* c) {
    Eir2JitV128 smask = { UINT64_C(0x8000000000000000), 0 };
    Eir2JitV128 half = { eir2_jit_f64_to_u64(0.5), 0 };
    stub_alu(c, 0xF259u, X64_S1X, X64_S0X, src_sc(EIR2_SIN_C_INV_2PI));
    stub_alu(c, 0x6654u, X64_S2X, X64_S1X, src_v128(smask));
    stub_alu(c, 0x6656u, X64_S2X, X64_S2X, src_v128(half));
    stub_alu(c, 0xF258u, X64_S1X, X64_S1X, src_reg(X64_S2X));
    if (x64_jit_host_has_avx()) {
        x64_vex_rr_imm(&c->a, (X64VexOp) { 0x66, 3, 0, 0x0B }, X64_S1X, X64_S1X, X64_S1X, 0xBu);
    } else {
        x64_round(&c->a, 0x0B, X64_S1X, X64_S1X, 0xBu);
    }
    stub_alu(c, 0xF259u, X64_S2X, X64_S1X, src_sc(EIR2_SIN_C_TWO_PI_HI));
    stub_alu(c, 0xF25Cu, X64_S0X, X64_S0X, src_reg(X64_S2X));
    stub_alu(c, 0xF259u, X64_S2X, X64_S1X, src_sc(EIR2_SIN_C_TWO_PI_LO));
    stub_alu(c, 0xF25Cu, X64_S0X, X64_S0X, src_reg(X64_S2X));

    stub_alu(c, 0x662Eu, X64_S0X, -1, src_sc(EIR2_SIN_C_HALF_PI));
    size_t j_lo = x64_jcc8(&c->a, 6u);
    stub_sub_from_const(c, EIR2_SIN_C_PI);
    size_t j_done = x64_jmp8(&c->a);
    x64_patch_rel8(&c->a, j_lo);
    stub_alu(c, 0xF210u, X64_S1X, -1, src_sc(EIR2_SIN_C_NEG_HALF_PI));
    stub_alu(c, 0x662Eu, X64_S1X, -1, src_reg(X64_S0X));
    size_t j_done2 = x64_jcc8(&c->a, 6u);
    stub_sub_from_const(c, EIR2_SIN_C_NEG_PI);
    x64_patch_rel8(&c->a, j_done);
    x64_patch_rel8(&c->a, j_done2);
}

static void emit_x64_sin_poly(X64Ctx* c) {
    Eir2JitV128 p[4];
    for (unsigned i = 0; i < 4u; i++) {
        eir2_jit_sin_coeff_pair(i, &p[i]);
    }
    stub_alu(c, 0xF259u, X64_S1X, X64_S0X, src_reg(X64_S0X));
    stub_alu(c, 0x6614u, X64_S1X, X64_S1X, src_reg(X64_S1X));
    stub_alu(c, 0xF259u, X64_S2X, X64_S1X, src_sc(EIR2_SIN_C_C9));
    stub_alu(c, 0xF258u, X64_S2X, X64_S2X, src_sc(EIR2_SIN_C_C8));
    stub_alu(c, 0x6614u, X64_S0X, X64_S0X, src_reg(X64_S2X));
    stub_alu(c, 0x6659u, X64_S2X, X64_S1X, src_v128(p[0]));
    stub_alu(c, 0x6658u, X64_S2X, X64_S2X, src_v128(p[1]));
    stub_alu(c, 0x6659u, X64_S3X, X64_S1X, src_v128(p[2]));
    stub_alu(c, 0x6658u, X64_S3X, X64_S3X, src_v128(p[3]));
    stub_alu(c, 0x6659u, X64_S1X, X64_S1X, src_reg(X64_S1X));
    stub_alu(c, 0x6659u, X64_S3X, X64_S3X, src_reg(X64_S1X));
    stub_alu(c, 0x6658u, X64_S2X, X64_S2X, src_reg(X64_S3X));
    stub_alu(c, 0x6659u, X64_S1X, X64_S1X, src_reg(X64_S1X));
    stub_alu(c, 0x6659u, X64_S3X, X64_S0X, src_reg(X64_S1X));
    stub_alu(c, 0x6658u, X64_S3X, X64_S3X, src_reg(X64_S2X));
    stub_alu(c, 0x6659u, X64_S3X, X64_S3X, src_reg(X64_S1X));
    stub_alu(c, 0x6615u, X64_S3X, X64_S3X, src_reg(X64_S3X));
    stub_alu(c, 0xF258u, X64_S2X, X64_S2X, src_reg(X64_S3X));
    stub_alu(c, 0xF259u, X64_S0X, X64_S0X, src_reg(X64_S2X));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_emit_sincos_stub(X64Ctx* c) {
    /* Zero-clobber scalar sin.f64 / cos.f64 stub matching eir_inline_sin_body:
     * input/output in X64_S0X (xmm14); touches only X64_S0X..S3X, X64_S0G (r11),
     * and RFLAGS; preserves all 12 EIR2 INT and 12 EIR2 VEC hardware slots. */
    if (c->math_stubs_used & X64_STUB_BIT(X64_STUB_COS)) {
        c->math_stub_off[X64_STUB_COS] = c->a.len;
        stub_alu(c, 0xF258u, X64_S0X, X64_S0X, src_sc(EIR2_SIN_C_HALF_PI));
    }
    c->math_stub_off[X64_STUB_SIN] = c->a.len;
    int use_tls = 0;
    size_t j_cold = emit_x64_sincos_cancel_check(c, &use_tls);
    size_t resume_at = c->a.len;
    emit_x64_sin_reduce(c);
    emit_x64_sin_poly(c);
    x64_e8(&c->a, 0xC3);
    emit_x64_sincos_cancel_cold(c, use_tls, j_cold, resume_at);
}
