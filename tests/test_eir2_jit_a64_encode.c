/*
 * test_eir2_jit_a64_encode.c — differential check of every hand-written
 * AArch64 / NEON instruction encoder in tools/ember_eir2_a64_asm.h against
 * llvm-mc (ADR 0008, issue #136).
 *
 * Self-skips cleanly when llvm-mc / llvm-objcopy are absent.
 */

#include "ember_eir2_a64_asm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static A64Asm A;
static int NMN;

#define MN_CAP 512
static const char* MN[MN_CAP];

static void mn(const char* text) {
    if (NMN >= MN_CAP) {
        fprintf(stderr, "FAIL: mnemonic table overflow (raise MN_CAP)\n");
        exit(1);
    }
    MN[NMN++] = text;
}

#define T(text, call) \
    do {              \
        mn(text);     \
        call;         \
    } while (0)

static void emit_shift32_and_bit_tests(A64Asm* a) {
    T("mov w8, w9", a64_lsl_imm32(a, 8, 9, 0));
    T("lsl w8, w9, #3", a64_lsl_imm32(a, 8, 9, 3));
    T("lsl w8, w9, #31", a64_lsl_imm32(a, 8, 9, 31));
    T("mov w10, w11", a64_lsr_imm32(a, 10, 11, 0));
    T("lsr w10, w11, #5", a64_lsr_imm32(a, 10, 11, 5));
    T("lsr w10, w11, #31", a64_lsr_imm32(a, 10, 11, 31));
    T("mov w12, w13", a64_asr_imm32(a, 12, 13, 0));
    T("asr w12, w13, #7", a64_asr_imm32(a, 12, 13, 7));
    T("asr w12, w13, #31", a64_asr_imm32(a, 12, 13, 31));
    T("tst w4, #1", a64_tst_bit0(a, 4));
    T("tst w19, #1", a64_tst_bit0(a, 19));
    T("mrs x16, tpidr_el0", a64_mrs_tpidr_el0(a, 16));
    T("mrs x0, tpidr_el0", a64_mrs_tpidr_el0(a, 0));
}

static void emit_all(void) {
    A64Asm* a = &A;

    /* --- moves / arithmetic immediates --- */
    T("movz x0, #5", a64_mov_wide(a, 1, 2, 0, 5, 0));
    T("movn x1, #3, lsl #16", a64_mov_wide(a, 1, 0, 1, 3, 1));
    T("movk x2, #7, lsl #32", a64_mov_wide(a, 1, 3, 2, 7, 2));
    T("movz w3, #9", a64_mov_wide(a, 0, 2, 3, 9, 0));
    T("add x4, x5, #17", a64_addsub_imm(a, 1, 0, 0, 4, 5, 17, 0));
    T("sub x6, x7, #4095", a64_addsub_imm(a, 1, 1, 0, 6, 7, 4095, 0));
    T("add x8, x9, #1, lsl #12", a64_addsub_imm(a, 1, 0, 0, 8, 9, 1, 1));
    T("cmp x10, #0", a64_addsub_imm(a, 1, 1, 1, A64_ZR, 10, 0, 0));
    T("add w11, w12, #3", a64_addsub_imm(a, 0, 0, 0, 11, 12, 3, 0));
    T("sub sp, sp, #2928", a64_addsub_imm(a, 1, 1, 0, A64_SP, A64_SP, 2928, 0));
    T("add sp, sp, #96", a64_addsub_imm(a, 1, 0, 0, A64_SP, A64_SP, 96, 0));
    T("sub sp, sp, x15", a64_addsub_sp_reg(a, 1, 15));
    T("add sp, sp, x15", a64_addsub_sp_reg(a, 0, 15));
    /* Multi-instruction large SP adjustment (>4095 bytes). */
    mn("sub sp, sp, #16, lsl #12");
    mn("sub sp, sp, #48");
    a64_adjust_sp(a, 1, 16u * 4096u + 48u, 15);
    /* Multi-word a64_mov_ri cases (movz+movk and movn+movk). */
    mn("movz x4, #0x5678");
    mn("movk x4, #0x1234, lsl #16");
    a64_mov_ri(a, 4, UINT64_C(0x12345678));
    mn("movz x5, #0x7788");
    mn("movk x5, #0x5566, lsl #16");
    mn("movk x5, #0x3344, lsl #32");
    mn("movk x5, #0x1122, lsl #48");
    a64_mov_ri(a, 5, UINT64_C(0x1122334455667788));
    mn("movn x6, #0x5678");
    mn("movk x6, #0xedcb, lsl #32");
    a64_mov_ri(a, 6, ~UINT64_C(0x0000123400005678));

    /* --- arithmetic / logical registers --- */
    T("add x0, x1, x2", a64_addsub_reg(a, 1, 0, 0, 0, 1, 2, 0, 0));
    T("sub x3, x4, x5", a64_addsub_reg(a, 1, 1, 0, 3, 4, 5, 0, 0));
    T("add w6, w7, w8", a64_addsub_reg(a, 0, 0, 0, 6, 7, 8, 0, 0));
    T("sub w9, w10, w11", a64_addsub_reg(a, 0, 1, 0, 9, 10, 11, 0, 0));
    T("cmp x12, x13", a64_addsub_reg(a, 1, 1, 1, A64_ZR, 12, 13, 0, 0));
    T("cmp w12, w13", a64_addsub_reg(a, 0, 1, 1, A64_ZR, 12, 13, 0, 0));
    T("add x16, x28, w14, uxtw", a64_add_uxtw(a, 16, 28, 14));
    T("add x27, x28, w19, uxtw", a64_add_uxtw(a, 27, 28, 19));
    T("subs x14, x14, #1", a64_addsub_imm(a, 1, 1, 1, 14, 14, 1, 0));
    T("and x0, x1, x2", a64_logic_reg(a, 1, 0, 0, 1, 2));
    T("orr x3, x4, x5", a64_logic_reg(a, 1, 1, 3, 4, 5));
    T("eor x6, x7, x8", a64_logic_reg(a, 1, 2, 6, 7, 8));
    T("ands x16, x17, x14", a64_logic_reg(a, 1, 3, 16, 17, 14));
    T("mov x19, x20", a64_mov_rr(a, 1, 19, 20));
    T("mov w21, w21", a64_mov_rr(a, 0, 21, 21));

    /* --- bitfield / shifts / mul / div / csel --- */
    T("ubfx x0, x1, #0, #8", a64_ubfx_w(a, 0, 1, 8));
    T("ubfx x2, x3, #0, #1", a64_ubfx_w(a, 2, 3, 1));
    T("sbfx x6, x7, #0, #16", a64_sbfx_w(a, 6, 7, 16));
    T("lsl x8, x9, #3", a64_lsl_imm(a, 8, 9, 3));
    T("lsr x10, x11, #5", a64_lsr_imm(a, 10, 11, 5));
    T("asr x12, x13, #7", a64_asr_imm(a, 12, 13, 7));
    emit_shift32_and_bit_tests(a);
    T("lsl x0, x1, x2", a64_shiftv(a, 1, 0, 1, 2, 0));
    T("lsr w3, w4, w5", a64_shiftv(a, 0, 3, 4, 5, 1));
    T("asr x6, x7, x8", a64_shiftv(a, 1, 6, 7, 8, 2));
    T("mul x0, x1, x2", a64_madd(a, 1, 0, 1, 2, A64_ZR, 0));
    T("mul w3, w4, w5", a64_madd(a, 0, 3, 4, 5, A64_ZR, 0));
    T("msub x6, x7, x8, x9", a64_madd(a, 1, 6, 7, 8, 9, 1));
    T("udiv x0, x1, x2", a64_divr(a, 1, 0, 1, 2, 0));
    T("sdiv x3, x4, x5", a64_divr(a, 1, 3, 4, 5, 1));
    T("csel x0, x1, x2, ne", a64_csel(a, 1, 0, 1, 2, A64_CC_NE, 0));
    T("csel x3, x4, xzr, lo", a64_csel(a, 1, 3, 4, A64_ZR, A64_CC_LO, 0));
    T("cset x5, mi", a64_cset(a, 5, A64_CC_MI));
    T("cset x6, ge", a64_cset(a, 6, A64_CC_GE));

    /* --- branches / traps / FPCR --- */
    T("b .+12", a64_e32(a, a64_enc_b(3)));
    T("b .-8", a64_e32(a, a64_enc_b(-2)));
    T("bl .+16", a64_e32(a, a64_enc_bl(4)));
    T("b.eq .+8", a64_e32(a, a64_enc_bcond(2, A64_CC_EQ)));
    T("b.lo .+8", a64_e32(a, a64_enc_bcond(2, A64_CC_LO)));
    T("b.hs .+8", a64_e32(a, a64_enc_bcond(2, A64_CC_HS)));
    T("cbz x17, .+8", a64_e32(a, a64_enc_cbz(1, 0, 17, 2)));
    T("cbnz x15, .-4", a64_e32(a, a64_enc_cbz(1, 1, 15, -1)));
    T("blr x16", a64_blr(a, 16));
    T("br x16", a64_br(a, 16));
    T("ret", a64_ret(a));
    T("brk #0", a64_brk(a, 0));
    T("adrp x17, #0x4000", a64_e32(a, a64_enc_adrp(17, 4)));
    T("adrp x16, #-0x2000", a64_e32(a, a64_enc_adrp(16, -2)));
    T("ldrsw x16, [x17, x16, lsl #2]", a64_ldrsw_reg_lsl2(a, 16, 17, 16));
    T("mrs x16, fpcr", a64_mrs_fpcr(a, 16));
    T("msr fpcr, x16", a64_msr_fpcr(a, 16));

    /* --- load / store (SP, large-frame SP, UXTW, post-index, literal) --- */
    T("ldr x19, [sp, #16]", a64_ldst_sp(a, 3, 0, 1, 8u, 19, 16, 15));
    T("str x27, [sp, #2920]", a64_ldst_sp(a, 3, 0, 0, 8u, 27, 2920, 15));
    /* Large-frame SP offset past scaled imm12 (8 * 4096 = 32768). */
    mn("add x15, sp, #10, lsl #12");
    mn("ldr x16, [x15, #24]");
    a64_ldst_sp(a, 3, 0, 1, 8u, 16, 10 * 4096 + 24, 15);
    /* Unaligned / >16 MiB SP offset fallback (mov_ri + add tmp, sp, tmp, uxtx + ldr [tmp]). */
    mn("movz x15, #0x1004");
    mn("add x15, sp, x15, uxtx");
    mn("ldr x16, [x15]");
    a64_ldst_sp(a, 3, 0, 1, 8u, 16, 0x1004, 15);
    mn("movz x15, #0x0010");
    mn("movk x15, #0x0100, lsl #16");
    mn("add x15, sp, x15, uxtx");
    mn("ldr q17, [x15]");
    a64_ldst_sp(a, 0, 1, 3, 16u, 17, 0x01000010, 15);
    T("ldr q27, [sp, #880]", a64_ldst_sp(a, 0, 1, 3, 16u, 27, 880, 15));
    T("str q28, [sp, #624]", a64_ldst_sp(a, 0, 1, 2, 16u, 28, 624, 15));
    T("ldr x0, [x28, w14, uxtw]", a64_ldst_reg_uxtw(a, 3, 0, 1, 0, 28, 14));
    T("ldr w1, [x28, w19, uxtw]", a64_ldst_reg_uxtw(a, 2, 0, 1, 1, 28, 19));
    T("ldrh w2, [x28, w14, uxtw]", a64_ldst_reg_uxtw(a, 1, 0, 1, 2, 28, 14));
    T("ldrb w3, [x28, w14, uxtw]", a64_ldst_reg_uxtw(a, 0, 0, 1, 3, 28, 14));
    T("str x4, [x28, w14, uxtw]", a64_ldst_reg_uxtw(a, 3, 0, 0, 4, 28, 14));
    T("ldr q20, [x28, w14, uxtw]", a64_ldst_reg_uxtw(a, 0, 1, 3, 20, 28, 14));
    T("str q21, [x28, w14, uxtw]", a64_ldst_reg_uxtw(a, 0, 1, 2, 21, 28, 14));
    T("ldr d22, [x28, w14, uxtw]", a64_ldst_reg_uxtw(a, 3, 1, 1, 22, 28, 14));
    T("str s23, [x28, w14, uxtw]", a64_ldst_reg_uxtw(a, 2, 1, 0, 23, 28, 14));
    T("str x17, [x16], #8", a64_ldst_post(a, 3, 0, 0, 17, 16, 8));
    T("ldr s0, .+16", a64_e32(a, a64_enc_ldr_lit(0, 1, 0, 4)));
    T("ldr d1, .+32", a64_e32(a, a64_enc_ldr_lit(1, 1, 1, 8)));
    T("ldr q28, .-16", a64_e32(a, a64_enc_ldr_lit(2, 1, 28, -4)));

    /* --- scalar FP --- */
    T("fadd d0, d1, d2", a64_fp2(a, A64_FP_D, A64_FP2_FADD, 0, 1, 2));
    T("fsub s3, s4, s5", a64_fp2(a, A64_FP_S, A64_FP2_FSUB, 3, 4, 5));
    T("fmul d20, d21, d22", a64_fp2(a, A64_FP_D, A64_FP2_FMUL, 20, 21, 22));
    T("fdiv s23, s24, s25", a64_fp2(a, A64_FP_S, A64_FP2_FDIV, 23, 24, 25));
    T("fmov d0, d1", a64_fp1(a, A64_FP_D, A64_FP1_FMOV, 0, 1));
    T("fabs d2, d3", a64_fp1(a, A64_FP_D, A64_FP1_FABS, 2, 3));
    T("fneg s4, s5", a64_fp1(a, A64_FP_S, A64_FP1_FNEG, 4, 5));
    T("fsqrt d6, d7", a64_fp1(a, A64_FP_D, A64_FP1_FSQRT, 6, 7));
    T("fcvt s0, d1", a64_fp1(a, A64_FP_D, A64_FP1_FCVT_S, 0, 1));
    T("fcvt d2, s3", a64_fp1(a, A64_FP_S, A64_FP1_FCVT_D, 2, 3));
    T("frintm d0, d1", a64_fp1(a, A64_FP_D, A64_FP1_FRINTM, 0, 1));
    T("frintp d2, d3", a64_fp1(a, A64_FP_D, A64_FP1_FRINTP, 2, 3));
    T("frintz d4, d5", a64_fp1(a, A64_FP_D, A64_FP1_FRINTZ, 4, 5));
    T("frinti d6, d7", a64_fp1(a, A64_FP_D, A64_FP1_FRINTI, 6, 7));
    T("fcmp d10, d11", a64_fcmp_rr(a, A64_FP_D, 10, 11));
    T("fcmp d12, #0.0", a64_fcmp_zero(a, A64_FP_D, 12));
    T("fcmp s13, #0.0", a64_fcmp_zero(a, A64_FP_S, 13));
    T("fcsel d0, d1, d2, mi", a64_fcsel(a, A64_FP_D, 0, 1, 2, A64_CC_MI));
    T("fcsel s3, s4, s5, gt", a64_fcsel(a, A64_FP_S, 3, 4, 5, A64_CC_GT));
    T("scvtf d0, x19", a64_fpint(a, 1, A64_FP_D, 0, 2, 0, 19));
    T("ucvtf s2, x20", a64_fpint(a, 1, A64_FP_S, 0, 3, 2, 20));
    T("fcvtzs x21, d5", a64_fpint(a, 1, A64_FP_D, 3, 0, 21, 5));
    T("fcvtzu w22, d6", a64_fpint(a, 0, A64_FP_D, 3, 1, 22, 6));
    T("fmov d8, x9", a64_fmov_x_to_d(a, 8, 9));
    T("fmov x10, d11", a64_fmov_d_to_x(a, 10, 11));
    T("fmov s12, w13", a64_fmov_w_to_s(a, 12, 13));
    T("fmov w14, s15", a64_fmov_s_to_w(a, 14, 15));

    /* --- NEON lane ops, permutes, integer/FP SIMD --- */
    T("ins v20.s[2], v21.s[0]", a64_ins_elt(a, 32u, 20, 2, 21, 0));
    T("ins v22.d[1], v23.d[0]", a64_ins_elt(a, 64u, 22, 1, 23, 0));
    T("ins v24.s[3], w19", a64_ins_gpr(a, 32u, 24, 3, 19));
    T("ins v25.d[1], x20", a64_ins_gpr(a, 64u, 25, 1, 20));
    T("umov w16, v26.s[3]", a64_umov(a, 32u, 16, 26, 3));
    T("umov x17, v27.d[1]", a64_umov(a, 64u, 17, 27, 1));
    T("dup s28, v26.s[2]", a64_dup_scalar(a, 32u, 28, 26, 2));
    T("dup d29, v27.d[1]", a64_dup_scalar(a, 64u, 29, 27, 1));
    T("dup v0.4s, v1.s[3]", a64_vdup_elt(a, 1, 32u, 0, 1, 3));
    T("dup v2.2d, v3.d[1]", a64_vdup_elt(a, 1, 64u, 2, 3, 1));
    T("dup v4.2s, v5.s[1]", a64_vdup_elt(a, 0, 32u, 4, 5, 1));
    T("tbl v27.16b, {v28.16b}, v30.16b", a64_vtbl(a, 0, 27, 28, 30));
    T("tbl v27.16b, {v28.16b, v29.16b}, v30.16b", a64_vtbl(a, 1, 27, 28, 30));
    T("ext v0.16b, v1.16b, v2.16b, #8", a64_vext(a, 1, 0, 1, 2, 8));
    T("ext v3.8b, v4.8b, v5.8b, #4", a64_vext(a, 0, 3, 4, 5, 4));
    T("zip1 v0.4s, v1.4s, v2.4s", a64_vperm(a, 1, 2, A64_PERM_ZIP1, 0, 1, 2));
    T("uzp1 v3.4s, v4.4s, v4.4s", a64_vperm(a, 1, 2, A64_PERM_UZP1, 3, 4, 4));
    T("trn2 v5.2d, v6.2d, v7.2d", a64_vperm(a, 1, 3, A64_PERM_TRN2, 5, 6, 7));
    T("rev64 v8.4s, v9.4s", a64_vrev(a, 1, 2, 0, 0, 8, 9));
    T("add v0.4s, v1.4s, v2.4s", a64_vadd(a, 1, 2, 0, 1, 2));
    T("add v3.2d, v4.2d, v5.2d", a64_vadd(a, 1, 3, 3, 4, 5));
    T("sub v6.4s, v7.4s, v8.4s", a64_vsub(a, 1, 2, 6, 7, 8));
    T("sub v9.2d, v10.2d, v11.2d", a64_vsub(a, 1, 3, 9, 10, 11));
    T("mul v12.4s, v13.4s, v14.4s", a64_vmul_4s(a, 12, 13, 14));
    T("cmeq v0.4s, v1.4s, v2.4s", a64_simd3(a, 1, A64_VCM_EQ_U, 2, A64_VCM_EQ_OPC, 0, 1, 2));
    T("cmeq v3.2d, v4.2d, v5.2d", a64_simd3(a, 1, A64_VCM_EQ_U, 3, A64_VCM_EQ_OPC, 3, 4, 5));
    T("cmgt v6.4s, v7.4s, v8.4s", a64_simd3(a, 1, A64_VCM_GT_U, 2, A64_VCM_GT_OPC, 6, 7, 8));
    T("cmge v9.2d, v10.2d, v11.2d", a64_simd3(a, 1, A64_VCM_GE_U, 3, A64_VCM_GE_OPC, 9, 10, 11));
    T("cmhi v12.4s, v13.4s, v14.4s", a64_simd3(a, 1, A64_VCM_HI_U, 2, A64_VCM_HI_OPC, 12, 13, 14));
    T("cmhs v15.2d, v16.2d, v17.2d", a64_simd3(a, 1, A64_VCM_HS_U, 3, A64_VCM_HS_OPC, 15, 16, 17));
    T("fadd v0.4s, v1.4s, v2.4s", a64_vfadd(a, 1, 0, 0, 1, 2));
    T("fadd v3.2d, v4.2d, v5.2d", a64_vfadd(a, 1, 1, 3, 4, 5));
    T("fadd v6.2s, v7.2s, v8.2s", a64_vfadd(a, 0, 0, 6, 7, 8));
    T("fsub v0.4s, v1.4s, v2.4s", a64_vfsub(a, 1, 0, 0, 1, 2));
    T("fsub v3.2d, v4.2d, v5.2d", a64_vfsub(a, 1, 1, 3, 4, 5));
    T("fsub v6.2s, v7.2s, v8.2s", a64_vfsub(a, 0, 0, 6, 7, 8));
    T("fmul v9.4s, v10.4s, v11.4s", a64_vfmul(a, 1, 0, 9, 10, 11));
    T("fmul v12.2d, v13.2d, v14.2d", a64_vfmul(a, 1, 1, 12, 13, 14));
    T("fmul v15.2s, v16.2s, v17.2s", a64_vfmul(a, 0, 0, 15, 16, 17));
    T("fdiv v18.4s, v19.4s, v20.4s", a64_vfdiv(a, 1, 0, 18, 19, 20));
    T("fdiv v21.2d, v22.2d, v23.2d", a64_vfdiv(a, 1, 1, 21, 22, 23));
    T("fdiv v24.2s, v25.2s, v26.2s", a64_vfdiv(a, 0, 0, 24, 25, 26));
    T("fcmeq v0.4s, v1.4s, v2.4s", a64_vfcmeq(a, 1, 0, 0, 1, 2));
    T("fcmeq v3.2d, v4.2d, v5.2d", a64_vfcmeq(a, 1, 1, 3, 4, 5));
    T("fcmeq v6.2s, v7.2s, v8.2s", a64_vfcmeq(a, 0, 0, 6, 7, 8));
    T("fcmge v9.4s, v10.4s, v11.4s", a64_vfcmge(a, 1, 0, 9, 10, 11));
    T("fcmge v12.2d, v13.2d, v14.2d", a64_vfcmge(a, 1, 1, 12, 13, 14));
    T("fcmge v15.2s, v16.2s, v17.2s", a64_vfcmge(a, 0, 0, 15, 16, 17));
    T("fcmgt v18.4s, v19.4s, v20.4s", a64_vfcmgt(a, 1, 0, 18, 19, 20));
    T("fcmgt v21.2d, v22.2d, v23.2d", a64_vfcmgt(a, 1, 1, 21, 22, 23));
    T("fcmgt v24.2s, v25.2s, v26.2s", a64_vfcmgt(a, 0, 0, 24, 25, 26));
    T("and v0.16b, v1.16b, v2.16b", a64_vand(a, 1, 0, 1, 2));
    T("and v3.8b, v4.8b, v5.8b", a64_vand(a, 0, 3, 4, 5));
    T("orr v6.16b, v7.16b, v8.16b", a64_vorr(a, 1, 6, 7, 8));
    T("orr v9.8b, v10.8b, v11.8b", a64_vorr(a, 0, 9, 10, 11));
    T("eor v12.16b, v13.16b, v14.16b", a64_veor(a, 1, 12, 13, 14));
    T("eor v15.8b, v16.8b, v17.8b", a64_veor(a, 0, 15, 16, 17));
    T("frintm v0.4s, v1.4s", a64_simd2(a, 1, A64_VFRINTM_U, A64_VFRINTM_SZHI | 0, A64_VFRINTM_OPC, 0, 1));
    T("frintm v2.2d, v3.2d", a64_simd2(a, 1, A64_VFRINTM_U, A64_VFRINTM_SZHI | 1, A64_VFRINTM_OPC, 2, 3));
    T("frintm v4.2s, v5.2s", a64_simd2(a, 0, A64_VFRINTM_U, A64_VFRINTM_SZHI | 0, A64_VFRINTM_OPC, 4, 5));
    T("frintp v6.4s, v7.4s", a64_simd2(a, 1, A64_VFRINTP_U, A64_VFRINTP_SZHI | 0, A64_VFRINTP_OPC, 6, 7));
    T("frintp v8.2d, v9.2d", a64_simd2(a, 1, A64_VFRINTP_U, A64_VFRINTP_SZHI | 1, A64_VFRINTP_OPC, 8, 9));
    T("frintp v10.2s, v11.2s", a64_simd2(a, 0, A64_VFRINTP_U, A64_VFRINTP_SZHI | 0, A64_VFRINTP_OPC, 10, 11));
    T("frintz v12.4s, v13.4s", a64_simd2(a, 1, A64_VFRINTZ_U, A64_VFRINTZ_SZHI | 0, A64_VFRINTZ_OPC, 12, 13));
    T("frintz v14.2d, v15.2d", a64_simd2(a, 1, A64_VFRINTZ_U, A64_VFRINTZ_SZHI | 1, A64_VFRINTZ_OPC, 14, 15));
    T("frintz v16.2s, v17.2s", a64_simd2(a, 0, A64_VFRINTZ_U, A64_VFRINTZ_SZHI | 0, A64_VFRINTZ_OPC, 16, 17));
    T("frinti v18.4s, v19.4s", a64_simd2(a, 1, A64_VFRINTI_U, A64_VFRINTI_SZHI | 0, A64_VFRINTI_OPC, 18, 19));
    T("frinti v20.2d, v21.2d", a64_simd2(a, 1, A64_VFRINTI_U, A64_VFRINTI_SZHI | 1, A64_VFRINTI_OPC, 20, 21));
    T("frinti v22.2s, v23.2s", a64_simd2(a, 0, A64_VFRINTI_U, A64_VFRINTI_SZHI | 0, A64_VFRINTI_OPC, 22, 23));
    T("scvtf v0.4s, v1.4s", a64_vscvtf(a, 1, 0, 0, 1));
    T("scvtf v2.2d, v3.2d", a64_vscvtf(a, 1, 1, 2, 3));
    T("ucvtf v4.4s, v5.4s", a64_vucvtf(a, 1, 0, 4, 5));
    T("ucvtf v6.2d, v7.2d", a64_vucvtf(a, 1, 1, 6, 7));
    T("fcvtzs v8.4s, v9.4s", a64_vfcvtzs(a, 1, 0, 8, 9));
    T("fcvtzs v10.2d, v11.2d", a64_vfcvtzs(a, 1, 1, 10, 11));
    T("fcvtzu v12.4s, v13.4s", a64_vfcvtzu(a, 1, 0, 12, 13));
    T("fcvtzu v14.2d, v15.2d", a64_vfcvtzu(a, 1, 1, 14, 15));
    T("fcvtn v0.2s, v1.2d", a64_vfcvtn_2s(a, 0, 1));
    T("fcvtl v2.2d, v3.2s", a64_vfcvtl_2d(a, 2, 3));
    T("fneg v4.4s, v5.4s", a64_vfneg(a, 1, 0, 4, 5));
    T("fabs v6.2d, v7.2d", a64_vfabs(a, 1, 1, 6, 7));
    T("fsqrt v8.4s, v9.4s", a64_vfsqrt(a, 1, 0, 8, 9));
    T("bsl v28.16b, v29.16b, v30.16b", a64_vbsl(a, 1, 28, 29, 30));
    T("bit v0.8b, v1.8b, v2.8b", a64_vbit(a, 0, 0, 1, 2));
    T("bif v3.16b, v4.16b, v5.16b", a64_vbif(a, 1, 3, 4, 5));
    T("mov v0.16b, v27.16b", a64_vmov(a, 1, 0, 27));
    T("mov v0.8b, v27.8b", a64_vmov(a, 0, 0, 27));
    T("eor v28.16b, v28.16b, v28.16b", a64_vzero(a, 28));
    T("not v29.16b, v30.16b", a64_vnot(a, 1, 29, 30));

    /* --- hole + patch round-trip --- */
    {
        mn("b.ne .+12");
        size_t h = a64_hole(a);
        T("nop", a64_e32(a, 0xD503201Fu));
        T("nop", a64_e32(a, 0xD503201Fu));
        a64_patch_bcond(a, h, A64_CC_NE);
    }
    {
        mn("cbz x17, .+8");
        size_t h = a64_hole(a);
        T("nop", a64_e32(a, 0xD503201Fu));
        a64_patch_cbz(a, h, 1, 0, 17);
    }
}

static void emit_opt_enc(A64Asm* a) {
    T("shl v0.4s, v1.4s, #3", a64_vshl_imm(a, 32, 0, 1, 3));
    T("shl v2.2d, v3.2d, #17", a64_vshl_imm(a, 64, 2, 3, 17));
    T("ushr v4.4s, v5.4s, #5", a64_vushr_imm(a, 32, 4, 5, 5));
    T("ushr v6.2d, v7.2d, #63", a64_vushr_imm(a, 64, 6, 7, 63));
    T("sshr v8.4s, v9.4s, #31", a64_vsshr_imm(a, 32, 8, 9, 31));
    T("sshr v10.2d, v11.2d, #63", a64_vsshr_imm(a, 64, 10, 11, 63));
    T("stp x19, x20, [sp]", a64_ldp_stp64_sp(a, 0, 0, 19, 20, 0));
    T("ldp x29, x30, [sp, #0x50]", a64_ldp_stp64_sp(a, 0, 1, 29, 30, 80));
    T("stp d8, d9, [sp, #0x60]", a64_ldp_stp64_sp(a, 1, 0, 8, 9, 96));
    T("ldp d14, d15, [sp, #0x90]", a64_ldp_stp64_sp(a, 1, 1, 14, 15, 144));
    T("tbz w16, #0, .+16", a64_e32(a, a64_enc_tbz0(0, 16, 4)));
    T("tbnz w19, #0, .-8", a64_e32(a, a64_enc_tbz0(1, 19, -2)));
    T("stp q0, q1, [sp]", a64_ldp_stp128_sp(a, 0, 0, 1, 0));
    T("ldp q0, q1, [sp]", a64_ldp_stp128_sp(a, 1, 0, 1, 0));
    T("stp q26, q27, [sp, #0x3f0]", a64_ldp_stp128_sp(a, 0, 26, 27, 1008));
    T("ldp q26, q27, [sp, #0x3f0]", a64_ldp_stp128_sp(a, 1, 26, 27, 1008));
    T("fmov s0, #1.0", a64_fmov_imm(a, A64_FP_S, 0, 0x70));
    T("fmov d1, #-0.5", a64_fmov_imm(a, A64_FP_D, 1, 0xE0));
    T("fmov s2, #16.0", a64_fmov_imm(a, A64_FP_S, 2, 0x30));
    T("fmov d3, #0.125", a64_fmov_imm(a, A64_FP_D, 3, 0x40));
    T("frinta s4, s5", a64_fp1(a, A64_FP_S, A64_FP1_FRINTA, 4, 5));
    T("frinta d6, d7", a64_fp1(a, A64_FP_D, A64_FP1_FRINTA, 6, 7));
    T("frinta v0.4s, v1.4s", a64_simd2(a, 1, A64_VFRINTA_U, A64_VFRINTA_SZHI | 0, A64_VFRINTA_OPC, 0, 1));
    T("frinta v2.2d, v3.2d", a64_simd2(a, 1, A64_VFRINTA_U, A64_VFRINTA_SZHI | 1, A64_VFRINTA_OPC, 2, 3));
    T("frinta v4.2s, v5.2s", a64_simd2(a, 0, A64_VFRINTA_U, A64_VFRINTA_SZHI | 0, A64_VFRINTA_OPC, 4, 5));
    T("scvtf s0, w1", a64_fpint(a, 0, A64_FP_S, 0, 2, 0, 1));
    T("ucvtf d2, w3", a64_fpint(a, 0, A64_FP_D, 0, 3, 2, 3));
    T("fmaxnm s0, s1, s2", a64_fp2(a, A64_FP_S, A64_FP2_FMAXNM, 0, 1, 2));
    T("fminnm d3, d4, d5", a64_fp2(a, A64_FP_D, A64_FP2_FMINNM, 3, 4, 5));
    T("fmadd s0, s1, s2, s3", a64_fmadd(a, A64_FP_S, 0, 1, 2, 3));
    T("fmadd d4, d5, d6, d7", a64_fmadd(a, A64_FP_D, 4, 5, 6, 7));
    T("fmla v0.2s, v1.2s, v2.2s", a64_vfmla(a, 0, 0, 0, 1, 2));
    T("fmla v3.4s, v4.4s, v5.4s", a64_vfmla(a, 1, 0, 3, 4, 5));
    T("fmla v6.2d, v7.2d, v8.2d", a64_vfmla(a, 1, 1, 6, 7, 8));
    T("fmaxnm v0.2s, v1.2s, v2.2s", a64_vfmaxnm(a, 0, 0, 0, 1, 2));
    T("fmaxnm v3.4s, v4.4s, v5.4s", a64_vfmaxnm(a, 1, 0, 3, 4, 5));
    T("fmaxnm v6.2d, v7.2d, v8.2d", a64_vfmaxnm(a, 1, 1, 6, 7, 8));
    T("fminnm v0.2s, v1.2s, v2.2s", a64_vfminnm(a, 0, 0, 0, 1, 2));
    T("fminnm v3.4s, v4.4s, v5.4s", a64_vfminnm(a, 1, 0, 3, 4, 5));
    T("fminnm v6.2d, v7.2d, v8.2d", a64_vfminnm(a, 1, 1, 6, 7, 8));
}

static void emit_peephole_enc(A64Asm* a) {
    T("cmn x10, #1", a64_addsub_imm(a, 1, 0, 1, A64_ZR, 10, 1, 0));
    T("cmn w11, #4095", a64_addsub_imm(a, 0, 0, 1, A64_ZR, 11, 4095, 0));
    T("cmn x12, #1, lsl #12", a64_addsub_imm(a, 1, 0, 1, A64_ZR, 12, 1, 1));
    T("cmn w13, #4095, lsl #12", a64_addsub_imm(a, 0, 0, 1, A64_ZR, 13, 4095, 1));
    T("csel w0, w1, wzr, eq", a64_csel(a, 0, 0, 1, A64_ZR, A64_CC_EQ, 0));
    T("cbz w19, .+12", a64_e32(a, a64_enc_cbz(0, 0, 19, 3)));
    T("cbnz w20, .-8", a64_e32(a, a64_enc_cbz(0, 1, 20, -2)));
    uint32_t enc = 0;
    a64_try_encode_bitmask_imm(0xffu, 0, &enc);
    T("and w0, w1, #0xff", a64_logic_imm(a, 0, 0, 0, 1, enc));
    a64_try_encode_bitmask_imm(0x80000001u, 0, &enc);
    T("orr w2, w3, #0x80000001", a64_logic_imm(a, 0, 1, 2, 3, enc));
    a64_try_encode_bitmask_imm(0x0f0f0f0fu, 0, &enc);
    T("eor w4, w5, #0x0f0f0f0f", a64_logic_imm(a, 0, 2, 4, 5, enc));
    a64_try_encode_bitmask_imm(0x55555555u, 0, &enc);
    T("and w6, w7, #0x55555555", a64_logic_imm(a, 0, 0, 6, 7, enc));
    a64_try_encode_bitmask_imm(UINT64_C(0xffffffffffffff00), 1, &enc);
    T("and x8, x9, #0xffffffffffffff00", a64_logic_imm(a, 1, 0, 8, 9, enc));
    a64_try_encode_bitmask_imm(UINT64_C(0x8000000000000001), 1, &enc);
    T("orr x10, x11, #0x8000000000000001", a64_logic_imm(a, 1, 1, 10, 11, enc));
    a64_try_encode_bitmask_imm(UINT64_C(0x5555555555555555), 1, &enc);
    T("eor x12, x13, #0x5555555555555555", a64_logic_imm(a, 1, 2, 12, 13, enc));
    a64_try_encode_bitmask_imm(UINT64_C(0x00ff00ff00ff00ff), 1, &enc);
    T("and x14, x15, #0x00ff00ff00ff00ff", a64_logic_imm(a, 1, 0, 14, 15, enc));
    a64_try_encode_bitmask_imm(UINT64_C(0x7fffffff), 1, &enc);
    T("and x19, x20, #0x7fffffff", a64_logic_imm(a, 1, 0, 19, 20, enc));
    T("ldurb w0, [x4, #3]", a64_ldst_simm9(a, a64_ldst_mode(0, 0, 1), 0, 4, 3));
    T("sturb w1, [x4, #255]", a64_ldst_simm9(a, a64_ldst_mode(0, 0, 0), 1, 4, 255));
    T("ldurh w2, [x5, #1]", a64_ldst_simm9(a, a64_ldst_mode(1, 0, 1), 2, 5, 1));
    T("sturh w3, [x5, #-1]", a64_ldst_simm9(a, a64_ldst_mode(1, 0, 0), 3, 5, -1));
    T("ldur w4, [x6, #2]", a64_ldst_simm9(a, a64_ldst_mode(2, 0, 1), 4, 6, 2));
    T("stur w5, [x6, #-256]", a64_ldst_simm9(a, a64_ldst_mode(2, 0, 0), 5, 6, -256));
    T("ldur x6, [x7, #5]", a64_ldst_simm9(a, a64_ldst_mode(3, 0, 1), 6, 7, 5));
    T("stur x7, [x7, #7]", a64_ldst_simm9(a, a64_ldst_mode(3, 0, 0), 7, 7, 7));
    T("ldur s8, [x9, #2]", a64_ldst_simm9(a, a64_ldst_mode(2, 1, 1), 8, 9, 2));
    T("stur s9, [x9, #6]", a64_ldst_simm9(a, a64_ldst_mode(2, 1, 0), 9, 9, 6));
    T("ldur d10, [x11, #3]", a64_ldst_simm9(a, a64_ldst_mode(3, 1, 1), 10, 11, 3));
    T("stur d11, [x11, #254]", a64_ldst_simm9(a, a64_ldst_mode(3, 1, 0), 11, 11, 254));
    T("ldur q12, [x13, #4]", a64_ldst_simm9(a, a64_ldst_mode(0, 1, 3), 12, 13, 4));
    T("stur q13, [x13, #12]", a64_ldst_simm9(a, a64_ldst_mode(0, 1, 2), 13, 13, 12));
}

static uint64_t ref_decode_bitmask(uint32_t N, uint32_t immr, uint32_t imms, int sf) {
    unsigned len = 0;
    uint32_t combined = (N << 6) | ((~imms) & 0x3fu);
    for (unsigned b = 6; b > 0; b--) {
        if ((combined >> b) & 1u) {
            len = b;
            break;
        }
    }
    unsigned esize = 1u << len;
    unsigned levels = esize - 1u;
    unsigned s = imms & levels;
    unsigned r = immr & levels;
    uint64_t elem_mask = (esize == 64u) ? ~UINT64_C(0) : ((UINT64_C(1) << esize) - 1u);
    uint64_t welem = (UINT64_C(1) << (s + 1u)) - 1u;
    uint64_t rot = (r == 0u) ? welem : (((welem >> r) | (welem << (esize - r))) & elem_mask);
    uint64_t out = rot;
    for (unsigned sh = esize; sh < (sf ? 64u : 32u); sh *= 2u) {
        out |= out << sh;
    }
    return out;
}

static int bitmask_verify_esize(int sf, unsigned esize, unsigned* out_count) {
    uint32_t N = (esize == 64u) ? 1u : 0u;
    uint32_t imms_hi = (~(esize * 2u - 1u)) & 0x3fu;
    for (unsigned ones = 1u; ones < esize; ones++) {
        uint32_t imms = imms_hi | (ones - 1u);
        for (unsigned r = 0u; r < esize; r++) {
            uint64_t val = ref_decode_bitmask(N, r, imms, sf);
            uint32_t want = (N << 12) | (r << 6) | imms;
            uint32_t got = 0;
            if (!a64_try_encode_bitmask_imm(val, sf, &got) || got != want) {
                fprintf(stderr, "FAIL: bitmask sf=%d esize=%u ones=%u r=%u val=0x%016llx want=0x%x got=0x%x\n", sf,
                        esize, ones, r, (unsigned long long)val, want, got);
                return 0;
            }
            (*out_count)++;
        }
    }
    return 1;
}

static int bitmask_reject_list(const uint64_t* vals, size_t n, int sf) {
    for (size_t i = 0; i < n; i++) {
        uint32_t enc = 0;
        if (a64_try_encode_bitmask_imm(vals[i], sf, &enc)) {
            fprintf(stderr, "FAIL: bad sf=%d 0x%016llx wrongly encoded as 0x%x\n", sf, (unsigned long long)vals[i], enc);
            return 0;
        }
    }
    return 1;
}

static int bitmask_imm_exhaustive_pass(void) {
    static const unsigned k_sizes[6] = { 2u, 4u, 8u, 16u, 32u, 64u };
    unsigned counts[2] = { 0u, 0u };
    for (int sf = 0; sf <= 1; sf++) {
        for (unsigned si = 0; si < (sf ? 6u : 5u); si++) {
            if (!bitmask_verify_esize(sf, k_sizes[si], &counts[sf])) {
                return 0;
            }
        }
    }
    if (counts[0] != 1302u || counts[1] != 5334u) {
        fprintf(stderr, "FAIL: unexpected bitmask count32=%u count64=%u\n", counts[0], counts[1]);
        return 0;
    }
    static const uint64_t k_bad32[] = { 0u, 0xffffffffu, 0x5u, 0x101u, 0x12345678u, 0x80000005u, 0x00ff0100u };
    static const uint64_t k_bad64[] = {
        UINT64_C(0),
        ~UINT64_C(0),
        UINT64_C(0x5),
        UINT64_C(0x101),
        UINT64_C(0x123456789abcdef0),
        UINT64_C(0x8000000000000005),
        UINT64_C(0x3000000030000001),
        UINT64_C(0x0000000100000002),
    };
    return bitmask_reject_list(k_bad32, sizeof(k_bad32) / sizeof(k_bad32[0]), 0)
           && bitmask_reject_list(k_bad64, sizeof(k_bad64) / sizeof(k_bad64[0]), 1);
}

static int fp_imm8_checks_pass(void) {
    uint8_t imm8 = 0;
    /* Valid f32: 1.0, -0.5, 0.125, -31.0 */
    if (!a64_try_encode_fp_imm8(0x3f800000u, 1, &imm8) || imm8 != 0x70)
        return 0;
    if (!a64_try_encode_fp_imm8(0xbf000000u, 1, &imm8) || imm8 != 0xE0)
        return 0;
    if (!a64_try_encode_fp_imm8(0x3e000000u, 1, &imm8) || imm8 != 0x40)
        return 0;
    if (!a64_try_encode_fp_imm8(0xc1f80000u, 1, &imm8) || imm8 != 0xBF)
        return 0;
    /* Valid f64: 1.0, -0.5, 0.125, 31.0 */
    if (!a64_try_encode_fp_imm8(UINT64_C(0x3ff0000000000000), 0, &imm8) || imm8 != 0x70)
        return 0;
    if (!a64_try_encode_fp_imm8(UINT64_C(0xbfe0000000000000), 0, &imm8) || imm8 != 0xE0)
        return 0;
    if (!a64_try_encode_fp_imm8(UINT64_C(0x3fc0000000000000), 0, &imm8) || imm8 != 0x40)
        return 0;
    if (!a64_try_encode_fp_imm8(UINT64_C(0x403f000000000000), 0, &imm8) || imm8 != 0x3F)
        return 0;
    /* Invalid rejections: 0.0, -0.0, 0.1, 32.0, NaN, Inf */
    static const uint32_t bad32[] = { 0x00000000u, 0x80000000u, 0x3dcccccdU, 0x42000000u, 0x7fc00000u, 0x7f800000u };
    for (size_t i = 0; i < sizeof(bad32) / sizeof(bad32[0]); i++) {
        if (a64_try_encode_fp_imm8(bad32[i], 1, &imm8))
            return 0;
    }
    static const uint64_t bad64[] = {
        UINT64_C(0x0000000000000000), UINT64_C(0x8000000000000000), UINT64_C(0x3fb999999999999a),
        UINT64_C(0x4040000000000000), UINT64_C(0x7ff8000000000000), UINT64_C(0x7ff0000000000000),
    };
    for (size_t i = 0; i < sizeof(bad64) / sizeof(bad64[0]); i++) {
        if (a64_try_encode_fp_imm8(bad64[i], 0, &imm8))
            return 0;
    }
    return 1;
}

static int range_guard_latches(void) {
    A64Asm g;
    memset(&g, 0, sizeof(g));
    size_t h = a64_hole(&g);
    size_t words = ((size_t)1 << 18) + 1u;
    a64_reserve(&g, words * 4u);
    if (g.oom)
        return 0;
    memset(g.buf + g.len, 0, words * 4u - g.len);
    g.len = words * 4u;
    a64_patch_bcond(&g, h, A64_CC_EQ);
    int latched = g.range_err;
    free(g.buf);
    return latched;
}

static int oom_cap_guard_latches(void) {
    A64Asm g;
    memset(&g, 0, sizeof(g));
    a64_reserve(&g, (size_t)EIR2_JIT_MAX_CODE_BYTES + 4u);
    int ok = (g.oom == 1 && g.buf == NULL);
    /* Subsequent reserve while oom is set must early-return without allocating. */
    a64_reserve(&g, 16u);
    ok &= (g.oom == 1 && g.buf == NULL);
    free(g.buf);
    return ok;
}

static int run_encoder_unit_checks(void) {
    if (!range_guard_latches()) {
        fprintf(stderr, "FAIL: over-long local branch did not latch range_err\n");
        return 0;
    }
    if (!oom_cap_guard_latches()) {
        fprintf(stderr, "FAIL: oversized reserve did not latch oom cap guard\n");
        return 0;
    }
    if (!fp_imm8_checks_pass()) {
        fprintf(stderr, "FAIL: a64_try_encode_fp_imm8 unit checks failed\n");
        return 0;
    }
    if (!bitmask_imm_exhaustive_pass()) {
        fprintf(stderr, "FAIL: a64_try_encode_bitmask_imm exhaustive checks failed\n");
        return 0;
    }
    return 1;
}

int main(void) {
    char sdir[256], spath[320], opath[320], bpath[320], cmd[1024];
    int cleaned = 0;
    const char* tmp = getenv("TMPDIR");
    snprintf(sdir, sizeof(sdir), "%s", tmp && *tmp ? tmp : "/tmp");
    snprintf(spath, sizeof(spath), "%s/eir2_a64_enc_%d.s", sdir, (int)getpid());
    snprintf(opath, sizeof(opath), "%s/eir2_a64_enc_%d.o", sdir, (int)getpid());
    snprintf(bpath, sizeof(bpath), "%s/eir2_a64_enc_%d.bin", sdir, (int)getpid());

    if (system("llvm-mc --version >/dev/null 2>&1") != 0 || system("llvm-objcopy --version >/dev/null 2>&1") != 0) {
        printf("SKIP: llvm-mc / llvm-objcopy not found; EIR v2 a64 encodings unchecked\n");
        return 0;
    }

    emit_all();
    emit_opt_enc(&A);
    emit_peephole_enc(&A);
    if (A.oom || A.range_err || !run_encoder_unit_checks()) {
        fprintf(stderr, "FAIL: assembler/unit check error (oom=%d range_err=%d)\n", A.oom, A.range_err);
        free(A.buf);
        return 1;
    }

    FILE* f = fopen(spath, "w");
    if (!f) {
        fprintf(stderr, "FAIL: cannot write %s\n", spath);
        free(A.buf);
        return 1;
    }
    for (int i = 0; i < NMN; i++)
        fprintf(f, "\t%s\n", MN[i]);
    fclose(f);

    snprintf(cmd, sizeof(cmd), "llvm-mc -triple=aarch64 -filetype=obj -o '%s' '%s'", opath, spath);
    if (system(cmd) != 0) {
        fprintf(stderr, "FAIL: llvm-mc rejected reference listing (%s)\n", spath);
        goto cleanup;
    }
    snprintf(cmd, sizeof(cmd), "llvm-objcopy -O binary --only-section=.text '%s' '%s'", opath, bpath);
    if (system(cmd) != 0) {
        fprintf(stderr, "FAIL: llvm-objcopy failed\n");
        goto cleanup;
    }

    f = fopen(bpath, "rb");
    if (!f) {
        fprintf(stderr, "FAIL: cannot read %s\n", bpath);
        goto cleanup;
    }
    static uint8_t ref[4 * MN_CAP];
    size_t nref = fread(ref, 1, sizeof(ref), f);
    fclose(f);
    remove(spath);
    remove(opath);
    remove(bpath);
    cleaned = 1;

    if (nref != A.len) {
        fprintf(stderr, "FAIL: reference is %zu bytes, encoder emitted %zu (%d mnemonics)\n", nref, A.len, NMN);
        free(A.buf);
        return 1;
    }
    int bad = 0;
    for (int i = 0; i < NMN; i++) {
        uint32_t want, got;
        memcpy(&want, ref + (size_t)i * 4u, 4);
        memcpy(&got, A.buf + (size_t)i * 4u, 4);
        if (want != got) {
            fprintf(stderr, "FAIL: [%3d] %-42s expected %08x, got %08x\n", i, MN[i], want, got);
            bad++;
        }
    }
    free(A.buf);
    if (bad) {
        fprintf(stderr, "%d/%d EIR v2 a64 encodings wrong\n", bad, NMN);
        return 1;
    }
    printf("OK: %d EIR v2 a64 encodings match llvm-mc\n", NMN);
    return 0;

cleanup:
    if (!cleaned) {
        remove(spath);
        remove(opath);
        remove(bpath);
    }
    free(A.buf);
    return 1;
}
