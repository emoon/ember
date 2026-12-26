#pragma once

/*
 * eir2_x64_exp2_stub_test.h — bit-exact edge-case, live-register preservation,
 * and IPRA/LICM/regalloc tests for the zero-clobber x86-64 exp2.f64 JIT stub.
 * Included by tests/test_eir2_jit_x64.c.
 */

#include "eir2_exp2_test_common.h"

static void em_x64_call_math_f64_imm(FnB* f, uint8_t callee, unsigned dst, uint32_t pool_idx) {
    buf_u8(&f->ops, EIR2_OP_CALL_MATH);
    buf_u8(&f->ops, callee);
    buf_u8(&f->ops, (uint8_t)EIR2_T_F64);
    buf_u8(&f->ops, (uint8_t)(1u | EIR2_VAL_HAS_IMM));
    buf_u8(&f->ops, 0x01u);
    buf_slot(&f->regs, dst);
    buf_uleb(&f->imms, pool_idx);
}

static void check_x64_exp2_edges_mode(uint8_t flags, const char* tag) {
    uint64_t inputs[48];
    unsigned n = build_exp2_edge_inputs(inputs);

    ModB mb;
    mb_init(&mb);
    mb.flags = flags;
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    /* 12 live INTs + 16 VEC slots (0..10 live sentinels, 11=src, 12=dst, 13..15 spilled). */
    FnB* f = mb_fn(&mb, sv, 1, 12, 16);

    for (unsigned s = 0; s < 12u; s++) {
        em_mov_imm_i(f, EIR2_T_I64, s, (int64_t)(0x10000 + s * 37u));
    }
    for (unsigned s = 0; s < 11u; s++) {
        em_mov_imm_pool(f, EIR2_T_F64, s, mb_f64(&mb, (double)(s + 1u) * 3.125));
    }

    int64_t off = 0;
    for (unsigned i = 0; i < n; i++) {
        uint32_t pi = mb_f64(&mb, exp2_test_u2d(inputs[i]));
        em_mov_imm_pool(f, EIR2_T_F64, 11, pi);
        em_call_math_1(f, EIR2_MATH_EXP2, EIR2_T_F64, 12, 11);
        em_store_abs(f, EIR2_T_F64, 12, off);
        off += 8;
        em_call_math_1(f, EIR2_MATH_EXP2, EIR2_T_F64, 11, 11);
        em_store_abs(f, EIR2_T_F64, 11, off);
        off += 8;
        em_mov_imm_pool(f, EIR2_T_F64, 14, pi);
        em_call_math_1(f, EIR2_MATH_EXP2, EIR2_T_F64, 15, 14);
        em_store_abs(f, EIR2_T_F64, 15, off);
        off += 8;
        em_x64_call_math_f64_imm(f, EIR2_MATH_EXP2, 13, pi);
        em_store_abs(f, EIR2_T_F64, 13, off);
        off += 8;
    }
    /* Non-f64 fallback paths: exp2.f32 and exp2.v2f64. */
    em_mov_imm_pool(f, EIR2_T_F32, 11, mb_f32(&mb, 2.5f));
    em_call_math_1(f, EIR2_MATH_EXP2, EIR2_T_F32, 12, 11);
    em_store_abs(f, EIR2_T_F32, 12, off);
    off += 8;
    double v2[2] = { -1022.5, 3.25 };
    em_mov_imm_pool(f, EIR2_T_V2F64, 11, mb_v128(&mb, v2));
    em_call_math_1(f, EIR2_MATH_EXP2, EIR2_T_V2F64, 12, 11);
    em_store_abs(f, EIR2_T_V2F64, 12, off);
    off += 16;

    for (unsigned s = 0; s < 12u; s++, off += 8) {
        em_store_abs(f, EIR2_T_I64, s, off);
    }
    for (unsigned s = 0; s < 11u; s++, off += 8) {
        em_store_abs(f, EIR2_T_F64, s, off);
    }
    em_ret_void(f);

    Buf pay = mb_finish(&mb);
    uint8_t out[4096] = { 0 };
    CHECK(run_parity(&pay, (size_t)off, out, NULL, NULL) == 0, "x64 exp2 parity failed (%s)", tag);
    verify_exp2_edge_outputs("x64", tag, flags, inputs, n, out);
    buf_free(&pay);
    mb_free(&mb);
}

static Buf build_exp2_analysis_mod(void) {
    /* f0: loop with exp2.f64 and hot FP const + 2 INTs.
     * f1: exp2.f32 (must stay C-ABI even when EIR2_JIT_MATH_INLINE_EXP2_F64 is enabled).
     * f2: mixed exp2.f64 (i0 live across exp2 only) + sin.f64 (i1 live across sin) in a loop. */
    ModB mb;
    mb_init(&mb);
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    uint32_t c_val = mb_f64(&mb, 0.75);
    uint32_t c_hot = mb_f64(&mb, 7.5);
    uint32_t c_f32 = mb_f32(&mb, 1.5f);

    FnB* f0 = mb_fn(&mb, sv, 3, 2, 2);
    em_mov_imm_i(f0, EIR2_T_I64, 0, 0);
    em_mov_imm_i(f0, EIR2_T_I64, 1, 10);
    em_mov_imm_pool(f0, EIR2_T_F64, 0, c_val);
    em_br(f0, 1);
    em_call_math_1(f0, EIR2_MATH_EXP2, EIR2_T_F64, 1, 0);
    em_mov_imm_pool(f0, EIR2_T_F64, 0, c_hot);
    em_val2_ri(f0, EIR2_OP_ADD, EIR2_T_I64, 0, 0, 1);
    em_brcmp_i(f0, EIR2_T_I64, EIR2_ICMP_SLT, 0, 10, 1, 2);
    em_ret_void(f0);

    FnB* f1 = mb_fn(&mb, sv, 1, 0, 2);
    em_mov_imm_pool(f1, EIR2_T_F32, 0, c_f32);
    em_call_math_1(f1, EIR2_MATH_EXP2, EIR2_T_F32, 1, 0);
    em_ret_void(f1);

    FnB* f2 = mb_fn(&mb, sv, 3, 3, 3);
    em_mov_imm_i(f2, EIR2_T_I64, 0, 1);
    em_mov_imm_i(f2, EIR2_T_I64, 1, 2);
    em_mov_imm_i(f2, EIR2_T_I64, 2, 0);
    em_mov_imm_pool(f2, EIR2_T_F64, 0, c_val);
    em_br(f2, 1);
    em_call_math_1(f2, EIR2_MATH_EXP2, EIR2_T_F64, 1, 0);
    em_val2_rr(f2, EIR2_OP_ADD, EIR2_T_I64, EIR2_T_I64, 2, 2, 0);
    em_call_math_1(f2, EIR2_MATH_SIN, EIR2_T_F64, 2, 1);
    em_val2_rr(f2, EIR2_OP_ADD, EIR2_T_I64, EIR2_T_I64, 2, 2, 1);
    em_val2_ri(f2, EIR2_OP_ADD, EIR2_T_I64, 0, 2, 1);
    em_brcmp_i(f2, EIR2_T_I64, EIR2_ICMP_SLT, 2, 10, 1, 2);
    em_ret_void(f2);

    Buf pay = mb_finish(&mb);
    mb_free(&mb);
    return pay;
}

static void check_x64_exp2_stub_analyses(void) {
    Buf pay = build_exp2_analysis_mod();
    Eir2Module mod;
    char err[256] = { 0 };
    CHECK(eir2_module_parse(pay.data, pay.len, &mod, err, sizeof(err)) == 0, "exp2 analysis parse: %s", err);

    const uint8_t cap_on = EIR2_JIT_MATH_INLINE_EXP2_F64;
    Eir2JitIpraAbi ip_on_abi = { 12u, 12u, 0x1DDu, 0xFFFu, 0xFFFu, cap_on };
    Eir2JitIpraAbi ip_off_abi = { 12u, 12u, 0x1DDu, 0xFFFu, 0xFFFu, 0u };
    Eir2JitIpra ip_on = { 0 }, ip_off = { 0 };
    CHECK(eir2_jit_compute_ipra(&mod, &ip_on_abi, NULL, NULL, &ip_on) == 0
              && eir2_jit_compute_ipra(&mod, &ip_off_abi, NULL, NULL, &ip_off) == 0,
          "exp2 ipra compute");
    CHECK(ip_on.funcs[0].int_clobber == 0x3u && ip_on.funcs[0].vec_clobber == 0x3u
              && ip_on.funcs[1].int_clobber == 0x1DDu && ip_off.funcs[0].int_clobber == 0x1DFu,
          "exp2 ipra clobbers: on=(0x%llx,0x%llx) f1=0x%llx off=0x%llx",
          (unsigned long long)ip_on.funcs[0].int_clobber, (unsigned long long)ip_on.funcs[0].vec_clobber,
          (unsigned long long)ip_on.funcs[1].int_clobber, (unsigned long long)ip_off.funcs[0].int_clobber);

    Eir2JitLicmAbi l_on = { 12u, 12u, 0x1DDu, 0xFFFu, 0, 1, cap_on, 0, 0 };
    Eir2JitLicmAbi l_off = { 12u, 12u, 0x1DDu, 0xFFFu, 0, 1, 0u, 0, 0 };
    Eir2JitFuncLicm fl_on = { 0 }, fl_off = { 0 };
    CHECK(eir2_jit_compute_licm(&mod, 0, &l_on, NULL, &fl_on) == 0
              && eir2_jit_compute_licm(&mod, 0, &l_off, NULL, &fl_off) == 0 && fl_on.fp_count >= 1u
              && fl_off.fp_count == 0u,
          "exp2 licm hoisting: on=%u off=%u", fl_on.fp_count, fl_off.fp_count);

    Eir2JitRegallocAbi ra_on_abi = { 12u, 12u, 0x1DDu, 0xFFFu, 0xFFFu, cap_on };
    Eir2JitRegallocAbi ra_off_abi = { 12u, 12u, 0x1DDu, 0xFFFu, 0xFFFu, 0u };
    Eir2JitModuleRegalloc ra_on = { 0 }, ra_off = { 0 };
    CHECK(eir2_jit_compute_regalloc(&mod, &ra_on_abi, &ra_on) == 0
              && eir2_jit_compute_regalloc(&mod, &ra_off_abi, &ra_off) == 0,
          "exp2 regalloc compute");
    CHECK(ra_on.funcs[0].int_loc[0] == 0u && ((0x1DDu >> ra_off.funcs[0].int_loc[0]) & 1u) == 0u,
          "exp2 regalloc f0: on=%u off=%u", ra_on.funcs[0].int_loc[0], ra_off.funcs[0].int_loc[0]);
    CHECK(((0x1DDu >> ra_on.funcs[2].int_loc[0]) & 1u) == 1u
              && ((0x1DDu >> ra_on.funcs[2].int_loc[1]) & 1u) == 0u,
          "exp2+sin mixed regalloc f2: loc0=%u loc1=%u", ra_on.funcs[2].int_loc[0], ra_on.funcs[2].int_loc[1]);

    eir2_jit_regalloc_free(&ra_on);
    eir2_jit_regalloc_free(&ra_off);
    eir2_jit_ipra_free(&ip_on);
    eir2_jit_ipra_free(&ip_off);
    eir2_module_free(&mod);
    buf_free(&pay);
}

static void test_x64_exp2_stub_parity_and_analyses(void) {
    printf("  x86-64 exp2.f64 zero-clobber stub (edges, NaN payloads, FTZ/RZ, IPRA/LICM/RA) ... ");
    fflush(stdout);
    check_x64_exp2_edges_mode(0u, "exp2_rn");
    check_x64_exp2_edges_mode(EIR2_FLAG_FTZ, "exp2_ftz");
    check_x64_exp2_edges_mode(EIR2_FLAG_RZ, "exp2_rz");
    check_x64_exp2_stub_analyses();
    printf("ok\n");
}
