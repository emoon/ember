#pragma once

/*
 * eir2_x64_sincos_stub_test.h — bit-exact edge-case, VEX/SSE parity, live-reg
 * preservation, cancel-abort, deferred-compare reset, and IPRA/LICM/regalloc
 * tests for the zero-clobber x86-64 sin.f64 / cos.f64 JIT stubs.
 * Included by tests/test_eir2_jit_x64.c.
 */

#include "eir2_sincos_test_common.h"

static void check_x64_sincos_edges_one(uint8_t callee, uint8_t flags, const char* tag) {
    uint64_t inputs[64];
    unsigned n = build_sincos_edge_inputs(inputs);
    ModB mb;
    mb_init(&mb);
    mb.flags = flags;
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    /* 12 live INTs + 16 VEC slots (0..10 live sentinels, 11=src, 12=dst, 13..15 spilled). */
    FnB* f = mb_fn(&mb, sv, 1, 12, 16);

    for (unsigned s = 0; s < 12u; s++) {
        em_mov_imm_i(f, EIR2_T_I64, s, (int64_t)(0x30000 + s * 43u));
    }
    for (unsigned s = 0; s < 11u; s++) {
        em_mov_imm_pool(f, EIR2_T_F64, s, mb_f64(&mb, (double)(s + 1u) * 2.625));
    }

    int64_t off = 0;
    for (unsigned i = 0; i < n; i++) {
        uint32_t pi = mb_f64(&mb, sincos_test_u2d(inputs[i]));
        em_mov_imm_pool(f, EIR2_T_F64, 11, pi);
        em_call_math_1(f, callee, EIR2_T_F64, 12, 11);
        em_store_abs(f, EIR2_T_F64, 12, off);
        off += 8;
        em_call_math_1(f, callee, EIR2_T_F64, 11, 11);
        em_store_abs(f, EIR2_T_F64, 11, off);
        off += 8;
        em_mov_imm_pool(f, EIR2_T_F64, 14, pi);
        em_call_math_1(f, callee, EIR2_T_F64, 15, 14);
        em_store_abs(f, EIR2_T_F64, 15, off);
        off += 8;
        em_x64_call_math_f64_imm(f, callee, 13, pi);
        em_store_abs(f, EIR2_T_F64, 13, off);
        off += 8;
    }
    /* Non-f64 fallback paths: f32 and v2f64. */
    em_mov_imm_pool(f, EIR2_T_F32, 11, mb_f32(&mb, 1.75f));
    em_call_math_1(f, callee, EIR2_T_F32, 12, 11);
    em_store_abs(f, EIR2_T_F32, 12, off);
    off += 8;
    double v2[2] = { -1.25, 2.5 };
    em_mov_imm_pool(f, EIR2_T_V2F64, 11, mb_v128(&mb, v2));
    em_call_math_1(f, callee, EIR2_T_V2F64, 12, 11);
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
    CHECK(run_parity(&pay, (size_t)off, out, NULL, NULL) == 0, "x64 sincos parity failed (%s)", tag);
    if (flags == 0u) {
        verify_sincos_vs_inline("x64", tag, callee, inputs, n, out);
    }
    buf_free(&pay);
    mb_free(&mb);
}

static void check_x64_sincos_cancel_and_cmp_flush(uint8_t callee, const char* tag) {
    /* 1. Cancel inside sin.f64 / cos.f64 under EIR2_FLAG_FTZ restores MXCSR. */
    check_fp_ctrl_cancel_restore(callee, EIR2_FLAG_FTZ, 0x8040u, tag);

    /* 2. Deferred ICMP + FCMP across sin/cos stub call must flush cleanly. */
    ModB mb;
    mb_init(&mb);
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* g = mb_fn(&mb, sv, 1, 6, 4);
    em_mov_imm_i(g, EIR2_T_I64, 0, 10);
    em_mov_imm_i(g, EIR2_T_I64, 1, 20);
    em_mov_imm_pool(g, EIR2_T_F64, 0, mb_f64(&mb, 1.25));
    em_mov_imm_pool(g, EIR2_T_F64, 1, mb_f64(&mb, 2.5));
    em_ph_cmp_rr(g, EIR2_OP_ICMP, EIR2_T_I64, EIR2_ICMP_SLT, 2, 0, 1);
    em_ph_cmp_rr(g, EIR2_OP_FCMP, EIR2_T_F64, EIR2_FCMP_OLT, 3, 0, 1);

    em_call_math_1(g, callee, EIR2_T_F64, 2, 0);
    em_val3_rrr(g, EIR2_OP_SELECT, EIR2_T_I64, EIR2_T_I64, 4, 2, 0, 1);
    em_val3_rrr(g, EIR2_OP_SELECT, EIR2_T_F64, EIR2_T_F64, 3, 3, 2, 1);
    em_store_abs(g, EIR2_T_I64, 4, 0);
    em_store_abs(g, EIR2_T_F64, 3, 8);
    em_ret_void(g);

    Buf pay = mb_finish(&mb);
    uint8_t out[32] = { 0 };
    CHECK(run_parity(&pay, 16u, out, NULL, NULL) == 0, "%s deferred-cmp flush parity failed", tag);
    buf_free(&pay);
    mb_free(&mb);
}

static Buf build_sincos_analysis_mod(void) {
    /* f0: loop with sin.f64 + cos.f64 and hot FP const + 2 INTs.
     * f1: sin.f32 (must stay C-ABI even when EIR2_JIT_MATH_INLINE_SINCOS_F64 is set).
     * f2: mixed sin.f64 (i0 live across sin only) + log2.f64 (i1 live across log2) in a loop. */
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
    em_call_math_1(f0, EIR2_MATH_SIN, EIR2_T_F64, 1, 0);
    em_call_math_1(f0, EIR2_MATH_COS, EIR2_T_F64, 1, 1);
    em_mov_imm_pool(f0, EIR2_T_F64, 0, c_hot);
    em_val2_ri(f0, EIR2_OP_ADD, EIR2_T_I64, 0, 0, 1);
    em_brcmp_i(f0, EIR2_T_I64, EIR2_ICMP_SLT, 0, 10, 1, 2);
    em_ret_void(f0);

    FnB* f1 = mb_fn(&mb, sv, 1, 0, 2);
    em_mov_imm_pool(f1, EIR2_T_F32, 0, c_f32);
    em_call_math_1(f1, EIR2_MATH_SIN, EIR2_T_F32, 1, 0);
    em_ret_void(f1);

    FnB* f2 = mb_fn(&mb, sv, 3, 3, 3);
    em_mov_imm_i(f2, EIR2_T_I64, 0, 1);
    em_mov_imm_i(f2, EIR2_T_I64, 1, 2);
    em_mov_imm_i(f2, EIR2_T_I64, 2, 0);
    em_mov_imm_pool(f2, EIR2_T_F64, 0, c_val);
    em_br(f2, 1);
    em_call_math_1(f2, EIR2_MATH_SIN, EIR2_T_F64, 1, 0);
    em_val2_rr(f2, EIR2_OP_ADD, EIR2_T_I64, EIR2_T_I64, 2, 2, 0);
    em_call_math_1(f2, EIR2_MATH_LOG2, EIR2_T_F64, 2, 1);
    em_val2_rr(f2, EIR2_OP_ADD, EIR2_T_I64, EIR2_T_I64, 2, 2, 1);
    em_val2_ri(f2, EIR2_OP_ADD, EIR2_T_I64, 0, 2, 1);
    em_brcmp_i(f2, EIR2_T_I64, EIR2_ICMP_SLT, 2, 10, 1, 2);
    em_ret_void(f2);

    Buf pay = mb_finish(&mb);
    mb_free(&mb);
    return pay;
}

static void check_x64_sincos_stub_analyses(void) {
    Buf pay = build_sincos_analysis_mod();
    Eir2Module mod;
    char err[256] = { 0 };
    CHECK(eir2_module_parse(pay.data, pay.len, &mod, err, sizeof(err)) == 0, "sincos analysis parse: %s", err);

    const uint8_t cap_on = EIR2_JIT_MATH_INLINE_SINCOS_F64;
    Eir2JitIpraAbi ip_on_abi = { 12u, 12u, 0x1DDu, 0xFFFu, 0xFFFu, cap_on };
    Eir2JitIpraAbi ip_off_abi = { 12u, 12u, 0x1DDu, 0xFFFu, 0xFFFu, 0u };
    Eir2JitIpra ip_on = { 0 }, ip_off = { 0 };
    CHECK(eir2_jit_compute_ipra(&mod, &ip_on_abi, NULL, NULL, &ip_on) == 0
              && eir2_jit_compute_ipra(&mod, &ip_off_abi, NULL, NULL, &ip_off) == 0,
          "sincos ipra compute");
    CHECK(ip_on.funcs[0].int_clobber == 0x3u && ip_on.funcs[0].vec_clobber == 0x3u
              && ip_on.funcs[1].int_clobber == 0x1DDu && ip_off.funcs[0].int_clobber == 0x1DFu,
          "sincos ipra clobbers: on=(0x%llx,0x%llx) f1=0x%llx off=0x%llx",
          (unsigned long long)ip_on.funcs[0].int_clobber, (unsigned long long)ip_on.funcs[0].vec_clobber,
          (unsigned long long)ip_on.funcs[1].int_clobber, (unsigned long long)ip_off.funcs[0].int_clobber);

    Eir2JitLicmAbi l_on = { 12u, 12u, 0x1DDu, 0xFFFu, 0, 1, cap_on, 0, 0 };
    Eir2JitLicmAbi l_off = { 12u, 12u, 0x1DDu, 0xFFFu, 0, 1, 0u, 0, 0 };
    Eir2JitFuncLicm fl_on = { 0 }, fl_off = { 0 };
    CHECK(eir2_jit_compute_licm(&mod, 0, &l_on, NULL, &fl_on) == 0
              && eir2_jit_compute_licm(&mod, 0, &l_off, NULL, &fl_off) == 0 && fl_on.fp_count >= 1u
              && fl_off.fp_count == 0u,
          "sincos licm hoisting: on=%u off=%u", fl_on.fp_count, fl_off.fp_count);

    Eir2JitRegallocAbi ra_on_abi = { 12u, 12u, 0x1DDu, 0xFFFu, 0xFFFu, cap_on };
    Eir2JitRegallocAbi ra_off_abi = { 12u, 12u, 0x1DDu, 0xFFFu, 0xFFFu, 0u };
    Eir2JitModuleRegalloc ra_on = { 0 }, ra_off = { 0 };
    CHECK(eir2_jit_compute_regalloc(&mod, &ra_on_abi, &ra_on) == 0
              && eir2_jit_compute_regalloc(&mod, &ra_off_abi, &ra_off) == 0,
          "sincos regalloc compute");
    CHECK(ra_on.funcs[0].int_loc[0] == 0u && ((0x1DDu >> ra_off.funcs[0].int_loc[0]) & 1u) == 0u,
          "sincos regalloc f0: on=%u off=%u", ra_on.funcs[0].int_loc[0], ra_off.funcs[0].int_loc[0]);
    CHECK(((0x1DDu >> ra_on.funcs[2].int_loc[0]) & 1u) == 1u
              && ((0x1DDu >> ra_on.funcs[2].int_loc[1]) & 1u) == 0u,
          "sin+log2 mixed regalloc f2: loc0=%u loc1=%u", ra_on.funcs[2].int_loc[0], ra_on.funcs[2].int_loc[1]);

    eir2_jit_regalloc_free(&ra_on);
    eir2_jit_regalloc_free(&ra_off);
    eir2_jit_ipra_free(&ip_on);
    eir2_jit_ipra_free(&ip_off);
    eir2_module_free(&mod);
    buf_free(&pay);
}

static int code_contains_u64(const uint8_t* code, size_t len, uint64_t needle) {
    uint8_t pat[8];
    memcpy(pat, &needle, sizeof(pat));
    return ph_code_contains(code, len, pat, sizeof(pat));
}

static Buf build_x64_stub_witness_mod(void) {
    ModB mb;
    mb_init(&mb);
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* f = mb_fn(&mb, sv, 1, 12, 12);
    for (unsigned s = 0; s < 12u; s++) {
        em_mov_imm_i(f, EIR2_T_I64, s, (int64_t)(0x50000 + s * 29u));
    }
    for (unsigned s = 0; s < 10u; s++) {
        em_mov_imm_pool(f, EIR2_T_F64, s, mb_f64(&mb, 0.375 * (double)(s + 1u)));
    }
    em_call_math_1(f, EIR2_MATH_SIN, EIR2_T_F64, 10, 0);
    em_call_math_1(f, EIR2_MATH_COS, EIR2_T_F64, 11, 1);
    int64_t off = 0;
    for (unsigned s = 0; s < 12u; s++, off += 8) {
        em_store_abs(f, EIR2_T_F64, s, off);
    }
    for (unsigned s = 0; s < 12u; s++, off += 8) {
        em_store_abs(f, EIR2_T_I64, s, off);
    }
    em_ret_void(f);
    Buf pay = mb_finish(&mb);
    mb_free(&mb);
    return pay;
}

static void check_x64_sincos_stub_selected_witness(void) {
    if (!x64_jit_host_has_sse41()) {
        return;
    }
    Buf pay = build_x64_stub_witness_mod();
    Eir2Module mod;
    Eir2JitModule jm;
    char err[256] = { 0 };
    CHECK(eir2_module_parse(pay.data, pay.len, &mod, err, sizeof(err)) == 0, "x64 stub witness parse: %s", err);
    CHECK(eir2_jit_compile_module(&mod, &jm, err, sizeof(err)) == 0, "x64 stub witness compile: %s", err);
    const uint8_t* code = (const uint8_t*)jm.code;
    CHECK(!code_contains_u64(code, jm.code_text_size, (uint64_t)(uintptr_t)(void*)eir2_jit_call_sin_f64)
              && !code_contains_u64(code, jm.code_text_size, (uint64_t)(uintptr_t)(void*)eir2_jit_call_cos_f64)
              && !code_contains_u64(code, jm.code_text_size, (uint64_t)(uintptr_t)(void*)eir2_jit_math_f64),
          "x64 sin/cos.f64 unexpectedly fell back to C callout on SSE4.1 host");
    eir2_jit_module_free(&jm);
    eir2_module_free(&mod);
    buf_free(&pay);
}

static Buf build_x64_sincos_fallback_mod(uint8_t callee, size_t* out_bytes) {
    ModB mb;
    mb_init(&mb);
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* f = mb_fn(&mb, sv, 1, 12, 12);
    for (unsigned s = 0; s < 12u; s++) {
        em_mov_imm_i(f, EIR2_T_I64, s, (int64_t)(0x77000000 + s * 131u));
    }
    for (unsigned s = 0; s < 11u; s++) {
        float v4[4] = { (float)(s + 1u), -1.25f * (float)(s + 1u), 3.5f + (float)s, -7.75f - (float)s };
        em_mov_imm_pool(f, EIR2_T_V4F32, s, mb_v128(&mb, v4));
    }
    em_mov_imm_pool(f, EIR2_T_F64, 11, mb_f64(&mb, 1.375));
    em_call_math_1(f, callee, EIR2_T_F64, 11, 11);
    int64_t off = 0;
    em_store_abs(f, EIR2_T_F64, 11, off);
    off += 8;
    for (unsigned s = 0; s < 12u; s++, off += 8) {
        em_store_abs(f, EIR2_T_I64, s, off);
    }
    for (unsigned s = 0; s < 11u; s++, off += 16) {
        em_store_abs(f, EIR2_T_V4F32, s, off);
    }
    em_ret_void(f);
    *out_bytes = (size_t)off;
    Buf pay = mb_finish(&mb);
    mb_free(&mb);
    return pay;
}

static void check_x64_sincos_cancel_fallback(uint8_t callee, const char* tag) {
    /* Force non-TLS armed-pointer path: test both returning (cancel=0 with all
     * 12 INTs + 11 full-width V128s live) and aborting (cancel=1 under FTZ). */
    eir2_jit_rt_set_tls_cancel_override(0);
    size_t nbytes = 0;
    Buf pay = build_x64_sincos_fallback_mod(callee, &nbytes);
    volatile int cancel_zero = 0;
    RunOpts opts = { 0 };
    opts.cancel_flag = &cancel_zero;
    CHECK(run_parity(&pay, nbytes, NULL, &opts, NULL) == 0, "%s fb returning cancel=0 corrupted live regs or result",
          tag);
    check_fp_ctrl_cancel_restore(callee, EIR2_FLAG_FTZ, 0x8040u, tag);
    buf_free(&pay);
    eir2_jit_rt_set_tls_cancel_override(-1);
}

static void check_x64_sincos_mode_suite(const char* pfx) {
    char tag[64];
    snprintf(tag, sizeof(tag), "%s_sin_rn", pfx);
    check_x64_sincos_edges_one(EIR2_MATH_SIN, 0u, tag);
    snprintf(tag, sizeof(tag), "%s_cos_rn", pfx);
    check_x64_sincos_edges_one(EIR2_MATH_COS, 0u, tag);
    snprintf(tag, sizeof(tag), "%s_sin_ftz", pfx);
    check_x64_sincos_edges_one(EIR2_MATH_SIN, EIR2_FLAG_FTZ, tag);
    snprintf(tag, sizeof(tag), "%s_cos_ftz", pfx);
    check_x64_sincos_edges_one(EIR2_MATH_COS, EIR2_FLAG_FTZ, tag);
    snprintf(tag, sizeof(tag), "%s_sin_rz", pfx);
    check_x64_sincos_edges_one(EIR2_MATH_SIN, EIR2_FLAG_RZ, tag);
    snprintf(tag, sizeof(tag), "%s_cos_rz", pfx);
    check_x64_sincos_edges_one(EIR2_MATH_COS, EIR2_FLAG_RZ, tag);
    snprintf(tag, sizeof(tag), "%s_sin", pfx);
    check_x64_sincos_cancel_and_cmp_flush(EIR2_MATH_SIN, tag);
    snprintf(tag, sizeof(tag), "%s_cos", pfx);
    check_x64_sincos_cancel_and_cmp_flush(EIR2_MATH_COS, tag);
    snprintf(tag, sizeof(tag), "%s_sin_fb", pfx);
    check_x64_sincos_cancel_fallback(EIR2_MATH_SIN, tag);
    snprintf(tag, sizeof(tag), "%s_cos_fb", pfx);
    check_x64_sincos_cancel_fallback(EIR2_MATH_COS, tag);
}

static void test_x64_sincos_stub_parity_and_analyses(void) {
    printf("  x86-64 sin/cos.f64 zero-clobber stubs (VEX + SSE4.1, edges, FTZ/RZ, cancel, IPRA/LICM/RA) ... ");
    fflush(stdout);
    int has_avx = x64_jit_host_has_avx();
    check_x64_sincos_mode_suite(has_avx ? "vex" : "sse");
    if (has_avx) {
        x64_jit_set_avx_override(0);
        check_x64_sincos_mode_suite("sse");
        x64_jit_set_avx_override(-1);
    }
    check_x64_sincos_stub_selected_witness();
    check_x64_sincos_stub_analyses();
    printf("ok\n");
}
