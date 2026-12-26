#pragma once

/*
 * eir2_x64_peepholes_test.h — focused parity & machine-code-witness tests for
 * the five x86-64 EIR2 JIT peepholes (issue #172), exercised across BOTH AVX
 * and forced non-AVX (SSE) lowering paths:
 *   1. FCMP -> FP select/blend fusion (single + composite i1 AND/OR, AVX + SSE)
 *   2. ICMP -> int select cmovcc fusion (live EFLAGS, flag-clobber & multi-use)
 *   3. Fused load.f32 + fpext.f64 (all addr modes, 32-bit arena wrap, high-lane zero)
 *   4. Direct 32-bit cvtsi2sd/cvtsi2ss (no movsxd, dirty upper-32-bit GPR)
 *   5. VEX fmod(x, +-1.0) (edge values incl. subnormals, RN/FTZ/RZ, aliasing & spills)
 * Included by tests/test_eir2_jit_x64.c after its ModB/FnB/run_parity helpers.
 */

extern void x64_jit_set_avx_override(int mode);
extern int x64_jit_host_has_avx(void);
extern int x64_jit_host_has_sse41(void);

static void em_ph_cmp_rr(FnB* f, Eir2Op op, Eir2Type oty, uint8_t pred, unsigned dst, unsigned a, unsigned b) {
    buf_u8(&f->ops, (uint8_t)op);
    buf_u8(&f->ops, (uint8_t)(EIR2_T_I1 | (oty << 4)));
    buf_u8(&f->ops, pred);
    buf_u8(&f->ops, 0);
    buf_slot(&f->regs, dst);
    buf_slot(&f->regs, a);
    buf_slot(&f->regs, b);
}

static void em_ph_icmp_ri(FnB* f, Eir2Type oty, uint8_t pred, unsigned dst, unsigned a, int64_t imm) {
    buf_u8(&f->ops, EIR2_OP_ICMP);
    buf_u8(&f->ops, (uint8_t)(EIR2_T_I1 | (oty << 4)));
    buf_u8(&f->ops, pred);
    buf_u8(&f->ops, EIR2_CMP_B_IMM);
    buf_slot(&f->regs, dst);
    buf_slot(&f->regs, a);
    buf_sleb(&f->imms, imm);
}

static void em_ph_fcmp_ri(FnB* f, Eir2Type oty, uint8_t pred, unsigned dst, unsigned a, uint32_t pool_idx) {
    buf_u8(&f->ops, EIR2_OP_FCMP);
    buf_u8(&f->ops, (uint8_t)(EIR2_T_I1 | (oty << 4)));
    buf_u8(&f->ops, pred);
    buf_u8(&f->ops, EIR2_CMP_B_IMM);
    buf_slot(&f->regs, dst);
    buf_slot(&f->regs, a);
    buf_uleb(&f->imms, pool_idx);
}

static void em_ph_select_int_imm(FnB* f, Eir2Type ty, unsigned dst, uint8_t immmask, int64_t s0, int64_t s1,
                                 int64_t s2) {
    int64_t vals[3] = { s0, s1, s2 };
    buf_u8(&f->ops, EIR2_OP_SELECT);
    buf_u8(&f->ops, (uint8_t)(ty | (ty << 4)));
    buf_u8(&f->ops, (uint8_t)(3u | (immmask ? EIR2_VAL_HAS_IMM : 0u)));
    if (immmask) {
        buf_u8(&f->ops, immmask);
    }
    buf_slot(&f->regs, dst);
    for (unsigned k = 0; k < 3u; k++) {
        if ((immmask >> k) & 1u) {
            buf_sleb(&f->imms, vals[k]);
        } else {
            buf_slot(&f->regs, (unsigned)vals[k]);
        }
    }
}

static void em_ph_br_cond(FnB* f, unsigned cond, uint32_t t, uint32_t fl) {
    buf_u8(&f->ops, EIR2_OP_BR_COND);
    buf_slot(&f->regs, cond);
    buf_uleb(&f->imms, t);
    buf_uleb(&f->imms, fl);
}

static void em_ph_load_abs(FnB* f, Eir2Type ty, unsigned dst, int64_t disp) {
    buf_u8(&f->ops, EIR2_OP_LOAD);
    buf_u8(&f->ops, (uint8_t)ty);
    buf_u8(&f->ops, 0);
    buf_slot(&f->regs, dst);
    buf_sleb(&f->imms, disp);
}

static void em_ph_load_idx(FnB* f, Eir2Type ty, uint8_t scale, unsigned dst, int has_base, unsigned base, unsigned idx,
                           int64_t disp) {
    uint8_t flags
        = (uint8_t)(EIR2_MEM_HAS_INDEX | (scale << EIR2_MEM_SCALE_SHIFT) | (has_base ? EIR2_MEM_HAS_BASE : 0));
    buf_u8(&f->ops, EIR2_OP_LOAD);
    buf_u8(&f->ops, (uint8_t)ty);
    buf_u8(&f->ops, flags);
    buf_slot(&f->regs, dst);
    if (has_base) {
        buf_slot(&f->regs, base);
    }
    buf_slot(&f->regs, idx);
    buf_sleb(&f->imms, disp);
}

static void em_ph_sitofp_imm32(FnB* f, Eir2Type rty, unsigned dst, int64_t imm) {
    buf_u8(&f->ops, EIR2_OP_SITOFP);
    buf_u8(&f->ops, (uint8_t)(rty | (EIR2_T_I32 << 4)));
    buf_u8(&f->ops, (uint8_t)(1u | EIR2_VAL_HAS_IMM));
    buf_u8(&f->ops, 0x01u);
    buf_slot(&f->regs, dst);
    buf_sleb(&f->imms, imm);
}

static int ph_code_contains(const uint8_t* buf, size_t len, const uint8_t* pat, size_t plen) {
    if (plen == 0 || len < plen) {
        return 0;
    }
    for (size_t i = 0; i + plen <= len; i++) {
        if (memcmp(buf + i, pat, plen) == 0) {
            return 1;
        }
    }
    return 0;
}

static int ph_compile_module(const Buf* pay, Eir2Module* m, Eir2JitModule* jm, const char* tag) {
    char err[256] = { 0 };
    if (eir2_module_parse(pay->data, pay->len, m, err, sizeof(err)) != 0) {
        CHECK(0, "%s parse failed: %s", tag, err);
        return -1;
    }
    if (eir2_jit_compile_module(m, jm, err, sizeof(err)) != 0) {
        CHECK(0, "%s compile failed: %s", tag, err);
        eir2_module_free(m);
        return -1;
    }
    return 0;
}

/* ---- 1. FCMP -> FP select/blend fusion ----------------------------------- */

static void emit_ph_fcmp_zero_and_composite(FnB* f, const uint32_t p64[8], int64_t* io_off) {
    int64_t off = *io_off;
    /* Zero-blend shortcuts (+0.0 vs -0.0 preservation). */
    em_ph_cmp_rr(f, EIR2_OP_FCMP, EIR2_T_F64, EIR2_FCMP_OLT, 0, 3, 2);
    em_fp_select_imm(f, EIR2_T_F64, 18, 0, 0, 14, 1, p64[0]); /* select(t, x, +0.0) */
    em_store_abs(f, EIR2_T_F64, 18, off);
    off += 8;
    em_fp_select_imm(f, EIR2_T_F64, 18, 0, 1, p64[0], 0, 15); /* select(t, +0.0, y) */
    em_store_abs(f, EIR2_T_F64, 18, off);
    off += 8;
    em_fp_select_imm(f, EIR2_T_F64, 18, 0, 0, 14, 1, p64[1]); /* select(t, x, -0.0) */
    em_store_abs(f, EIR2_T_F64, 18, off);
    off += 8;
    em_ph_cmp_rr(f, EIR2_OP_FCMP, EIR2_T_F64, EIR2_FCMP_OGT, 0, 3, 2);
    em_fp_select_imm(f, EIR2_T_F64, 18, 0, 0, 14, 1, p64[1]); /* select(f, x, -0.0) must keep -0.0 */
    em_store_abs(f, EIR2_T_F64, 18, off);
    off += 8;

    /* Composite AND/OR of two FCMPs (dead, in-place, multi-use, and clobbered operand). */
    em_ph_cmp_rr(f, EIR2_OP_FCMP, EIR2_T_F64, EIR2_FCMP_OLT, 0, 3, 2);
    em_ph_cmp_rr(f, EIR2_OP_FCMP, EIR2_T_F64, EIR2_FCMP_OGT, 1, 2, 0);
    em_val2_rr(f, EIR2_OP_AND, EIR2_T_I1, EIR2_T_I1, 2, 0, 1);
    em_val3_rrr(f, EIR2_OP_SELECT, EIR2_T_F64, EIR2_T_F64, 18, 2, 14, 15);
    em_store_abs(f, EIR2_T_F64, 18, off);
    off += 8;
    /* In-place i0 = or.i1 i0, i1 + multi-use store + operand clobber before second select. */
    em_ph_cmp_rr(f, EIR2_OP_FCMP, EIR2_T_F64, EIR2_FCMP_OGT, 0, 3, 2);
    em_ph_cmp_rr(f, EIR2_OP_FCMP, EIR2_T_F64, EIR2_FCMP_OLT, 1, 2, 0);
    em_val2_rr(f, EIR2_OP_OR, EIR2_T_I1, EIR2_T_I1, 0, 0, 1);
    em_val3_rrr(f, EIR2_OP_SELECT, EIR2_T_F64, EIR2_T_F64, 18, 0, 14, 15);
    em_store_abs(f, EIR2_T_F64, 18, off);
    off += 8;
    em_val2_rr(f, EIR2_OP_FADD, EIR2_T_F64, EIR2_T_F64, 3, 2, 2); /* clobbers f3 */
    em_val3_rrr(f, EIR2_OP_SELECT, EIR2_T_F64, EIR2_T_F64, 18, 0, 14, 15);
    em_store_abs(f, EIR2_T_F64, 18, off);
    off += 8;
    em_store_abs(f, EIR2_T_I1, 0, off);
    off += 8;
    /* dst aliases fcmp operand, then second select reuses same fcmp slot. */
    em_ph_cmp_rr(f, EIR2_OP_FCMP, EIR2_T_F64, EIR2_FCMP_OLT, 4, 2, 4);
    em_val3_rrr(f, EIR2_OP_SELECT, EIR2_T_F64, EIR2_T_F64, 2, 4, 15, 14);
    em_store_abs(f, EIR2_T_F64, 2, off);
    off += 8;
    em_val3_rrr(f, EIR2_OP_SELECT, EIR2_T_F64, EIR2_T_F64, 18, 4, 14, 15);
    em_store_abs(f, EIR2_T_F64, 18, off);
    off += 8;
    *io_off = off;
}

static void check_ph_fcmp_select_all_preds(uint8_t flags, const char* tag) {
    static const uint64_t k_d64[8] = {
        UINT64_C(0x0000000000000000), UINT64_C(0x8000000000000000), UINT64_C(0x3ff8000000000000),
        UINT64_C(0xbff8000000000000), UINT64_C(0x7ff0000000000000), UINT64_C(0xfff0000000000000),
        UINT64_C(0x7ff8000000001234), UINT64_C(0x0000000000000001),
    };
    static const uint32_t k_f32[6] = {
        0x00000000u, 0x80000000u, 0x3fc00000u, 0xbfc00000u, 0x7fc01234u, 0x00000001u,
    };
    ModB mb;
    mb_init(&mb);
    mb.flags = flags;
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* f = mb_fn(&mb, sv, 1, 6, 20);

    uint32_t p64[8], p32[6];
    for (unsigned i = 0; i < 8u; i++) {
        double dv = 0.0;
        memcpy(&dv, &k_d64[i], 8);
        p64[i] = mb_f64(&mb, dv);
        em_mov_imm_pool(f, EIR2_T_F64, i, p64[i]);
    }
    for (unsigned i = 0; i < 6u; i++) {
        float fv = 0.0f;
        memcpy(&fv, &k_f32[i], 4);
        p32[i] = mb_f32(&mb, fv);
        em_mov_imm_pool(f, EIR2_T_F32, 8u + i, p32[i]);
    }
    em_mov_imm_pool(f, EIR2_T_F64, 14, mb_f64(&mb, 42.25)); /* spilled vec slots 14..17 */
    em_mov_imm_pool(f, EIR2_T_F64, 15, mb_f64(&mb, -7.5));
    em_mov_imm_pool(f, EIR2_T_F32, 16, mb_f32(&mb, 11.5f));
    em_mov_imm_pool(f, EIR2_T_F32, 17, mb_f32(&mb, -3.25f));

    static const unsigned pairs[8][2]
        = { { 0, 1 }, { 2, 3 }, { 3, 2 }, { 4, 5 }, { 6, 2 }, { 2, 6 }, { 7, 0 }, { 2, 2 } };
    int64_t off = 0;
    for (unsigned p = EIR2_FCMP_FALSE; p <= EIR2_FCMP_TRUE; p++) {
        unsigned a = pairs[p & 7u][0];
        unsigned b = pairs[p & 7u][1];
        em_ph_cmp_rr(f, EIR2_OP_FCMP, EIR2_T_F64, (uint8_t)p, 0, a, b);
        em_val3_rrr(f, EIR2_OP_SELECT, EIR2_T_F64, EIR2_T_F64, 18, 0, 14, 15);
        em_store_abs(f, EIR2_T_F64, 18, off);
        off += 8;
        em_ph_fcmp_ri(f, EIR2_T_F64, (uint8_t)p, 0, a, p64[b]);
        em_val3_rrr(f, EIR2_OP_SELECT, EIR2_T_F64, EIR2_T_F64, 18, 0, 14, 15);
        em_store_abs(f, EIR2_T_F64, 18, off);
        off += 8;
        em_ph_cmp_rr(f, EIR2_OP_FCMP, EIR2_T_F32, (uint8_t)p, 1, 8u + (a % 6u), 8u + (b % 6u));
        em_val3_rrr(f, EIR2_OP_SELECT, EIR2_T_F32, EIR2_T_F32, 19, 1, 16, 17);
        em_store_abs(f, EIR2_T_F32, 19, off);
        off += 4;
        em_val3_rrr(f, EIR2_OP_SELECT, EIR2_T_F64, EIR2_T_F64, 18, 1, 14, 15);
        em_store_abs(f, EIR2_T_F64, 18, off);
        off += 8;
    }
    emit_ph_fcmp_zero_and_composite(f, p64, &off);
    em_mov_imm_i(f, EIR2_T_I32, 0, 0);
    em_mov_imm_i(f, EIR2_T_I32, 1, 0);
    em_mov_imm_i(f, EIR2_T_I32, 2, 0);
    em_ret_void(f);

    Buf pay = mb_finish(&mb);
    uint8_t mem[2048] = { 0 };
    CHECK(run_parity(&pay, (size_t)off, mem, NULL, NULL) == 0, "x64 fcmp-select parity failed (%s)", tag);
    buf_free(&pay);
    mb_free(&mb);
}

static void check_ph_fcmp_select_witness(void) {
    ModB mb;
    mb_init(&mb);
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* f0 = mb_fn(&mb, sv, 1, 0, 0);
    em_ret_void(f0);
    Eir2Type pt[4] = { EIR2_T_F64, EIR2_T_F64, EIR2_T_F64, EIR2_T_F64 };
    Eir2Type rt[1] = { EIR2_T_F64 };
    uint32_t sig = mb_sig(&mb, pt, 4, rt, 1);
    FnB* f = mb_fn(&mb, sig, 1, 1, 4);
    em_ph_cmp_rr(f, EIR2_OP_FCMP, EIR2_T_F64, EIR2_FCMP_OLT, 0, 0, 1);
    em_val3_rrr(f, EIR2_OP_SELECT, EIR2_T_F64, EIR2_T_F64, 0, 0, 2, 3);
    unsigned rets[1] = { 0 };
    em_ret_regs(f, rets, 1);

    Buf pay = mb_finish(&mb);
    Eir2Module m;
    Eir2JitModule jm;
    if (ph_compile_module(&pay, &m, &jm, "fcmp-select witness") == 0) {
        static const uint8_t k_movmsk[2] = { 0x0F, 0x50 };
        CHECK(!ph_code_contains(jm.code, jm.code_text_size, k_movmsk, sizeof(k_movmsk)),
              "fcmp->select witness unexpectedly emitted movmskpd/movmskps (0F 50)");
        eir2_jit_module_free(&jm);
        eir2_module_free(&m);
    }
    buf_free(&pay);
    mb_free(&mb);
}

static void check_ph_ret_deferred_cmp_parity(void) {
    /* Returning a deferred FCMP/ICMP i1 directly via RET must still materialize it. */
    ModB mb;
    mb_init(&mb);
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    Eir2Type fp2[2] = { EIR2_T_F64, EIR2_T_F64 };
    Eir2Type i32_2[2] = { EIR2_T_I32, EIR2_T_I32 };
    Eir2Type r_i1[1] = { EIR2_T_I1 };
    uint32_t sf = mb_sig(&mb, fp2, 2, r_i1, 1);
    uint32_t si = mb_sig(&mb, i32_2, 2, r_i1, 1);

    FnB* f0 = mb_fn(&mb, sv, 1, 4, 2);
    em_mov_imm_pool(f0, EIR2_T_F64, 0, mb_f64(&mb, 1.25));
    em_mov_imm_pool(f0, EIR2_T_F64, 1, mb_f64(&mb, 2.5));
    buf_u8(&f0->ops, EIR2_OP_CALL_INTERNAL);
    buf_u8(&f0->ops, 0);
    buf_uleb(&f0->imms, 1u);
    buf_slot(&f0->regs, 0);
    buf_slot(&f0->regs, 0);
    buf_slot(&f0->regs, 1);
    em_store_abs(f0, EIR2_T_I1, 0, 0);

    em_mov_imm_i(f0, EIR2_T_I32, 1, -5);
    em_mov_imm_i(f0, EIR2_T_I32, 2, 10);
    buf_u8(&f0->ops, EIR2_OP_CALL_INTERNAL);
    buf_u8(&f0->ops, 0);
    buf_uleb(&f0->imms, 2u);
    buf_slot(&f0->regs, 3);
    buf_slot(&f0->regs, 1);
    buf_slot(&f0->regs, 2);
    em_store_abs(f0, EIR2_T_I1, 3, 4);
    em_ret_void(f0);

    FnB* f1 = mb_fn(&mb, sf, 1, 1, 2);
    em_ph_cmp_rr(f1, EIR2_OP_FCMP, EIR2_T_F64, EIR2_FCMP_OLT, 0, 0, 1);
    unsigned r0[1] = { 0 };
    em_ret_regs(f1, r0, 1);

    FnB* f2 = mb_fn(&mb, si, 1, 3, 0);
    em_ph_cmp_rr(f2, EIR2_OP_ICMP, EIR2_T_I32, EIR2_ICMP_SLT, 2, 0, 1);
    unsigned r2[1] = { 2 };
    em_ret_regs(f2, r2, 1);

    Buf pay = mb_finish(&mb);
    uint8_t mem[32] = { 0 };
    CHECK(run_parity(&pay, 8, mem, NULL, NULL) == 0, "x64 ret deferred cmp parity failed");
    CHECK(mem[0] == 1u && mem[4] == 1u, "x64 ret deferred cmp unexpected values: %u %u", mem[0], mem[4]);
    buf_free(&pay);
    mb_free(&mb);
}

/* ---- 2. ICMP -> int select cmovcc fusion --------------------------------- */

static void emit_ph_icmp_alias_and_chain(FnB* f, int64_t* io_off) {
    int64_t off = *io_off;
    em_ph_cmp_rr(f, EIR2_OP_ICMP, EIR2_T_I32, EIR2_ICMP_SLT, 16, 2, 1);
    em_val2_ri(f, EIR2_OP_ADD, EIR2_T_I32, 2, 2, 100); /* clobbers lhs=2 before select */
    em_val3_rrr(f, EIR2_OP_SELECT, EIR2_T_I32, EIR2_T_I32, 17, 16, 12, 13);
    em_store_abs(f, EIR2_T_I32, 17, off);
    off += 4;
    em_store_abs(f, EIR2_T_I1, 16, off);
    off += 4;

    em_ph_cmp_rr(f, EIR2_OP_ICMP, EIR2_T_I32, EIR2_ICMP_SGT, 16, 4, 1);
    em_val3_rrr(f, EIR2_OP_SELECT, EIR2_T_I32, EIR2_T_I32, 1, 16, 1, 5); /* dst == true_val */
    em_store_abs(f, EIR2_T_I32, 1, off);
    off += 4;
    em_ph_cmp_rr(f, EIR2_OP_ICMP, EIR2_T_I32, EIR2_ICMP_EQ, 16, 4, 4);
    em_val3_rrr(f, EIR2_OP_SELECT, EIR2_T_I32, EIR2_T_I32, 5, 16, 5, 5); /* dst == t == f */
    em_store_abs(f, EIR2_T_I32, 5, off);
    off += 4;
    em_ph_cmp_rr(f, EIR2_OP_ICMP, EIR2_T_I32, EIR2_ICMP_NE, 16, 0, 5);
    em_val3_rrr(f, EIR2_OP_SELECT, EIR2_T_I8, EIR2_T_I8, 17, 16, 12, 13); /* i8 select */
    em_store_abs(f, EIR2_T_I8, 17, off);
    off += 4;
    em_ph_select_int_imm(f, EIR2_T_I64, 17, 0x07u, 1, 0x112233445566LL, 0x778899AABBCCLL);
    em_store_abs(f, EIR2_T_I64, 17, off);
    off += 8;
    em_ph_cmp_rr(f, EIR2_OP_ICMP, EIR2_T_I32, EIR2_ICMP_SLT, 16, 3, 4);
    em_ph_icmp_ri(f, EIR2_T_I32, EIR2_ICMP_EQ, 17, 16, 1);
    em_ph_select_int_imm(f, EIR2_T_I32, 18, 0x06u, 17, 999, 111);
    em_store_abs(f, EIR2_T_I32, 18, off);
    off += 4;
    em_ph_br_cond(f, 16, 1, 2);
    *io_off = off;
}

static void check_ph_icmp_select_parity(void) {
    ModB mb;
    mb_init(&mb);
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* f = mb_fn(&mb, sv, 3, 20, 0);

    static const int64_t k_i32[6] = { 0, 1, -1, INT32_MIN, INT32_MAX, 42 };
    static const int64_t k_i64[6] = { 0, -1, INT64_MIN, INT64_MAX, (int64_t)UINT64_C(0x100000000), 123456789012345LL };
    for (unsigned i = 0; i < 6u; i++) {
        em_mov_imm_i(f, EIR2_T_I32, i, k_i32[i]);
        em_mov_imm_i(f, EIR2_T_I64, 6u + i, k_i64[i]);
    }
    em_mov_imm_i(f, EIR2_T_I32, 12, 0x11112222);
    em_mov_imm_i(f, EIR2_T_I32, 13, (int64_t)0x33334444);
    em_mov_imm_i(f, EIR2_T_I64, 14, (int64_t)UINT64_C(0xAAAABBBBCCCCDDDD));
    em_mov_imm_i(f, EIR2_T_I64, 15, (int64_t)UINT64_C(0x123456789ABCDEF0));

    int64_t off = 0;
    for (unsigned p = EIR2_ICMP_EQ; p <= EIR2_ICMP_SLE; p++) {
        unsigned a = p % 6u;
        unsigned b = (p + 2u) % 6u;
        em_ph_cmp_rr(f, EIR2_OP_ICMP, EIR2_T_I32, (uint8_t)p, 16, a, b);
        em_val3_rrr(f, EIR2_OP_SELECT, EIR2_T_I32, EIR2_T_I32, 17, 16, 12, 13);
        em_val3_rrr(f, EIR2_OP_SELECT, EIR2_T_I32, EIR2_T_I32, 18, 16, 13, 12);
        em_store_abs(f, EIR2_T_I32, 17, off);
        off += 4;
        em_store_abs(f, EIR2_T_I32, 18, off);
        off += 4;

        em_ph_icmp_ri(f, EIR2_T_I64, (uint8_t)p, 16, 6u + a, k_i64[b]);
        em_val2_ri(f, EIR2_OP_ADD, EIR2_T_I64, 19, 6u, 7); /* clobbers EFLAGS */
        em_val3_rrr(f, EIR2_OP_SELECT, EIR2_T_I64, EIR2_T_I64, 17, 16, 14, 15);
        em_store_abs(f, EIR2_T_I64, 17, off);
        off += 8;
        em_store_abs(f, EIR2_T_I64, 19, off);
        off += 8;
    }
    emit_ph_icmp_alias_and_chain(f, &off);

    em_mov_imm_i(f, EIR2_T_I32, 19, 0x55AA);
    em_store_abs(f, EIR2_T_I32, 19, off);
    em_store_abs(f, EIR2_T_I1, 16, off + 4);
    em_ret_void(f);

    em_mov_imm_i(f, EIR2_T_I32, 19, 0xAA55);
    em_store_abs(f, EIR2_T_I32, 19, off);
    em_ret_void(f);

    Buf pay = mb_finish(&mb);
    uint8_t mem[1024] = { 0 };
    CHECK(run_parity(&pay, (size_t)off + 8u, mem, NULL, NULL) == 0, "x64 icmp-select parity failed");
    buf_free(&pay);
    mb_free(&mb);
}

static void check_ph_icmp_select_witness(void) {
    ModB mb;
    mb_init(&mb);
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* f0 = mb_fn(&mb, sv, 1, 0, 0);
    em_ret_void(f0);
    Eir2Type pt[4] = { EIR2_T_I32, EIR2_T_I32, EIR2_T_I32, EIR2_T_I32 };
    Eir2Type rt[1] = { EIR2_T_I32 };
    uint32_t sig = mb_sig(&mb, pt, 4, rt, 1);
    FnB* f = mb_fn(&mb, sig, 1, 5, 0);
    em_ph_cmp_rr(f, EIR2_OP_ICMP, EIR2_T_I32, EIR2_ICMP_SLT, 4, 0, 1);
    em_val3_rrr(f, EIR2_OP_SELECT, EIR2_T_I32, EIR2_T_I32, 0, 4, 2, 3);
    unsigned rets[1] = { 0 };
    em_ret_regs(f, rets, 1);

    Buf pay = mb_finish(&mb);
    Eir2Module m;
    Eir2JitModule jm;
    if (ph_compile_module(&pay, &m, &jm, "icmp-select witness") == 0) {
        static const uint8_t k_setl[2] = { 0x0F, 0x9C };
        static const uint8_t k_cmovl[2] = { 0x0F, 0x4C };
        static const uint8_t k_cmovge[2] = { 0x0F, 0x4D };
        CHECK(!ph_code_contains(jm.code, jm.code_text_size, k_setl, sizeof(k_setl)),
              "icmp->select witness unexpectedly emitted setl (0F 9C)");
        CHECK(ph_code_contains(jm.code, jm.code_text_size, k_cmovl, sizeof(k_cmovl))
                  || ph_code_contains(jm.code, jm.code_text_size, k_cmovge, sizeof(k_cmovge)),
              "icmp->select witness did not emit cmovl/cmovge");
        eir2_jit_module_free(&jm);
        eir2_module_free(&m);
    }
    buf_free(&pay);
    mb_free(&mb);
}

/* ---- 3. Fused load.f32 + fpext.f64 --------------------------------------- */

static void emit_ph_load_f32_wrap_and_hilane(ModB* mb, FnB* f, int64_t* io_off) {
    int64_t out_off = *io_off;
    em_mov_imm_pool(f, EIR2_T_F32, 0, mb_f32(mb, -4.25f));
    em_store_abs(f, EIR2_T_F32, 0, 0);
    em_load_base(f, EIR2_T_F32, 5, 2, 1);
    em_val1_r(f, EIR2_OP_FPEXT, EIR2_T_F64, EIR2_T_F32, 5, 5);
    em_store_abs(f, EIR2_T_F64, 5, out_off);
    out_off += 8;

    em_ph_load_abs(f, EIR2_T_F32, 6, 16);
    em_val1_r(f, EIR2_OP_FPEXT, EIR2_T_F64, EIR2_T_F32, 7, 6);
    em_store_abs(f, EIR2_T_F32, 6, out_off);
    out_off += 8;
    em_store_abs(f, EIR2_T_F64, 7, out_off);
    out_off += 8;

    /* Hostile ADR-0006 high-lane zero check: deterministically dirty both v8 and
     * scratch xmm15 (X64_S1X, via immediate v2i64 store) with non-zero bits in
     * [127:64], run fused load.f32 + fpext.f64, then store.v2i64. */
    uint64_t dirty_v[2] = { UINT64_C(0x1111222233334444), UINT64_C(0xDEADBEEFCAFEBABE) };
    uint32_t dirty_idx = mb_v128(mb, dirty_v);
    em_mov_imm_pool(f, EIR2_T_V2I64, 8, dirty_idx);
    buf_u8(&f->ops, EIR2_OP_STORE);
    buf_u8(&f->ops, (uint8_t)EIR2_T_V2I64);
    buf_u8(&f->ops, EIR2_STORE_VAL_IMM);
    buf_sleb(&f->imms, out_off + 16);
    buf_uleb(&f->imms, dirty_idx);
    em_ph_load_abs(f, EIR2_T_F32, 8, 16);
    em_val1_r(f, EIR2_OP_FPEXT, EIR2_T_F64, EIR2_T_F32, 8, 8);
    em_store_abs(f, EIR2_T_V2I64, 8, out_off);
    out_off += 16;
    *io_off = out_off;
}

static void check_ph_load_f32_fpext_mode(uint8_t flags, const char* tag) {
    static const uint32_t k_in[8] = {
        0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x3fc00000u, 0x7f800000u, 0x7fc01234u, 0xffc05678u,
    };
    ModB mb;
    mb_init(&mb);
    mb.flags = flags;
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* f = mb_fn(&mb, sv, 1, 6, 16);

    for (unsigned i = 0; i < 8u; i++) {
        float fv = 0.0f;
        memcpy(&fv, &k_in[i], 4);
        em_mov_imm_pool(f, EIR2_T_F32, 0, mb_f32(&mb, fv));
        em_store_abs(f, EIR2_T_F32, 0, (int64_t)(i * 4u));
    }
    em_mov_imm_i(f, EIR2_T_PTR, 0, 0);
    em_mov_imm_i(f, EIR2_T_I32, 1, 2);
    em_mov_imm_i(f, EIR2_T_PTR, 2, (int64_t)UINT64_C(0xFFFFFFFF));

    int64_t out_off = 64;
    for (unsigned i = 0; i < 8u; i++) {
        unsigned slot = (i < 4u) ? (1u + i) : 13u;
        if (i == 0u) {
            em_ph_load_abs(f, EIR2_T_F32, slot, 0);
        } else if (i == 1u) {
            em_load_base(f, EIR2_T_F32, slot, 0, 4);
        } else if (i == 2u) {
            em_ph_load_idx(f, EIR2_T_F32, 2u, slot, 1, 0, 1, 0);
        } else if (i == 3u) {
            em_ph_load_idx(f, EIR2_T_F32, 2u, slot, 0, 0, 1, 4);
        } else {
            em_ph_load_abs(f, EIR2_T_F32, slot, (int64_t)(i * 4u));
        }
        em_val1_r(f, EIR2_OP_FPEXT, EIR2_T_F64, EIR2_T_F32, slot, slot);
        em_store_abs(f, EIR2_T_F64, slot, out_off);
        out_off += 8;
    }
    emit_ph_load_f32_wrap_and_hilane(&mb, f, &out_off);
    em_ret_void(f);

    Buf pay = mb_finish(&mb);
    uint8_t mem[256] = { 0 };
    CHECK(run_parity(&pay, (size_t)out_off, mem, NULL, NULL) == 0, "x64 load.f32+fpext parity failed (%s)", tag);
    uint64_t hi64 = 0;
    memcpy(&hi64, mem + out_off - 8, 8);
    CHECK(hi64 == 0u, "x64 load.f32+fpext leaked non-zero high lane (%s): 0x%016llx", tag, (unsigned long long)hi64);
    buf_free(&pay);
    mb_free(&mb);
}

static int ph_match_vex3(const uint8_t* p, uint8_t map_mask, uint8_t map_val, uint8_t pp, uint8_t opc) {
    if (p[0] != 0xC4u || (p[1] & map_mask) != map_val) {
        return 0;
    }
    return (p[2] & 0x87u) == pp && p[3] == opc;
}

static int ph_has_vex_cvtss2sd(const uint8_t* code, size_t len) {
    for (size_t i = 0; i + 4u <= len; i++) {
        if (ph_match_vex3(code + i, 0x3Fu, 0x01u, 0x02u, 0x5Au)) {
            return 1;
        }
    }
    return 0;
}

static void check_ph_load_f32_fpext_witness(void) {
    ModB mb;
    mb_init(&mb);
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* f0 = mb_fn(&mb, sv, 1, 0, 0);
    em_ret_void(f0);
    Eir2Type pt[1] = { EIR2_T_PTR };
    Eir2Type rt[1] = { EIR2_T_F64 };
    uint32_t sig = mb_sig(&mb, pt, 1, rt, 1);
    FnB* f = mb_fn(&mb, sig, 1, 1, 1);
    em_load_base(f, EIR2_T_F32, 0, 0, 16);
    em_val1_r(f, EIR2_OP_FPEXT, EIR2_T_F64, EIR2_T_F32, 0, 0);
    unsigned rets[1] = { 0 };
    em_ret_regs(f, rets, 1);

    Buf pay = mb_finish(&mb);
    Eir2Module m;
    Eir2JitModule jm;
    if (ph_compile_module(&pay, &m, &jm, "load.f32+fpext witness") == 0) {
        static const uint8_t k_sse_cvt1[4] = { 0xF3, 0x41, 0x0F, 0x5A };
        static const uint8_t k_sse_cvt2[4] = { 0xF3, 0x43, 0x0F, 0x5A };
        static const uint8_t k_movss_load[4] = { 0xF3, 0x41, 0x0F, 0x10 };
        static const uint8_t k_movss_load2[4] = { 0xF3, 0x43, 0x0F, 0x10 };
        if (x64_jit_host_has_avx()) {
            CHECK(ph_has_vex_cvtss2sd(jm.code, jm.code_text_size),
                  "load.f32+fpext AVX witness missing vcvtss2sd xmm, xmm, [r15+...]");
        } else {
            CHECK(ph_code_contains(jm.code, jm.code_text_size, k_sse_cvt1, 4)
                      || ph_code_contains(jm.code, jm.code_text_size, k_sse_cvt2, 4),
                  "load.f32+fpext SSE witness missing cvtss2sd xmm, [r15+...]");
        }
        CHECK(!ph_code_contains(jm.code, jm.code_text_size, k_movss_load, 4)
                  && !ph_code_contains(jm.code, jm.code_text_size, k_movss_load2, 4),
              "load.f32+fpext witness unexpectedly emitted separate movss load");
        eir2_jit_module_free(&jm);
        eir2_module_free(&m);
    }
    buf_free(&pay);
    mb_free(&mb);
}

/* ---- 4. Direct 32-bit cvtsi2sd / cvtsi2ss -------------------------------- */

static void check_ph_sitofp32_witness(void) {
    ModB mb;
    mb_init(&mb);
    uint32_t sv2 = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* f0 = mb_fn(&mb, sv2, 1, 0, 0);
    em_ret_void(f0);
    Eir2Type pt[1] = { EIR2_T_I32 };
    Eir2Type rt[1] = { EIR2_T_F64 };
    uint32_t sig = mb_sig(&mb, pt, 1, rt, 1);
    FnB* f = mb_fn(&mb, sig, 1, 1, 1);
    em_val1_r(f, EIR2_OP_SITOFP, EIR2_T_F64, EIR2_T_I32, 0, 0);
    unsigned rets[1] = { 0 };
    em_ret_regs(f, rets, 1);
    Buf pay = mb_finish(&mb);
    Eir2Module m;
    Eir2JitModule jm;
    if (ph_compile_module(&pay, &m, &jm, "sitofp32 witness") == 0) {
        static const uint8_t k_movsxd[4][2] = { { 0x48, 0x63 }, { 0x49, 0x63 }, { 0x4C, 0x63 }, { 0x4D, 0x63 } };
        for (unsigned k = 0; k < 4u; k++) {
            CHECK(!ph_code_contains(jm.code, jm.code_text_size, k_movsxd[k], 2),
                  "sitofp32 witness unexpectedly emitted movsxd");
        }
        eir2_jit_module_free(&jm);
        eir2_module_free(&m);
    }
    buf_free(&pay);
    mb_free(&mb);
}

static void check_ph_sitofp32_parity_and_witness(void) {
    static const uint64_t k_dirty[7] = {
        UINT64_C(0x0000000000000000), UINT64_C(0xFFFFFFFF00000001), UINT64_C(0x00000000FFFFFFFF),
        UINT64_C(0xDEADBEEF80000000), UINT64_C(0x123456787FFFFFFF), UINT64_C(0xCAFEBABE075BCD15),
        UINT64_C(0x00000001C522912F),
    };
    ModB mb;
    mb_init(&mb);
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* f = mb_fn(&mb, sv, 1, 16, 16);

    int64_t off = 0;
    for (unsigned i = 0; i < 7u; i++) {
        unsigned islot = (i < 4u) ? i : (12u + (i - 4u));
        unsigned vslot = (i < 4u) ? i : 13u;
        em_mov_imm_i(f, EIR2_T_I64, islot, (int64_t)k_dirty[i]);
        em_val1_r(f, EIR2_OP_SITOFP, EIR2_T_F64, EIR2_T_I32, vslot, islot);
        em_store_abs(f, EIR2_T_F64, vslot, off);
        off += 8;
        em_val1_r(f, EIR2_OP_SITOFP, EIR2_T_F32, EIR2_T_I32, vslot, islot);
        em_store_abs(f, EIR2_T_F32, vslot, off);
        off += 4;
        em_val1_r(f, EIR2_OP_UITOFP, EIR2_T_F64, EIR2_T_I32, vslot, islot);
        em_store_abs(f, EIR2_T_F64, vslot, off);
        off += 8;
    }
    em_ph_sitofp_imm32(f, EIR2_T_F64, 0, INT32_MIN);
    em_store_abs(f, EIR2_T_F64, 0, off);
    off += 8;
    em_ph_sitofp_imm32(f, EIR2_T_F32, 1, -12345);
    em_store_abs(f, EIR2_T_F32, 1, off);
    off += 4;
    em_mov_imm_i(f, EIR2_T_I64, 5, (int64_t)UINT64_C(0xFFFFFFFFFFFFFF80));
    em_val1_r(f, EIR2_OP_SITOFP, EIR2_T_F64, EIR2_T_I8, 2, 5);
    em_store_abs(f, EIR2_T_F64, 2, off);
    off += 8;
    em_val1_r(f, EIR2_OP_SITOFP, EIR2_T_F64, EIR2_T_I64, 3, 5);
    em_store_abs(f, EIR2_T_F64, 3, off);
    off += 8;
    em_ret_void(f);

    Buf pay = mb_finish(&mb);
    uint8_t mem[512] = { 0 };
    CHECK(run_parity(&pay, (size_t)off, mem, NULL, NULL) == 0, "x64 sitofp32 parity failed");
    buf_free(&pay);
    mb_free(&mb);
    check_ph_sitofp32_witness();
}

/* ---- 5. VEX fmod(x, +-1.0) ----------------------------------------------- */

static void check_ph_fmod_one_mode(uint8_t flags, const char* tag) {
    static const uint64_t k_x[24] = {
        UINT64_C(0x0000000000000000), /* +0.0 */
        UINT64_C(0x8000000000000000), /* -0.0 */
        UINT64_C(0x3ff0000000000000), /* +1.0 */
        UINT64_C(0xbff0000000000000), /* -1.0 */
        UINT64_C(0x4008000000000000), /* +3.0 */
        UINT64_C(0xc008000000000000), /* -3.0 */
        UINT64_C(0x3fe0000000000000), /* +0.5 */
        UINT64_C(0xbfe0000000000000), /* -0.5 */
        UINT64_C(0x4002000000000000), /* +2.25 */
        UINT64_C(0xc002000000000000), /* -2.25 */
        UINT64_C(0x3fefffffffffffff), /* 1.0 - ulp */
        UINT64_C(0xbfefffffffffffff), /* -1.0 + ulp */
        UINT64_C(0x7ff0000000000000), /* +Inf */
        UINT64_C(0xfff0000000000000), /* -Inf */
        UINT64_C(0x7ff8000000001234), /* +qNaN */
        UINT64_C(0xfff8000000005678), /* -qNaN */
        UINT64_C(0x0000000000000001), /* +min subnormal */
        UINT64_C(0x8000000000000001), /* -min subnormal */
        UINT64_C(0x000fffffffffffff), /* +max subnormal */
        UINT64_C(0x432fffffffffffff), /* 2^52 - 0.5 */
        UINT64_C(0x4330000000000000), /* +2^52 */
        UINT64_C(0xc330000000000000), /* -2^52 */
        UINT64_C(0x7fefffffffffffff), /* +DBL_MAX */
        UINT64_C(0xffefffffffffffff), /* -DBL_MAX */
    };
    ModB mb;
    mb_init(&mb);
    mb.flags = flags;
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* f = mb_fn(&mb, sv, 1, 2, 16);
    uint32_t p_one = mb_f64(&mb, 1.0);
    uint32_t p_mone = mb_f64(&mb, -1.0);

    int64_t off = 0;
    for (unsigned i = 0; i < 24u; i++) {
        double dv = 0.0;
        memcpy(&dv, &k_x[i], 8);
        uint32_t pi = mb_f64(&mb, dv);
        uint32_t div = (i & 1u) ? p_mone : p_one;
        /* dx != sx (reg -> reg) */
        em_mov_imm_pool(f, EIR2_T_F64, 0, pi);
        em_call_math_f64_fmod_imm(f, 1, 0, div);
        em_store_abs(f, EIR2_T_F64, 1, off);
        off += 8;
        /* dx == sx (in-place reg) */
        em_call_math_f64_fmod_imm(f, 0, 0, div);
        em_store_abs(f, EIR2_T_F64, 0, off);
        off += 8;
        /* spilled src -> spilled dst */
        em_mov_imm_pool(f, EIR2_T_F64, 13, pi);
        em_call_math_f64_fmod_imm(f, 14, 13, div);
        em_store_abs(f, EIR2_T_F64, 14, off);
        off += 8;
    }
    em_ret_void(f);

    Buf pay = mb_finish(&mb);
    uint8_t mem[1024] = { 0 };
    CHECK(run_parity(&pay, (size_t)off, mem, NULL, NULL) == 0, "x64 fmod(x,1) parity failed (%s)", tag);
    buf_free(&pay);
    mb_free(&mb);
}

static void em_ph_call_math_2rr(FnB* f, uint8_t callee, Eir2Type ty, unsigned dst, unsigned a, unsigned b) {
    buf_u8(&f->ops, EIR2_OP_CALL_MATH);
    buf_u8(&f->ops, callee);
    buf_u8(&f->ops, (uint8_t)ty);
    buf_u8(&f->ops, 2u);
    buf_slot(&f->regs, dst);
    buf_slot(&f->regs, a);
    buf_slot(&f->regs, b);
}

static void check_ph_fmod_callout_ftz(void) {
    /* Verify runtime callout fmod matches interpreter under EIR2_FLAG_FTZ:
     * non-unit divisor (imm + reg), register-held 1.0 divisor, subnormal divisor,
     * subnormal result from normal inputs, and v2f64 lane callouts. */
    ModB mb;
    mb_init(&mb);
    mb.flags = EIR2_FLAG_FTZ;
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* f = mb_fn(&mb, sv, 1, 2, 10);

    double sub_lo = 0.0, sub_hi = 0.0, dbl_min = 0.0, dbl_min_15 = 0.0;
    uint64_t b_sub_lo = UINT64_C(0x0000000000000001);
    uint64_t b_sub_hi = UINT64_C(0x000fffffffffffff);
    uint64_t b_dmin = UINT64_C(0x0010000000000000);
    uint64_t b_dmin15 = UINT64_C(0x0018000000000000);
    memcpy(&sub_lo, &b_sub_lo, 8);
    memcpy(&sub_hi, &b_sub_hi, 8);
    memcpy(&dbl_min, &b_dmin, 8);
    memcpy(&dbl_min_15, &b_dmin15, 8);

    uint32_t p_two = mb_f64(&mb, 2.0);
    em_mov_imm_pool(f, EIR2_T_F64, 0, mb_f64(&mb, sub_lo));
    em_mov_imm_pool(f, EIR2_T_F64, 1, mb_f64(&mb, sub_hi));
    em_mov_imm_pool(f, EIR2_T_F64, 2, mb_f64(&mb, 1.0));
    em_mov_imm_pool(f, EIR2_T_F64, 3, p_two);
    em_mov_imm_pool(f, EIR2_T_F64, 4, mb_f64(&mb, 1.5));
    em_mov_imm_pool(f, EIR2_T_F64, 5, mb_f64(&mb, dbl_min_15));
    em_mov_imm_pool(f, EIR2_T_F64, 6, mb_f64(&mb, dbl_min));

    int64_t off = 0;
    /* fmod(sub_lo, 2.0) imm */
    em_call_math_f64_fmod_imm(f, 7, 0, p_two);
    em_store_abs(f, EIR2_T_F64, 7, off);
    off += 8;
    /* fmod(sub_hi, 2.0) imm */
    em_call_math_f64_fmod_imm(f, 7, 1, p_two);
    em_store_abs(f, EIR2_T_F64, 7, off);
    off += 8;
    /* fmod(sub_hi, 2.0) reg */
    em_ph_call_math_2rr(f, EIR2_MATH_FMOD, EIR2_T_F64, 7, 1, 3);
    em_store_abs(f, EIR2_T_F64, 7, off);
    off += 8;
    /* fmod(sub_hi, 1.0) reg */
    em_ph_call_math_2rr(f, EIR2_MATH_FMOD, EIR2_T_F64, 7, 1, 2);
    em_store_abs(f, EIR2_T_F64, 7, off);
    off += 8;
    /* fmod(1.5, sub_lo) reg -> NaN */
    em_ph_call_math_2rr(f, EIR2_MATH_FMOD, EIR2_T_F64, 7, 4, 0);
    em_store_abs(f, EIR2_T_F64, 7, off);
    off += 8;
    /* fmod(1.5 * DBL_MIN, DBL_MIN) -> subnormal 0.5*DBL_MIN flushed to +0.0 */
    em_ph_call_math_2rr(f, EIR2_MATH_FMOD, EIR2_T_F64, 7, 5, 6);
    em_store_abs(f, EIR2_T_F64, 7, off);
    off += 8;
    /* v2f64 lane callout: {sub_hi, -sub_lo} fmod {2.0, 1.0} */
    uint64_t va[2] = { b_sub_hi, UINT64_C(0x8000000000000001) };
    double vb[2] = { 2.0, 1.0 };
    em_mov_imm_pool(f, EIR2_T_V2F64, 8, mb_v128(&mb, va));
    em_mov_imm_pool(f, EIR2_T_V2F64, 9, mb_v128(&mb, vb));
    em_ph_call_math_2rr(f, EIR2_MATH_FMOD, EIR2_T_V2F64, 7, 8, 9);
    em_store_abs(f, EIR2_T_V2F64, 7, off);
    off += 16;
    em_ret_void(f);

    Buf pay = mb_finish(&mb);
    uint8_t mem[128] = { 0 };
    CHECK(run_parity(&pay, (size_t)off, mem, NULL, NULL) == 0, "x64 fmod callout FTZ parity failed");
    buf_free(&pay);
    mb_free(&mb);
}

static int ph_has_vex_roundsd_trunc(const uint8_t* code, size_t len) {
    /* C4 <rxb 00011> <0 vvvv 0 01> 0B <modrm> 0B  (VROUNDSD map=3, pp=66, opc=0x0B, imm=0x0B). */
    for (size_t i = 0; i + 6u <= len; i++) {
        if (ph_match_vex3(code + i, 0x1Fu, 0x03u, 0x01u, 0x0Bu) && code[i + 5u] == 0x0Bu) {
            return 1;
        }
    }
    return 0;
}

static void check_ph_fmod_one_witness(void) {
    if (!x64_jit_host_has_sse41()) {
        return;
    }
    ModB mb;
    mb_init(&mb);
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* f0 = mb_fn(&mb, sv, 1, 0, 0);
    em_ret_void(f0);
    Eir2Type pt[1] = { EIR2_T_F64 };
    Eir2Type rt[1] = { EIR2_T_F64 };
    uint32_t sig = mb_sig(&mb, pt, 1, rt, 1);
    uint32_t p_one = mb_f64(&mb, 1.0);
    FnB* f = mb_fn(&mb, sig, 1, 0, 2);
    em_call_math_f64_fmod_imm(f, 1, 0, p_one);
    unsigned rets[1] = { 1 };
    em_ret_regs(f, rets, 1);

    Buf pay = mb_finish(&mb);
    Eir2Module m;
    Eir2JitModule jm;
    if (ph_compile_module(&pay, &m, &jm, "fmod(x,1) witness") == 0) {
        static const uint8_t k_pxor_s2x[4] = { 0x66, 0x45, 0x0F, 0xEF };
        static const uint8_t k_sse_roundsd[4] = { 0x66, 0x44, 0x0F, 0x3A };
        if (x64_jit_host_has_avx()) {
            CHECK(ph_has_vex_roundsd_trunc(jm.code, jm.code_text_size),
                  "fmod(x,1) AVX witness missing vroundsd trunc (C4 .. 0B .. 0B)");
            CHECK(!ph_code_contains(jm.code, jm.code_text_size, k_pxor_s2x, sizeof(k_pxor_s2x)),
                  "fmod(x,1) AVX witness unexpectedly emitted legacy pxor xmm12, xmm12");
        } else {
            CHECK(ph_code_contains(jm.code, jm.code_text_size, k_sse_roundsd, sizeof(k_sse_roundsd)),
                  "fmod(x,1) SSE witness missing roundsd (66 44 0F 3A 0B)");
        }
        eir2_jit_module_free(&jm);
        eir2_module_free(&m);
    }
    buf_free(&pay);
    mb_free(&mb);
}

static void run_ph_peephole_suite(void) {
    check_ph_fcmp_select_all_preds(0u, "rn");
    check_ph_fcmp_select_all_preds(EIR2_FLAG_FTZ, "ftz");
    check_ph_fcmp_select_witness();
    check_ph_ret_deferred_cmp_parity();
    check_ph_icmp_select_parity();
    check_ph_icmp_select_witness();
    check_ph_load_f32_fpext_mode(0u, "rn");
    check_ph_load_f32_fpext_mode(EIR2_FLAG_FTZ, "ftz");
    check_ph_load_f32_fpext_witness();
    check_ph_sitofp32_parity_and_witness();
    check_ph_fmod_one_mode(0u, "rn");
    check_ph_fmod_one_mode(EIR2_FLAG_FTZ, "ftz");
    check_ph_fmod_one_mode(EIR2_FLAG_RZ, "rz");
    check_ph_fmod_callout_ftz();
    check_ph_fmod_one_witness();
}

static void test_x64_peepholes(void) {
    printf("  x86-64 peepholes (FCMP/ICMP select, load.f32+fpext, sitofp32, fmod1; AVX + SSE) ... ");
    fflush(stdout);
    run_ph_peephole_suite();
    if (x64_jit_host_has_avx()) {
        x64_jit_set_avx_override(0);
        run_ph_peephole_suite();
        x64_jit_set_avx_override(-1);
    }
    printf("ok\n");
}
