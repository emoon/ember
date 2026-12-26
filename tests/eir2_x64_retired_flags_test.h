#pragma once

/*
 * eir2_x64_retired_flags_test.h — parity tests for retired EIR2_VAL_FLAG_NNAN
 * (fmin/fmax ±0.0 & NaN operand-order semantics) and forged EIR2_MEM_INBOUNDS
 * (0xFFFFFFFF+1 and 0x00000000-1 32-bit wrap) on x86-64 JIT vs C interpreter.
 * Included by tests/test_eir2_jit_x64.c after its ModB/FnB/run_parity helpers.
 */

static void em_minmax_flagged(FnB* f, Eir2Op op, Eir2Type ty, unsigned dst, unsigned a, unsigned b, uint8_t flags) {
    buf_u8(&f->ops, (uint8_t)op);
    buf_u8(&f->ops, (uint8_t)(ty | (ty << 4)));
    buf_u8(&f->ops, (uint8_t)(2u | flags));
    buf_slot(&f->regs, dst);
    buf_slot(&f->regs, a);
    buf_slot(&f->regs, b);
}

static void em_mem_flagged(FnB* f, Eir2Op op, Eir2Type ty, uint8_t flags, unsigned val_or_dst, unsigned addr_slot,
                           int64_t disp) {
    buf_u8(&f->ops, (uint8_t)op);
    buf_u8(&f->ops, (uint8_t)ty);
    buf_u8(&f->ops, flags);
    buf_slot(&f->regs, val_or_dst);
    buf_slot(&f->regs, addr_slot);
    buf_sleb(&f->imms, disp);
}

static const uint64_t k_ret_d64[5] = {
    UINT64_C(0x0000000000000000), /* +0.0 */
    UINT64_C(0x8000000000000000), /* -0.0 */
    UINT64_C(0x3ff8000000000000), /*  1.5 */
    UINT64_C(0x7ff8000000001234), /* qNaN A */
    UINT64_C(0x7ff8000000005678), /* qNaN B */
};
static const uint32_t k_ret_f32[5] = {
    0x00000000u, /* +0.0f */
    0x80000000u, /* -0.0f */
    0x3fc00000u, /*  1.5f */
    0x7fc01234u, /* qNaN A */
    0x7fc05678u, /* qNaN B */
};
static const unsigned k_ret_pairs[6][2] = { { 1, 0 }, { 0, 1 }, { 3, 2 }, { 2, 3 }, { 3, 4 }, { 4, 3 } };

static void emit_x64_minmax_case(FnB* f, Eir2Op op, uint8_t nnan, int64_t* off) {
    for (unsigned pi = 0; pi < 6u; pi++) {
        em_minmax_flagged(f, op, EIR2_T_F64, 14, k_ret_pairs[pi][0], k_ret_pairs[pi][1], nnan);
        em_store_abs(f, EIR2_T_F64, 14, *off);
        *off += 8;
        em_minmax_flagged(f, op, EIR2_T_F32, 15, 5u + k_ret_pairs[pi][0], 5u + k_ret_pairs[pi][1], nnan);
        em_store_abs(f, EIR2_T_F32, 15, *off);
        *off += 4;
    }
    em_minmax_flagged(f, op, EIR2_T_V4F32, 16, 10, 11, nnan);
    em_store_abs(f, EIR2_T_V4F32, 16, *off);
    *off += 16;
    em_minmax_flagged(f, op, EIR2_T_V2F64, 17, 12, 13, nnan);
    em_store_abs(f, EIR2_T_V2F64, 17, *off);
    *off += 16;
}

static void verify_x64_minmax_case(const uint8_t* mem, size_t* pos, unsigned tag, const uint32_t vb_f32[4],
                                   const uint64_t vb_f64[2]) {
    for (unsigned pi = 0; pi < 6u; pi++) {
        uint64_t got64 = 0;
        uint32_t got32 = 0;
        memcpy(&got64, mem + *pos, 8);
        *pos += 8;
        memcpy(&got32, mem + *pos, 4);
        *pos += 4;
        CHECK(got64 == k_ret_d64[k_ret_pairs[pi][1]], "x64 f64 minmax tag=%u pair=%u: 0x%016llx != 0x%016llx", tag, pi,
              (unsigned long long)got64, (unsigned long long)k_ret_d64[k_ret_pairs[pi][1]]);
        CHECK(got32 == k_ret_f32[k_ret_pairs[pi][1]], "x64 f32 minmax tag=%u pair=%u: 0x%08x != 0x%08x", tag, pi, got32,
              k_ret_f32[k_ret_pairs[pi][1]]);
    }
    CHECK(memcmp(mem + *pos, vb_f32, 16) == 0, "x64 v4f32 minmax tag=%u did not return second operand", tag);
    *pos += 16;
    CHECK(memcmp(mem + *pos, vb_f64, 16) == 0, "x64 v2f64 minmax tag=%u did not return second operand", tag);
    *pos += 16;
}

static void check_x64_retired_nnan_fmin_fmax_parity(void) {
    ModB mb;
    mb_init(&mb);
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* f = mb_fn(&mb, sv, 1, 2, 20);
    for (unsigned i = 0; i < 5u; i++) {
        double dv = 0.0;
        float fv = 0.0f;
        memcpy(&dv, &k_ret_d64[i], 8);
        memcpy(&fv, &k_ret_f32[i], 4);
        em_mov_imm_pool(f, EIR2_T_F64, i, mb_f64(&mb, dv));
        em_mov_imm_pool(f, EIR2_T_F32, 5u + i, mb_f32(&mb, fv));
    }
    uint32_t va_f32[4] = { k_ret_f32[1], k_ret_f32[0], k_ret_f32[3], k_ret_f32[2] };
    uint32_t vb_f32[4] = { k_ret_f32[0], k_ret_f32[1], k_ret_f32[2], k_ret_f32[3] };
    uint64_t va_f64[2] = { k_ret_d64[1], k_ret_d64[2] };
    uint64_t vb_f64[2] = { k_ret_d64[0], k_ret_d64[3] };
    em_mov_imm_pool(f, EIR2_T_V4F32, 10, mb_v128(&mb, va_f32));
    em_mov_imm_pool(f, EIR2_T_V4F32, 11, mb_v128(&mb, vb_f32));
    em_mov_imm_pool(f, EIR2_T_V2F64, 12, mb_v128(&mb, va_f64));
    em_mov_imm_pool(f, EIR2_T_V2F64, 13, mb_v128(&mb, vb_f64));

    int64_t off = 0;
    for (unsigned tag = 0; tag < 4u; tag++) {
        Eir2Op op = (tag & 1u) ? EIR2_OP_FMAX : EIR2_OP_FMIN;
        uint8_t nnan = (tag & 2u) ? EIR2_VAL_FLAG_NNAN : 0u;
        emit_x64_minmax_case(f, op, nnan, &off);
    }
    em_ret_void(f);

    Buf pay = mb_finish(&mb);
    uint8_t mem[1024] = { 0 };
    if (run_parity(&pay, (size_t)off, mem, NULL, NULL) == 0) {
        size_t pos = 0;
        for (unsigned tag = 0; tag < 4u; tag++) {
            verify_x64_minmax_case(mem, &pos, tag, vb_f32, vb_f64);
        }
    }
    buf_free(&pay);
    mb_free(&mb);
}

static void check_x64_forged_mem_inbounds_wrap_hi(void) {
    /* 0xFFFFFFFF + 1 wraps to 0x00000000 even with forged EIR2_MEM_INBOUNDS. */
    ModB mb;
    mb_init(&mb);
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* f = mb_fn(&mb, sv, 1, 6, 0);
    em_mov_imm_i(f, EIR2_T_PTR, 0, (int64_t)UINT64_C(0xFFFFFFFF));
    em_mov_imm_i(f, EIR2_T_I32, 1, 0x11223344);
    em_mem_flagged(f, EIR2_OP_STORE, EIR2_T_I32, (uint8_t)(EIR2_MEM_HAS_BASE | EIR2_MEM_INBOUNDS), 1, 0, 1);
    em_mem_flagged(f, EIR2_OP_LOAD, EIR2_T_I32, (uint8_t)(EIR2_MEM_HAS_BASE | EIR2_MEM_INBOUNDS), 2, 0, 1);
    em_store_abs(f, EIR2_T_I32, 2, 4);

    em_mov_imm_i(f, EIR2_T_I32, 3, (int64_t)UINT64_C(0xFFFFFFFF));
    em_mov_imm_i(f, EIR2_T_I32, 4, 0x55667788);
    em_mem_flagged(f, EIR2_OP_STORE, EIR2_T_I32, (uint8_t)(EIR2_MEM_HAS_INDEX | EIR2_MEM_INBOUNDS), 4, 3, 1);
    em_mem_flagged(f, EIR2_OP_LOAD, EIR2_T_I32, (uint8_t)(EIR2_MEM_HAS_INDEX | EIR2_MEM_INBOUNDS), 5, 3, 1);
    em_store_abs(f, EIR2_T_I32, 5, 8);
    em_ret_void(f);

    Buf pay = mb_finish(&mb);
    uint8_t mem[64] = { 0 };
    if (run_parity(&pay, 16, mem, NULL, NULL) == 0) {
        uint32_t v0 = 0, v4 = 0, v8 = 0;
        memcpy(&v0, mem + 0, 4);
        memcpy(&v4, mem + 4, 4);
        memcpy(&v8, mem + 8, 4);
        CHECK(v0 == 0x55667788u && v4 == 0x11223344u && v8 == 0x55667788u,
              "x64 0xFFFFFFFF+1 inbounds wrap wrong: 0x%x 0x%x 0x%x", v0, v4, v8);
    }
    buf_free(&pay);
    mb_free(&mb);
}

static void check_x64_forged_mem_inbounds_wrap_lo(void) {
    /* 0x00000000 - 1 wraps to 0xFFFFFFFF (not base - 1) even with forged EIR2_MEM_INBOUNDS. */
    ModB mb;
    mb_init(&mb);
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* f = mb_fn(&mb, sv, 1, 5, 0);
    em_mov_imm_i(f, EIR2_T_PTR, 0, 0);
    em_mov_imm_i(f, EIR2_T_I32, 1, 0);
    em_mov_imm_i(f, EIR2_T_I8, 4, 0x5B);
    em_mem_flagged(f, EIR2_OP_LOAD, EIR2_T_I8, (uint8_t)(EIR2_MEM_HAS_BASE | EIR2_MEM_INBOUNDS), 2, 0, -1);
    em_store_abs(f, EIR2_T_I8, 2, 0);
    em_mem_flagged(f, EIR2_OP_LOAD, EIR2_T_I8, (uint8_t)(EIR2_MEM_HAS_INDEX | EIR2_MEM_INBOUNDS), 3, 1, -1);
    em_store_abs(f, EIR2_T_I8, 3, 1);
    em_mem_flagged(f, EIR2_OP_STORE, EIR2_T_I8, (uint8_t)(EIR2_MEM_HAS_BASE | EIR2_MEM_INBOUNDS), 4, 0, -1);
    em_ret_void(f);

    Buf pay = mb_finish(&mb);
    char err[256] = { 0 };
    Eir2Module m;
    Eir2JitModule jm;
    Eir2Mem mi, mj;
    CHECK(eir2_module_parse(pay.data, pay.len, &m, err, sizeof(err)) == 0, "parse 0-1: %s", err);
    CHECK(eir2_jit_compile_module(&m, &jm, err, sizeof(err)) == 0, "compile 0-1: %s", err);
    CHECK(eir2_mem_reserve(&mi, EIR2_MEM_RESERVE, err, sizeof(err)) == 0, "reserve mi 0-1: %s", err);
    CHECK(eir2_jit_mem_reserve(&mj, EIR2_MEM_RESERVE, err, sizeof(err)) == 0, "reserve mj 0-1: %s", err);
    mi.base[0xFFFFFFFFu] = 0xA7u;
    mj.base[0xFFFFFFFFu] = 0xA7u;

    Eir2ExecCtx ci = { 0 };
    ci.mem = mi.base;
    ci.mem_size = EIR2_MEM_RESERVE;
    ci.alloca_sp = 1u << 20;
    ci.alloca_limit = (1u << 20) - (1u << 16);
    Eir2ExecCtx cj = ci;
    cj.mem = mj.base;

    CHECK(eir2_exec(&m, m.entry_func, &ci, err, sizeof(err)) == 0, "interp 0x00000000-1 failed: %s", err);
    CHECK(eir2_jit_exec(&jm, &cj, err, sizeof(err)) == 0, "x64 JIT 0x00000000-1 failed: %s", err);
    CHECK(mi.base[0] == 0xA7u && mi.base[1] == 0xA7u && mi.base[0xFFFFFFFFu] == 0x5Bu,
          "interp 0x00000000-1 wrap mismatch: 0x%02x 0x%02x 0x%02x", mi.base[0], mi.base[1], mi.base[0xFFFFFFFFu]);
    CHECK(mj.base[0] == mi.base[0] && mj.base[1] == mi.base[1] && mj.base[0xFFFFFFFFu] == mi.base[0xFFFFFFFFu],
          "x64 JIT 0x00000000-1 wrap diverged: 0x%02x 0x%02x 0x%02x", mj.base[0], mj.base[1], mj.base[0xFFFFFFFFu]);

    eir2_jit_mem_free(&mj);
    eir2_mem_free(&mi);
    eir2_jit_module_free(&jm);
    eir2_module_free(&m);
    buf_free(&pay);
    mb_free(&mb);
}

static void check_x64_indexed_addr_wrap32(void) {
    /* 32-bit wrapping for [base + idx<<scale + disp] and [idx<<scale + disp] across interp & x64 JIT. */
    ModB mb;
    mb_init(&mb);
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* f = mb_fn(&mb, sv, 1, 8, 0);
    em_mov_imm_i(f, EIR2_T_I32, 0, (int64_t)UINT64_C(0x80000010));
    em_mov_imm_i(f, EIR2_T_I32, 1, (int64_t)UINT64_C(0x20000001));
    em_mov_imm_i(f, EIR2_T_I32, 2, (int64_t)UINT64_C(0x40000002));
    em_mov_imm_i(f, EIR2_T_I32, 3, 0x50607080);
    em_mov_imm_i(f, EIR2_T_I32, 4, 0x90A0B0C0);

    /* (uint32_t)(0x80000010 + (0x20000001 << 2) + 12) == 0x20 */
    buf_u8(&f->ops, EIR2_OP_STORE);
    buf_u8(&f->ops, EIR2_T_I32);
    buf_u8(&f->ops, (uint8_t)(EIR2_MEM_HAS_BASE | EIR2_MEM_HAS_INDEX | (2u << EIR2_MEM_SCALE_SHIFT)));
    buf_slot(&f->regs, 3);
    buf_slot(&f->regs, 0);
    buf_slot(&f->regs, 1);
    buf_sleb(&f->imms, 12);

    buf_u8(&f->ops, EIR2_OP_LOAD);
    buf_u8(&f->ops, EIR2_T_I32);
    buf_u8(&f->ops, (uint8_t)(EIR2_MEM_HAS_BASE | EIR2_MEM_HAS_INDEX | (2u << EIR2_MEM_SCALE_SHIFT)));
    buf_slot(&f->regs, 5);
    buf_slot(&f->regs, 0);
    buf_slot(&f->regs, 1);
    buf_sleb(&f->imms, 12);
    em_store_abs(f, EIR2_T_I32, 5, 4);

    /* (uint32_t)((0x40000002 << 2) + 16) == 0x18 */
    em_mem_flagged(f, EIR2_OP_STORE, EIR2_T_I32, (uint8_t)(EIR2_MEM_HAS_INDEX | (2u << EIR2_MEM_SCALE_SHIFT)), 4, 2,
                   16);
    em_mem_flagged(f, EIR2_OP_LOAD, EIR2_T_I32, (uint8_t)(EIR2_MEM_HAS_INDEX | (2u << EIR2_MEM_SCALE_SHIFT)), 6, 2, 16);
    em_store_abs(f, EIR2_T_I32, 6, 8);
    em_ret_void(f);

    Buf pay = mb_finish(&mb);
    uint8_t mem[64] = { 0 };
    if (run_parity(&pay, 48, mem, NULL, NULL) == 0) {
        uint32_t v4 = 0, v8 = 0, v24 = 0, v32 = 0;
        memcpy(&v4, mem + 4, 4);
        memcpy(&v8, mem + 8, 4);
        memcpy(&v24, mem + 24, 4);
        memcpy(&v32, mem + 32, 4);
        CHECK(v4 == 0x50607080u && v32 == 0x50607080u && v8 == 0x90A0B0C0u && v24 == 0x90A0B0C0u,
              "x64 indexed wrap32 wrong: 0x%x 0x%x 0x%x 0x%x", v4, v8, v24, v32);
    }
    buf_free(&pay);
    mb_free(&mb);
}

static void test_retired_nnan_and_mem_inbounds_parity(void) {
    printf("  retired NNAN fmin/fmax & forged MEM_INBOUNDS 32-bit wrap parity ... ");
    fflush(stdout);
    check_x64_retired_nnan_fmin_fmax_parity();
    check_x64_forged_mem_inbounds_wrap_hi();
    check_x64_forged_mem_inbounds_wrap_lo();
    check_x64_indexed_addr_wrap32();
    printf("ok\n");
}
