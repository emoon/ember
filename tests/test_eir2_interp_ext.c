/*
 * test_eir2_interp_ext.c — extended EIR v2 interpreter tests: built-in MS-GSM
 * decode, HOST_PARALLEL_FOR, single-rounding i64->f32, zero-len memset, and
 * large PCOPY scanning.
 */

#include "test_eir2_interp_internal.h"

#include <string.h>

typedef struct {
    unsigned dst_slot;
    uint64_t live_i;
    int64_t dst_va;
    int64_t src_va;
    int64_t src_bytes;
    int64_t dst_samples;
} GsmCallSpec;

static void emit_gsm_call_imm(FuncBuild* f, const GsmCallSpec* s) {
    buf_u8(&f->ops, (uint8_t)EIR2_OP_CALL_RUNTIME);
    buf_u8(&f->ops, EIR2_CALL_HAS_IMM);
    buf_u8(&f->ops, 0x0Fu);
    buf_uleb(&f->imms, EIR2_INTRIN_GSM_DECODE);
    buf_slot(&f->regs, s->dst_slot);
    buf_sleb(&f->imms, s->dst_va);
    buf_sleb(&f->imms, s->src_va);
    buf_sleb(&f->imms, s->src_bytes);
    buf_sleb(&f->imms, s->dst_samples);
}

static uint32_t fnv1a_bytes(const uint8_t* data, uint32_t len) {
    uint32_t h = 0x811C9DC5u;
    for (uint32_t k = 0; k < len; k++) {
        h ^= (uint32_t)data[k];
        h *= 0x01000193u;
    }
    return h;
}

static void test_builtin_gsm_decode_valid(void) {
    ModBuild mg;
    mod_init(&mg);
    uint32_t s_void = mod_add_sig(&mg, NULL, 0, NULL, 0);
    FuncBuild* fg = mod_add_func(&mg, s_void, 1, 3, 0);
    GsmCallSpec c0 = { 0, 0, 0x400, 0x200, 130, 640 };
    GsmCallSpec c1 = { 1, UINT64_C(1) << 0, 0x100, 0x200, 0, 0 };
    emit_gsm_call_imm(fg, &c0);
    emit_gsm_call_imm(fg, &c1);
    emit_store_abs(fg, EIR2_T_I32, 0, 0x10);
    emit_store_abs(fg, EIR2_T_I32, 1, 0x14);
    emit_ret_void(fg);

    Buf pay = mod_finish(&mg);
    Eir2Mem mem;
    char err[256] = { 0 };
    CHECK(eir2_mem_reserve(&mem, 64u * 1024u, err, sizeof(err)) == 0, "gsm builtin mem reserve: %s", err);
    uint32_t seed = 0xC0FFEE42u;
    for (uint32_t k = 0; k < 130u; k++) {
        seed = seed * 1664525u + 1013904223u;
        mem.base[0x200u + k] = (uint8_t)(seed >> 24);
    }
    Eir2ExecCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.mem = mem.base;
    ctx.mem_size = 64u * 1024u;
    ctx.alloca_sp = 64u * 1024u;
    ctx.alloca_limit = 32u * 1024u;
    CHECK(eir2_exec_payload(pay.data, pay.len, &ctx, err, sizeof(err)) == 0, "built-in gsm_decode interp failed: %s",
          err);
    CHECK(read_u32(mem.base, 0x10) == 640u && read_u32(mem.base, 0x14) == 0u, "built-in gsm_decode ret mismatch");
    uint32_t h = fnv1a_bytes(mem.base + 0x400u, 1280u);
    CHECK(h == 0x6a890886u, "built-in gsm_decode PCM hash mismatch: 0x%08x", h);
    eir2_mem_free(&mem);
    buf_free(&pay);
    mod_free(&mg);
}

static void test_builtin_gsm_decode_reject(void) {
    const struct {
        int install_cb;
        int32_t src_bytes;
        int32_t dst_samples;
    } bad_cases[4] = {
        { 0, 4, 4 },
        { 0, 64, 320 },
        { 1, -1, 4 },
        { 1, 4, -1 },
    };
    for (int i = 0; i < 4; i++) {
        ModBuild mg;
        mod_init(&mg);
        uint32_t s_void = mod_add_sig(&mg, NULL, 0, NULL, 0);
        FuncBuild* fg = mod_add_func(&mg, s_void, 1, 1, 0);
        GsmCallSpec cs = { 0, 0, 0x400, 0x300, bad_cases[i].src_bytes, bad_cases[i].dst_samples };
        emit_gsm_call_imm(fg, &cs);
        emit_ret_void(fg);

        RuntimeTestState rst = { 0, 0, 0, 0 };
        Eir2ExecCtx ctx;
        memset(&ctx, 0, sizeof(ctx));
        if (bad_cases[i].install_cb) {
            ctx.runtime_ud = &rst;
            ctx.gsm_decode_cb = test_gsm_decode_cb;
        }
        Eir2Mem mem;
        char err[256] = { 0 };
        CHECK(run_mod_guard(&mg, 64u * 1024u, &mem, &ctx, err, sizeof(err)) != 0,
              "expected gsm_decode bad case %d to fail", i);
        eir2_mem_free(&mem);
        mod_free(&mg);
    }
}

static void emit_parallel_for_imm(FuncBuild* f, uint64_t live_i, uint64_t live_v, int64_t tbl, int64_t count,
                                  int64_t ctx_va) {
    (void)live_i;
    (void)live_v;
    buf_u8(&f->ops, (uint8_t)EIR2_OP_CALL_RUNTIME);
    buf_u8(&f->ops, EIR2_CALL_HAS_IMM);
    buf_u8(&f->ops, 0x07u);
    buf_uleb(&f->imms, EIR2_INTRIN_HOST_PARALLEL_FOR);
    buf_sleb(&f->imms, tbl);
    buf_sleb(&f->imms, count);
    buf_sleb(&f->imms, ctx_va);
}

static uint32_t init_parallel_worker_mod(ModBuild* mb, uint16_t f0_i, uint16_t f0_v, uint16_t fw_i, FuncBuild** out_f0,
                                         FuncBuild** out_fw) {
    mod_init(mb);
    uint32_t s_void = mod_add_sig(mb, NULL, 0, NULL, 0);
    Eir2Type wp[2] = { EIR2_T_I32, EIR2_T_I32 };
    uint32_t s_wrk = mod_add_sig(mb, wp, 2, NULL, 0);
    *out_f0 = mod_add_func(mb, s_void, 1, f0_i, f0_v);
    *out_fw = mod_add_func(mb, s_wrk, 1, fw_i, 0);
    uint32_t ent[1] = { 1 };
    return mod_add_icall_table(mb, s_wrk, ent, 1);
}

static void test_parallel_for_interp_exec(void) {
    ModBuild mb;
    FuncBuild* f0 = NULL;
    FuncBuild* fw = NULL;
    uint32_t tbl = init_parallel_worker_mod(&mb, 4, 2, 5, &f0, &fw);
    uint32_t d_keep = mod_add_f64(&mb, 42.5);

    emit_bin_ri(fw, EIR2_OP_MUL, EIR2_T_I32, 2, 0, 13);
    emit_bin_ri(fw, EIR2_OP_ADD, EIR2_T_I32, 2, 2, 7);
    emit_bin_ri(fw, EIR2_OP_SHL, EIR2_T_I32, 3, 0, 2);
    emit_bin_rr(fw, EIR2_OP_ADD, EIR2_T_I32, 3, 3, 1);
    buf_u8(&fw->ops, (uint8_t)EIR2_OP_STORE);
    buf_u8(&fw->ops, (uint8_t)EIR2_T_I32);
    buf_u8(&fw->ops, EIR2_MEM_HAS_BASE);
    buf_slot(&fw->regs, 2);
    buf_slot(&fw->regs, 3);
    buf_sleb(&fw->imms, 0);
    emit_ret_void(fw);

    emit_mov_imm_i(f0, EIR2_T_I32, 0, 0x13579BDF);
    emit_mov_imm_pool(f0, EIR2_T_F64, 0, d_keep);
    emit_parallel_for_imm(f0, 0x01u, 0x01u, (int64_t)tbl, 16, 0x100);
    emit_parallel_for_imm(f0, 0x01u, 0x01u, (int64_t)tbl, 0, 0x200);
    emit_store_abs(f0, EIR2_T_I32, 0, 0x10);
    emit_store_abs(f0, EIR2_T_F64, 0, 0x18);
    emit_ret_void(f0);

    Eir2Mem mem;
    char err[256];
    CHECK(run_mod_guard(&mb, 64u * 1024u, &mem, NULL, err, sizeof(err)) == 0, "parallel_for interp failed: %s", err);
    for (uint32_t i = 0; i < 16u; i++) {
        CHECK(read_u32(mem.base, 0x100u + i * 4u) == i * 13u + 7u, "parallel_for item %u mismatch", i);
    }
    CHECK(read_u32(mem.base, 0x200u) == 0u && read_u32(mem.base, 0x10u) == 0x13579BDFu
              && read_f64(mem.base, 0x18u) == 42.5,
          "parallel_for count=0 or live register preservation mismatch");
    eir2_mem_free(&mem);
    mod_free(&mb);
}

static void test_parallel_for_interp_bad_counts(void) {
    const int64_t bad_counts[2] = { -1, (int64_t)(EIR2_MAX_PARALLEL_FOR_COUNT + 1u) };
    for (int i = 0; i < 2; i++) {
        ModBuild mb;
        FuncBuild* f0 = NULL;
        FuncBuild* fw = NULL;
        uint32_t tbl = init_parallel_worker_mod(&mb, 0, 0, 2, &f0, &fw);
        emit_ret_void(fw);
        emit_parallel_for_imm(f0, 0, 0, (int64_t)tbl, bad_counts[i], 0);
        emit_ret_void(f0);

        Eir2Mem mem;
        char err[256] = { 0 };
        CHECK(run_mod_guard(&mb, 64u * 1024u, &mem, NULL, err, sizeof(err)) != 0,
              "expected parallel_for bad count %lld to fail", (long long)bad_counts[i]);
        CHECK(strstr(err, "out of bounds") != NULL, "bad count %lld unexpected err: %s", (long long)bad_counts[i], err);
        eir2_mem_free(&mem);
        mod_free(&mb);
    }
}

static void test_parallel_for_interp_forbidden(void) {
    const char* want_sub[2] = { "nested", "host_commit" };
    for (int kind = 0; kind < 2; kind++) {
        ModBuild mb;
        FuncBuild* f0 = NULL;
        FuncBuild* fw = NULL;
        uint32_t tbl = init_parallel_worker_mod(&mb, 0, 0, 3, &f0, &fw);
        emit_parallel_for_imm(f0, 0, 0, (int64_t)tbl, 2, 0);
        emit_ret_void(f0);
        if (kind == 0) {
            emit_parallel_for_imm(fw, 0, 0, (int64_t)tbl, 1, 0);
        } else {
            buf_u8(&fw->ops, (uint8_t)EIR2_OP_CALL_RUNTIME);
            buf_u8(&fw->ops, EIR2_CALL_HAS_IMM);
            buf_u8(&fw->ops, 0x01u);
            buf_uleb(&fw->imms, EIR2_INTRIN_HOST_COMMIT);
            buf_slot(&fw->regs, 2);
            buf_sleb(&fw->imms, 100);
        }
        emit_ret_void(fw);

        Eir2Mem mem;
        char err[256] = { 0 };
        CHECK(run_mod_guard(&mb, 64u * 1024u, &mem, NULL, err, sizeof(err)) != 0,
              "expected worker forbidden op kind=%d to fail", kind);
        CHECK(strstr(err, want_sub[kind]) != NULL, "forbidden kind=%d unexpected err: %s", kind, err);
        eir2_mem_free(&mem);
        mod_free(&mb);
    }
}

static void test_parallel_for_interp_cancel(void) {
    ModBuild mb;
    FuncBuild* f0 = NULL;
    FuncBuild* fw = NULL;
    uint32_t tbl = init_parallel_worker_mod(&mb, 0, 0, 2, &f0, &fw);
    emit_ret_void(fw);
    emit_parallel_for_imm(f0, 0, 0, (int64_t)tbl, 5000, 0);
    emit_ret_void(f0);

    volatile int cancel = 1;
    Eir2ExecCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.cancel_flag = &cancel;
    Eir2Mem mem;
    char err[256] = { 0 };
    CHECK(run_mod_guard(&mb, 64u * 1024u, &mem, &ctx, err, sizeof(err)) != 0,
          "expected cancelled parallel_for to fail");
    CHECK(strstr(err, "cancelled") != NULL, "expected 'cancelled' err, got: %s", err);
    eir2_mem_free(&mem);
    mod_free(&mb);
}

static void test_itofp_single_rounding_interp(void) {
    const uint64_t v_pos = (UINT64_C(1) << 54) + (UINT64_C(1) << 30) + 1u;
    const uint64_t v_u64 = (UINT64_C(1) << 63) + (UINT64_C(1) << 39) + 1u;
    uint8_t vec_bytes[16];
    memcpy(vec_bytes, &v_pos, 8);
    memcpy(vec_bytes + 8, &v_u64, 8);

    ModBuild mb;
    mod_init(&mb);
    uint32_t vp = mod_add_v128(&mb, vec_bytes);
    uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
    FuncBuild* f = mod_add_func(&mb, s0, 1, 2, 5);
    emit_mov_imm_i(f, EIR2_T_I64, 0, (int64_t)v_pos);
    emit_mov_imm_i(f, EIR2_T_I64, 1, (int64_t)v_u64);
    emit_un_r(f, EIR2_OP_SITOFP, EIR2_T_F32, EIR2_T_I64, 0, 0);
    emit_un_r(f, EIR2_OP_UITOFP, EIR2_T_F32, EIR2_T_I64, 1, 1);
    emit_mov_imm_pool(f, EIR2_T_V2I64, 2, vp);
    emit_un_r(f, EIR2_OP_SITOFP, EIR2_T_V2F32, EIR2_T_V2I64, 3, 2);
    emit_un_r(f, EIR2_OP_UITOFP, EIR2_T_V2F32, EIR2_T_V2I64, 4, 2);
    emit_store_abs(f, EIR2_T_F32, 0, 0);
    emit_store_abs(f, EIR2_T_F32, 1, 4);
    emit_store_abs(f, EIR2_T_V2F32, 3, 8);
    emit_store_abs(f, EIR2_T_V2F32, 4, 16);
    emit_ret_void(f);

    Eir2Mem mem;
    char err[256] = { 0 };
    CHECK(run_mod_guard(&mb, 4096, &mem, NULL, err, sizeof(err)) == 0, "itofp interp failed: %s", err);
    float want[6] = { (float)(int64_t)v_pos, (float)v_u64, (float)(int64_t)v_pos,
                      (float)(int64_t)v_u64, (float)v_pos, (float)v_u64 };
    CHECK(memcmp(mem.base, want, sizeof(want)) == 0, "interp i64->f32 / v2i64->v2f32 double-rounding mismatch");
    eir2_mem_free(&mem);
    mod_free(&mb);
}

static void test_memset0_oob_interp(void) {
    ModBuild mb;
    mod_init(&mb);
    uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
    FuncBuild* f = mod_add_func(&mb, s0, 1, 1, 0);
    emit_mov_imm_i(f, EIR2_T_I64, 0, (int64_t)UINT64_C(0xFFFF0000));
    buf_u8(&f->ops, (uint8_t)EIR2_OP_MEMSET);
    buf_u8(&f->ops, EIR2_MEM_HAS_BASE);
    buf_slot(&f->regs, 0);
    buf_sleb(&f->imms, 0);
    buf_sleb(&f->imms, 0x5A);
    buf_uleb(&f->imms, 0);
    emit_ret_void(f);

    Eir2Mem mem;
    char err[256] = { 0 };
    CHECK(run_mod_guard(&mb, 4096, &mem, NULL, err, sizeof(err)) == 0, "memset len=0 OOB addr failed: %s", err);
    eir2_mem_free(&mem);
    mod_free(&mb);
}

static void test_large_pcopy_scan_interp(void) {
    const unsigned kN = 80u;
    ModBuild mb;
    mod_init(&mb);
    uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
    FuncBuild* f = mod_add_func(&mb, s0, 2, (uint16_t)kN, 0);
    for (unsigned i = 0; i < kN; i++) {
        emit_mov_imm_i(f, EIR2_T_I32, i, (int64_t)(i + 1u));
    }
    emit_br(f, 1);
    buf_u8(&f->ops, (uint8_t)EIR2_OP_PCOPY);
    buf_uleb(&f->imms, kN);
    for (unsigned i = 0; i < kN; i++) {
        buf_u8(&f->ops, (uint8_t)EIR2_T_I32);
        buf_slot(&f->regs, i);
        buf_slot(&f->regs, (i + 1u) % kN);
    }
    emit_store_abs(f, EIR2_T_I32, 0, 0);
    emit_store_abs(f, EIR2_T_I32, kN - 1u, 4);
    emit_ret_void(f);

    Eir2Mem mem;
    char err[256] = { 0 };
    CHECK(run_mod_guard(&mb, 4096, &mem, NULL, err, sizeof(err)) == 0, "large pcopy scan/exec failed: %s", err);
    uint32_t r0 = read_u32(mem.base, 0);
    uint32_t r79 = read_u32(mem.base, 4);
    CHECK(r0 == 2u && r79 == 1u, "large pcopy results wrong: r0=%u r79=%u", r0, r79);
    eir2_mem_free(&mem);
    mod_free(&mb);
}

void run_eir2_interp_ext_tests(void) {
    test_builtin_gsm_decode_valid();
    test_builtin_gsm_decode_reject();
    test_parallel_for_interp_exec();
    test_parallel_for_interp_bad_counts();
    test_parallel_for_interp_forbidden();
    test_parallel_for_interp_cancel();
    test_itofp_single_rounding_interp();
    test_memset0_oob_interp();
    test_large_pcopy_scan_interp();
}
