#pragma once

/* Per-point narrow32 forward must-analysis, ADR 0006 containment across loop
 * back edges / joins / self-def loads / PCOPY / entry-block back edges, and
 * single-decode shared-analysis equivalence tests. Included by test_eir2_jit_x64.c. */

static uint32_t read_u32_mem(const uint8_t* mem, size_t off) {
    uint32_t v = 0;
    memcpy(&v, mem + off, sizeof(v));
    return v;
}

static void parse_and_regalloc_x64(const Buf* pay, uint8_t caps, Eir2Module* mod, Eir2JitModuleRegalloc* ra,
                                   const char* tag) {
    char err[256] = { 0 };
    CHECK(eir2_module_parse(pay->data, pay->len, mod, err, sizeof(err)) == 0, "%s parse: %s", tag, err);
    Eir2JitRegallocAbi ra_abi = { 12u, 12u, 0x1DDu, 0xFFFu, 0xFFFu, caps };
    CHECK(eir2_jit_compute_regalloc(mod, &ra_abi, ra) == 0, "%s regalloc", tag);
}

static void check_n32_bb_bit(const Eir2JitFuncRegalloc* fra, uint32_t bb, unsigned slot, unsigned expect,
                             const char* msg) {
    uint64_t mask = (fra->bb_narrow32_in && bb < fra->bb_count) ? fra->bb_narrow32_in[bb] : 0ull;
    unsigned got = (unsigned)((mask >> slot) & 1u);
    CHECK(fra->bb_narrow32_in != NULL && bb < fra->bb_count && got == expect, "%s (mask=0x%llx)", msg,
          (unsigned long long)mask);
}

static void em_icall_1(FnB* f, uint8_t op, uint32_t tidx, uint32_t sig, int has_dst, unsigned dst, unsigned idx_slot,
                       unsigned arg0) {
    buf_u8(&f->ops, op);
    buf_u8(&f->ops, 0);
    buf_uleb(&f->imms, tidx);
    buf_uleb(&f->imms, sig);
    if (has_dst) {
        buf_slot(&f->regs, dst);
    }
    buf_slot(&f->regs, idx_slot);
    buf_slot(&f->regs, arg0);
}

static void em_alloca_16(FnB* f, unsigned dst) {
    buf_u8(&f->ops, EIR2_OP_ALLOCA);
    buf_slot(&f->regs, dst);
    buf_uleb(&f->imms, 16);
    buf_uleb(&f->imms, 16);
}

static void em_pcopy_i64_i32_imm(FnB* f, unsigned s0, int64_t v0, unsigned s1, int64_t v1) {
    buf_u8(&f->ops, EIR2_OP_PCOPY);
    buf_uleb(&f->imms, 2);
    buf_u8(&f->ops, (uint8_t)(EIR2_T_I64 | EIR2_PCOPY_IS_IMM));
    buf_slot(&f->regs, s0);
    buf_sleb(&f->imms, v0);
    buf_u8(&f->ops, (uint8_t)(EIR2_T_I32 | EIR2_PCOPY_IS_IMM));
    buf_slot(&f->regs, s1);
    buf_sleb(&f->imms, v1);
}

static Buf build_per_point_witness_mod(int mode) {
    /* mode 0: narrow PTR in bb0, no i64 def.
     * mode 1: narrow PTR in bb0, wide I64 reuse of slot 0 in bb1.
     * mode 2: wide I64 in bb0 (control: must emit 16 base-narrowing moves). */
    ModB mb;
    mb_init(&mb);
    uint32_t s_v = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* f = mb_fn(&mb, s_v, 2, 4, 0);
    em_mov_imm_i(f, (mode == 2) ? EIR2_T_I64 : EIR2_T_PTR, 0, 0x40);
    for (unsigned k = 0; k < 16u; k++) {
        em_mov_imm_i(f, EIR2_T_I32, 1, (int64_t)(200 + k));
        em_store_base(f, EIR2_T_I32, 1, 0, 0);
    }
    em_br(f, 1);
    if (mode == 1) {
        em_mov_imm_i(f, EIR2_T_I64, 0, (int64_t)UINT64_C(0x0000000100000080));
        em_store_abs(f, EIR2_T_I64, 0, 0x80);
    }
    em_ret_void(f);
    Buf pay = mb_finish(&mb);
    mb_free(&mb);
    return pay;
}

static size_t compile_per_point_narrow32_witness(int mode) {
    Buf pay = build_per_point_witness_mod(mode);
    uint8_t mem[4096];
    run_parity(&pay, 256, mem, NULL, NULL);

    Eir2Module mod = { 0 };
    Eir2JitModuleRegalloc ra = { 0 };
    parse_and_regalloc_x64(&pay, 0u, &mod, &ra, "per-point n32");
    if (mode == 1) {
        CHECK((ra.funcs[0].narrow32_int_mask & 1u) == 0u, "expected func-wide mask to clear slot 0");
        check_n32_bb_bit(&ra.funcs[0], 1u, 0u, 1u, "expected bb1 entry to have slot 0 narrow32");
    }
    eir2_jit_regalloc_free(&ra);

    Eir2JitModule jm = { 0 };
    char err[256] = { 0 };
    CHECK(eir2_jit_compile_module(&mod, &jm, err, sizeof(err)) == 0, "per-point n32 compile: %s", err);
    size_t sz = jm.code_text_size;
    eir2_jit_module_free(&jm);
    eir2_module_free(&mod);
    buf_free(&pay);
    return sz;
}

static Buf build_back_edge_hostile_mod(void) {
    ModB mb;
    mb_init(&mb);
    uint32_t s_v = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* f = mb_fn(&mb, s_v, 4, 4, 0);
    em_mov_imm_i(f, EIR2_T_PTR, 0, 0x40);
    em_mov_imm_i(f, EIR2_T_I32, 1, 0);
    em_mov_imm_i(f, EIR2_T_I32, 2, 0x11223344);
    em_br(f, 1);
    em_store_base(f, EIR2_T_I32, 2, 0, 0);
    em_load_base(f, EIR2_T_I32, 3, 0, 0);
    em_store_abs(f, EIR2_T_I32, 3, 0x80);
    em_brcmp_i(f, EIR2_T_I32, EIR2_ICMP_SLT, 1, 2, 2, 3);
    em_mov_imm_i(f, EIR2_T_I64, 0, (int64_t)UINT64_C(0x0000000300000044));
    em_val2_ri(f, EIR2_OP_ADD, EIR2_T_I32, 2, 2, 1);
    em_val2_ri(f, EIR2_OP_ADD, EIR2_T_I32, 1, 1, 1);
    em_br(f, 1);
    em_ret_void(f);
    Buf pay = mb_finish(&mb);
    mb_free(&mb);
    return pay;
}

static void check_narrow32_loop_back_edge_soundness(void) {
    /* ADR 0006 hostile test: slot 0 enters loop header bb1 as narrow PTR (0x40),
     * is redefined as dirty I64 (0x3_0000_0044 = +12 GiB) on back edge bb2->bb1. */
    Buf pay = build_back_edge_hostile_mod();
    Eir2Module mod = { 0 };
    Eir2JitModuleRegalloc ra = { 0 };
    parse_and_regalloc_x64(&pay, 0u, &mod, &ra, "n32 backedge");
    check_n32_bb_bit(&ra.funcs[0], 1u, 0u, 0u, "ADR 0006 VIOLATION: back-edge i64 did not clear slot 0 at bb1");
    eir2_jit_regalloc_free(&ra);
    eir2_module_free(&mod);

    uint8_t mem[4096];
    run_parity(&pay, 256, mem, NULL, NULL);
    CHECK(read_u32_mem(mem, 0x40) == 0x11223344u && read_u32_mem(mem, 0x44) == 0x11223346u
              && read_u32_mem(mem, 0x80) == 0x11223346u,
          "n32 backedge values mismatch");
    buf_free(&pay);
}

static Buf build_diamond_join_hostile_mod(void) {
    ModB mb;
    mb_init(&mb);
    uint32_t s_v = mb_sig(&mb, NULL, 0, NULL, 0);
    Eir2Type p_i32[1] = { EIR2_T_I32 };
    uint32_t s_p = mb_sig(&mb, p_i32, 1, NULL, 0);
    FnB* f0 = mb_fn(&mb, s_v, 1, 2, 0);
    FnB* f1 = mb_fn(&mb, s_p, 4, 3, 0);

    unsigned a0 = 0u;
    em_mov_imm_i(f0, EIR2_T_I32, 0, 0);
    em_call_int_simple(f0, 1u, NULL, 0u, &a0, 1u);
    em_mov_imm_i(f0, EIR2_T_I32, 0, 1);
    em_call_int_simple(f0, 1u, NULL, 0u, &a0, 1u);
    em_ret_void(f0);

    em_brcmp_i(f1, EIR2_T_I32, EIR2_ICMP_EQ, 0, 0, 1, 2);
    em_mov_imm_i(f1, EIR2_T_PTR, 1, 0x40);
    em_mov_imm_i(f1, EIR2_T_I32, 2, (int64_t)0xAAAA0001u);
    em_br(f1, 3);
    em_mov_imm_i(f1, EIR2_T_I64, 1, (int64_t)UINT64_C(0x0000000500000048));
    em_mov_imm_i(f1, EIR2_T_I32, 2, (int64_t)0xBBBB0002u);
    em_br(f1, 3);
    em_store_base(f1, EIR2_T_I32, 2, 1, 0);
    em_ret_void(f1);

    Buf pay = mb_finish(&mb);
    mb_free(&mb);
    return pay;
}

static void check_narrow32_diamond_join_soundness(void) {
    Buf pay = build_diamond_join_hostile_mod();
    Eir2Module mod = { 0 };
    Eir2JitModuleRegalloc ra = { 0 };
    parse_and_regalloc_x64(&pay, 0u, &mod, &ra, "n32 join");
    check_n32_bb_bit(&ra.funcs[1], 3u, 1u, 0u, "ADR 0006 VIOLATION: diamond join did not clear slot 1 at bb3");
    eir2_jit_regalloc_free(&ra);
    eir2_module_free(&mod);

    uint8_t mem[4096];
    run_parity(&pay, 256, mem, NULL, NULL);
    CHECK(read_u32_mem(mem, 0x40) == 0xAAAA0001u && read_u32_mem(mem, 0x48) == 0xBBBB0002u,
          "n32 join values mismatch");
    buf_free(&pay);
}

static Buf build_self_def_and_bb0_loop_mod(void) {
    ModB mb;
    mb_init(&mb);
    uint32_t s_v = mb_sig(&mb, NULL, 0, NULL, 0);
    Eir2Type p_i32_2[2] = { EIR2_T_I32, EIR2_T_I32 };
    uint32_t s_p2 = mb_sig(&mb, p_i32_2, 2, NULL, 0);
    FnB* f0 = mb_fn(&mb, s_v, 1, 3, 0);
    FnB* f1 = mb_fn(&mb, s_p2, 3, 3, 0);

    em_mov_imm_i(f0, EIR2_T_I32, 1, 0x50);
    em_store_abs(f0, EIR2_T_I32, 1, 0x40);
    em_mov_imm_i(f0, EIR2_T_I64, 0, (int64_t)UINT64_C(0x0000000400000040));
    em_load_base(f0, EIR2_T_I32, 0, 0, 0);
    em_mov_imm_i(f0, EIR2_T_I32, 2, 0x13572468);
    em_store_base(f0, EIR2_T_I32, 2, 0, 0);
    em_mov_imm_i(f0, EIR2_T_I32, 0, 0x60);
    em_mov_imm_i(f0, EIR2_T_I32, 1, 0);
    unsigned f1_args[2] = { 0u, 1u };
    em_call_int_simple(f0, 1u, NULL, 0u, f1_args, 2u);
    em_ret_void(f0);

    em_val2_ri(f1, EIR2_OP_ADD, EIR2_T_I32, 2, 1, 0x7700);
    em_store_base(f1, EIR2_T_I32, 2, 0, 0);
    em_brcmp_i(f1, EIR2_T_I32, EIR2_ICMP_SLT, 1, 1, 1, 2);
    em_pcopy_i64_i32_imm(f1, 0u, (int64_t)UINT64_C(0x0000000200000064), 1u, 1);
    em_br(f1, 0);
    em_ret_void(f1);

    Buf pay = mb_finish(&mb);
    mb_free(&mb);
    return pay;
}

static void check_narrow32_self_def_pcopy_and_bb0_loop(void) {
    Buf pay = build_self_def_and_bb0_loop_mod();
    Eir2Module mod = { 0 };
    Eir2JitModuleRegalloc ra = { 0 };
    parse_and_regalloc_x64(&pay, 0u, &mod, &ra, "n32 bb0-loop");
    check_n32_bb_bit(&ra.funcs[1], 0u, 0u, 0u, "ADR 0006 VIOLATION: bb0 back-edge pcopy i64 must clear bit 0");
    check_n32_bb_bit(&ra.funcs[1], 0u, 1u, 1u, "expected bb0 back-edge pcopy i32 to preserve bit 1");
    eir2_jit_regalloc_free(&ra);
    eir2_module_free(&mod);

    uint8_t mem[4096];
    run_parity(&pay, 256, mem, NULL, NULL);
    CHECK(read_u32_mem(mem, 0x50) == 0x13572468u && read_u32_mem(mem, 0x60) == 0x7700u
              && read_u32_mem(mem, 0x64) == 0x7701u,
          "n32 self-def/bb0-loop mismatch");
    buf_free(&pay);
}

static void fill_ge64_promo_func(FnB* f3) {
    for (unsigned s = 0; s < 70u; s++) {
        em_mov_imm_i(f3, EIR2_T_I32, s, (int64_t)s);
    }
    em_br(f3, 1);
    for (unsigned k = 0; k < 16u; k++) {
        em_val2_ri(f3, EIR2_OP_ADD, EIR2_T_I32, 65, 65, 1);
    }
    unsigned d66 = 66u, a65 = 65u;
    em_call_int_simple(f3, 2u, &d66, 1u, &a65, 1u);
    em_val2_rr(f3, EIR2_OP_ADD, EIR2_T_I32, EIR2_T_I32, 65, 65, 66);
    em_brcmp_i(f3, EIR2_T_I32, EIR2_ICMP_SLT, 65, 80, 1, 2);
    em_store_abs(f3, EIR2_T_I32, 65, 0x48);
    em_ret_void(f3);
}

static Buf build_single_decode_equiv_mod(void) {
    ModB mb;
    mb_init(&mb);
    uint32_t s_v = mb_sig(&mb, NULL, 0, NULL, 0);
    Eir2Type p_i[1] = { EIR2_T_I32 };
    uint32_t s_i = mb_sig(&mb, p_i, 1, p_i, 1);
    uint32_t c_val = mb_f64(&mb, 9.0);

    FnB* f0 = mb_fn(&mb, s_v, 1, 5, 2);
    FnB* f1 = mb_fn(&mb, s_i, 1, 4, 2);
    FnB* f2 = mb_fn(&mb, s_i, 1, 5, 2);
    FnB* f3 = mb_fn(&mb, s_v, 3, 70, 2);
    uint32_t ents[1] = { 2u };
    uint32_t tidx = mb_icall(&mb, s_i, ents, 1u);

    em_mov_imm_i(f0, EIR2_T_I32, 0, 7);
    em_mov_imm_i(f0, EIR2_T_I32, 2, 0x100);
    em_mov_imm_pool(f0, EIR2_T_F64, 0, c_val);
    unsigned d1 = 1u, a0 = 0u;
    em_call_int_simple(f0, 1u, &d1, 1u, &a0, 1u);
    em_mov_imm_i(f0, EIR2_T_I32, 4, 0);
    em_icall_1(f0, EIR2_OP_CALL_INDIRECT, tidx, s_i, 1, 3u, 4u, 1u);
    em_call_math_f64_1(f0, EIR2_MATH_SQRT, 1, 0);
    em_call_int_simple(f0, 3u, NULL, 0u, NULL, 0u);
    em_val2_rr(f0, EIR2_OP_ADD, EIR2_T_I32, EIR2_T_I32, 3, 3, 2);
    em_store_abs(f0, EIR2_T_I32, 3, 0x40);
    em_ret_void(f0);

    em_mov_imm_i(f1, EIR2_T_I32, 1, 0);
    em_icall_1(f1, EIR2_OP_TAIL_CALL_INDIRECT, tidx, s_i, 0, 0u, 1u, 0u);

    em_alloca_16(f2, 3u);
    em_mov_imm_i(f2, EIR2_T_I32, 4, 22);
    em_val2_ri(f2, EIR2_OP_ADD, EIR2_T_I32, 0, 0, 5);
    unsigned r0 = 0u;
    em_ret_regs(f2, &r0, 1u);

    fill_ge64_promo_func(f3);

    Buf pay = mb_finish(&mb);
    mb_free(&mb);
    return pay;
}

static void verify_single_decode_func_parity(const Eir2Module* mod, const Eir2JitModuleRegalloc* ra,
                                             const Eir2JitIpra* ip_fast, const Eir2JitIpra* ip_scan, uint32_t fi) {
    CHECK(ip_fast->funcs[fi].int_clobber == ip_scan->funcs[fi].int_clobber
              && ip_fast->funcs[fi].vec_clobber == ip_scan->funcs[fi].vec_clobber
              && ip_fast->funcs[fi].vec_scalar_clobber == ip_scan->funcs[fi].vec_scalar_clobber,
          "ipra fast vs scan mismatch on func %u", fi);

    Eir2JitFuncLiveness lv_fast = { 0 }, lv_scan = { 0 };
    CHECK(eir2_jit_resolve_call_liveness(mod, fi, &ra->funcs[fi], 12u, 12u, &lv_fast) == 0
              && eir2_jit_compute_call_liveness(mod, fi, &ra->funcs[fi], 12u, 12u, &lv_scan) == 0
              && lv_fast.count == lv_scan.count,
          "liveness fast vs scan count mismatch on func %u", fi);
    for (size_t k = 0; k < lv_fast.count; k++) {
        CHECK(lv_fast.calls[k].int_mask == lv_scan.calls[k].int_mask
                  && lv_fast.calls[k].vec_mask == lv_scan.calls[k].vec_mask,
              "liveness fast vs scan mask mismatch on func %u call %zu", fi, k);
    }
    eir2_jit_func_liveness_free(&lv_fast);
    eir2_jit_func_liveness_free(&lv_scan);
}

static void check_single_decode_equivalence(void) {
    Buf pay = build_single_decode_equiv_mod();
    Eir2Module mod = { 0 };
    Eir2JitModuleRegalloc ra = { 0 };
    uint8_t caps = EIR2_JIT_MATH_INLINE_BASIC;
    parse_and_regalloc_x64(&pay, caps, &mod, &ra, "single-decode");
    CHECK(ra.funcs[3].int_loc[65] < 12u && ra.funcs[3].call_live_ready == 0u,
          "expected slot 65 promotion to trigger liveness fallback");

    Eir2JitIpraAbi ip_abi = { 12u, 12u, 0x1DDu, 0xFFFu, 0xFFFu, caps };
    Eir2JitIpra ip_fast = { 0 }, ip_scan = { 0 };
    Eir2JitModuleRegalloc ra_nocg = ra;
    ra_nocg.cg_nodes = NULL;
    CHECK(eir2_jit_compute_ipra(&mod, &ip_abi, &ra, NULL, &ip_fast) == 0
              && eir2_jit_compute_ipra(&mod, &ip_abi, &ra_nocg, NULL, &ip_scan) == 0,
          "single-decode ipra compute");
    for (uint32_t fi = 0; fi < mod.func_count; fi++) {
        verify_single_decode_func_parity(&mod, &ra, &ip_fast, &ip_scan, fi);
    }

    eir2_jit_ipra_free(&ip_fast);
    eir2_jit_ipra_free(&ip_scan);
    eir2_jit_regalloc_free(&ra);
    eir2_module_free(&mod);

    uint8_t mem[4096];
    run_parity(&pay, 256, mem, NULL, NULL);
    buf_free(&pay);
}

static void test_x64_per_point_narrow32(void) {
    printf("  Per-point narrow32 (precision, back-edge/join/bb0-loop ADR 0006, single-decode equiv) ... ");
    fflush(stdout);
    size_t sz_clean = compile_per_point_narrow32_witness(0);
    size_t sz_reused = compile_per_point_narrow32_witness(1);
    size_t sz_wide_bb0 = compile_per_point_narrow32_witness(2);
    CHECK(sz_reused < sz_clean + 40u && sz_reused + 16u < sz_wide_bb0,
          "per-point narrow32 folding check failed: clean=%zu reused=%zu wide_bb0=%zu", sz_clean, sz_reused,
          sz_wide_bb0);
    check_narrow32_loop_back_edge_soundness();
    check_narrow32_diamond_join_soundness();
    check_narrow32_self_def_pcopy_and_bb0_loop();
    check_single_decode_equivalence();
    printf("ok\n");
}
