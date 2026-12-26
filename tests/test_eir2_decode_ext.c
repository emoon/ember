/*
 * test_eir2_decode_ext.c — extended EIR v2 validation tests: hostile .emr
 * containers, HOST_PARALLEL_FOR, SELECT operand typing, and CFG edge caps.
 */

#include "test_eir2_decode_internal.h"

#include <string.h>

static void check_container_reject(const char* name, const uint8_t* data, size_t len, const char* substr) {
    char err[256] = { 0 };
    int rc = eir2_validate_file(data, len, NULL, err, sizeof(err), NULL);
    CHECK(rc != 0, "container '%s' unexpectedly accepted", name);
    if (substr) {
        CHECK(strstr(err, substr) != NULL, "container '%s' expected '%s', got '%s'", name, substr, err);
    }
}

static void test_container_header_and_section_errors(const Buf* emr_raw, const Buf* emr_zstd) {
    Buf bad = { 0 };
    check_container_reject("short file header", emr_raw->data, sizeof(Ember_FileHeader) - 1u, "too small");

    buf_bytes(&bad, emr_zstd->data, emr_zstd->len);
    bad.data[0] ^= 0xFF;
    check_container_reject("bad emr magic", bad.data, bad.len, "magic");
    buf_free(&bad);

    buf_bytes(&bad, emr_raw->data, emr_raw->len);
    Ember_FileHeader fh;
    memcpy(&fh, bad.data, sizeof(fh));
    fh.section_count = 4u;
    memcpy(bad.data, &fh, sizeof(fh));
    check_container_reject("truncated section table", bad.data, sizeof(Ember_FileHeader) + sizeof(Ember_SectionEntry),
                           "section table");
    buf_free(&bad);

    buf_bytes(&bad, emr_raw->data, emr_raw->len);
    Ember_SectionEntry se;
    memcpy(&se, bad.data + sizeof(Ember_FileHeader), sizeof(se));
    se.type = EMBER_SECT_META;
    memcpy(bad.data + sizeof(Ember_FileHeader), &se, sizeof(se));
    check_container_reject("missing EIR section", bad.data, bad.len, "no EIR");
    buf_free(&bad);

    buf_bytes(&bad, emr_raw->data, emr_raw->len);
    memcpy(&se, bad.data + sizeof(Ember_FileHeader), sizeof(se));
    se.size += 16u;
    memcpy(bad.data + sizeof(Ember_FileHeader), &se, sizeof(se));
    check_container_reject("EIR past EOF", bad.data, bad.len, "past EOF");
    buf_free(&bad);

    buf_bytes(&bad, emr_raw->data, emr_raw->len);
    memcpy(&se, bad.data + sizeof(Ember_FileHeader), sizeof(se));
    se.compression = 99u;
    memcpy(bad.data + sizeof(Ember_FileHeader), &se, sizeof(se));
    check_container_reject("unknown compression", bad.data, bad.len, "compression");
    buf_free(&bad);
}

static void test_container_zstd_and_eir_header_errors(const Buf* emr_raw, const Buf* emr_zstd) {
    Buf bad = { 0 };
    buf_bytes(&bad, emr_zstd->data, emr_zstd->len);
    bad.data[bad.len - 1] ^= 0xFF;
    check_container_reject("corrupt zstd", bad.data, bad.len, "zstd");
    buf_free(&bad);

    buf_bytes(&bad, emr_zstd->data, emr_zstd->len);
    Ember_SectionEntry se;
    memcpy(&se, bad.data + sizeof(Ember_FileHeader), sizeof(se));
    se.uncompressed_size = se.size * 1025u;
    memcpy(bad.data + sizeof(Ember_FileHeader), &se, sizeof(se));
    check_container_reject("zstd ratio bomb", bad.data, bad.len, "ratio");
    se.uncompressed_size = EIR2_MAX_PAYLOAD_SIZE + 1u;
    memcpy(bad.data + sizeof(Ember_FileHeader), &se, sizeof(se));
    check_container_reject("zstd max payload bomb", bad.data, bad.len, "maximum payload");
    buf_free(&bad);

    const size_t eh_off = sizeof(Ember_FileHeader) + sizeof(Ember_SectionEntry);
    buf_bytes(&bad, emr_raw->data, emr_raw->len);
    Ember_EirHeader eh;
    memcpy(&eh, bad.data + eh_off, sizeof(eh));
    eh.header_size = (uint32_t)(sizeof(Ember_EirHeader) - 4u);
    memcpy(bad.data + eh_off, &eh, sizeof(eh));
    check_container_reject("header_size < sizeof", bad.data, bad.len, "header_size");
    eh.header_size = (uint32_t)(emr_raw->len - eh_off + 4u);
    memcpy(bad.data + eh_off, &eh, sizeof(eh));
    check_container_reject("header_size > section size", bad.data, bad.len, "header_size");
    buf_free(&bad);

    buf_bytes(&bad, emr_raw->data, emr_raw->len);
    memcpy(&se, bad.data + sizeof(Ember_FileHeader), sizeof(se));
    se.size = (uint32_t)(sizeof(Ember_EirHeader) - 4u);
    se.uncompressed_size = se.size;
    memcpy(bad.data + sizeof(Ember_FileHeader), &se, sizeof(se));
    check_container_reject("section smaller than header", bad.data, bad.len, "too small");
    buf_free(&bad);
}

void test_container_hostile_inputs(const Buf* emr_raw, const Buf* emr_zstd) {
    test_container_header_and_section_errors(emr_raw, emr_zstd);
    test_container_zstd_and_eir_header_errors(emr_raw, emr_zstd);
}

static void emit_pfor_all_imm(FuncBuild* f, int64_t tbl, int64_t count, int64_t ctx_va) {
    buf_u8(&f->ops, EIR2_OP_CALL_RUNTIME);
    buf_u8(&f->ops, EIR2_CALL_HAS_IMM);
    buf_u8(&f->ops, 0x07u);
    buf_uleb(&f->imms, EIR2_INTRIN_HOST_PARALLEL_FOR);
    buf_sleb(&f->imms, tbl);
    buf_sleb(&f->imms, count);
    buf_sleb(&f->imms, ctx_va);
}

static uint32_t setup_pfor_module(ModBuild* mb, uint16_t f0_int_slots, FuncBuild** out_f0) {
    mod_init(mb);
    uint32_t s0 = mod_add_sig(mb, NULL, 0, NULL, 0);
    Eir2Type wp[2] = { EIR2_T_I32, EIR2_T_I32 };
    uint32_t sw = mod_add_sig(mb, wp, 2, NULL, 0);
    *out_f0 = mod_add_func(mb, s0, 1, f0_int_slots, 0);
    FuncBuild* fw = mod_add_func(mb, sw, 1, 2, 0);
    emit_ret_void(fw);
    uint32_t ent[1] = { 1 };
    return mod_add_icall_table(mb, sw, ent, 1);
}

static void test_parallel_for_valid(void) {
    ModBuild mb;
    FuncBuild* f0 = NULL;
    uint32_t tbl = setup_pfor_module(&mb, 2, &f0);

    emit_mov_imm(f0, EIR2_T_I32, 0, 8);
    emit_mov_imm(f0, EIR2_T_I32, 1, 0x100);
    buf_u8(&f0->ops, EIR2_OP_CALL_RUNTIME);
    buf_u8(&f0->ops, EIR2_CALL_HAS_IMM);
    buf_u8(&f0->ops, 0x01u);
    buf_uleb(&f0->imms, EIR2_INTRIN_HOST_PARALLEL_FOR);
    buf_sleb(&f0->imms, (int64_t)tbl);
    buf_slot(&f0->regs, 0);
    buf_slot(&f0->regs, 1);
    emit_ret_void(f0);

    Buf pay = mod_finish(&mb);
    expect_ok("valid HOST_PARALLEL_FOR", &pay, &mb, NULL);
    buf_free(&pay);
    mod_free(&mb);
}

static void test_parallel_for_reject_non_imm_and_oob(void) {
    ModBuild mb;
    FuncBuild* f0 = NULL;
    setup_pfor_module(&mb, 3, &f0);
    emit_mov_imm(f0, EIR2_T_I32, 0, 0);
    emit_mov_imm(f0, EIR2_T_I32, 1, 4);
    emit_mov_imm(f0, EIR2_T_I32, 2, 0x100);
    buf_u8(&f0->ops, EIR2_OP_CALL_RUNTIME);
    buf_u8(&f0->ops, 0);
    buf_uleb(&f0->imms, EIR2_INTRIN_HOST_PARALLEL_FOR);
    buf_slot(&f0->regs, 0);
    buf_slot(&f0->regs, 1);
    buf_slot(&f0->regs, 2);
    emit_ret_void(f0);
    Buf pay = mod_finish(&mb);
    expect_reject("HOST_PARALLEL_FOR non-imm table_idx", pay.data, pay.len, "must be an immediate");
    buf_free(&pay);
    mod_free(&mb);

    const int64_t bad_tbls[2] = { 1, -1 };
    for (int i = 0; i < 2; i++) {
        setup_pfor_module(&mb, 0, &f0);
        emit_pfor_all_imm(f0, bad_tbls[i], 4, 0);
        emit_ret_void(f0);
        pay = mod_finish(&mb);
        expect_reject("HOST_PARALLEL_FOR bad table_idx", pay.data, pay.len, "out of range");
        buf_free(&pay);
        mod_free(&mb);
    }
}

static void test_parallel_for_reject_bad_sig(void) {
    ModBuild mb;
    mod_init(&mb);
    uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
    Eir2Type wp[2] = { EIR2_T_I32, EIR2_T_I32 };
    Eir2Type wr[1] = { EIR2_T_I32 };
    uint32_t sbad = mod_add_sig(&mb, wp, 2, wr, 1);
    FuncBuild* f0 = mod_add_func(&mb, s0, 1, 0, 0);
    FuncBuild* fw = mod_add_func(&mb, sbad, 1, 2, 0);
    buf_u8(&fw->ops, EIR2_OP_RET);
    buf_u8(&fw->ops, 0);
    buf_slot(&fw->regs, 0);
    uint32_t ent[1] = { 1 };
    uint32_t tbl = mod_add_icall_table(&mb, sbad, ent, 1);

    emit_pfor_all_imm(f0, (int64_t)tbl, 4, 0);
    emit_ret_void(f0);

    Buf pay = mod_finish(&mb);
    expect_reject("HOST_PARALLEL_FOR wrong table signature", pay.data, pay.len,
                  "table signature must be (i32, i32) -> ()");
    buf_free(&pay);
    mod_free(&mb);
}

static void emit_select_operand(FuncBuild* f, Eir2Type aux, uint8_t immmask, unsigned idx) {
    if (!(immmask & (1u << idx))) {
        buf_slot(&f->regs, idx);
        return;
    }
    if (eir2_type_is_vec(aux) || aux == EIR2_T_F32 || aux == EIR2_T_F64) {
        buf_uleb(&f->imms, 0);
    } else {
        buf_sleb(&f->imms, 1);
    }
}

static Buf build_select_case(Eir2Type rty, Eir2Type aux, uint8_t immmask) {
    ModBuild mb;
    mod_init(&mb);
    uint8_t z16[16] = { 0 };
    mod_add_v128(&mb, z16);
    mod_add_f64(&mb, 1.0);
    mod_add_f32(&mb, 1.0f);
    uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
    FuncBuild* f = mod_add_func(&mb, s0, 1, 4, 4);
    for (unsigned i = 0; i < 3; i++) {
        emit_mov_imm(f, EIR2_T_I64, i, (int64_t)(i + 1u));
        emit_mov_imm(f, EIR2_T_V4F32, i, 0);
    }
    buf_u8(&f->ops, EIR2_OP_SELECT);
    buf_u8(&f->ops, (uint8_t)((uint8_t)rty | ((uint8_t)aux << 4)));
    buf_u8(&f->ops, immmask ? (uint8_t)(3u | EIR2_VAL_HAS_IMM) : 3u);
    if (immmask) {
        buf_u8(&f->ops, immmask);
    }
    buf_slot(&f->regs, 3);
    for (unsigned i = 0; i < 3; i++) {
        emit_select_operand(f, aux, immmask, i);
    }
    emit_ret_void(f);
    Buf pay = mod_finish(&mb);
    mod_free(&mb);
    return pay;
}

typedef struct {
    const char* label;
    Eir2Type rty;
    Eir2Type aux;
    uint8_t immmask;
} SelectCase;

static void test_select_validation(void) {
    static const SelectCase bad_selects[] = {
        { "SELECT scalar immmask=0 rty=f32 aux=i32", EIR2_T_F32, EIR2_T_I32, 0x00 },
        { "SELECT scalar immmask=0 rty=f32 aux=i1", EIR2_T_F32, EIR2_T_I1, 0x00 },
        { "SELECT vec immmask=0 rty=v4f32 aux=i32", EIR2_T_V4F32, EIR2_T_I32, 0x00 },
        { "SELECT vec immmask=0 rty=v4f32 aux=v2f64", EIR2_T_V4F32, EIR2_T_V2F64, 0x00 },
        { "SELECT vec immmask=0 rty=v4f32 aux=v4i32", EIR2_T_V4F32, EIR2_T_V4I32, 0x00 },
        { "SELECT vec cond_imm wrong mask v4f32/v2i64", EIR2_T_V4F32, EIR2_T_V2I64, 0x01 },
        { "SELECT vec cond_imm wrong mask v2f32/v4i32", EIR2_T_V2F32, EIR2_T_V4I32, 0x01 },
        { "SELECT vec val_imm wrong vec v4f32/v2f32", EIR2_T_V4F32, EIR2_T_V2F32, 0x02 },
        { "SELECT vec val_imm mask type v4f32/v4i32", EIR2_T_V4F32, EIR2_T_V4I32, 0x02 },
        { "SELECT vec cond_imm val type v4f32/v4f32", EIR2_T_V4F32, EIR2_T_V4F32, 0x01 },
        { "SELECT vec mixed cond+val v4f32/v4i32", EIR2_T_V4F32, EIR2_T_V4I32, 0x03 },
        { "SELECT scalar cond_imm non-int f32/f32", EIR2_T_F32, EIR2_T_F32, 0x01 },
    };
    for (size_t i = 0; i < sizeof(bad_selects) / sizeof(bad_selects[0]); i++) {
        Buf pay = build_select_case(bad_selects[i].rty, bad_selects[i].aux, bad_selects[i].immmask);
        expect_reject(bad_selects[i].label, pay.data, pay.len, "select");
        buf_free(&pay);
    }

    static const SelectCase good_selects[] = {
        { "SELECT scalar cond_imm f32/i1", EIR2_T_F32, EIR2_T_I1, 0x01 },
        { "SELECT vec cond_imm v4f32/v4i32", EIR2_T_V4F32, EIR2_T_V4I32, 0x01 },
        { "SELECT vec cond_imm v2f32/v2i64", EIR2_T_V2F32, EIR2_T_V2I64, 0x01 },
        { "SELECT vec val_imm v2f32/v2f32", EIR2_T_V2F32, EIR2_T_V2F32, 0x02 },
        { "SELECT vec cond+val v4i32/v4i32", EIR2_T_V4I32, EIR2_T_V4I32, 0x03 },
    };
    for (size_t i = 0; i < sizeof(good_selects) / sizeof(good_selects[0]); i++) {
        Buf pay = build_select_case(good_selects[i].rty, good_selects[i].aux, good_selects[i].immmask);
        Eir2ValidateSummary sum;
        char err[256] = { 0 };
        CHECK(eir2_validate_payload(pay.data, pay.len, NULL, err, sizeof(err), &sum) == 0,
              "%s unexpectedly rejected: %s", good_selects[i].label, err);
        buf_free(&pay);
    }
}

static void emit_switch_block(FuncBuild* f, uint32_t ncases, uint64_t def_bb, uint64_t case_bb) {
    buf_u8(&f->ops, EIR2_OP_SWITCH);
    buf_u8(&f->ops, EIR2_T_I32);
    buf_slot(&f->regs, 0);
    buf_uleb(&f->imms, ncases);
    buf_uleb(&f->imms, def_bb);
    for (uint32_t k = 0; k < ncases; k++) {
        buf_sleb(&f->imms, 0);
        buf_uleb(&f->imms, case_bb);
    }
}

static void test_cfg_edge_cap(void) {
    ModBuild mb;
    mod_init(&mb);
    uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
    FuncBuild* f = mod_add_func(&mb, s0, 2, 1, 0);
    emit_mov_imm(f, EIR2_T_I32, 0, 0);
    buf_u8(&f->ops, EIR2_OP_SWITCH);
    buf_u8(&f->ops, EIR2_T_I32);
    buf_slot(&f->regs, 0);
    buf_uleb(&f->imms, 524288u);
    buf_uleb(&f->imms, 1);
    emit_ret_void(f);
    Buf pay = mod_finish(&mb);
    expect_reject("SWITCH exceeding EIR2_MAX_CFG_EDGES", pay.data, pay.len, "CFG edge");
    buf_free(&pay);
    mod_free(&mb);

    mod_init(&mb);
    s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
    f = mod_add_func(&mb, s0, 3, 1, 0);
    emit_mov_imm(f, EIR2_T_I32, 0, 0);
    emit_switch_block(f, 262144u, 1, 2);
    emit_switch_block(f, 262144u, 2, 2);
    emit_ret_void(f);
    pay = mod_finish(&mb);
    expect_reject("cumulative CFG edges exceeding EIR2_MAX_CFG_EDGES", pay.data, pay.len, "CFG edge");
    buf_free(&pay);
    mod_free(&mb);
}

static void test_phase2a_validation(void) {
    /* 1. Accept all 10 new native FP math ops, indexed LOAD/STORE, and NNAN/IN_RANGE flags. */
    {
        ModBuild mb;
        mod_init(&mb);
        mod_add_f64(&mb, 1.5);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 4, 4);
        emit_mov_imm(f, EIR2_T_I32, 0, 16);
        emit_mov_imm(f, EIR2_T_I32, 1, 2);
        emit_mov_imm(f, EIR2_T_F64, 0, 0);

        /* Indexed LOAD [i0+i1<<2+8] inbounds */
        buf_u8(&f->ops, EIR2_OP_LOAD);
        buf_u8(&f->ops, EIR2_T_I32);
        buf_u8(&f->ops, EIR2_MEM_HAS_BASE | EIR2_MEM_HAS_INDEX | (2u << EIR2_MEM_SCALE_SHIFT) | EIR2_MEM_INBOUNDS);
        buf_slot(&f->regs, 2);
        buf_slot(&f->regs, 0);
        buf_slot(&f->regs, 1);
        buf_sleb(&f->imms, 8);

        /* Indexed STORE [i0+i1<<3+0] = i2 */
        buf_u8(&f->ops, EIR2_OP_STORE);
        buf_u8(&f->ops, EIR2_T_I32);
        buf_u8(&f->ops, EIR2_MEM_HAS_BASE | EIR2_MEM_HAS_INDEX | (3u << EIR2_MEM_SCALE_SHIFT));
        buf_slot(&f->regs, 2);
        buf_slot(&f->regs, 0);
        buf_slot(&f->regs, 1);
        buf_sleb(&f->imms, 0);

        /* All 8 unary FP math ops */
        static const Eir2Op kUnaryOps[8] = {
            EIR2_OP_SQRT,   EIR2_OP_FABS, EIR2_OP_FLOOR,     EIR2_OP_CEIL,
            EIR2_OP_FTRUNC, EIR2_OP_RINT, EIR2_OP_NEARBYINT, EIR2_OP_ROUND,
        };
        for (unsigned i = 0; i < 8; i++) {
            buf_u8(&f->ops, (uint8_t)kUnaryOps[i]);
            buf_u8(&f->ops, (uint8_t)(EIR2_T_F64 | (EIR2_T_F64 << 4)));
            buf_u8(&f->ops, 1u);
            buf_slot(&f->regs, 1);
            buf_slot(&f->regs, 0);
        }
        /* COPYSIGN & FMA */
        buf_u8(&f->ops, EIR2_OP_COPYSIGN);
        buf_u8(&f->ops, (uint8_t)(EIR2_T_F64 | (EIR2_T_F64 << 4)));
        buf_u8(&f->ops, 2u);
        buf_slot(&f->regs, 2);
        buf_slot(&f->regs, 0);
        buf_slot(&f->regs, 1);

        buf_u8(&f->ops, EIR2_OP_FMA);
        buf_u8(&f->ops, (uint8_t)(EIR2_T_F64 | (EIR2_T_F64 << 4)));
        buf_u8(&f->ops, 3u);
        buf_slot(&f->regs, 3);
        buf_slot(&f->regs, 0);
        buf_slot(&f->regs, 1);
        buf_slot(&f->regs, 2);

        /* FMIN.nnan, FMAX.nnan, FPTOSI.inrange, FPTOUI.inrange */
        buf_u8(&f->ops, EIR2_OP_FMIN);
        buf_u8(&f->ops, (uint8_t)(EIR2_T_F64 | (EIR2_T_F64 << 4)));
        buf_u8(&f->ops, 2u | EIR2_VAL_FLAG_NNAN);
        buf_slot(&f->regs, 1);
        buf_slot(&f->regs, 0);
        buf_slot(&f->regs, 3);

        buf_u8(&f->ops, EIR2_OP_FMAX);
        buf_u8(&f->ops, (uint8_t)(EIR2_T_F64 | (EIR2_T_F64 << 4)));
        buf_u8(&f->ops, 2u | EIR2_VAL_FLAG_NNAN);
        buf_slot(&f->regs, 2);
        buf_slot(&f->regs, 1);
        buf_slot(&f->regs, 3);

        buf_u8(&f->ops, EIR2_OP_FPTOSI);
        buf_u8(&f->ops, (uint8_t)(EIR2_T_I32 | (EIR2_T_F64 << 4)));
        buf_u8(&f->ops, 1u | EIR2_VAL_FLAG_IN_RANGE);
        buf_slot(&f->regs, 3);
        buf_slot(&f->regs, 2);

        buf_u8(&f->ops, EIR2_OP_FPTOUI);
        buf_u8(&f->ops, (uint8_t)(EIR2_T_I32 | (EIR2_T_F64 << 4)));
        buf_u8(&f->ops, 1u | EIR2_VAL_FLAG_IN_RANGE);
        buf_slot(&f->regs, 3);
        buf_slot(&f->regs, 2);

        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_ok("Phase 2A valid ops/flags/indexed", &pay, &mb, NULL);
        buf_free(&pay);
        mod_free(&mb);
    }

    /* 2. Reject non-zero memory scale without EIR2_MEM_HAS_INDEX */
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 2, 0);
        buf_u8(&f->ops, EIR2_OP_LOAD);
        buf_u8(&f->ops, EIR2_T_I32);
        buf_u8(&f->ops, (uint8_t)(2u << EIR2_MEM_SCALE_SHIFT));
        buf_slot(&f->regs, 0);
        buf_sleb(&f->imms, 0);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("LOAD scale without HAS_INDEX", pay.data, pay.len, "scale");
        buf_free(&pay);
        mod_free(&mb);
    }

    /* 3. Reject def-before-use on idx_slot in indexed LOAD */
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 3, 0);
        buf_u8(&f->ops, EIR2_OP_LOAD);
        buf_u8(&f->ops, EIR2_T_I32);
        buf_u8(&f->ops, EIR2_MEM_HAS_INDEX);
        buf_slot(&f->regs, 0);
        buf_slot(&f->regs, 1); /* i1 undefined! */
        buf_sleb(&f->imms, 0);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("indexed LOAD undefined idx_slot", pay.data, pay.len, "INT slot 1 used before being defined");
        buf_free(&pay);
        mod_free(&mb);
    }

    /* 4. Reject NNAN on FADD and IN_RANGE on SITOFP */
    {
        ModBuild mb;
        mod_init(&mb);
        mod_add_f64(&mb, 1.0);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 1, 2);
        emit_mov_imm(f, EIR2_T_F64, 0, 0);
        buf_u8(&f->ops, EIR2_OP_FADD);
        buf_u8(&f->ops, (uint8_t)(EIR2_T_F64 | (EIR2_T_F64 << 4)));
        buf_u8(&f->ops, 2u | EIR2_VAL_FLAG_NNAN);
        buf_slot(&f->regs, 1);
        buf_slot(&f->regs, 0);
        buf_slot(&f->regs, 0);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("NNAN flag on FADD", pay.data, pay.len, "invalid FMT_VAL flag bits");
        buf_free(&pay);
        mod_free(&mb);
    }
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 1, 1);
        emit_mov_imm(f, EIR2_T_I32, 0, 1);
        buf_u8(&f->ops, EIR2_OP_SITOFP);
        buf_u8(&f->ops, (uint8_t)(EIR2_T_F64 | (EIR2_T_I32 << 4)));
        buf_u8(&f->ops, 1u | EIR2_VAL_FLAG_IN_RANGE);
        buf_slot(&f->regs, 0);
        buf_slot(&f->regs, 0);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("IN_RANGE flag on SITOFP", pay.data, pay.len, "invalid FMT_VAL flag bits");
        buf_free(&pay);
        mod_free(&mb);
    }

    /* 5. Reject non-zero flag bits in CALL_MATH nsrc byte */
    {
        ModBuild mb;
        mod_init(&mb);
        mod_add_f64(&mb, 1.0);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 0, 2);
        emit_mov_imm(f, EIR2_T_F64, 0, 0);
        buf_u8(&f->ops, EIR2_OP_CALL_MATH);
        buf_u8(&f->ops, EIR2_MATH_SIN);
        buf_u8(&f->ops, EIR2_T_F64);
        buf_u8(&f->ops, 1u | EIR2_VAL_FLAG_NNAN);
        buf_slot(&f->regs, 1);
        buf_slot(&f->regs, 0);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("CALL_MATH non-zero reserved flag bits", pay.data, pay.len, "reserved flag bits");
        buf_free(&pay);
        mod_free(&mb);
    }

    /* 6. Reject wrong arity and integer type on new FP math ops */
    {
        ModBuild mb;
        mod_init(&mb);
        mod_add_f64(&mb, 1.0);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 0, 2);
        emit_mov_imm(f, EIR2_T_F64, 0, 0);
        buf_u8(&f->ops, EIR2_OP_FMA);
        buf_u8(&f->ops, (uint8_t)(EIR2_T_F64 | (EIR2_T_F64 << 4)));
        buf_u8(&f->ops, 2u); /* FMA takes 3 */
        buf_slot(&f->regs, 1);
        buf_slot(&f->regs, 0);
        buf_slot(&f->regs, 0);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("FMA wrong arity 2", pay.data, pay.len, "takes 3 operand");
        buf_free(&pay);
        mod_free(&mb);
    }
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 2, 0);
        emit_mov_imm(f, EIR2_T_I32, 0, 4);
        buf_u8(&f->ops, EIR2_OP_SQRT);
        buf_u8(&f->ops, (uint8_t)(EIR2_T_I32 | (EIR2_T_I32 << 4)));
        buf_u8(&f->ops, 1u);
        buf_slot(&f->regs, 1);
        buf_slot(&f->regs, 0);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("SQRT integer type", pay.data, pay.len, "requires floating-point");
        buf_free(&pay);
        mod_free(&mb);
    }
}

void run_eir2_decode_ext_tests(void) {
    test_parallel_for_valid();
    test_parallel_for_reject_non_imm_and_oob();
    test_parallel_for_reject_bad_sig();
    test_select_validation();
    test_cfg_edge_cap();
    test_phase2a_validation();
}
