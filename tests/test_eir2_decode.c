/*
 * test_eir2_decode.c — positive and hostile-input test suite for the EIR v2
 * authoritative load-time validator and module parser (issue #132).
 *
 * Pure C, linked intentionally WITHOUT ember_eir2_disasm.c so a successful
 * link also proves the validator/parser carries zero disassembly dependency
 * (ADR 0006 §2).
 */

#include "test_eir2_decode_internal.h"

#include <stdlib.h>
#include <string.h>

int g_decode_failures = 0;

/* ---- Dynamic byte buffer & EIR v2 synthetic builder ---------------------- */

void buf_free(Buf* b) {
    free(b->data);
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
}

static void buf_reserve(Buf* b, size_t add) {
    if (b->len + add <= b->cap)
        return;
    size_t ncap = b->cap ? b->cap * 2 : 64;
    while (ncap < b->len + add)
        ncap *= 2;
    uint8_t* p = (uint8_t*)realloc(b->data, ncap);
    if (!p) {
        fprintf(stderr, "OOM in test builder\n");
        exit(2);
    }
    b->data = p;
    b->cap = ncap;
}

void buf_u8(Buf* b, uint8_t v) {
    buf_reserve(b, 1);
    b->data[b->len++] = v;
}

void buf_bytes(Buf* b, const void* src, size_t n) {
    if (!n)
        return;
    buf_reserve(b, n);
    memcpy(b->data + b->len, src, n);
    b->len += n;
}

static void buf_u32(Buf* b, uint32_t v) {
    buf_bytes(b, &v, 4);
}

void buf_uleb(Buf* b, uint64_t v) {
    do {
        uint8_t byte = (uint8_t)(v & 0x7fu);
        v >>= 7;
        buf_u8(b, v ? (uint8_t)(byte | 0x80u) : byte);
    } while (v);
}

void buf_sleb(Buf* b, int64_t v) {
    int more = 1;
    while (more) {
        uint8_t byte = (uint8_t)(v & 0x7f);
        v >>= 7;
        if ((v == 0 && (byte & 0x40u) == 0) || (v == -1 && (byte & 0x40u) != 0))
            more = 0;
        else
            byte |= 0x80u;
        buf_u8(b, byte);
    }
}

void buf_slot(Buf* b, unsigned slot) {
    if (slot < EIR2_SLOT_ESCAPE) {
        buf_u8(b, (uint8_t)slot);
    } else {
        buf_u8(b, EIR2_SLOT_ESCAPE);
        buf_uleb(b, slot);
    }
}

void mod_init(ModBuild* mb) {
    memset(mb, 0, sizeof(*mb));
}

void mod_free(ModBuild* mb) {
    uint32_t i;
    buf_free(&mb->sig_types);
    for (i = 0; i < mb->func_count; i++) {
        buf_free(&mb->funcs[i].ops);
        buf_free(&mb->funcs[i].regs);
        buf_free(&mb->funcs[i].imms);
    }
}

uint32_t mod_add_v128(ModBuild* mb, const uint8_t bytes[16]) {
    uint32_t idx = mb->v128_count++;
    memcpy(mb->v128_pool[idx], bytes, 16);
    return idx;
}

uint32_t mod_add_f64(ModBuild* mb, double v) {
    uint32_t idx = mb->f64_count++;
    mb->f64_pool[idx] = v;
    return idx;
}

uint32_t mod_add_f32(ModBuild* mb, float v) {
    uint32_t idx = mb->f32_count++;
    mb->f32_pool[idx] = v;
    return idx;
}

uint32_t mod_add_sig(ModBuild* mb, const Eir2Type* params, uint16_t nparam, const Eir2Type* rets, uint16_t nret) {
    uint32_t idx = mb->sig_count++;
    uint16_t i;
    mb->sigs[idx].types_off = (uint32_t)mb->sig_types.len;
    mb->sigs[idx].param_count = nparam;
    mb->sigs[idx].ret_count = nret;
    for (i = 0; i < nparam; i++)
        buf_u8(&mb->sig_types, (uint8_t)params[i]);
    for (i = 0; i < nret; i++)
        buf_u8(&mb->sig_types, (uint8_t)rets[i]);
    return idx;
}

uint32_t mod_add_icall_table(ModBuild* mb, uint32_t sig_idx, const uint32_t* fidxs, uint32_t count) {
    uint32_t ti = mb->icall_table_count++;
    uint32_t i;
    mb->icall_tables[ti].sig_idx = sig_idx;
    mb->icall_tables[ti].entries_off = mb->icall_entry_count;
    mb->icall_tables[ti].entry_count = count;
    for (i = 0; i < count; i++)
        mb->icall_entries[mb->icall_entry_count++] = fidxs[i];
    return ti;
}

FuncBuild* mod_add_func(ModBuild* mb, uint32_t sig_idx, uint32_t bb_count, uint16_t int_slots, uint16_t vec_slots) {
    FuncBuild* f = &mb->funcs[mb->func_count++];
    memset(f, 0, sizeof(*f));
    f->sig_idx = sig_idx;
    f->bb_count = bb_count;
    f->int_slots = int_slots;
    f->vec_slots = vec_slots;
    return f;
}

Buf mod_finish(const ModBuild* mb) {
    Buf out = { 0 };
    Buf ops = { 0 }, regs = { 0 }, imms = { 0 };
    Eir2FuncEntry ftab[16];
    Eir2SectionHeader h;
    uint32_t i;

    memset(ftab, 0, sizeof(ftab));
    for (i = 0; i < mb->func_count; i++) {
        ftab[i].sig_idx = mb->funcs[i].sig_idx;
        ftab[i].ops_off = (uint32_t)ops.len;
        ftab[i].ops_len = (uint32_t)mb->funcs[i].ops.len;
        ftab[i].regs_off = (uint32_t)regs.len;
        ftab[i].regs_len = (uint32_t)mb->funcs[i].regs.len;
        ftab[i].imms_off = (uint32_t)imms.len;
        ftab[i].imms_len = (uint32_t)mb->funcs[i].imms.len;
        ftab[i].bb_count = mb->funcs[i].bb_count;
        ftab[i].int_slots = mb->funcs[i].int_slots;
        ftab[i].vec_slots = mb->funcs[i].vec_slots;
        buf_bytes(&ops, mb->funcs[i].ops.data, mb->funcs[i].ops.len);
        buf_bytes(&regs, mb->funcs[i].regs.data, mb->funcs[i].regs.len);
        buf_bytes(&imms, mb->funcs[i].imms.data, mb->funcs[i].imms.len);
    }

    memset(&h, 0, sizeof(h));
    h.magic[0] = EIR2_MAGIC0;
    h.magic[1] = EIR2_MAGIC1;
    h.magic[2] = EIR2_MAGIC2;
    h.magic[3] = EIR2_MAGIC3;
    h.version = EIR2_VERSION;
    h.flags = mb->flags;
    h.entry_func = mb->entry_func;
    h.func_count = mb->func_count;
    h.sig_count = mb->sig_count;
    h.icall_table_count = mb->icall_table_count;
    h.icall_entry_count = mb->icall_entry_count;
    h.v128_count = mb->v128_count;
    h.f64_count = mb->f64_count;
    h.f32_count = mb->f32_count;
    h.sig_types_size = (uint32_t)mb->sig_types.len;
    h.ops_size = (uint32_t)ops.len;
    h.regs_size = (uint32_t)regs.len;
    h.imms_size = (uint32_t)imms.len;

    buf_bytes(&out, &h, sizeof(h));
    for (i = 0; i < h.v128_count; i++)
        buf_bytes(&out, mb->v128_pool[i], 16);
    for (i = 0; i < h.f64_count; i++)
        buf_bytes(&out, &mb->f64_pool[i], 8);
    for (i = 0; i < h.f32_count; i++)
        buf_bytes(&out, &mb->f32_pool[i], 4);
    buf_bytes(&out, mb->sigs, (size_t)h.sig_count * sizeof(Eir2SigEntry));
    buf_bytes(&out, mb->sig_types.data, mb->sig_types.len);
    buf_bytes(&out, mb->icall_tables, (size_t)h.icall_table_count * sizeof(Eir2IcallTableEntry));
    for (i = 0; i < h.icall_entry_count; i++)
        buf_u32(&out, mb->icall_entries[i]);
    buf_bytes(&out, ftab, (size_t)h.func_count * sizeof(Eir2FuncEntry));
    buf_bytes(&out, ops.data, ops.len);
    buf_bytes(&out, regs.data, regs.len);
    buf_bytes(&out, imms.data, imms.len);

    buf_free(&ops);
    buf_free(&regs);
    buf_free(&imms);
    return out;
}

/* ---- Instruction emitter helpers ----------------------------------------- */

void emit_mov_imm(FuncBuild* f, Eir2Type ty, unsigned dst, int64_t val) {
    buf_u8(&f->ops, EIR2_OP_MOV_IMM);
    buf_u8(&f->ops, (uint8_t)((unsigned)ty | ((unsigned)ty << 4)));
    buf_slot(&f->regs, dst);
    if (eir2_type_is_vec(ty) || ty == EIR2_T_F32 || ty == EIR2_T_F64)
        buf_uleb(&f->imms, (uint64_t)val);
    else
        buf_sleb(&f->imms, val);
}

static void emit_add_rr(FuncBuild* f, Eir2Type ty, unsigned dst, unsigned a, unsigned b) {
    buf_u8(&f->ops, EIR2_OP_ADD);
    buf_u8(&f->ops, (uint8_t)((unsigned)ty | ((unsigned)ty << 4)));
    buf_u8(&f->ops, 2);
    buf_slot(&f->regs, dst);
    buf_slot(&f->regs, a);
    buf_slot(&f->regs, b);
}

static void emit_fadd_rr(FuncBuild* f, Eir2Type ty, unsigned dst, unsigned a, unsigned b) {
    buf_u8(&f->ops, EIR2_OP_FADD);
    buf_u8(&f->ops, (uint8_t)((unsigned)ty | ((unsigned)ty << 4)));
    buf_u8(&f->ops, 2);
    buf_slot(&f->regs, dst);
    buf_slot(&f->regs, a);
    buf_slot(&f->regs, b);
}

static void emit_br(FuncBuild* f, uint64_t tgt) {
    buf_u8(&f->ops, EIR2_OP_BR);
    buf_uleb(&f->imms, tgt);
}

static void emit_br_cond(FuncBuild* f, unsigned cond, uint64_t t_tgt, uint64_t f_tgt) {
    buf_u8(&f->ops, EIR2_OP_BR_COND);
    buf_slot(&f->regs, cond);
    buf_uleb(&f->imms, t_tgt);
    buf_uleb(&f->imms, f_tgt);
}

void emit_ret_void(FuncBuild* f) {
    buf_u8(&f->ops, EIR2_OP_RET);
}

/* ---- Assertion helpers --------------------------------------------------- */

void expect_ok(const char* what, const Buf* pay, const ModBuild* mb, Eir2ValidateSummary* sum_out) {
    char err[256] = { 0 };
    Eir2ValidateSummary sum;
    Eir2Module m;
    int rc1 = eir2_validate_payload(pay->data, pay->len, NULL, err, sizeof(err), &sum);
    CHECK(rc1 == 0, "%s: eir2_validate_payload failed: %s", what, err);
    int rc2 = eir2_module_parse(pay->data, pay->len, &m, err, sizeof(err));
    CHECK(rc2 == 0, "%s: eir2_module_parse failed: %s", what, err);
    if (rc2 == 0) {
        if (mb) {
            uint32_t i;
            CHECK(m.pay == pay->data && m.pay_size == pay->len, "%s: pay view mismatch", what);
            CHECK(m.flags == mb->flags, "%s: flags mismatch", what);
            CHECK(m.entry_func == mb->entry_func, "%s: entry_func mismatch", what);
            CHECK(m.func_count == mb->func_count, "%s: func_count mismatch", what);
            CHECK(m.sig_count == mb->sig_count, "%s: sig_count mismatch", what);
            CHECK(m.icall_table_count == mb->icall_table_count, "%s: icall_table_count mismatch", what);
            CHECK(m.icall_entry_count == mb->icall_entry_count, "%s: icall_entry_count mismatch", what);
            CHECK(m.v128_count == mb->v128_count, "%s: v128_count mismatch", what);
            CHECK(m.f64_count == mb->f64_count, "%s: f64_count mismatch", what);
            CHECK(m.f32_count == mb->f32_count, "%s: f32_count mismatch", what);
            CHECK(m.sig_types_size == mb->sig_types.len, "%s: sig_types_size mismatch", what);
            for (i = 0; i < mb->v128_count; i++)
                CHECK(memcmp(m.v128_pool + (size_t)i * 16u, mb->v128_pool[i], 16) == 0, "%s: v128[%u] mismatch", what,
                      i);
            for (i = 0; i < mb->f64_count; i++)
                CHECK(memcmp(&m.f64_pool[i], &mb->f64_pool[i], sizeof(double)) == 0, "%s: f64[%u] mismatch", what, i);
            for (i = 0; i < mb->f32_count; i++)
                CHECK(memcmp(&m.f32_pool[i], &mb->f32_pool[i], sizeof(float)) == 0, "%s: f32[%u] mismatch", what, i);
            for (i = 0; i < mb->icall_entry_count; i++)
                CHECK(m.icall_entries[i] == mb->icall_entries[i], "%s: icall_entries[%u] mismatch", what, i);
        }
        eir2_module_free(&m);
    }
    if (sum_out && rc1 == 0)
        *sum_out = sum;
}

void expect_reject(const char* what, const uint8_t* data, size_t len, const char* expected_substr) {
    char err[256] = { 0 };
    Eir2Module m;
    int rc1 = eir2_validate_payload(data, len, NULL, err, sizeof(err), NULL);
    CHECK(rc1 != 0, "%s: eir2_validate_payload ACCEPTED malformed payload", what);
    CHECK(err[0] != 0, "%s: error message was empty", what);
    if (rc1 != 0 && expected_substr)
        CHECK(strstr(err, expected_substr) != NULL, "%s: expected err containing '%s', got '%s'", what, expected_substr,
              err);
    err[0] = 0;
    int rc2 = eir2_module_parse(data, len, &m, err, sizeof(err));
    CHECK(rc2 != 0, "%s: eir2_module_parse ACCEPTED malformed payload", what);
    if (rc2 != 0 && expected_substr)
        CHECK(strstr(err, expected_substr) != NULL, "%s: module_parse expected '%s', got '%s'", what, expected_substr,
              err);
    if (rc2 == 0)
        eir2_module_free(&m);
}

/* Wrap an EIR v2 payload into an .emr container image (uncompressed or zstd). */
/* Minimal XXH64 (seed 0) low 32 bits for RFC 8878 zstd content checksum. */
static uint64_t xxh_rotl64(uint64_t x, int r) {
    return (x << r) | (x >> (64 - r));
}

static uint64_t xxh_rd64(const uint8_t* p) {
    uint64_t v = 0;
    memcpy(&v, p, sizeof(v));
    return v;
}

static uint32_t xxh_rd32(const uint8_t* p) {
    uint32_t v = 0;
    memcpy(&v, p, sizeof(v));
    return v;
}

static uint32_t xxh64_lo32(const uint8_t* data, size_t len) {
    const uint64_t P1 = UINT64_C(0x9E3779B185EBCA87);
    const uint64_t P2 = UINT64_C(0xC2B2AE3D27D4EB4F);
    const uint64_t P3 = UINT64_C(0x165667B19E3779F9);
    const uint64_t P4 = UINT64_C(0x85EBCA77C2B2AE63);
    const uint64_t P5 = UINT64_C(0x27D4EB2F165667C5);
    const uint8_t* p = data;
    const uint8_t* end = data + len;
    uint64_t h = P5;
    if (len >= 32) {
        const uint8_t* lim = end - 32;
        uint64_t v1 = P1 + P2, v2 = P2, v3 = 0, v4 = (uint64_t)0 - P1;
        do {
            v1 = xxh_rotl64(v1 + xxh_rd64(p) * P2, 31) * P1; p += 8;
            v2 = xxh_rotl64(v2 + xxh_rd64(p) * P2, 31) * P1; p += 8;
            v3 = xxh_rotl64(v3 + xxh_rd64(p) * P2, 31) * P1; p += 8;
            v4 = xxh_rotl64(v4 + xxh_rd64(p) * P2, 31) * P1; p += 8;
        } while (p <= lim);
        h = xxh_rotl64(v1, 1) + xxh_rotl64(v2, 7) + xxh_rotl64(v3, 12) + xxh_rotl64(v4, 18);
        uint64_t vs[4] = { v1, v2, v3, v4 };
        for (int i = 0; i < 4; i++) {
            uint64_t k = xxh_rotl64(vs[i] * P2, 31) * P1;
            h = (h ^ k) * P1 + P4;
        }
    }
    h += (uint64_t)len;
    while (p + 8 <= end) {
        uint64_t k = xxh_rotl64(xxh_rd64(p) * P2, 31) * P1;
        h = xxh_rotl64(h ^ k, 27) * P1 + P4;
        p += 8;
    }
    if (p + 4 <= end) {
        h = xxh_rotl64(h ^ ((uint64_t)xxh_rd32(p) * P1), 23) * P2 + P3;
        p += 4;
    }
    while (p < end) {
        h = xxh_rotl64(h ^ ((uint64_t)(*p++) * P5), 11) * P1;
    }
    h ^= h >> 33;
    h *= P2;
    h ^= h >> 29;
    h *= P3;
    h ^= h >> 32;
    return (uint32_t)h;
}

/* Emit a valid RFC 8878 single-segment raw-block zstd frame with content
 * checksum without needing a zstd compressor (library vendors zstd_decompress only). */
static void buf_zstd_raw_frame(Buf* dst, const uint8_t* src, size_t len) {
    static const uint8_t k_magic[4] = { 0x28u, 0xB5u, 0x2Fu, 0xFDu };
    buf_bytes(dst, k_magic, sizeof(k_magic));
    buf_u8(dst, 0xA4u); /* Single_Segment=1, FCS_Field_Size=2 (4 B), Content_Checksum=1 */
    buf_u32(dst, (uint32_t)len);
    uint32_t bh = 1u | ((uint32_t)len << 3); /* Last_Block=1, Block_Type=Raw(0) */
    buf_u8(dst, (uint8_t)(bh & 0xFFu));
    buf_u8(dst, (uint8_t)((bh >> 8) & 0xFFu));
    buf_u8(dst, (uint8_t)((bh >> 16) & 0xFFu));
    buf_bytes(dst, src, len);
    buf_u32(dst, xxh64_lo32(src, len));
}

static Buf wrap_in_emr(const Buf* eir2_pay, int use_zstd) {
    Buf sec_raw = { 0 };
    Ember_EirHeader eh;
    Ember_FileHeader fh;
    Ember_SectionEntry se;
    Buf out = { 0 };
    Buf comp = { 0 };

    memset(&eh, 0, sizeof(eh));
    eh.header_size = sizeof(eh);
    eh.flat_base_va = 0x400000;
    eh.flat_region_size = 0x100000;
    buf_bytes(&sec_raw, &eh, sizeof(eh));
    buf_bytes(&sec_raw, eir2_pay->data, eir2_pay->len);

    memset(&fh, 0, sizeof(fh));
    fh.magic = EMBER_MAGIC;
    fh.version = EMBER_VERSION;
    fh.engine_id = 0;
    fh.section_count = 1;

    memset(&se, 0, sizeof(se));
    se.type = EMBER_SECT_EIR;
    se.offset = (uint32_t)(sizeof(fh) + sizeof(se));
    se.uncompressed_size = (uint32_t)sec_raw.len;

    if (use_zstd) {
        buf_zstd_raw_frame(&comp, sec_raw.data, sec_raw.len);
        se.compression = EMBER_COMP_ZSTD;
        se.size = (uint32_t)comp.len;
    } else {
        se.compression = EMBER_COMP_NONE;
        se.size = (uint32_t)sec_raw.len;
    }

    buf_bytes(&out, &fh, sizeof(fh));
    buf_bytes(&out, &se, sizeof(se));
    if (use_zstd)
        buf_bytes(&out, comp.data, comp.len);
    else
        buf_bytes(&out, sec_raw.data, sec_raw.len);

    buf_free(&sec_raw);
    buf_free(&comp);
    return out;
}

/* ---- Positive test suites ------------------------------------------------ */

static void test_valid_minimal_and_container(void) {
    ModBuild mb;
    mod_init(&mb);
    uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
    FuncBuild* f0 = mod_add_func(&mb, s0, 1, 0, 0);
    emit_ret_void(f0);

    Buf pay = mod_finish(&mb);
    Eir2ValidateSummary sum;
    expect_ok("minimal valid module", &pay, &mb, &sum);
    CHECK(sum.func_count == 1 && sum.block_count == 1 && sum.instr_count == 1, "minimal summary mismatch");

    /* NULL module output pointer must fail cleanly. */
    char err[256] = { 0 };
    CHECK(eir2_module_parse(pay.data, pay.len, NULL, err, sizeof(err)) != 0, "NULL Eir2Module accepted");
    CHECK(strstr(err, "NULL") != NULL, "unexpected NULL module err: %s", err);

    /* Uncompressed and zstd .emr containers. */
    Buf emr_raw = wrap_in_emr(&pay, 0);
    Buf emr_zstd = wrap_in_emr(&pay, 1);
    CHECK(eir2_validate_file(emr_raw.data, emr_raw.len, NULL, err, sizeof(err), &sum) == 0,
          "uncompressed emr failed: %s", err);
    CHECK(eir2_validate_file(emr_zstd.data, emr_zstd.len, NULL, err, sizeof(err), &sum) == 0, "zstd emr failed: %s",
          err);
    CHECK(sum.eir_on_disk > 0, "eir_on_disk not populated");

    /* Container hostile checks. */
    test_container_hostile_inputs(&emr_raw, &emr_zstd);

    /* V5 ring header validation inside eir2_validate_file / eir2_extract_payload. */
    {
        const struct {
            const char* name;
            uint32_t mring;
            uint32_t sring;
            uint32_t sc_cnt;
            uint32_t sc_w;
            uint32_t sc_base;
            uint32_t sc_stride;
            uint32_t out_va;
            int expect_ok;
        } cases[] = {
            { "valid V5 rings", 65536u, 16384u, 4u, 2u, 0x500000u, 16384u * 4u, 0x450000u, 1 },
            { "non-pow2 master ring", 12345u, 0u, 0u, 0u, 0u, 0u, 0x450000u, 0 },
            { "too-small master ring", 32u, 0u, 0u, 0u, 0u, 0u, 0x450000u, 0 },
            { "scope ring with 0 channels", 65536u, 16384u, 0u, 0u, 0u, 0u, 0x450000u, 0 },
            { "scope stride too small", 65536u, 16384u, 4u, 2u, 0x500000u, 16384u * 2u, 0x450000u, 0 },
            { "master ring past PROG_TOP", 65536u, 0u, 0u, 0u, 0u, 0u, EMBER_PROG_TOP - 32u, 0 },
        };
        for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
            Buf emr = { 0 };
            buf_bytes(&emr, emr_raw.data, emr_raw.len);
            size_t eh_off = sizeof(Ember_FileHeader) + sizeof(Ember_SectionEntry);
            Ember_EirHeader eh;
            memcpy(&eh, emr.data + eh_off, sizeof(eh));
            eh.output_va = cases[ci].out_va;
            eh.scope_channel_count = cases[ci].sc_cnt;
            eh.scope_channel_width = cases[ci].sc_w;
            eh.scope_base_va = cases[ci].sc_base;
            eh.scope_channel_stride = cases[ci].sc_stride;
            eh.master_ring_frames = cases[ci].mring;
            eh.scope_ring_frames = cases[ci].sring;
            memcpy(emr.data + eh_off, &eh, sizeof(eh));
            int rc = eir2_validate_file(emr.data, emr.len, NULL, err, sizeof(err), NULL);
            if (cases[ci].expect_ok) {
                CHECK(rc == 0, "V5 container '%s' rejected: %s", cases[ci].name, err);
            } else {
                CHECK(rc != 0, "V5 container '%s' unexpectedly accepted", cases[ci].name);
            }
            buf_free(&emr);
        }
    }

    buf_free(&emr_raw);
    buf_free(&emr_zstd);
    buf_free(&pay);
    mod_free(&mb);
}

static void test_valid_high_slots_pcopy_and_frame_preservation(void) {
    ModBuild mb;
    mod_init(&mb);
    uint8_t v0_bytes[16] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    mod_add_f64(&mb, 3.141592653589793);
    mod_add_f64(&mb, -2.718281828459045);
    mod_add_v128(&mb, v0_bytes);
    uint32_t s_void = mod_add_sig(&mb, NULL, 0, NULL, 0);

    FuncBuild* f1 = mod_add_func(&mb, s_void, 1, 0, 0);
    emit_ret_void(f1);

    /* Entry func#0: 1025 INT slots, 513 VEC slots; exercises 0xFF slot escapes,
     * PCOPY swap cycle across hardware slot 0 and frame slot 300/255, and
     * slot >= 64 preservation across a call with live_mask = 0. */
    FuncBuild* f0 = mod_add_func(&mb, s_void, 2, 1025, 513);
    emit_mov_imm(f0, EIR2_T_I32, 0, 10);
    emit_mov_imm(f0, EIR2_T_I32, 300, 20);
    emit_mov_imm(f0, EIR2_T_I32, 1024, 30);
    emit_mov_imm(f0, EIR2_T_F64, 0, 0);
    emit_mov_imm(f0, EIR2_T_F64, 255, 1);
    emit_mov_imm(f0, EIR2_T_V4F32, 512, 0);

    buf_u8(&f0->ops, EIR2_OP_PCOPY);
    buf_uleb(&f0->imms, 5);
    buf_u8(&f0->ops, (uint8_t)EIR2_T_I32);
    buf_slot(&f0->regs, 0);
    buf_slot(&f0->regs, 300);
    buf_u8(&f0->ops, (uint8_t)EIR2_T_I32);
    buf_slot(&f0->regs, 300);
    buf_slot(&f0->regs, 0);
    buf_u8(&f0->ops, (uint8_t)EIR2_T_F64);
    buf_slot(&f0->regs, 0);
    buf_slot(&f0->regs, 255);
    buf_u8(&f0->ops, (uint8_t)EIR2_T_F64);
    buf_slot(&f0->regs, 255);
    buf_slot(&f0->regs, 0);
    buf_u8(&f0->ops, (uint8_t)(EIR2_T_I32 | EIR2_PCOPY_IS_IMM));
    buf_slot(&f0->regs, 70);
    buf_sleb(&f0->imms, 99);

    buf_u8(&f0->ops, EIR2_OP_CALL_INTERNAL);
    buf_u8(&f0->ops, 0);
    buf_uleb(&f0->imms, 1);

    emit_br(f0, 1);

    emit_add_rr(f0, EIR2_T_I32, 0, 70, 300);
    emit_add_rr(f0, EIR2_T_I32, 0, 0, 1024);
    emit_fadd_rr(f0, EIR2_T_F64, 0, 255, 255);
    emit_fadd_rr(f0, EIR2_T_V4F32, 512, 512, 512);
    emit_ret_void(f0);

    Buf pay = mod_finish(&mb);
    expect_ok("high slots + pcopy + frame-slot preservation", &pay, &mb, NULL);
    buf_free(&pay);
    mod_free(&mb);
}

static void test_valid_calls_tail_icall_simd_and_intrinsics(void) {
    ModBuild mb;
    mod_init(&mb);
    mb.flags = EIR2_FLAG_FTZ;
    uint8_t v0[16] = { 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 9, 10, 11, 12, 13, 14, 15, 16 };
    uint8_t v1[16] = { 0xAA, 0xBB, 0xCC, 0xDD, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    mod_add_v128(&mb, v0);
    mod_add_v128(&mb, v1);
    mod_add_f64(&mb, 1.25);
    mod_add_f64(&mb, -0.5);
    mod_add_f32(&mb, 44100.0f);
    mod_add_f32(&mb, -1.0f);

    uint32_t s_entry = mod_add_sig(&mb, NULL, 0, NULL, 0);
    Eir2Type p1[] = { EIR2_T_I32, EIR2_T_F64, EIR2_T_V4F32, EIR2_T_PTR };
    Eir2Type r1[] = { EIR2_T_I64, EIR2_T_F32, EIR2_T_V2F64 };
    uint32_t s_multi = mod_add_sig(&mb, p1, 4, r1, 3);
    uint32_t s_multi_dup = mod_add_sig(&mb, p1, 4, r1, 3);

    FuncBuild* f0 = mod_add_func(&mb, s_entry, 2, 16, 16);
    FuncBuild* f1 = mod_add_func(&mb, s_multi, 1, 4, 4);
    FuncBuild* f2 = mod_add_func(&mb, s_multi_dup, 1, 4, 4);
    FuncBuild* f3 = mod_add_func(&mb, s_multi, 1, 4, 4);

    uint32_t tbl_entries[] = { 1, 2 };
    uint32_t tbl0 = mod_add_icall_table(&mb, s_multi, tbl_entries, 2);

    /* func#2: params i0(i32), v0(f64), v1(v4f32), i1(ptr) */
    buf_u8(&f2->ops, EIR2_OP_SEXT);
    buf_u8(&f2->ops, (uint8_t)(EIR2_T_I64 | (EIR2_T_I32 << 4)));
    buf_u8(&f2->ops, 1);
    buf_slot(&f2->regs, 2);
    buf_slot(&f2->regs, 0);
    buf_u8(&f2->ops, EIR2_OP_FPTRUNC);
    buf_u8(&f2->ops, (uint8_t)(EIR2_T_F32 | (EIR2_T_F64 << 4)));
    buf_u8(&f2->ops, 1);
    buf_slot(&f2->regs, 2);
    buf_slot(&f2->regs, 0);
    buf_u8(&f2->ops, EIR2_OP_RET);
    buf_u8(&f2->ops, EIR2_RET_HAS_IMM);
    buf_u8(&f2->ops, 0x04u);
    buf_slot(&f2->regs, 2);
    buf_slot(&f2->regs, 2);
    buf_uleb(&f2->imms, 0);

    /* func#1: TAIL_CALL func#2 */
    buf_u8(&f1->ops, EIR2_OP_TAIL_CALL);
    buf_u8(&f1->ops, 0);
    buf_uleb(&f1->imms, 2);
    buf_slot(&f1->regs, 0);
    buf_slot(&f1->regs, 0);
    buf_slot(&f1->regs, 1);
    buf_slot(&f1->regs, 1);

    /* func#3: TAIL_CALL_INDIRECT tbl0[i0] sig#s_multi_dup */
    buf_u8(&f3->ops, EIR2_OP_TAIL_CALL_INDIRECT);
    buf_u8(&f3->ops, 0);
    buf_uleb(&f3->imms, tbl0);
    buf_uleb(&f3->imms, s_multi_dup);
    buf_slot(&f3->regs, 0);
    buf_slot(&f3->regs, 0);
    buf_slot(&f3->regs, 0);
    buf_slot(&f3->regs, 1);
    buf_slot(&f3->regs, 1);

    /* func#0 (entry) */
    emit_mov_imm(f0, EIR2_T_I32, 0, 1);
    emit_mov_imm(f0, EIR2_T_PTR, 1, 64);
    emit_mov_imm(f0, EIR2_T_F64, 0, 0);
    emit_mov_imm(f0, EIR2_T_F32, 1, 0);

    buf_u8(&f0->ops, EIR2_OP_INSERTELT);
    buf_u8(&f0->ops, (uint8_t)(EIR2_T_V4F32 | (EIR2_T_F32 << 4)));
    buf_u8(&f0->ops, EIR2_INS_BASE_ZERO);
    buf_slot(&f0->regs, 2);
    buf_slot(&f0->regs, 1);
    buf_uleb(&f0->imms, 0);

    buf_u8(&f0->ops, EIR2_OP_INSERTELT);
    buf_u8(&f0->ops, (uint8_t)(EIR2_T_V4F32 | (EIR2_T_F32 << 4)));
    buf_u8(&f0->ops, EIR2_INS_BASE_POISON | EIR2_INS_ELT_IMM);
    buf_slot(&f0->regs, 3);
    buf_uleb(&f0->imms, 1);
    buf_uleb(&f0->imms, 1);

    buf_u8(&f0->ops, EIR2_OP_SHUFFLE);
    buf_u8(&f0->ops, (uint8_t)(EIR2_T_V4F32 | (EIR2_T_V4F32 << 4)));
    buf_u8(&f0->ops, EIR2_SHUF_HAS_SRC1 | EIR2_SHUF_SRC0_IMM);
    buf_slot(&f0->regs, 4);
    buf_slot(&f0->regs, 2);
    buf_uleb(&f0->imms, 0);
    buf_uleb(&f0->imms, 4);
    buf_uleb(&f0->imms, 0);
    buf_uleb(&f0->imms, 4);
    buf_uleb(&f0->imms, EIR2_SHUF_UNDEF);
    buf_uleb(&f0->imms, 1);

    buf_u8(&f0->ops, EIR2_OP_EXTRACTELT);
    buf_u8(&f0->ops, (uint8_t)(EIR2_T_F32 | (EIR2_T_V4F32 << 4)));
    buf_slot(&f0->regs, 5);
    buf_slot(&f0->regs, 4);
    buf_uleb(&f0->imms, 2);

    buf_u8(&f0->ops, EIR2_OP_CALL_MATH);
    buf_u8(&f0->ops, EIR2_MATH_SIN);
    buf_u8(&f0->ops, EIR2_T_F64);
    buf_u8(&f0->ops, 1);
    buf_slot(&f0->regs, 6);
    buf_slot(&f0->regs, 0);

    buf_u8(&f0->ops, EIR2_OP_CALL_INTERNAL);
    buf_u8(&f0->ops, EIR2_CALL_HAS_IMM);
    buf_u8(&f0->ops, 0x02u);
    buf_uleb(&f0->imms, 1);
    buf_uleb(&f0->imms, 1);
    buf_slot(&f0->regs, 2);
    buf_slot(&f0->regs, 7);
    buf_slot(&f0->regs, 8);
    buf_slot(&f0->regs, 0);
    buf_slot(&f0->regs, 4);
    buf_slot(&f0->regs, 1);

    buf_u8(&f0->ops, EIR2_OP_CALL_INDIRECT);
    buf_u8(&f0->ops, 0);
    buf_uleb(&f0->imms, tbl0);
    buf_uleb(&f0->imms, s_multi_dup);
    buf_slot(&f0->regs, 3);
    buf_slot(&f0->regs, 9);
    buf_slot(&f0->regs, 10);
    buf_slot(&f0->regs, 0);
    buf_slot(&f0->regs, 0);
    buf_slot(&f0->regs, 6);
    buf_slot(&f0->regs, 4);
    buf_slot(&f0->regs, 1);

    buf_u8(&f0->ops, EIR2_OP_CALL_RUNTIME);
    buf_u8(&f0->ops, EIR2_CALL_HAS_IMM);
    buf_u8(&f0->ops, 0x01u);
    buf_uleb(&f0->imms, EIR2_INTRIN_HOST_COMMIT);
    buf_sleb(&f0->imms, 100);
    buf_slot(&f0->regs, 4);

    buf_u8(&f0->ops, EIR2_OP_CALL_RUNTIME);
    buf_u8(&f0->ops, EIR2_CALL_HAS_IMM);
    buf_u8(&f0->ops, 0x0Cu);
    buf_uleb(&f0->imms, EIR2_INTRIN_GSM_DECODE);
    buf_sleb(&f0->imms, 65);
    buf_sleb(&f0->imms, 320);
    buf_slot(&f0->regs, 5);
    buf_slot(&f0->regs, 1);
    buf_slot(&f0->regs, 1);

    buf_u8(&f0->ops, EIR2_OP_ALLOCA);
    buf_slot(&f0->regs, 6);
    buf_uleb(&f0->imms, 256);
    buf_uleb(&f0->imms, 16);

    buf_u8(&f0->ops, EIR2_OP_MEMSET);
    buf_u8(&f0->ops, EIR2_MEM_HAS_BASE);
    buf_slot(&f0->regs, 6);
    buf_sleb(&f0->imms, 0);
    buf_sleb(&f0->imms, 0);
    buf_uleb(&f0->imms, 256);

    buf_u8(&f0->ops, EIR2_OP_SWITCH);
    buf_u8(&f0->ops, EIR2_T_I32);
    buf_slot(&f0->regs, 4);
    buf_uleb(&f0->imms, 1);
    buf_uleb(&f0->imms, 1);
    buf_sleb(&f0->imms, 0);
    buf_uleb(&f0->imms, 1);

    emit_ret_void(f0);

    Buf pay = mod_finish(&mb);
    Eir2ValidateSummary sum;
    expect_ok("full feature synthetic EIR v2 module", &pay, &mb, &sum);
    CHECK(sum.func_count == 4 && sum.sig_count == 3 && sum.icall_table_count == 1, "full summary mismatch");
    buf_free(&pay);
    mod_free(&mb);
}

static void test_valid_diamond_and_loop_cfg(void) {
    ModBuild mb;
    mod_init(&mb);
    mod_add_f64(&mb, 1.0);
    uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);

    /* Helper func#1: () -> () */
    FuncBuild* f1 = mod_add_func(&mb, s0, 1, 0, 0);
    emit_ret_void(f1);

    /* 5 blocks:
     *   bb0 -> {bb1, bb2} (diamond defining i1 and v0 on both paths)
     *   bb1 -> bb3, bb2 -> bb3
     *   bb3: real loop header reading i1 & v0, calling f1 preserving {i1, v0},
     *        incrementing i1, and branching via BR_CMP back to bb3 or to bb4!
     *   bb4: ret */
    FuncBuild* f = mod_add_func(&mb, s0, 5, 3, 2);
    /* bb0 */
    emit_mov_imm(f, EIR2_T_I1, 0, 1);
    emit_br_cond(f, 0, 1, 2);
    /* bb1 */
    emit_mov_imm(f, EIR2_T_I32, 1, 0);
    emit_mov_imm(f, EIR2_T_F64, 0, 0);
    emit_br(f, 3);
    /* bb2 */
    emit_mov_imm(f, EIR2_T_I32, 1, 1);
    emit_mov_imm(f, EIR2_T_F64, 0, 0);
    emit_br(f, 3);
    /* bb3 (loop with backedge bb3 -> bb3 + call preserving live i1 & v0) */
    buf_u8(&f->ops, EIR2_OP_CALL_INTERNAL);
    buf_u8(&f->ops, 0);
    buf_uleb(&f->imms, 1);
    buf_u8(&f->ops, EIR2_OP_ADD);
    buf_u8(&f->ops, (uint8_t)(EIR2_T_I32 | (EIR2_T_I32 << 4)));
    buf_u8(&f->ops, 2u | EIR2_VAL_HAS_IMM);
    buf_u8(&f->ops, 0x02u); /* rhs imm 1 */
    buf_slot(&f->regs, 1);
    buf_slot(&f->regs, 1);
    buf_sleb(&f->imms, 1);
    emit_fadd_rr(f, EIR2_T_F64, 0, 0, 0);
    buf_u8(&f->ops, EIR2_OP_BR_CMP);
    buf_u8(&f->ops, (uint8_t)EIR2_T_I32);
    buf_u8(&f->ops, EIR2_ICMP_SLT);
    buf_u8(&f->ops, EIR2_CMP_B_IMM);
    buf_slot(&f->regs, 1);
    buf_sleb(&f->imms, 10);
    buf_uleb(&f->imms, 3); /* backedge -> bb3! */
    buf_uleb(&f->imms, 4); /* exit -> bb4 */
    /* bb4 */
    emit_ret_void(f);

    Buf pay = mod_finish(&mb);
    expect_ok("valid diamond + loop backedge CFG", &pay, &mb, NULL);
    buf_free(&pay);
    mod_free(&mb);
}

static void test_valid_all_formats_and_cross_class_bitcast(void) {
    ModBuild mb;
    mod_init(&mb);
    uint8_t vz[16] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    mod_add_v128(&mb, vz);
    mod_add_f64(&mb, 2.5);
    mod_add_f32(&mb, 0.5f);
    uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);

    /* 4 blocks covering LOAD, STORE, ICMP/FCMP (scalar & vector), BR_CMP (fcmp),
     * MOV, SELECT, GEP, VAL_HAS_IMM, BITCAST i64<->v2f32, TRAP, UNREACHABLE. */
    FuncBuild* f = mod_add_func(&mb, s0, 4, 8, 6);

    /* bb0 */
    /* LOAD without base: i0 = load.ptr [mem+16] */
    buf_u8(&f->ops, EIR2_OP_LOAD);
    buf_u8(&f->ops, EIR2_T_PTR);
    buf_u8(&f->ops, 0);
    buf_slot(&f->regs, 0);
    buf_sleb(&f->imms, 16);

    /* GEP with imm offset: i1 = gep.ptr i0, 32 */
    buf_u8(&f->ops, EIR2_OP_GEP);
    buf_u8(&f->ops, (uint8_t)(EIR2_T_PTR | (EIR2_T_I32 << 4)));
    buf_u8(&f->ops, 2u | EIR2_VAL_HAS_IMM);
    buf_u8(&f->ops, 0x02u);
    buf_slot(&f->regs, 1);
    buf_slot(&f->regs, 0);
    buf_sleb(&f->imms, 32);

    /* LOAD with base: i2 = load.i64 [i1+8] */
    buf_u8(&f->ops, EIR2_OP_LOAD);
    buf_u8(&f->ops, EIR2_T_I64);
    buf_u8(&f->ops, EIR2_MEM_HAS_BASE);
    buf_slot(&f->regs, 2);
    buf_slot(&f->regs, 1);
    buf_sleb(&f->imms, 8);

    /* Cross-class BITCAST i64 (INT i2) -> v2f32 (VEC v0) while NO VEC slot is defined yet! */
    buf_u8(&f->ops, EIR2_OP_BITCAST);
    buf_u8(&f->ops, (uint8_t)(EIR2_T_V2F32 | (EIR2_T_I64 << 4)));
    buf_u8(&f->ops, 1);
    buf_slot(&f->regs, 0); /* dst v0 (VEC) */
    buf_slot(&f->regs, 2); /* src i2 (INT) */

    /* Cross-class BITCAST v2f32 (VEC v0) -> i64 (INT i3) */
    buf_u8(&f->ops, EIR2_OP_BITCAST);
    buf_u8(&f->ops, (uint8_t)(EIR2_T_I64 | (EIR2_T_V2F32 << 4)));
    buf_u8(&f->ops, 1);
    buf_slot(&f->regs, 3); /* dst i3 (INT) */
    buf_slot(&f->regs, 0); /* src v0 (VEC) */

    /* MOV (INT and VEC) */
    buf_u8(&f->ops, EIR2_OP_MOV);
    buf_u8(&f->ops, EIR2_T_I64);
    buf_slot(&f->regs, 4);
    buf_slot(&f->regs, 3);
    buf_u8(&f->ops, EIR2_OP_MOV);
    buf_u8(&f->ops, EIR2_T_V2F32);
    buf_slot(&f->regs, 1);
    buf_slot(&f->regs, 0);

    /* STORE reg val with base & STORE imm val without base */
    buf_u8(&f->ops, EIR2_OP_STORE);
    buf_u8(&f->ops, EIR2_T_I64);
    buf_u8(&f->ops, EIR2_MEM_HAS_BASE);
    buf_slot(&f->regs, 4);
    buf_slot(&f->regs, 1);
    buf_sleb(&f->imms, 0);

    buf_u8(&f->ops, EIR2_OP_STORE);
    buf_u8(&f->ops, EIR2_T_F32);
    buf_u8(&f->ops, EIR2_STORE_VAL_IMM);
    buf_sleb(&f->imms, 4);
    buf_uleb(&f->imms, 0); /* f32#0 */

    /* Scalar ICMP with imm -> i5, then scalar SELECT -> i6 */
    buf_u8(&f->ops, EIR2_OP_ICMP);
    buf_u8(&f->ops, (uint8_t)(EIR2_T_I1 | (EIR2_T_I64 << 4)));
    buf_u8(&f->ops, EIR2_ICMP_EQ);
    buf_u8(&f->ops, EIR2_CMP_B_IMM);
    buf_slot(&f->regs, 5);
    buf_slot(&f->regs, 4);
    buf_sleb(&f->imms, 0);

    buf_u8(&f->ops, EIR2_OP_SELECT);
    buf_u8(&f->ops, (uint8_t)(EIR2_T_I64 | (EIR2_T_I64 << 4)));
    buf_u8(&f->ops, 3u | EIR2_VAL_HAS_IMM);
    buf_u8(&f->ops, 0x04u); /* false val imm */
    buf_slot(&f->regs, 6);
    buf_slot(&f->regs, 5);
    buf_slot(&f->regs, 4);
    buf_sleb(&f->imms, 42);

    /* Vector FCMP (v4f32 -> v4i32) + vector SELECT */
    emit_mov_imm(f, EIR2_T_V4F32, 2, 0);
    buf_u8(&f->ops, EIR2_OP_FCMP);
    buf_u8(&f->ops, (uint8_t)(EIR2_T_V4I32 | (EIR2_T_V4F32 << 4)));
    buf_u8(&f->ops, EIR2_FCMP_OLT);
    buf_u8(&f->ops, 0);
    buf_slot(&f->regs, 3);
    buf_slot(&f->regs, 2);
    buf_slot(&f->regs, 2);

    buf_u8(&f->ops, EIR2_OP_SELECT);
    buf_u8(&f->ops, (uint8_t)(EIR2_T_V4F32 | (EIR2_T_V4F32 << 4)));
    buf_u8(&f->ops, 3);
    buf_slot(&f->regs, 4);
    buf_slot(&f->regs, 3);
    buf_slot(&f->regs, 2);
    buf_slot(&f->regs, 2);

    /* Scalar BR_CMP (fcmp) -> bb1 / bb2 */
    emit_mov_imm(f, EIR2_T_F64, 5, 0);
    buf_u8(&f->ops, EIR2_OP_BR_CMP);
    buf_u8(&f->ops, (uint8_t)(EIR2_T_F64 | EIR2_BRCMP_IS_FCMP));
    buf_u8(&f->ops, EIR2_FCMP_OGT);
    buf_u8(&f->ops, EIR2_CMP_B_IMM);
    buf_slot(&f->regs, 5);
    buf_uleb(&f->imms, 0);
    buf_uleb(&f->imms, 1);
    buf_uleb(&f->imms, 2);

    /* bb1: ret */
    emit_ret_void(f);
    /* bb2: trap */
    buf_u8(&f->ops, EIR2_OP_TRAP);
    /* bb3: unreachable (unreachable block with no reads) */
    buf_u8(&f->ops, EIR2_OP_UNREACHABLE);

    Buf pay = mod_finish(&mb);
    expect_ok("all formats + cross-class bitcast i64<->v2f32", &pay, &mb, NULL);
    buf_free(&pay);
    mod_free(&mb);
}

/* ---- Negative / hostile-input test suites -------------------------------- */

static void test_reject_def_before_use_leaks(void) {
    /* 1. Direct use of undefined INT slot in entry block */
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 2, 0);
        emit_add_rr(f, EIR2_T_I32, 1, 0, 0);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("def-before-use direct INT", pay.data, pay.len, "INT slot 0 used before being defined");
        buf_free(&pay);
        mod_free(&mb);
    }

    /* 2. Direct use of undefined VEC slot in entry block */
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 0, 2);
        emit_fadd_rr(f, EIR2_T_F64, 1, 0, 0);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("def-before-use direct VEC", pay.data, pay.len, "VEC slot 0 used before being defined");
        buf_free(&pay);
        mod_free(&mb);
    }

    /* 3. Cross-class BITCAST i64 -> v2f32 with v0 defined but i0 UNDEFINED! */
    {
        ModBuild mb;
        mod_init(&mb);
        mod_add_f64(&mb, 1.0);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 1, 1);
        emit_mov_imm(f, EIR2_T_F64, 0, 0); /* v0 defined, i0 NOT defined */
        buf_u8(&f->ops, EIR2_OP_BITCAST);
        buf_u8(&f->ops, (uint8_t)(EIR2_T_V2F32 | (EIR2_T_I64 << 4)));
        buf_u8(&f->ops, 1);
        buf_slot(&f->regs, 0);
        buf_slot(&f->regs, 0); /* reads i0 (INT), NOT v0! */
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("bitcast i64->v2f32 undefined INT source", pay.data, pay.len,
                      "INT slot 0 used before being defined");
        buf_free(&pay);
        mod_free(&mb);
    }

    /* 4. Diamond CFG partial-path leak (INT) */
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 4, 2, 0);
        emit_mov_imm(f, EIR2_T_I1, 0, 1);
        emit_br_cond(f, 0, 1, 2);
        emit_mov_imm(f, EIR2_T_I32, 1, 7);
        emit_br(f, 3);
        emit_br(f, 3);
        emit_add_rr(f, EIR2_T_I32, 1, 1, 1);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("def-before-use diamond partial INT", pay.data, pay.len, "INT slot 1 used before being defined");
        buf_free(&pay);
        mod_free(&mb);
    }

    /* 5. Diamond CFG partial-path leak (escaped VEC slot 300) */
    {
        ModBuild mb;
        mod_init(&mb);
        mod_add_f64(&mb, 1.0);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 4, 1, 301);
        emit_mov_imm(f, EIR2_T_I1, 0, 1);
        emit_br_cond(f, 0, 1, 2);
        emit_mov_imm(f, EIR2_T_F64, 300, 0);
        emit_br(f, 3);
        emit_br(f, 3);
        emit_fadd_rr(f, EIR2_T_F64, 300, 300, 300);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("def-before-use diamond partial VEC 300", pay.data, pay.len,
                      "VEC slot 300 used before being defined");
        buf_free(&pay);
        mod_free(&mb);
    }

    /* 10. PCOPY parallel read-before-write */
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 2, 0);
        buf_u8(&f->ops, EIR2_OP_PCOPY);
        buf_uleb(&f->imms, 2);
        buf_u8(&f->ops, (uint8_t)(EIR2_T_I32 | EIR2_PCOPY_IS_IMM));
        buf_slot(&f->regs, 0);
        buf_sleb(&f->imms, 1);
        buf_u8(&f->ops, (uint8_t)EIR2_T_I32);
        buf_slot(&f->regs, 1);
        buf_slot(&f->regs, 0);
        emit_ret_void(f);

        Buf pay = mod_finish(&mb);
        expect_reject("pcopy reads dst defined in same bundle", pay.data, pay.len,
                      "INT slot 0 used before being defined");
        buf_free(&pay);
        mod_free(&mb);
    }

    /* 11. Unreachable block reading undefined slot */
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 2, 1, 0);
        emit_ret_void(f);
        emit_add_rr(f, EIR2_T_I32, 0, 0, 0);
        emit_ret_void(f);

        Buf pay = mod_finish(&mb);
        expect_reject("unreachable block reads undefined slot", pay.data, pay.len,
                      "INT slot 0 used before being defined");
        buf_free(&pay);
        mod_free(&mb);
    }
}

static void test_reject_icall_and_tail_call_violations(void) {
    /* 1. OOB target function index in icall table */
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f0 = mod_add_func(&mb, s0, 1, 0, 0);
        emit_ret_void(f0);
        uint32_t bad_ent[] = { 99 };
        mod_add_icall_table(&mb, s0, bad_ent, 1);
        Buf pay = mod_finish(&mb);
        expect_reject("icall table OOB func index", pay.data, pay.len, "target func 99 out of range");
        buf_free(&pay);
        mod_free(&mb);
    }

    /* 2. icall table entry func signature mismatch */
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        Eir2Type p1[] = { EIR2_T_I32 };
        uint32_t s1 = mod_add_sig(&mb, p1, 1, NULL, 0);
        FuncBuild* f0 = mod_add_func(&mb, s0, 1, 0, 0);
        emit_ret_void(f0);
        FuncBuild* f1 = mod_add_func(&mb, s1, 1, 1, 0);
        emit_ret_void(f1);
        uint32_t ent[] = { 1 };
        mod_add_icall_table(&mb, s0, ent, 1);
        Buf pay = mod_finish(&mb);
        expect_reject("icall table entry signature mismatch", pay.data, pay.len, "signature mismatch");
        buf_free(&pay);
        mod_free(&mb);
    }

    /* 3. CALL_INDIRECT site sig_idx disagrees with table sig_idx */
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        Eir2Type p1[] = { EIR2_T_I32 };
        uint32_t s1 = mod_add_sig(&mb, p1, 1, NULL, 0);
        FuncBuild* f0 = mod_add_func(&mb, s0, 1, 1, 0);
        FuncBuild* f1 = mod_add_func(&mb, s1, 1, 1, 0);
        emit_ret_void(f1);
        uint32_t ent[] = { 1 };
        uint32_t tbl = mod_add_icall_table(&mb, s1, ent, 1);
        emit_mov_imm(f0, EIR2_T_I32, 0, 0);
        buf_u8(&f0->ops, EIR2_OP_CALL_INDIRECT);
        buf_u8(&f0->ops, 0);
        buf_uleb(&f0->imms, tbl);
        buf_uleb(&f0->imms, s0);
        buf_slot(&f0->regs, 0);
        emit_ret_void(f0);
        Buf pay = mod_finish(&mb);
        expect_reject("call_indirect site sig mismatch", pay.data, pay.len, "does not match table signature");
        buf_free(&pay);
        mod_free(&mb);
    }

    /* 4. CALL_INDIRECT OOB table_idx */
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f0 = mod_add_func(&mb, s0, 1, 1, 0);
        emit_mov_imm(f0, EIR2_T_I32, 0, 0);
        buf_u8(&f0->ops, EIR2_OP_CALL_INDIRECT);
        buf_u8(&f0->ops, 0);
        buf_uleb(&f0->imms, 0);
        buf_uleb(&f0->imms, s0);
        buf_slot(&f0->regs, 0);
        emit_ret_void(f0);
        Buf pay = mod_finish(&mb);
        expect_reject("call_indirect OOB table_idx", pay.data, pay.len, "table index 0 out of range");
        buf_free(&pay);
        mod_free(&mb);
    }

    /* 5. TAIL_CALL return signature mismatch with caller */
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        Eir2Type r1[] = { EIR2_T_I32 };
        uint32_t s1 = mod_add_sig(&mb, NULL, 0, r1, 1);
        FuncBuild* f0 = mod_add_func(&mb, s0, 1, 0, 0);
        FuncBuild* f1 = mod_add_func(&mb, s1, 1, 1, 0);
        emit_mov_imm(f1, EIR2_T_I32, 0, 7);
        buf_u8(&f1->ops, EIR2_OP_RET);
        buf_u8(&f1->ops, 0);
        buf_slot(&f1->regs, 0);

        buf_u8(&f0->ops, EIR2_OP_TAIL_CALL);
        buf_u8(&f0->ops, 0);
        buf_uleb(&f0->imms, 1);
        Buf pay = mod_finish(&mb);
        expect_reject("tail_call return signature mismatch", pay.data, pay.len,
                      "tail_call callee return signature does not match");
        buf_free(&pay);
        mod_free(&mb);
    }

    /* 6. TAIL_CALL_INDIRECT return signature mismatch with caller */
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        Eir2Type r1[] = { EIR2_T_I32 };
        uint32_t s1 = mod_add_sig(&mb, NULL, 0, r1, 1);
        FuncBuild* f0 = mod_add_func(&mb, s0, 1, 1, 0);
        FuncBuild* f1 = mod_add_func(&mb, s1, 1, 1, 0);
        emit_mov_imm(f1, EIR2_T_I32, 0, 7);
        buf_u8(&f1->ops, EIR2_OP_RET);
        buf_u8(&f1->ops, 0);
        buf_slot(&f1->regs, 0);
        uint32_t ent[] = { 1 };
        uint32_t tbl = mod_add_icall_table(&mb, s1, ent, 1);

        emit_mov_imm(f0, EIR2_T_I32, 0, 0);
        buf_u8(&f0->ops, EIR2_OP_TAIL_CALL_INDIRECT);
        buf_u8(&f0->ops, 0);
        buf_uleb(&f0->imms, tbl);
        buf_uleb(&f0->imms, s1);
        buf_slot(&f0->regs, 0);
        Buf pay = mod_finish(&mb);
        expect_reject("tail_call_indirect return signature mismatch", pay.data, pay.len,
                      "tail_call_indirect return signature does not match");
        buf_free(&pay);
        mod_free(&mb);
    }

    /* 7. Empty icall table */
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f0 = mod_add_func(&mb, s0, 1, 0, 0);
        emit_ret_void(f0);
        mod_add_icall_table(&mb, s0, NULL, 0);
        Buf pay = mod_finish(&mb);
        expect_reject("empty icall table", pay.data, pay.len, "has zero entries");
        buf_free(&pay);
        mod_free(&mb);
    }

    /* 8. Duplicate return destination slot in multi-return CALL_INTERNAL */
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        Eir2Type r2[] = { EIR2_T_I32, EIR2_T_I64 };
        uint32_t s1 = mod_add_sig(&mb, NULL, 0, r2, 2);
        FuncBuild* f0 = mod_add_func(&mb, s0, 1, 2, 0);
        FuncBuild* f1 = mod_add_func(&mb, s1, 1, 0, 0);
        buf_u8(&f1->ops, EIR2_OP_RET);
        buf_u8(&f1->ops, EIR2_RET_HAS_IMM);
        buf_u8(&f1->ops, 0x03u);
        buf_sleb(&f1->imms, 1);
        buf_sleb(&f1->imms, 2);

        buf_u8(&f0->ops, EIR2_OP_CALL_INTERNAL);
        buf_u8(&f0->ops, 0);
        buf_uleb(&f0->imms, 1);
        buf_slot(&f0->regs, 0);
        buf_slot(&f0->regs, 0); /* duplicate dst i0! */
        emit_ret_void(f0);

        Buf pay = mod_finish(&mb);
        expect_reject("duplicate call return destination", pay.data, pay.len, "duplicate call return destination");
        buf_free(&pay);
        mod_free(&mb);
    }
}

static void test_reject_malformed_slot_escapes(void) {
    /* 1. Non-canonical escape (0xFF 0x00) */
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 300, 0);
        buf_u8(&f->ops, EIR2_OP_MOV_IMM);
        buf_u8(&f->ops, (uint8_t)(EIR2_T_I32 | (EIR2_T_I32 << 4)));
        buf_u8(&f->regs, EIR2_SLOT_ESCAPE);
        buf_uleb(&f->regs, 0);
        buf_sleb(&f->imms, 1);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("non-canonical slot escape 0", pay.data, pay.len, "non-canonical slot escape");
        buf_free(&pay);
        mod_free(&mb);
    }

    /* 2. Non-canonical escape (0xFF + 254) */
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 300, 0);
        buf_u8(&f->ops, EIR2_OP_MOV_IMM);
        buf_u8(&f->ops, (uint8_t)(EIR2_T_I32 | (EIR2_T_I32 << 4)));
        buf_u8(&f->regs, EIR2_SLOT_ESCAPE);
        buf_uleb(&f->regs, 254);
        buf_sleb(&f->imms, 1);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("non-canonical slot escape 254", pay.data, pay.len, "non-canonical slot escape");
        buf_free(&pay);
        mod_free(&mb);
    }

    /* 3. Truncated 0xFF at end of regs stream */
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 300, 0);
        buf_u8(&f->ops, EIR2_OP_MOV_IMM);
        buf_u8(&f->ops, (uint8_t)(EIR2_T_I32 | (EIR2_T_I32 << 4)));
        buf_u8(&f->regs, EIR2_SLOT_ESCAPE);
        buf_sleb(&f->imms, 1);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("truncated slot escape", pay.data, pay.len, "read past end of function stream");
        buf_free(&pay);
        mod_free(&mb);
    }

    /* 4. Escaped slot >= fe.int_slots */
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 260, 0);
        emit_mov_imm(f, EIR2_T_I32, 300, 1);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("escaped slot >= int_slots", pay.data, pay.len, "INT slot 300 out of range");
        buf_free(&pay);
        mod_free(&mb);
    }

    /* 5. Escaped slot uleb128 overflow */
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 300, 0);
        buf_u8(&f->ops, EIR2_OP_MOV_IMM);
        buf_u8(&f->ops, (uint8_t)(EIR2_T_I32 | (EIR2_T_I32 << 4)));
        buf_u8(&f->regs, EIR2_SLOT_ESCAPE);
        for (int k = 0; k < 10; k++)
            buf_u8(&f->regs, 0x81u);
        buf_u8(&f->regs, 0x01u);
        buf_sleb(&f->imms, 1);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("escaped slot uleb128 overflow", pay.data, pay.len, "uleb128 overflow");
        buf_free(&pay);
        mod_free(&mb);
    }
}

static void test_reject_structural_and_bounds_violations(void) {
    /* 1. Header & payload-size checks */
    {
        uint8_t tiny[8] = { 'E', 'I', 'R', '0', EIR2_VERSION, 0, 0, 0 };
        expect_reject("truncated header", tiny, sizeof(tiny), "smaller than header");

        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 0, 0);
        emit_ret_void(f);
        Buf base = mod_finish(&mb);

        Buf mut = { 0 };
        buf_bytes(&mut, base.data, base.len);
        mut.data[0] = 'X';
        expect_reject("bad magic", mut.data, mut.len, "bad EIR magic");

        memcpy(mut.data, base.data, base.len);
        mut.data[4] = 5;
        expect_reject("legacy v5 version", mut.data, mut.len, "unsupported EIR v2 version");

        memcpy(mut.data, base.data, base.len);
        mut.data[5] = 0x04;
        expect_reject("unknown header flag", mut.data, mut.len, "unknown EIR v2 module flags");

        memcpy(mut.data, base.data, base.len);
        mut.data[6] = 0x01;
        expect_reject("non-zero header reserved", mut.data, mut.len, "non-zero reserved");

        expect_reject("truncated 1 byte", base.data, base.len - 1, "does not match header layout");

        buf_free(&mut);
        buf_free(&base);
        mod_free(&mb);
    }

    /* 2. Zero blocks, block-count mismatch, missing trailing terminator, trailing regs/imms residue */
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 0, 0, 0);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("zero bb_count", pay.data, pay.len, "bb_count 0 out of range");
        buf_free(&pay);
        mod_free(&mb);
    }
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 2, 1, 0);
        emit_mov_imm(f, EIR2_T_I32, 0, 1); /* ops_len >= 2, but only 1 terminator */
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("decoded block count != bb_count", pay.data, pay.len,
                      "decoded block count 1 != declared bb_count 2");
        buf_free(&pay);
        mod_free(&mb);
    }
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 1, 0);
        emit_mov_imm(f, EIR2_T_I32, 0, 1);
        Buf pay = mod_finish(&mb);
        expect_reject("missing trailing terminator", pay.data, pay.len, "does not end with a terminator");
        buf_free(&pay);
        mod_free(&mb);
    }
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 0, 0);
        emit_ret_void(f);
        buf_u8(&f->regs, 0); /* trailing unconsumed regs byte */
        Buf pay = mod_finish(&mb);
        expect_reject("trailing regs residue", pay.data, pay.len, "did not consume whole regs/imms");
        buf_free(&pay);
        mod_free(&mb);
    }
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 0, 0);
        emit_ret_void(f);
        buf_u8(&f->imms, 0); /* trailing unconsumed imms byte */
        Buf pay = mod_finish(&mb);
        expect_reject("trailing imms residue", pay.data, pay.len, "did not consume whole regs/imms");
        buf_free(&pay);
        mod_free(&mb);
    }

    /* 3. OOB branch & switch targets */
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 0, 0);
        emit_br(f, 1);
        Buf pay = mod_finish(&mb);
        expect_reject("OOB br target", pay.data, pay.len, "branch target 1 >= bb_count 1");
        buf_free(&pay);
        mod_free(&mb);
    }
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 1, 0);
        emit_mov_imm(f, EIR2_T_I32, 0, 0);
        buf_u8(&f->ops, EIR2_OP_SWITCH);
        buf_u8(&f->ops, EIR2_T_I32);
        buf_slot(&f->regs, 0);
        buf_uleb(&f->imms, 1);
        buf_uleb(&f->imms, 0);
        buf_sleb(&f->imms, 5);
        buf_uleb(&f->imms, 2);
        Buf pay = mod_finish(&mb);
        expect_reject("OOB switch case target", pay.data, pay.len, "branch target 2 >= bb_count 1");
        buf_free(&pay);
        mod_free(&mb);
    }

    /* 4. Bad constant-pool indices (f64, f32, v128) */
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 0, 1);
        emit_mov_imm(f, EIR2_T_F64, 0, 0);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("OOB f64 pool index", pay.data, pay.len, "f64 pool index 0 out of range");
        buf_free(&pay);
        mod_free(&mb);
    }
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 0, 1);
        emit_mov_imm(f, EIR2_T_F32, 0, 0);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("OOB f32 pool index", pay.data, pay.len, "f32 pool index 0 out of range");
        buf_free(&pay);
        mod_free(&mb);
    }
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 0, 1);
        emit_mov_imm(f, EIR2_T_V4F32, 0, 0);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("OOB v128 pool index", pay.data, pay.len, "v128 pool index 0 out of range");
        buf_free(&pay);
        mod_free(&mb);
    }

    /* 5. Excessive slot / param / return counts, slot < param counts, entry signature */
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, EIR2_MAX_SLOTS + 1, 0);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("int_slots > EIR2_MAX_SLOTS", pay.data, pay.len, "exceed max");
        buf_free(&pay);
        mod_free(&mb);
    }
    {
        ModBuild mb;
        mod_init(&mb);
        Eir2Type many[EIR2_MAX_PARAMS + 1];
        for (unsigned i = 0; i <= EIR2_MAX_PARAMS; i++)
            many[i] = EIR2_T_I32;
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        (void)mod_add_sig(&mb, many, EIR2_MAX_PARAMS + 1, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 0, 0);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("param_count > EIR2_MAX_PARAMS", pay.data, pay.len, "param_count 65 exceeds max");
        buf_free(&pay);
        mod_free(&mb);
    }
    {
        ModBuild mb;
        mod_init(&mb);
        Eir2Type many[EIR2_MAX_RETURNS + 1];
        for (unsigned i = 0; i <= EIR2_MAX_RETURNS; i++)
            many[i] = EIR2_T_I32;
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        (void)mod_add_sig(&mb, NULL, 0, many, EIR2_MAX_RETURNS + 1);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 0, 0);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("ret_count > EIR2_MAX_RETURNS", pay.data, pay.len, "ret_count 17 exceeds max");
        buf_free(&pay);
        mod_free(&mb);
    }
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        Eir2Type p1[] = { EIR2_T_I32, EIR2_T_F64 };
        uint32_t s1 = mod_add_sig(&mb, p1, 2, NULL, 0);
        FuncBuild* f0 = mod_add_func(&mb, s0, 1, 0, 0);
        emit_ret_void(f0);
        FuncBuild* f1 = mod_add_func(&mb, s1, 1, 0, 1); /* int_slots 0 < 1 INT param */
        emit_ret_void(f1);
        Buf pay = mod_finish(&mb);
        expect_reject("int_slots < n_int_p", pay.data, pay.len, "smaller than parameter counts");
        buf_free(&pay);
        mod_free(&mb);
    }
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        Eir2Type p1[] = { EIR2_T_I32, EIR2_T_F64 };
        uint32_t s1 = mod_add_sig(&mb, p1, 2, NULL, 0);
        FuncBuild* f0 = mod_add_func(&mb, s0, 1, 0, 0);
        emit_ret_void(f0);
        FuncBuild* f1 = mod_add_func(&mb, s1, 1, 1, 0); /* vec_slots 0 < 1 VEC param */
        emit_ret_void(f1);
        Buf pay = mod_finish(&mb);
        expect_reject("vec_slots < n_vec_p", pay.data, pay.len, "smaller than parameter counts");
        buf_free(&pay);
        mod_free(&mb);
    }
    {
        ModBuild mb;
        mod_init(&mb);
        Eir2Type p1[] = { EIR2_T_I32 };
        uint32_t s1 = mod_add_sig(&mb, p1, 1, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s1, 1, 1, 0);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("entry func with non-empty params", pay.data, pay.len,
                      "entry function must have signature () -> ()");
        buf_free(&pay);
        mod_free(&mb);
    }

    /* 6. (live_mask removed from wire format; liveness computed by JIT) */

    /* 7. OOB MEMSET length, OOB ALLOCA size, non-pow2 ALLOCA align */
    {
        /* Issue #130: any u32 start + len must stay strictly inside the 6 GiB top guard (len <= 2 GiB). */
        const struct {
            const char* name;
            int has_base;
            int64_t disp;
            uint64_t len;
            int expect_accept;
        } cases[] = {
            { "MEMSET len > 2 GiB (no base)", 0, 0, EIR2_MAX_MEMSET_LEN + 1, 0 },
            { "MEMSET high-disp 4 GiB with base", 1, 0xFFFFF000LL, (uint64_t)4 << 30, 0 },
            { "MEMSET len > 2 GiB (with base, disp=0)", 1, 0, EIR2_MAX_MEMSET_LEN + 1, 0 },
            { "MEMSET exact 2 GiB boundary with high disp", 1, 0xFFFFF000LL, EIR2_MAX_MEMSET_LEN, 1 },
        };
        for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
            ModBuild mb;
            mod_init(&mb);
            uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
            FuncBuild* f = mod_add_func(&mb, s0, 1, cases[ci].has_base ? 1 : 0, 0);
            if (cases[ci].has_base)
                emit_mov_imm(f, EIR2_T_PTR, 0, 0);
            buf_u8(&f->ops, EIR2_OP_MEMSET);
            buf_u8(&f->ops, cases[ci].has_base ? EIR2_MEM_HAS_BASE : 0);
            if (cases[ci].has_base)
                buf_slot(&f->regs, 0);
            buf_sleb(&f->imms, cases[ci].disp);
            buf_sleb(&f->imms, 0);
            buf_uleb(&f->imms, cases[ci].len);
            emit_ret_void(f);
            Buf pay = mod_finish(&mb);
            if (cases[ci].expect_accept)
                expect_ok(cases[ci].name, &pay, &mb, NULL);
            else
                expect_reject(cases[ci].name, pay.data, pay.len, "memset length");
            buf_free(&pay);
            mod_free(&mb);
        }
    }
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 1, 0);
        buf_u8(&f->ops, EIR2_OP_ALLOCA);
        buf_slot(&f->regs, 0);
        buf_uleb(&f->imms, EIR2_MAX_ALLOCA_SIZE + 1);
        buf_uleb(&f->imms, 16);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("ALLOCA size > 1 MiB", pay.data, pay.len, "alloca size");
        buf_free(&pay);
        mod_free(&mb);
    }
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 1, 0);
        buf_u8(&f->ops, EIR2_OP_ALLOCA);
        buf_slot(&f->regs, 0);
        buf_uleb(&f->imms, 16);
        buf_uleb(&f->imms, 3);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("ALLOCA non-pow2 alignment", pay.data, pay.len, "alloca alignment");
        buf_free(&pay);
        mod_free(&mb);
    }

    /* 8. MOV_IMM type mismatch (cross-class and same-class) */
    {
        ModBuild mb;
        mod_init(&mb);
        mod_add_f64(&mb, 1.0);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 1, 0);
        buf_u8(&f->ops, EIR2_OP_MOV_IMM);
        buf_u8(&f->ops, (uint8_t)(EIR2_T_I32 | (EIR2_T_F64 << 4)));
        buf_slot(&f->regs, 0);
        buf_uleb(&f->imms, 0);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("MOV_IMM cross-class mismatch", pay.data, pay.len,
                      "mov_imm result type and immediate type differ");
        buf_free(&pay);
        mod_free(&mb);
    }
    {
        ModBuild mb;
        mod_init(&mb);
        uint8_t z[16] = { 0 };
        mod_add_v128(&mb, z);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 0, 1);
        buf_u8(&f->ops, EIR2_OP_MOV_IMM);
        buf_u8(&f->ops, (uint8_t)(EIR2_T_F64 | (EIR2_T_V4F32 << 4)));
        buf_slot(&f->regs, 0);
        buf_uleb(&f->imms, 0);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("MOV_IMM same-class mismatch", pay.data, pay.len,
                      "mov_imm result type and immediate type differ");
        buf_free(&pay);
        mod_free(&mb);
    }

    /* 9. Invalid casts (narrowing SEXT, mismatched-width BITCAST, non-ptr PTRTOINT/INTTOPTR) */
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 2, 0);
        emit_mov_imm(f, EIR2_T_I32, 0, 1);
        buf_u8(&f->ops, EIR2_OP_SEXT);
        buf_u8(&f->ops, (uint8_t)(EIR2_T_I16 | (EIR2_T_I32 << 4)));
        buf_u8(&f->ops, 1);
        buf_slot(&f->regs, 1);
        buf_slot(&f->regs, 0);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("narrowing SEXT i32->i16", pay.data, pay.len, "invalid sext types");
        buf_free(&pay);
        mod_free(&mb);
    }
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 1, 1);
        emit_mov_imm(f, EIR2_T_I32, 0, 1);
        buf_u8(&f->ops, EIR2_OP_BITCAST);
        buf_u8(&f->ops, (uint8_t)(EIR2_T_F64 | (EIR2_T_I32 << 4)));
        buf_u8(&f->ops, 1);
        buf_slot(&f->regs, 0);
        buf_slot(&f->regs, 0);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("mismatched-width BITCAST i32->f64", pay.data, pay.len, "invalid bitcast types");
        buf_free(&pay);
        mod_free(&mb);
    }
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 2, 0);
        emit_mov_imm(f, EIR2_T_I32, 0, 1);
        buf_u8(&f->ops, EIR2_OP_PTRTOINT);
        buf_u8(&f->ops, (uint8_t)(EIR2_T_I64 | (EIR2_T_I32 << 4)));
        buf_u8(&f->ops, 1);
        buf_slot(&f->regs, 1);
        buf_slot(&f->regs, 0);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("non-ptr PTRTOINT", pay.data, pay.len, "invalid ptrtoint types");
        buf_free(&pay);
        mod_free(&mb);
    }
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 2, 0);
        emit_mov_imm(f, EIR2_T_I32, 0, 1);
        buf_u8(&f->ops, EIR2_OP_INTTOPTR);
        buf_u8(&f->ops, (uint8_t)(EIR2_T_I32 | (EIR2_T_I32 << 4)));
        buf_u8(&f->ops, 1);
        buf_slot(&f->regs, 1);
        buf_slot(&f->regs, 0);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("non-ptr INTTOPTR", pay.data, pay.len, "invalid inttoptr types");
        buf_free(&pay);
        mod_free(&mb);
    }

    /* 10. immmask & arity violations */
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f0 = mod_add_func(&mb, s0, 1, 0, 0);
        FuncBuild* f1 = mod_add_func(&mb, s0, 1, 0, 0);
        emit_ret_void(f1);
        buf_u8(&f0->ops, EIR2_OP_CALL_INTERNAL);
        buf_u8(&f0->ops, EIR2_CALL_HAS_IMM); /* 0 params! */
        buf_uleb(&f0->imms, 1);
        emit_ret_void(f0);
        Buf pay = mod_finish(&mb);
        expect_reject("CALL_HAS_IMM on 0-param call", pay.data, pay.len, "immmask flag set for zero-operand");
        buf_free(&pay);
        mod_free(&mb);
    }
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        Eir2Type p1[] = { EIR2_T_I32 };
        uint32_t s1 = mod_add_sig(&mb, p1, 1, NULL, 0);
        FuncBuild* f0 = mod_add_func(&mb, s0, 1, 0, 0);
        FuncBuild* f1 = mod_add_func(&mb, s1, 1, 1, 0);
        emit_ret_void(f1);
        buf_u8(&f0->ops, EIR2_OP_CALL_INTERNAL);
        buf_u8(&f0->ops, EIR2_CALL_HAS_IMM);
        buf_u8(&f0->ops, 0x03u); /* bit 1 unused for 1-param call! */
        buf_uleb(&f0->imms, 1);
        buf_sleb(&f0->imms, 5);
        emit_ret_void(f0);
        Buf pay = mod_finish(&mb);
        expect_reject("CALL immmask unused high bits", pay.data, pay.len, "unused high bits");
        buf_free(&pay);
        mod_free(&mb);
    }
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 2, 0);
        emit_mov_imm(f, EIR2_T_I32, 0, 1);
        buf_u8(&f->ops, EIR2_OP_ADD);
        buf_u8(&f->ops, (uint8_t)(EIR2_T_I32 | (EIR2_T_I32 << 4)));
        buf_u8(&f->ops, 1); /* ADD requires 2 operands! */
        buf_slot(&f->regs, 1);
        buf_slot(&f->regs, 0);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("FMT_VAL wrong arity (ADD with 1 op)", pay.data, pay.len, "add takes 2 operand(s), got 1");
        buf_free(&pay);
        mod_free(&mb);
    }
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 2, 0);
        emit_mov_imm(f, EIR2_T_I32, 0, 1);
        buf_u8(&f->ops, EIR2_OP_ADD);
        buf_u8(&f->ops, (uint8_t)(EIR2_T_I32 | (EIR2_T_I32 << 4)));
        buf_u8(&f->ops, 2u | EIR2_VAL_HAS_IMM);
        buf_u8(&f->ops, 0x04u); /* bit 2 out of range for 2 ops! */
        buf_slot(&f->regs, 1);
        buf_slot(&f->regs, 0);
        buf_slot(&f->regs, 0);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("FMT_VAL immmask beyond operand count", pay.data, pay.len,
                      "immmask has bits set beyond operand count");
        buf_free(&pay);
        mod_free(&mb);
    }

    /* 11. SIMD lane bounds & flags, duplicate PCOPY dst, unknown intrinsic, unknown opcode */
    {
        ModBuild mb;
        mod_init(&mb);
        mod_add_f32(&mb, 1.0f);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 0, 1);
        buf_u8(&f->ops, EIR2_OP_INSERTELT);
        buf_u8(&f->ops, (uint8_t)(EIR2_T_V4F32 | (EIR2_T_F32 << 4)));
        buf_u8(&f->ops, EIR2_INS_BASE_ZERO | EIR2_INS_BASE_POISON | EIR2_INS_ELT_IMM);
        buf_slot(&f->regs, 0);
        buf_uleb(&f->imms, 0);
        buf_uleb(&f->imms, 0);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("INSERTELT conflicting base flags", pay.data, pay.len, "mutually exclusive");
        buf_free(&pay);
        mod_free(&mb);
    }
    {
        ModBuild mb;
        mod_init(&mb);
        mod_add_f32(&mb, 1.0f);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 0, 1);
        buf_u8(&f->ops, EIR2_OP_INSERTELT);
        buf_u8(&f->ops, (uint8_t)(EIR2_T_V4F32 | (EIR2_T_F32 << 4)));
        buf_u8(&f->ops, EIR2_INS_BASE_ZERO | EIR2_INS_ELT_IMM);
        buf_slot(&f->regs, 0);
        buf_uleb(&f->imms, 4); /* lane 4 >= 4 */
        buf_uleb(&f->imms, 0);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("INSERTELT OOB lane", pay.data, pay.len, "insertelt lane index out of range");
        buf_free(&pay);
        mod_free(&mb);
    }
    {
        ModBuild mb;
        mod_init(&mb);
        uint8_t z[16] = { 0 };
        mod_add_v128(&mb, z);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 0, 2);
        emit_mov_imm(f, EIR2_T_V2F64, 0, 0);
        buf_u8(&f->ops, EIR2_OP_EXTRACTELT);
        buf_u8(&f->ops, (uint8_t)(EIR2_T_F64 | (EIR2_T_V2F64 << 4)));
        buf_slot(&f->regs, 1);
        buf_slot(&f->regs, 0);
        buf_uleb(&f->imms, 2); /* lane 2 >= 2 */
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("EXTRACTELT OOB lane", pay.data, pay.len, "extractelt lane index out of range");
        buf_free(&pay);
        mod_free(&mb);
    }
    {
        ModBuild mb;
        mod_init(&mb);
        uint8_t z[16] = { 0 };
        mod_add_v128(&mb, z);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 0, 1);
        buf_u8(&f->ops, EIR2_OP_SHUFFLE);
        buf_u8(&f->ops, (uint8_t)(EIR2_T_V4F32 | (EIR2_T_V4F32 << 4)));
        buf_u8(&f->ops, EIR2_SHUF_SRC0_IMM | EIR2_SHUF_SRC1_IMM);
        buf_slot(&f->regs, 0);
        buf_uleb(&f->imms, 0);
        buf_uleb(&f->imms, 4);
        for (int k = 0; k < 4; k++)
            buf_uleb(&f->imms, (uint64_t)k);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("SHUFFLE SRC1_IMM without HAS_SRC1", pay.data, pay.len, "SRC1_IMM set without HAS_SRC1");
        buf_free(&pay);
        mod_free(&mb);
    }
    {
        ModBuild mb;
        mod_init(&mb);
        uint8_t z[16] = { 0 };
        mod_add_v128(&mb, z);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 0, 1);
        buf_u8(&f->ops, EIR2_OP_SHUFFLE);
        buf_u8(&f->ops, (uint8_t)(EIR2_T_V4F32 | (EIR2_T_V4F32 << 4)));
        buf_u8(&f->ops, EIR2_SHUF_SRC0_IMM);
        buf_slot(&f->regs, 0);
        buf_uleb(&f->imms, 0);
        buf_uleb(&f->imms, 4);
        buf_uleb(&f->imms, 0);
        buf_uleb(&f->imms, 1);
        buf_uleb(&f->imms, 4); /* OOB for single-source v4f32 (max_sel=4) */
        buf_uleb(&f->imms, 3);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("SHUFFLE OOB lane selector", pay.data, pay.len, "shuffle lane selector out of range");
        buf_free(&pay);
        mod_free(&mb);
    }
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 1, 0);
        buf_u8(&f->ops, EIR2_OP_PCOPY);
        buf_uleb(&f->imms, 2);
        buf_u8(&f->ops, (uint8_t)(EIR2_T_I32 | EIR2_PCOPY_IS_IMM));
        buf_slot(&f->regs, 0);
        buf_sleb(&f->imms, 1);
        buf_u8(&f->ops, (uint8_t)(EIR2_T_I32 | EIR2_PCOPY_IS_IMM));
        buf_slot(&f->regs, 0);
        buf_sleb(&f->imms, 2);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("PCOPY duplicate destination slot", pay.data, pay.len, "duplicate destination INT slot 0");
        buf_free(&pay);
        mod_free(&mb);
    }
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 1, 0);
        buf_u8(&f->ops, EIR2_OP_CALL_RUNTIME);
        buf_u8(&f->ops, 0);
        buf_uleb(&f->imms, 999);
        emit_ret_void(f);
        Buf pay = mod_finish(&mb);
        expect_reject("CALL_RUNTIME unknown intrinsic id", pay.data, pay.len, "unknown runtime intrinsic id");
        buf_free(&pay);
        mod_free(&mb);
    }
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s0 = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f = mod_add_func(&mb, s0, 1, 0, 0);
        buf_u8(&f->ops, 0xEEu);
        Buf pay = mod_finish(&mb);
        expect_reject("unknown opcode 0xEE", pay.data, pay.len, "unknown EIR v2 opcode");
        buf_free(&pay);
        mod_free(&mb);
    }
}

int main(void) {
    test_valid_minimal_and_container();
    test_valid_high_slots_pcopy_and_frame_preservation();
    test_valid_calls_tail_icall_simd_and_intrinsics();
    test_valid_diamond_and_loop_cfg();
    test_valid_all_formats_and_cross_class_bitcast();
    test_reject_def_before_use_leaks();
    test_reject_icall_and_tail_call_violations();
    test_reject_malformed_slot_escapes();
    test_reject_structural_and_bounds_violations();
    run_eir2_decode_ext_tests();

    if (g_decode_failures) {
        fprintf(stderr, "test_eir2_decode: %d failure(s)\n", g_decode_failures);
        return 1;
    }
    printf("test_eir2_decode: all checks passed\n");
    return 0;
}
