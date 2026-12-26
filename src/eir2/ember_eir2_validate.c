// ember_eir2_validate.c — authoritative EIR v2 load-time validator & parser.
//
// Pure C, zero C++/LLVM dependencies. Enforces the ADR 0006 + ADR 0008
// hostile-input bar unconditionally inside eir2_module_parse() before any
// execution engine (interpreter or JIT) can see an EIR v2 module.
// /

#include "ember_eir2_validate_internal.h"
#include "ember_eir2_wire.h"

#include "ember_format.h"

#include <stdlib.h>
#include <string.h>

#include <zstd.h>

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int compute_layout(const Eir2SectionHeader* h, size_t pay_size, Eir2Layout* L) {
    uint64_t off = sizeof(Eir2SectionHeader);
    L->v128_off = (size_t)off;
    off += (uint64_t)h->v128_count * 16u;
    L->f64_off = (size_t)off;
    off += (uint64_t)h->f64_count * 8u;
    L->f32_off = (size_t)off;
    off += (uint64_t)h->f32_count * 4u;
    L->sig_tab_off = (size_t)off;
    off += (uint64_t)h->sig_count * sizeof(Eir2SigEntry);
    L->sig_types_off = (size_t)off;
    off += (uint64_t)h->sig_types_size;
    L->icall_tab_off = (size_t)off;
    off += (uint64_t)h->icall_table_count * sizeof(Eir2IcallTableEntry);
    L->icall_ent_off = (size_t)off;
    off += (uint64_t)h->icall_entry_count * sizeof(uint32_t);
    L->ftab_off = (size_t)off;
    off += (uint64_t)h->func_count * sizeof(Eir2FuncEntry);
    L->ops_off = (size_t)off;
    off += (uint64_t)h->ops_size;
    L->regs_off = (size_t)off;
    off += (uint64_t)h->regs_size;
    L->imms_off = (size_t)off;
    off += (uint64_t)h->imms_size;
    return off == (uint64_t)pay_size ? 0 : -1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int check_ember_header_fields(const Ember_FileHeader* hdr, char* err, size_t errlen) {
    if (hdr->magic != EMBER_MAGIC) {
        return eir2_val_fail(err, errlen, "not an Ember file (bad magic)");
    }
    if (hdr->version > EMBER_VERSION) {
        return eir2_val_fail(err, errlen, "Ember file version is newer than this reader");
    }
    if (hdr->version >= EMBER_VERSION_ENGINE_ID_RESERVED && hdr->engine_id != 0) {
        return eir2_val_fail(err, errlen, "reserved engine_id must be 0");
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int parse_ember_file_header(const uint8_t* file, size_t n, Ember_FileHeader* hdr, char* err, size_t errlen) {
    if (!file || n < sizeof(Ember_FileHeader)) {
        return eir2_val_fail(err, errlen, "file too small for Ember header");
    }
    memcpy(hdr, file, sizeof(*hdr));
    if (check_ember_header_fields(hdr, err, errlen) != 0) {
        return -1;
    }
    if ((uint64_t)n < (uint64_t)sizeof(Ember_FileHeader) + (uint64_t)hdr->section_count * sizeof(Ember_SectionEntry)) {
        return eir2_val_fail(err, errlen, "truncated section table");
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint8_t* alloc_section_buf(size_t size, char* err, size_t errlen) {
    uint8_t* buf = (uint8_t*)malloc(size ? size : 1u);
    if (!buf) {
        eir2_val_fail(err, errlen, "out of memory decoding EIR section");
    }
    return buf;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint8_t* decode_raw_eir_section(const uint8_t* src, const Ember_SectionEntry* e, size_t* out_size, char* err,
                                       size_t errlen) {
    uint8_t* buf;
    if ((uint64_t)e->size > EIR2_MAX_PAYLOAD_SIZE) {
        eir2_val_fail(err, errlen, "EIR section exceeds maximum payload size");
        return NULL;
    }
    buf = alloc_section_buf(e->size, err, errlen);
    if (!buf) {
        return NULL;
    }
    if (e->size) {
        memcpy(buf, src, e->size);
    }
    *out_size = e->size;
    return buf;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int check_zstd_limits(const Ember_SectionEntry* e, char* err, size_t errlen) {
    if ((uint64_t)e->uncompressed_size > EIR2_MAX_PAYLOAD_SIZE) {
        return eir2_val_fail(err, errlen, "EIR section uncompressed size exceeds maximum payload size");
    }
    if ((uint64_t)e->uncompressed_size > (uint64_t)1024 * (uint64_t)e->size) {
        return eir2_val_fail(err, errlen, "EIR section decompression ratio exceeds limit");
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint8_t* decode_zstd_eir_section(const uint8_t* src, const Ember_SectionEntry* e, size_t* out_size, char* err,
                                        size_t errlen) {
    uint8_t* buf;
    size_t got;
    if (check_zstd_limits(e, err, errlen) != 0) {
        return NULL;
    }
    buf = alloc_section_buf(e->uncompressed_size, err, errlen);
    if (!buf) {
        return NULL;
    }
    got = ZSTD_decompress(buf, e->uncompressed_size, src, e->size);
    if (ZSTD_isError(got) || got != e->uncompressed_size) {
        free(buf);
        eir2_val_fail(err, errlen, "EIR zstd decompression failed");
        return NULL;
    }
    *out_size = e->uncompressed_size;
    return buf;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int master_ring_in_program_mem(const Ember_EirHeader* eh) {
    uint64_t ring_bytes = (uint64_t)eh->master_ring_frames * 2u;
    return eh->output_va != 0 && ring_bytes <= EMBER_PROG_TOP
           && (uint64_t)eh->output_va <= (uint64_t)EMBER_PROG_TOP - ring_bytes;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_master_ring(const Ember_EirHeader* eh, char* err, size_t errlen) {
    if (eh->master_ring_frames == 0) {
        return 0;
    }
    if (!ember_is_valid_ring_frames(eh->master_ring_frames)) {
        return eir2_val_fail(err, errlen, "EIR master_ring_frames is not a valid power-of-two capacity");
    }
    if (!master_ring_in_program_mem(eh)) {
        return eir2_val_fail(err, errlen, "EIR master ring window exceeds program memory");
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int is_valid_scope_ring_params(const Ember_EirHeader* eh) {
    if (!ember_is_valid_ring_frames(eh->scope_ring_frames)) {
        return 0;
    }
    if (eh->scope_channel_count == 0 || eh->scope_channel_count > 256u) {
        return 0;
    }
    return eh->scope_channel_width == 1u || eh->scope_channel_width == 2u;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int is_valid_scope_ring_window(const Ember_EirHeader* eh) {
    uint64_t need_stride = (uint64_t)eh->scope_ring_frames * eh->scope_channel_width * 2u;
    uint64_t total_bytes = (uint64_t)eh->scope_channel_count * eh->scope_channel_stride;
    if ((uint64_t)eh->scope_channel_stride < need_stride || eh->scope_base_va == 0) {
        return 0;
    }
    return total_bytes <= EMBER_PROG_TOP && (uint64_t)eh->scope_base_va <= (uint64_t)EMBER_PROG_TOP - total_bytes;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_scope_ring(const Ember_EirHeader* eh, char* err, size_t errlen) {
    if (eh->scope_ring_frames == 0) {
        return 0;
    }
    if (!is_valid_scope_ring_params(eh)) {
        return eir2_val_fail(err, errlen, "EIR scope_ring_frames geometry invalid");
    }
    if (!is_valid_scope_ring_window(eh)) {
        return eir2_val_fail(err, errlen, "EIR scope ring window invalid or exceeds program memory");
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_eir_header_buf(const uint8_t* buf, size_t size, Ember_EirHeader* eh, char* err, size_t errlen) {
    if (size < sizeof(*eh)) {
        return eir2_val_fail(err, errlen, "EIR section too small for Ember_EirHeader");
    }
    memcpy(eh, buf, sizeof(*eh));
    if (eh->header_size < sizeof(*eh) || eh->header_size > size) {
        return eir2_val_fail(err, errlen, "EIR header_size out of range");
    }
    if (validate_master_ring(eh, err, errlen) != 0) {
        return -1;
    }
    return validate_scope_ring(eh, err, errlen);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint8_t* unwrap_eir_section_buf(uint8_t* buf, size_t size, size_t* payload_size, char* err, size_t errlen) {
    Ember_EirHeader eh = { 0 };
    if (validate_eir_header_buf(buf, size, &eh, err, errlen) != 0) {
        free(buf);
        return NULL;
    }
    size -= eh.header_size;
    if (size) {
        memmove(buf, buf + eh.header_size, size);
    }
    if (payload_size) {
        *payload_size = size;
    }
    return buf;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int find_eir_section_entry(const uint8_t* file, uint16_t section_count, Ember_SectionEntry* out) {
    size_t table_off = sizeof(Ember_FileHeader);
    uint16_t i;
    for (i = 0; i < section_count; i++) {
        memcpy(out, file + table_off + (size_t)i * sizeof(*out), sizeof(*out));
        if (out->type == EMBER_SECT_EIR) {
            return 0;
        }
    }
    return -1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint8_t* extract_eir_section(const uint8_t* file, size_t n, const Ember_SectionEntry* e, size_t* payload_size,
                                    char* err, size_t errlen) {
    const uint8_t* src;
    uint8_t* buf;
    size_t size = 0;

    if ((uint64_t)e->offset + (uint64_t)e->size > (uint64_t)n) {
        eir2_val_fail(err, errlen, "EIR section extends past EOF");
        return NULL;
    }
    src = file + e->offset;
    if (e->compression == EMBER_COMP_NONE) {
        buf = decode_raw_eir_section(src, e, &size, err, errlen);
    } else if (e->compression == EMBER_COMP_ZSTD) {
        buf = decode_zstd_eir_section(src, e, &size, err, errlen);
    } else {
        eir2_val_fail(err, errlen, "EIR section uses unknown compression algorithm");
        return NULL;
    }
    return buf ? unwrap_eir_section_buf(buf, size, payload_size, err, errlen) : NULL;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

uint8_t* eir2_extract_payload(const uint8_t* file, size_t n, size_t* payload_size, uint32_t* eir_on_disk, char* err,
                              size_t errlen) {
    Ember_FileHeader hdr;
    Ember_SectionEntry e;

    if (eir_on_disk) {
        *eir_on_disk = 0;
    }
    if (payload_size) {
        *payload_size = 0;
    }
    if (parse_ember_file_header(file, n, &hdr, err, errlen) != 0) {
        return NULL;
    }
    if (find_eir_section_entry(file, hdr.section_count, &e) != 0) {
        eir2_val_fail(err, errlen, "no EIR section in file");
        return NULL;
    }
    if (eir_on_disk) {
        *eir_on_disk = e.size;
    }
    return extract_eir_section(file, n, &e, payload_size, err, errlen);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int has_valid_eir2_magic(const Eir2SectionHeader* h) {
    return h->magic[0] == EIR2_MAGIC0 && h->magic[1] == EIR2_MAGIC1 && h->magic[2] == EIR2_MAGIC2
           && h->magic[3] == EIR2_MAGIC3;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_icall_counts(const Eir2SectionHeader* h, char* err, size_t errlen) {
    if (h->icall_table_count > EIR2_MAX_ICALL_TABLES) {
        return eir2_val_failf(err, errlen, "icall_table_count %u exceeds max %u", h->icall_table_count,
                              EIR2_MAX_ICALL_TABLES);
    }
    if (h->icall_entry_count > EIR2_MAX_ICALL_ENTRIES) {
        return eir2_val_failf(err, errlen, "icall_entry_count %u exceeds max %u", h->icall_entry_count,
                              EIR2_MAX_ICALL_ENTRIES);
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_func_and_sig_counts(const Eir2SectionHeader* h, char* err, size_t errlen) {
    if (h->func_count == 0 || h->func_count > EIR2_MAX_FUNCS) {
        return eir2_val_failf(err, errlen, "func_count %u out of range (1..%u)", h->func_count, EIR2_MAX_FUNCS);
    }
    if (h->sig_count == 0 || h->sig_count > EIR2_MAX_SIGS) {
        return eir2_val_failf(err, errlen, "sig_count %u out of range (1..%u)", h->sig_count, EIR2_MAX_SIGS);
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_header_counts(const Eir2SectionHeader* h, char* err, size_t errlen) {
    if (validate_func_and_sig_counts(h, err, errlen) != 0) {
        return -1;
    }
    if (validate_icall_counts(h, err, errlen) != 0) {
        return -1;
    }
    if (h->entry_func >= h->func_count) {
        return eir2_val_fail(err, errlen, "entry_func index out of range");
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int check_payload_size(const uint8_t* pay, size_t pay_size, char* err, size_t errlen) {
    if (!pay || pay_size < sizeof(Eir2SectionHeader)) {
        return eir2_val_fail(err, errlen, "EIR v2 payload smaller than header");
    }
    if ((uint64_t)pay_size > EIR2_MAX_PAYLOAD_SIZE) {
        return eir2_val_fail(err, errlen, "EIR v2 payload exceeds maximum size");
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_header_identity(const Eir2SectionHeader* h, char* err, size_t errlen) {
    if (!has_valid_eir2_magic(h)) {
        return eir2_val_fail(err, errlen, "bad EIR magic");
    }
    if (h->version != EIR2_VERSION) {
        return eir2_val_failf(err, errlen, "unsupported EIR v2 version %u (expected %u)", h->version, EIR2_VERSION);
    }
    if ((h->flags & (uint8_t)~EIR2_FLAGS_KNOWN) != 0) {
        return eir2_val_failf(err, errlen, "unknown EIR v2 module flags 0x%02x", h->flags);
    }
    if (h->reserved != 0) {
        return eir2_val_fail(err, errlen, "non-zero reserved field in EIR v2 header");
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_header(const uint8_t* pay, size_t pay_size, Eir2SectionHeader* h, Eir2Layout* L, char* err,
                           size_t errlen) {
    if (check_payload_size(pay, pay_size, err, errlen) != 0) {
        return -1;
    }
    memcpy(h, pay, sizeof(*h));
    if (validate_header_identity(h, err, errlen) != 0 || validate_header_counts(h, err, errlen) != 0) {
        return -1;
    }
    if (compute_layout(h, pay_size, L) != 0) {
        return eir2_val_fail(err, errlen, "EIR v2 payload size does not match header layout");
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int check_sig_counts(const Eir2ValModCtx* ctx, uint32_t si, const Eir2SigEntry* se, uint32_t* out_total) {
    uint32_t total;
    if (se->param_count > EIR2_MAX_PARAMS) {
        return eir2_val_failf(ctx->err, ctx->errlen, "sig %u param_count %u exceeds max %u", si, se->param_count,
                              EIR2_MAX_PARAMS);
    }
    if (se->ret_count > EIR2_MAX_RETURNS) {
        return eir2_val_failf(ctx->err, ctx->errlen, "sig %u ret_count %u exceeds max %u", si, se->ret_count,
                              EIR2_MAX_RETURNS);
    }
    total = (uint32_t)se->param_count + (uint32_t)se->ret_count;
    if ((uint64_t)se->types_off + (uint64_t)total > (uint64_t)ctx->h->sig_types_size) {
        return eir2_val_failf(ctx->err, ctx->errlen, "sig %u types slice out of bounds", si);
    }
    *out_total = total;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_sig_type_slice(const Eir2ValModCtx* ctx, uint32_t si, const Eir2SigEntry* se, uint32_t total) {
    const uint8_t* sig_types = ctx->pay + ctx->L->sig_types_off;
    uint32_t k;
    for (k = 0; k < total; k++) {
        Eir2Type t = (Eir2Type)sig_types[se->types_off + k];
        if (!eir2_type_is_valid_value(t)) {
            return eir2_val_failf(ctx->err, ctx->errlen, "sig %u contains invalid value type %u", si, (unsigned)t);
        }
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_one_sig(const Eir2ValModCtx* ctx, uint32_t si) {
    const uint8_t* sig_table = ctx->pay + ctx->L->sig_tab_off;
    const uint8_t* sig_types = ctx->pay + ctx->L->sig_types_off;
    Eir2SigEntry se;
    uint32_t total = 0;

    eir2_val_load_sig(sig_table, si, &se);
    if (check_sig_counts(ctx, si, &se, &total) != 0) {
        return -1;
    }
    if (validate_sig_type_slice(ctx, si, &se, total) != 0) {
        return -1;
    }
    if (ctx->dis && ctx->dis->sig) {
        ctx->dis->sig(ctx->dis->ud, si, &se, sig_types + se.types_off);
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_sigs(const Eir2ValModCtx* ctx) {
    uint32_t si;
    for (si = 0; si < ctx->h->sig_count; si++) {
        if (validate_one_sig(ctx, si) != 0) {
            return -1;
        }
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int func_streams_in_bounds(const Eir2SectionHeader* h, const Eir2FuncEntry* fe) {
    return (uint64_t)fe->ops_off + (uint64_t)fe->ops_len <= (uint64_t)h->ops_size
           && (uint64_t)fe->regs_off + (uint64_t)fe->regs_len <= (uint64_t)h->regs_size
           && (uint64_t)fe->imms_off + (uint64_t)fe->imms_len <= (uint64_t)h->imms_size;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int check_entry_func_sig(const Eir2ValModCtx* ctx, uint32_t fi, const Eir2SigEntry* se) {
    if (fi == ctx->h->entry_func && (se->param_count != 0 || se->ret_count != 0)) {
        return eir2_val_fail(ctx->err, ctx->errlen, "entry function must have signature () -> ()");
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_func_slots_and_entry(const Eir2ValModCtx* ctx, uint32_t fi, const Eir2FuncEntry* fe) {
    const uint8_t* sig_table = ctx->pay + ctx->L->sig_tab_off;
    const uint8_t* sig_types = ctx->pay + ctx->L->sig_types_off;
    Eir2SigEntry se;
    unsigned n_int_p;
    unsigned n_vec_p;

    if (fe->int_slots > EIR2_MAX_SLOTS || fe->vec_slots > EIR2_MAX_SLOTS) {
        return eir2_val_failf(ctx->err, ctx->errlen, "func %u slot counts (%u/%u) exceed max %u", fi, fe->int_slots,
                              fe->vec_slots, EIR2_MAX_SLOTS);
    }
    eir2_val_load_sig(sig_table, fe->sig_idx, &se);
    eir2_val_count_sig_params(&se, sig_types, &n_int_p, &n_vec_p);
    if (fe->int_slots < n_int_p || fe->vec_slots < n_vec_p) {
        return eir2_val_failf(ctx->err, ctx->errlen,
                              "func %u slot counts (%u/%u) smaller than parameter counts (%u/%u)", fi, fe->int_slots,
                              fe->vec_slots, n_int_p, n_vec_p);
    }
    return check_entry_func_sig(ctx, fi, &se);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_func_bb_bounds(const Eir2ValModCtx* ctx, uint32_t fi, const Eir2FuncEntry* fe) {
    if (fe->bb_count == 0 || fe->bb_count > EIR2_MAX_BBS) {
        return eir2_val_failf(ctx->err, ctx->errlen, "func %u bb_count %u out of range (1..%u)", fi, fe->bb_count,
                              EIR2_MAX_BBS);
    }
    if (fe->bb_count > fe->ops_len) {
        return eir2_val_failf(ctx->err, ctx->errlen, "func %u bb_count %u exceeds ops_len %u", fi, fe->bb_count,
                              fe->ops_len);
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_one_func_header(const Eir2ValModCtx* ctx, uint32_t fi) {
    const Eir2SectionHeader* h = ctx->h;
    Eir2FuncEntry fe;

    memcpy(&fe, ctx->pay + ctx->L->ftab_off + (size_t)fi * sizeof(fe), sizeof(fe));
    if (fe.sig_idx >= h->sig_count) {
        return eir2_val_failf(ctx->err, ctx->errlen, "func %u sig_idx %u out of range", fi, fe.sig_idx);
    }
    if (fe.ops_len == 0) {
        return eir2_val_failf(ctx->err, ctx->errlen, "func %u body is empty", fi);
    }
    if (!func_streams_in_bounds(h, &fe)) {
        return eir2_val_failf(ctx->err, ctx->errlen, "func %u stream slice out of bounds", fi);
    }
    if (validate_func_bb_bounds(ctx, fi, &fe) != 0) {
        return -1;
    }
    return validate_func_slots_and_entry(ctx, fi, &fe);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_func_headers(const Eir2ValModCtx* ctx) {
    uint32_t fi;
    for (fi = 0; fi < ctx->h->func_count; fi++) {
        if (validate_one_func_header(ctx, fi) != 0) {
            return -1;
        }
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_icall_entry(const Eir2ValModCtx* ctx, uint32_t ti, const Eir2IcallTableEntry* te, uint32_t e) {
    const uint8_t* sig_table = ctx->pay + ctx->L->sig_tab_off;
    const uint8_t* sig_types = ctx->pay + ctx->L->sig_types_off;
    const uint8_t* icall_entries = ctx->pay + ctx->L->icall_ent_off;
    const uint8_t* ftab = ctx->pay + ctx->L->ftab_off;
    uint32_t target_fi;
    Eir2FuncEntry tfe;

    memcpy(&target_fi, icall_entries + ((size_t)te->entries_off + e) * sizeof(uint32_t), sizeof(uint32_t));
    if (target_fi >= ctx->h->func_count) {
        return eir2_val_failf(ctx->err, ctx->errlen, "icall table %u entry %u target func %u out of range", ti, e,
                              target_fi);
    }
    memcpy(&tfe, ftab + (size_t)target_fi * sizeof(tfe), sizeof(tfe));
    if (!eir2_val_sig_equal(sig_table, sig_types, tfe.sig_idx, te->sig_idx)) {
        return eir2_val_failf(ctx->err, ctx->errlen, "icall table %u entry %u (func %u) signature mismatch", ti, e,
                              target_fi);
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int check_icall_table_bounds(const Eir2ValModCtx* ctx, uint32_t ti, const Eir2IcallTableEntry* te) {
    if (te->sig_idx >= ctx->h->sig_count) {
        return eir2_val_failf(ctx->err, ctx->errlen, "icall table %u sig_idx %u out of range", ti, te->sig_idx);
    }
    if (te->entry_count == 0) {
        return eir2_val_failf(ctx->err, ctx->errlen, "icall table %u has zero entries", ti);
    }
    if ((uint64_t)te->entries_off + (uint64_t)te->entry_count > (uint64_t)ctx->h->icall_entry_count) {
        return eir2_val_failf(ctx->err, ctx->errlen, "icall table %u entries slice out of bounds", ti);
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_one_icall_table(const Eir2ValModCtx* ctx, uint32_t ti) {
    const uint8_t* icall_entries = ctx->pay + ctx->L->icall_ent_off;
    Eir2IcallTableEntry te;
    uint32_t e;

    memcpy(&te, ctx->pay + ctx->L->icall_tab_off + (size_t)ti * sizeof(te), sizeof(te));
    if (check_icall_table_bounds(ctx, ti, &te) != 0) {
        return -1;
    }
    for (e = 0; e < te.entry_count; e++) {
        if (validate_icall_entry(ctx, ti, &te, e) != 0) {
            return -1;
        }
    }
    if (ctx->dis && ctx->dis->icall_table) {
        ctx->dis->icall_table(ctx->dis->ud, ti, &te, icall_entries + (size_t)te.entries_off * sizeof(uint32_t));
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_icall_tables(const Eir2ValModCtx* ctx) {
    uint32_t ti;
    for (ti = 0; ti < ctx->h->icall_table_count; ti++) {
        if (validate_one_icall_table(ctx, ti) != 0) {
            return -1;
        }
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void init_v2_module_state(V2State* v, const Eir2ValModCtx* ctx) {
    memset(v, 0, sizeof(*v));
    v->sig_table = ctx->pay + ctx->L->sig_tab_off;
    v->sig_types = ctx->pay + ctx->L->sig_types_off;
    v->sig_count = ctx->h->sig_count;
    v->icall_tables = ctx->pay + ctx->L->icall_tab_off;
    v->icall_table_count = ctx->h->icall_table_count;
    v->ftab = ctx->pay + ctx->L->ftab_off;
    v->func_count = ctx->h->func_count;
    v->v128_count = ctx->h->v128_count;
    v->f64_count = ctx->h->f64_count;
    v->f32_count = ctx->h->f32_count;
    v->dis = ctx->dis;
    v->err = ctx->err;
    v->errlen = ctx->errlen;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void reset_v2_func_state(V2State* v, uint32_t fi, const Eir2FuncEntry* fe, const Eir2SigEntry* se) {
    v->fi = fi;
    v->cur_sig_idx = fe->sig_idx;
    v->cur_sig = *se;
    v->bb_count = fe->bb_count;
    v->int_slots = fe->int_slots;
    v->vec_slots = fe->vec_slots;
    v->iw = ((unsigned)fe->int_slots + 63u) / 64u;
    v->vw = ((unsigned)fe->vec_slots + 63u) / 64u;
    v->tw = v->iw + v->vw;
    v->cur_bb = 0;
    v->last_was_term = 0;
    v->instr_count = 0;
    v->edge_len = 0;
    v->failed = 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int check_func_decode_complete(const V2State* v, const Eir2Streams* st, const Eir2FuncEntry* fe) {
    if (v->failed) {
        return -1;
    }
    if (!cur2_at_end(&st->cr) || !cur2_at_end(&st->ci)) {
        return eir2_val_failf(v->err, v->errlen, "func %u decode did not consume whole regs/imms stream", v->fi);
    }
    if (!v->last_was_term) {
        return eir2_val_failf(v->err, v->errlen, "func %u body does not end with a terminator", v->fi);
    }
    if (v->cur_bb != fe->bb_count) {
        return eir2_val_failf(v->err, v->errlen, "func %u decoded block count %u != declared bb_count %u", v->fi,
                              v->cur_bb, fe->bb_count);
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_disasm_func_header(const Eir2ValModCtx* ctx, uint32_t fi, const Eir2FuncEntry* fe,
                                    const Eir2SigEntry* se) {
    const uint8_t* sig_types = ctx->pay + ctx->L->sig_types_off;
    if (!ctx->dis) {
        return;
    }
    if (ctx->dis->func) {
        ctx->dis->func(ctx->dis->ud, fi, fe, se, sig_types + se->types_off);
    }
    if (ctx->dis->block) {
        ctx->dis->block(ctx->dis->ud, 0);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void init_func_streams(Eir2Streams* st, const Eir2ValModCtx* ctx, const Eir2FuncEntry* fe) {
    cur2_init(&st->co, ctx->pay + ctx->L->ops_off, fe->ops_off, fe->ops_len);
    cur2_init(&st->cr, ctx->pay + ctx->L->regs_off, fe->regs_off, fe->regs_len);
    cur2_init(&st->ci, ctx->pay + ctx->L->imms_off, fe->imms_off, fe->imms_len);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_func_body(V2State* v, const Eir2ValModCtx* ctx, uint32_t fi, uint64_t* out_instrs,
                              uint64_t* out_blocks) {
    Eir2FuncEntry fe;
    Eir2SigEntry se;
    Eir2Streams st;
    unsigned n_int_p;
    unsigned n_vec_p;

    memcpy(&fe, ctx->pay + ctx->L->ftab_off + (size_t)fi * sizeof(fe), sizeof(fe));
    eir2_val_load_sig(ctx->pay + ctx->L->sig_tab_off, fe.sig_idx, &se);
    eir2_val_count_sig_params(&se, ctx->pay + ctx->L->sig_types_off, &n_int_p, &n_vec_p);
    emit_disasm_func_header(ctx, fi, &fe, &se);

    reset_v2_func_state(v, fi, &fe, &se);
    if (eir2_val_ensure_cfg_buffers(v) != 0) {
        return -1;
    }

    init_func_streams(&st, ctx, &fe);
    while (!cur2_at_end(&st.co) && !v->failed) {
        eir2_val_decode_instr(v, &st);
    }
    if (check_func_decode_complete(v, &st, &fe) == 0 && eir2_val_verify_cfg(v, n_int_p, n_vec_p) == 0) {
        *out_instrs += v->instr_count;
        *out_blocks += fe.bb_count;
        return 0;
    }
    return -1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_all_func_bodies(const Eir2ValModCtx* ctx, uint64_t* total_instrs, uint64_t* total_blocks) {
    V2State v;
    init_v2_module_state(&v, ctx);
    int rc = 0;
    for (uint32_t fi = 0; fi < ctx->h->func_count; fi++) {
        if (validate_func_body(&v, ctx, fi, total_instrs, total_blocks) != 0) {
            rc = -1;
            break;
        }
    }
    eir2_val_free_cfg(&v);
    return rc;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void fill_validate_summary(Eir2ValidateSummary* out, const Eir2SectionHeader* h, uint64_t total_instrs,
                                  uint64_t total_blocks) {
    if (!out) {
        return;
    }
    out->instr_count = total_instrs;
    out->block_count = total_blocks;
    out->func_count = h->func_count;
    out->sig_count = h->sig_count;
    out->icall_table_count = h->icall_table_count;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_module_tables(const Eir2ValModCtx* ctx) {
    if (validate_sigs(ctx) != 0) {
        return -1;
    }
    if (validate_func_headers(ctx) != 0) {
        return -1;
    }
    return validate_icall_tables(ctx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir2_validate_payload(const uint8_t* pay, size_t pay_size, const Eir2DisasmSink* dis, char* err, size_t errlen,
                          Eir2ValidateSummary* out) {
    Eir2SectionHeader h;
    Eir2Layout L;
    Eir2ValModCtx ctx;
    uint64_t total_instrs = 0;
    uint64_t total_blocks = 0;

    if (out) {
        memset(out, 0, sizeof(*out));
    }
    if (eir2_wire_is_packed(pay, pay_size)) {
        uint8_t* unpacked = NULL;
        size_t unpacked_size = 0;
        Eir2WireOut wout = { &unpacked, &unpacked_size };
        int rc;
        if (eir2_wire_unpack(pay, pay_size, &wout, err, errlen) != 0) {
            return -1;
        }
        rc = eir2_validate_payload(unpacked, unpacked_size, dis, err, errlen, out);
        free(unpacked);
        return rc;
    }
    if (validate_header(pay, pay_size, &h, &L, err, errlen) != 0) {
        return -1;
    }
    if (dis && dis->header) {
        dis->header(dis->ud, &h);
    }
    ctx = (Eir2ValModCtx) { &h, &L, pay, dis, err, errlen };
    if (validate_module_tables(&ctx) != 0) {
        return -1;
    }
    if (validate_all_func_bodies(&ctx, &total_instrs, &total_blocks) != 0) {
        return -1;
    }
    fill_validate_summary(out, &h, total_instrs, total_blocks);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir2_validate_file(const uint8_t* file, size_t n, const Eir2DisasmSink* dis, char* err, size_t errlen,
                       Eir2ValidateSummary* out) {
    uint32_t eir_on_disk = 0;
    size_t pay_size = 0;
    uint8_t* payload = eir2_extract_payload(file, n, &pay_size, &eir_on_disk, err, errlen);
    int rc;
    if (!payload) {
        return -1;
    }
    rc = eir2_validate_payload(payload, pay_size, dis, err, errlen, out);
    free(payload);
    if (rc != 0) {
        return rc;
    }
    if (out) {
        out->eir_on_disk = eir_on_disk;
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int copy_optional_array(void** out_ptr, const uint8_t* src, size_t nbytes, const char* what, char* err,
                               size_t errlen) {
    void* dst;
    if (nbytes == 0) {
        return 0;
    }
    dst = malloc(nbytes);
    if (!dst) {
        return eir2_val_failf(err, errlen, "out of memory allocating %s", what);
    }
    memcpy(dst, src, nbytes);
    *out_ptr = dst;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void populate_module_views(Eir2Module* m, const uint8_t* pay, size_t pay_size, const Eir2SectionHeader* h,
                                  const Eir2Layout* L) {
    m->pay = pay;
    m->pay_size = pay_size;
    m->flags = h->flags;
    m->entry_func = h->entry_func;
    m->func_count = h->func_count;
    m->sig_count = h->sig_count;
    m->icall_table_count = h->icall_table_count;
    m->icall_entry_count = h->icall_entry_count;
    m->v128_count = h->v128_count;
    m->f64_count = h->f64_count;
    m->f32_count = h->f32_count;
    m->v128_pool = pay + L->v128_off;
    m->sig_table = pay + L->sig_tab_off;
    m->sig_types = pay + L->sig_types_off;
    m->sig_types_size = h->sig_types_size;
    m->icall_tables = pay + L->icall_tab_off;
    m->ftab = pay + L->ftab_off;
    m->ops = pay + L->ops_off;
    m->regs = pay + L->regs_off;
    m->imms = pay + L->imms_off;
    m->ops_size = h->ops_size;
    m->regs_size = h->regs_size;
    m->imms_size = h->imms_size;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int copy_module_owned_arrays(Eir2Module* m, const uint8_t* pay, const Eir2SectionHeader* h, const Eir2Layout* L,
                                    char* err, size_t errlen) {
    if (copy_optional_array((void**)&m->f64_pool, pay + L->f64_off, (size_t)h->f64_count * sizeof(double), "f64 pool",
                            err, errlen)
        != 0) {
        return -1;
    }
    if (copy_optional_array((void**)&m->f32_pool, pay + L->f32_off, (size_t)h->f32_count * sizeof(float), "f32 pool",
                            err, errlen)
        != 0) {
        return -1;
    }
    return copy_optional_array((void**)&m->icall_entries, pay + L->icall_ent_off,
                               (size_t)h->icall_entry_count * sizeof(uint32_t), "icall entries", err, errlen);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir2_module_parse(const uint8_t* pay, size_t pay_size, Eir2Module* m, char* err, size_t errlen) {
    Eir2SectionHeader h;
    Eir2Layout L;
    const uint8_t* canon_pay = pay;
    size_t canon_size = pay_size;

    if (!m) {
        return eir2_val_fail(err, errlen, "NULL Eir2Module output pointer");
    }
    memset(m, 0, sizeof(*m));

    if (eir2_wire_is_packed(pay, pay_size)) {
        Eir2WireOut wout = { &m->owned_pay, &canon_size };
        if (eir2_wire_unpack(pay, pay_size, &wout, err, errlen) != 0) {
            return -1;
        }
        canon_pay = m->owned_pay;
    }

    /* Single authoritative load-time gate (ADR 0006 + ADR 0008). */
    if (eir2_validate_payload(canon_pay, canon_size, NULL, err, errlen, NULL) != 0) {
        eir2_module_free(m);
        return -1;
    }

    memcpy(&h, canon_pay, sizeof(h));
    if (compute_layout(&h, canon_size, &L) != 0) {
        eir2_module_free(m);
        return eir2_val_fail(err, errlen, "EIR v2 layout mismatch");
    }
    populate_module_views(m, canon_pay, canon_size, &h, &L);

    if (copy_module_owned_arrays(m, canon_pay, &h, &L, err, errlen) != 0) {
        eir2_module_free(m);
        return -1;
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir2_module_free(Eir2Module* m) {
    if (!m) {
        return;
    }
    free(m->owned_pay);
    free(m->f64_pool);
    free(m->f32_pool);
    free(m->icall_entries);
    memset(m, 0, sizeof(*m));
}
