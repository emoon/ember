#include "ember_reader.h"
#include "ember_platform.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zstd.h>

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

// Largest decompressed:on-disk ratio a section may claim (see sect_materialize).
// 4096 accommodates zero-pruned 64k-intro PE32 PDAT sections with multi-MB
// interior zeroed graphics gaps while still rejecting decompression bombs
// (which are also bounded by EMBER_MAX_SECTION_UNCOMP / EMBER_MAX_TOTAL_UNCOMP).
#define EMBER_MAX_DECOMP_RATIO 4096

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static const Ember_SectionEntry* sect_entry(const u8* data, u32 type) {
    const Ember_FileHeader* hdr = (const Ember_FileHeader*)data;
    const Ember_SectionEntry* sects = (const Ember_SectionEntry*)(data + sizeof(Ember_FileHeader));
    for (i32 i = 0; i < hdr->section_count; i++) {
        if (sects[i].type == type)
            return &sects[i];
    }
    return NULL;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

// In-place pointer to a section's on-disk payload (no decompression). Only use
// for sections the writer never compresses (INFO/META); a compressed or
// too-small section is treated as corrupt (NULL). Payload bounds against the
// file were already validated by ember_load's section-table pass.
static const void* sect_find(const u8* data, u32 type, u32 min_size) {
    const Ember_SectionEntry* e = sect_entry(data, type);
    if (!e)
        return NULL;
    if (e->compression != EMBER_COMP_NONE || e->size < min_size) {
        ember_logf(EMBER_LOG_ERROR, "Ember: section 0x%x malformed (compression %u, size %u, need %u)", type, e->compression,
                e->size, min_size);
        return NULL;
    }
    return &data[e->offset];
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static u8* alloc_nonzero(u64 size) {
    return (u8*)malloc(size ? size : 1u);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int sect_budget_allows(u64 bytes, const u64* total_uncomp, u32 type) {
    if (bytes > EMBER_MAX_SECTION_UNCOMP_BYTES) {
        ember_logf(EMBER_LOG_ERROR, "Ember: section 0x%x exceeds per-section cap (%llu > %u bytes)", type,
                (unsigned long long)bytes, EMBER_MAX_SECTION_UNCOMP_BYTES);
        return 0;
    }
    if (bytes > EMBER_MAX_TOTAL_UNCOMP_BYTES - *total_uncomp) {
        ember_logf(EMBER_LOG_ERROR, "Ember: section 0x%x exceeds cumulative cap (%llu + %llu > %u bytes)", type,
                (unsigned long long)*total_uncomp, (unsigned long long)bytes, EMBER_MAX_TOTAL_UNCOMP_BYTES);
        return 0;
    }
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static u8* sect_copy_uncompressed(const u8* payload, u32 size, u32 type, u32* out_size, u64* total_uncomp) {
    if (!sect_budget_allows(size, total_uncomp, type))
        return NULL;
    u8* buf = alloc_nonzero(size);
    if (!buf)
        return NULL;
    memcpy(buf, payload, size);
    *total_uncomp += size;
    *out_size = size;
    return buf;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int zstd_next_frame_size(const u8* buf, size_t rem, u64 cap, size_t* out_comp, u64* out_raw) {
    size_t fcomp = ZSTD_findFrameCompressedSize(buf, rem);
    unsigned long long fraw = ZSTD_getFrameContentSize(buf, rem);
    if (ZSTD_isError(fcomp) || fcomp == 0 || fcomp > rem)
        return 0;
    if (fraw == ZSTD_CONTENTSIZE_ERROR || fraw == ZSTD_CONTENTSIZE_UNKNOWN || fraw > cap)
        return 0;
    *out_comp = fcomp;
    *out_raw = (u64)fraw;
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int sect_zstd_frames_match(const Ember_SectionEntry* e, const u8* payload) {
    static const unsigned k_max_zstd_frames = 16u;
    size_t off = 0;
    u64 total = 0;
    for (unsigned frames = 0; off < e->size; frames++) {
        size_t fcomp = 0;
        u64 fraw = 0;
        if (frames >= k_max_zstd_frames
            || !zstd_next_frame_size(payload + off, e->size - off, (u64)e->uncompressed_size - total, &fcomp, &fraw))
            return 0;
        total += fraw;
        off += fcomp;
    }
    return total == (u64)e->uncompressed_size;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int sect_zstd_header_valid(const Ember_SectionEntry* e, const u8* payload, u32 type, const u64* total_uncomp) {
    // uncompressed_size is attacker-controlled and drives the malloc below,
    // so a few-KB file could otherwise demand gigabytes. Cap both ratio and
    // absolute per-section/cumulative byte budgets before touching malloc, and
    // cross-check ZSTD_getFrameContentSize() across all concatenated frames.
    if (e->uncompressed_size > EMBER_MAX_DECOMP_RATIO * (u64)e->size) {
        ember_logf(EMBER_LOG_ERROR, "Ember: section 0x%x decompression bomb (%u bytes from %u on disk)", type,
                e->uncompressed_size, e->size);
        return 0;
    }
    if (!sect_budget_allows(e->uncompressed_size, total_uncomp, type))
        return 0;
    if (!sect_zstd_frames_match(e, payload)) {
        ember_logf(EMBER_LOG_ERROR, "Ember: zstd frame size mismatch for section 0x%x (declared %u)", type, e->uncompressed_size);
        return 0;
    }
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static u8* sect_decompress_zstd(const Ember_SectionEntry* e, const u8* payload, u32 type, u32* out_size,
                                u64* total_uncomp) {
    if (!sect_zstd_header_valid(e, payload, type, total_uncomp))
        return NULL;
    u8* buf = alloc_nonzero(e->uncompressed_size);
    if (!buf)
        return NULL;
    size_t got = ZSTD_decompress(buf, e->uncompressed_size, payload, e->size);
    if (ZSTD_isError(got) || got != e->uncompressed_size) {
        ember_logf(EMBER_LOG_ERROR, "Ember: zstd decompress failed for section 0x%x", type);
        free(buf);
        return NULL;
    }
    *total_uncomp += e->uncompressed_size;
    *out_size = e->uncompressed_size;
    return buf;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

// Materialize a section's logical bytes into a freshly malloc'd buffer the
// caller owns, decompressing per the entry's compression field. Returns NULL if
// the section is absent, allocation fails, or decompression fails; sets
// *out_size on success. Payload bounds against the file were already validated
// by ember_load's section-table pass.
static u8* sect_materialize(const u8* data, u32 type, u32* out_size, u64* total_uncomp) {
    const Ember_SectionEntry* e = sect_entry(data, type);
    if (!e)
        return NULL;
    const u8* payload = data + e->offset;

    if (e->compression == EMBER_COMP_NONE)
        return sect_copy_uncompressed(payload, e->size, type, out_size, total_uncomp);
    if (e->compression == EMBER_COMP_ZSTD)
        return sect_decompress_zstd(e, payload, type, out_size, total_uncomp);
    ember_logf(EMBER_LOG_ERROR, "Ember: unknown compression %u for section 0x%x", e->compression, type);
    return NULL;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static u64 meta_frame_bytes(const Ember_Meta* m) {
    u64 ch = m->num_channels ? m->num_channels : 1u;
    u64 ss = m->output_sample_size ? m->output_sample_size : 1u;
    return ch * ss;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

// Are the META output dimensions ones a player could act on? A file that lies
// here hands every consumer a bogus buffer size — play_eir sizes its output as
// total_samples * num_channels, which wraps silently into an undersized calloc.
//
// META is an *optional* section: the reader's contract is that a malformed one
// is ignored (song->meta stays zeroed), not that it fails the load — same as a
// too-short META section, which tests/test_ember_reader_bounds.c pins. Bad
// dimensions take that same path, so a song stays readable-but-unrunnable
// (ADR 0006 §7) rather than being rejected wholesale.
//
// Zero means "not applicable" throughout Ember_Meta, so only nonzero garbage is
// rejected here.
static int meta_dims_sane(const Ember_Meta* m) {
    if (m->sample_rate > 768000 || m->num_channels > 8)
        return 0;
    if (m->output_sample_size != 0 && m->output_sample_size != 2 && m->output_sample_size != 4)
        return 0;
    return (u64)m->total_samples * meta_frame_bytes(m) <= 0xffffffffu;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static i32 read_file_size(FILE* f, const char* path, long* out_size) {
    if (fseek(f, 0, SEEK_END) != 0) {
        ember_logf(EMBER_LOG_ERROR, "Cannot seek in %s", path);
        return -1;
    }
    long fsize = ftell(f);
    if (fsize < 0 || (u64)fsize > 0x7fffffff) {
        ember_logf(EMBER_LOG_ERROR, "Bad file size for %s", path);
        return -1;
    }
    fseek(f, 0, SEEK_SET);
    *out_size = fsize;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static i32 read_file_bytes(Ember_Song* song, const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        ember_logf(EMBER_LOG_ERROR, "Cannot open %s", path);
        return -1;
    }
    long fsize = 0;
    if (read_file_size(f, path, &fsize) != 0) {
        fclose(f);
        return -1;
    }
    song->file_size = (i32)fsize;
    song->file_data = alloc_nonzero((u64)fsize);
    if (!song->file_data) {
        ember_logf(EMBER_LOG_ERROR, "Out of memory loading %s (%ld bytes)", path, fsize);
        fclose(f);
        return -1;
    }
    int ok = (fread(song->file_data, 1, (u64)fsize, f) == (u64)fsize);
    fclose(f);
    if (!ok) {
        ember_logf(EMBER_LOG_ERROR, "Short read on %s", path);
        return -1;
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static i32 validate_section_extents(const u8* d, i32 file_size, i32 section_count) {
    const Ember_SectionEntry* sects = (const Ember_SectionEntry*)(d + sizeof(Ember_FileHeader));
    for (i32 i = 0; i < section_count; i++) {
        if ((u64)sects[i].offset + sects[i].size > (u64)file_size) {
            ember_logf(EMBER_LOG_ERROR, "Ember: section 0x%x out of bounds (offset %u + size %u > file %d)", sects[i].type,
                    sects[i].offset, sects[i].size, file_size);
            return -1;
        }
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static i32 validate_file_version(const Ember_FileHeader* hdr) {
    // Forward-compatible in one direction only (ADR 0006 §7): older files load
    // (unknown section types are skipped by sect_entry, as they always were), a
    // newer file is rejected rather than half-understood.
    if (hdr->version > EMBER_VERSION) {
        ember_logf(EMBER_LOG_ERROR, "Ember: file version %u is newer than this reader (%u)", hdr->version, EMBER_VERSION);
        return -1;
    }
    if (hdr->version >= EMBER_VERSION_ENGINE_ID_RESERVED && hdr->engine_id != 0) {
        ember_logf(EMBER_LOG_ERROR, "Ember: reserved engine_id is %u, must be 0 at version %u", hdr->engine_id, hdr->version);
        return -1;
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

// Validate the header and section table before dereferencing anything. Every
// section's payload extent is checked against the file here, once — the
// sect_find/sect_materialize helpers rely on it.
static i32 validate_header_and_sections(const u8* d, i32 file_size) {
    if ((u64)file_size < sizeof(Ember_FileHeader)) {
        ember_logf(EMBER_LOG_ERROR, "Not an Ember file (too small: %d bytes)", file_size);
        return -1;
    }
    const Ember_FileHeader* hdr = (const Ember_FileHeader*)d;
    if (hdr->magic != EMBER_MAGIC) {
        ember_logf(EMBER_LOG_ERROR, "Not an Ember file (bad magic)");
        return -1;
    }
    if (validate_file_version(hdr) != 0)
        return -1;
    if (sizeof(Ember_FileHeader) + (u64)hdr->section_count * sizeof(Ember_SectionEntry) > (u64)file_size) {
        ember_logf(EMBER_LOG_ERROR, "Ember: section table truncated (%u entries, file %d bytes)", hdr->section_count, file_size);
        return -1;
    }
    return validate_section_extents(d, file_size, hdr->section_count);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

// INFO (optional). The on-disk fields are fixed-size and need not be
// NUL-terminated, so a fully-populated title[64] would leave song->title
// unterminated for the first thing that printed it.
static void load_info_section(Ember_Song* song, const u8* d) {
    const Ember_Info* info = (const Ember_Info*)sect_find(d, EMBER_SECT_INFO, sizeof(Ember_Info));
    if (!info)
        return;
    memcpy(song->title, info->title, sizeof(song->title));
    memcpy(song->author, info->author, sizeof(song->author));
    memcpy(song->comment, info->comment, sizeof(song->comment));
    song->title[sizeof(song->title) - 1] = 0;
    song->author[sizeof(song->author) - 1] = 0;
    song->comment[sizeof(song->comment) - 1] = 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

// META (optional) — copy via memcpy since section offset need not be aligned.
static void load_meta_section(Ember_Song* song, const u8* d) {
    const void* meta_raw = sect_find(d, EMBER_SECT_META, sizeof(Ember_Meta));
    if (!meta_raw)
        return;
    Ember_Meta meta_val;
    memcpy(&meta_val, meta_raw, sizeof(Ember_Meta));
    if (meta_dims_sane(&meta_val)) {
        song->meta = meta_val;
        return;
    }
    ember_logf(EMBER_LOG_ERROR, "Ember: META dimensions implausible (%u Hz, %u samples, %u ch, %u bytes/sample), ignoring",
            meta_val.sample_rate, meta_val.total_samples, meta_val.num_channels, meta_val.output_sample_size);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

// PDAT — player data blob (allocate writable copy — programs may use data region as scratch).
// Absence is allowed (minimal synthetic files), but a present PDAT that fails
// decompression, trips a bomb cap, or is truncated must fail ember_load().
static i32 load_pdat_section(Ember_Song* song, const u8* d, u64* total_uncomp) {
    if (!sect_entry(d, EMBER_SECT_PDAT))
        return 0;
    u32 pdat_size = 0;
    u8* pdat = sect_materialize(d, EMBER_SECT_PDAT, &pdat_size, total_uncomp);
    if (!pdat || pdat_size < sizeof(Ember_PdatHeader)) {
        ember_logf(EMBER_LOG_ERROR, "Ember: PDAT section corrupt or truncated (size %u)", pdat_size);
        free(pdat);
        return -1;
    }
    Ember_PdatHeader ph;
    memcpy(&ph, pdat, sizeof(ph));
    if (ph.data_size > pdat_size - sizeof(Ember_PdatHeader)) {
        ember_logf(EMBER_LOG_ERROR, "Ember: PDAT data_size %u exceeds section payload %u", ph.data_size,
                (u32)(pdat_size - sizeof(Ember_PdatHeader)));
        free(pdat);
        return -1;
    }
    song->pdat_section = pdat;
    song->player_data = pdat + sizeof(Ember_PdatHeader);
    song->player_data_size = ph.data_size;
    song->player_data_base_va = ph.data_base_va;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int prog_mem_fits(u32 va, u64 bytes) {
    return va != 0 && bytes <= EMBER_PROG_TOP && (u64)va <= (u64)EMBER_PROG_TOP - bytes;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_eir_gmdls(const Ember_EirHeader* eh, u32* out_va, u32* out_size) {
    if (eh->header_size < EMBER_EIR_HEADER_SIZE_V4)
        return 1;
    if (eh->gmdls_va == 0 || eh->gmdls_size == 0)
        return 1;
    if (eh->gmdls_size > EMBER_GMDLS_MAX_SIZE || !prog_mem_fits(eh->gmdls_va, eh->gmdls_size)) {
        ember_logf(EMBER_LOG_ERROR, "Ember: EIR gm.dls window [0x%x + %u) out of bounds, marking unrunnable", eh->gmdls_va,
                eh->gmdls_size);
        return 0;
    }
    *out_va = eh->gmdls_va;
    *out_size = eh->gmdls_size;
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static u64 eir_master_frame_bytes(const Ember_Meta* m) {
    if (m->num_channels && m->output_sample_size)
        return (u64)m->num_channels * m->output_sample_size;
    return 8u;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_eir_master_ring(const Ember_Song* song, const Ember_EirHeader* eh) {
    u32 master_ring = eh->master_ring_frames;
    if (master_ring == 0)
        return 1;
    if (!ember_is_valid_ring_frames(master_ring)) {
        ember_logf(EMBER_LOG_ERROR, "Ember: invalid EIR master_ring_frames %u, marking unrunnable", master_ring);
        return 0;
    }
    u64 ring_bytes = (u64)master_ring * eir_master_frame_bytes(&song->meta);
    if (!prog_mem_fits(eh->output_va, ring_bytes)) {
        ember_logf(EMBER_LOG_ERROR, "Ember: EIR master ring [0x%x + %llu) exceeds program memory, marking unrunnable",
                eh->output_va, (unsigned long long)ring_bytes);
        return 0;
    }
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_eir_scope_ring(const Ember_EirHeader* eh) {
    u32 scope_ring = eh->scope_ring_frames;
    if (scope_ring == 0)
        return 1;
    if (!ember_is_valid_ring_frames(scope_ring) || eh->scope_channel_count == 0) {
        ember_logf(EMBER_LOG_ERROR, "Ember: invalid EIR scope_ring_frames %u (ch=%u width=%u), marking unrunnable", scope_ring,
                eh->scope_channel_count, eh->scope_channel_width);
        return 0;
    }
    u64 need_stride = (u64)scope_ring * eh->scope_channel_width * sizeof(int16_t);
    if ((u64)eh->scope_channel_stride < need_stride) {
        ember_logf(EMBER_LOG_ERROR, "Ember: EIR scope_channel_stride 0x%x < ring need %llu, marking unrunnable",
                eh->scope_channel_stride, (unsigned long long)need_stride);
        return 0;
    }
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_eir_v5_rings(const Ember_Song* song, const Ember_EirHeader* eh, u32* out_master, u32* out_scope) {
    if (eh->header_size < EMBER_EIR_HEADER_SIZE_V5)
        return 1;
    if ((eh->master_ring_frames != 0 || eh->scope_ring_frames != 0) && (eh->flags & EMBER_EIR_FLAG_HOST_COMMIT) == 0) {
        ember_logf(EMBER_LOG_ERROR, "Ember: EIR ring buffer requires EMBER_EIR_FLAG_HOST_COMMIT, marking unrunnable");
        return 0;
    }
    if (!validate_eir_master_ring(song, eh) || !validate_eir_scope_ring(eh))
        return 0;
    *out_master = eh->master_ring_frames;
    *out_scope = eh->scope_ring_frames;
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void apply_eir_section(Ember_Song* song, u8* esec, u32 eir_secsz, u32 gmdls_va, u32 gmdls_size) {
    const Ember_EirHeader* eh = (const Ember_EirHeader*)esec;
    song->eir_section = esec;
    song->eir_data = esec + eh->header_size;
    song->eir_size = eir_secsz - eh->header_size;
    song->eir_flat_base_va = eh->flat_base_va;
    song->eir_flat_region_size = eh->flat_region_size;
    song->eir_output_va = eh->output_va;
    song->eir_initial_esp = eh->initial_esp;
    song->eir_cursor_va = (eh->header_size >= EMBER_EIR_HEADER_SIZE_V2) ? eh->cursor_va : eh->initial_esp + 4;
    song->eir_flags = (eh->header_size >= EMBER_EIR_HEADER_SIZE_V3) ? eh->flags : 0;
    song->eir_gmdls_va = gmdls_va;
    song->eir_gmdls_size = gmdls_size;
    song->eir_scope_channel_count = eh->scope_channel_count;
    song->eir_scope_channel_width = eh->scope_channel_width;
    song->eir_scope_base_va = eh->scope_base_va;
    song->eir_scope_channel_stride = eh->scope_channel_stride;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int eir_has_master_ring(const Ember_EirHeader* eh) {
    return eh->header_size >= EMBER_EIR_HEADER_SIZE_V5 && eh->master_ring_frames != 0;
}

static int eir_has_scope_ring(const Ember_EirHeader* eh) {
    return eh->header_size >= EMBER_EIR_HEADER_SIZE_V5 && eh->scope_ring_frames != 0;
}

static int eir_wire_version_ok(u8 ver) {
    return ver == EMBER_EIR_WIRE_VERSION_V6 || ver == EMBER_EIR_WIRE_VERSION_V7;
}

static int eir_scope_width_ok(u32 w) {
    return w == 1 || w == 2;
}

static int eir_header_size_known(u32 hs) {
    static const u32 k_hist[]
        = { EMBER_EIR_HEADER_SIZE_V1, EMBER_EIR_HEADER_SIZE_V2, EMBER_EIR_HEADER_SIZE_V3, EMBER_EIR_HEADER_SIZE_V4 };
    if (hs >= EMBER_EIR_HEADER_SIZE_V5)
        return 1;
    for (size_t i = 0; i < sizeof(k_hist) / sizeof(k_hist[0]); i++) {
        if (hs == k_hist[i])
            return 1;
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int eir_header_size_valid(const Ember_EirHeader* eh, u32 eir_secsz) {
    if (eir_secsz < EMBER_EIR_HEADER_SIZE_V1 || eh->header_size > eir_secsz) {
        ember_logf(EMBER_LOG_ERROR, "Ember: EIR section too small/inconsistent (size %u), marking unrunnable", eir_secsz);
        return 0;
    }
    if (!eir_header_size_known(eh->header_size)) {
        ember_logf(EMBER_LOG_ERROR, "Ember: invalid/truncated EIR header size %u, marking unrunnable", eh->header_size);
        return 0;
    }
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int eir_wire_prefix_valid(const u8* pay, u32 pay_size) {
    static const u8 k_eir_magic[4]
        = { EMBER_EIR_WIRE_MAGIC0, EMBER_EIR_WIRE_MAGIC1, EMBER_EIR_WIRE_MAGIC2, EMBER_EIR_WIRE_MAGIC3 };
    if (pay_size < EMBER_EIR_WIRE_PREFIX_SIZE) {
        ember_logf(EMBER_LOG_ERROR, "Ember: EIR payload too small (%u bytes), marking unrunnable", pay_size);
        return 0;
    }
    if (memcmp(pay, k_eir_magic, sizeof(k_eir_magic)) != 0) {
        ember_logf(EMBER_LOG_ERROR, "Ember: EIR payload bad magic, marking unrunnable");
        return 0;
    }
    if (!eir_wire_version_ok(pay[4])) {
        ember_logf(EMBER_LOG_ERROR, "Ember: unsupported EIR wire version %u (supported: %u, %u), marking unrunnable", pay[4],
                EMBER_EIR_WIRE_VERSION_V6, EMBER_EIR_WIRE_VERSION_V7);
        return 0;
    }
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_eir_linear_output(const Ember_Song* song, const Ember_EirHeader* eh) {
    if (eir_has_master_ring(eh) || eh->output_va == 0 || song->meta.total_samples == 0)
        return 1;
    u64 out_bytes = (u64)song->meta.total_samples * eir_master_frame_bytes(&song->meta);
    if (!prog_mem_fits(eh->output_va, out_bytes)) {
        ember_logf(EMBER_LOG_ERROR, "Ember: EIR output window [0x%x + %llu) exceeds program memory, marking unrunnable",
                eh->output_va, (unsigned long long)out_bytes);
        return 0;
    }
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_eir_linear_scope(const Ember_Song* song, const Ember_EirHeader* eh) {
    if (eir_has_scope_ring(eh) || eh->scope_channel_count == 0 || song->meta.total_samples == 0)
        return 1;
    u64 need_stride = (u64)song->meta.total_samples * eh->scope_channel_width * sizeof(int16_t);
    if ((u64)eh->scope_channel_stride < need_stride) {
        ember_logf(EMBER_LOG_ERROR, "Ember: EIR scope_channel_stride 0x%x < linear need %llu, marking unrunnable",
                eh->scope_channel_stride, (unsigned long long)need_stride);
        return 0;
    }
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_eir_scope_layout(const Ember_EirHeader* eh) {
    if (eh->scope_channel_count == 0)
        return 1;
    u64 sc_bytes = (u64)eh->scope_channel_count * eh->scope_channel_stride;
    if (eh->scope_channel_count > 256 || !eir_scope_width_ok(eh->scope_channel_width)
        || !prog_mem_fits(eh->scope_base_va, sc_bytes)) {
        ember_logf(EMBER_LOG_ERROR, "Ember: EIR scope layout invalid (ch=%u width=%u base=0x%x stride=0x%x)",
                eh->scope_channel_count, eh->scope_channel_width, eh->scope_base_va, eh->scope_channel_stride);
        return 0;
    }
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_eir_layout(const Ember_Song* song, const Ember_EirHeader* eh) {
    if (eh->flat_region_size != 0 && !prog_mem_fits(eh->flat_base_va, eh->flat_region_size)) {
        ember_logf(EMBER_LOG_ERROR, "Ember: EIR flat memory [0x%x + %u) out of bounds, marking unrunnable", eh->flat_base_va,
                eh->flat_region_size);
        return 0;
    }
    if (eh->output_va >= EMBER_PROG_TOP) {
        ember_logf(EMBER_LOG_ERROR, "Ember: EIR output_va 0x%x exceeds program memory, marking unrunnable", eh->output_va);
        return 0;
    }
    if (!validate_eir_scope_layout(eh))
        return 0;
    if (!validate_eir_linear_output(song, eh))
        return 0;
    return validate_eir_linear_scope(song, eh);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_eir_payload_and_layout(const Ember_Song* song, const u8* esec, u32 eir_secsz) {
    const Ember_EirHeader* eh = (const Ember_EirHeader*)esec;
    if (!eir_header_size_valid(eh, eir_secsz))
        return 0;
    if (!eir_wire_prefix_valid(esec + eh->header_size, eir_secsz - eh->header_size))
        return 0;
    return validate_eir_layout(song, eh);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

// EIR — custom register-IR code payload (ADR 0005), the sole code section.
// Decompressed into an owned buffer, since the payload must outlive the file
// buffer and is parsed in place. Layout is Ember_EirHeader followed by the
// serializer wire format; header_size locates the payload, so a header that
// grows later stays readable. Returns 1 when a runnable EIR payload loaded, or
// 0 when absent/unsupported/invalid (so ember_load returns EMBER_LOAD_UNRUNNABLE).
static int load_eir_section(Ember_Song* song, const u8* d, u64* total_uncomp) {
    u32 eir_secsz = 0;
    u8* esec = sect_materialize(d, EMBER_SECT_EIR, &eir_secsz, total_uncomp);
    if (!esec)
        return 0;

    const Ember_EirHeader* eh = (const Ember_EirHeader*)esec;
    u32 gmdls_va = 0, gmdls_size = 0;
    u32 master_ring = 0, scope_ring = 0;
    if (!validate_eir_payload_and_layout(song, esec, eir_secsz) || !validate_eir_gmdls(eh, &gmdls_va, &gmdls_size)
        || !validate_eir_v5_rings(song, eh, &master_ring, &scope_ring)) {
        free(esec);
        return 0;
    }

    apply_eir_section(song, esec, eir_secsz, gmdls_va, gmdls_size);
    song->eir_master_ring_frames = master_ring;
    song->eir_scope_ring_frames = scope_ring;
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int trak_order_list_valid(const u8* ol, u64 ol_bytes, u32 pattern_count) {
    if (ol_bytes == 0)
        return 1;
    if (pattern_count == 0)
        return 0;
    for (u64 i = 0; i < ol_bytes; i++) {
        if (ol[i] >= pattern_count)
            return 0;
    }
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void apply_trak_section(Ember_Song* song, u8* tsec, const Ember_TrakHeader* th, u64 ol_bytes) {
    const u8* ol = tsec + sizeof(Ember_TrakHeader);
    song->trak_section = tsec;
    song->tracker.track_count = th->track_count;
    song->tracker.order_len = th->order_len;
    song->tracker.pattern_size = th->pattern_size;
    song->tracker.pattern_count = th->pattern_count;
    song->tracker.samples_per_tick = th->samples_per_tick;
    song->tracker.sample_rate = th->sample_rate;
    song->tracker.order_list = ol;
    song->tracker.rows = (const Ember_TrakRow*)(ol + ol_bytes);
    song->has_tracker = 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

// TRAK — decoded tracker model (optional). Validated against the section's own
// header so a truncated/garbage section is rejected rather than yielding
// out-of-bounds pointers. On any failure the song simply has no tracker.
static void load_trak_section(Ember_Song* song, const u8* d, u64* total_uncomp) {
    u32 trak_size = 0;
    u8* tsec = sect_materialize(d, EMBER_SECT_TRAK, &trak_size, total_uncomp);
    if (!tsec || trak_size < sizeof(Ember_TrakHeader)) {
        free(tsec);
        return;
    }
    const Ember_TrakHeader* th = (const Ember_TrakHeader*)tsec;
    // Overflow-safe budget subtraction (ADR 0006): products are u32*u32 so they
    // never overflow u64; dividing remaining budget avoids row-scaling wrap.
    u64 avail = (u64)trak_size - sizeof(Ember_TrakHeader);
    u64 ol_bytes = (u64)th->track_count * th->order_len;
    u64 row_count = (u64)th->pattern_count * th->pattern_size;
    int fits = ol_bytes <= avail && row_count <= (avail - ol_bytes) / sizeof(Ember_TrakRow);
    const u8* ol = tsec + sizeof(Ember_TrakHeader);
    if (!fits || !trak_order_list_valid(ol, ol_bytes, th->pattern_count)) {
        ember_logf(EMBER_LOG_ERROR,
                "Ember: TRAK section too small/inconsistent (size %u, tracks %u x order %u, %u patterns x %u "
                "rows), ignoring",
                trak_size, th->track_count, th->order_len, th->pattern_count, th->pattern_size);
        free(tsec);
        return;
    }

    apply_trak_section(song, tsec, th, ol_bytes);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

typedef struct {
    u64 off;
    u64 avail;
    int ok;
} TrkxBudget;

static u64 trkx_take_items(TrkxBudget* b, u64 count, u64 elem_size) {
    if (!b->ok || count > b->avail / elem_size) {
        b->ok = 0;
        return 0;
    }
    u64 start = b->off;
    u64 bytes = count * elem_size;
    b->off += bytes;
    b->avail -= bytes;
    return start;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int trkx_header_valid(const Ember_TrkxHeader* xh, u32 trkx_size, u32 track_count) {
    if (xh->header_size < EMBER_TRKX_HEADER_SIZE_V1 || xh->header_size > trkx_size)
        return 0;
    if ((xh->header_size & 3u) != 0u)
        return 0;
    return xh->track_count == track_count && xh->flags == 0u;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static const u8* trkx_take_plane(TrkxBudget* b, const u8* base, u32 planes, u32 flag, u64 count, u64 elem_size) {
    if (!(planes & flag))
        return NULL;
    u64 off = trkx_take_items(b, count, elem_size);
    return b->ok ? (base + off) : NULL;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

typedef struct {
    const u32* track_flags;
    const u8* vol;
    const u8* inst;
    const Ember_TrakFx* fx;
} TrkxPlanes;

static void apply_trkx_section(Ember_Song* song, u8* xsec, u32 present_planes, const TrkxPlanes* p) {
    song->trkx_section = xsec;
    song->tracker.present_planes = present_planes & EMBER_TRKX_PLANES_KNOWN;
    song->tracker.track_flags = p->track_flags;
    song->tracker.vol = p->vol;
    song->tracker.inst = p->inst;
    song->tracker.fx = p->fx;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

// TRKX — optional extended tracker metadata & planar streams (only valid when
// TRAK loaded). Validated with overflow-safe budget subtraction per ADR 0006;
// on any error TRKX is ignored while TRAK remains usable.
static void load_trkx_section(Ember_Song* song, const u8* d, u64* total_uncomp) {
    if (!song->has_tracker)
        return;
    u32 trkx_size = 0;
    u8* xsec = sect_materialize(d, EMBER_SECT_TRKX, &trkx_size, total_uncomp);
    if (!xsec)
        return;
    if (trkx_size < EMBER_TRKX_HEADER_SIZE_V1) {
        ember_logf(EMBER_LOG_ERROR, "Ember: TRKX section too small (size %u), ignoring", trkx_size);
        free(xsec);
        return;
    }

    Ember_TrkxHeader xh;
    memcpy(&xh, xsec, sizeof(xh));
    int hdr_ok = trkx_header_valid(&xh, trkx_size, song->tracker.track_count);
    TrkxBudget b = {
        .off = xh.header_size,
        .avail = hdr_ok ? ((u64)trkx_size - xh.header_size) : 0u,
        .ok = hdr_ok,
    };

    u64 row_count = (u64)song->tracker.pattern_count * song->tracker.pattern_size;
    u64 tf_off = trkx_take_items(&b, xh.track_count, sizeof(u32));
    TrkxPlanes planes = {
        .track_flags = (const u32*)(xsec + tf_off),
        .vol = trkx_take_plane(&b, xsec, xh.present_planes, EMBER_TRKX_PLANE_VOL, row_count, 1u),
        .inst = trkx_take_plane(&b, xsec, xh.present_planes, EMBER_TRKX_PLANE_INST, row_count, 1u),
        .fx = (const Ember_TrakFx*)trkx_take_plane(&b, xsec, xh.present_planes, EMBER_TRKX_PLANE_FX, row_count,
                                                   sizeof(Ember_TrakFx)),
    };
    if (!b.ok) {
        ember_logf(EMBER_LOG_ERROR,
                "Ember: TRKX section too small/inconsistent (size %u, hdr %u, tracks %u, planes 0x%x), ignoring",
                trkx_size, xh.header_size, xh.track_count, xh.present_planes);
        free(xsec);
        return;
    }

    apply_trkx_section(song, xsec, xh.present_planes, &planes);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static Ember_LoadResult parse_ember_buffer(Ember_Song* song, const u8* d, i32 size) {
    if (validate_header_and_sections(d, size) != 0)
        return EMBER_LOAD_ERROR;

    u64 total_uncomp = 0;
    load_info_section(song, d);
    load_meta_section(song, d);
    if (load_pdat_section(song, d, &total_uncomp) != 0)
        return EMBER_LOAD_ERROR;

    int eir_ok = load_eir_section(song, d, &total_uncomp);
    load_trak_section(song, d, &total_uncomp);
    load_trkx_section(song, d, &total_uncomp);
    return eir_ok ? EMBER_LOAD_OK : EMBER_LOAD_UNRUNNABLE;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

Ember_LoadResult ember_load(Ember_Song* song, const char* path) {
    if (!song || !path)
        return EMBER_LOAD_ERROR;
    memset(song, 0, sizeof(Ember_Song));

    if (read_file_bytes(song, path) != 0)
        goto fail;

    Ember_LoadResult rc = parse_ember_buffer(song, song->file_data, song->file_size);
    if (rc == EMBER_LOAD_ERROR)
        goto fail;

    free(song->file_data);
    song->file_data = NULL;
    return rc;

fail:
    ember_free(song);
    return EMBER_LOAD_ERROR;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

Ember_LoadResult ember_load_memory(Ember_Song* song, const void* data, u64 size) {
    if (!song)
        return EMBER_LOAD_ERROR;
    memset(song, 0, sizeof(Ember_Song));

    if ((!data && size != 0) || size > 0x7fffffffu) {
        ember_logf(EMBER_LOG_ERROR, "Ember: invalid memory image (%llu bytes)", (unsigned long long)size);
        return EMBER_LOAD_ERROR;
    }

    static const u8 k_empty_sentinel = 0;
    const u8* buf = (size != 0) ? (const u8*)data : &k_empty_sentinel;
    song->file_size = (i32)size;
    Ember_LoadResult rc = parse_ember_buffer(song, buf, (i32)size);
    if (rc == EMBER_LOAD_ERROR) {
        ember_free(song);
        return EMBER_LOAD_ERROR;
    }
    return rc;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void ember_free(Ember_Song* song) {
    free(song->pdat_section);
    free(song->eir_section);
    free(song->trak_section);
    free(song->trkx_section);
    free(song->file_data);
    memset(song, 0, sizeof(*song));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

Ember_TrackerPos ember_tracker_position(const Ember_Song* song, u32 sample) {
    Ember_TrackerPos pos = { 0, 0 };
    if (!song || !song->has_tracker)
        return pos;
    u32 spt = song->tracker.samples_per_tick;
    u32 psize = song->tracker.pattern_size;
    if (spt == 0 || psize == 0)
        return pos;
    u32 tick = sample / spt;
    pos.order_pos = tick / psize;
    pos.row = tick % psize;
    return pos;
}
