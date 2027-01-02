#include "ember_platform.h"
#include "ember_song_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zstd.h>

_Static_assert(sizeof(EmEirHeader) == EMBER_EIR_HEADER_SIZE_V6, "EmEirHeader size must match EMBER_EIR_HEADER_SIZE_V6");
_Static_assert(sizeof(EmMuscHeader) == EMBER_MUSC_HEADER_SIZE_V1,
               "EmMuscHeader size must match EMBER_MUSC_HEADER_SIZE_V1");

// Largest decompressed:on-disk ratio a section may claim (see sect_materialize).
// 4096 accommodates zero-pruned 64k-intro PE32 PDAT sections with multi-MB
// interior zeroed graphics gaps while still rejecting decompression bombs
// (which are also bounded by EMBER_MAX_SECTION_UNCOMP / EMBER_MAX_TOTAL_UNCOMP).
#define EMBER_MAX_DECOMP_RATIO 4096

static int sect_entry(const uint8_t* data, uint32_t type, EmSectionEntry* out) {
    EmFileHeader hdr;
    memcpy(&hdr, data, sizeof(hdr));
    const uint8_t* sects = data + sizeof(EmFileHeader);
    for (int32_t i = 0; i < hdr.section_count; i++) {
        EmSectionEntry e;
        memcpy(&e, sects + (size_t)i * sizeof(EmSectionEntry), sizeof(e));
        if (e.type == type) {
            if (out)
                *out = e;
            return 1;
        }
    }
    return 0;
}

// In-place pointer to a section's on-disk payload (no decompression). Only use
// for sections the writer never compresses (INFO/META); a compressed or
// too-small section is treated as corrupt (NULL). Payload bounds against the
// file were already validated by ember_load's section-table pass.
static const void* sect_find(const uint8_t* data, uint32_t type, uint32_t min_size) {
    EmSectionEntry e;
    if (!sect_entry(data, type, &e))
        return NULL;
    if (e.compression != EMBER_COMP_NONE || e.size < min_size) {
        ember_logf(EMBER_LOG_ERROR, "Ember: section 0x%x malformed (compression %u, size %u, need %u)", type,
                   e.compression, e.size, min_size);
        return NULL;
    }
    return &data[e.offset];
}

static uint8_t* alloc_nonzero(uint64_t size) {
    return (uint8_t*)malloc(size ? size : 1u);
}

static int sect_budget_allows(uint64_t bytes, const uint64_t* total_uncomp, uint32_t type) {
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

static uint8_t* sect_copy_uncompressed(const uint8_t* payload, uint32_t size, uint32_t type, uint32_t* out_size,
                                       uint64_t* total_uncomp) {
    if (!sect_budget_allows(size, total_uncomp, type))
        return NULL;
    uint8_t* buf = alloc_nonzero(size);
    if (!buf)
        return NULL;
    memcpy(buf, payload, size);
    *total_uncomp += size;
    *out_size = size;
    return buf;
}

static int zstd_next_frame_size(const uint8_t* buf, size_t rem, uint64_t cap, size_t* out_comp, uint64_t* out_raw) {
    size_t fcomp = ZSTD_findFrameCompressedSize(buf, rem);
    unsigned long long fraw = ZSTD_getFrameContentSize(buf, rem);
    if (ZSTD_isError(fcomp) || fcomp == 0 || fcomp > rem)
        return 0;
    if (fraw == ZSTD_CONTENTSIZE_ERROR || fraw == ZSTD_CONTENTSIZE_UNKNOWN || fraw > cap)
        return 0;
    *out_comp = fcomp;
    *out_raw = (uint64_t)fraw;
    return 1;
}

static int sect_zstd_frames_match(const EmSectionEntry* e, const uint8_t* payload) {
    static const unsigned k_max_zstd_frames = 16u;
    size_t off = 0;
    uint64_t total = 0;
    for (unsigned frames = 0; off < e->size; frames++) {
        size_t fcomp = 0;
        uint64_t fraw = 0;
        if (frames >= k_max_zstd_frames
            || !zstd_next_frame_size(payload + off, e->size - off, (uint64_t)e->uncompressed_size - total, &fcomp,
                                     &fraw))
            return 0;
        total += fraw;
        off += fcomp;
    }
    return total == (uint64_t)e->uncompressed_size;
}

static int sect_zstd_header_valid(const EmSectionEntry* e, const uint8_t* payload, uint32_t type,
                                  const uint64_t* total_uncomp) {
    // uncompressed_size is attacker-controlled and drives the malloc below,
    // so a few-KB file could otherwise demand gigabytes. Cap both ratio and
    // absolute per-section/cumulative byte budgets before touching malloc, and
    // cross-check ZSTD_getFrameContentSize() across all concatenated frames.
    if (e->uncompressed_size > EMBER_MAX_DECOMP_RATIO * (uint64_t)e->size) {
        ember_logf(EMBER_LOG_ERROR, "Ember: section 0x%x decompression bomb (%u bytes from %u on disk)", type,
                   e->uncompressed_size, e->size);
        return 0;
    }
    if (!sect_budget_allows(e->uncompressed_size, total_uncomp, type))
        return 0;
    if (!sect_zstd_frames_match(e, payload)) {
        ember_logf(EMBER_LOG_ERROR, "Ember: zstd frame size mismatch for section 0x%x (declared %u)", type,
                   e->uncompressed_size);
        return 0;
    }
    return 1;
}

static uint8_t* sect_decompress_zstd(const EmSectionEntry* e, const uint8_t* payload, uint32_t type, uint32_t* out_size,
                                     uint64_t* total_uncomp) {
    if (!sect_zstd_header_valid(e, payload, type, total_uncomp))
        return NULL;
    uint8_t* buf = alloc_nonzero(e->uncompressed_size);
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

// Materialize a section's logical bytes into a freshly malloc'd buffer the
// caller owns, decompressing per the entry's compression field. Returns NULL if
// the section is absent, allocation fails, or decompression fails; sets
// *out_size on success. Payload bounds against the file were already validated
// by ember_load's section-table pass.
static uint8_t* sect_materialize(const uint8_t* data, uint32_t type, uint32_t* out_size, uint64_t* total_uncomp) {
    EmSectionEntry e;
    if (!sect_entry(data, type, &e))
        return NULL;
    const uint8_t* payload = data + e.offset;

    if (e.compression == EMBER_COMP_NONE)
        return sect_copy_uncompressed(payload, e.size, type, out_size, total_uncomp);
    if (e.compression == EMBER_COMP_ZSTD)
        return sect_decompress_zstd(&e, payload, type, out_size, total_uncomp);
    ember_logf(EMBER_LOG_ERROR, "Ember: unknown compression %u for section 0x%x", e.compression, type);
    return NULL;
}

static uint64_t meta_frame_bytes(const EmMeta* m) {
    uint64_t ch = m->num_channels ? m->num_channels : 1u;
    uint64_t ss = m->output_sample_size ? m->output_sample_size : 1u;
    return ch * ss;
}

// Validate META output dimensions so native total_samples * frame_bytes fits
// within 32-bit guest-memory addressing (callers allocating stereo float32
// output should use 64-bit arithmetic). Zero means "not applicable";
// implausible nonzero dimensions cause the optional META section to be ignored
// (song stays readable-but-unrunnable).
static int meta_dims_sane(const EmMeta* m) {
    if (m->sample_rate > 768000 || m->num_channels > EMBER_MAX_OUTPUT_CHANNELS)
        return 0;
    if (m->output_sample_size != 0 && m->output_sample_size != 2 && m->output_sample_size != 4)
        return 0;
    return (uint64_t)m->total_samples * meta_frame_bytes(m) <= 0xffffffffu;
}

static int32_t read_file_size(FILE* f, const char* path, long* out_size) {
    if (fseek(f, 0, SEEK_END) != 0) {
        ember_logf(EMBER_LOG_ERROR, "Cannot seek in %s", path);
        return -1;
    }
    long fsize = ftell(f);
    if (fsize < 0 || (uint64_t)fsize > 0x7fffffff) {
        ember_logf(EMBER_LOG_ERROR, "Bad file size for %s", path);
        return -1;
    }
    fseek(f, 0, SEEK_SET);
    *out_size = fsize;
    return 0;
}

static int32_t read_file_bytes(EmSong* song, const char* path) {
    FILE* f = ember_fopen_rb(path);
    if (!f) {
        ember_logf(EMBER_LOG_ERROR, "Cannot open %s", path);
        return -1;
    }
    long fsize = 0;
    if (read_file_size(f, path, &fsize) != 0) {
        fclose(f);
        return -1;
    }
    song->file_size = (int32_t)fsize;
    song->file_data = alloc_nonzero((uint64_t)fsize);
    if (!song->file_data) {
        ember_logf(EMBER_LOG_ERROR, "Out of memory loading %s (%ld bytes)", path, fsize);
        fclose(f);
        return -1;
    }
    int ok = (fread(song->file_data, 1, (uint64_t)fsize, f) == (uint64_t)fsize);
    fclose(f);
    if (!ok) {
        ember_logf(EMBER_LOG_ERROR, "Short read on %s", path);
        return -1;
    }
    return 0;
}

static int32_t validate_section_extents(const uint8_t* d, int32_t file_size, int32_t section_count) {
    const uint8_t* sects = d + sizeof(EmFileHeader);
    for (int32_t i = 0; i < section_count; i++) {
        EmSectionEntry e;
        memcpy(&e, sects + (size_t)i * sizeof(EmSectionEntry), sizeof(e));
        if ((uint64_t)e.offset + e.size > (uint64_t)file_size) {
            ember_logf(EMBER_LOG_ERROR, "Ember: section 0x%x out of bounds (offset %u + size %u > file %d)", e.type,
                       e.offset, e.size, file_size);
            return -1;
        }
    }
    return 0;
}

static int32_t validate_file_version(const EmFileHeader* hdr) {
    // Forward-compatible in one direction only: older files load
    // (unknown section types are skipped by sect_entry, as they always were), a
    // newer file is rejected rather than half-understood.
    if (hdr->version > EMBER_VERSION) {
        ember_logf(EMBER_LOG_ERROR, "Ember: file version %u is newer than this reader (%u)", hdr->version,
                   EMBER_VERSION);
        return -1;
    }
    if (hdr->version >= EMBER_VERSION_ENGINE_ID_RESERVED && hdr->engine_id != 0) {
        ember_logf(EMBER_LOG_ERROR, "Ember: reserved engine_id is %u, must be 0 at version %u", hdr->engine_id,
                   hdr->version);
        return -1;
    }
    return 0;
}

// Validate the header and section table before dereferencing anything. Every
// section's payload extent is checked against the file here, once — the
// sect_find/sect_materialize helpers rely on it.
static int32_t validate_header_and_sections(const uint8_t* d, int32_t file_size) {
    if ((uint64_t)file_size < sizeof(EmFileHeader)) {
        ember_logf(EMBER_LOG_ERROR, "Not an Ember file (too small: %d bytes)", file_size);
        return -1;
    }
    EmFileHeader hdr;
    memcpy(&hdr, d, sizeof(hdr));
    if (hdr.magic != EMBER_MAGIC) {
        ember_logf(EMBER_LOG_ERROR, "Not an Ember file (bad magic)");
        return -1;
    }
    if (validate_file_version(&hdr) != 0)
        return -1;
    if (sizeof(EmFileHeader) + (uint64_t)hdr.section_count * sizeof(EmSectionEntry) > (uint64_t)file_size) {
        ember_logf(EMBER_LOG_ERROR, "Ember: section table truncated (%u entries, file %d bytes)", hdr.section_count,
                   file_size);
        return -1;
    }
    return validate_section_extents(d, file_size, hdr.section_count);
}

static void store_info_strings(EmSong* song, const uint8_t* t_src, uint32_t t_len, const uint8_t* a_src, uint32_t a_len,
                               const uint8_t* c_src, uint32_t c_len) {
    char* buf = (char*)malloc((size_t)t_len + (size_t)a_len + (size_t)c_len + 3u);
    if (!buf)
        return;
    char* dst = buf;
    song->info_buf = buf;

    song->title = dst;
    if (t_len > 0)
        memcpy(dst, t_src, t_len);
    dst[t_len] = '\0';
    dst += t_len + 1u;

    song->author = dst;
    if (a_len > 0)
        memcpy(dst, a_src, a_len);
    dst[a_len] = '\0';
    dst += a_len + 1u;

    song->comment = dst;
    if (c_len > 0)
        memcpy(dst, c_src, c_len);
    dst[c_len] = '\0';
}

static uint32_t bounded_strnlen(const char* s, uint32_t cap) {
    uint32_t n = 0;
    while (n < cap && s[n] != '\0')
        n++;
    return n;
}

static uint32_t sect_logical_size(const EmSectionEntry* ent) {
    return (ent->compression == EMBER_COMP_NONE) ? ent->size : ent->uncompressed_size;
}

static void load_info_v5(EmSong* song, const uint8_t* d, const EmSectionEntry* ent, uint64_t* total_uncomp) {
    uint32_t logical_size = sect_logical_size(ent);
    if (logical_size != sizeof(EmInfoV5)) {
        ember_logf(EMBER_LOG_ERROR, "Ember: legacy v5 INFO size invalid (%u bytes), ignoring", logical_size);
        return;
    }
    uint32_t sec_size = 0;
    uint8_t* sec = sect_materialize(d, EMBER_SECT_INFO, &sec_size, total_uncomp);
    if (!sec || sec_size != sizeof(EmInfoV5)) {
        free(sec);
        return;
    }
    EmInfoV5 v5;
    memcpy(&v5, sec, sizeof(v5));
    uint32_t t_len = bounded_strnlen(v5.title, (uint32_t)sizeof(v5.title) - 1u);
    uint32_t a_len = bounded_strnlen(v5.author, (uint32_t)sizeof(v5.author) - 1u);
    uint32_t c_len = bounded_strnlen(v5.comment, (uint32_t)sizeof(v5.comment) - 1u);
    store_info_strings(song, (const uint8_t*)v5.title, t_len, (const uint8_t*)v5.author, a_len,
                       (const uint8_t*)v5.comment, c_len);
    free(sec);
}

// INFO (optional). v6+ uses variable-length UTF-8 strings prefixed by
// EmInfoHeader; v5 and earlier use fixed 64/64/128-byte EmInfoV5.
// Pre-check logical size before materializing so an oversized optional INFO
// never allocates up to 64 MiB or drains total_uncomp.
static void load_info_section(EmSong* song, const uint8_t* d, uint8_t file_version, uint64_t* total_uncomp) {
    EmSectionEntry ent;
    if (!sect_entry(d, EMBER_SECT_INFO, &ent))
        return;
    if (file_version < EMBER_VERSION_PDTS) {
        load_info_v5(song, d, &ent, total_uncomp);
        return;
    }
    uint32_t logical_size = sect_logical_size(&ent);
    if (logical_size < sizeof(EmInfoHeader) || logical_size > EMBER_MAX_INFO_BYTES) {
        ember_logf(EMBER_LOG_ERROR, "Ember: INFO section size invalid (%u bytes), ignoring", logical_size);
        return;
    }
    uint32_t sec_size = 0;
    uint8_t* sec = sect_materialize(d, EMBER_SECT_INFO, &sec_size, total_uncomp);
    if (!sec)
        return;
    if (sec_size < sizeof(EmInfoHeader) || sec_size > EMBER_MAX_INFO_BYTES) {
        ember_logf(EMBER_LOG_ERROR, "Ember: INFO section size invalid (%u bytes), ignoring", sec_size);
        free(sec);
        return;
    }
    EmInfoHeader hdr;
    memcpy(&hdr, sec, sizeof(hdr));
    uint64_t str_total = (uint64_t)hdr.title_len + (uint64_t)hdr.author_len + (uint64_t)hdr.comment_len;
    if (sizeof(EmInfoHeader) + str_total != (uint64_t)sec_size) {
        ember_logf(EMBER_LOG_ERROR, "Ember: INFO field lengths (%llu) do not match section size (%u), ignoring",
                   (unsigned long long)str_total, sec_size);
        free(sec);
        return;
    }
    const uint8_t* src = sec + sizeof(EmInfoHeader);
    store_info_strings(song, src, hdr.title_len, src + hdr.title_len, hdr.author_len,
                       src + hdr.title_len + hdr.author_len, hdr.comment_len);
    free(sec);
}

// META (optional) — copy via memcpy since section offset need not be aligned.
static void load_meta_section(EmSong* song, const uint8_t* d) {
    const void* meta_raw = sect_find(d, EMBER_SECT_META, sizeof(EmMeta));
    if (!meta_raw)
        return;
    EmMeta meta_val;
    memcpy(&meta_val, meta_raw, sizeof(EmMeta));
    if (meta_dims_sane(&meta_val)) {
        song->meta = meta_val;
        return;
    }
    ember_logf(EMBER_LOG_ERROR,
               "Ember: META dimensions implausible (%u Hz, %u samples, %u ch, %u bytes/sample), ignoring",
               meta_val.sample_rate, meta_val.total_samples, meta_val.num_channels, meta_val.output_sample_size);
}

static int musc_header_valid(const EmMuscHeader* hdr, uint32_t sec_size) {
    if (hdr->header_size < EMBER_MUSC_HEADER_SIZE_V1 || (hdr->header_size & 3u) != 0u)
        return 0;
    if (hdr->header_size > sec_size || hdr->reserved != 0u)
        return 0;
    if (hdr->bpm > EMBER_MUSC_MAX_BPM || hdr->key > EMBER_KEY_MAX)
        return 0;
    return hdr->replaygain_db_x100 >= -EMBER_MUSC_MAX_RG_DB_X100
           && hdr->replaygain_db_x100 <= EMBER_MUSC_MAX_RG_DB_X100;
}

// MUSC (optional) — musical metadata (dominant BPM, key, variation flags).
// Pre-check logical size before materializing so an oversized optional MUSC
// never drains total_uncomp.
static void load_musc_section(EmSong* song, const uint8_t* d, uint64_t* total_uncomp) {
    EmSectionEntry ent;
    if (!sect_entry(d, EMBER_SECT_MUSC, &ent))
        return;
    uint32_t logical_size = sect_logical_size(&ent);
    if (logical_size < EMBER_MUSC_HEADER_SIZE_V1 || logical_size > EMBER_MUSC_MAX_BYTES) {
        ember_logf(EMBER_LOG_ERROR, "Ember: MUSC section size invalid (%u bytes), ignoring", logical_size);
        return;
    }
    uint32_t sec_size = 0;
    uint8_t* sec = sect_materialize(d, EMBER_SECT_MUSC, &sec_size, total_uncomp);
    if (!sec)
        return;
    if (sec_size < EMBER_MUSC_HEADER_SIZE_V1 || sec_size > EMBER_MUSC_MAX_BYTES) {
        ember_logf(EMBER_LOG_ERROR, "Ember: MUSC section size invalid (%u bytes), ignoring", sec_size);
        free(sec);
        return;
    }
    EmMuscHeader hdr;
    memcpy(&hdr, sec, sizeof(hdr));
    free(sec);
    if (!musc_header_valid(&hdr, sec_size)) {
        ember_logf(EMBER_LOG_ERROR, "Ember: MUSC header invalid (hdr=%u, size=%u, bpm=%u, key=%u), ignoring",
                   hdr.header_size, sec_size, hdr.bpm, hdr.key);
        return;
    }
    song->music_bpm = hdr.bpm;
    song->music_key = hdr.key;
    song->music_flags = (uint8_t)(hdr.flags & EMBER_MUSIC_FLAGS_KNOWN);
    if (song->music_flags & EMBER_MUSIC_HAS_REPLAYGAIN) {
        song->music_rg_db_x100 = hdr.replaygain_db_x100;
        song->music_rg_peak_x1000000 = hdr.replaygain_peak_x1000000;
    }
}

// PDAT / PDTS — player data (contiguous blob or sparse chunk list).
// Absence is allowed (minimal synthetic files), but a present PDAT/PDTS that
// fails decompression, trips a bomb cap, or is truncated must fail ember_load().
static int32_t load_pdts_section(EmSong* song, const uint8_t* d, uint64_t* total_uncomp) {
    uint32_t sec_size = 0;
    uint8_t* raw = sect_materialize(d, EMBER_SECT_PDTS, &sec_size, total_uncomp);
    if (!raw || sec_size < sizeof(EmPdtsHeader)) {
        ember_logf(EMBER_LOG_ERROR, "Ember: PDTS section corrupt or truncated (size %u)", sec_size);
        free(raw);
        return -1;
    }
    EmPdtsHeader hdr;
    memcpy(&hdr, raw, sizeof(hdr));
    uint64_t min_chunks_bytes = (uint64_t)hdr.chunk_count * sizeof(EmPdtsChunkHeader);
    if (hdr.reserved != 0u || hdr.chunk_count > EMBER_MAX_PDTS_CHUNKS
        || min_chunks_bytes > (uint64_t)(sec_size - sizeof(EmPdtsHeader))) {
        ember_logf(EMBER_LOG_ERROR, "Ember: PDTS invalid header (chunks=%u, reserved=%u, size=%u)", hdr.chunk_count,
                   hdr.reserved, sec_size);
        free(raw);
        return -1;
    }
    EmPdatChunk* chunks = NULL;
    if (hdr.chunk_count > 0u) {
        chunks = (EmPdatChunk*)calloc(hdr.chunk_count, sizeof(EmPdatChunk));
        if (!chunks) {
            free(raw);
            return -1;
        }
    }
    uint32_t pos = (uint32_t)sizeof(EmPdtsHeader);
    uint32_t kept = 0u;
    for (uint32_t i = 0; i < hdr.chunk_count; i++) {
        if (pos > sec_size || sec_size - pos < sizeof(EmPdtsChunkHeader)) {
            ember_logf(EMBER_LOG_ERROR, "Ember: PDTS truncated at chunk %u header", i);
            free(chunks);
            free(raw);
            return -1;
        }
        EmPdtsChunkHeader ch;
        memcpy(&ch, raw + pos, sizeof(ch));
        pos += (uint32_t)sizeof(EmPdtsChunkHeader);
        if (ch.size > sec_size - pos) {
            ember_logf(EMBER_LOG_ERROR, "Ember: PDTS chunk %u size %u exceeds remaining %u", i, ch.size,
                       sec_size - pos);
            free(chunks);
            free(raw);
            return -1;
        }
        if (ch.size > 0u) {
            chunks[kept].data = raw + pos;
            chunks[kept].va = ch.va;
            chunks[kept].size = ch.size;
            kept++;
        }
        pos += ch.size;
    }
    if (pos != sec_size) {
        ember_logf(EMBER_LOG_ERROR, "Ember: PDTS has %u trailing bytes after %u chunks", sec_size - pos,
                   hdr.chunk_count);
        free(chunks);
        free(raw);
        return -1;
    }
    song->pdat_section = raw;
    song->pdat_chunks = chunks;
    song->pdat_chunk_count = kept;
    if (kept == 1u) {
        song->player_data = (uint8_t*)chunks[0].data;
        song->player_data_size = chunks[0].size;
        song->player_data_base_va = chunks[0].va;
    }
    return 0;
}

static int32_t load_pdat_section(EmSong* song, const uint8_t* d, uint8_t file_version, uint64_t* total_uncomp) {
    int has_pdat = sect_entry(d, EMBER_SECT_PDAT, NULL) != 0;
    int has_pdts = sect_entry(d, EMBER_SECT_PDTS, NULL) != 0;
    if (has_pdat && has_pdts) {
        ember_logf(EMBER_LOG_ERROR, "Ember: file contains both PDAT and PDTS sections");
        return -1;
    }
    if (has_pdts) {
        if (file_version < EMBER_VERSION_PDTS) {
            ember_logf(EMBER_LOG_ERROR, "Ember: PDTS section requires format v%u+ (got v%u)", EMBER_VERSION_PDTS,
                       file_version);
            return -1;
        }
        return load_pdts_section(song, d, total_uncomp);
    }
    if (!has_pdat)
        return 0;
    uint32_t pdat_size = 0;
    uint8_t* pdat = sect_materialize(d, EMBER_SECT_PDAT, &pdat_size, total_uncomp);
    if (!pdat || pdat_size < sizeof(EmPdatHeader)) {
        ember_logf(EMBER_LOG_ERROR, "Ember: PDAT section corrupt or truncated (size %u)", pdat_size);
        free(pdat);
        return -1;
    }
    EmPdatHeader ph;
    memcpy(&ph, pdat, sizeof(ph));
    if (ph.data_size > pdat_size - sizeof(EmPdatHeader)) {
        ember_logf(EMBER_LOG_ERROR, "Ember: PDAT data_size %u exceeds section payload %u", ph.data_size,
                   (uint32_t)(pdat_size - sizeof(EmPdatHeader)));
        free(pdat);
        return -1;
    }
    EmPdatChunk* chunk = NULL;
    if (ph.data_size > 0u) {
        chunk = (EmPdatChunk*)malloc(sizeof(EmPdatChunk));
        if (!chunk) {
            free(pdat);
            return -1;
        }
        chunk->data = pdat + sizeof(EmPdatHeader);
        chunk->va = ph.data_base_va;
        chunk->size = ph.data_size;
    }
    song->pdat_section = pdat;
    song->player_data = pdat + sizeof(EmPdatHeader);
    song->player_data_size = ph.data_size;
    song->player_data_base_va = ph.data_base_va;
    song->pdat_chunks = chunk;
    song->pdat_chunk_count = chunk ? 1u : 0u;
    return 0;
}

static int prog_mem_fits(uint32_t va, uint64_t bytes) {
    return va != 0 && bytes <= EMBER_PROG_TOP && (uint64_t)va <= (uint64_t)EMBER_PROG_TOP - bytes;
}

static int validate_eir_gmdls(const EmEirHeader* eh, uint32_t* out_va, uint32_t* out_size) {
    if (eh->header_size < EMBER_EIR_HEADER_SIZE_V4)
        return 1;
    if (eh->gmdls_va == 0 || eh->gmdls_size == 0)
        return 1;
    if (eh->gmdls_size > EMBER_GMDLS_MAX_SIZE || !prog_mem_fits(eh->gmdls_va, eh->gmdls_size)) {
        ember_logf(EMBER_LOG_ERROR, "Ember: EIR gm.dls window [0x%x + %u) out of bounds, marking unrunnable",
                   eh->gmdls_va, eh->gmdls_size);
        return 0;
    }
    *out_va = eh->gmdls_va;
    *out_size = eh->gmdls_size;
    return 1;
}

static uint64_t eir_master_frame_bytes(const EmMeta* m) {
    if (m->num_channels && m->output_sample_size)
        return (uint64_t)m->num_channels * m->output_sample_size;
    return 8u;
}

static int validate_eir_master_ring(const EmSong* song, const EmEirHeader* eh) {
    uint32_t master_ring = eh->master_ring_frames;
    if (master_ring == 0)
        return 1;
    if (!ember_is_valid_ring_frames(master_ring)) {
        ember_logf(EMBER_LOG_ERROR, "Ember: invalid EIR master_ring_frames %u, marking unrunnable", master_ring);
        return 0;
    }
    uint64_t ring_bytes = (uint64_t)master_ring * eir_master_frame_bytes(&song->meta);
    if (!prog_mem_fits(eh->output_va, ring_bytes)) {
        ember_logf(EMBER_LOG_ERROR, "Ember: EIR master ring [0x%x + %llu) exceeds program memory, marking unrunnable",
                   eh->output_va, (unsigned long long)ring_bytes);
        return 0;
    }
    return 1;
}

static int validate_eir_scope_ring(const EmEirHeader* eh) {
    uint32_t scope_ring = eh->scope_ring_frames;
    if (scope_ring == 0)
        return 1;
    if (!ember_is_valid_ring_frames(scope_ring) || eh->scope_channel_count == 0) {
        ember_logf(EMBER_LOG_ERROR, "Ember: invalid EIR scope_ring_frames %u (ch=%u width=%u), marking unrunnable",
                   scope_ring, eh->scope_channel_count, eh->scope_channel_width);
        return 0;
    }
    uint64_t need_stride = (uint64_t)scope_ring * eh->scope_channel_width * sizeof(int16_t);
    if ((uint64_t)eh->scope_channel_stride < need_stride) {
        ember_logf(EMBER_LOG_ERROR, "Ember: EIR scope_channel_stride 0x%x < ring need %llu, marking unrunnable",
                   eh->scope_channel_stride, (unsigned long long)need_stride);
        return 0;
    }
    return 1;
}

static int validate_eir_v5_rings(const EmSong* song, const EmEirHeader* eh, uint32_t* out_master, uint32_t* out_scope) {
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

static int validate_eir_v6_cost(const EmEirHeader* eh, uint32_t* out_avg, uint32_t* out_peak, uint32_t* out_par_pct) {
    if (eh->header_size < EMBER_EIR_HEADER_SIZE_V6)
        return 1;
    if (eh->cost_par_pct > 100u) {
        ember_logf(EMBER_LOG_ERROR, "Ember: invalid EIR cost_par_pct %u (> 100), marking unrunnable", eh->cost_par_pct);
        return 0;
    }
    *out_avg = eh->cost_avg_kwork_per_sec;
    *out_peak = eh->cost_peak_kwork_per_sec;
    *out_par_pct = eh->cost_par_pct;
    return 1;
}

static void apply_eir_section(EmSong* song, uint8_t* esec, uint32_t eir_secsz, uint32_t gmdls_va, uint32_t gmdls_size) {
    const EmEirHeader* eh = (const EmEirHeader*)esec;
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

static int eir_has_master_ring(const EmEirHeader* eh) {
    return eh->header_size >= EMBER_EIR_HEADER_SIZE_V5 && eh->master_ring_frames != 0;
}

static int eir_has_scope_ring(const EmEirHeader* eh) {
    return eh->header_size >= EMBER_EIR_HEADER_SIZE_V5 && eh->scope_ring_frames != 0;
}

static int eir_wire_version_ok(uint8_t ver) {
    return ver == EMBER_EIR_WIRE_VERSION_V6 || ver == EMBER_EIR_WIRE_VERSION_V7;
}

static int eir_scope_width_ok(uint32_t w) {
    return w == 1 || w == 2;
}

static int eir_header_size_known(uint32_t hs) {
    static const uint32_t k_hist[] = { EMBER_EIR_HEADER_SIZE_V1, EMBER_EIR_HEADER_SIZE_V2, EMBER_EIR_HEADER_SIZE_V3,
                                       EMBER_EIR_HEADER_SIZE_V4, EMBER_EIR_HEADER_SIZE_V5 };
    if (hs >= EMBER_EIR_HEADER_SIZE_V6)
        return 1;
    for (size_t i = 0; i < sizeof(k_hist) / sizeof(k_hist[0]); i++) {
        if (hs == k_hist[i])
            return 1;
    }
    return 0;
}

static int eir_header_size_valid(const EmEirHeader* eh, uint32_t eir_secsz) {
    if (eir_secsz < EMBER_EIR_HEADER_SIZE_V1 || eh->header_size > eir_secsz) {
        ember_logf(EMBER_LOG_ERROR, "Ember: EIR section too small/inconsistent (size %u), marking unrunnable",
                   eir_secsz);
        return 0;
    }
    if (!eir_header_size_known(eh->header_size)) {
        ember_logf(EMBER_LOG_ERROR, "Ember: invalid/truncated EIR header size %u, marking unrunnable", eh->header_size);
        return 0;
    }
    return 1;
}

static int eir_wire_prefix_valid(const uint8_t* pay, uint32_t pay_size) {
    static const uint8_t k_eir_magic[4]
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
        ember_logf(EMBER_LOG_ERROR, "Ember: unsupported EIR wire version %u (supported: %u, %u), marking unrunnable",
                   pay[4], EMBER_EIR_WIRE_VERSION_V6, EMBER_EIR_WIRE_VERSION_V7);
        return 0;
    }
    return 1;
}

static int validate_eir_linear_output(const EmSong* song, const EmEirHeader* eh) {
    if (eir_has_master_ring(eh) || eh->output_va == 0 || song->meta.total_samples == 0)
        return 1;
    uint64_t out_bytes = (uint64_t)song->meta.total_samples * eir_master_frame_bytes(&song->meta);
    if (!prog_mem_fits(eh->output_va, out_bytes)) {
        ember_logf(EMBER_LOG_ERROR, "Ember: EIR output window [0x%x + %llu) exceeds program memory, marking unrunnable",
                   eh->output_va, (unsigned long long)out_bytes);
        return 0;
    }
    return 1;
}

static int validate_eir_linear_scope(const EmSong* song, const EmEirHeader* eh) {
    if (eir_has_scope_ring(eh) || eh->scope_channel_count == 0 || song->meta.total_samples == 0)
        return 1;
    uint64_t need_stride = (uint64_t)song->meta.total_samples * eh->scope_channel_width * sizeof(int16_t);
    if ((uint64_t)eh->scope_channel_stride < need_stride) {
        ember_logf(EMBER_LOG_ERROR, "Ember: EIR scope_channel_stride 0x%x < linear need %llu, marking unrunnable",
                   eh->scope_channel_stride, (unsigned long long)need_stride);
        return 0;
    }
    return 1;
}

static int validate_eir_scope_layout(const EmEirHeader* eh) {
    if (eh->scope_channel_count == 0)
        return 1;
    uint64_t sc_bytes = (uint64_t)eh->scope_channel_count * eh->scope_channel_stride;
    if (eh->scope_channel_count > 256 || !eir_scope_width_ok(eh->scope_channel_width)
        || !prog_mem_fits(eh->scope_base_va, sc_bytes)) {
        ember_logf(EMBER_LOG_ERROR, "Ember: EIR scope layout invalid (ch=%u width=%u base=0x%x stride=0x%x)",
                   eh->scope_channel_count, eh->scope_channel_width, eh->scope_base_va, eh->scope_channel_stride);
        return 0;
    }
    return 1;
}

static int validate_eir_layout(const EmSong* song, const EmEirHeader* eh) {
    if (eh->flat_region_size != 0 && !prog_mem_fits(eh->flat_base_va, eh->flat_region_size)) {
        ember_logf(EMBER_LOG_ERROR, "Ember: EIR flat memory [0x%x + %u) out of bounds, marking unrunnable",
                   eh->flat_base_va, eh->flat_region_size);
        return 0;
    }
    if (eh->output_va >= EMBER_PROG_TOP) {
        ember_logf(EMBER_LOG_ERROR, "Ember: EIR output_va 0x%x exceeds program memory, marking unrunnable",
                   eh->output_va);
        return 0;
    }
    if (!validate_eir_scope_layout(eh))
        return 0;
    if (!validate_eir_linear_output(song, eh))
        return 0;
    return validate_eir_linear_scope(song, eh);
}

static int validate_eir_payload_and_layout(const EmSong* song, const uint8_t* esec, uint32_t eir_secsz) {
    const EmEirHeader* eh = (const EmEirHeader*)esec;
    if (!eir_header_size_valid(eh, eir_secsz))
        return 0;
    if (!eir_wire_prefix_valid(esec + eh->header_size, eir_secsz - eh->header_size))
        return 0;
    return validate_eir_layout(song, eh);
}

typedef struct {
    uint32_t gmdls_va;
    uint32_t gmdls_size;
    uint32_t master_ring;
    uint32_t scope_ring;
    uint32_t cost_avg;
    uint32_t cost_peak;
    uint32_t cost_par_pct;
} EirSectionParsed;

static int validate_eir_section_all(const EmSong* song, const uint8_t* esec, uint32_t eir_secsz,
                                    EirSectionParsed* out) {
    const EmEirHeader* eh = (const EmEirHeader*)esec;
    if (!validate_eir_payload_and_layout(song, esec, eir_secsz))
        return 0;
    if (!validate_eir_gmdls(eh, &out->gmdls_va, &out->gmdls_size))
        return 0;
    if (!validate_eir_v5_rings(song, eh, &out->master_ring, &out->scope_ring))
        return 0;
    return validate_eir_v6_cost(eh, &out->cost_avg, &out->cost_peak, &out->cost_par_pct);
}

// EIR — custom register-IR code payload, the sole code section.
// Decompressed into an owned buffer, since the payload must outlive the file
// buffer and is parsed in place. Layout is EmEirHeader followed by the
// serializer wire format; header_size locates the payload, so a header that
// grows later stays readable. Returns 1 when a runnable EIR payload loaded, or
// 0 when absent/unsupported/invalid (so ember_load returns EMBER_LOAD_UNRUNNABLE).
static int load_eir_section(EmSong* song, const uint8_t* d, uint64_t* total_uncomp) {
    uint32_t eir_secsz = 0;
    uint8_t* esec = sect_materialize(d, EMBER_SECT_EIR, &eir_secsz, total_uncomp);
    if (!esec)
        return 0;

    EirSectionParsed parsed;
    memset(&parsed, 0, sizeof(parsed));
    if (!validate_eir_section_all(song, esec, eir_secsz, &parsed)) {
        free(esec);
        return 0;
    }

    apply_eir_section(song, esec, eir_secsz, parsed.gmdls_va, parsed.gmdls_size);
    song->eir_master_ring_frames = parsed.master_ring;
    song->eir_scope_ring_frames = parsed.scope_ring;
    song->eir_cost_avg_kwork_per_sec = parsed.cost_avg;
    song->eir_cost_peak_kwork_per_sec = parsed.cost_peak;
    song->eir_cost_par_pct = parsed.cost_par_pct;
    return 1;
}

static int trak_order_list_valid(const uint8_t* ol, uint64_t ol_bytes, uint32_t pattern_count) {
    if (ol_bytes == 0)
        return 1;
    if (pattern_count == 0)
        return 0;
    for (uint64_t i = 0; i < ol_bytes; i++) {
        if (ol[i] >= pattern_count)
            return 0;
    }
    return 1;
}

static void apply_trak_section(EmSong* song, uint8_t* tsec, const EmTrakHeader* th, uint64_t ol_bytes) {
    const uint8_t* ol = tsec + sizeof(EmTrakHeader);
    song->trak_section = tsec;
    song->tracker.track_count = th->track_count;
    song->tracker.order_len = th->order_len;
    song->tracker.pattern_size = th->pattern_size;
    song->tracker.pattern_count = th->pattern_count;
    song->tracker.samples_per_tick = th->samples_per_tick;
    song->tracker.sample_rate = th->sample_rate;
    song->tracker.order_list = ol;
    song->tracker.rows = (const EmTrakRow*)(ol + ol_bytes);
    song->has_tracker = 1;
}

// TRAK — decoded tracker model (optional). Validated against the section's own
// header so a truncated/garbage section is rejected rather than yielding
// out-of-bounds pointers. On any failure the song simply has no tracker.
static void load_trak_section(EmSong* song, const uint8_t* d, uint64_t* total_uncomp) {
    uint32_t trak_size = 0;
    uint8_t* tsec = sect_materialize(d, EMBER_SECT_TRAK, &trak_size, total_uncomp);
    if (!tsec || trak_size < sizeof(EmTrakHeader)) {
        free(tsec);
        return;
    }
    const EmTrakHeader* th = (const EmTrakHeader*)tsec;
    // Overflow-safe budget subtraction: products are uint32_t*uint32_t so they
    // never overflow uint64_t; dividing remaining budget avoids row-scaling wrap.
    uint64_t avail = (uint64_t)trak_size - sizeof(EmTrakHeader);
    uint64_t ol_bytes = (uint64_t)th->track_count * th->order_len;
    uint64_t row_count = (uint64_t)th->pattern_count * th->pattern_size;
    int fits = ol_bytes <= avail && row_count <= (avail - ol_bytes) / sizeof(EmTrakRow);
    const uint8_t* ol = tsec + sizeof(EmTrakHeader);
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

typedef struct {
    uint64_t off;
    uint64_t avail;
    int ok;
} TrkxBudget;

static uint64_t trkx_take_items(TrkxBudget* b, uint64_t count, uint64_t elem_size) {
    if (!b->ok || count > b->avail / elem_size) {
        b->ok = 0;
        return 0;
    }
    uint64_t start = b->off;
    uint64_t bytes = count * elem_size;
    b->off += bytes;
    b->avail -= bytes;
    return start;
}

static int trkx_header_valid(const EmTrkxHeader* xh, uint32_t trkx_size, uint32_t track_count) {
    if (xh->header_size < EMBER_TRKX_HEADER_SIZE_V1 || xh->header_size > trkx_size)
        return 0;
    if ((xh->header_size & 3u) != 0u)
        return 0;
    return xh->track_count == track_count && xh->flags == 0u;
}

static const uint8_t* trkx_take_plane(TrkxBudget* b, const uint8_t* base, uint32_t planes, uint32_t flag,
                                      uint64_t count, uint64_t elem_size) {
    if (!(planes & flag))
        return NULL;
    uint64_t off = trkx_take_items(b, count, elem_size);
    return b->ok ? (base + off) : NULL;
}

typedef struct {
    const uint32_t* track_flags;
    const uint8_t* vol;
    const uint8_t* inst;
    const EmTrakFx* fx;
} TrkxPlanes;

static void apply_trkx_section(EmSong* song, uint8_t* xsec, uint32_t present_planes, const TrkxPlanes* p) {
    song->trkx_section = xsec;
    song->tracker.present_planes = present_planes & EMBER_TRKX_PLANES_KNOWN;
    song->tracker.track_flags = p->track_flags;
    song->tracker.vol = p->vol;
    song->tracker.inst = p->inst;
    song->tracker.fx = p->fx;
}

// TRKX — optional extended tracker metadata & planar streams (only valid when
// TRAK loaded). Validated with overflow-safe budget subtraction;
// on any error TRKX is ignored while TRAK remains usable.
static void load_trkx_section(EmSong* song, const uint8_t* d, uint64_t* total_uncomp) {
    if (!song->has_tracker)
        return;
    uint32_t trkx_size = 0;
    uint8_t* xsec = sect_materialize(d, EMBER_SECT_TRKX, &trkx_size, total_uncomp);
    if (!xsec)
        return;
    if (trkx_size < EMBER_TRKX_HEADER_SIZE_V1) {
        ember_logf(EMBER_LOG_ERROR, "Ember: TRKX section too small (size %u), ignoring", trkx_size);
        free(xsec);
        return;
    }

    EmTrkxHeader xh;
    memcpy(&xh, xsec, sizeof(xh));
    int hdr_ok = trkx_header_valid(&xh, trkx_size, song->tracker.track_count);
    TrkxBudget b = {
        .off = xh.header_size,
        .avail = hdr_ok ? ((uint64_t)trkx_size - xh.header_size) : 0u,
        .ok = hdr_ok,
    };

    uint64_t row_count = (uint64_t)song->tracker.pattern_count * song->tracker.pattern_size;
    uint64_t tf_off = trkx_take_items(&b, xh.track_count, sizeof(uint32_t));
    TrkxPlanes planes = {
        .track_flags = (const uint32_t*)(xsec + tf_off),
        .vol = trkx_take_plane(&b, xsec, xh.present_planes, EMBER_TRKX_PLANE_VOL, row_count, 1u),
        .inst = trkx_take_plane(&b, xsec, xh.present_planes, EMBER_TRKX_PLANE_INST, row_count, 1u),
        .fx = (const EmTrakFx*)trkx_take_plane(&b, xsec, xh.present_planes, EMBER_TRKX_PLANE_FX, row_count,
                                               sizeof(EmTrakFx)),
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

static EmLoadStatus parse_ember_buffer(EmSong* song, const uint8_t* d, int32_t size) {
    if (validate_header_and_sections(d, size) != 0)
        return EMBER_LOAD_ERROR;

    EmFileHeader hdr;
    memcpy(&hdr, d, sizeof(hdr));
    uint64_t total_uncomp = 0;
    load_info_section(song, d, hdr.version, &total_uncomp);
    load_meta_section(song, d);
    load_musc_section(song, d, &total_uncomp);
    if (load_pdat_section(song, d, hdr.version, &total_uncomp) != 0)
        return EMBER_LOAD_ERROR;

    int eir_ok = load_eir_section(song, d, &total_uncomp);
    load_trak_section(song, d, &total_uncomp);
    load_trkx_section(song, d, &total_uncomp);
    return eir_ok ? EMBER_LOAD_OK : EMBER_LOAD_UNRUNNABLE;
}

static EmLoadResult finish_song_load(EmSong* song, const uint8_t* buf, int32_t size) {
    EmLoadStatus rc = parse_ember_buffer(song, buf, size);
    if (rc == EMBER_LOAD_ERROR) {
        ember_free(song);
        return (EmLoadResult) { EMBER_LOAD_ERROR, NULL };
    }
    free(song->file_data);
    song->file_data = NULL;
    return (EmLoadResult) { rc, song };
}

EmLoadResult ember_load(const char* path) {
    EmLoadResult fail_res = { EMBER_LOAD_ERROR, NULL };
    if (!path)
        return fail_res;

    EmSong* song = (EmSong*)calloc(1, sizeof(EmSong));
    if (!song)
        return fail_res;

    if (read_file_bytes(song, path) != 0) {
        ember_free(song);
        return fail_res;
    }
    return finish_song_load(song, song->file_data, song->file_size);
}

EmLoadResult ember_load_memory(const void* data, uint64_t size) {
    EmLoadResult fail_res = { EMBER_LOAD_ERROR, NULL };
    if ((!data && size != 0) || size > 0x7fffffffu) {
        ember_logf(EMBER_LOG_ERROR, "Ember: invalid memory image (%llu bytes)", (unsigned long long)size);
        return fail_res;
    }

    EmSong* song = (EmSong*)calloc(1, sizeof(EmSong));
    if (!song)
        return fail_res;

    static const uint8_t k_empty_sentinel = 0;
    const uint8_t* buf = (size != 0) ? (const uint8_t*)data : &k_empty_sentinel;
    song->file_size = (int32_t)size;
    return finish_song_load(song, buf, (int32_t)size);
}

void ember_free(EmSong* song) {
    if (!song)
        return;
    free(song->info_buf);
    free(song->pdat_chunks);
    free(song->pdat_section);
    free(song->eir_section);
    free(song->trak_section);
    free(song->trkx_section);
    free(song->file_data);
    free(song);
}

EmSongInfo ember_song_info(const EmSong* song) {
    if (!song) {
        EmSongInfo empty = { .title = "", .author = "", .comment = "" };
        return empty;
    }
    bool has_rg = (song->music_flags & EMBER_MUSIC_HAS_REPLAYGAIN) != 0u;
    EmSongInfo info = {
        .title = song->title ? song->title : "",
        .author = song->author ? song->author : "",
        .comment = song->comment ? song->comment : "",
        .generator_id = song->meta.generator_id,
        .sample_rate = song->meta.sample_rate,
        .total_samples = song->meta.total_samples,
        .num_channels = song->meta.num_channels,
        .file_size = (song->file_size > 0) ? (uint32_t)song->file_size : 0u,
        .has_tracker = song->has_tracker != 0,
        .bpm = song->music_bpm,
        .key = song->music_key,
        .musical_flags = song->music_flags,
        .replaygain_db = has_rg ? ((float)song->music_rg_db_x100 / 100.0f) : 0.0f,
        .replaygain_peak = has_rg ? ((float)song->music_rg_peak_x1000000 / 1000000.0f) : 0.0f,
    };
    return info;
}

EmSongCost ember_song_cost(const EmSong* song) {
    if (!song) {
        EmSongCost empty = { 0 };
        return empty;
    }
    EmSongCost cost = {
        .cost_avg_kwork_per_sec = song->eir_cost_avg_kwork_per_sec,
        .cost_peak_kwork_per_sec = song->eir_cost_peak_kwork_per_sec,
        .cost_par_pct = song->eir_cost_par_pct,
    };
    return cost;
}

const EmTracker* ember_song_tracker(const EmSong* song) {
    if (!song || !song->has_tracker)
        return NULL;
    return &song->tracker;
}

EmTrackerPos ember_tracker_position(const EmSong* song, uint32_t sample) {
    EmTrackerPos pos = { 0, 0 };
    if (!song || !song->has_tracker)
        return pos;
    uint32_t spt = song->tracker.samples_per_tick;
    uint32_t psize = song->tracker.pattern_size;
    if (spt == 0 || psize == 0)
        return pos;
    uint32_t tick = sample / spt;
    pos.order_pos = tick / psize;
    pos.row = tick % psize;
    return pos;
}
