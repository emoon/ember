// test_ember_player_api.c — self-contained public API tests for libember:
// ember_load_memory() (aligned & unaligned), ember_song_info(),
// ember_song_tracker(), ember_tracker_position(), mono->stereo upmix (float32
// and int16), non-progressive whole-song isolation, caps.gmdls_size, log
// callbacks, pre-cancel render_all, playback + seek, and UTF-8 paths.

#if !defined(_WIN32) && !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "eir_test_builder.h"
#include "ember_format.h"
#include <ember/ember.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <wchar.h>
#include <windows.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

static int g_fails = 0;

#define CHECK(cond, ...)                                           \
    do {                                                           \
        if (!(cond)) {                                             \
            fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);                          \
            fprintf(stderr, "\n");                                 \
            g_fails++;                                             \
        }                                                          \
    } while (0)

typedef struct {
    int count;
    EmLogLevel last_level;
    char last_msg[256];
} LogCapture;

static void capture_log_cb(EmLogLevel level, const char* msg, void* ud) {
    LogCapture* cap = (LogCapture*)ud;
    cap->count++;
    cap->last_level = level;
    snprintf(cap->last_msg, sizeof(cap->last_msg), "%s", msg ? msg : "");
}

static const int16_t k_mono_i16_samples[16] = {
    -32768, -24576, -16384, -8192, -4096, -1024, -1, 0, 1, 1024, 4096, 8192, 16384, 24576, 30000, 32767,
};

static float mono_f32_expected(uint32_t frame) {
    return ((float)((int)frame - 7)) * 0.125f;
}

static float mono_i16_expected(uint32_t frame) {
    return (float)k_mono_i16_samples[frame] * (1.0f / 32768.0f);
}

typedef struct {
    uint8_t* data;
    size_t size;
} EmrImage;

typedef struct {
    int include_eir;
    int include_trak;
    uint32_t num_channels;
    uint32_t output_sample_size; // 0 defaults to 4 (float32); 2 = int16
    int no_host_commit;          // 1 = whole-song non-HOST_COMMIT with mid-render cursor advance
    uint32_t gmdls_size;
} TestEmrSpec;

static void emit_test_mono_f32_samples(FnB* f) {
    for (uint32_t i = 0; i < 16u; i++) {
        float v = mono_f32_expected(i);
        uint32_t bits = 0;
        memcpy(&bits, &v, sizeof(bits));
        em_mov_imm_i(f, EIR_T_I32, 1, (int32_t)bits);
        em_store(f, EIR_T_I32, 1, 1, 0, (int64_t)(i * 4u));
    }
}

static void emit_test_mono_i16_samples(FnB* f) {
    for (uint32_t i = 0; i < 16u; i++) {
        em_mov_imm_i(f, EIR_T_I16, 1, k_mono_i16_samples[i]);
        em_store(f, EIR_T_I16, 1, 1, 0, (int64_t)(i * 2u));
    }
}

static void emit_test_stereo_f32_samples(FnB* f, uint32_t num_channels) {
    em_mov_imm_i(f, EIR_T_I32, 1, 0x3e800000);
    em_mov_imm_i(f, EIR_T_I32, 2, (int32_t)0xbe800000u);
    for (uint32_t i = 0; i < 16u; i++) {
        for (uint32_t ch = 0; ch < num_channels; ch++) {
            uint32_t reg = (ch & 1u) ? 2u : 1u;
            int64_t off = (int64_t)((i * num_channels + ch) * 4u);
            em_store(f, EIR_T_I32, reg, 1, 0, off);
        }
    }
}

static void emit_host_commit_split(FnB* f) {
    em_mov_imm_i(f, EIR_T_I32, 3, 8);
    unsigned arg_slots[1] = { 3 };
    em_call_runtime(f, EIR_INTRIN_HOST_COMMIT, 0, 0, 4, arg_slots, 1);
    em_call_runtime(f, EIR_INTRIN_HOST_COMMIT, 0, 0, 4, arg_slots, 1);
    em_ret_void(f);
}

static void emit_non_commit_cursor_and_delay(FnB* f, uint32_t total_bytes) {
    // Advance cursor_va (0x1f004) past all 16 frames mid-render, then run a
    // scratch memset loop (25k * 4 KiB) to open a sub-ms..few-ms polling window
    // on both x64 JIT (rep stosb) and the C interpreter.
    em_mov_imm_i(f, EIR_T_I32, 2, 0x1f004);
    em_mov_imm_i(f, EIR_T_I32, 3, (int32_t)(0x10000u + total_bytes));
    em_store(f, EIR_T_I32, 3, 1, 2, 0);
    em_mov_imm_i(f, EIR_T_I32, 4, 25000);
    em_br(f, 1u);
    // BB1: scratch memset loop.
    em_memset(f, 1, 0, 0x4000, 0, 4096u);
    em_val2_ri(f, EIR_OP_SUB, EIR_T_I32, EIR_T_I32, 4, 4, 1);
    em_br_cmp_i(f, EIR_T_I32, EIR_ICMP_NE, 4, 1, 0, 0, 1u, 2u);
    // BB2: finish.
    em_ret_void(f);
}

static size_t build_test_eir_payload(uint8_t* out, size_t out_cap, const TestEmrSpec* spec, uint32_t nch,
                                     uint32_t sample_sz) {
    ModB mb;
    mb_init(&mb);
    uint32_t s0 = mb_sig(&mb, NULL, 0, NULL, 0);

    uint32_t bbs = spec->no_host_commit ? 3u : 1u;
    FnB* f = mb_fn(&mb, s0, bbs, 5, 0);
    em_mov_imm_i(f, EIR_T_I32, 0, 0x10000);
    if (nch == 1u && sample_sz == 2u) {
        emit_test_mono_i16_samples(f);
    } else if (nch == 1u) {
        emit_test_mono_f32_samples(f);
    } else {
        emit_test_stereo_f32_samples(f, nch);
    }
    if (spec->no_host_commit) {
        emit_non_commit_cursor_and_delay(f, 16u * nch * sample_sz);
    } else {
        emit_host_commit_split(f);
    }

    Buf raw = mb_finish(&mb);
    mb_free(&mb);

    size_t n = (raw.len <= out_cap) ? raw.len : 0;
    if (n > 0) {
        memcpy(out, raw.data, n);
    }
    buf_free(&raw);
    return n;
}

static size_t build_test_trak_section(uint8_t* out, size_t out_cap) {
    EmTrakHeader th = {
        .track_count = 2u,
        .order_len = 2u,
        .pattern_size = 4u,
        .pattern_count = 1u,
        .samples_per_tick = 4u,
        .sample_rate = 44100u,
    };
    const uint8_t order[4] = { 0u, 0u, 0u, 0u };
    const EmTrakRow rows[4] = {
        { 60u, EMBER_TRAK_NOTE },
        { 0u, EMBER_TRAK_HOLD },
        { 64u, EMBER_TRAK_NOTE },
        { 0u, EMBER_TRAK_OFF },
    };
    size_t need = sizeof(th) + sizeof(order) + sizeof(rows);
    if (need > out_cap) {
        return 0;
    }
    memcpy(out, &th, sizeof(th));
    memcpy(out + sizeof(th), order, sizeof(order));
    memcpy(out + sizeof(th) + sizeof(order), rows, sizeof(rows));
    return need;
}

static void init_section_entry(EmSectionEntry* se, uint32_t type, size_t off, size_t sz) {
    se->type = type;
    se->offset = (uint32_t)off;
    se->size = (uint32_t)sz;
    se->compression = EMBER_COMP_NONE;
    se->uncompressed_size = (uint32_t)sz;
}

static EmEirHeader make_test_eir_header(const TestEmrSpec* spec) {
    EmEirHeader eh;
    memset(&eh, 0, sizeof(eh));
    eh.header_size = (uint32_t)sizeof(eh);
    eh.flat_base_va = 0x10000;
    eh.flat_region_size = 0x10000;
    eh.output_va = 0x10000;
    eh.initial_esp = 0x1f000;
    eh.cursor_va = 0x1f004;
    eh.flags
        = spec->no_host_commit ? EMBER_EIR_FLAG_PROGRESSIVE : (EMBER_EIR_FLAG_PROGRESSIVE | EMBER_EIR_FLAG_HOST_COMMIT);
    eh.master_ring_frames = spec->no_host_commit ? 0u : 64u;
    if (spec->gmdls_size > 0) {
        eh.gmdls_va = 0x18000;
        eh.gmdls_size = spec->gmdls_size;
    }
    return eh;
}

static EmMeta make_test_meta(uint32_t nch, uint32_t sample_sz) {
    EmMeta meta;
    memset(&meta, 0, sizeof(meta));
    meta.generator_id = EMBER_GEN_4KLANG;
    meta.sample_rate = 44100;
    meta.total_samples = 16;
    meta.num_channels = nch;
    meta.output_sample_size = sample_sz;
    return meta;
}

static size_t build_test_info_section(uint8_t* dst, const char* title, const char* author, const char* comment) {
    uint16_t tlen = (uint16_t)strlen(title);
    uint16_t alen = (uint16_t)strlen(author);
    uint16_t clen = (uint16_t)strlen(comment);
    EmInfoHeader hdr = { tlen, alen, clen };
    size_t pos = 0;
    memcpy(dst + pos, &hdr, sizeof(hdr));
    pos += sizeof(hdr);
    if (tlen > 0) {
        memcpy(dst + pos, title, tlen);
        pos += tlen;
    }
    if (alen > 0) {
        memcpy(dst + pos, author, alen);
        pos += alen;
    }
    if (clen > 0) {
        memcpy(dst + pos, comment, clen);
        pos += clen;
    }
    return pos;
}

static void write_section_bytes(uint8_t* dst, size_t off, const void* src, size_t sz) {
    if (sz > 0) {
        memcpy(dst + off, src, sz);
    }
}

static uint32_t spec_or_default(uint32_t v, uint32_t def) {
    return v ? v : def;
}

static EmrImage build_test_emr_spec(const TestEmrSpec* spec) {
    EmrImage img = { 0 };
    uint32_t nch = spec_or_default(spec->num_channels, 2u);
    uint32_t sample_sz = spec_or_default(spec->output_sample_size, 4u);
    uint8_t eir_pay[4096];
    size_t eir_pay_sz = spec->include_eir ? build_test_eir_payload(eir_pay, sizeof(eir_pay), spec, nch, sample_sz) : 0;
    uint8_t trak_buf[128];
    size_t trak_sz = spec->include_trak ? build_test_trak_section(trak_buf, sizeof(trak_buf)) : 0;

    uint8_t info_buf[256];
    size_t info_sz = build_test_info_section(info_buf, "Unit Test Song", "Ember", "");
    EmMeta meta = make_test_meta(nch, sample_sz);
    EmEirHeader eh = make_test_eir_header(spec);

    uint16_t nsect = (uint16_t)(2u + (spec->include_eir ? 1u : 0u) + (spec->include_trak ? 1u : 0u));
    size_t info_off = sizeof(EmFileHeader) + nsect * sizeof(EmSectionEntry);
    size_t meta_off = info_off + info_sz;
    size_t eir_off = meta_off + sizeof(meta);
    size_t eir_sec_sz = spec->include_eir ? (sizeof(eh) + eir_pay_sz) : 0;
    size_t trak_off = eir_off + eir_sec_sz;
    size_t total = trak_off + trak_sz;

    uint8_t* buf = (uint8_t*)calloc(1, total);
    if (!buf) {
        return img;
    }

    EmFileHeader fh = { EMBER_MAGIC, EMBER_VERSION, 0, nsect };
    EmSectionEntry sects[4];
    memset(sects, 0, sizeof(sects));
    uint16_t si = 0;
    init_section_entry(&sects[si++], EMBER_SECT_INFO, info_off, info_sz);
    init_section_entry(&sects[si++], EMBER_SECT_META, meta_off, sizeof(meta));
    if (spec->include_eir) {
        init_section_entry(&sects[si++], EMBER_SECT_EIR, eir_off, eir_sec_sz);
    }
    if (spec->include_trak) {
        init_section_entry(&sects[si++], EMBER_SECT_TRAK, trak_off, trak_sz);
    }

    memcpy(buf, &fh, sizeof(fh));
    memcpy(buf + sizeof(fh), sects, nsect * sizeof(EmSectionEntry));
    memcpy(buf + info_off, info_buf, info_sz);
    memcpy(buf + meta_off, &meta, sizeof(meta));
    write_section_bytes(buf, eir_off, &eh, spec->include_eir ? sizeof(eh) : 0);
    write_section_bytes(buf, eir_off + sizeof(eh), eir_pay, eir_pay_sz);
    write_section_bytes(buf, trak_off, trak_buf, trak_sz);

    img.data = buf;
    img.size = total;
    return img;
}

static EmrImage build_test_emr(int include_eir) {
    TestEmrSpec spec = { .include_eir = include_eir, .include_trak = 0, .num_channels = 2u, .gmdls_size = 0u };
    return build_test_emr_spec(&spec);
}

static void test_load_memory_errors(void) {
    EmLoadResult r1 = ember_load_memory(NULL, 16);
    CHECK(r1.status == EMBER_LOAD_ERROR && r1.song == NULL, "NULL data with non-zero size must error");

    EmLoadResult r2 = ember_load_memory("", 0);
    CHECK(r2.status == EMBER_LOAD_ERROR && r2.song == NULL, "empty buffer must error");

    uint8_t bad_magic[16] = { 'B', 'A', 'D', '!', 5, 0, 0, 0 };
    EmLoadResult r3 = ember_load_memory(bad_magic, sizeof(bad_magic));
    CHECK(r3.status == EMBER_LOAD_ERROR && r3.song == NULL, "bad magic must error");

    ember_free(NULL);
}

static void test_load_memory_unrunnable(void) {
    EmrImage meta_only = build_test_emr(0);
    CHECK(meta_only.data != NULL, "build_test_emr(0) allocated");
    if (!meta_only.data) {
        return;
    }
    EmLoadResult res = ember_load_memory(meta_only.data, meta_only.size);
    CHECK(res.status == EMBER_LOAD_UNRUNNABLE && res.song != NULL,
          "missing EIR must return EMBER_LOAD_UNRUNNABLE (got %d)", (int)res.status);
    if (res.song) {
        EmSongInfo info = ember_song_info(res.song);
        CHECK(strcmp(info.title, "Unit Test Song") == 0, "INFO title preserved on UNRUNNABLE");
        CHECK(strcmp(info.author, "Ember") == 0, "INFO author preserved on UNRUNNABLE");
        CHECK(info.sample_rate == 44100, "META sample_rate preserved on UNRUNNABLE");
        CHECK(ember_song_tracker(res.song) == NULL, "no tracker on minimal test song");
        CHECK(ember_player_create(res.song) == NULL, "player_create rejects UNRUNNABLE song");
        ember_free(res.song);
    }
    free(meta_only.data);
}

static void verify_tracker_and_caps(const EmSong* song) {
    EmSongInfo info = ember_song_info(song);
    CHECK(info.has_tracker, "EmSongInfo.has_tracker true on TRAK-bearing song");
    const EmTracker* trk = ember_song_tracker(song);
    CHECK(trk != NULL, "ember_song_tracker returned non-NULL");
    if (trk) {
        CHECK(trk->track_count == 2u && trk->order_len == 2u && trk->pattern_size == 4u, "tracker dimensions");
        CHECK(trk->rows[0].kind == EMBER_TRAK_NOTE && trk->rows[0].note == 60u, "tracker row 0 note");
        CHECK(ember_tracker_track_flags(trk, 0u) == EMBER_TRAK_CH_NOTE, "default track_flags CH_NOTE");
        CHECK(ember_tracker_track_flags(trk, 2u) == 0u, "out-of-range track_flags returns 0");
    }

    EmTrackerPos p0 = ember_tracker_position(song, 8u);
    CHECK(p0.order_pos == 0u && p0.row == 2u, "position at sample 8 == {0, 2}");
    // Past song's 2-order * 4-row * 4-spt = 32-sample span: order_pos >= order_len.
    EmTrackerPos past = ember_tracker_position(song, 40u);
    CHECK(past.order_pos == 2u && past.row == 2u, "past-end position advances past order_len");

    EmPlayer* player = ember_player_create(song);
    CHECK(player != NULL, "player_create succeeded with gmdls_size");
    if (player) {
        EmPlaybackCaps caps = ember_player_caps(player);
        CHECK(caps.needs_gmdls && caps.gmdls_size == 256u, "caps exposes exact gmdls_size");
        ember_player_destroy(player);
    }
}

static void test_unaligned_memory_and_tracker_accessors(void) {
    TestEmrSpec spec = { .include_eir = 1, .include_trak = 1, .num_channels = 2u, .gmdls_size = 256u };
    EmrImage img = build_test_emr_spec(&spec);
    CHECK(img.data != NULL, "build_test_emr_spec allocated");
    if (!img.data) {
        return;
    }

    // Offset by 1 byte to exercise unaligned ember_load_memory().
    uint8_t* unaligned = (uint8_t*)malloc(img.size + 1u);
    CHECK(unaligned != NULL, "unaligned buffer allocated");
    if (!unaligned) {
        free(img.data);
        return;
    }
    unaligned[0] = 0xAAu;
    memcpy(unaligned + 1u, img.data, img.size);
    free(img.data);

    EmLoadResult res = ember_load_memory(unaligned + 1u, img.size);
    free(unaligned);

    CHECK(res.status == EMBER_LOAD_OK && res.song != NULL, "unaligned ember_load_memory succeeded");
    if (res.song) {
        verify_tracker_and_caps(res.song);
        ember_free(res.song);
    }
}

static void check_stereo_ramp(const float* buf, uint32_t start_frame, uint32_t count, float (*expected_fn)(uint32_t),
                              const char* label) {
    for (uint32_t i = 0; i < count; i++) {
        float exp = expected_fn(start_frame + i);
        CHECK(fabsf(buf[i * 2u] - exp) < 1e-6f && fabsf(buf[i * 2u + 1u] - exp) < 1e-6f,
              "%s frame %u expected (%f, %f), got (%f, %f)", label, start_frame + i, exp, exp, buf[i * 2u],
              buf[i * 2u + 1u]);
    }
}

static void verify_mono_player_stereo_output(EmPlayer* player, float (*expected_fn)(uint32_t), const char* label) {
    float out[16 * 2 + 4];
    for (int i = 0; i < 16 * 2 + 4; i++) {
        out[i] = 9.0f;
    }
    CHECK(ember_player_render_all(player, out) == 0, "%s: render_all succeeded", label);
    check_stereo_ramp(out, 0u, 16u, expected_fn, label);
    CHECK(out[16 * 2] == 9.0f && out[16 * 2 + 3] == 9.0f, "%s: sentinel guard untouched past 16*2 floats", label);

    // Partial read at non-zero offset with immediate sentinel guard.
    float partial[5 * 2 + 2];
    for (int i = 0; i < 5 * 2 + 2; i++) {
        partial[i] = 7.0f;
    }
    CHECK(ember_player_read(player, 3u, 5u, partial) == 5u, "%s: partial read(3, 5) returned 5", label);
    check_stereo_ramp(partial, 3u, 5u, expected_fn, label);
    CHECK(partial[5 * 2] == 7.0f && partial[5 * 2 + 1] == 7.0f, "%s: partial read sentinel untouched", label);

    // Master scope ending at frame 10 (frames 5..10 = 6 frames).
    float scope[6 * 2 + 2];
    for (int i = 0; i < 6 * 2 + 2; i++) {
        scope[i] = 5.0f;
    }
    CHECK(ember_player_master_scope(player, 10u, 6u, scope) == 6u, "%s: master_scope(10, 6) returned 6", label);
    check_stereo_ramp(scope, 5u, 6u, expected_fn, label);
    CHECK(scope[6 * 2] == 5.0f && scope[6 * 2 + 1] == 5.0f, "%s: master_scope sentinel untouched", label);
}

static void run_mono_upmix_case(uint32_t sample_sz, float (*expected_fn)(uint32_t), const char* label) {
    TestEmrSpec spec = { .include_eir = 1, .num_channels = 1u, .output_sample_size = sample_sz };
    EmrImage img = build_test_emr_spec(&spec);
    CHECK(img.data != NULL, "%s: emr allocated", label);
    if (!img.data) {
        return;
    }
    EmLoadResult loaded = ember_load_memory(img.data, img.size);
    free(img.data);
    CHECK(loaded.status == EMBER_LOAD_OK && loaded.song != NULL, "%s: song loaded", label);
    if (!loaded.song) {
        return;
    }
    CHECK(ember_song_info(loaded.song).num_channels == 1u, "%s: EmSongInfo.num_channels == 1", label);
    EmPlayer* player = ember_player_create(loaded.song);
    CHECK(player != NULL, "%s: player created", label);
    if (player) {
        verify_mono_player_stereo_output(player, expected_fn, label);
        ember_player_destroy(player);
    }
    ember_free(loaded.song);
}

static uint32_t poll_non_progressive_mid_render(EmPlayer* player) {
    uint32_t mid_polls = 0;
    float probe[16 * 2];
    while (!ember_player_is_done(player)) {
        uint32_t avail = ember_player_frames_available(player);
        uint32_t rd = ember_player_read(player, 0u, 16u, probe);
        uint32_t sc = ember_player_master_scope(player, 15u, 16u, probe);
        if (!ember_player_is_done(player)) {
            CHECK(avail == 0u && rd == 0u && sc == 0u,
                  "non-progressive must expose 0 frames before render_done (avail=%u rd=%u sc=%u)", avail, rd, sc);
            mid_polls++;
        }
    }
    return mid_polls;
}

static uint32_t run_non_progressive_attempt(const EmSong* song) {
    EmPlayer* player = ember_player_create(song);
    CHECK(player != NULL, "non-progressive player created");
    if (!player) {
        return 0u;
    }
    EmPlaybackCaps caps = ember_player_caps(player);
    CHECK(!caps.is_progressive && caps.master_ring_frames == 0u,
          "non-HOST_COMMIT song must report is_progressive=false and ring=0");
    int32_t start_rc = ember_player_start(player);
    CHECK(start_rc == 0, "non-progressive start succeeded");
    uint32_t mid_polls = 0;
    if (start_rc == 0) {
        mid_polls = poll_non_progressive_mid_render(player);

        // Read all frames directly after is_done() without calling join() first.
        float out[16 * 2 + 2];
        out[16 * 2] = 3.0f;
        out[16 * 2 + 1] = 3.0f;
        CHECK(ember_player_frames_available(player) == 16u, "non-progressive exposes all 16 frames after done");
        CHECK(ember_player_read(player, 0u, 16u, out) == 16u, "non-progressive read after done returned 16");
        check_stereo_ramp(out, 0u, 16u, mono_i16_expected, "non-progressive mono i16");
        CHECK(out[16 * 2] == 3.0f && out[16 * 2 + 1] == 3.0f, "non-progressive sentinel untouched");
    }
    ember_player_destroy(player);
    return mid_polls;
}

static void check_non_progressive_isolation(void) {
    TestEmrSpec spec = {
        .include_eir = 1,
        .num_channels = 1u,
        .output_sample_size = 2u,
        .no_host_commit = 1,
    };
    EmrImage img = build_test_emr_spec(&spec);
    CHECK(img.data != NULL, "non-progressive emr allocated");
    if (!img.data) {
        return;
    }
    EmLoadResult loaded = ember_load_memory(img.data, img.size);
    free(img.data);
    CHECK(loaded.status == EMBER_LOAD_OK && loaded.song != NULL, "non-progressive song loaded");
    if (!loaded.song) {
        return;
    }
    // Retry bounded times in case heavy host load finishes the worker before
    // the caller gets scheduled on a single attempt.
    uint32_t mid_polls = 0;
    for (int attempt = 0; attempt < 8 && mid_polls == 0u; attempt++) {
        mid_polls = run_non_progressive_attempt(loaded.song);
    }
    CHECK(mid_polls > 0u, "observed worker in flight before completion across bounded retries");
    ember_free(loaded.song);
}

static void check_reject_3ch_song(void) {
    TestEmrSpec bad_spec = { .include_eir = 1, .include_trak = 0, .num_channels = 3u, .gmdls_size = 0u };
    EmrImage bad_img = build_test_emr_spec(&bad_spec);
    CHECK(bad_img.data != NULL, "3ch emr allocated");
    if (!bad_img.data) {
        return;
    }
    EmLoadResult bad_loaded = ember_load_memory(bad_img.data, bad_img.size);
    free(bad_img.data);
    CHECK(bad_loaded.song != NULL, "3ch song loads with ignored META");
    if (bad_loaded.song) {
        CHECK(ember_song_info(bad_loaded.song).num_channels == 0u, "3ch META rejected (num_channels == 0)");
        CHECK(ember_player_create(bad_loaded.song) == NULL, "3ch song rejected by ember_player_create()");
        ember_free(bad_loaded.song);
    }
}

static void check_mono_upmix_and_channel_bounds(void) {
    run_mono_upmix_case(4u, mono_f32_expected, "mono f32");
    run_mono_upmix_case(2u, mono_i16_expected, "mono i16");
    check_non_progressive_isolation();
    check_reject_3ch_song();
}

static void check_render_and_seek(const EmSong* song) {
    EmPlayer* player = ember_player_create(song);
    CHECK(player != NULL, "ember_player_create succeeded");
    if (!player) {
        return;
    }
    EmPlaybackCaps caps = ember_player_caps(player);
    CHECK(caps.is_progressive, "caps is_progressive");
    CHECK(caps.total_samples == 16 && caps.master_ring_frames == 64, "caps samples & ring");

    float out[32] = { 0 };
    CHECK(ember_player_render_all(player, out) == 0, "ember_player_render_all returned 0");
    for (int i = 0; i < 16; i++) {
        CHECK(fabsf(out[i * 2] - 0.25f) < 1e-6f, "frame %d L == 0.25 (got %f)", i, out[i * 2]);
        CHECK(fabsf(out[i * 2 + 1] - (-0.25f)) < 1e-6f, "frame %d R == -0.25 (got %f)", i, out[i * 2 + 1]);
    }

    CHECK(ember_player_seek(player, 4) == 0, "seek(4) succeeded");
    float seek_out[8] = { 0 };
    CHECK(ember_player_read(player, 4, 4, seek_out) == 4, "read after seek returned 4 frames");
    CHECK(fabsf(seek_out[0] - 0.25f) < 1e-6f && fabsf(seek_out[1] - (-0.25f)) < 1e-6f, "seek sample exact");
    ember_player_destroy(player);
}

static void check_precancel_render_all(const EmSong* song) {
    EmPlayer* cancelled_player = ember_player_create(song);
    CHECK(cancelled_player != NULL, "second ember_player_create succeeded");
    if (!cancelled_player) {
        return;
    }
    ember_player_cancel(cancelled_player);
    float out[32] = { 0 };
    int32_t rrc = ember_player_render_all(cancelled_player, out);
    CHECK(rrc == EMBER_PLAYER_CANCELLED, "pre-cancelled render_all must return EMBER_PLAYER_CANCELLED (got %d)", rrc);
    ember_player_destroy(cancelled_player);
}

static void test_playback_and_precancel(void) {
    EmrImage img = build_test_emr(1);
    CHECK(img.data != NULL, "build_test_emr(1) allocated");
    if (!img.data) {
        return;
    }

    EmLoadResult loaded = ember_load_memory(img.data, img.size);
    free(img.data);

    CHECK(loaded.status == EMBER_LOAD_OK, "ember_load_memory succeeded (status=%d)", (int)loaded.status);
    if (loaded.status != EMBER_LOAD_OK) {
        ember_free(loaded.song);
        return;
    }

    check_render_and_seek(loaded.song);
    check_precancel_render_all(loaded.song);
    ember_free(loaded.song);
}

static void test_log_callback(void) {
    LogCapture cap = { 0 };
    ember_set_log_callback(capture_log_cb, &cap);
    ember_set_log_level(EMBER_LOG_ERROR);

    (void)ember_load_memory("BAD", 3);
    CHECK(cap.count > 0 && cap.last_level == EMBER_LOG_ERROR, "error routed to log callback");

    cap.count = 0;
    ember_set_log_level(EMBER_LOG_NONE);
    (void)ember_load_memory("BAD", 3);
    CHECK(cap.count == 0, "EMBER_LOG_NONE silences callback");

    ember_set_log_callback(NULL, NULL);
    ember_set_log_level(EMBER_LOG_WARN);
}

#ifdef _WIN32

static int utf8_to_wide_buf(const char* utf8, wchar_t* wbuf, int wcap) {
    return MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8, -1, wbuf, wcap) > 0 ? 0 : -1;
}

static FILE* open_utf8_wb(const char* utf8_path) {
    wchar_t wpath[1024];
    if (utf8_to_wide_buf(utf8_path, wpath, 1024) != 0) {
        return NULL;
    }
    return _wfopen(wpath, L"wb");
}

static void remove_utf8_file(const char* utf8_path) {
    wchar_t wpath[1024];
    if (utf8_to_wide_buf(utf8_path, wpath, 1024) == 0) {
        _wremove(wpath);
    }
}

static int make_utf8_dir(const char* utf8_path) {
    wchar_t wpath[1024];
    if (utf8_to_wide_buf(utf8_path, wpath, 1024) != 0) {
        return -1;
    }
    return CreateDirectoryW(wpath, NULL) ? 0 : -1;
}

static void remove_utf8_dir(const char* utf8_path) {
    wchar_t wpath[1024];
    if (utf8_to_wide_buf(utf8_path, wpath, 1024) == 0) {
        RemoveDirectoryW(wpath);
    }
}

static int try_create_temp_dir_attempt(const wchar_t* wtmp, DWORD pid, DWORD tick, unsigned attempt, char* out,
                                       size_t cap) {
    wchar_t wdir[768];
    int wn = swprintf(wdir, 768, L"%lsember_utf8_%lu_%lu_%u", wtmp, (unsigned long)pid, (unsigned long)tick, attempt);
    if (wn <= 0 || wn >= 768) {
        return -1;
    }
    if (CreateDirectoryW(wdir, NULL)) {
        return WideCharToMultiByte(CP_UTF8, 0, wdir, -1, out, (int)cap, NULL, NULL) > 0 ? 1 : -1;
    }
    return GetLastError() == ERROR_ALREADY_EXISTS ? 0 : -1;
}

static int make_unique_temp_dir(char* out, size_t cap) {
    wchar_t wtmp[512];
    DWORD n = GetTempPathW(512, wtmp);
    if (n == 0 || n >= 512) {
        return -1;
    }
    DWORD pid = GetCurrentProcessId();
    DWORD tick = GetTickCount();
    for (unsigned attempt = 0; attempt < 64u; attempt++) {
        int rc = try_create_temp_dir_attempt(wtmp, pid, tick, attempt, out, cap);
        if (rc != 0) {
            return rc > 0 ? 0 : -1;
        }
    }
    return -1;
}

typedef struct {
    char name[32];
    int had_value;
    wchar_t* saved_w;
} TestEnvGuard;

static void env_guard_save(TestEnvGuard* g, const char* name) {
    memset(g, 0, sizeof(*g));
    snprintf(g->name, sizeof(g->name), "%s", name);
    wchar_t wname[32];
    if (utf8_to_wide_buf(name, wname, 32) != 0) {
        return;
    }
    SetLastError(ERROR_SUCCESS);
    DWORD need = GetEnvironmentVariableW(wname, NULL, 0);
    if (need == 0 && GetLastError() != ERROR_SUCCESS) {
        return;
    }
    g->saved_w = (wchar_t*)calloc(need ? (size_t)need : 1u, sizeof(wchar_t));
    if (!g->saved_w) {
        return;
    }
    if (need > 0) {
        GetEnvironmentVariableW(wname, g->saved_w, need);
    }
    g->had_value = 1;
}

static void env_set_utf8(const char* name, const char* utf8_val) {
    wchar_t wname[32];
    if (utf8_to_wide_buf(name, wname, 32) != 0) {
        return;
    }
    if (!utf8_val) {
        SetEnvironmentVariableW(wname, NULL);
        return;
    }
    int wlen = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8_val, -1, NULL, 0);
    if (wlen <= 0) {
        return;
    }
    wchar_t* wval = (wchar_t*)malloc((size_t)wlen * sizeof(wchar_t));
    if (!wval) {
        return;
    }
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8_val, -1, wval, wlen) > 0) {
        SetEnvironmentVariableW(wname, wval);
    }
    free(wval);
}

static void env_guard_restore(TestEnvGuard* g) {
    wchar_t wname[32];
    if (utf8_to_wide_buf(g->name, wname, 32) == 0) {
        SetEnvironmentVariableW(wname, g->had_value ? g->saved_w : NULL);
    }
    free(g->saved_w);
    g->saved_w = NULL;
}

#else

static FILE* open_utf8_wb(const char* utf8_path) {
    return fopen(utf8_path, "wb");
}

static void remove_utf8_file(const char* utf8_path) {
    remove(utf8_path);
}

static int make_utf8_dir(const char* utf8_path) {
    return mkdir(utf8_path, 0700);
}

static void remove_utf8_dir(const char* utf8_path) {
    rmdir(utf8_path);
}

static int make_unique_temp_dir(char* out, size_t cap) {
    const char* tmp = getenv("TMPDIR");
    if (!tmp || !tmp[0]) {
        tmp = "/tmp";
    }
    int n = snprintf(out, cap, "%s/ember_utf8_XXXXXX", tmp);
    if (n <= 0 || (size_t)n >= cap) {
        return -1;
    }
    return mkdtemp(out) != NULL ? 0 : -1;
}

typedef struct {
    char name[32];
    int had_value;
    char* saved;
} TestEnvGuard;

static void env_guard_save(TestEnvGuard* g, const char* name) {
    memset(g, 0, sizeof(*g));
    snprintf(g->name, sizeof(g->name), "%s", name);
    const char* prev = getenv(name);
    if (!prev) {
        return;
    }
    size_t len = strlen(prev) + 1u;
    g->saved = (char*)malloc(len);
    if (g->saved) {
        memcpy(g->saved, prev, len);
        g->had_value = 1;
    }
}

static void env_set_utf8(const char* name, const char* utf8_val) {
    if (!utf8_val) {
        unsetenv(name);
    } else {
        setenv(name, utf8_val, 1);
    }
}

static void env_guard_restore(TestEnvGuard* g) {
    if (g->had_value && g->saved) {
        setenv(g->name, g->saved, 1);
    } else {
        unsetenv(g->name);
    }
    free(g->saved);
    g->saved = NULL;
}

#endif

static int write_utf8_file(const char* utf8_path, const void* data, size_t size) {
    FILE* f = open_utf8_wb(utf8_path);
    if (!f) {
        return -1;
    }
    int ok = (fwrite(data, 1, size, f) == size);
    fclose(f);
    return ok ? 0 : -1;
}

typedef struct {
    char tmp_dir[512];
    char xdg_sub[640];
    char xdg_dls[768];
    char emr_path[768];
    char dls_path[768];
    int made_tmp;
    int made_sub;
    int wrote_xdg;
    int wrote_emr;
    int wrote_dls;
} Utf8Fixture;

static int setup_utf8_fixture(Utf8Fixture* fx) {
    memset(fx, 0, sizeof(*fx));
    if (make_unique_temp_dir(fx->tmp_dir, sizeof(fx->tmp_dir)) != 0) {
        return -1;
    }
    fx->made_tmp = 1;
    snprintf(fx->xdg_sub, sizeof(fx->xdg_sub), "%s/ember", fx->tmp_dir);
    snprintf(fx->xdg_dls, sizeof(fx->xdg_dls), "%s/ember/gm.dls", fx->tmp_dir);
    // Non-ASCII UTF-8 filenames with both Latin-1 (U+00E9) and non-ACP (U+266A).
    snprintf(fx->emr_path, sizeof(fx->emr_path), "%s/song_\xC3\xA9_\xE2\x99\xAA.emr", fx->tmp_dir);
    snprintf(fx->dls_path, sizeof(fx->dls_path), "%s/bank_\xC3\xA9_\xE2\x99\xAA.dls", fx->tmp_dir);

    TestEmrSpec spec = { .include_eir = 1, .include_trak = 0, .num_channels = 2u, .gmdls_size = 64u };
    EmrImage img = build_test_emr_spec(&spec);
    if (!img.data) {
        return -1;
    }
    uint8_t dls_bytes[64];
    memset(dls_bytes, 0x5A, sizeof(dls_bytes));

    fx->wrote_emr = (write_utf8_file(fx->emr_path, img.data, img.size) == 0);
    fx->wrote_dls = (write_utf8_file(fx->dls_path, dls_bytes, sizeof(dls_bytes)) == 0);
    free(img.data);
    return (fx->wrote_emr && fx->wrote_dls) ? 0 : -1;
}

static int arm_xdg_fallback_bank(Utf8Fixture* fx) {
    uint8_t dls_bytes[64];
    memset(dls_bytes, 0x5A, sizeof(dls_bytes));
    fx->made_sub = (make_utf8_dir(fx->xdg_sub) == 0);
    fx->wrote_xdg = fx->made_sub && (write_utf8_file(fx->xdg_dls, dls_bytes, sizeof(dls_bytes)) == 0);
    return fx->wrote_xdg ? 0 : -1;
}

static void cleanup_utf8_fixture(const Utf8Fixture* fx) {
    if (fx->wrote_emr) {
        remove_utf8_file(fx->emr_path);
    }
    if (fx->wrote_dls) {
        remove_utf8_file(fx->dls_path);
    }
    if (fx->wrote_xdg) {
        remove_utf8_file(fx->xdg_dls);
    }
    if (fx->made_sub) {
        remove_utf8_dir(fx->xdg_sub);
    }
    if (fx->made_tmp) {
        remove_utf8_dir(fx->tmp_dir);
    }
}

static int player_gmdls_loaded(const EmSong* song) {
    EmPlayer* player = ember_player_create(song);
    CHECK(player != NULL, "ember_player_create() succeeded for gm.dls test");
    if (!player) {
        return -1;
    }
    EmPlaybackCaps caps = ember_player_caps(player);
    CHECK(caps.needs_gmdls, "song caps.needs_gmdls is true");
    int loaded = caps.gmdls_loaded ? 1 : 0;
    ember_player_destroy(player);
    return loaded;
}

static void check_truncated_prefix_rejected(const EmSong* song, const Utf8Fixture* fx) {
#ifndef _WIN32
    // Pad the valid bank path with repeated '/' so its first 4095 bytes are a
    // loadable path, then append a suffix so total length exceeds 4095 bytes.
    static const char k_suffix[] = "_extra";
    const char* leaf = strrchr(fx->dls_path, '/');
    if (!leaf) {
        return;
    }
    size_t dir_len = (size_t)(leaf - fx->dls_path);
    size_t leaf_len = strlen(leaf);
    if (dir_len + leaf_len >= 4095u) {
        return;
    }
    size_t pad_slashes = 4095u - dir_len - leaf_len;
    char padded[4095u + sizeof(k_suffix)];
    memcpy(padded, fx->dls_path, dir_len);
    memset(padded + dir_len, '/', pad_slashes);
    memcpy(padded + dir_len + pad_slashes, leaf, leaf_len);
    memcpy(padded + 4095u, k_suffix, sizeof(k_suffix));

    ember_set_gmdls_path(padded);
    CHECK(player_gmdls_loaded(song) == 0, "oversized ember_set_gmdls_path() does not open truncated 4095-byte prefix");
#else
    (void)song;
    (void)fx;
#endif
}

static void verify_utf8_and_override_paths(const EmSong* song, Utf8Fixture* fx) {
    TestEnvGuard saved_gmdls;
    TestEnvGuard saved_xdg;
    env_guard_save(&saved_gmdls, "EMBER_GMDLS");
    env_guard_save(&saved_xdg, "XDG_DATA_HOME");

    // Point XDG_DATA_HOME at empty temp dir before creating the fallback bank so
    // positive override checks cannot accidentally pass via XDG auto-discovery.
    env_set_utf8("XDG_DATA_HOME", fx->tmp_dir);
    env_set_utf8("EMBER_GMDLS", NULL);

    // 1. UTF-8 default path via ember_set_gmdls_path().
    ember_set_gmdls_path(fx->dls_path);
    CHECK(player_gmdls_loaded(song) == 1, "ember_set_gmdls_path() loaded UTF-8 path");

    // 2. UTF-8 env var via EMBER_GMDLS (clears default path).
    ember_set_gmdls_path(NULL);
    env_set_utf8("EMBER_GMDLS", fx->dls_path);
    CHECK(player_gmdls_loaded(song) == 1, "EMBER_GMDLS loaded UTF-8 path");

    // Now arm a valid XDG fallback bank so any accidental fallthrough is detected.
    CHECK(arm_xdg_fallback_bank(fx) == 0, "armed XDG fallback gm.dls");
    env_set_utf8("EMBER_GMDLS", NULL);
    ember_set_gmdls_path(NULL);
    CHECK(player_gmdls_loaded(song) == 1, "XDG fallback gm.dls loads when no override is set");

    // 3. Empty EMBER_GMDLS disables discovery even with XDG fallback armed.
    env_set_utf8("EMBER_GMDLS", "");
    CHECK(player_gmdls_loaded(song) == 0, "empty EMBER_GMDLS disables auto-discovery");

    // 4. Oversized (>= 4096 bytes) EMBER_GMDLS must NOT fall through to XDG fallback.
    char oversized[4200];
    memset(oversized, 'a', sizeof(oversized) - 1u);
    oversized[sizeof(oversized) - 1u] = '\0';
    env_set_utf8("EMBER_GMDLS", oversized);
    CHECK(player_gmdls_loaded(song) == 0, "oversized EMBER_GMDLS does not fall through to fallback bank");

    // 5. Oversized ember_set_gmdls_path() must NOT fall through or open a truncated prefix.
    env_set_utf8("EMBER_GMDLS", NULL);
    ember_set_gmdls_path(oversized);
    CHECK(player_gmdls_loaded(song) == 0, "oversized ember_set_gmdls_path() does not fall through");
    check_truncated_prefix_rejected(song, fx);

    // 6. Invalid UTF-8 byte sequence fails ember_load() cleanly.
    EmLoadResult bad_utf8 = ember_load("\xFF\xFE.emr");
    CHECK(bad_utf8.status == EMBER_LOAD_ERROR && bad_utf8.song == NULL,
          "ember_load() rejects invalid UTF-8 path cleanly");

    ember_set_gmdls_path(NULL);
    env_guard_restore(&saved_gmdls);
    env_guard_restore(&saved_xdg);
}

static void test_utf8_file_and_gmdls_paths(void) {
    Utf8Fixture fx;
    int ok = setup_utf8_fixture(&fx);
    CHECK(ok == 0, "created UTF-8 temp fixture");
    if (ok == 0) {
        EmLoadResult loaded = ember_load(fx.emr_path);
        CHECK(loaded.status == EMBER_LOAD_OK && loaded.song != NULL, "ember_load() opened UTF-8 path");
        if (loaded.song) {
            verify_utf8_and_override_paths(loaded.song, &fx);
            ember_free(loaded.song);
        }
    }
    cleanup_utf8_fixture(&fx);
}

static EmrImage build_pdts_test_emr(const uint8_t* pdts_bytes, uint32_t pdts_size, int also_add_pdat) {
    // Tiny EIR function: load f32 from VA 0x401000 and VA 0x501000, store stereo
    // frame 0 at output_va (0x600000).
    const uint32_t va_a = 0x401000u;
    const uint32_t va_b = 0x501000u;
    const uint32_t out_va = 0x600000u;
    const uint32_t cur_va = 0x601000u;

    ModB m;
    mb_init(&m);
    uint32_t sig = mb_sig(&m, NULL, 0, NULL, 0);
    FnB* f = mb_fn(&m, sig, 1, 4, 4);
    em_mov_imm_i(f, EIR_T_PTR, 0, (int64_t)va_a);
    em_mov_imm_i(f, EIR_T_PTR, 1, (int64_t)va_b);
    em_mov_imm_i(f, EIR_T_PTR, 2, (int64_t)out_va);
    em_load(f, EIR_T_F32, 0, 1, 0, 0);
    em_load(f, EIR_T_F32, 1, 1, 1, 0);
    em_store(f, EIR_T_F32, 0, 1, 2, 0);
    em_store(f, EIR_T_F32, 1, 1, 2, 4);
    em_ret_void(f);
    Buf eir_raw = mb_finish(&m);

    EmMeta meta;
    memset(&meta, 0, sizeof(meta));
    meta.generator_id = EMBER_GEN_4KLANG;
    meta.sample_rate = 44100u;
    meta.total_samples = 1u;
    meta.num_channels = 2u;
    meta.output_sample_size = 4u;

    EmEirHeader eh;
    memset(&eh, 0, sizeof(eh));
    eh.header_size = (uint32_t)sizeof(eh);
    eh.flat_base_va = 0x400000u;
    eh.flat_region_size = 0x210000u;
    eh.output_va = out_va;
    eh.initial_esp = 0x608000u;
    eh.cursor_va = cur_va;

    uint32_t eir_sec_sz = (uint32_t)sizeof(eh) + (uint32_t)eir_raw.len;
    EmPdatHeader empty_pdat = { 0u, 0x400000u };
    uint16_t nsec = also_add_pdat ? 4u : 3u;
    uint32_t off = (uint32_t)sizeof(EmFileHeader) + (uint32_t)nsec * (uint32_t)sizeof(EmSectionEntry);
    uint32_t total
        = off + (uint32_t)sizeof(meta) + pdts_size + eir_sec_sz + (also_add_pdat ? (uint32_t)sizeof(empty_pdat) : 0u);

    uint8_t* buf = (uint8_t*)calloc(1, total);
    EmrImage img = { buf, total };
    if (!buf) {
        buf_free(&eir_raw);
        mb_free(&m);
        return img;
    }

    EmFileHeader fh = { EMBER_MAGIC, EMBER_VERSION, 0u, nsec };
    memcpy(buf, &fh, sizeof(fh));
    EmSectionEntry* se = (EmSectionEntry*)(buf + sizeof(fh));
    uint32_t idx = 0;

    se[idx++]
        = (EmSectionEntry) { EMBER_SECT_META, off, (uint32_t)sizeof(meta), EMBER_COMP_NONE, (uint32_t)sizeof(meta) };
    memcpy(buf + off, &meta, sizeof(meta));
    off += (uint32_t)sizeof(meta);

    se[idx++] = (EmSectionEntry) { EMBER_SECT_PDTS, off, pdts_size, EMBER_COMP_NONE, pdts_size };
    if (pdts_size > 0u) {
        memcpy(buf + off, pdts_bytes, pdts_size);
    }
    off += pdts_size;

    if (also_add_pdat) {
        se[idx++] = (EmSectionEntry) { EMBER_SECT_PDAT, off, (uint32_t)sizeof(empty_pdat), EMBER_COMP_NONE,
                                       (uint32_t)sizeof(empty_pdat) };
        memcpy(buf + off, &empty_pdat, sizeof(empty_pdat));
        off += (uint32_t)sizeof(empty_pdat);
    }

    se[idx++] = (EmSectionEntry) { EMBER_SECT_EIR, off, eir_sec_sz, EMBER_COMP_NONE, eir_sec_sz };
    memcpy(buf + off, &eh, sizeof(eh));
    memcpy(buf + off + sizeof(eh), eir_raw.data, eir_raw.len);

    buf_free(&eir_raw);
    mb_free(&m);
    return img;
}

static void test_sparse_pdts_section(void) {
    // 1. Valid 2-chunk PDTS: 0.25f at 0x401000 and -0.75f at 0x501000.
    uint8_t pdts[sizeof(EmPdtsHeader) + 2u * (sizeof(EmPdtsChunkHeader) + 4u)];
    EmPdtsHeader hdr = { 2u, 0u };
    EmPdtsChunkHeader c0 = { 0x401000u, 4u };
    EmPdtsChunkHeader c1 = { 0x501000u, 4u };
    float v0 = 0.25f;
    float v1 = -0.75f;
    size_t pos = 0;
    memcpy(pdts + pos, &hdr, sizeof(hdr));
    pos += sizeof(hdr);
    memcpy(pdts + pos, &c0, sizeof(c0));
    pos += sizeof(c0);
    memcpy(pdts + pos, &v0, 4u);
    pos += 4u;
    memcpy(pdts + pos, &c1, sizeof(c1));
    pos += sizeof(c1);
    memcpy(pdts + pos, &v1, 4u);
    pos += 4u;

    EmrImage ok_img = build_pdts_test_emr(pdts, (uint32_t)pos, 0);
    EmLoadResult loaded = ember_load_memory(ok_img.data, ok_img.size);
    CHECK(loaded.status == EMBER_LOAD_OK && loaded.song != NULL, "PDTS 2-chunk song loads cleanly");
    if (loaded.song) {
        EmPlayer* p = ember_player_create(loaded.song);
        CHECK(p != NULL, "ember_player_create() succeeds on PDTS song");
        if (p) {
            float pcm[2] = { 0.0f, 0.0f };
            CHECK(ember_player_render_all(p, pcm) == 0, "ember_player_render_all() succeeds on PDTS song");
            CHECK(pcm[0] == 0.25f && pcm[1] == -0.75f, "PDTS chunks seeded accurately (got %.3f, %.3f)", pcm[0],
                  pcm[1]);
            ember_player_destroy(p);
        }
        ember_free(loaded.song);
    }
    free(ok_img.data);

    // 2. Both PDAT and PDTS in the same file -> rejected.
    EmrImage dup_img = build_pdts_test_emr(pdts, (uint32_t)pos, 1);
    EmLoadResult dup_res = ember_load_memory(dup_img.data, dup_img.size);
    CHECK(dup_res.status == EMBER_LOAD_ERROR && dup_res.song == NULL, "PDAT+PDTS together rejected");
    free(dup_img.data);

    // 3. Non-zero reserved field -> rejected.
    uint8_t bad_res[sizeof(pdts)];
    memcpy(bad_res, pdts, sizeof(pdts));
    EmPdtsHeader bh = { 2u, 1u };
    memcpy(bad_res, &bh, sizeof(bh));
    EmrImage br_img = build_pdts_test_emr(bad_res, (uint32_t)sizeof(bad_res), 0);
    EmLoadResult br_res = ember_load_memory(br_img.data, br_img.size);
    CHECK(br_res.status == EMBER_LOAD_ERROR && br_res.song == NULL, "PDTS non-zero reserved rejected");
    free(br_img.data);

    // 4. Truncated chunk payload -> rejected.
    EmrImage tr_img = build_pdts_test_emr(pdts, (uint32_t)(pos - 2u), 0);
    EmLoadResult tr_res = ember_load_memory(tr_img.data, tr_img.size);
    CHECK(tr_res.status == EMBER_LOAD_ERROR && tr_res.song == NULL, "truncated PDTS chunk rejected");
    free(tr_img.data);

    // 5. Out-of-bounds chunk VA -> ember_player_create() rejects.
    uint8_t oob_pdts[sizeof(EmPdtsHeader) + sizeof(EmPdtsChunkHeader) + 4u];
    EmPdtsHeader oh = { 1u, 0u };
    EmPdtsChunkHeader oc = { 0xFF000000u, 4u };
    memcpy(oob_pdts, &oh, sizeof(oh));
    memcpy(oob_pdts + sizeof(oh), &oc, sizeof(oc));
    memcpy(oob_pdts + sizeof(oh) + sizeof(oc), &v0, 4u);
    EmrImage oob_img = build_pdts_test_emr(oob_pdts, (uint32_t)sizeof(oob_pdts), 0);
    EmLoadResult oob_res = ember_load_memory(oob_img.data, oob_img.size);
    CHECK(oob_res.status == EMBER_LOAD_OK && oob_res.song != NULL, "OOB PDTS loads container");
    if (oob_res.song) {
        EmPlayer* p = ember_player_create(oob_res.song);
        CHECK(p == NULL, "ember_player_create() rejects OOB PDTS chunk VA");
        ember_player_destroy(p);
        ember_free(oob_res.song);
    }
    free(oob_img.data);

    // 6. Trailing bytes after declared chunks -> rejected.
    uint8_t trail_pdts[sizeof(pdts) + 4u];
    memcpy(trail_pdts, pdts, sizeof(pdts));
    memset(trail_pdts + sizeof(pdts), 0, 4u);
    EmrImage trl_img = build_pdts_test_emr(trail_pdts, (uint32_t)sizeof(trail_pdts), 0);
    EmLoadResult trl_res = ember_load_memory(trl_img.data, trl_img.size);
    CHECK(trl_res.status == EMBER_LOAD_ERROR && trl_res.song == NULL, "PDTS trailing bytes rejected");
    free(trl_img.data);

    // 7. Section shorter than EmPdtsHeader -> rejected.
    EmrImage sh_img = build_pdts_test_emr(pdts, (uint32_t)(sizeof(EmPdtsHeader) - 1u), 0);
    EmLoadResult sh_res = ember_load_memory(sh_img.data, sh_img.size);
    CHECK(sh_res.status == EMBER_LOAD_ERROR && sh_res.song == NULL, "PDTS truncated header rejected");
    free(sh_img.data);

    // 8. chunk_count > EMBER_MAX_PDTS_CHUNKS -> rejected.
    EmPdtsHeader big_hdr = { EMBER_MAX_PDTS_CHUNKS + 1u, 0u };
    EmrImage bg_img = build_pdts_test_emr((const uint8_t*)&big_hdr, (uint32_t)sizeof(big_hdr), 0);
    EmLoadResult bg_res = ember_load_memory(bg_img.data, bg_img.size);
    CHECK(bg_res.status == EMBER_LOAD_ERROR && bg_res.song == NULL, "PDTS excessive chunk_count rejected");
    free(bg_img.data);

    // 9. Truncated chunk header mid-stream -> rejected.
    EmrImage tch_img = build_pdts_test_emr(pdts, (uint32_t)(sizeof(EmPdtsHeader) + 4u), 0);
    EmLoadResult tch_res = ember_load_memory(tch_img.data, tch_img.size);
    CHECK(tch_res.status == EMBER_LOAD_ERROR && tch_res.song == NULL, "PDTS truncated chunk header rejected");
    free(tch_img.data);

    // 10. chunk_count == 0 and zero-size chunk -> accepted cleanly.
    EmPdtsHeader empty_hdr = { 0u, 0u };
    EmrImage emp_img = build_pdts_test_emr((const uint8_t*)&empty_hdr, (uint32_t)sizeof(empty_hdr), 0);
    EmLoadResult emp_res = ember_load_memory(emp_img.data, emp_img.size);
    CHECK(emp_res.status == EMBER_LOAD_OK && emp_res.song != NULL, "PDTS chunk_count=0 accepted");
    ember_free(emp_res.song);
    free(emp_img.data);

    uint8_t zchunk[sizeof(EmPdtsHeader) + sizeof(EmPdtsChunkHeader)];
    EmPdtsHeader zh = { 1u, 0u };
    EmPdtsChunkHeader zc = { 0x401000u, 0u };
    memcpy(zchunk, &zh, sizeof(zh));
    memcpy(zchunk + sizeof(zh), &zc, sizeof(zc));
    EmrImage zc_img = build_pdts_test_emr(zchunk, (uint32_t)sizeof(zchunk), 0);
    EmLoadResult zc_res = ember_load_memory(zc_img.data, zc_img.size);
    CHECK(zc_res.status == EMBER_LOAD_OK && zc_res.song != NULL, "PDTS zero-size chunk accepted");
    ember_free(zc_res.song);
    free(zc_img.data);
}

static EmrImage build_musc_test_emr(const uint8_t* musc_bytes, uint32_t musc_size) {
    EmMeta meta;
    memset(&meta, 0, sizeof(meta));
    meta.generator_id = EMBER_GEN_4KLANG;
    meta.sample_rate = 44100u;
    meta.total_samples = 64u;
    meta.num_channels = 2u;
    meta.output_sample_size = 4u;

    uint16_t nsec = musc_bytes ? 2u : 1u;
    uint32_t off = (uint32_t)sizeof(EmFileHeader) + (uint32_t)nsec * (uint32_t)sizeof(EmSectionEntry);
    uint32_t total = off + (uint32_t)sizeof(meta) + (musc_bytes ? musc_size : 0u);

    uint8_t* buf = (uint8_t*)calloc(1, total);
    EmrImage img = { buf, total };
    if (!buf) {
        return img;
    }

    EmFileHeader fh = { EMBER_MAGIC, EMBER_VERSION, 0u, nsec };
    memcpy(buf, &fh, sizeof(fh));
    EmSectionEntry* se = (EmSectionEntry*)(buf + sizeof(fh));
    uint32_t idx = 0;

    se[idx++]
        = (EmSectionEntry) { EMBER_SECT_META, off, (uint32_t)sizeof(meta), EMBER_COMP_NONE, (uint32_t)sizeof(meta) };
    memcpy(buf + off, &meta, sizeof(meta));
    off += (uint32_t)sizeof(meta);

    if (musc_bytes) {
        se[idx++] = (EmSectionEntry) { EMBER_SECT_MUSC, off, musc_size, EMBER_COMP_NONE, musc_size };
        if (musc_size > 0u) {
            memcpy(buf + off, musc_bytes, musc_size);
        }
    }
    return img;
}

typedef struct {
    uint16_t bpm;
    uint8_t key;
    uint8_t flags;
    float rg_db;
    float rg_peak;
} MuscExpect;

static void check_musc_case(const uint8_t* payload, uint32_t size, MuscExpect exp, const char* label) {
    EmrImage img = build_musc_test_emr(payload, size);
    EmLoadResult res = ember_load_memory(img.data, img.size);
    CHECK(res.status == EMBER_LOAD_UNRUNNABLE && res.song != NULL, "%s: loads", label);
    if (res.song) {
        EmSongInfo si = ember_song_info(res.song);
        CHECK(si.bpm == exp.bpm && si.key == exp.key && si.musical_flags == exp.flags, "%s: bpm=%u key=%u flags=0x%x",
              label, si.bpm, si.key, si.musical_flags);
        CHECK(fabsf(si.replaygain_db - exp.rg_db) < 1e-4f && fabsf(si.replaygain_peak - exp.rg_peak) < 1e-6f,
              "%s: rg_db=%.2f peak=%.6f", label, si.replaygain_db, si.replaygain_peak);
        ember_free(res.song);
    }
    free(img.data);
}

static void test_musc_key_helpers(void) {
    CHECK(strcmp(ember_key_name(EMBER_KEY_UNKNOWN), "") == 0, "key_name(UNKNOWN) is empty");
    CHECK(strcmp(ember_key_camelot(EMBER_KEY_UNKNOWN), "") == 0, "key_camelot(UNKNOWN) is empty");
    CHECK(strcmp(ember_key_name(EMBER_KEY_C_MAJOR), "C") == 0, "key_name(C_MAJOR) == C");
    CHECK(strcmp(ember_key_camelot(EMBER_KEY_C_MAJOR), "8B") == 0, "key_camelot(C_MAJOR) == 8B");
    CHECK(strcmp(ember_key_name(EMBER_KEY_FS_MINOR), "F#m") == 0, "key_name(FS_MINOR) == F#m");
    CHECK(strcmp(ember_key_camelot(EMBER_KEY_FS_MINOR), "11A") == 0, "key_camelot(FS_MINOR) == 11A");
    CHECK(strcmp(ember_key_name(EMBER_KEY_B_MINOR), "Bm") == 0, "key_name(B_MINOR) == Bm");
    CHECK(strcmp(ember_key_camelot(EMBER_KEY_B_MINOR), "10A") == 0, "key_camelot(B_MINOR) == 10A");
    CHECK(strcmp(ember_key_name(25u), "") == 0, "key_name(25) is empty");
    CHECK(strcmp(ember_key_camelot(255u), "") == 0, "key_camelot(255) is empty");
}

static void test_musc_section(void) {
    const MuscExpect zero = { 0u, EMBER_KEY_UNKNOWN, 0u, 0.0f, 0.0f };
    check_musc_case(NULL, 0u, zero, "absent MUSC");

    const uint8_t all_flags = (uint8_t)(EMBER_MUSIC_BPM_VARIES | EMBER_MUSIC_KEY_VARIES | EMBER_MUSIC_HAS_REPLAYGAIN);
    EmMuscHeader mh = {
        .header_size = EMBER_MUSC_HEADER_SIZE_V1,
        .bpm = 136u,
        .key = EMBER_KEY_F_MINOR,
        .flags = all_flags,
        .replaygain_db_x100 = -770,
        .reserved = 0u,
        .replaygain_peak_x1000000 = 999969u,
    };
    check_musc_case((const uint8_t*)&mh, (uint32_t)sizeof(mh),
                    (MuscExpect) { 136u, EMBER_KEY_F_MINOR, all_flags, -7.70f, 0.999969f }, "valid MUSC");

    // Forward-compatible extended MUSC header (> V1, 4-byte aligned) + unknown flag bits masked;
    // without HAS_REPLAYGAIN, replaygain_db/peak are reported as 0.0f.
    uint8_t ext_buf[24];
    memset(ext_buf, 0xAB, sizeof(ext_buf));
    EmMuscHeader ext_hdr
        = { 24u, 128u, EMBER_KEY_A_MINOR, (uint8_t)(EMBER_MUSIC_KEY_VARIES | 0x80u), 325, 0u, 500000u };
    memcpy(ext_buf, &ext_hdr, sizeof(ext_hdr));
    check_musc_case(ext_buf, (uint32_t)sizeof(ext_buf),
                    (MuscExpect) { 128u, EMBER_KEY_A_MINOR, EMBER_MUSIC_KEY_VARIES, 0.0f, 0.0f }, "extended MUSC");

    // Malformed MUSC sections are ignored cleanly.
    const EmMuscHeader bad_cases[] = {
        { 8u, 120u, EMBER_KEY_C_MAJOR, 0u, 0, 0u, 0u },
        { 18u, 120u, EMBER_KEY_C_MAJOR, 0u, 0, 0u, 0u },
        { 24u, 120u, EMBER_KEY_C_MAJOR, 0u, 0, 0u, 0u },
        { 16u, 120u, EMBER_KEY_MAX + 1u, 0u, 0, 0u, 0u },
        { 16u, EMBER_MUSC_MAX_BPM + 1u, 1u, 0u, 0, 0u, 0u },
        { 16u, 120u, 1u, 0u, 0, 1u, 0u },
        { 16u, 120u, 1u, EMBER_MUSIC_HAS_REPLAYGAIN, EMBER_MUSC_MAX_RG_DB_X100 + 1, 0u, 0u },
        { 16u, 120u, 1u, EMBER_MUSIC_HAS_REPLAYGAIN, -(EMBER_MUSC_MAX_RG_DB_X100 + 1), 0u, 0u },
    };
    for (size_t i = 0; i < sizeof(bad_cases) / sizeof(bad_cases[0]); i++) {
        check_musc_case((const uint8_t*)&bad_cases[i], (uint32_t)sizeof(bad_cases[i]), zero, "bad MUSC");
    }

    uint8_t trunc[8] = { 16u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
    check_musc_case(trunc, (uint32_t)sizeof(trunc), zero, "truncated MUSC");
}

int main(void) {
    test_log_callback();
    test_load_memory_errors();
    test_load_memory_unrunnable();
    test_unaligned_memory_and_tracker_accessors();
    check_mono_upmix_and_channel_bounds();
    test_playback_and_precancel();
    test_utf8_file_and_gmdls_paths();
    test_sparse_pdts_section();
    test_musc_key_helpers();
    test_musc_section();
    if (g_fails == 0) {
        printf("PASS: test_ember_player_api\n");
    }
    return g_fails ? 1 : 0;
}
