// test_ember_player_api.c — self-contained public API tests for libember:
// ember_load_memory() (aligned & unaligned), ember_song_info(),
// ember_song_tracker(), ember_tracker_position(), multichannel read sizing,
// caps.gmdls_size, log callbacks, pre-cancel render_all, and playback + seek.

#include "eir_test_builder.h"
#include "ember_format.h"
#include <ember/ember.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

// Build a minimal valid EIR payload that writes 16 frames of `num_channels`
// float32 samples at output_va = 0x10000 and calls HOST_COMMIT(16).
// Even channels get +0.25f, odd channels get -0.25f.
static size_t build_test_eir_payload(uint8_t* out, size_t out_cap, uint32_t num_channels) {
    ModB mb;
    mb_init(&mb);
    uint32_t s0 = mb_sig(&mb, NULL, 0, NULL, 0);

    FnB* f = mb_fn(&mb, s0, 1, 4, 0);
    em_mov_imm_i(f, EIR_T_I32, 0, 0x10000);
    em_mov_imm_i(f, EIR_T_I32, 1, 0x3e800000);
    em_mov_imm_i(f, EIR_T_I32, 2, (int32_t)0xbe800000u);

    for (uint32_t i = 0; i < 16u; i++) {
        for (uint32_t ch = 0; ch < num_channels; ch++) {
            uint32_t reg = (ch & 1u) ? 2u : 1u;
            int64_t off = (int64_t)((i * num_channels + ch) * 4u);
            em_store(f, EIR_T_I32, reg, 1, 0, off);
        }
    }

    em_mov_imm_i(f, EIR_T_I32, 3, 16);
    unsigned arg_slots[1] = { 3 };
    em_call_runtime(f, EIR_INTRIN_HOST_COMMIT, 0, 0, 3, arg_slots, 1);
    em_ret_void(f);

    Buf raw = mb_finish(&mb);
    mb_free(&mb);

    size_t n = (raw.len <= out_cap) ? raw.len : 0;
    if (n > 0) {
        memcpy(out, raw.data, n);
    }
    buf_free(&raw);
    return n;
}

typedef struct {
    uint8_t* data;
    size_t size;
} EmrImage;

typedef struct {
    int include_eir;
    int include_trak;
    uint32_t num_channels;
    uint32_t gmdls_size;
} TestEmrSpec;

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

static EmEirHeader make_test_eir_header(uint32_t gmdls_size) {
    EmEirHeader eh;
    memset(&eh, 0, sizeof(eh));
    eh.header_size = EMBER_EIR_HEADER_SIZE_V5;
    eh.flat_base_va = 0x10000;
    eh.flat_region_size = 0x10000;
    eh.output_va = 0x10000;
    eh.initial_esp = 0x1f000;
    eh.cursor_va = 0x1f004;
    eh.flags = EMBER_EIR_FLAG_PROGRESSIVE | EMBER_EIR_FLAG_HOST_COMMIT;
    eh.master_ring_frames = 64;
    if (gmdls_size > 0) {
        eh.gmdls_va = 0x18000;
        eh.gmdls_size = gmdls_size;
    }
    return eh;
}

static EmMeta make_test_meta(uint32_t nch) {
    EmMeta meta;
    memset(&meta, 0, sizeof(meta));
    meta.generator_id = EMBER_GEN_4KLANG;
    meta.sample_rate = 44100;
    meta.total_samples = 16;
    meta.num_channels = nch;
    meta.output_sample_size = 4;
    return meta;
}

static EmInfo make_test_info(void) {
    EmInfo info;
    memset(&info, 0, sizeof(info));
    snprintf(info.title, sizeof(info.title), "Unit Test Song");
    snprintf(info.author, sizeof(info.author), "Ember");
    return info;
}

static void write_section_bytes(uint8_t* dst, size_t off, const void* src, size_t sz) {
    if (sz > 0) {
        memcpy(dst + off, src, sz);
    }
}

static EmrImage build_test_emr_spec(const TestEmrSpec* spec) {
    EmrImage img = { 0 };
    uint32_t nch = spec->num_channels ? spec->num_channels : 2u;
    uint8_t eir_pay[4096];
    size_t eir_pay_sz = spec->include_eir ? build_test_eir_payload(eir_pay, sizeof(eir_pay), nch) : 0;
    uint8_t trak_buf[128];
    size_t trak_sz = spec->include_trak ? build_test_trak_section(trak_buf, sizeof(trak_buf)) : 0;

    EmInfo info = make_test_info();
    EmMeta meta = make_test_meta(nch);
    EmEirHeader eh = make_test_eir_header(spec->gmdls_size);

    uint16_t nsect = (uint16_t)(2u + (spec->include_eir ? 1u : 0u) + (spec->include_trak ? 1u : 0u));
    size_t info_off = sizeof(EmFileHeader) + nsect * sizeof(EmSectionEntry);
    size_t meta_off = info_off + sizeof(info);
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
    init_section_entry(&sects[si++], EMBER_SECT_INFO, info_off, sizeof(info));
    init_section_entry(&sects[si++], EMBER_SECT_META, meta_off, sizeof(meta));
    if (spec->include_eir) {
        init_section_entry(&sects[si++], EMBER_SECT_EIR, eir_off, eir_sec_sz);
    }
    if (spec->include_trak) {
        init_section_entry(&sects[si++], EMBER_SECT_TRAK, trak_off, trak_sz);
    }

    memcpy(buf, &fh, sizeof(fh));
    memcpy(buf + sizeof(fh), sects, nsect * sizeof(EmSectionEntry));
    memcpy(buf + info_off, &info, sizeof(info));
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

static void check_multichannel_read_bounds(void) {
    TestEmrSpec spec = { .include_eir = 1, .include_trak = 0, .num_channels = 4u, .gmdls_size = 0u };
    EmrImage img = build_test_emr_spec(&spec);
    CHECK(img.data != NULL, "4ch emr allocated");
    if (!img.data) {
        return;
    }

    EmLoadResult loaded = ember_load_memory(img.data, img.size);
    free(img.data);
    CHECK(loaded.status == EMBER_LOAD_OK && loaded.song != NULL, "4ch song loaded");
    if (!loaded.song) {
        return;
    }

    EmSongInfo info = ember_song_info(loaded.song);
    CHECK(info.num_channels == 4u, "4ch EmSongInfo.num_channels == 4");

    EmPlayer* player = ember_player_create(loaded.song);
    CHECK(player != NULL, "4ch player created");
    if (player) {
        float out[16 * 4 + 4];
        for (int i = 0; i < 16 * 4 + 4; i++) {
            out[i] = 9.0f;
        }
        CHECK(ember_player_render_all(player, out) == 0, "4ch render_all succeeded");
        CHECK(fabsf(out[0] - 0.25f) < 1e-6f && fabsf(out[1] + 0.25f) < 1e-6f, "4ch ch0/1 exact");
        CHECK(fabsf(out[2] - 0.25f) < 1e-6f && fabsf(out[3] + 0.25f) < 1e-6f, "4ch ch2/3 exact");
        CHECK(out[16 * 4] == 9.0f && out[16 * 4 + 3] == 9.0f, "sentinel guard untouched past 16*4 floats");
        ember_player_destroy(player);
    }
    ember_free(loaded.song);
}

static void check_render_and_seek(const EmSong* song) {
    EmPlayer* player = ember_player_create(song);
    CHECK(player != NULL, "ember_player_create succeeded");
    if (!player) {
        return;
    }
    EmPlaybackCaps caps = ember_player_caps(player);
    CHECK(caps.is_progressive && caps.uses_host_commit, "caps progressive & host_commit");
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

int main(void) {
    test_log_callback();
    test_load_memory_errors();
    test_load_memory_unrunnable();
    test_unaligned_memory_and_tracker_accessors();
    check_multichannel_read_bounds();
    test_playback_and_precancel();
    if (g_fails == 0) {
        printf("PASS: test_ember_player_api\n");
    }
    return g_fails ? 1 : 0;
}
