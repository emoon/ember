// test_ember_player_api.c — self-contained public API tests for libember:
// ember_load_memory(), log callbacks, pre-cancel render_all return code,
// and end-to-end synthetic EIR v2 playback + seek on all platforms (JIT & interp).

#include <ember/ember.h>
#include "eir2_test_builder.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_fails = 0;

#define CHECK(cond, ...)                                              \
    do {                                                              \
        if (!(cond)) {                                                \
            fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);    \
            fprintf(stderr, __VA_ARGS__);                             \
            fprintf(stderr, "\n");                                    \
            g_fails++;                                                \
        }                                                             \
    } while (0)

typedef struct {
    int count;
    Ember_LogLevel last_level;
    char last_msg[256];
} LogCapture;

static void capture_log_cb(Ember_LogLevel level, const char* msg, void* ud) {
    LogCapture* cap = (LogCapture*)ud;
    cap->count++;
    cap->last_level = level;
    snprintf(cap->last_msg, sizeof(cap->last_msg), "%s", msg ? msg : "");
}

/* Build a minimal valid EIR v2 payload that writes 16 stereo f32 frames
 * (value = 0.25f, -0.25f) at output_va = 0x10000 and calls HOST_COMMIT(16). */
static size_t build_test_eir2_payload(uint8_t* out, size_t out_cap) {
    ModB mb;
    mb_init(&mb);
    uint32_t s0 = mb_sig(&mb, NULL, 0, NULL, 0); /* sig 0: () -> () */

    FnB* f = mb_fn(&mb, s0, 1, 4, 0);

    /* r0 = output_va (0x10000), r1 = 0x3e800000 (0.25f), r2 = 0xbe800000 (-0.25f) */
    em_mov_imm_i(f, EIR2_T_I32, 0, 0x10000);
    em_mov_imm_i(f, EIR2_T_I32, 1, 0x3e800000);
    em_mov_imm_i(f, EIR2_T_I32, 2, (int32_t)0xbe800000u);

    for (int i = 0; i < 16; i++) {
        em_store(f, EIR2_T_I32, 1, 1, 0, i * 8);
        em_store(f, EIR2_T_I32, 2, 1, 0, i * 8 + 4);
    }

    /* HOST_COMMIT(16) -> r3 */
    em_mov_imm_i(f, EIR2_T_I32, 3, 16);
    unsigned arg_slots[1] = { 3 };
    em_call_runtime(f, EIR2_INTRIN_HOST_COMMIT, 0, 0, 3, arg_slots, 1);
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

static EmrImage build_test_emr(int include_eir) {
    EmrImage img = { 0 };
    uint8_t eir_pay[2048];
    size_t eir_pay_sz = include_eir ? build_test_eir2_payload(eir_pay, sizeof(eir_pay)) : 0;

    Ember_Info info;
    memset(&info, 0, sizeof(info));
    snprintf(info.title, sizeof(info.title), "Unit Test Song");
    snprintf(info.author, sizeof(info.author), "Ember");

    Ember_Meta meta;
    memset(&meta, 0, sizeof(meta));
    meta.generator_id = EMBER_GEN_4KLANG;
    meta.sample_rate = 44100;
    meta.total_samples = 16;
    meta.num_channels = 2;
    meta.output_sample_size = 4;

    Ember_EirHeader eh;
    memset(&eh, 0, sizeof(eh));
    eh.header_size = EMBER_EIR_HEADER_SIZE_V5;
    eh.flat_base_va = 0x10000;
    eh.flat_region_size = 0x10000;
    eh.output_va = 0x10000;
    eh.initial_esp = 0x1f000;
    eh.cursor_va = 0x1f004;
    eh.flags = EMBER_EIR_FLAG_PROGRESSIVE | EMBER_EIR_FLAG_HOST_COMMIT;
    eh.master_ring_frames = 64;

    uint16_t nsect = include_eir ? 3u : 2u;
    size_t hdr_sz = sizeof(Ember_FileHeader) + nsect * sizeof(Ember_SectionEntry);
    size_t info_off = hdr_sz;
    size_t meta_off = info_off + sizeof(info);
    size_t eir_off = meta_off + sizeof(meta);
    size_t eir_sec_sz = include_eir ? (sizeof(eh) + eir_pay_sz) : 0;
    size_t total = eir_off + eir_sec_sz;

    uint8_t* buf = (uint8_t*)calloc(1, total);
    if (!buf) {
        return img;
    }

    Ember_FileHeader fh = { EMBER_MAGIC, EMBER_VERSION, 0, nsect };
    memcpy(buf, &fh, sizeof(fh));

    Ember_SectionEntry sects[3];
    memset(sects, 0, sizeof(sects));
    sects[0].type = EMBER_SECT_INFO;
    sects[0].offset = (u32)info_off;
    sects[0].size = (u32)sizeof(info);
    sects[0].compression = EMBER_COMP_NONE;
    sects[0].uncompressed_size = (u32)sizeof(info);

    sects[1].type = EMBER_SECT_META;
    sects[1].offset = (u32)meta_off;
    sects[1].size = (u32)sizeof(meta);
    sects[1].compression = EMBER_COMP_NONE;
    sects[1].uncompressed_size = (u32)sizeof(meta);

    if (include_eir) {
        sects[2].type = EMBER_SECT_EIR;
        sects[2].offset = (u32)eir_off;
        sects[2].size = (u32)eir_sec_sz;
        sects[2].compression = EMBER_COMP_NONE;
        sects[2].uncompressed_size = (u32)eir_sec_sz;
    }

    memcpy(buf + sizeof(fh), sects, nsect * sizeof(Ember_SectionEntry));
    memcpy(buf + info_off, &info, sizeof(info));
    memcpy(buf + meta_off, &meta, sizeof(meta));
    if (include_eir) {
        memcpy(buf + eir_off, &eh, sizeof(eh));
        memcpy(buf + eir_off + sizeof(eh), eir_pay, eir_pay_sz);
    }

    img.data = buf;
    img.size = total;
    return img;
}

static void test_load_memory_errors_and_unrunnable(void) {
    Ember_Song song;

    CHECK(ember_load_memory(NULL, NULL, 0) == EMBER_LOAD_ERROR, "NULL song must error");
    CHECK(ember_load_memory(&song, NULL, 16) == EMBER_LOAD_ERROR, "NULL data with non-zero size must error");
    CHECK(ember_load_memory(&song, "", 0) == EMBER_LOAD_ERROR, "empty buffer must error");

    uint8_t bad_magic[16] = { 'B', 'A', 'D', '!', 5, 0, 0, 0 };
    CHECK(ember_load_memory(&song, bad_magic, sizeof(bad_magic)) == EMBER_LOAD_ERROR, "bad magic must error");

    EmrImage meta_only = build_test_emr(0);
    CHECK(meta_only.data != NULL, "build_test_emr(0) allocated");
    if (meta_only.data) {
        Ember_LoadResult rc = ember_load_memory(&song, meta_only.data, meta_only.size);
        CHECK(rc == EMBER_LOAD_UNRUNNABLE, "missing EIR must return EMBER_LOAD_UNRUNNABLE (got %d)", (int)rc);
        CHECK(strcmp(song.title, "Unit Test Song") == 0, "INFO title preserved on UNRUNNABLE");
        CHECK(song.meta.sample_rate == 44100, "META sample_rate preserved on UNRUNNABLE");
        CHECK(song.eir_section == NULL && song.eir_size == 0, "EIR fields empty on UNRUNNABLE");
        ember_free(&song);
        free(meta_only.data);
    }
}

static void test_playback_and_precancel(void) {
    EmrImage img = build_test_emr(1);
    CHECK(img.data != NULL, "build_test_emr(1) allocated");
    if (!img.data) {
        return;
    }

    Ember_Song song;
    Ember_LoadResult rc = ember_load_memory(&song, img.data, img.size);
    /* Caller frees input buffer immediately after ember_load_memory(). */
    free(img.data);

    CHECK(rc == EMBER_LOAD_OK, "ember_load_memory succeeded (rc=%d)", (int)rc);
    if (rc != EMBER_LOAD_OK) {
        return;
    }

    /* Full playback via eir_player_render_all */
    EirPlayerState* player = eir_player_create(&song);
    CHECK(player != NULL, "eir_player_create succeeded");
    if (player) {
        Ember_EirPlaybackCaps caps = eir_player_caps(player);
        CHECK(caps.is_progressive, "caps.is_progressive true");
        CHECK(caps.uses_host_commit, "caps.uses_host_commit true");
        CHECK(caps.total_samples == 16, "caps.total_samples == 16");
        CHECK(caps.master_ring_frames == 64, "caps.master_ring_frames == 64");

        f32 out[32] = { 0 };
        i32 rrc = eir_player_render_all(player, out);
        CHECK(rrc == 0, "eir_player_render_all returned 0 (got %d)", rrc);
        for (int i = 0; i < 16; i++) {
            CHECK(fabsf(out[i * 2] - 0.25f) < 1e-6f, "frame %d L == 0.25 (got %f)", i, out[i * 2]);
            CHECK(fabsf(out[i * 2 + 1] - (-0.25f)) < 1e-6f, "frame %d R == -0.25 (got %f)", i, out[i * 2 + 1]);
        }

        /* Seek backward to frame 4 and read */
        CHECK(eir_player_seek(player, 4) == 0, "seek(4) succeeded");
        f32 seek_out[8] = { 0 };
        CHECK(eir_player_read(player, 4, 4, seek_out) == 4, "read after seek returned 4 frames");
        CHECK(fabsf(seek_out[0] - 0.25f) < 1e-6f && fabsf(seek_out[1] - (-0.25f)) < 1e-6f, "seek sample exact");

        eir_player_destroy(player);
    }

    /* Pre-cancel before render_all must return EIR_PLAYER_RC_CANCELLED (not -1) */
    EirPlayerState* cancelled_player = eir_player_create(&song);
    CHECK(cancelled_player != NULL, "second eir_player_create succeeded");
    if (cancelled_player) {
        eir_player_cancel(cancelled_player);
        f32 out[32] = { 0 };
        i32 rrc = eir_player_render_all(cancelled_player, out);
        CHECK(rrc == EIR_PLAYER_RC_CANCELLED, "pre-cancelled render_all must return EIR_PLAYER_RC_CANCELLED (got %d)",
              rrc);
        eir_player_destroy(cancelled_player);
    }

    ember_free(&song);
}

static void test_log_callback(void) {
    LogCapture cap = { 0 };
    ember_set_log_callback(capture_log_cb, &cap);
    ember_set_log_level(EMBER_LOG_ERROR);

    Ember_Song song;
    (void)ember_load_memory(&song, "BAD", 3);
    CHECK(cap.count > 0 && cap.last_level == EMBER_LOG_ERROR, "error routed to log callback");

    cap.count = 0;
    ember_set_log_level(EMBER_LOG_NONE);
    (void)ember_load_memory(&song, "BAD", 3);
    CHECK(cap.count == 0, "EMBER_LOG_NONE silences callback");

    ember_set_log_callback(NULL, NULL);
    ember_set_log_level(EMBER_LOG_WARN);
}

int main(void) {
    test_log_callback();
    test_load_memory_errors_and_unrunnable();
    test_playback_and_precancel();
    if (g_fails == 0) {
        printf("PASS: test_ember_player_api\n");
    }
    return g_fails ? 1 : 0;
}
