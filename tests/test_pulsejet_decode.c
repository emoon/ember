// test_pulsejet_decode.c — Unit, DCT-IV/IMDCT accuracy, hostile-input bounds,
// and guest-memory canary tests for the pure C11 Pulsejet v0.1 decoder
// (src/ember_pulsejet.{h,c}).

#include "ember_pulsejet.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PJ_TEST_PI 3.14159265358979323846

static int g_failures = 0;

#define CHECK(cond, ...)                                         \
    do {                                                         \
        if (!(cond)) {                                           \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);                        \
            fprintf(stderr, "\n");                               \
            g_failures++;                                        \
        }                                                        \
    } while (0)

static void wr_u16_le(uint8_t* p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)(v >> 8);
}

static size_t build_valid_stream(uint8_t* out, uint16_t num_frames, uint8_t mode) {
    uint32_t total = (uint32_t)num_frames + 1u;
    size_t pos = 0u;
    memcpy(out + pos, "PLSJ", 4u);
    pos += 4u;
    wr_u16_le(out + pos, 0u);
    pos += 2u;
    wr_u16_le(out + pos, 1u);
    pos += 2u;
    wr_u16_le(out + pos, num_frames);
    pos += 2u;

    for (uint32_t f = 0u; f < total; f++) {
        out[pos++] = mode;
    }
    uint32_t lcg = 0x12345678u;
    for (uint32_t i = 0u; i < total * EMBER_PULSEJET_TOTAL_BINS; i++) {
        lcg = lcg * 1664525u + 1013904223u;
        out[pos++] = (uint8_t)((int8_t)((int32_t)(lcg >> 24) / 8));
    }
    uint32_t nsub = (mode == EMBER_PJ_WIN_SHORT) ? EMBER_PULSEJET_SHORT_PER_FRAME : 1u;
    for (uint32_t i = 0u; i < total * nsub * EMBER_PULSEJET_NUM_BANDS; i++) {
        out[pos++] = (i < EMBER_PULSEJET_NUM_BANDS) ? 24u : 0u;
    }
    return pos;
}

static void check_dct4_size(uint32_t m, uint32_t seed_off) {
    float in[1024], got[1024];
    uint32_t lcg = 0xCAFEBABEu + seed_off;
    for (uint32_t i = 0u; i < m; i++) {
        lcg = lcg * 1664525u + 1013904223u;
        in[i] = ((float)(int32_t)(lcg >> 16) / 32768.0f) - 1.0f;
    }
    ember_pulsejet_dct4(got, in, m);
    double max_err = 0.0;
    uint32_t step = (m == 1024u) ? 17u : 1u;
    for (uint32_t n = 0u; n < m; n += step) {
        double ref = 0.0;
        for (uint32_t k = 0u; k < m; k++) {
            ref += (double)in[k] * cos(PJ_TEST_PI / (double)m * ((double)n + 0.5) * ((double)k + 0.5));
        }
        double err = fabs((double)got[n] - ref);
        max_err = (err > max_err) ? err : max_err;
    }
    CHECK(max_err < 1e-3, "DCT-IV M=%u max_err=%g too large", m, max_err);
}

static void test_dct4_matches_naive(void) {
    check_dct4_size(128u, 0u);
    check_dct4_size(1024u, 1u);
}

static void test_hostile_input_validation(void) {
    uint8_t buf[8192];
    size_t len = build_valid_stream(buf, 2u, EMBER_PJ_WIN_LONG);
    uint32_t samples = 0u;
    CHECK(ember_pulsejet_probe(buf, (uint32_t)len, &samples) == 0 && samples == 2048u, "valid probe failed");

    // Truncated header / payload
    CHECK(ember_pulsejet_probe(buf, 9u, &samples) != 0, "short header accepted");
    CHECK(ember_pulsejet_probe(buf, (uint32_t)(len - 1u), &samples) != 0, "truncated payload accepted");

    // Bad magic / version
    uint8_t bad[8192];
    memcpy(bad, buf, len);
    bad[0] = 'X';
    CHECK(ember_pulsejet_probe(bad, (uint32_t)len, &samples) != 0, "bad magic accepted");

    memcpy(bad, buf, len);
    wr_u16_le(bad + 4u, 1u);
    CHECK(ember_pulsejet_probe(bad, (uint32_t)len, &samples) != 0, "bad major accepted");

    memcpy(bad, buf, len);
    wr_u16_le(bad + 6u, 2u);
    CHECK(ember_pulsejet_probe(bad, (uint32_t)len, &samples) != 0, "bad minor accepted");

    // Zero frames and > max frames
    memcpy(bad, buf, len);
    wr_u16_le(bad + 8u, 0u);
    CHECK(ember_pulsejet_probe(bad, (uint32_t)len, &samples) != 0, "zero frames accepted");

    memcpy(bad, buf, len);
    wr_u16_le(bad + 8u, (uint16_t)(EMBER_PULSEJET_MAX_FRAMES + 1u));
    CHECK(ember_pulsejet_probe(bad, (uint32_t)len, &samples) != 0, "oversized frames accepted");

    // Invalid window mode (> 3)
    memcpy(bad, buf, len);
    bad[10u] = 4u;
    CHECK(ember_pulsejet_probe(bad, (uint32_t)len, &samples) != 0, "invalid window mode accepted");

    // Short-window mode requires 8x energy bytes -> truncated if not supplied
    memcpy(bad, buf, len);
    bad[10u] = EMBER_PJ_WIN_SHORT;
    CHECK(ember_pulsejet_probe(bad, (uint32_t)len, &samples) != 0, "truncated short-window energy accepted");
}

static void test_guest_decode_and_canaries(void) {
    uint8_t stream[8192];
    size_t slen = build_valid_stream(stream, 2u, EMBER_PJ_WIN_SHORT);

    uint8_t guest[32768];
    memset(guest, 0xA5, sizeof(guest));
    uint32_t src_va = 0x1000u;
    uint32_t dst_va = 0x4000u;
    memcpy(guest + src_va, stream, slen);

    // Partial output clamp (1500 < 2048) with canary check before & after dst span
    EmPulsejetGuestReq req = { guest, sizeof(guest), dst_va, src_va, (int32_t)slen, 1500 };
    int32_t decoded = -1;
    CHECK(ember_pulsejet_decode_guest(&req, &decoded) == 0 && decoded == 1500, "guest decode failed (got %d)", decoded);
    for (uint32_t i = 0u; i < 64u; i++) {
        CHECK(guest[dst_va - 64u + i] == 0xA5u, "pre-canary corrupted at %u", i);
        CHECK(guest[dst_va + 1500u * 4u + i] == 0xA5u, "post-canary corrupted at %u", i);
    }

    // Verify finite non-zero output matches direct API bit-for-bit
    float direct[1500];
    uint32_t direct_n = 0u;
    CHECK(ember_pulsejet_decode(stream, (uint32_t)slen, direct, 1500u, &direct_n) == 0 && direct_n == 1500u,
          "direct decode failed");
    CHECK(memcmp(guest + dst_va, direct, sizeof(direct)) == 0, "guest vs direct decode mismatch");

    int finite_nonzero = 0;
    for (uint32_t i = 0u; i < 1500u; i++) {
        CHECK(isfinite(direct[i]), "non-finite sample at %u", i);
        if (fabsf(direct[i]) > 1e-6f) {
            finite_nonzero = 1;
        }
    }
    CHECK(finite_nonzero, "decoded stream was unexpectedly all zero");

    // OOB / negative / overlapping guest requests must fail
    EmPulsejetGuestReq bad_neg = { guest, sizeof(guest), dst_va, src_va, -1, 100 };
    CHECK(ember_pulsejet_decode_guest(&bad_neg, &decoded) != 0, "negative src_bytes accepted");
    EmPulsejetGuestReq bad_oob = { guest, sizeof(guest), (uint32_t)sizeof(guest) - 8u, src_va, (int32_t)slen, 10 };
    CHECK(ember_pulsejet_decode_guest(&bad_oob, &decoded) != 0, "OOB dst span accepted");
    EmPulsejetGuestReq bad_ovl = { guest, sizeof(guest), src_va + 8u, src_va, (int32_t)slen, 1024 };
    CHECK(ember_pulsejet_decode_guest(&bad_ovl, &decoded) != 0, "overlapping guest src/dst accepted");

    // Hostile energy overflow (q_energy > 236 -> exp2f overflow) must still yield finite output
    uint8_t ovf_stream[8192];
    size_t ovf_len = build_valid_stream(ovf_stream, 1u, EMBER_PJ_WIN_LONG);
    ovf_stream[10u + 2u + 2u * EMBER_PULSEJET_TOTAL_BINS] = 250u;
    float ovf_out[1024];
    uint32_t ovf_n = 0u;
    CHECK(ember_pulsejet_decode(ovf_stream, (uint32_t)ovf_len, ovf_out, 1024u, &ovf_n) == 0 && ovf_n == 1024u,
          "overflow energy stream failed");
    for (uint32_t i = 0u; i < 1024u; i++) {
        CHECK(isfinite(ovf_out[i]), "non-finite sample %u on hostile energy overflow", i);
    }
}

int main(void) {
    test_dct4_matches_naive();
    test_hostile_input_validation();
    test_guest_decode_and_canaries();
    if (g_failures != 0) {
        fprintf(stderr, "test_pulsejet_decode: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("test_pulsejet_decode: all checks passed\n");
    return 0;
}
