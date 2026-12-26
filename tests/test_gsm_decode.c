/*
 * test_gsm_decode.c — Unit, golden-vector, ADR 0006 bounds, and seeded fuzz
 * tests for the embedded zero-dependency MS-GSM 6.10 (WAV49) decoder
 * (src/ember_gsm.{h,c}).
 */

#include "ember_gsm.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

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

static uint32_t fnv1a_bytes(const uint8_t* data, size_t len) {
    uint32_t h = 0x811C9DC5u;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint32_t)data[i];
        h *= 0x01000193u;
    }
    return h;
}

static void fill_deterministic_blocks(uint8_t* dst, size_t len, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < len; i++) {
        s = s * 1664525u + 1013904223u;
        dst[i] = (uint8_t)(s >> 24);
    }
}

static int16_t rd_i16_le(const uint8_t* p) {
    uint16_t u = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
    return (int16_t)u;
}

static void check_canary(const uint8_t* buf, size_t off, size_t len, uint8_t pat, const char* label) {
    for (size_t i = 0; i < len; i++) {
        if (buf[off + i] != pat) {
            CHECK(0, "%s: canary corrupted at +%zu (got 0x%02x, want 0x%02x)", label, i, buf[off + i], pat);
            return;
        }
    }
}

typedef struct {
    uint8_t* data;
    uint64_t size;
} TestMem;

static int call_gsm_guest(TestMem m, uint32_t dst_va, uint32_t src_va, int32_t src_bytes, int32_t dst_samples,
                          int32_t* out_decoded) {
    EmberGsmGuestReq req = { m.data, m.size, dst_va, src_va, src_bytes, dst_samples };
    return ember_gsm_decode_guest(&req, out_decoded);
}

/* ---- 1. Exact golden vector against reference ETSI GSM 06.10 / WAV49 ----- */

static void test_golden_vector(void) {
    printf("  golden_vector ... ");
    uint8_t mem[8192];
    TestMem tm = { mem, sizeof(mem) };
    memset(mem, 0xA5, sizeof(mem));

    const uint32_t src_va = 0x100u;
    const uint32_t dst_va = 0x400u;
    fill_deterministic_blocks(mem + src_va, 130u, 0xC0FFEE42u);

    int32_t decoded = -1;
    int rc = call_gsm_guest(tm, dst_va, src_va, 130, 640, &decoded);
    CHECK(rc == 0 && decoded == 640, "golden decode failed: rc=%d decoded=%d", rc, decoded);

    uint32_t hash = fnv1a_bytes(mem + dst_va, 640u * 2u);
    CHECK(hash == 0x6a890886u, "golden PCM FNV-1a mismatch: got 0x%08x, want 0x6a890886", hash);
    CHECK(rd_i16_le(mem + dst_va + 0 * 2) == 0 && rd_i16_le(mem + dst_va + 159 * 2) == 32760
              && rd_i16_le(mem + dst_va + 479 * 2) == 3488 && rd_i16_le(mem + dst_va + 639 * 2) == 1720,
          "golden sample spot-check failed");
    check_canary(mem, dst_va - 64u, 64u, 0xA5u, "golden pre-dst");
    check_canary(mem, dst_va + 1280u, 64u, 0xA5u, "golden post-dst");

    /* Unaligned odd destination VA must produce byte-identical LE output. */
    const uint32_t odd_va = 0xA01u;
    int32_t odd_dec = -1;
    CHECK(call_gsm_guest(tm, odd_va, src_va, 130, 640, &odd_dec) == 0 && odd_dec == 640, "odd-aligned decode failed");
    CHECK(memcmp(mem + dst_va, mem + odd_va, 1280u) == 0, "odd-aligned decode differed from aligned");
    check_canary(mem, odd_va - 32u, 32u, 0xA5u, "odd pre-dst");
    check_canary(mem, odd_va + 1280u, 32u, 0xA5u, "odd post-dst");

    /* Partial dst_samples cap (non-multiple of 320 and 1-sample cap). */
    const uint32_t cap_va = 0x1200u;
    memset(mem + cap_va, 0x5Au, 1024u);
    int32_t cap_dec = -1;
    CHECK(call_gsm_guest(tm, cap_va, src_va, 130, 500, &cap_dec) == 0 && cap_dec == 500, "partial cap decode failed");
    CHECK(memcmp(mem + dst_va, mem + cap_va, 500u * 2u) == 0, "partial cap prefix mismatch");
    check_canary(mem, cap_va + 500u * 2u, 24u, 0x5Au, "partial cap post-dst");

    /* In-place overlapping decode (dst_va == src_va for 1 block). */
    uint8_t ov_mem[1024];
    TestMem ov = { ov_mem, sizeof(ov_mem) };
    memset(ov_mem, 0xC3, sizeof(ov_mem));
    memcpy(ov_mem + 64u, mem + src_va, 65u);
    int32_t ov_dec = -1;
    CHECK(call_gsm_guest(ov, 64u, 64u, 65, 320, &ov_dec) == 0 && ov_dec == 320, "in-place decode failed");
    CHECK(memcmp(ov_mem + 64u, mem + dst_va, 320u * 2u) == 0, "in-place decode mismatch");
    check_canary(ov_mem, 0u, 64u, 0xC3u, "in-place pre");
    check_canary(ov_mem, 64u + 640u, 64u, 0xC3u, "in-place post");
    printf("PASS\n");
}

/* ---- 2. Zero-length, truncated blocks, negative lengths, OOB pointers ---- */

static void test_zero_and_truncated_and_bounds(void) {
    printf("  zero_truncated_bounds ... ");
    uint8_t mem[2048];
    TestMem tm = { mem, sizeof(mem) };
    TestMem null_tm = { NULL, sizeof(mem) };
    memset(mem, 0x7E, sizeof(mem));
    int32_t dec = -99;

    /* Valid zero-length inputs (including exact end-of-memory boundary). */
    CHECK(call_gsm_guest(tm, 0u, 0u, 0, 0, &dec) == 0 && dec == 0, "0/0 failed");
    CHECK(call_gsm_guest(tm, 256u, 128u, 0, 320, &dec) == 0 && dec == 0, "0/320 failed");
    CHECK(call_gsm_guest(tm, 256u, 128u, 65, 0, &dec) == 0 && dec == 0, "65/0 failed");
    CHECK(call_gsm_guest(tm, sizeof(mem), sizeof(mem), 0, 0, &dec) == 0 && dec == 0, "end-of-mem 0/0 failed");
    check_canary(mem, 0u, sizeof(mem), 0x7Eu, "zero-length untouched");

    /* Truncated MS-GSM block lengths must all be rejected cleanly. */
    const int32_t bad_lens[] = { 1, 2, 4, 32, 33, 64, 66, 129, 131 };
    for (size_t i = 0; i < sizeof(bad_lens) / sizeof(bad_lens[0]); i++) {
        dec = -1;
        CHECK(call_gsm_guest(tm, 256u, 64u, bad_lens[i], 320, &dec) != 0, "truncated src_bytes=%d was not rejected",
              bad_lens[i]);
    }

    /* NULL pointers & negative lengths. */
    CHECK(ember_gsm_decode_guest(NULL, &dec) != 0, "NULL req accepted");
    CHECK(call_gsm_guest(null_tm, 0u, 0u, 0, 0, &dec) != 0, "NULL mem accepted");
    CHECK(call_gsm_guest(tm, 0u, 0u, 0, 0, NULL) != 0, "NULL out_decoded accepted");
    CHECK(call_gsm_guest(tm, 0u, 0u, -1, 320, &dec) != 0, "src_bytes=-1 accepted");
    CHECK(call_gsm_guest(tm, 0u, 0u, INT32_MIN, 320, &dec) != 0, "src_bytes=INT_MIN accepted");
    CHECK(call_gsm_guest(tm, 0u, 0u, 65, -1, &dec) != 0, "dst_samples=-1 accepted");
    CHECK(call_gsm_guest(tm, 0u, 0u, 65, INT32_MIN, &dec) != 0, "dst_samples=INT_MIN accepted");

    /* Out-of-bounds and 32-bit wrap guest spans (ADR 0006). */
    const struct {
        uint32_t dst_va;
        uint32_t src_va;
        int32_t src_bytes;
        int32_t dst_samples;
    } oob_cases[] = {
        { 0u, sizeof(mem), 65, 320 },        /* src at mem_size */
        { 0u, sizeof(mem) - 64u, 65, 320 },  /* src 1 byte OOB */
        { sizeof(mem) - 638u, 0u, 65, 320 }, /* dst 2 bytes OOB */
        { sizeof(mem) + 4u, 0u, 0, 0 },      /* dst past mem_size even with 0 len */
        { 0u, sizeof(mem) + 4u, 0, 0 },      /* src past mem_size even with 0 len */
        { 0u, 0xFFFFFFE0u, 65, 320 },        /* src_va + src_bytes wraps u32 */
        { 0xFFFFFE00u, 0u, 65, 320 },        /* dst_va + dst_samples*2 wraps u32 */
        { 0u, 0u, 65, 0x40000001 },          /* dst_samples*2 > 2 GiB */
        { 0u, 0u, 65, INT32_MAX },           /* dst_samples*2 ~ 4 GiB */
    };
    for (size_t i = 0; i < sizeof(oob_cases) / sizeof(oob_cases[0]); i++) {
        CHECK(call_gsm_guest(tm, oob_cases[i].dst_va, oob_cases[i].src_va, oob_cases[i].src_bytes,
                             oob_cases[i].dst_samples, &dec)
                  != 0,
              "OOB case %zu was not rejected", i);
    }
    check_canary(mem, 0u, sizeof(mem), 0x7Eu, "OOB/truncated untouched");
    printf("PASS\n");
}

/* ---- 3. Adversarial malformed frames & seeded fuzzing -------------------- */

static uint32_t next_u32(uint32_t* rng) {
    *rng = (*rng) * 1664525u + 1013904223u;
    return *rng;
}

static void check_fuzz_call_invariants(TestMem tm, uint32_t dst_va, uint32_t src_va, int32_t sb, int32_t ds) {
    uint8_t ref[4096];
    memset(tm.data, 0x9Du, (size_t)tm.size);
    memcpy(ref, tm.data, (size_t)tm.size);
    int32_t dec = -77;
    int rc = call_gsm_guest(tm, dst_va, src_va, sb, ds, &dec);
    if (rc != 0) {
        CHECK(memcmp(tm.data, ref, (size_t)tm.size) == 0, "error call mutated guest mem (dst=%u src=%u sb=%d ds=%d)",
              dst_va, src_va, sb, ds);
    } else {
        CHECK(dec >= 0 && dec <= ds, "valid fuzz call returned out-of-range dec=%d (ds=%d)", dec, ds);
    }
}

static void test_boundary_and_random_fuzz(TestMem tm, uint32_t* rng) {
    const uint32_t va_pool[] = {
        0u,
        1u,
        (uint32_t)tm.size - 640u,
        (uint32_t)tm.size - 66u,
        (uint32_t)tm.size - 65u,
        (uint32_t)tm.size - 64u,
        (uint32_t)tm.size - 1u,
        (uint32_t)tm.size,
        (uint32_t)tm.size + 1u,
        0xFFFFFFE0u,
    };
    const int32_t sb_pool[] = { -65, -1, 0, 1, 64, 65, 66, 129, 130, 131 };
    const int32_t ds_pool[] = { -1, 0, 1, 319, 320, 321, 0x40000000 };
    const size_t n_va = sizeof(va_pool) / sizeof(va_pool[0]);
    const size_t n_sb = sizeof(sb_pool) / sizeof(sb_pool[0]);
    const size_t n_ds = sizeof(ds_pool) / sizeof(ds_pool[0]);

    for (int iter = 0; iter < 500; iter++) {
        uint32_t dst_va = va_pool[next_u32(rng) % n_va];
        uint32_t src_va = va_pool[next_u32(rng) % n_va];
        int32_t sb = sb_pool[next_u32(rng) % n_sb];
        int32_t ds = ds_pool[next_u32(rng) % n_ds];
        check_fuzz_call_invariants(tm, dst_va, src_va, sb, ds);
    }
    for (int iter = 0; iter < 250; iter++) {
        uint32_t dst_va = next_u32(rng);
        uint32_t src_va = next_u32(rng);
        int32_t sb = (int32_t)next_u32(rng);
        int32_t ds = (int32_t)next_u32(rng);
        check_fuzz_call_invariants(tm, dst_va, src_va, sb, ds);
    }
}

static void test_malformed_and_fuzz_frames(void) {
    printf("  malformed_and_fuzz ... ");
    /* Extreme constant patterns: 0x00 (Nc=0 < 40), 0xFF (Nc=127 > 120, max LAR/xmaxc), 0xAA, 0x55. */
    const uint8_t patterns[4] = { 0x00u, 0xFFu, 0xAAu, 0x55u };
    uint8_t mem[4096];
    TestMem tm = { mem, sizeof(mem) };
    for (int pi = 0; pi < 4; pi++) {
        memset(mem, 0x3Cu, sizeof(mem));
        memset(mem + 128u, patterns[pi], 260u);
        int32_t dec = -1;
        CHECK(call_gsm_guest(tm, 512u, 128u, 260, 1280, &dec) == 0 && dec == 1280, "extreme pattern 0x%02x failed",
              patterns[pi]);
        check_canary(mem, 512u - 64u, 64u, 0x3Cu, "extreme pre");
        check_canary(mem, 512u + 2560u, 64u, 0x3Cu, "extreme post");
    }

    /* Seeded PRNG fuzz: 2,000 random multi-block streams + near-boundary/random OOB calls. */
    uint32_t rng = 0xDEADBEEFu;
    for (int iter = 0; iter < 2000; iter++) {
        uint32_t r0 = next_u32(&rng);
        uint32_t nblocks = 1u + (r0 % 4u);
        uint32_t sb = nblocks * EMBER_GSM_BLOCK_BYTES;
        uint32_t r1 = next_u32(&rng);
        uint32_t dst_cap = r1 % (nblocks * EMBER_GSM_BLOCK_SAMPLES + 37u);
        uint32_t src_va = 64u + (r1 & 3u);
        uint32_t dst_va = 512u + ((r1 >> 2) & 3u);

        memset(mem, 0xE7u, sizeof(mem));
        fill_deterministic_blocks(mem + src_va, sb, r1 ^ (uint32_t)iter);

        int32_t dec = -1;
        int rc = call_gsm_guest(tm, dst_va, src_va, (int32_t)sb, (int32_t)dst_cap, &dec);
        uint32_t expected = nblocks * EMBER_GSM_BLOCK_SAMPLES;
        if (dst_cap < expected) {
            expected = dst_cap;
        }
        CHECK(rc == 0 && (uint32_t)dec == expected, "fuzz iter %d failed: rc=%d dec=%d want=%u", iter, rc, dec,
              expected);
        check_canary(mem, dst_va - 32u, 32u, 0xE7u, "fuzz pre");
        check_canary(mem, dst_va + (size_t)expected * 2u, 32u, 0xE7u, "fuzz post");
    }

    test_boundary_and_random_fuzz(tm, &rng);
    printf("PASS\n");
}

int main(void) {
    printf("test_gsm_decode:\n");
    test_golden_vector();
    test_zero_and_truncated_and_bounds();
    test_malformed_and_fuzz_frames();
    if (g_failures != 0) {
        fprintf(stderr, "test_gsm_decode: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("All MS-GSM 6.10 decoder tests passed.\n");
    return 0;
}
