/*
 * test_eir2_fuzz.c — deterministic seeded fuzz test over a frozen decompressed
 * EIR v2 wire payload (issue #117).
 *
 * Exercises both the packed v7 wire unpacker (eir2_wire_unpack) and the
 * canonical v6 validator/parser (eir2_validate_payload / eir2_module_parse)
 * against bit flips, byte overwrites, multi-byte bursts, header/table-biased
 * mutations, integer boundary values, truncations, extensions, and deletions.
 *
 * Usage: test_eir2_fuzz <seed.eir2> [--seed <u64>] [--iters <n>]
 */

#include "ember_eir2_validate.h"
#include "ember_eir2_wire.h"

#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(_WIN32)
#include <signal.h>
#include <unistd.h>
#endif

#define DEFAULT_SEED 0x454952325F46555AULL /* "EIR2_FUZ" */
#define DEFAULT_ITERS 2000u
#define MAX_EXTEND_BYTES 64u
#define MAX_RECORDED_OFFSETS 16u
#define HEADER_BIAS_WINDOW 256u
#define HANG_WATCHDOG_SECS 30u

#if defined(__SANITIZE_ADDRESS__)
#define EMBER_UNDER_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define EMBER_UNDER_ASAN 1
#else
#define EMBER_UNDER_ASAN 0
#endif
#else
#define EMBER_UNDER_ASAN 0
#endif

#if EMBER_UNDER_ASAN
#include <sanitizer/common_interface_defs.h>
#endif

typedef struct {
    uint64_t seed;
    const char* corpus;
    uint32_t iter;
    const char* kind;
    size_t mut_len;
    size_t offsets[MAX_RECORDED_OFFSETS];
    unsigned offset_count;
} FuzzState;

static FuzzState g_state;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Own xorshift64* PRNG (deterministic across platforms; never uses rand())

static uint64_t xorshift64(uint64_t* s) {
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static size_t rng_range(uint64_t* s, size_t bound) {
    return bound ? (size_t)(xorshift64(s) % bound) : 0u;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Self-contained file loader & async-signal-safe crash / hang reporter

static uint8_t* fuzz_file_load(const char* path, size_t* out_len) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "test_eir2_fuzz: cannot open %s\n", path);
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long sz = ftell(f);
    if (sz < 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }
    uint8_t* buf = (uint8_t*)malloc(sz ? (size_t)sz : 1u);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    if (sz > 0 && fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *out_len = (size_t)sz;
    return buf;
}

#if !defined(_WIN32)
static void write_str(const char* s) {
    size_t n = 0;
    while (s[n]) {
        n++;
    }
    ssize_t ignored = write(STDERR_FILENO, s, n);
    (void)ignored;
}

static void write_u64(uint64_t v, unsigned base) {
    char tmp[32];
    unsigned len = 0;
    const char* digits = "0123456789abcdef";
    if (v == 0) {
        tmp[len++] = '0';
    } else {
        while (v > 0 && len < sizeof(tmp)) {
            tmp[len++] = digits[v % base];
            v /= base;
        }
    }
    while (len > 0) {
        ssize_t ignored = write(STDERR_FILENO, &tmp[--len], 1);
        (void)ignored;
    }
}

static void write_state_summary(void) {
    write_str("test_eir2_fuzz: seed=0x");
    write_u64(g_state.seed, 16);
    write_str(" corpus=");
    write_str(g_state.corpus ? g_state.corpus : "?");
    write_str(" iter=");
    write_u64(g_state.iter, 10);
    write_str(" kind=");
    write_str(g_state.kind ? g_state.kind : "?");
    write_str(" len=");
    write_u64(g_state.mut_len, 10);
    write_str(" offsets=[");
    for (unsigned i = 0; i < g_state.offset_count && i < MAX_RECORDED_OFFSETS; i++) {
        if (i > 0) {
            write_str(",");
        }
        write_u64(g_state.offsets[i], 10);
    }
    write_str("]\n");
}

static void crash_or_hang_handler(int sig) {
    write_str(sig == SIGALRM ? "\nHANG (SIGALRM) " : "\nCRASH (sig=");
    if (sig != SIGALRM) {
        write_u64((uint64_t)(sig > 0 ? sig : 0), 10);
        write_str(") ");
    }
    write_state_summary();
    raise(sig);
}

#if EMBER_UNDER_ASAN
static void asan_death_callback(void) {
    write_str("\nASAN_ERROR ");
    write_state_summary();
}
#endif

static void install_signal_handlers(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = crash_or_hang_handler;
    sa.sa_flags = SA_RESETHAND;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGALRM, &sa, NULL);
#if EMBER_UNDER_ASAN
    __sanitizer_set_death_callback(asan_death_callback);
#else
    sigaction(SIGSEGV, &sa, NULL);
    sigaction(SIGABRT, &sa, NULL);
    sigaction(SIGBUS, &sa, NULL);
    sigaction(SIGFPE, &sa, NULL);
#endif
}

static void fuzz_watchdog_set(unsigned secs) {
    alarm(secs);
}
#else
static void install_signal_handlers(void) {
}

static void fuzz_watchdog_set(unsigned secs) {
    (void)secs;
}
#endif

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Mutation helpers

static void record_offset(size_t off) {
    if (g_state.offset_count < MAX_RECORDED_OFFSETS) {
        g_state.offsets[g_state.offset_count++] = off;
    }
}

static void mut_bitflip(uint8_t* buf, size_t len, uint64_t* rng) {
    size_t off = rng_range(rng, len);
    unsigned bit = (unsigned)(xorshift64(rng) & 7u);
    buf[off] ^= (uint8_t)(1u << bit);
    record_offset(off);
}

static void mut_byte_overwrite(uint8_t* buf, size_t len, uint64_t* rng) {
    size_t off = rng_range(rng, len);
    buf[off] = (uint8_t)xorshift64(rng);
    record_offset(off);
}

static void mut_burst(uint8_t* buf, size_t len, uint64_t* rng) {
    unsigned count = 2u + (unsigned)rng_range(rng, 7u);
    for (unsigned i = 0; i < count; i++) {
        size_t off = rng_range(rng, len);
        buf[off] = (uint8_t)xorshift64(rng);
        record_offset(off);
    }
}

static void mut_header_bias(uint8_t* buf, size_t len, uint64_t* rng) {
    size_t win = len < HEADER_BIAS_WINDOW ? len : HEADER_BIAS_WINDOW;
    unsigned count = 1u + (unsigned)rng_range(rng, 4u);
    for (unsigned i = 0; i < count; i++) {
        size_t off = rng_range(rng, win);
        buf[off] ^= (uint8_t)(xorshift64(rng) | 1u);
        record_offset(off);
    }
}

static void mut_interesting_int(uint8_t* buf, size_t len, uint64_t* rng) {
    static const uint32_t k_vals[] = {
        0u, 1u, 0x7fu, 0x80u, 0xffu, 0xffffu, 0x7fffffffu, 0x80000000u, 0xffffffffu,
    };
    uint32_t val = k_vals[rng_range(rng, sizeof(k_vals) / sizeof(k_vals[0]))];
    size_t width = (xorshift64(rng) & 1u) ? 4u : 2u;
    if (len < width) {
        mut_byte_overwrite(buf, len, rng);
        return;
    }
    size_t off = rng_range(rng, len - width + 1u);
    memcpy(buf + off, &val, width);
    record_offset(off);
}

static size_t mut_truncate(size_t len, uint64_t* rng) {
    size_t new_len = rng_range(rng, len);
    record_offset(new_len);
    return new_len;
}

static size_t mut_extend(uint8_t* buf, size_t len, uint64_t* rng) {
    size_t extra = 1u + rng_range(rng, MAX_EXTEND_BYTES);
    for (size_t i = 0; i < extra; i++) {
        buf[len + i] = (uint8_t)xorshift64(rng);
    }
    record_offset(len);
    return len + extra;
}

static size_t mut_splice_delete(uint8_t* buf, size_t len, uint64_t* rng) {
    if (len < 2u) {
        return mut_truncate(len, rng);
    }
    size_t off = rng_range(rng, len - 1u);
    size_t max_del = len - off;
    size_t del_len = 1u + rng_range(rng, max_del < 64u ? max_del : 64u);
    memmove(buf + off, buf + off + del_len, len - off - del_len);
    record_offset(off);
    return len - del_len;
}

static size_t apply_mutation(uint8_t* buf, size_t seed_len, uint64_t* rng) {
    unsigned strategy = (unsigned)rng_range(rng, 8u);
    g_state.offset_count = 0;
    switch (strategy) {
    case 0:
        g_state.kind = "bitflip";
        mut_bitflip(buf, seed_len, rng);
        return seed_len;
    case 1:
        g_state.kind = "byte-overwrite";
        mut_byte_overwrite(buf, seed_len, rng);
        return seed_len;
    case 2:
        g_state.kind = "burst";
        mut_burst(buf, seed_len, rng);
        return seed_len;
    case 3:
        g_state.kind = "header-bias";
        mut_header_bias(buf, seed_len, rng);
        return seed_len;
    case 4:
        g_state.kind = "interesting-int";
        mut_interesting_int(buf, seed_len, rng);
        return seed_len;
    case 5:
        g_state.kind = "truncate";
        return mut_truncate(seed_len, rng);
    case 6:
        g_state.kind = "extend";
        return mut_extend(buf, seed_len, rng);
    default:
        g_state.kind = "splice-delete";
        return mut_splice_delete(buf, seed_len, rng);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Execution & reporting

static void report_failure(const char* reason) {
    fprintf(stderr, "FAIL test_eir2_fuzz: seed=0x%016llx corpus=%s iter=%u kind=%s len=%zu offsets=[",
            (unsigned long long)g_state.seed, g_state.corpus, g_state.iter, g_state.kind, g_state.mut_len);
    for (unsigned i = 0; i < g_state.offset_count; i++) {
        fprintf(stderr, "%s%zu", i ? "," : "", g_state.offsets[i]);
    }
    fprintf(stderr, "]: %s\n", reason);
}

static int check_payload_consistency(const uint8_t* buf, size_t len) {
    char err1[256] = { 0 };
    char err2[256] = { 0 };
    Eir2Module mod;
    int rc1 = eir2_validate_payload(buf, len, NULL, err1, sizeof(err1), NULL);
    int rc2 = eir2_module_parse(buf, len, &mod, err2, sizeof(err2));
    if (rc2 == 0) {
        eir2_module_free(&mod);
    }
    if ((rc1 == 0) != (rc2 == 0)) {
        report_failure("eir2_validate_payload and eir2_module_parse disagreed");
        return -1;
    }
    if (rc1 != 0 && (err1[0] == '\0' || err2[0] == '\0')) {
        report_failure("rejection returned empty error message");
        return -1;
    }
    return 0;
}

static int fuzz_corpus(const char* corpus_name, const uint8_t* seed_data, size_t seed_len, uint64_t* rng,
                       uint32_t iters) {
    uint8_t* scratch = (uint8_t*)malloc(seed_len + MAX_EXTEND_BYTES);
    if (!scratch) {
        fprintf(stderr, "test_eir2_fuzz: OOM allocating scratch buffer\n");
        return -1;
    }

    g_state.corpus = corpus_name;
    for (uint32_t i = 0; i < iters; i++) {
        memcpy(scratch, seed_data, seed_len);
        g_state.iter = i;
        g_state.mut_len = apply_mutation(scratch, seed_len, rng);

        /* Copy into an exact-sized heap allocation so ASAN catches 1-byte
         * over-reads past mut_len (instead of landing in scratch tail slack). */
        uint8_t* exact = NULL;
        if (g_state.mut_len > 0) {
            exact = (uint8_t*)malloc(g_state.mut_len);
            if (!exact) {
                fprintf(stderr, "test_eir2_fuzz: OOM allocating %zu-byte input\n", g_state.mut_len);
                free(scratch);
                return -1;
            }
            memcpy(exact, scratch, g_state.mut_len);
        }

        fuzz_watchdog_set(HANG_WATCHDOG_SECS);
        int rc = check_payload_consistency(exact, g_state.mut_len);
        free(exact);
        if (rc != 0) {
            fuzz_watchdog_set(0);
            free(scratch);
            return -1;
        }
    }

    fuzz_watchdog_set(0);
    free(scratch);
    return 0;
}

static int validate_seed_baseline(const char* label, const uint8_t* data, size_t len) {
    char err[256] = { 0 };
    Eir2Module mod;
    if (eir2_validate_payload(data, len, NULL, err, sizeof(err), NULL) != 0) {
        fprintf(stderr, "test_eir2_fuzz: baseline %s seed rejected: %s\n", label, err);
        return -1;
    }
    if (eir2_module_parse(data, len, &mod, err, sizeof(err)) != 0) {
        fprintf(stderr, "test_eir2_fuzz: baseline %s seed parse failed: %s\n", label, err);
        return -1;
    }
    eir2_module_free(&mod);
    return 0;
}

static int parse_u64_arg(const char* s, int base, uint64_t* out) {
    if (!s || s[0] < '0' || s[0] > '9') {
        return -1;
    }
    errno = 0;
    char* end = NULL;
    unsigned long long val = strtoull(s, &end, base);
    if (errno != 0 || !end || *end != '\0') {
        return -1;
    }
    *out = (uint64_t)val;
    return 0;
}

static int parse_flag_u64(const char* flag, const char* arg, int base, uint64_t max_val, uint64_t* out) {
    uint64_t val = 0;
    if (parse_u64_arg(arg, base, &val) != 0 || val == 0 || val > max_val) {
        fprintf(stderr, "test_eir2_fuzz: invalid %s '%s' (must be 1..%llu)\n", flag, arg, (unsigned long long)max_val);
        return -1;
    }
    *out = val;
    return 0;
}

static int parse_one_flag(int argc, char** argv, int* idx, uint64_t* seed, uint32_t* iters) {
    const char* flag = argv[*idx];
    if (strcmp(flag, "--seed") == 0 && *idx + 1 < argc) {
        return parse_flag_u64("--seed", argv[++(*idx)], 0, UINT64_MAX, seed);
    }
    if (strcmp(flag, "--iters") == 0 && *idx + 1 < argc) {
        uint64_t val = 0;
        if (parse_flag_u64("--iters", argv[++(*idx)], 10, UINT32_MAX, &val) != 0) {
            return -1;
        }
        *iters = (uint32_t)val;
        return 0;
    }
    fprintf(stderr, "test_eir2_fuzz: unknown argument '%s'\n", flag);
    return -1;
}

static int parse_args(int argc, char** argv, const char** seed_path, uint64_t* seed, uint32_t* iters) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <seed.eir2> [--seed <u64>] [--iters <n>]\n", argv[0]);
        return -1;
    }
    *seed_path = argv[1];
    *seed = DEFAULT_SEED;
    *iters = DEFAULT_ITERS;
    for (int i = 2; i < argc; i++) {
        if (parse_one_flag(argc, argv, &i, seed, iters) != 0) {
            return -1;
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    const char* seed_path = NULL;
    uint64_t seed = DEFAULT_SEED;
    uint32_t iters = DEFAULT_ITERS;
    if (parse_args(argc, argv, &seed_path, &seed, &iters) != 0) {
        return 2;
    }

    size_t v7_len = 0;
    uint8_t* v7_seed = fuzz_file_load(seed_path, &v7_len);
    if (!v7_seed) {
        return 1;
    }

    if (validate_seed_baseline("v7-packed", v7_seed, v7_len) != 0) {
        free(v7_seed);
        return 1;
    }

    uint8_t* v6_seed = NULL;
    size_t v6_len = 0;
    if (eir2_wire_is_packed(v7_seed, v7_len)) {
        char err[256] = { 0 };
        Eir2WireOut out = { &v6_seed, &v6_len };
        if (eir2_wire_unpack(v7_seed, v7_len, &out, err, sizeof(err)) != 0) {
            fprintf(stderr, "test_eir2_fuzz: baseline v7->v6 unpack failed: %s\n", err);
            free(v6_seed);
            free(v7_seed);
            return 1;
        }
        if (validate_seed_baseline("v6-unpacked", v6_seed, v6_len) != 0) {
            free(v6_seed);
            free(v7_seed);
            return 1;
        }
    }

    g_state.seed = seed;
    install_signal_handlers();

    uint64_t rng = seed;
    int rc = fuzz_corpus("v7-packed", v7_seed, v7_len, &rng, iters);
    if (rc == 0 && v6_seed) {
        rc = fuzz_corpus("v6-unpacked", v6_seed, v6_len, &rng, iters);
    }

    free(v6_seed);
    free(v7_seed);

    if (rc != 0) {
        return 1;
    }
    printf("test_eir2_fuzz: passed %u x %u iterations (seed=0x%016llx)\n", iters, v6_len ? 2u : 1u,
           (unsigned long long)seed);
    return 0;
}
