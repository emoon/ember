// test_ember_bench_thread.c — unit tests for big.LITTLE thread placement,
// host thread-init hooks, synchronous ember_player_run(), EmEirHeader V6 cost
// hints, JIT/interp profiled cost parity, and ember_bench() / ember_estimate_perf().

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#elif !defined(_WIN32) && !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "eir_test_builder.h"
#include "ember_eir_cost.h"
#include "ember_eir_interp.h"
#include "ember_eir_jit.h"
#include "ember_format.h"
#include "ember_platform.h"
#include "ember_thread.h"
#include <ember/ember.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__linux__)
#include <sched.h>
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

// ---- Env var helpers ----------------------------------------------------

static void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val) {
        setenv(name, val, 1);
    } else {
        unsetenv(name);
    }
#endif
}

// ---- Helpers to build synthetic V5/V6 .emr images -----------------------

typedef struct {
    uint32_t header_size;
    uint32_t cost_avg;
    uint32_t cost_peak;
    uint32_t cost_par_pct;
    int include_parallel_for;
} SynthSpec;

static void emit_synth_parallel_module(ModB* mb, uint32_t s_entry, uint32_t f_p0, uint32_t f_p1) {
    const EirType wparams[2] = { EIR_T_I32, EIR_T_I32 };
    uint32_t s_worker = mb_sig(mb, wparams, 2, NULL, 0);
    const uint32_t fidxs[1] = { 1u };
    uint32_t par_tidx = mb_icall(mb, s_worker, fidxs, 1u);

    FnB* f0 = mb_fn(mb, s_entry, 1u, 6u, 0u);
    buf_u8(&f0->ops, (uint8_t)EIR_OP_CALL_RUNTIME);
    buf_u8(&f0->ops, EIR_CALL_HAS_IMM);
    buf_u8(&f0->ops, 0x07u);
    buf_uleb(&f0->imms, EIR_INTRIN_HOST_PARALLEL_FOR);
    buf_sleb(&f0->imms, (int64_t)par_tidx);
    buf_sleb(&f0->imms, 8);
    buf_sleb(&f0->imms, 0x10000);
    em_mov_imm_i(f0, EIR_T_I32, 4, 16);
    unsigned hc_args[1] = { 4 };
    em_call_runtime(f0, EIR_INTRIN_HOST_COMMIT, 0, 0, 5, hc_args, 1);
    em_ret_void(f0);

    FnB* f1 = mb_fn(mb, s_worker, 2u, 4u, 3u);
    em_mov_imm_pool(f1, EIR_T_F64, 0, f_p0);
    em_mov_imm_pool(f1, EIR_T_F64, 1, f_p1);
    em_call_math(f1, EIR_MATH_SIN, EIR_T_F64, 0, 0, 2, 0, 0, 0);
    em_val2(f1, EIR_OP_FADD, EIR_T_F64, EIR_T_F64, 2, 2, 1);
    em_val2_ri(f1, EIR_OP_SHL, EIR_T_I32, EIR_T_I32, 2, 0, 4);
    em_val2(f1, EIR_OP_ADD, EIR_T_I32, EIR_T_I32, 3, 1, 2);
    em_val1(f1, EIR_OP_FPTRUNC, EIR_T_F32, EIR_T_F64, 2, 2);
    em_store(f1, EIR_T_F32, 2, 1, 3, 0);
    em_store(f1, EIR_T_F32, 2, 1, 3, 4);
    em_store(f1, EIR_T_F32, 2, 1, 3, 8);
    em_store(f1, EIR_T_F32, 2, 1, 3, 12);
    em_br(f1, 1u);
    em_ret_void(f1);
}

static void emit_synth_serial_module(ModB* mb, uint32_t s_entry, uint32_t f_p0) {
    FnB* f0 = mb_fn(mb, s_entry, 3u, 6u, 2u);
    // Include a large MEMSET (131072 bytes at 0x20000 -> block weight >= 4096)
    // to exercise the AArch64 large-immediate block-cost path as well as x64.
    em_mov_imm_i(f0, EIR_T_I32, 0, 0x20000);
    buf_u8(&f0->ops, (uint8_t)EIR_OP_MEMSET);
    buf_u8(&f0->ops, EIR_MEM_HAS_BASE);
    buf_u8(&f0->regs, 0);
    buf_sleb(&f0->imms, 0);
    buf_sleb(&f0->imms, 0);
    buf_uleb(&f0->imms, 131072u);

    em_mov_imm_i(f0, EIR_T_I32, 0, 0x10000);
    em_mov_imm_i(f0, EIR_T_I32, 1, 0x3e800000);
    em_mov_imm_i(f0, EIR_T_I32, 2, (int32_t)0xbe800000u);
    em_mov_imm_pool(f0, EIR_T_F64, 0, f_p0);
    em_call_math(f0, EIR_MATH_EXP2, EIR_T_F64, 0, 0, 1, 0, 0, 0);
    em_mov_imm_i(f0, EIR_T_I32, 3, 0);
    em_br(f0, 1u);

    em_val2_ri(f0, EIR_OP_SHL, EIR_T_I32, EIR_T_I32, 4, 3, 3);
    em_val2(f0, EIR_OP_ADD, EIR_T_I32, EIR_T_I32, 4, 0, 4);
    em_store(f0, EIR_T_I32, 1, 1, 4, 0);
    em_store(f0, EIR_T_I32, 2, 1, 4, 4);
    em_val2_ri(f0, EIR_OP_ADD, EIR_T_I32, EIR_T_I32, 3, 3, 1);
    em_br_cmp_i(f0, EIR_T_I32, EIR_ICMP_ULT, 3, 1, 0, 16, 1u, 2u);

    em_mov_imm_i(f0, EIR_T_I32, 4, 8);
    unsigned hc_args[1] = { 4 };
    em_call_runtime(f0, EIR_INTRIN_HOST_COMMIT, 0, 0, 5, hc_args, 1);
    em_call_runtime(f0, EIR_INTRIN_HOST_COMMIT, 0, 0, 5, hc_args, 1);
    em_ret_void(f0);
}

static size_t build_synth_eir_payload(uint8_t* out, size_t out_cap, int include_parallel_for) {
    ModB mb;
    mb_init(&mb);

    uint32_t s_entry = mb_sig(&mb, NULL, 0, NULL, 0);
    uint32_t f_p0 = mb_f64(&mb, 0.25);
    uint32_t f_p1 = mb_f64(&mb, 0.5);
    if (include_parallel_for) {
        emit_synth_parallel_module(&mb, s_entry, f_p0, f_p1);
    } else {
        emit_synth_serial_module(&mb, s_entry, f_p0);
    }

    Buf raw = mb_finish(&mb);
    mb_free(&mb);
    size_t n = (raw.len <= out_cap) ? raw.len : 0u;
    if (n > 0u) {
        memcpy(out, raw.data, n);
    }
    buf_free(&raw);
    return n;
}

static size_t build_synth_emr(uint8_t* out, size_t out_cap, const SynthSpec* spec) {
    uint8_t eir_pay[2048];
    size_t eir_len = build_synth_eir_payload(eir_pay, sizeof(eir_pay), spec->include_parallel_for);
    if (eir_len == 0u) {
        return 0u;
    }

    EmMeta meta;
    memset(&meta, 0, sizeof(meta));
    meta.generator_id = EMBER_GEN_4KLANG;
    meta.sample_rate = 44100u;
    meta.total_samples = 16u;
    meta.num_channels = 2u;
    meta.output_sample_size = 4u;

    EmPdatHeader pdat = { .data_size = 0u, .data_base_va = 0x1000u };

    EmEirHeader eh;
    memset(&eh, 0, sizeof(eh));
    eh.header_size = spec->header_size;
    eh.flat_base_va = 0x1000u;
    eh.flat_region_size = 0x50000u;
    eh.output_va = 0x10000u;
    eh.initial_esp = 0x1f000u;
    eh.cursor_va = 0x1f004u;
    eh.flags = EMBER_EIR_FLAG_PROGRESSIVE | EMBER_EIR_FLAG_HOST_COMMIT;
    eh.master_ring_frames = 64u;
    eh.cost_avg_kwork_per_sec = spec->cost_avg;
    eh.cost_peak_kwork_per_sec = spec->cost_peak;
    eh.cost_par_pct = spec->cost_par_pct;

    size_t eir_sec_size = spec->header_size + eir_len;
    size_t hdr_table = sizeof(EmFileHeader) + 3u * sizeof(EmSectionEntry);
    size_t off_meta = hdr_table;
    size_t off_pdat = off_meta + sizeof(meta);
    size_t off_eir = off_pdat + sizeof(pdat);
    size_t total = off_eir + eir_sec_size;
    if (total > out_cap) {
        return 0u;
    }

    EmFileHeader fh = {
        .magic = EMBER_MAGIC,
        .version = EMBER_VERSION,
        .engine_id = 0u,
        .section_count = 3u,
    };
    EmSectionEntry secs[3] = {
        { EMBER_SECT_META, (uint32_t)off_meta, (uint32_t)sizeof(meta), EMBER_COMP_NONE, (uint32_t)sizeof(meta) },
        { EMBER_SECT_PDAT, (uint32_t)off_pdat, (uint32_t)sizeof(pdat), EMBER_COMP_NONE, (uint32_t)sizeof(pdat) },
        { EMBER_SECT_EIR, (uint32_t)off_eir, (uint32_t)eir_sec_size, EMBER_COMP_NONE, (uint32_t)eir_sec_size },
    };

    memcpy(out, &fh, sizeof(fh));
    memcpy(out + sizeof(fh), secs, sizeof(secs));
    memcpy(out + off_meta, &meta, sizeof(meta));
    memcpy(out + off_pdat, &pdat, sizeof(pdat));
    memset(out + off_eir, 0, spec->header_size);
    size_t copy_eh = (spec->header_size < sizeof(eh)) ? spec->header_size : sizeof(eh);
    memcpy(out + off_eir, &eh, copy_eh);
    memcpy(out + off_eir + spec->header_size, eir_pay, eir_len);
    return total;
}

// ---- 1. Big-core topology classification tests --------------------------

static void check_big_cpu_case(const char* label, const uint32_t* scores, uint32_t count, int exp_hetero,
                               uint32_t exp_big_cnt, uint32_t exp_mask) {
    uint8_t sel[16];
    uint32_t big_cnt = 0;
    int h = ember_thread_select_big_cpus(scores, count, sel, &big_cnt);
    CHECK(h == exp_hetero && big_cnt == exp_big_cnt, "%s: hetero=%d (exp %d), big=%u (exp %u)", label, h, exp_hetero,
          big_cnt, exp_big_cnt);
    uint32_t got_mask = 0u;
    for (uint32_t i = 0; i < count; i++) {
        if (sel[i]) {
            got_mask |= (1u << i);
        }
    }
    CHECK(got_mask == exp_mask, "%s: mask=0x%x (exp 0x%x)", label, got_mask, exp_mask);
}

static void test_big_cpu_selection(void) {
    const uint32_t homo[8] = { 1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024 };
    check_big_cpu_case("homogeneous 8-core", homo, 8, 0, 8u, 0xFFu);

    const uint32_t rk3588[8] = { 409, 409, 409, 409, 1024, 1024, 1024, 1024 };
    check_big_cpu_case("RK3588 4xA55+4xA76", rk3588, 8, 1, 4u, 0xF0u);

    const uint32_t rk3399[6] = { 446, 446, 446, 446, 1024, 1024 };
    check_big_cpu_case("RK3399 4xA53+2xA72", rk3399, 6, 1, 2u, 0x30u);

    const uint32_t tri_134[8] = { 250, 250, 250, 250, 760, 760, 760, 1024 };
    check_big_cpu_case("3-tier 1+3+4 (1024/760/250)", tri_134, 8, 1, 4u, 0xF0u);

    const uint32_t tri_143[8] = { 325, 325, 325, 828, 828, 828, 828, 1024 };
    check_big_cpu_case("3-tier 1+4+3 (1024/828/325)", tri_143, 8, 1, 5u, 0xF8u);

    const uint32_t tri_224[8] = { 250, 250, 250, 250, 760, 760, 1024, 1024 };
    check_big_cpu_case("3-tier 2+2+4 (1024/760/250)", tri_224, 8, 1, 4u, 0xF0u);

    const uint32_t x86_pe[8] = { 5200, 5200, 5200, 5200, 3800, 3800, 3800, 3800 };
    check_big_cpu_case("x86 4P+4E (5200/3800)", x86_pe, 8, 1, 4u, 0x0Fu);

    const uint32_t masked_little[8] = { 409, 409, 409, 409, 0, 0, 0, 0 };
    check_big_cpu_case("taskset little-only", masked_little, 8, 0, 4u, 0x0Fu);

    const uint32_t zeros[4] = { 0, 0, 0, 0 };
    check_big_cpu_case("missing sysfs", zeros, 4, 0, 0u, 0x00u);
}

// ---- 2. Thread policy, overrides & init callback tests ------------------

typedef struct {
    EmberAtomicInt render_calls;
    EmberAtomicInt par_calls;
    EmberAtomicInt bench_calls;
    EmberAtomicInt bad_index;
} ThreadHookStats;

static void bump_atomic(EmberAtomicInt* counter) {
    (void)ember_atomic_int_fetch_add(counter, 1);
}

static void record_role_call(ThreadHookStats* st, EmberAtomicInt* counter, int index_ok) {
    bump_atomic(counter);
    if (!index_ok) {
        ember_atomic_int_store_rel(&st->bad_index, 1);
    }
}

static void test_thread_hook(EmThreadRole role, uint32_t worker_index, void* ud) {
    ThreadHookStats* st = (ThreadHookStats*)ud;
    if (role == EMBER_THREAD_RENDER) {
        record_role_call(st, &st->render_calls, worker_index == 0u);
    } else if (role == EMBER_THREAD_PARALLEL_HELPER) {
        record_role_call(st, &st->par_calls, worker_index != 0u);
    } else if (role == EMBER_THREAD_BENCH) {
        record_role_call(st, &st->bench_calls, worker_index == 0u);
    }
}

static void check_parallel_threads_override(const EmSong* par_song) {
    const char* saved = getenv("EMBER_PARALLEL_THREADS");
    char saved_copy[32] = { 0 };
    if (saved) {
        snprintf(saved_copy, sizeof(saved_copy), "%s", saved);
    }

    set_env_var("EMBER_PARALLEL_THREADS", "1");
    EmBenchResult b1 = ember_bench();
    CHECK(b1.parallel_workers == 1u, "EMBER_PARALLEL_THREADS=1 forces bench parallel_workers=1 (got %u)",
          b1.parallel_workers);
    if (b1.is_jit) {
        ThreadHookStats st1;
        memset(&st1, 0, sizeof(st1));
        ember_set_thread_init_callback(test_thread_hook, &st1);
        EmPlayer* p1 = ember_player_create(par_song);
        if (p1) {
            float pcm[32];
            CHECK(ember_player_render_all(p1, pcm) == 0, "EMBER_PARALLEL_THREADS=1 render ok");
            CHECK(ember_atomic_int_load_acq(&st1.par_calls) == 0, "EMBER_PARALLEL_THREADS=1 spawns 0 helpers");
            ember_player_destroy(p1);
        }
        ember_set_thread_init_callback(NULL, NULL);
    }

    set_env_var("EMBER_PARALLEL_THREADS", "2");
    EmBenchResult b2 = ember_bench();
    if (b2.is_jit) {
        CHECK(b2.parallel_workers == 2u, "EMBER_PARALLEL_THREADS=2 sets bench parallel_workers=2 (got %u)",
              b2.parallel_workers);
    } else {
        CHECK(b2.parallel_workers == 1u, "interp keeps parallel_workers=1 under EMBER_PARALLEL_THREADS=2");
    }

    set_env_var("EMBER_PARALLEL_THREADS", saved ? saved_copy : NULL);
}

#if defined(__linux__)
typedef struct {
    const EmSong* song;
    uint32_t observed_prefer_big;
    uint32_t observed_os_default;
    int32_t run_rc;
} PinnedCallerArgs;

static EMBER_THREAD_RET pinned_caller_worker(void* arg) {
    PinnedCallerArgs* a = (PinnedCallerArgs*)arg;
    cpu_set_t one;
    CPU_ZERO(&one);
    cpu_set_t cur;
    CPU_ZERO(&cur);
    if (sched_getaffinity(0, sizeof(cur), &cur) == 0) {
        for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
            if (CPU_ISSET(cpu, &cur)) {
                CPU_SET(cpu, &one);
                break;
            }
        }
        (void)sched_setaffinity(0, sizeof(one), &one);
    }
    ember_set_thread_policy(EMBER_THREAD_POLICY_PREFER_BIG);
    a->observed_prefer_big = ember_thread_preferred_worker_count(EMBER_PARALLEL_MAX_WORKERS);
    ember_set_thread_policy(EMBER_THREAD_POLICY_OS_DEFAULT);
    a->observed_os_default = ember_thread_preferred_worker_count(EMBER_PARALLEL_MAX_WORKERS);
    ember_set_thread_policy(EMBER_THREAD_POLICY_PREFER_BIG);
    EmPlayer* p = ember_player_create(a->song);
    if (p) {
        a->run_rc = ember_player_run(p);
        ember_player_destroy(p);
    }
    EMBER_THREAD_RETURN();
}

static void check_dynamic_affinity_narrowing(uint32_t baseline) {
    cpu_set_t orig_mask, one_mask;
    CPU_ZERO(&orig_mask);
    CPU_ZERO(&one_mask);
    if (sched_getaffinity(0, sizeof(orig_mask), &orig_mask) != 0 || CPU_COUNT(&orig_mask) <= 1) {
        return;
    }
    for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
        if (CPU_ISSET(cpu, &orig_mask)) {
            CPU_SET(cpu, &one_mask);
            break;
        }
    }
    if (sched_setaffinity(0, sizeof(one_mask), &one_mask) == 0) {
        uint32_t narrowed = ember_thread_preferred_worker_count(EMBER_PARALLEL_MAX_WORKERS);
        (void)sched_setaffinity(0, sizeof(orig_mask), &orig_mask);
        uint32_t restored = ember_thread_preferred_worker_count(EMBER_PARALLEL_MAX_WORKERS);
        CHECK(narrowed == 1u && restored == baseline,
              "dynamic affinity narrowing/restoration works (narrowed=%u, restored=%u, baseline=%u)", narrowed,
              restored, baseline);
    }
}

static void check_pinned_caller_parallel_helpers(const EmSong* par_song, const EmBenchResult* bench) {
    uint32_t baseline = ember_thread_preferred_worker_count(EMBER_PARALLEL_MAX_WORKERS);
    if (baseline <= 1u) {
        return;
    }

    ThreadHookStats st;
    memset(&st, 0, sizeof(st));
    ember_set_thread_init_callback(test_thread_hook, &st);

    PinnedCallerArgs a = { .song = par_song, .observed_prefer_big = 0u, .observed_os_default = 0u, .run_rc = -1 };
    EmberThread th;
    if (ember_thread_create(&th, pinned_caller_worker, &a) != 0) {
        CHECK(0, "spawned pinned caller thread");
        ember_set_thread_init_callback(NULL, NULL);
        return;
    }
    ember_thread_join(th);
    ember_set_thread_init_callback(NULL, NULL);

    CHECK(a.observed_prefer_big == baseline, "pinned caller PREFER_BIG keeps baseline (%u vs %u)",
          a.observed_prefer_big, baseline);
    CHECK(a.observed_os_default == 1u, "pinned caller OS_DEFAULT uses inherited 1-CPU mask (got %u)",
          a.observed_os_default);
    CHECK(a.run_rc == 0, "pinned caller ember_player_run succeeded");
    if (bench->is_jit && bench->parallel_workers > 1u) {
        CHECK(ember_atomic_int_load_acq(&st.par_calls) >= 1,
              "pinned caller still spawns HOST_PARALLEL_FOR helpers");
    }
    check_dynamic_affinity_narrowing(baseline);
}
#endif

static void test_thread_policy_and_callbacks(void) {
    CHECK(ember_get_thread_policy() == EMBER_THREAD_POLICY_PREFER_BIG, "default thread policy is PREFER_BIG");
    ember_set_thread_policy(EMBER_THREAD_POLICY_OS_DEFAULT);
    CHECK(ember_get_thread_policy() == EMBER_THREAD_POLICY_OS_DEFAULT, "thread policy updates to OS_DEFAULT");
    ember_set_thread_policy(EMBER_THREAD_POLICY_PREFER_BIG);
    CHECK(ember_get_thread_policy() == EMBER_THREAD_POLICY_PREFER_BIG, "thread policy restores to PREFER_BIG");

    ThreadHookStats stats;
    memset(&stats, 0, sizeof(stats));
    ember_set_thread_init_callback(test_thread_hook, &stats);

    EmBenchResult bench = ember_bench();
    CHECK(bench.single_kwork_per_sec > 0.0, "ember_bench() returned positive throughput");
    CHECK(ember_atomic_int_load_acq(&stats.bench_calls) == 1, "bench hook invoked once with EMBER_THREAD_BENCH");

    uint8_t img[4096];
    SynthSpec spec = { EMBER_EIR_HEADER_SIZE_V6, 100000u, 120000u, 80u, 1 };
    size_t sz = build_synth_emr(img, sizeof(img), &spec);
    CHECK(sz > 0u, "built synthetic parallel .emr");

    EmLoadResult lr = ember_load_memory(img, sz);
    CHECK(lr.status == EMBER_LOAD_OK && lr.song != NULL, "loaded synthetic parallel .emr");
    if (lr.song) {
        EmPlayer* p = ember_player_create(lr.song);
        CHECK(p != NULL, "created player for parallel .emr");
        if (p) {
            float pcm[32];
            int32_t rc = ember_player_render_all(p, pcm);
            CHECK(rc == 0, "parallel .emr rendered cleanly");
            CHECK(ember_atomic_int_load_acq(&stats.render_calls) == 1, "render hook invoked with EMBER_THREAD_RENDER");
            if (bench.is_jit && bench.parallel_workers > 1u) {
                CHECK(ember_atomic_int_load_acq(&stats.par_calls) >= 1,
                      "parallel helper hook invoked with EMBER_THREAD_PARALLEL_HELPER");
            }
            ember_player_destroy(p);
        }
        ember_set_thread_init_callback(NULL, NULL);
        check_parallel_threads_override(lr.song);
#if defined(__linux__)
        check_pinned_caller_parallel_helpers(lr.song, &bench);
#endif
        ember_free(lr.song);
    }

    CHECK(ember_atomic_int_load_acq(&stats.bad_index) == 0, "worker_index values matched thread roles");
    ember_set_thread_init_callback(NULL, NULL);
}

// ---- 3. Synchronous ember_player_run() test -----------------------------

typedef struct {
    EmPlayer* player;
    int32_t run_rc;
} RunThreadArgs;

static EMBER_THREAD_RET run_on_caller_thread(void* arg) {
    RunThreadArgs* a = (RunThreadArgs*)arg;
    a->run_rc = ember_player_run(a->player);
    EMBER_THREAD_RETURN();
}

static void wait_frames_at_least(const EmPlayer* p, uint32_t min_frames) {
    for (int i = 0; i < 500 && ember_player_frames_available(p) < min_frames; i++) {
        ember_sleep_ms(1u);
    }
}

static void run_sync_session_checks(EmPlayer* p) {
    ember_player_set_lead_frames(p, 8u);
    RunThreadArgs args = { .player = p, .run_rc = -99 };
    EmberThread th;
    if (ember_thread_create(&th, run_on_caller_thread, &args) != 0) {
        CHECK(0, "spawned caller-owned decoder thread");
        return;
    }

    wait_frames_at_least(p, 8u);
    if (ember_player_frames_available(p) < 8u) {
        CHECK(0, "ember_player_run published first chunk");
        ember_player_cancel(p);
        ember_thread_join(th);
        return;
    }
    CHECK(ember_player_seek(p, 4u) == -1, "ember_player_seek returns -1 while ember_player_run is active");
    CHECK(ember_player_start(p) == -1, "ember_player_start returns -1 while ember_player_run is active");
    CHECK(ember_player_run(p) == -1, "concurrent ember_player_run returns -1 while active");
    uint8_t dummy_dls[4] = { 0 };
    CHECK(ember_player_set_gmdls_data(p, dummy_dls, sizeof(dummy_dls)) == -1,
          "ember_player_set_gmdls_data returns -1 while ember_player_run is active");

    float pcm[32] = { 0 };
    CHECK(ember_player_read(p, 0u, 8u, pcm) == 8u, "read first 8 frames from ember_player_run");
    wait_frames_at_least(p, 16u);
    CHECK(ember_player_read(p, 8u, 8u, pcm + 16u) == 8u, "read remaining 8 frames from ember_player_run");

    ember_thread_join(th);
    CHECK(args.run_rc == 0 && ember_player_is_done(p), "ember_player_run completed cleanly");
    CHECK(fabsf(pcm[0] - 0.25f) < 1e-6f && fabsf(pcm[1] - (-0.25f)) < 1e-6f, "ember_player_run stereo PCM exact");

    // Second run on the same player resets & re-seeds cleanly.
    ember_player_set_lead_frames(p, 32u);
    CHECK(ember_player_run(p) == 0, "second ember_player_run succeeded");
    float pcm2[32] = { 0 };
    CHECK(ember_player_read(p, 0u, 16u, pcm2) == 16u, "second run read all 16 frames");
    CHECK(memcmp(pcm, pcm2, sizeof(pcm)) == 0, "second ember_player_run PCM matches first");
}

static void check_destroy_during_paced_run(const EmSong* song) {
    for (int iter = 0; iter < 4; iter++) {
        EmPlayer* p = ember_player_create(song);
        if (!p) {
            CHECK(0, "created player for destroy-during-run test");
            return;
        }
        ember_player_set_lead_frames(p, 8u);
        RunThreadArgs args = { .player = p, .run_rc = -99 };
        EmberThread th;
        if (ember_thread_create(&th, run_on_caller_thread, &args) != 0) {
            CHECK(0, "spawned paced run thread");
            ember_player_destroy(p);
            return;
        }
        wait_frames_at_least(p, 8u);
        uint32_t avail = ember_player_frames_available(p);
        CHECK(avail >= 8u, "paced run entered and published frames before destroy");
        if (avail < 8u) {
            // Avoid freeing under an unentered run thread if the poll timed out.
            ember_player_cancel(p);
            ember_thread_join(th);
            ember_player_destroy(p);
            return;
        }
        // Destroy must cancel and wait for ember_player_run() to exit before freeing.
        ember_player_destroy(p);
        ember_thread_join(th);
        CHECK(args.run_rc == EMBER_PLAYER_CANCELLED || args.run_rc == 0,
              "destroy-during-run completed cleanly (rc=%d)", args.run_rc);
    }
}

typedef struct {
    EmPlayer* player;
    EmberAtomicInt run1_rc;
    EmberAtomicInt run2_started;
    EmberAtomicInt run2_rc;
    EmberAtomicInt join_entered;
    EmberAtomicInt joined;
} JoinReplayArgs;

static EMBER_THREAD_RET run_twice_thread_fn(void* ud) {
    JoinReplayArgs* a = (JoinReplayArgs*)ud;
    ember_atomic_int_store_rel(&a->run1_rc, ember_player_run(a->player));
    ember_atomic_int_store_rel(&a->run2_started, 1);
    ember_atomic_int_store_rel(&a->run2_rc, ember_player_run(a->player));
    EMBER_THREAD_RETURN();
}

static EMBER_THREAD_RET join_once_thread_fn(void* ud) {
    JoinReplayArgs* a = (JoinReplayArgs*)ud;
    ember_atomic_int_store_rel(&a->join_entered, 1);
    ember_player_join(a->player);
    ember_atomic_int_store_rel(&a->joined, 1);
    EMBER_THREAD_RETURN();
}

static void check_join_versus_replay(const EmSong* song) {
    EmPlayer* p = ember_player_create(song);
    if (!p) {
        CHECK(0, "created player for join-vs-replay test");
        return;
    }
    ember_player_set_lead_frames(p, 8u);
    JoinReplayArgs a
        = { .player = p, .run1_rc = -99, .run2_started = 0, .run2_rc = -99, .join_entered = 0, .joined = 0 };
    EmberThread th_run, th_join;
    if (ember_thread_create(&th_run, run_twice_thread_fn, &a) != 0) {
        CHECK(0, "spawned replay thread");
        ember_player_destroy(p);
        return;
    }
    wait_frames_at_least(p, 8u);
    if (ember_thread_create(&th_join, join_once_thread_fn, &a) != 0) {
        CHECK(0, "spawned join thread");
        ember_player_cancel(p);
        ember_thread_join(th_run);
        ember_player_destroy(p);
        return;
    }
    // Wait until the join thread is scheduled and entering ember_player_join()
    // while run 1 is still blocked on lead_frames=8, then drain run 1.
    for (int i = 0; i < 200 && ember_atomic_int_load_acq(&a.join_entered) == 0; i++) {
        ember_sleep_ms(1u);
    }
    ember_sleep_ms(10u);
    float pcm[32] = { 0 };
    (void)ember_player_read(p, 0u, 8u, pcm);
    (void)ember_player_read(p, 8u, 8u, pcm + 16u);

    // Wait for run 2 to begin (it blocks undrained on lead_frames=8), and
    // verify join from run 1 still returns without attaching to run 2.
    for (int i = 0; i < 200 && ember_atomic_int_load_acq(&a.run2_started) == 0; i++) {
        ember_sleep_ms(5u);
    }
    for (int i = 0; i < 200 && ember_atomic_int_load_acq(&a.joined) == 0; i++) {
        ember_sleep_ms(5u);
    }
    CHECK(ember_atomic_int_load_acq(&a.run2_started) == 1, "replay run 2 started after run 1");
    CHECK(ember_atomic_int_load_acq(&a.joined) == 1,
          "ember_player_join() returns after run 1 without attaching to undrained run 2");

    ember_player_cancel(p);
    ember_thread_join(th_join);
    ember_thread_join(th_run);
    CHECK(ember_atomic_int_load_acq(&a.run1_rc) == 0, "replay run 1 succeeded");
    ember_player_destroy(p);
}

static void test_player_run_synchronous(void) {
    uint8_t img[4096];
    SynthSpec spec = { EMBER_EIR_HEADER_SIZE_V6, 50000u, 60000u, 0u, 0 };
    EmLoadResult lr = ember_load_memory(img, build_synth_emr(img, sizeof(img), &spec));
    CHECK(lr.status == EMBER_LOAD_OK && lr.song != NULL, "loaded song for ember_player_run");
    if (!lr.song) {
        return;
    }

    EmPlayer* p = ember_player_create(lr.song);
    CHECK(p != NULL, "created player for ember_player_run");
    if (p) {
        run_sync_session_checks(p);
        ember_player_destroy(p);
    }

    check_destroy_during_paced_run(lr.song);
    check_join_versus_replay(lr.song);

    EmPlayer* p2 = ember_player_create(lr.song);
    if (p2) {
        ember_player_cancel(p2);
        CHECK(ember_player_run(p2) == EMBER_PLAYER_CANCELLED,
              "pre-cancelled ember_player_run returns EMBER_PLAYER_CANCELLED");
        ember_player_destroy(p2);
    }

    ember_free(lr.song);
}

// ---- 4. EmEirHeader V5/V6 parsing & validation tests --------------------

static void check_invalid_bench_estimates(const EmSong* song) {
    EmBenchResult b_nan = { .single_kwork_per_sec = (double)NAN, .parallel_workers = 1u, .is_jit = true };
    EmBenchResult b_inf = { .single_kwork_per_sec = (double)INFINITY, .parallel_workers = 1u, .is_jit = true };
    CHECK(!ember_estimate_perf(&b_nan, song).has_hint, "NaN bench throughput returns has_hint == false");
    CHECK(!ember_estimate_perf(&b_inf, song).has_hint, "Inf bench throughput returns has_hint == false");
}

static void check_v6_perf_estimates(const EmSong* song) {
    EmSongCost cost = ember_song_cost(song);
    CHECK(cost.cost_avg_kwork_per_sec == 400000u && cost.cost_peak_kwork_per_sec == 500000u
              && cost.cost_par_pct == 80u,
          "V6 header exposes cost hints via ember_song_cost");

    EmBenchResult b1 = { .single_kwork_per_sec = 1000000.0, .parallel_workers = 1u, .is_jit = true };
    EmPerfEstimate e1 = ember_estimate_perf(&b1, song);
    CHECK(e1.has_hint && e1.assumes_jit && e1.can_realtime && fabs(e1.rt_ratio_peak - 2.0) < 1e-6
              && fabs(e1.rt_ratio_avg - 2.5) < 1e-6 && e1.estimated_render_sec > 0.0,
          "single-thread ember_estimate_perf ratios and render_sec exact");
    check_invalid_bench_estimates(song);

    EmBenchResult bslow = { .single_kwork_per_sec = 300000.0, .parallel_workers = 1u, .is_jit = true };
    EmPerfEstimate eslow = ember_estimate_perf(&bslow, song);
    CHECK(eslow.has_hint && !eslow.can_realtime && fabs(eslow.rt_ratio_peak - 0.6) < 1e-6,
          "slow host flagged can_realtime == false");

    EmBenchResult b4 = { .single_kwork_per_sec = 300000.0, .parallel_workers = 4u, .is_jit = true };
    EmPerfEstimate e4 = ember_estimate_perf(&b4, song);
    CHECK(e4.has_hint && fabs(e4.rt_ratio_peak - eslow.rt_ratio_peak) < 1e-6 && !e4.can_realtime
              && e4.rt_ratio_avg > eslow.rt_ratio_avg * 2.0,
          "4-core JIT host applies parallel speedup to avg while keeping conservative serial peak");

    EmBenchResult b_interp = { .single_kwork_per_sec = 300000.0, .parallel_workers = 4u, .is_jit = false };
    EmPerfEstimate e_interp = ember_estimate_perf(&b_interp, song);
    CHECK(!e_interp.assumes_jit && fabs(e_interp.rt_ratio_peak - eslow.rt_ratio_peak) < 1e-6
              && fabs(e_interp.rt_ratio_avg - eslow.rt_ratio_avg) < 1e-6,
          "interpreter estimate marks assumes_jit=false and does not apply JIT parallel speedup");
}

static void check_rejected_v6_case(const char* label, const SynthSpec* spec) {
    uint8_t img[4096];
    size_t sz = build_synth_emr(img, sizeof(img), spec);
    EmLoadResult r = ember_load_memory(img, sz);
    CHECK(r.status == EMBER_LOAD_UNRUNNABLE, "%s marked unrunnable", label);
    ember_free(r.song);
}

static void test_v5_v6_header_parsing(void) {
    uint8_t img[4096];

    SynthSpec v5 = { EMBER_EIR_HEADER_SIZE_V5, 0u, 0u, 0u, 0 };
    EmLoadResult r5 = ember_load_memory(img, build_synth_emr(img, sizeof(img), &v5));
    CHECK(r5.status == EMBER_LOAD_OK && r5.song != NULL, "V5 header loads cleanly");
    if (r5.song) {
        EmSongCost cost = ember_song_cost(r5.song);
        CHECK(cost.cost_avg_kwork_per_sec == 0u && cost.cost_peak_kwork_per_sec == 0u && cost.cost_par_pct == 0u,
              "V5 header defaults cost hints to 0");
        EmBenchResult b = { .single_kwork_per_sec = 1000000.0, .parallel_workers = 4u, .is_jit = true };
        CHECK(!ember_estimate_perf(&b, r5.song).has_hint, "V5 unprofiled song reports has_hint == false");
        ember_free(r5.song);
    }

    SynthSpec v6 = { EMBER_EIR_HEADER_SIZE_V6, 400000u, 500000u, 80u, 0 };
    EmLoadResult r6 = ember_load_memory(img, build_synth_emr(img, sizeof(img), &v6));
    CHECK(r6.status == EMBER_LOAD_OK && r6.song != NULL, "V6 header loads cleanly");
    if (r6.song) {
        check_v6_perf_estimates(r6.song);
        ember_free(r6.song);
    }

    SynthSpec bad64 = { 64u, 100u, 100u, 0u, 0 };
    SynthSpec bad68 = { 68u, 100u, 100u, 0u, 0 };
    SynthSpec bad_par = { EMBER_EIR_HEADER_SIZE_V6, 100u, 100u, 101u, 0 };
    check_rejected_v6_case("truncated V6 header_size 64", &bad64);
    check_rejected_v6_case("truncated V6 header_size 68", &bad68);
    check_rejected_v6_case("cost_par_pct=101", &bad_par);

    // Inconsistent V6 hints where peak < avg must clamp peak >= avg so
    // can_realtime cannot return true when throughput is below average cost.
    SynthSpec peak_lt_avg = { EMBER_EIR_HEADER_SIZE_V6, 800000u, 200000u, 0u, 0 };
    EmLoadResult r_inv = ember_load_memory(img, build_synth_emr(img, sizeof(img), &peak_lt_avg));
    CHECK(r_inv.status == EMBER_LOAD_OK && r_inv.song != NULL, "loaded V6 with peak < avg");
    if (r_inv.song) {
        EmBenchResult b_mid = { .single_kwork_per_sec = 500000.0, .parallel_workers = 1u, .is_jit = true };
        EmPerfEstimate e_inv = ember_estimate_perf(&b_mid, r_inv.song);
        CHECK(e_inv.has_hint && !e_inv.can_realtime && fabs(e_inv.rt_ratio_peak - e_inv.rt_ratio_avg) < 1e-6,
              "peak < avg clamps peak to avg (rt_peak=%.3f, rt_avg=%.3f, can_rt=%d)", e_inv.rt_ratio_peak,
              e_inv.rt_ratio_avg, (int)e_inv.can_realtime);
        ember_free(r_inv.song);
    }
}

// ---- 5. Exact parity between JIT-profiled and interp-profiled cost ------

typedef struct {
    const uint64_t* counter;
    uint64_t prev;
    uint64_t deltas[16];
    uint32_t count;
} CommitDeltaLog;

static int record_commit_cb(void* ud, int32_t frames, int32_t* out_cancelled) {
    (void)frames;
    *out_cancelled = 0;
    CommitDeltaLog* log = (CommitDeltaLog*)ud;
    if (log && log->counter && log->count < 16u) {
        uint64_t now = *log->counter;
        log->deltas[log->count++] = now - log->prev;
        log->prev = now;
    }
    return 0;
}

static void init_parity_exec_ctx(EirExecCtx* ctx, uint8_t* base, uint64_t mem_sz, const EirCostTable* tbl,
                                 uint64_t* total, uint64_t* par) {
    memset(ctx, 0, sizeof(*ctx));
    ctx->mem = base;
    ctx->mem_size = mem_sz;
    ctx->alloca_limit = 0x40000u;
    ctx->alloca_sp = (uint32_t)mem_sz;
    ctx->host_commit_cb = record_commit_cb;
    ctx->cost_table = tbl;
    ctx->cost_counter = total;
    ctx->parallel_cost_counter = par;
}

typedef struct {
    const EirModule* mod;
    const EirCostTable* tbl;
    uint64_t mem_sz;
    const uint8_t* ref_output;
    uint64_t interp_total;
    uint64_t interp_par;
    CommitDeltaLog interp_log;
    int mode;
} ParityCheckArgs;

#if defined(EMBER_HAVE_EIR_JIT)
typedef struct {
    const EirJitModule* jit;
    uint8_t* mem;
    uint64_t mem_sz;
    int nested_rc;
    int invoked;
} ReentrantExecCtx;

static int reentrant_commit_cb(void* ud, int32_t frames, int32_t* out_cancelled) {
    (void)frames;
    *out_cancelled = 0;
    ReentrantExecCtx* r = (ReentrantExecCtx*)ud;
    if (!r->invoked) {
        r->invoked = 1;
        char err[128] = { 0 };
        EirExecCtx ctx2;
        init_parity_exec_ctx(&ctx2, r->mem, r->mem_sz, NULL, NULL, NULL);
        r->nested_rc = eir_jit_exec(r->jit, &ctx2, err, sizeof(err));
    }
    return 0;
}

static void check_profiled_jit_exclusivity(const EirJitModule* jit, uint8_t* mem, uint64_t mem_sz, int mode) {
    char err[256] = { 0 };
    ReentrantExecCtx r = { .jit = jit, .mem = mem, .mem_sz = mem_sz, .nested_rc = 0, .invoked = 0 };
    EirExecCtx jctx;
    init_parity_exec_ctx(&jctx, mem, mem_sz, NULL, NULL, NULL);
    jctx.runtime_ud = &r;
    jctx.host_commit_cb = reentrant_commit_cb;
    CHECK(eir_jit_exec(jit, &jctx, err, sizeof(err)) == 0, "outer profiled JIT exec ok [mode=%d]", mode);
    CHECK(r.invoked == 1 && r.nested_rc != 0,
          "overlapping profiled JIT exec rejected while active [mode=%d]", mode);
    // Subsequent sequential execution succeeds after guard release.
    init_parity_exec_ctx(&jctx, mem, mem_sz, NULL, NULL, NULL);
    CHECK(eir_jit_exec(jit, &jctx, err, sizeof(err)) == 0, "profiled JIT reusable after release [mode=%d]", mode);
}
#endif

static void check_jit_parity_if_enabled(const ParityCheckArgs* a) {
#if defined(EMBER_HAVE_EIR_JIT)
    char err[256] = { 0 };
    EirMem jmem;
    if (eir_mem_reserve(&jmem, a->mem_sz, err, sizeof(err)) != 0
        || eir_mem_commit(&jmem, 0, a->mem_sz, err, sizeof(err)) != 0) {
        CHECK(0, "JIT parity mem setup failed: %s", err);
        eir_mem_free(&jmem);
        return;
    }

    uint64_t jit_total = 0, jit_par = 0;
    EirJitModule jit;
    if (eir_jit_compile_module_profiled(a->mod, a->tbl, &jit_total, &jit, err, sizeof(err)) != 0) {
        CHECK(0, "JIT profiled compile failed: %s", err);
        eir_mem_free(&jmem);
        return;
    }

    // 1. Standard profiled exec with matching counter and per-commit delta parity.
    CommitDeltaLog jit_log = { .counter = &jit_total, .prev = 0u, .count = 0u };
    EirExecCtx jctx;
    init_parity_exec_ctx(&jctx, jmem.base, a->mem_sz, NULL, &jit_total, &jit_par);
    jctx.runtime_ud = &jit_log;
    CHECK(eir_jit_exec(&jit, &jctx, err, sizeof(err)) == 0, "JIT profiled exec ok: %s", err);
    CHECK(jit_total == a->interp_total, "JIT total cost (%llu) == interp total cost (%llu) [mode=%d]",
          (unsigned long long)jit_total, (unsigned long long)a->interp_total, a->mode);
    CHECK(jit_par == a->interp_par, "JIT parallel cost (%llu) == interp parallel cost (%llu) [mode=%d]",
          (unsigned long long)jit_par, (unsigned long long)a->interp_par, a->mode);
    CHECK(jit_log.count == a->interp_log.count && jit_log.count > 0u,
          "JIT commit count (%u) == interp commit count (%u) [mode=%d]", jit_log.count, a->interp_log.count, a->mode);
    for (uint32_t i = 0u; i < jit_log.count && i < a->interp_log.count; i++) {
        CHECK(jit_log.deltas[i] == a->interp_log.deltas[i],
              "JIT commit[%u] delta (%llu) == interp (%llu) [mode=%d]", i, (unsigned long long)jit_log.deltas[i],
              (unsigned long long)a->interp_log.deltas[i], a->mode);
    }
    CHECK(memcmp(jmem.base + 0x10000u, a->ref_output, 128u) == 0,
          "JIT profiled guest output matches unprofiled reference [mode=%d]", a->mode);

    // 2. Profiled module executed with NULL ctx.cost_counter still runs inline and updates baked counter.
    jit_total = 0u;
    jit_par = 0u;
    memset(jmem.base + 0x10000u, 0, 128u);
    init_parity_exec_ctx(&jctx, jmem.base, a->mem_sz, NULL, NULL, &jit_par);
    CHECK(eir_jit_exec(&jit, &jctx, err, sizeof(err)) == 0, "JIT profiled exec with NULL ctx.cost_counter ok");
    CHECK(jit_total == a->interp_total && jit_par == a->interp_par,
          "JIT profiled exec with NULL ctx.cost_counter keeps exact counters [mode=%d]", a->mode);

    // 3. Profiled module executed with a mismatched ctx.cost_counter is rejected.
    uint64_t wrong_counter = 0u;
    init_parity_exec_ctx(&jctx, jmem.base, a->mem_sz, NULL, &wrong_counter, &jit_par);
    CHECK(eir_jit_exec(&jit, &jctx, err, sizeof(err)) != 0,
          "JIT profiled exec rejects mismatched ctx.cost_counter [mode=%d]", a->mode);

    // 4. Unprofiled module rejects a non-NULL ctx.cost_counter.
    EirJitModule jit_unprof;
    if (eir_jit_compile_module(a->mod, &jit_unprof, err, sizeof(err)) == 0) {
        init_parity_exec_ctx(&jctx, jmem.base, a->mem_sz, NULL, &wrong_counter, NULL);
        CHECK(eir_jit_exec(&jit_unprof, &jctx, err, sizeof(err)) != 0,
              "JIT unprofiled exec rejects non-NULL ctx.cost_counter [mode=%d]", a->mode);
        eir_jit_module_free(&jit_unprof);
    }

    // 5. Overlapping execution of the same profiled module is rejected and guard releases cleanly.
    check_profiled_jit_exclusivity(&jit, jmem.base, a->mem_sz, a->mode);

    eir_jit_module_free(&jit);
    eir_mem_free(&jmem);
#else
    (void)a;
#endif
}

static int alloc_parity_mem(EirMem* mem, uint64_t sz, char* err, size_t errlen) {
    memset(mem, 0, sizeof(*mem));
    if (eir_mem_reserve(mem, sz, err, errlen) != 0) {
        return -1;
    }
    return eir_mem_commit(mem, 0, sz, err, errlen);
}

static void run_parity_mode(int mode) {
    uint8_t pay[2048];
    size_t pay_len = build_synth_eir_payload(pay, sizeof(pay), mode);
    if (pay_len == 0u) {
        CHECK(0, "built EIR payload for parity test mode=%d", mode);
        return;
    }

    char err[256] = { 0 };
    EirModule mod;
    memset(&mod, 0, sizeof(mod));
    if (eir_module_parse(pay, pay_len, &mod, err, sizeof(err)) != 0) {
        CHECK(0, "parsed EIR module: %s", err);
        return;
    }

    EirCostTable tbl;
    memset(&tbl, 0, sizeof(tbl));
    if (eir_cost_table_build(&mod, &tbl, err, sizeof(err)) != 0) {
        CHECK(0, "built cost table: %s", err);
        eir_module_free(&mod);
        return;
    }
    if (mode == 0) {
        CHECK(eir_cost_block_weight(&tbl, 0u, 0u) >= 4096u, "serial BB0 weight (%u) exercises >= 4096 path",
              eir_cost_block_weight(&tbl, 0u, 0u));
    }

    uint64_t mem_sz = 0x50000u;
    EirMem ref_mem = { 0 };
    EirMem prof_mem = { 0 };
    int mem_ok = alloc_parity_mem(&ref_mem, mem_sz, err, sizeof(err)) == 0
                 && alloc_parity_mem(&prof_mem, mem_sz, err, sizeof(err)) == 0;
    if (!mem_ok) {
        CHECK(0, "parity memory setup failed: %s", err);
        eir_mem_free(&prof_mem);
        eir_mem_free(&ref_mem);
        eir_cost_table_free(&tbl);
        eir_module_free(&mod);
        return;
    }

    // Independent unprofiled reference run.
    EirExecCtx rctx;
    init_parity_exec_ctx(&rctx, ref_mem.base, mem_sz, NULL, NULL, NULL);
    CHECK(eir_exec(&mod, mod.entry_func, &rctx, err, sizeof(err)) == 0, "unprofiled interp exec ok: %s", err);

    // Independent profiled interpreter run.
    uint64_t interp_total = 0, interp_par = 0;
    CommitDeltaLog interp_log = { .counter = &interp_total, .prev = 0u, .count = 0u };
    EirExecCtx ictx;
    init_parity_exec_ctx(&ictx, prof_mem.base, mem_sz, &tbl, &interp_total, &interp_par);
    ictx.runtime_ud = &interp_log;
    CHECK(eir_exec(&mod, mod.entry_func, &ictx, err, sizeof(err)) == 0, "interp profiled exec ok: %s", err);
    CHECK(interp_total > 0u, "interp profiled total cost > 0");
    CHECK(mode ? (interp_par > 0u && interp_par < interp_total) : (interp_par == 0u),
          "interp parallel cost matches mode=%d", mode);
    CHECK(memcmp(prof_mem.base + 0x10000u, ref_mem.base + 0x10000u, 128u) == 0,
          "profiled interp guest output matches unprofiled reference [mode=%d]", mode);

    ParityCheckArgs pa = { &mod, &tbl, mem_sz, ref_mem.base + 0x10000u, interp_total, interp_par, interp_log, mode };
    check_jit_parity_if_enabled(&pa);

    eir_mem_free(&prof_mem);
    eir_mem_free(&ref_mem);
    eir_cost_table_free(&tbl);
    eir_module_free(&mod);
}

static void test_commit_boundary_cost_attribution(void) {
    // Entry BB0 calls helper (which commits chunk 0, then does a POW before
    // returning), then entry does 4x POW straight-line, commits chunk 1, then
    // does 1x POW straight-line and commits chunk 2. Verifies per-commit
    // segment attribution across both intra-block commits and callee returns.
    ModB mb;
    mb_init(&mb);
    uint32_t s_void = mb_sig(&mb, NULL, 0, NULL, 0);
    uint32_t f_p = mb_f64(&mb, 1.5);

    FnB* f0 = mb_fn(&mb, s_void, 1u, 4u, 2u);
    em_call_int(f0, 1u, 0, 0, NULL, 0, NULL, 0);
    em_mov_imm_pool(f0, EIR_T_F64, 0, f_p);
    em_mov_imm_pool(f0, EIR_T_F64, 1, f_p);
    for (int i = 0; i < 4; i++) {
        em_call_math(f0, EIR_MATH_POW, EIR_T_F64, 0, 0, 1, 0, 1, 0);
    }
    em_mov_imm_i(f0, EIR_T_I32, 0, 8);
    unsigned a8[1] = { 0 };
    em_call_runtime(f0, EIR_INTRIN_HOST_COMMIT, 0, 0, 1, a8, 1);
    em_call_math(f0, EIR_MATH_POW, EIR_T_F64, 0, 0, 1, 0, 1, 0);
    em_call_runtime(f0, EIR_INTRIN_HOST_COMMIT, 0, 0, 1, a8, 1);
    em_ret_void(f0);

    FnB* f1 = mb_fn(&mb, s_void, 1u, 2u, 2u);
    em_mov_imm_i(f1, EIR_T_I32, 0, 8);
    unsigned h8[1] = { 0 };
    em_call_runtime(f1, EIR_INTRIN_HOST_COMMIT, 0, 0, 1, h8, 1);
    em_mov_imm_pool(f1, EIR_T_F64, 0, f_p);
    em_mov_imm_pool(f1, EIR_T_F64, 1, f_p);
    em_call_math(f1, EIR_MATH_POW, EIR_T_F64, 0, 0, 1, 0, 1, 0);
    em_ret_void(f1);

    Buf raw = mb_finish(&mb);
    mb_free(&mb);

    char err[256] = { 0 };
    EirModule mod;
    EirCostTable tbl;
    memset(&mod, 0, sizeof(mod));
    memset(&tbl, 0, sizeof(tbl));
    if (eir_module_parse(raw.data, raw.len, &mod, err, sizeof(err)) != 0
        || eir_cost_table_build(&mod, &tbl, err, sizeof(err)) != 0) {
        CHECK(0, "commit-boundary module parse/cost failed: %s", err);
        eir_cost_table_free(&tbl);
        eir_module_free(&mod);
        buf_free(&raw);
        return;
    }

    EirMem mem = { 0 };
    uint64_t mem_sz = 0x50000u;
    if (alloc_parity_mem(&mem, mem_sz, err, sizeof(err)) == 0) {
        uint64_t itotal = 0u;
        CommitDeltaLog ilog = { .counter = &itotal, .prev = 0u, .count = 0u };
        EirExecCtx ictx;
        init_parity_exec_ctx(&ictx, mem.base, mem_sz, &tbl, &itotal, NULL);
        ictx.runtime_ud = &ilog;
        CHECK(eir_exec(&mod, mod.entry_func, &ictx, err, sizeof(err)) == 0, "commit-boundary interp exec ok: %s", err);
        CHECK(ilog.count == 3u, "commit-boundary saw 3 commits (got %u)", ilog.count);
        if (ilog.count == 3u) {
            CHECK(ilog.deltas[0] < 30u && ilog.deltas[1] >= 240u && ilog.deltas[2] >= 48u && ilog.deltas[2] < 100u,
                  "commit-boundary deltas attributed accurately (%llu, %llu, %llu)", (unsigned long long)ilog.deltas[0],
                  (unsigned long long)ilog.deltas[1], (unsigned long long)ilog.deltas[2]);
        }
#if defined(EMBER_HAVE_EIR_JIT)
        uint64_t jtotal = 0u;
        EirJitModule jit;
        if (eir_jit_compile_module_profiled(&mod, &tbl, &jtotal, &jit, err, sizeof(err)) == 0) {
            CommitDeltaLog jlog = { .counter = &jtotal, .prev = 0u, .count = 0u };
            EirExecCtx jctx;
            init_parity_exec_ctx(&jctx, mem.base, mem_sz, NULL, &jtotal, NULL);
            jctx.runtime_ud = &jlog;
            CHECK(eir_jit_exec(&jit, &jctx, err, sizeof(err)) == 0, "commit-boundary JIT exec ok: %s", err);
            CHECK(jtotal == itotal && jlog.count == ilog.count,
                  "commit-boundary JIT total (%llu) == interp (%llu)", (unsigned long long)jtotal,
                  (unsigned long long)itotal);
            for (uint32_t i = 0u; i < jlog.count && i < ilog.count; i++) {
                CHECK(jlog.deltas[i] == ilog.deltas[i],
                      "commit-boundary JIT delta[%u] (%llu) == interp (%llu)", i, (unsigned long long)jlog.deltas[i],
                      (unsigned long long)ilog.deltas[i]);
            }
            eir_jit_module_free(&jit);
        } else {
            CHECK(0, "commit-boundary JIT compile failed: %s", err);
        }
#endif
    }
    eir_mem_free(&mem);
    eir_cost_table_free(&tbl);
    eir_module_free(&mod);
    buf_free(&raw);
}

static void test_profiled_cost_jit_interp_parity(void) {
    run_parity_mode(0);
    run_parity_mode(1);
    test_commit_boundary_cost_attribution();
}

// ---- 6. ember_bench() JIT vs interpreter sanity test --------------------

static void test_ember_bench_backends(void) {
    const char* saved_env = getenv("EMBER_EIR_ENGINE");
    char saved_copy[64] = { 0 };
    if (saved_env) {
        snprintf(saved_copy, sizeof(saved_copy), "%s", saved_env);
    }

    set_env_var("EMBER_EIR_ENGINE", NULL);
    EmBenchResult b_default = ember_bench();
    CHECK(isfinite(b_default.single_kwork_per_sec) && b_default.single_kwork_per_sec > 0.0 && b_default.bench_ms > 0.0
              && b_default.parallel_workers >= 1u,
          "default ember_bench() valid (%.0f kwork/s, %u workers, %.2f ms, jit=%d)", b_default.single_kwork_per_sec,
          b_default.parallel_workers, b_default.bench_ms, (int)b_default.is_jit);

    set_env_var("EMBER_EIR_ENGINE", "interp");
    EmBenchResult b_interp = ember_bench();
    CHECK(!b_interp.is_jit && b_interp.parallel_workers == 1u && isfinite(b_interp.single_kwork_per_sec)
              && b_interp.single_kwork_per_sec > 0.0,
          "interp ember_bench() valid (%.0f kwork/s, %.2f ms)", b_interp.single_kwork_per_sec, b_interp.bench_ms);

    set_env_var("EMBER_EIR_ENGINE", saved_env ? saved_copy : NULL);
}

int main(void) {
    test_big_cpu_selection();
    test_thread_policy_and_callbacks();
    test_player_run_synchronous();
    test_v5_v6_header_parsing();
    test_profiled_cost_jit_interp_parity();
    test_ember_bench_backends();
    if (g_fails == 0) {
        printf("PASS: test_ember_bench_thread\n");
    }
    return g_fails ? 1 : 0;
}
