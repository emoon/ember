// ember_bench.c — Built-in synthetic EIR DSP benchmark and real-time
// performance feasibility estimator.

#include "ember_eir.h"
#include "ember_eir_cost.h"
#include "ember_platform.h"
#include "ember_player_backend.h"
#include "ember_song_internal.h"
#include "ember_thread.h"
#include <ember/ember.h>

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define BENCH_MEM_SIZE (128u * 1024u)
#define BENCH_CTRL_VA 0x1000u
#define BENCH_DELAY_VA 0x2000u
#define BENCH_TARGET_MS 20.0
#define BENCH_PAR_EFFICIENCY 0.85
#define BENCH_RT_HEADROOM 1.25
// Empirical JIT calibration factor fitted against full-song JIT renders across
// 4klang, kklangzeug, mentor, sointu, clinkster, and jingler (bench loop has a
// higher transcendental/serial-FMA density than typical synth DSP).
#define BENCH_JIT_CALIBRATION_FACTOR 2.2

// ---- Minimal self-contained EIR stream writer for the benchmark kernel ---

typedef struct {
    uint8_t buf[512];
    size_t len;
    int overflow;
} BenchStream;

static void bs_u8(BenchStream* s, uint8_t v) {
    if (s->len < sizeof(s->buf)) {
        s->buf[s->len++] = v;
    } else {
        s->overflow = 1;
    }
}

static void bs_uleb(BenchStream* s, uint64_t v) {
    do {
        uint8_t b = (uint8_t)(v & 0x7fu);
        v >>= 7;
        bs_u8(s, v ? (uint8_t)(b | 0x80u) : b);
    } while (v);
}

static int sleb_is_final_byte(int64_t next_v, uint8_t byte) {
    int sign_bit = (byte & 0x40u) != 0;
    return (next_v == 0 && !sign_bit) || (next_v == -1 && sign_bit);
}

static void bs_sleb(BenchStream* s, int64_t v) {
    for (;;) {
        uint8_t b = (uint8_t)(v & 0x7f);
        v >>= 7;
        if (sleb_is_final_byte(v, b)) {
            bs_u8(s, b);
            return;
        }
        bs_u8(s, (uint8_t)(b | 0x80u));
    }
}

typedef struct {
    BenchStream ops;
    BenchStream regs;
    BenchStream imms;
} BenchFn;

static void bf_mov_imm_i(BenchFn* f, EirType ty, uint8_t dst, int64_t val) {
    bs_u8(&f->ops, EIR_OP_MOV_IMM);
    bs_u8(&f->ops, (uint8_t)(ty | (ty << 4)));
    bs_u8(&f->regs, dst);
    bs_sleb(&f->imms, val);
}

static void bf_mov_imm_f64(BenchFn* f, uint8_t dst, uint32_t pool_idx) {
    bs_u8(&f->ops, EIR_OP_MOV_IMM);
    bs_u8(&f->ops, (uint8_t)(EIR_T_F64 | (EIR_T_F64 << 4)));
    bs_u8(&f->regs, dst);
    bs_uleb(&f->imms, pool_idx);
}

static void bf_val2(BenchFn* f, EirOp op, EirType ty, uint8_t dst, uint8_t s0, uint8_t s1) {
    bs_u8(&f->ops, (uint8_t)op);
    bs_u8(&f->ops, (uint8_t)(ty | (ty << 4)));
    bs_u8(&f->ops, 2u);
    bs_u8(&f->regs, dst);
    bs_u8(&f->regs, s0);
    bs_u8(&f->regs, s1);
}

static void bf_val2_ri(BenchFn* f, EirOp op, EirType ty, uint8_t dst, uint8_t s0, int64_t imm1) {
    bs_u8(&f->ops, (uint8_t)op);
    bs_u8(&f->ops, (uint8_t)(ty | (ty << 4)));
    bs_u8(&f->ops, 2u | EIR_VAL_HAS_IMM);
    bs_u8(&f->ops, 0x02u);
    bs_u8(&f->regs, dst);
    bs_u8(&f->regs, s0);
    bs_sleb(&f->imms, imm1);
}

static void bf_val2_f64_ri(BenchFn* f, EirOp op, uint8_t dst, uint8_t s0, uint32_t pool_idx) {
    bs_u8(&f->ops, (uint8_t)op);
    bs_u8(&f->ops, (uint8_t)(EIR_T_F64 | (EIR_T_F64 << 4)));
    bs_u8(&f->ops, 2u | EIR_VAL_HAS_IMM);
    bs_u8(&f->ops, 0x02u);
    bs_u8(&f->regs, dst);
    bs_u8(&f->regs, s0);
    bs_uleb(&f->imms, pool_idx);
}

static void bf_fma_f64(BenchFn* f, uint8_t dst, uint8_t s0, uint8_t s1, uint8_t s2) {
    bs_u8(&f->ops, EIR_OP_FMA);
    bs_u8(&f->ops, (uint8_t)(EIR_T_F64 | (EIR_T_F64 << 4)));
    bs_u8(&f->ops, 3u);
    bs_u8(&f->regs, dst);
    bs_u8(&f->regs, s0);
    bs_u8(&f->regs, s1);
    bs_u8(&f->regs, s2);
}

static void bf_load(BenchFn* f, EirType ty, uint8_t dst, uint8_t base, int64_t disp) {
    bs_u8(&f->ops, EIR_OP_LOAD);
    bs_u8(&f->ops, (uint8_t)ty);
    bs_u8(&f->ops, EIR_MEM_HAS_BASE);
    bs_u8(&f->regs, dst);
    bs_u8(&f->regs, base);
    bs_sleb(&f->imms, disp);
}

static void bf_store(BenchFn* f, EirType ty, uint8_t val, uint8_t base, int64_t disp) {
    bs_u8(&f->ops, EIR_OP_STORE);
    bs_u8(&f->ops, (uint8_t)ty);
    bs_u8(&f->ops, EIR_MEM_HAS_BASE);
    bs_u8(&f->regs, val);
    bs_u8(&f->regs, base);
    bs_sleb(&f->imms, disp);
}

static void bf_call_math1(BenchFn* f, EirMathCallee callee, uint8_t dst, uint8_t arg) {
    bs_u8(&f->ops, EIR_OP_CALL_MATH);
    bs_u8(&f->ops, (uint8_t)callee);
    bs_u8(&f->ops, (uint8_t)EIR_T_F64);
    bs_u8(&f->ops, 1u);
    bs_u8(&f->regs, dst);
    bs_u8(&f->regs, arg);
}

static void bf_br_cmp_i32_imm(BenchFn* f, EirPred pred, uint8_t lhs, int64_t imm, uint32_t t_bb, uint32_t f_bb) {
    bs_u8(&f->ops, EIR_OP_BR_CMP);
    bs_u8(&f->ops, (uint8_t)EIR_T_I32);
    bs_u8(&f->ops, (uint8_t)pred);
    bs_u8(&f->ops, EIR_CMP_B_IMM);
    bs_u8(&f->regs, lhs);
    bs_sleb(&f->imms, imm);
    bs_uleb(&f->imms, t_bb);
    bs_uleb(&f->imms, f_bb);
}

static void emit_bench_filter_step(BenchFn* f, uint8_t y0, uint8_t y1, int64_t disp) {
    // One 2-pole filter + delay-line tap:
    //   tap = mem[addr + disp]
    //   y0 = fma(y0, a, osc * b)
    //   y1 = fma(y1, a, y0 * b)
    //   mem[addr + disp] = (y1 - tap) * a
    bf_load(f, EIR_T_F64, 5, 4, disp);
    bf_val2(f, EIR_OP_FMUL, EIR_T_F64, 4, 3, 7);
    bf_fma_f64(f, y0, y0, 6, 4);
    bf_val2(f, EIR_OP_FMUL, EIR_T_F64, 4, y0, 7);
    bf_fma_f64(f, y1, y1, 6, 4);
    bf_val2(f, EIR_OP_FSUB, EIR_T_F64, 5, y1, 5);
    bf_val2(f, EIR_OP_FMUL, EIR_T_F64, 5, 5, 6);
    bf_store(f, EIR_T_F64, 5, 4, disp);
}

static void emit_bench_body(BenchFn* f) {
    // BB0: load iteration count from [BENCH_CTRL_VA], init delay base and stereo filter state.
    bf_mov_imm_i(f, EIR_T_I32, 2, BENCH_CTRL_VA);
    bf_load(f, EIR_T_I32, 1, 2, 0);
    bf_mov_imm_i(f, EIR_T_I32, 0, BENCH_DELAY_VA);
    bf_mov_imm_f64(f, 0, 3u); // y0L = 0.0
    bf_mov_imm_f64(f, 1, 3u); // y1L = 0.0
    bf_mov_imm_f64(f, 2, 3u); // phase = 0.0
    bf_mov_imm_f64(f, 6, 0u); // a = 0.985
    bf_mov_imm_f64(f, 7, 1u); // b = 0.015
    bf_mov_imm_f64(f, 8, 3u); // y0R = 0.0
    bf_mov_imm_f64(f, 9, 3u); // y1R = 0.0
    bf_br_cmp_i32_imm(f, EIR_ICMP_SGT, 1, 0, 1u, 2u);

    // BB1: representative stereo synth DSP loop (1x sin + 1x exp2 + 4x stereo filter/delay taps).
    bf_call_math1(f, EIR_MATH_SIN, 3, 2);
    bf_val2_f64_ri(f, EIR_OP_FMUL, 4, 3, 4u);
    bf_call_math1(f, EIR_MATH_EXP2, 4, 4);
    bf_val2(f, EIR_OP_FMUL, EIR_T_F64, 3, 3, 4);
    bf_val2_f64_ri(f, EIR_OP_FADD, 2, 2, 2u);

    bf_val2_ri(f, EIR_OP_AND, EIR_T_I32, 3, 1, 255);
    bf_val2_ri(f, EIR_OP_SHL, EIR_T_I32, 3, 3, 5);
    bf_val2(f, EIR_OP_ADD, EIR_T_I32, 4, 0, 3);
    emit_bench_filter_step(f, 0, 1, 0);
    emit_bench_filter_step(f, 8, 9, 8);
    emit_bench_filter_step(f, 0, 1, 16);
    emit_bench_filter_step(f, 8, 9, 24);

    bf_val2_ri(f, EIR_OP_SUB, EIR_T_I32, 1, 1, 1);
    bf_br_cmp_i32_imm(f, EIR_ICMP_NE, 1, 0, 1u, 2u);

    // BB2: sink final state to [BENCH_CTRL_VA + 8] and return.
    bf_val2(f, EIR_OP_FADD, EIR_T_F64, 0, 0, 1);
    bf_val2(f, EIR_OP_FADD, EIR_T_F64, 8, 8, 9);
    bf_val2(f, EIR_OP_FADD, EIR_T_F64, 0, 0, 8);
    bf_store(f, EIR_T_F64, 0, 2, 8);
    bs_u8(&f->ops, EIR_OP_RET);
}

static size_t build_bench_module(uint8_t* out, size_t out_cap) {
    static const double k_f64_pool[5] = {
        0.985,   // [0] damping a
        0.015,   // [1] input gain b
        0.00142, // [2] phase increment
        0.0,     // [3] zero
        0.125,   // [4] exp2 scale
    };

    BenchFn fn;
    memset(&fn, 0, sizeof(fn));
    emit_bench_body(&fn);
    if (fn.ops.overflow || fn.regs.overflow || fn.imms.overflow) {
        return 0u;
    }

    EirSigEntry sig = { .types_off = 0u, .param_count = 0u, .ret_count = 0u };
    EirFuncEntry fe = {
        .sig_idx = 0u,
        .ops_off = 0u,
        .ops_len = (uint32_t)fn.ops.len,
        .regs_off = 0u,
        .regs_len = (uint32_t)fn.regs.len,
        .imms_off = 0u,
        .imms_len = (uint32_t)fn.imms.len,
        .bb_count = 3u,
        .int_slots = 5u,
        .vec_slots = 10u,
    };

    EirSectionHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic[0] = EIR_MAGIC0;
    hdr.magic[1] = EIR_MAGIC1;
    hdr.magic[2] = EIR_MAGIC2;
    hdr.magic[3] = EIR_MAGIC3;
    hdr.version = EIR_VERSION;
    hdr.flags = EIR_FLAG_FTZ;
    hdr.entry_func = 0u;
    hdr.func_count = 1u;
    hdr.sig_count = 1u;
    hdr.f64_count = 5u;
    hdr.ops_size = fe.ops_len;
    hdr.regs_size = fe.regs_len;
    hdr.imms_size = fe.imms_len;

    size_t total = sizeof(hdr) + sizeof(k_f64_pool) + sizeof(sig) + sizeof(fe) + fn.ops.len + fn.regs.len + fn.imms.len;
    if (total > out_cap) {
        return 0u;
    }

    uint8_t* p = out;
    memcpy(p, &hdr, sizeof(hdr));
    p += sizeof(hdr);
    memcpy(p, k_f64_pool, sizeof(k_f64_pool));
    p += sizeof(k_f64_pool);
    memcpy(p, &sig, sizeof(sig));
    p += sizeof(sig);
    memcpy(p, &fe, sizeof(fe));
    p += sizeof(fe);
    memcpy(p, fn.ops.buf, fn.ops.len);
    p += fn.ops.len;
    memcpy(p, fn.regs.buf, fn.regs.len);
    p += fn.regs.len;
    memcpy(p, fn.imms.buf, fn.imms.len);
    return total;
}

static int bench_exec_iters(EirBackendState* b, uint32_t iters) {
    memcpy(b->mem + BENCH_CTRL_VA, &iters, sizeof(iters));
    EirBackendExecArgs args = {
        .mem = b->mem,
        .mem_size = BENCH_MEM_SIZE,
        .prog_top = BENCH_MEM_SIZE - 4096u,
        .cancel_flag = NULL,
        .uses_host_commit = 0,
        .runtime_ud = NULL,
        .host_commit_cb = NULL,
    };
    return eir_backend_exec(b, &args);
}

static uint32_t choose_timed_iters(uint32_t probe_iters, double probe_ms, int is_jit) {
    uint32_t min_iters = is_jit ? 4096u : 256u;
    uint32_t max_iters = is_jit ? 4000000u : 200000u;
    if (probe_ms <= 0.05) {
        return is_jit ? 524288u : 16384u;
    }
    double scaled = (double)probe_iters * (BENCH_TARGET_MS / probe_ms);
    if (scaled < (double)min_iters) {
        return min_iters;
    }
    if (scaled > (double)max_iters) {
        return max_iters;
    }
    return (uint32_t)scaled;
}

typedef struct {
    uint64_t bb0_cost;
    uint64_t bb1_cost;
    uint64_t bb2_cost;
} BenchBlockCosts;

static int bench_compute_block_costs(const EirModule* mod, BenchBlockCosts* out) {
    EirCostTable cost_tbl;
    char err[128] = { 0 };
    if (eir_cost_table_build(mod, &cost_tbl, err, sizeof(err)) != 0) {
        return -1;
    }
    out->bb0_cost = eir_cost_block_weight(&cost_tbl, 0u, 0u);
    out->bb1_cost = eir_cost_block_weight(&cost_tbl, 0u, 1u);
    out->bb2_cost = eir_cost_block_weight(&cost_tbl, 0u, 2u);
    eir_cost_table_free(&cost_tbl);
    return 0;
}

static void measure_bench_throughput(EirBackendState* backend, const BenchBlockCosts* costs, double wall_t0,
                                     EmBenchResult* out) {
    uint32_t warmup_iters = backend->use_jit ? 512u : 32u;
    uint32_t probe_iters = backend->use_jit ? 16384u : 256u;
    if (bench_exec_iters(backend, warmup_iters) != 0) {
        return;
    }
    double pt0 = ember_now_ms();
    if (bench_exec_iters(backend, probe_iters) != 0) {
        return;
    }
    double probe_ms = ember_now_ms() - pt0;

    uint32_t timed_iters = choose_timed_iters(probe_iters, probe_ms, backend->use_jit);
    double t0 = ember_now_ms();
    int rc = bench_exec_iters(backend, timed_iters);
    double elapsed_ms = ember_now_ms() - t0;
    if (rc != 0 || elapsed_ms <= 0.0) {
        return;
    }

    double total_work = (double)(costs->bb0_cost + costs->bb2_cost + (uint64_t)timed_iters * costs->bb1_cost);
    // kwork/s = (total_work / 1000) / (elapsed_ms / 1000) = total_work / elapsed_ms
    double raw_kwork = total_work / elapsed_ms;
    out->single_kwork_per_sec = backend->use_jit ? (raw_kwork * BENCH_JIT_CALIBRATION_FACTOR) : raw_kwork;
    out->is_jit = backend->use_jit != 0;
    out->parallel_workers = backend->use_jit ? ember_thread_parallel_worker_count(EMBER_PARALLEL_MAX_WORKERS) : 1u;
    out->bench_ms = ember_now_ms() - wall_t0;
}

static int bench_env_force_interp(void) {
    char env_buf[32] = { 0 };
    return ember_getenv_utf8("EMBER_EIR_ENGINE", env_buf, sizeof(env_buf)) == 1 && strcmp(env_buf, "interp") == 0;
}

static void run_bench_on_current_thread(EmBenchResult* out) {
    double wall_t0 = ember_now_ms();
    uint8_t payload[1024];
    size_t pay_len = build_bench_module(payload, sizeof(payload));
    if (pay_len == 0u) {
        return;
    }

    EirBackendState backend;
    EirBackendInitArgs init_args = {
        .eir_data = payload,
        .eir_size = (uint32_t)pay_len,
        .mem_size = BENCH_MEM_SIZE,
        .force_interp = bench_env_force_interp(),
    };
    if (eir_backend_init(&backend, &init_args) != 0) {
        return;
    }

    char err[128] = { 0 };
    BenchBlockCosts costs;
    if (eir_mem_commit(&backend.flat_mem, 0, BENCH_MEM_SIZE, err, sizeof(err)) == 0
        && bench_compute_block_costs(&backend.mod, &costs) == 0) {
        measure_bench_throughput(&backend, &costs, wall_t0, out);
    }
    eir_backend_cleanup(&backend);
}

static EMBER_THREAD_RET bench_worker_main(void* arg) {
    EmBenchResult* out = (EmBenchResult*)arg;
    ember_thread_init_current(EMBER_THREAD_BENCH, 0u);
    run_bench_on_current_thread(out);
    EMBER_THREAD_RETURN();
}

EmBenchResult ember_bench(void) {
    EmBenchResult res;
    memset(&res, 0, sizeof(res));

    EmberThread th;
    if (ember_thread_create(&th, bench_worker_main, &res) == 0) {
        ember_thread_join(th);
        return res;
    }

    // Fallback if thread creation fails: measure on the calling thread.
    run_bench_on_current_thread(&res);
    return res;
}

static double effective_throughput_kwork(const EmBenchResult* bench, uint32_t raw_par_pct) {
    uint32_t par_pct = (raw_par_pct <= 100u) ? raw_par_pct : 0u;
    if (!bench->is_jit || bench->parallel_workers <= 1u || par_pct == 0u) {
        return bench->single_kwork_per_sec;
    }
    double p = (double)par_pct / 100.0;
    double eff_threads = 1.0 + BENCH_PAR_EFFICIENCY * (double)(bench->parallel_workers - 1u);
    double speedup = 1.0 / ((1.0 - p) + p / eff_threads);
    return bench->single_kwork_per_sec * speedup;
}

static bool resolve_song_cost_pair(const EmSong* song, uint32_t* out_avg, uint32_t* out_peak) {
    uint32_t avg = song->eir_cost_avg_kwork_per_sec;
    uint32_t peak = song->eir_cost_peak_kwork_per_sec;
    if (avg == 0u && peak == 0u) {
        return false;
    }
    uint32_t resolved_avg = avg ? avg : peak;
    uint32_t resolved_peak = peak ? peak : avg;
    if (resolved_peak < resolved_avg) {
        resolved_peak = resolved_avg;
    }
    *out_avg = resolved_avg;
    *out_peak = resolved_peak;
    return true;
}

static bool bench_has_valid_throughput(const EmBenchResult* bench) {
    if (!bench) {
        return false;
    }
    return isfinite(bench->single_kwork_per_sec) && bench->single_kwork_per_sec > 0.0;
}

EmPerfEstimate ember_estimate_perf(const EmBenchResult* bench, const EmSong* song) {
    EmPerfEstimate est;
    memset(&est, 0, sizeof(est));
    if (!song || !bench_has_valid_throughput(bench)) {
        return est;
    }

    uint32_t avg = 0u;
    uint32_t peak = 0u;
    if (!resolve_song_cost_pair(song, &avg, &peak)) {
        return est;
    }

    double eff_tput = effective_throughput_kwork(bench, song->eir_cost_par_pct);
    est.has_hint = true;
    est.assumes_jit = bench->is_jit;
    // Conservative peak ratio: `.emr` stores whole-song parallel %, not per-window
    // parallelism, so evaluate the 1 s peak window against single-thread throughput.
    est.rt_ratio_peak = bench->single_kwork_per_sec / (double)peak;
    est.rt_ratio_avg = eff_tput / (double)avg;
    est.can_realtime = (est.rt_ratio_peak >= BENCH_RT_HEADROOM);
    if (song->meta.sample_rate > 0u && song->meta.total_samples > 0u) {
        double dur_sec = (double)song->meta.total_samples / (double)song->meta.sample_rate;
        est.estimated_render_sec = dur_sec / est.rt_ratio_avg;
    }
    return est;
}
