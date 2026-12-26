// ember_eir2_jit_parallel.c — bounded fork-join worker pool for EIR v2
// HOST_PARALLEL_FOR(icall_table_idx, count, ctx_va) (ADR 0006 + ADR 0008,
// issue #143).
//
// Lazily spawns up to min(4, hw_threads) - 1 persistent helper threads per
// eir2_jit_exec() invocation, partitions the caller's remaining guest alloca
// arena into disjoint per-worker slices, executes items 0..count-1 via dynamic
// work stealing across the immutable RX JIT code buffer, and joins at a full
// barrier before returning. Helper threads are joined cleanly when
// eir2_jit_exec() finishes or unwinds.

#include "ember_eir2_jit_rt.h"

#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define EIR2_PARALLEL_MAX_WORKERS 4u
#define EIR2_PARALLEL_SPIN_ITERS 4000
/* Explicit worker stack size (2 MiB) so platforms with small default pthread
 * stacks (e.g., 512 KiB macOS, 128 KiB musl) safely handle large JIT frames. */
#define EIR2_PARALLEL_STACK_SIZE (2u * 1024u * 1024u)

typedef struct {
    struct Eir2ParallelPool* pool;
    uint32_t wid;
} ParallelHelperArg;

struct Eir2ParallelPool {
    pthread_t helpers[EIR2_PARALLEL_MAX_WORKERS - 1u];
    ParallelHelperArg helper_args[EIR2_PARALLEL_MAX_WORKERS - 1u];
    uint32_t num_helpers;

    pthread_mutex_t mu;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;

    const Eir2JitModule* mod;
    const void* fn_addr;
    uint8_t* mem;
    uint64_t mem_size;
    const volatile int* cancel_flag;
    void* runtime_ud;
    Eir2GsmDecodeFn gsm_decode_cb;

    uint32_t count;
    uint32_t ctx_va;
    uint32_t active_workers;
    uint64_t alloca_base;
    uint64_t alloca_slice;

    /* Separate contended work-stealing & join atomics onto distinct 64-byte cache lines. */
    _Alignas(64) atomic_uint gen;
    atomic_uint sleeping;
    atomic_int stop;

    _Alignas(64) atomic_uint next_item;
    atomic_int failed;

    _Alignas(64) atomic_uint remaining;
    atomic_int caller_sleeping;

    _Alignas(64) char first_err[256];
};

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static inline void parallel_cpu_relax(void) {
#if defined(__x86_64__) || defined(_M_X64)
    __asm__ __volatile__("pause" ::: "memory");
#elif defined(__aarch64__) || defined(_M_ARM64)
    __asm__ __volatile__("yield" ::: "memory");
#endif
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint32_t detect_hw_worker_cap(void) {
    static atomic_uint s_hw_cap = 0u;
    uint32_t cached = atomic_load_explicit(&s_hw_cap, memory_order_relaxed);
    if (cached != 0u) {
        return cached;
    }
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    uint32_t cap
        = (ncpu <= 1) ? 1u : ((ncpu >= (long)EIR2_PARALLEL_MAX_WORKERS) ? EIR2_PARALLEL_MAX_WORKERS : (uint32_t)ncpu);
    atomic_store_explicit(&s_hw_cap, cap, memory_order_relaxed);
    return cap;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint32_t choose_worker_count(Eir2JitTlsRt* tls) {
    if (tls->parallel_worker_count != 0u) {
        return tls->parallel_worker_count;
    }
    uint32_t want;
    const char* env = getenv("EMBER_PARALLEL_THREADS");
    if (env && env[0]) {
        long v = strtol(env, NULL, 10);
        if (v <= 1) {
            want = 1u;
        } else {
            want = (v >= (long)EIR2_PARALLEL_MAX_WORKERS) ? EIR2_PARALLEL_MAX_WORKERS : (uint32_t)v;
        }
    } else {
        want = detect_hw_worker_cap();
    }
    tls->parallel_worker_count = want;
    return want;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void install_worker_tls(const struct Eir2ParallelPool* p, uint32_t wid, jmp_buf* env, char* local_err,
                               size_t errlen) {
    uint64_t al_lim = p->alloca_base + (uint64_t)wid * p->alloca_slice;
    uint64_t al_sp = al_lim + p->alloca_slice;
    eir2_jit_set_alloca(al_sp, al_lim);

    Eir2JitTlsRt* tls = eir2_jit_rt_tls();
    memset(tls, 0, sizeof(*tls));
    tls->mod = p->mod;
    tls->mem = p->mem;
    tls->mem_size = p->mem_size;
    tls->cancel_flag = p->cancel_flag;
    tls->runtime_ud = p->runtime_ud;
    tls->gsm_decode_cb = p->gsm_decode_cb;
    tls->abort_jmp = env;
    tls->err = local_err;
    tls->errlen = errlen;
    tls->in_parallel_worker = 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void record_worker_failure(struct Eir2ParallelPool* p, const char* local_err) {
    if (atomic_exchange_explicit(&p->failed, 1, memory_order_acq_rel) == 0) {
        snprintf(p->first_err, sizeof(p->first_err), "%s", local_err[0] ? local_err : "parallel worker aborted");
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void execute_worker_loop(struct Eir2ParallelPool* p) {
    for (;;) {
        if (atomic_load_explicit(&p->failed, memory_order_relaxed) != 0) {
            return;
        }
        uint32_t item = atomic_fetch_add_explicit(&p->next_item, 1u, memory_order_relaxed);
        if (item >= p->count) {
            return;
        }
        p->mod->parallel_tramp(p->mem, p->fn_addr, item, p->ctx_va);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void run_worker_items(struct Eir2ParallelPool* p, uint32_t wid) {
    uint64_t* tls_al = eir2_jit_alloca_state();
    uint64_t prev_al[2] = { tls_al[0], tls_al[1] };
    Eir2JitTlsRt* tls = eir2_jit_rt_tls();
    Eir2JitTlsRt prev_rt = *tls;

    jmp_buf env;
    char local_err[256] = { 0 };
    Eir2JitFpCtrlSave fp_init = eir2_jit_rt_save_fp_ctrl(p->mod->flags);
    volatile int fp_active = fp_init.active;
    volatile uint64_t fp_saved = fp_init.saved;

    install_worker_tls(p, wid, &env, local_err, sizeof(local_err));
    if (setjmp(env) == 0) {
        execute_worker_loop(p);
    } else {
        Eir2JitFpCtrlSave fp_restore = { fp_active, fp_saved };
        eir2_jit_rt_restore_fp_ctrl(fp_restore);
        record_worker_failure(p, local_err);
    }

    eir2_jit_set_alloca(prev_al[0], prev_al[1]);
    *tls = prev_rt;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint32_t wait_for_next_gen(struct Eir2ParallelPool* p, uint32_t seen_gen) {
    uint32_t g = atomic_load_explicit(&p->gen, memory_order_acquire);
    for (int spin = 0; g == seen_gen && spin < EIR2_PARALLEL_SPIN_ITERS; spin++) {
        parallel_cpu_relax();
        g = atomic_load_explicit(&p->gen, memory_order_acquire);
    }
    if (g != seen_gen) {
        return g;
    }
    pthread_mutex_lock(&p->mu);
    atomic_fetch_add_explicit(&p->sleeping, 1u, memory_order_seq_cst);
    while ((g = atomic_load_explicit(&p->gen, memory_order_seq_cst)) == seen_gen) {
        pthread_cond_wait(&p->cv_work, &p->mu);
    }
    atomic_fetch_sub_explicit(&p->sleeping, 1u, memory_order_relaxed);
    pthread_mutex_unlock(&p->mu);
    return g;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void signal_helper_done(struct Eir2ParallelPool* p) {
    if (atomic_fetch_sub_explicit(&p->remaining, 1u, memory_order_seq_cst) != 1u) {
        return;
    }
    if (atomic_load_explicit(&p->caller_sleeping, memory_order_seq_cst) != 0) {
        pthread_mutex_lock(&p->mu);
        pthread_cond_signal(&p->cv_done);
        pthread_mutex_unlock(&p->mu);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void* parallel_helper_main(void* arg) {
    ParallelHelperArg* ha = (ParallelHelperArg*)arg;
    struct Eir2ParallelPool* p = ha->pool;
    uint32_t wid = ha->wid;
    uint32_t seen_gen = 0;

    for (;;) {
        seen_gen = wait_for_next_gen(p, seen_gen);
        if (atomic_load_explicit(&p->stop, memory_order_acquire) != 0) {
            return NULL;
        }
        if (wid < p->active_workers) {
            run_worker_items(p, wid);
        }
        signal_helper_done(p);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static size_t helper_stack_size(void) {
    size_t stack_sz = EIR2_PARALLEL_STACK_SIZE;
#ifdef PTHREAD_STACK_MIN
    if (stack_sz < (size_t)PTHREAD_STACK_MIN) {
        stack_sz = (size_t)PTHREAD_STACK_MIN;
    }
#endif
    return stack_sz;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void spawn_parallel_helpers(struct Eir2ParallelPool* p, uint32_t want_helpers) {
    pthread_attr_t attr;
    int has_attr = (pthread_attr_init(&attr) == 0);
    if (has_attr) {
        (void)pthread_attr_setstacksize(&attr, helper_stack_size());
    }
    for (uint32_t i = 0; i < want_helpers; i++) {
        p->helper_args[i].pool = p;
        p->helper_args[i].wid = i + 1u;
        if (pthread_create(&p->helpers[i], has_attr ? &attr : NULL, parallel_helper_main, &p->helper_args[i]) != 0) {
            break;
        }
        p->num_helpers++;
    }
    if (has_attr) {
        pthread_attr_destroy(&attr);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static struct Eir2ParallelPool* parallel_pool_create(uint32_t total_workers) {
    void* raw = NULL;
    if (posix_memalign(&raw, 64u, sizeof(struct Eir2ParallelPool)) != 0 || !raw) {
        return NULL;
    }
    struct Eir2ParallelPool* p = (struct Eir2ParallelPool*)raw;
    memset(p, 0, sizeof(*p));
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_work, NULL);
    pthread_cond_init(&p->cv_done, NULL);
    atomic_init(&p->gen, 0u);
    atomic_init(&p->remaining, 0u);
    atomic_init(&p->sleeping, 0u);
    atomic_init(&p->caller_sleeping, 0);
    atomic_init(&p->stop, 0);
    atomic_init(&p->next_item, 0u);
    atomic_init(&p->failed, 0);

    uint32_t want_helpers = (total_workers > 1u) ? (total_workers - 1u) : 0u;
    spawn_parallel_helpers(p, want_helpers);
    return p;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir2_jit_parallel_pool_destroy(struct Eir2ParallelPool* p) {
    if (!p) {
        return;
    }
    if (p->num_helpers > 0) {
        atomic_store_explicit(&p->stop, 1, memory_order_release);
        atomic_fetch_add_explicit(&p->gen, 1u, memory_order_seq_cst);
        pthread_mutex_lock(&p->mu);
        pthread_cond_broadcast(&p->cv_work);
        pthread_mutex_unlock(&p->mu);
        for (uint32_t i = 0; i < p->num_helpers; i++) {
            pthread_join(p->helpers[i], NULL);
        }
    }
    pthread_cond_destroy(&p->cv_done);
    pthread_cond_destroy(&p->cv_work);
    pthread_mutex_destroy(&p->mu);
    free(p);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int spin_until_helpers_done(struct Eir2ParallelPool* p) {
    for (int spin = 0; spin < EIR2_PARALLEL_SPIN_ITERS; spin++) {
        if (atomic_load_explicit(&p->remaining, memory_order_acquire) == 0u) {
            return 1;
        }
        parallel_cpu_relax();
    }
    return atomic_load_explicit(&p->remaining, memory_order_acquire) == 0u;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void park_caller_until_done(struct Eir2ParallelPool* p) {
    pthread_mutex_lock(&p->mu);
    atomic_store_explicit(&p->caller_sleeping, 1, memory_order_seq_cst);
    while (atomic_load_explicit(&p->remaining, memory_order_seq_cst) != 0u) {
        pthread_cond_wait(&p->cv_done, &p->mu);
    }
    atomic_store_explicit(&p->caller_sleeping, 0, memory_order_relaxed);
    pthread_mutex_unlock(&p->mu);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void wait_helpers_join(struct Eir2ParallelPool* p) {
    while (atomic_load_explicit(&p->remaining, memory_order_acquire) != 0u) {
        if (spin_until_helpers_done(p)) {
            return;
        }
        park_caller_until_done(p);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void setup_job_fields(struct Eir2ParallelPool* p, const Eir2JitTlsRt* tls, const void* fn_addr, uint32_t count,
                             uint32_t ctx_va, uint32_t active_workers) {
    const uint64_t* tls_al = eir2_jit_alloca_state();
    uint64_t al_sp = tls_al[0];
    uint64_t al_lim = tls_al[1];
    uint64_t avail = (al_sp > al_lim) ? (al_sp - al_lim) : 0u;
    uint64_t slice = (avail / active_workers) & ~(uint64_t)15u;

    p->mod = tls->mod;
    p->fn_addr = fn_addr;
    p->mem = tls->mem;
    p->mem_size = tls->mem_size;
    p->cancel_flag = tls->cancel_flag;
    p->runtime_ud = tls->runtime_ud;
    p->gsm_decode_cb = tls->gsm_decode_cb;
    p->count = count;
    p->ctx_va = ctx_va;
    p->active_workers = active_workers;
    p->alloca_base = al_lim;
    p->alloca_slice = slice;
    p->first_err[0] = '\0';
    atomic_store_explicit(&p->next_item, 0u, memory_order_relaxed);
    atomic_store_explicit(&p->failed, 0, memory_order_relaxed);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void dispatch_pool_job(struct Eir2ParallelPool* p, const Eir2JitTlsRt* tls, const void* fn_addr, uint32_t count,
                              uint32_t ctx_va) {
    uint32_t total_workers = 1u + p->num_helpers;
    uint32_t active = (count < total_workers) ? count : total_workers;
    setup_job_fields(p, tls, fn_addr, count, ctx_va, active);

    if (p->num_helpers > 0) {
        atomic_store_explicit(&p->remaining, p->num_helpers, memory_order_release);
        atomic_fetch_add_explicit(&p->gen, 1u, memory_order_seq_cst);
        if (atomic_load_explicit(&p->sleeping, memory_order_seq_cst) > 0u) {
            pthread_mutex_lock(&p->mu);
            pthread_cond_broadcast(&p->cv_work);
            pthread_mutex_unlock(&p->mu);
        }
    }

    run_worker_items(p, 0u);
    if (p->num_helpers > 0) {
        wait_helpers_join(p);
    }
    if (atomic_load_explicit(&p->failed, memory_order_acquire) != 0) {
        eir2_jit_rt_abort(p->first_err);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void run_inline_job(const Eir2JitTlsRt* tls, const void* fn_addr, uint32_t count, uint32_t ctx_va) {
    struct Eir2ParallelPool local;
    memset(&local, 0, sizeof(local));
    atomic_init(&local.next_item, 0u);
    atomic_init(&local.failed, 0);
    setup_job_fields(&local, tls, fn_addr, count, ctx_va, 1u);
    run_worker_items(&local, 0u);
    if (atomic_load_explicit(&local.failed, memory_order_acquire) != 0) {
        eir2_jit_rt_abort(local.first_err);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static const void* parallel_target_for_table(const Eir2JitModule* mod, uint32_t table_idx) {
    if (!mod || !mod->parallel_tramp) {
        return NULL;
    }
    if (table_idx >= mod->parallel_target_count) {
        return NULL;
    }
    return mod->parallel_targets[table_idx];
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static const void* validate_parallel_for_args(const Eir2JitTlsRt* tls, uint32_t table_idx, int32_t count) {
    if (tls->in_parallel_worker) {
        eir2_jit_rt_abort("nested host_parallel_for is not permitted");
    }
    if (count < 0 || (uint32_t)count > EIR2_MAX_PARALLEL_FOR_COUNT) {
        eir2_jit_rt_abort("host_parallel_for count out of bounds");
    }
    const void* fn_addr = parallel_target_for_table(tls->mod, table_idx);
    if (!fn_addr) {
        eir2_jit_rt_abort("host_parallel_for table index invalid or signature mismatch");
    }
    return fn_addr;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir2_jit_rt_parallel_for(uint32_t table_idx, int32_t count, uint32_t ctx_va) {
    Eir2JitTlsRt* tls = eir2_jit_rt_tls();
    const void* fn_addr = validate_parallel_for_args(tls, table_idx, count);
    if (count == 0) {
        return;
    }

    uint32_t want = choose_worker_count(tls);
    if (count == 1 || want <= 1u) {
        run_inline_job(tls, fn_addr, (uint32_t)count, ctx_va);
        return;
    }
    if (!tls->parallel_pool) {
        tls->parallel_pool = parallel_pool_create(want);
    }
    if (!tls->parallel_pool || tls->parallel_pool->num_helpers == 0u) {
        run_inline_job(tls, fn_addr, (uint32_t)count, ctx_va);
        return;
    }
    dispatch_pool_job(tls->parallel_pool, tls, fn_addr, (uint32_t)count, ctx_va);
}
