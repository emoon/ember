// ember_eir_jit_rt.c — ISA-independent runtime and stream decoder shared by
// the EIR JIT backends (ADR 0008, issue #135).
//
// Compiled with -fno-builtin-fmod -ffp-contract=off so every math callout
// reproduces ember_eir_interp.c bit-for-bit.
// /

#include "ember_eir_jit_rt.h"
#include "ember_gsm.h"

#include <math.h>
#include <setjmp.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if EIR_X64_SSE41_RT
#include <smmintrin.h>
#endif

#if EIR_COMPILER_CLANG
#pragma STDC FP_CONTRACT OFF
#endif

#if defined(__x86_64__) || defined(_M_X64)
#define EIR_RT_HOST_X64 1
#define EIR_RT_HOST_A64 0
#elif defined(__aarch64__) || defined(_M_ARM64)
#define EIR_RT_HOST_X64 0
#define EIR_RT_HOST_A64 1
#else
#define EIR_RT_HOST_X64 0
#define EIR_RT_HOST_A64 0
#endif

/* ---- Per-thread execution state ------------------------------------------ */

static _Thread_local uint64_t s_tls_alloca[2] = { 0, 0 };
static _Thread_local EirJitXfer s_tls_xfer;
static _Thread_local EirJitTlsRt s_tls_rt;
static _Atomic uint32_t s_cancel_armed = 0;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int rt_fail_msg(char* err, size_t errlen, const char* msg) {
    if (err && errlen) {
        snprintf(err, errlen, "%s", msg);
    }
    return -1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

uint64_t* eir_jit_alloca_state(void) {
    return s_tls_alloca;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir_jit_set_alloca(uint64_t sp, uint64_t limit) {
    s_tls_alloca[0] = sp;
    s_tls_alloca[1] = limit;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

EirJitXfer* eir_jit_xfer_buf(void) {
    return &s_tls_xfer;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

EirJitTlsRt* eir_jit_rt_tls(void) {
    return &s_tls_rt;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir_jit_rt_abort(const char* msg) {
    if (s_tls_rt.err && s_tls_rt.errlen) {
        snprintf(s_tls_rt.err, s_tls_rt.errlen, "%s", msg);
    }
    if (s_tls_rt.abort_jmp) {
        longjmp(*s_tls_rt.abort_jmp, 1);
    }
    __builtin_trap();
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir_jit_rt_trap(uint32_t kind) {
    static const char* const k_msgs[4] = {
        [EIR_TRAP_TRAP] = "EIR trap executed",
        [EIR_TRAP_UNREACHABLE] = "EIR unreachable executed",
        [EIR_TRAP_ALLOCA] = "EIR alloca arena exhausted",
        [EIR_TRAP_ICALL_OOB] = "EIR indirect call index out of bounds",
    };
    const char* msg = (kind < 4u) ? k_msgs[kind] : "EIR trap executed";
    eir_jit_rt_abort(msg);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static inline void jit_check_cancel(void) {
    if (__builtin_expect(s_tls_rt.cancel_flag != NULL && __atomic_load_n(s_tls_rt.cancel_flag, __ATOMIC_RELAXED) != 0,
                         0)) {
        eir_jit_rt_abort("cancelled");
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir_jit_rt_cancel_abort(void) {
    eir_jit_rt_abort("cancelled");
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir_jit_rt_check_cancel(void) {
    jit_check_cancel();
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

const uint32_t* eir_jit_rt_cancel_armed_ptr(void) {
    return (const uint32_t*)&s_cancel_armed;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#if defined(__linux__) && (!defined(__PIC__) || defined(__PIE__))
#define EIR_RT_LINUX_STATIC_TLS 1
#else
#define EIR_RT_LINUX_STATIC_TLS 0
#endif

#if EIR_RT_LINUX_STATIC_TLS && (EIR_RT_HOST_X64 || EIR_RT_HOST_A64)
static int rt_tls_offset_in_range(int64_t diff) {
#if EIR_RT_HOST_X64
    return diff >= INT32_MIN && diff <= INT32_MAX;
#elif EIR_RT_HOST_A64
    return diff >= 0 && (diff & 7) == 0 && (diff / 8) <= 0xfff;
#else
    (void)diff;
    return 0;
#endif
}
#endif

static int s_tls_cancel_override = -1;

void eir_jit_rt_set_tls_cancel_override(int mode) {
    s_tls_cancel_override = mode;
}

int eir_jit_rt_tls_cancel_disabled(void) {
    return s_tls_cancel_override == 0;
}

int eir_jit_rt_tls_cancel_offset(int64_t* out_off) {
    if (s_tls_cancel_override == 0) {
        return 0;
    }
#if EIR_RT_LINUX_STATIC_TLS && (EIR_RT_HOST_X64 || EIR_RT_HOST_A64)
    uintptr_t tp = 0;
#if EIR_RT_HOST_X64
    __asm__("mov %%fs:0, %0" : "=r"(tp));
#else
    __asm__("mrs %0, tpidr_el0" : "=r"(tp));
#endif
    int64_t diff = (int64_t)((uintptr_t)&s_tls_rt.cancel_flag - tp);
    if (rt_tls_offset_in_range(diff)) {
        *out_off = diff;
        return 1;
    }
#endif
    (void)out_off;
    return 0;
}

/* ---- Math callouts (bit-exact with ember_eir_interp.c) ------------------ */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static double rt_fabs_f64(double a) {
    uint64_t bits;
    memcpy(&bits, &a, 8);
    bits &= UINT64_C(0x7fffffffffffffff);
    memcpy(&a, &bits, 8);
    return a;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static float rt_fabs_f32(float a) {
    uint32_t bits;
    memcpy(&bits, &a, 4);
    bits &= 0x7fffffffu;
    memcpy(&a, &bits, 4);
    return a;
}

#if EIR_X64_SSE41_RT
///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

__attribute__((target("sse4.1"))) static double rt_inline_sin_sse41(double x) {
    double inv_2pi = 1.0 / (2.0 * 3.14159265358979323846);
    double t = x * inv_2pi;
    double s = t + copysign(0.5, t);
    __m128d vs = _mm_set_sd(s);
    double n = _mm_cvtsd_f64(_mm_round_sd(vs, vs, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
    return eir_inline_sin_body(x, n);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int rt_has_sse41(void) {
    static atomic_int s_cached = -1;
    int cur = atomic_load_explicit(&s_cached, memory_order_relaxed);
    if (cur < 0) {
        cur = __builtin_cpu_supports("sse4.1") ? 1 : 0;
        atomic_store_explicit(&s_cached, cur, memory_order_relaxed);
    }
    return cur;
}
#endif

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static double rt_inline_sin(double x) {
#if EIR_X64_SSE41_RT
    if (__builtin_expect(rt_has_sse41(), 1)) {
        return rt_inline_sin_sse41(x);
    }
#endif
    double inv_2pi = 1.0 / (2.0 * 3.14159265358979323846);
    double n = eir_round_llvm_x86_f64(x * inv_2pi);
    return eir_inline_sin_body(x, n);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

double eir_jit_call_sin_f64(double a) {
    jit_check_cancel();
    return rt_inline_sin(a);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

double eir_jit_call_cos_f64(double a) {
    jit_check_cancel();
    return rt_inline_sin(a + 1.5707963267948966);
}

#if EIR_X64_SSE41_RT
///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

__attribute__((target("sse4.1"))) double eir_jit_call_sin_f64_sse41(double a) {
    jit_check_cancel();
    return rt_inline_sin_sse41(a);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

__attribute__((target("sse4.1"))) double eir_jit_call_cos_f64_sse41(double a) {
    jit_check_cancel();
    return rt_inline_sin_sse41(a + 1.5707963267948966);
}
#endif

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static double rt_math_f64_rounding(int callee, double a) {
    switch (callee) {
        case EIR_MATH_FABS:
            return rt_fabs_f64(a);
        case EIR_MATH_FLOOR:
            return floor(a);
        case EIR_MATH_CEIL:
            return ceil(a);
        case EIR_MATH_TRUNC:
            return trunc(a);
        case EIR_MATH_ROUND:
            return eir_round_llvm_x86_f64(a);
        case EIR_MATH_NEARBYINT:
            return nearbyint(a);
        case EIR_MATH_RINT:
            return rint(a);
        default:
            return sqrt(a);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static double rt_flush_subnormal_f64(double x) {
    uint64_t bits = 0;
    memcpy(&bits, &x, sizeof(bits));
    if ((bits & UINT64_C(0x7ff0000000000000)) == 0) {
        bits &= UINT64_C(0x8000000000000000);
        memcpy(&x, &bits, sizeof(x));
    }
    return x;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static double rt_math_f64_fmod(double a, double b) {
    const EirJitTlsRt* rt = eir_jit_rt_tls();
    if (rt->mod && (rt->mod->flags & EIR_FLAG_FTZ)) {
        a = rt_flush_subnormal_f64(a);
        b = rt_flush_subnormal_f64(b);
        return rt_flush_subnormal_f64(fmod(a, b));
    }
    return fmod(a, b);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static double rt_math_f64_transcend(int callee, double a, double b) {
    switch (callee) {
        case EIR_MATH_SIN:
            return rt_inline_sin(a);
        case EIR_MATH_COS:
            return rt_inline_sin(a + 1.5707963267948966);
        case EIR_MATH_EXP2:
            return eir_inline_exp2(a);
        case EIR_MATH_LOG2:
            return eir_inline_log2(a);
        case EIR_MATH_POW:
            return pow(a, b);
        case EIR_MATH_FMOD:
            return rt_math_f64_fmod(a, b);
        case EIR_MATH_ATAN2:
            return atan2(a, b);
        default:
            return 0.0;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

double eir_jit_math_f64(int callee, double a, double b) {
    jit_check_cancel();
    if (callee >= EIR_MATH_FLOOR && callee <= EIR_MATH_SQRT) {
        return rt_math_f64_rounding(callee, a);
    }
    return rt_math_f64_transcend(callee, a, b);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

float eir_jit_math_f32(int callee, float a, float b) {
    jit_check_cancel();
    switch (callee) {
        case EIR_MATH_FABS:
            return rt_fabs_f32(a);
        case EIR_MATH_FLOOR:
            return floorf(a);
        case EIR_MATH_CEIL:
            return ceilf(a);
        case EIR_MATH_TRUNC:
            return truncf(a);
        case EIR_MATH_ROUND:
            return eir_round_llvm_x86_f32(a);
        case EIR_MATH_NEARBYINT:
            return nearbyintf(a);
        case EIR_MATH_RINT:
            return rintf(a);
        case EIR_MATH_SQRT:
            return sqrtf(a);
        default:
            return (float)eir_jit_math_f64(callee, (double)a, (double)b);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

double eir_jit_fma_f64(double a, double b, double c) {
    return fma(a, b, c);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

float eir_jit_fma_f32(float a, float b, float c) {
    return fmaf(a, b, c);
}

/* ---- Extensible CALL_RUNTIME intrinsic callouts -------------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static inline int rt_mem_ok(uint64_t mem_size, uint64_t addr, uint64_t n) {
    return addr + n <= mem_size && addr + n >= addr;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int32_t eir_jit_rt_host_commit(int32_t frames) {
    int32_t cancelled = 0;
    if (s_tls_rt.in_parallel_worker) {
        eir_jit_rt_abort("host_commit is not permitted inside host_parallel_for");
    }
    if (frames < 0 || (uint32_t)frames > EIR_MAX_HOST_COMMIT_FRAMES) {
        eir_jit_rt_abort("host_commit frame count out of bounds");
    }
    if (s_tls_rt.host_commit_cb) {
        if (s_tls_rt.host_commit_cb(s_tls_rt.runtime_ud, frames, &cancelled) != 0) {
            eir_jit_rt_abort("host_commit runtime callback failed");
        }
        return cancelled;
    }
    if (s_tls_rt.cancel_flag && __atomic_load_n(s_tls_rt.cancel_flag, __ATOMIC_RELAXED) != 0) {
        return 1;
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int32_t eir_jit_rt_gsm_decode(uint32_t dst_va, uint32_t src_va, int32_t src_bytes, int32_t dst_samples) {
    int32_t decoded = 0;
    if (src_bytes < 0 || dst_samples < 0) {
        eir_jit_rt_abort("gsm_decode negative length argument");
    }
    if (!rt_mem_ok(s_tls_rt.mem_size, src_va, (uint64_t)(uint32_t)src_bytes)
        || !rt_mem_ok(s_tls_rt.mem_size, dst_va, (uint64_t)(uint32_t)dst_samples * 2u)) {
        eir_jit_rt_abort("gsm_decode guest span out of bounds");
    }
    if (s_tls_rt.gsm_decode_cb) {
        if (s_tls_rt.gsm_decode_cb(s_tls_rt.runtime_ud, s_tls_rt.mem, s_tls_rt.mem_size, dst_va, src_va, src_bytes,
                                   dst_samples, &decoded)
            != 0) {
            eir_jit_rt_abort("gsm_decode runtime callback failed");
        }
        return decoded;
    }
    EmberGsmGuestReq req = { s_tls_rt.mem, s_tls_rt.mem_size, dst_va, src_va, src_bytes, dst_samples };
    if (ember_gsm_decode_guest(&req, &decoded) != 0) {
        eir_jit_rt_abort("gsm_decode invalid or truncated MS-GSM 6.10 input");
    }
    return decoded;
}

/* ---- High-level execution wrapper ---------------------------------------- */

EirJitFpCtrlSave eir_jit_rt_save_fp_ctrl(uint8_t flags) {
    EirJitFpCtrlSave st = { (flags & (EIR_FLAG_FTZ | EIR_FLAG_RZ)) != 0, 0 };
    if (!st.active) {
        return st;
    }
#if EIR_RT_HOST_X64
    uint32_t mxcsr = 0;
    __asm__ __volatile__("stmxcsr %0" : "=m"(mxcsr) : : "memory");
    st.saved = mxcsr;
#elif EIR_RT_HOST_A64
    uint64_t fpcr = 0;
    __asm__ __volatile__("mrs %0, fpcr" : "=r"(fpcr) : : "memory");
    st.saved = fpcr;
#endif
    return st;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir_jit_rt_restore_fp_ctrl(EirJitFpCtrlSave st) {
    if (!st.active) {
        return;
    }
#if EIR_RT_HOST_X64
    uint32_t mxcsr = (uint32_t)st.saved;
    __asm__ __volatile__("ldmxcsr %0" : : "m"(mxcsr) : "memory");
#elif EIR_RT_HOST_A64
    uint64_t fpcr = st.saved;
    __asm__ __volatile__("msr fpcr, %0" : : "r"(fpcr) : "memory");
#endif
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void rt_install_exec_tls(const EirJitModule* mod, const EirExecCtx* ctx, jmp_buf* env, char* err,
                                size_t errlen) {
    s_tls_alloca[0] = ctx->alloca_sp;
    s_tls_alloca[1] = ctx->alloca_limit;
    memset(&s_tls_rt, 0, sizeof(s_tls_rt));
    s_tls_rt.mod = mod;
    s_tls_rt.mem = ctx->mem;
    s_tls_rt.mem_size = ctx->mem_size;
    s_tls_rt.cancel_flag = ctx->cancel_flag;
    s_tls_rt.runtime_ud = ctx->runtime_ud;
    s_tls_rt.host_commit_cb = ctx->host_commit_cb;
    s_tls_rt.gsm_decode_cb = ctx->gsm_decode_cb;
    s_tls_rt.abort_jmp = env;
    s_tls_rt.err = err;
    s_tls_rt.errlen = errlen;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir_jit_exec(const EirJitModule* mod, EirExecCtx* ctx, char* err, size_t errlen) {
    if (!mod || !mod->entry || !ctx) {
        return rt_fail_msg(err, errlen, "NULL JIT module or execution context");
    }
    if (!ctx->mem && ctx->mem_size > 0) {
        return rt_fail_msg(err, errlen, "NULL flat memory with non-zero mem_size");
    }

    uint64_t prev_alloca[2] = { s_tls_alloca[0], s_tls_alloca[1] };
    EirJitTlsRt prev_rt = s_tls_rt;
    jmp_buf env;
    EirJitFpCtrlSave fp_init = eir_jit_rt_save_fp_ctrl(mod->flags);
    volatile int fp_active = fp_init.active;
    volatile uint64_t fp_saved = fp_init.saved;

    int armed = (ctx->cancel_flag != NULL);
    if (armed) {
        atomic_fetch_add_explicit(&s_cancel_armed, 1u, memory_order_relaxed);
    }
    rt_install_exec_tls(mod, ctx, &env, err, errlen);

    int rc = 0;
    if (setjmp(env) == 0) {
        mod->entry(ctx->mem);
    } else {
        rc = -1;
        /* Unwinding through longjmp skips the JIT entry shim's MXCSR/FPCR restore. */
        EirJitFpCtrlSave fp_restore = { fp_active, fp_saved };
        eir_jit_rt_restore_fp_ctrl(fp_restore);
    }

    eir_jit_parallel_pool_destroy(s_tls_rt.parallel_pool);
    if (armed) {
        atomic_fetch_sub_explicit(&s_cancel_armed, 1u, memory_order_relaxed);
    }
    ctx->alloca_sp = (uint32_t)s_tls_alloca[0];
    s_tls_alloca[0] = prev_alloca[0];
    s_tls_alloca[1] = prev_alloca[1];
    s_tls_rt = prev_rt;
    return rc;
}

/* ---- Guard-reserved flat memory (delegates to shared ember_eir_mem.c) --- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir_jit_mem_reserve(EirMem* mem, uint64_t usable, char* err, size_t errlen) {
    return eir_mem_reserve(mem, usable, err, errlen);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir_jit_mem_free(EirMem* mem) {
    eir_mem_free(mem);
}

/* ---- Timing -------------------------------------------------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

double eir_jit_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

/* ---- Open-addressed constant pool intern table --------------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static size_t pool_hash_v128(EirJitV128 v) {
    uint64_t h = v.lo ^ (v.hi * UINT64_C(0x9e3779b97f4a7c15));
    h ^= h >> 30;
    h *= UINT64_C(0xbf58476d1ce4e5b9);
    h ^= h >> 27;
    h *= UINT64_C(0x94d049bb133111eb);
    return (size_t)(h ^ (h >> 31));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int pool_rehash(EirJitPool* p, size_t new_cap) {
    uint32_t* nht = (uint32_t*)calloc(new_cap, sizeof(uint32_t));
    if (!nht) {
        return -1;
    }
    size_t mask = new_cap - 1u;
    for (size_t i = 0; i < p->count; i++) {
        size_t pos = pool_hash_v128(p->entries[i]) & mask;
        while (nht[pos] != 0u) {
            pos = (pos + 1u) & mask;
        }
        nht[pos] = (uint32_t)(i + 1u);
    }
    free(p->ht);
    p->ht = nht;
    p->ht_cap = new_cap;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int pool_grow_entries(EirJitPool* p) {
    if (p->count < p->cap) {
        return 0;
    }
    size_t nc = p->cap ? p->cap * 2u : 64u;
    EirJitV128* ne = (EirJitV128*)realloc(p->entries, nc * sizeof(EirJitV128));
    if (!ne) {
        return -1;
    }
    p->entries = ne;
    p->cap = nc;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int pool_find_slot(const EirJitPool* p, EirJitV128 v, uint32_t* out_idx, size_t* out_pos) {
    size_t mask = p->ht_cap - 1u;
    size_t pos = pool_hash_v128(v) & mask;
    while (p->ht[pos] != 0u) {
        uint32_t idx = p->ht[pos] - 1u;
        if (p->entries[idx].lo == v.lo && p->entries[idx].hi == v.hi) {
            *out_idx = idx;
            return 1;
        }
        pos = (pos + 1u) & mask;
    }
    *out_pos = pos;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir_jit_pool_intern(EirJitPool* p, EirJitV128 v, uint32_t* out_idx) {
    if ((p->count + 1u) * 2u > p->ht_cap) {
        size_t nc = p->ht_cap ? p->ht_cap * 2u : 128u;
        if (pool_rehash(p, nc) < 0) {
            return -1;
        }
    }
    size_t pos = 0;
    if (pool_find_slot(p, v, out_idx, &pos)) {
        return 0;
    }
    if (pool_grow_entries(p) < 0) {
        return -1;
    }
    uint32_t idx = (uint32_t)p->count++;
    p->entries[idx] = v;
    p->ht[pos] = idx + 1u;
    *out_idx = idx;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir_jit_pool_free(EirJitPool* p) {
    free(p->entries);
    free(p->ht);
    memset(p, 0, sizeof(*p));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir_jit_ensure_blk_tables(uint32_t (**bstart)[3], size_t** blk_code, uint32_t* capblk, uint32_t nblk) {
    if (nblk > *capblk) {
        uint32_t nc = *capblk ? *capblk : 32u;
        while (nc < nblk) {
            nc = (nc <= UINT32_MAX / 2u) ? (nc * 2u) : nblk;
        }
        uint32_t (*nb)[3] = (uint32_t (*)[3])realloc(*bstart, (size_t)nc * sizeof(**bstart));
        if (!nb) {
            return -1;
        }
        *bstart = nb;
        size_t* nc_code = (size_t*)realloc(*blk_code, (size_t)nc * sizeof(size_t));
        if (!nc_code) {
            return -1;
        }
        *blk_code = nc_code;
        *capblk = nc;
    }
    memset(*blk_code, 0, (size_t)nblk * sizeof(size_t));
    return 0;
}
