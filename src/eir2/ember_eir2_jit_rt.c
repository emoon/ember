// ember_eir2_jit_rt.c — ISA-independent runtime and stream decoder shared by
// the EIR v2 JIT backends (ADR 0008, issue #135).
//
// Compiled with -fno-builtin-fmod -ffp-contract=off so every math callout
// reproduces ember_eir2_interp.c bit-for-bit.
// /

#include "ember_eir2_jit_rt.h"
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
#define EIR2_RT_HOST_X64 1
#define EIR2_RT_HOST_A64 0
#elif defined(__aarch64__) || defined(_M_ARM64)
#define EIR2_RT_HOST_X64 0
#define EIR2_RT_HOST_A64 1
#else
#define EIR2_RT_HOST_X64 0
#define EIR2_RT_HOST_A64 0
#endif

/* ---- Per-thread execution state ------------------------------------------ */

static _Thread_local uint64_t s_tls_alloca[2] = { 0, 0 };
static _Thread_local Eir2JitXfer s_tls_xfer;
static _Thread_local Eir2JitTlsRt s_tls_rt;
static _Atomic uint32_t s_cancel_armed = 0;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int rt_fail_msg(char* err, size_t errlen, const char* msg) {
    if (err && errlen) {
        snprintf(err, errlen, "%s", msg);
    }
    return -1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

uint64_t* eir2_jit_alloca_state(void) {
    return s_tls_alloca;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir2_jit_set_alloca(uint64_t sp, uint64_t limit) {
    s_tls_alloca[0] = sp;
    s_tls_alloca[1] = limit;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

Eir2JitXfer* eir2_jit_xfer_buf(void) {
    return &s_tls_xfer;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

Eir2JitTlsRt* eir2_jit_rt_tls(void) {
    return &s_tls_rt;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir2_jit_rt_abort(const char* msg) {
    if (s_tls_rt.err && s_tls_rt.errlen) {
        snprintf(s_tls_rt.err, s_tls_rt.errlen, "%s", msg);
    }
    if (s_tls_rt.abort_jmp) {
        longjmp(*s_tls_rt.abort_jmp, 1);
    }
    __builtin_trap();
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir2_jit_rt_trap(uint32_t kind) {
    static const char* const k_msgs[4] = {
        [EIR2_TRAP_TRAP] = "EIR v2 trap executed",
        [EIR2_TRAP_UNREACHABLE] = "EIR v2 unreachable executed",
        [EIR2_TRAP_ALLOCA] = "EIR v2 alloca arena exhausted",
        [EIR2_TRAP_ICALL_OOB] = "EIR v2 indirect call index out of bounds",
    };
    const char* msg = (kind < 4u) ? k_msgs[kind] : "EIR v2 trap executed";
    eir2_jit_rt_abort(msg);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static inline void jit_check_cancel(void) {
    if (__builtin_expect(s_tls_rt.cancel_flag != NULL && __atomic_load_n(s_tls_rt.cancel_flag, __ATOMIC_RELAXED) != 0,
                         0)) {
        eir2_jit_rt_abort("cancelled");
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir2_jit_rt_cancel_abort(void) {
    eir2_jit_rt_abort("cancelled");
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir2_jit_rt_check_cancel(void) {
    jit_check_cancel();
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

const uint32_t* eir2_jit_rt_cancel_armed_ptr(void) {
    return (const uint32_t*)&s_cancel_armed;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#if defined(__linux__) && (!defined(__PIC__) || defined(__PIE__))
#define EIR2_RT_LINUX_STATIC_TLS 1
#else
#define EIR2_RT_LINUX_STATIC_TLS 0
#endif

#if EIR2_RT_LINUX_STATIC_TLS && (EIR2_RT_HOST_X64 || EIR2_RT_HOST_A64)
static int rt_tls_offset_in_range(int64_t diff) {
#if EIR2_RT_HOST_X64
    return diff >= INT32_MIN && diff <= INT32_MAX;
#elif EIR2_RT_HOST_A64
    return diff >= 0 && (diff & 7) == 0 && (diff / 8) <= 0xfff;
#else
    (void)diff;
    return 0;
#endif
}
#endif

static int s_tls_cancel_override = -1;

void eir2_jit_rt_set_tls_cancel_override(int mode) {
    s_tls_cancel_override = mode;
}

int eir2_jit_rt_tls_cancel_disabled(void) {
    return s_tls_cancel_override == 0;
}

int eir2_jit_rt_tls_cancel_offset(int64_t* out_off) {
    if (s_tls_cancel_override == 0) {
        return 0;
    }
#if EIR2_RT_LINUX_STATIC_TLS && (EIR2_RT_HOST_X64 || EIR2_RT_HOST_A64)
    uintptr_t tp = 0;
#if EIR2_RT_HOST_X64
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

/* ---- Math callouts (bit-exact with ember_eir2_interp.c) ------------------ */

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

double eir2_jit_call_sin_f64(double a) {
    jit_check_cancel();
    return rt_inline_sin(a);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

double eir2_jit_call_cos_f64(double a) {
    jit_check_cancel();
    return rt_inline_sin(a + 1.5707963267948966);
}

#if EIR_X64_SSE41_RT
///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

__attribute__((target("sse4.1"))) double eir2_jit_call_sin_f64_sse41(double a) {
    jit_check_cancel();
    return rt_inline_sin_sse41(a);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

__attribute__((target("sse4.1"))) double eir2_jit_call_cos_f64_sse41(double a) {
    jit_check_cancel();
    return rt_inline_sin_sse41(a + 1.5707963267948966);
}
#endif

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static double rt_math_f64_rounding(int callee, double a) {
    switch (callee) {
        case EIR2_MATH_FABS:
            return rt_fabs_f64(a);
        case EIR2_MATH_FLOOR:
            return floor(a);
        case EIR2_MATH_CEIL:
            return ceil(a);
        case EIR2_MATH_TRUNC:
            return trunc(a);
        case EIR2_MATH_ROUND:
            return eir_round_llvm_x86_f64(a);
        case EIR2_MATH_NEARBYINT:
            return nearbyint(a);
        case EIR2_MATH_RINT:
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
    const Eir2JitTlsRt* rt = eir2_jit_rt_tls();
    if (rt->mod && (rt->mod->flags & EIR2_FLAG_FTZ)) {
        a = rt_flush_subnormal_f64(a);
        b = rt_flush_subnormal_f64(b);
        return rt_flush_subnormal_f64(fmod(a, b));
    }
    return fmod(a, b);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static double rt_math_f64_transcend(int callee, double a, double b) {
    switch (callee) {
        case EIR2_MATH_SIN:
            return rt_inline_sin(a);
        case EIR2_MATH_COS:
            return rt_inline_sin(a + 1.5707963267948966);
        case EIR2_MATH_EXP2:
            return eir_inline_exp2(a);
        case EIR2_MATH_LOG2:
            return eir_inline_log2(a);
        case EIR2_MATH_POW:
            return pow(a, b);
        case EIR2_MATH_FMOD:
            return rt_math_f64_fmod(a, b);
        case EIR2_MATH_ATAN2:
            return atan2(a, b);
        default:
            return 0.0;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

double eir2_jit_math_f64(int callee, double a, double b) {
    jit_check_cancel();
    if (callee >= EIR2_MATH_FLOOR && callee <= EIR2_MATH_SQRT) {
        return rt_math_f64_rounding(callee, a);
    }
    return rt_math_f64_transcend(callee, a, b);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

float eir2_jit_math_f32(int callee, float a, float b) {
    jit_check_cancel();
    switch (callee) {
        case EIR2_MATH_FABS:
            return rt_fabs_f32(a);
        case EIR2_MATH_FLOOR:
            return floorf(a);
        case EIR2_MATH_CEIL:
            return ceilf(a);
        case EIR2_MATH_TRUNC:
            return truncf(a);
        case EIR2_MATH_ROUND:
            return eir_round_llvm_x86_f32(a);
        case EIR2_MATH_NEARBYINT:
            return nearbyintf(a);
        case EIR2_MATH_RINT:
            return rintf(a);
        case EIR2_MATH_SQRT:
            return sqrtf(a);
        default:
            return (float)eir2_jit_math_f64(callee, (double)a, (double)b);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

double eir2_jit_fma_f64(double a, double b, double c) {
    return fma(a, b, c);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

float eir2_jit_fma_f32(float a, float b, float c) {
    return fmaf(a, b, c);
}

/* ---- Extensible CALL_RUNTIME intrinsic callouts -------------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static inline int rt_mem_ok(uint64_t mem_size, uint64_t addr, uint64_t n) {
    return addr + n <= mem_size && addr + n >= addr;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int32_t eir2_jit_rt_host_commit(int32_t frames) {
    int32_t cancelled = 0;
    if (s_tls_rt.in_parallel_worker) {
        eir2_jit_rt_abort("host_commit is not permitted inside host_parallel_for");
    }
    if (frames < 0 || (uint32_t)frames > EIR2_MAX_HOST_COMMIT_FRAMES) {
        eir2_jit_rt_abort("host_commit frame count out of bounds");
    }
    if (s_tls_rt.host_commit_cb) {
        if (s_tls_rt.host_commit_cb(s_tls_rt.runtime_ud, frames, &cancelled) != 0) {
            eir2_jit_rt_abort("host_commit runtime callback failed");
        }
        return cancelled;
    }
    if (s_tls_rt.cancel_flag && __atomic_load_n(s_tls_rt.cancel_flag, __ATOMIC_RELAXED) != 0) {
        return 1;
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int32_t eir2_jit_rt_gsm_decode(uint32_t dst_va, uint32_t src_va, int32_t src_bytes, int32_t dst_samples) {
    int32_t decoded = 0;
    if (src_bytes < 0 || dst_samples < 0) {
        eir2_jit_rt_abort("gsm_decode negative length argument");
    }
    if (!rt_mem_ok(s_tls_rt.mem_size, src_va, (uint64_t)(uint32_t)src_bytes)
        || !rt_mem_ok(s_tls_rt.mem_size, dst_va, (uint64_t)(uint32_t)dst_samples * 2u)) {
        eir2_jit_rt_abort("gsm_decode guest span out of bounds");
    }
    if (s_tls_rt.gsm_decode_cb) {
        if (s_tls_rt.gsm_decode_cb(s_tls_rt.runtime_ud, s_tls_rt.mem, s_tls_rt.mem_size, dst_va, src_va, src_bytes,
                                   dst_samples, &decoded)
            != 0) {
            eir2_jit_rt_abort("gsm_decode runtime callback failed");
        }
        return decoded;
    }
    EmberGsmGuestReq req = { s_tls_rt.mem, s_tls_rt.mem_size, dst_va, src_va, src_bytes, dst_samples };
    if (ember_gsm_decode_guest(&req, &decoded) != 0) {
        eir2_jit_rt_abort("gsm_decode invalid or truncated MS-GSM 6.10 input");
    }
    return decoded;
}

/* ---- High-level execution wrapper ---------------------------------------- */

Eir2JitFpCtrlSave eir2_jit_rt_save_fp_ctrl(uint8_t flags) {
    Eir2JitFpCtrlSave st = { (flags & (EIR2_FLAG_FTZ | EIR2_FLAG_RZ)) != 0, 0 };
    if (!st.active) {
        return st;
    }
#if EIR2_RT_HOST_X64
    uint32_t mxcsr = 0;
    __asm__ __volatile__("stmxcsr %0" : "=m"(mxcsr) : : "memory");
    st.saved = mxcsr;
#elif EIR2_RT_HOST_A64
    uint64_t fpcr = 0;
    __asm__ __volatile__("mrs %0, fpcr" : "=r"(fpcr) : : "memory");
    st.saved = fpcr;
#endif
    return st;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir2_jit_rt_restore_fp_ctrl(Eir2JitFpCtrlSave st) {
    if (!st.active) {
        return;
    }
#if EIR2_RT_HOST_X64
    uint32_t mxcsr = (uint32_t)st.saved;
    __asm__ __volatile__("ldmxcsr %0" : : "m"(mxcsr) : "memory");
#elif EIR2_RT_HOST_A64
    uint64_t fpcr = st.saved;
    __asm__ __volatile__("msr fpcr, %0" : : "r"(fpcr) : "memory");
#endif
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void rt_install_exec_tls(const Eir2JitModule* mod, const Eir2ExecCtx* ctx, jmp_buf* env, char* err,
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

int eir2_jit_exec(const Eir2JitModule* mod, Eir2ExecCtx* ctx, char* err, size_t errlen) {
    if (!mod || !mod->entry || !ctx) {
        return rt_fail_msg(err, errlen, "NULL JIT module or execution context");
    }
    if (!ctx->mem && ctx->mem_size > 0) {
        return rt_fail_msg(err, errlen, "NULL flat memory with non-zero mem_size");
    }

    uint64_t prev_alloca[2] = { s_tls_alloca[0], s_tls_alloca[1] };
    Eir2JitTlsRt prev_rt = s_tls_rt;
    jmp_buf env;
    Eir2JitFpCtrlSave fp_init = eir2_jit_rt_save_fp_ctrl(mod->flags);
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
        Eir2JitFpCtrlSave fp_restore = { fp_active, fp_saved };
        eir2_jit_rt_restore_fp_ctrl(fp_restore);
    }

    eir2_jit_parallel_pool_destroy(s_tls_rt.parallel_pool);
    if (armed) {
        atomic_fetch_sub_explicit(&s_cancel_armed, 1u, memory_order_relaxed);
    }
    ctx->alloca_sp = (uint32_t)s_tls_alloca[0];
    s_tls_alloca[0] = prev_alloca[0];
    s_tls_alloca[1] = prev_alloca[1];
    s_tls_rt = prev_rt;
    return rc;
}

/* ---- Guard-reserved flat memory (delegates to shared ember_eir2_mem.c) --- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir2_jit_mem_reserve(Eir2Mem* mem, uint64_t usable, char* err, size_t errlen) {
    return eir2_mem_reserve(mem, usable, err, errlen);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir2_jit_mem_free(Eir2Mem* mem) {
    eir2_mem_free(mem);
}

/* ---- Timing -------------------------------------------------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

double eir2_jit_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

/* ---- Open-addressed constant pool intern table --------------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static size_t pool_hash_v128(Eir2JitV128 v) {
    uint64_t h = v.lo ^ (v.hi * UINT64_C(0x9e3779b97f4a7c15));
    h ^= h >> 30;
    h *= UINT64_C(0xbf58476d1ce4e5b9);
    h ^= h >> 27;
    h *= UINT64_C(0x94d049bb133111eb);
    return (size_t)(h ^ (h >> 31));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int pool_rehash(Eir2JitPool* p, size_t new_cap) {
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

static int pool_grow_entries(Eir2JitPool* p) {
    if (p->count < p->cap) {
        return 0;
    }
    size_t nc = p->cap ? p->cap * 2u : 64u;
    Eir2JitV128* ne = (Eir2JitV128*)realloc(p->entries, nc * sizeof(Eir2JitV128));
    if (!ne) {
        return -1;
    }
    p->entries = ne;
    p->cap = nc;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int pool_find_slot(const Eir2JitPool* p, Eir2JitV128 v, uint32_t* out_idx, size_t* out_pos) {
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

int eir2_jit_pool_intern(Eir2JitPool* p, Eir2JitV128 v, uint32_t* out_idx) {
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

void eir2_jit_pool_free(Eir2JitPool* p) {
    free(p->entries);
    free(p->ht);
    memset(p, 0, sizeof(*p));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir2_jit_ensure_blk_tables(uint32_t (**bstart)[3], size_t** blk_code, uint32_t* capblk, uint32_t nblk) {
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
