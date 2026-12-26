#pragma once

// ember_platform.h — Thin POSIX / Win32 abstraction for threads, mutexes,
// condition variables, atomics, sleep, UTF-8 file/env access, and internal
// logging.

#include <ember/ember.h>

#include <limits.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#if defined(__GNUC__) || defined(__clang__)
#define EMBER_PRINTF_FMT(fmt_idx, arg_idx) __attribute__((format(printf, fmt_idx, arg_idx)))
#else
#define EMBER_PRINTF_FMT(fmt_idx, arg_idx)
#endif

void ember_logf(EmLogLevel level, const char* fmt, ...) EMBER_PRINTF_FMT(2, 3);

#if defined(_WIN32)

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <intrin.h>
#include <process.h>
#include <wchar.h>
#include <windows.h>

typedef CRITICAL_SECTION EmberMutex;
typedef CONDITION_VARIABLE EmberCond;
typedef HANDLE EmberThread;
typedef unsigned(__stdcall* EmberThreadFn)(void*);
#define EMBER_THREAD_RET unsigned __stdcall
#define EMBER_THREAD_RETURN() return 0u

static inline void ember_mutex_init(EmberMutex* m) {
    InitializeCriticalSection(m);
}

static inline void ember_mutex_destroy(EmberMutex* m) {
    DeleteCriticalSection(m);
}

static inline void ember_mutex_lock(EmberMutex* m) {
    EnterCriticalSection(m);
}

static inline void ember_mutex_unlock(EmberMutex* m) {
    LeaveCriticalSection(m);
}

static inline void ember_cond_init(EmberCond* c) {
    InitializeConditionVariable(c);
}

static inline void ember_cond_destroy(EmberCond* c) {
    (void)c;
}

static inline void ember_cond_wait(EmberCond* c, EmberMutex* m) {
    SleepConditionVariableCS(c, m, INFINITE);
}

static inline void ember_cond_broadcast(EmberCond* c) {
    WakeAllConditionVariable(c);
}

static inline int ember_thread_create(EmberThread* t, EmberThreadFn fn, void* arg) {
    uintptr_t h = _beginthreadex(NULL, 0, fn, arg, 0, NULL);
    if (h == 0) {
        return -1;
    }
    *t = (HANDLE)h;
    return 0;
}

static inline void ember_thread_join(EmberThread t) {
    WaitForSingleObject(t, INFINITE);
    CloseHandle(t);
}

static inline void ember_sleep_ms(uint32_t ms) {
    Sleep(ms);
}

typedef volatile long EmberAtomicInt;
typedef volatile long EmberAtomicU32;
typedef volatile long EmberAtomicBool;

static inline int ember_atomic_int_load_acq(const EmberAtomicInt* p) {
    return (int)InterlockedCompareExchange((volatile long*)p, 0, 0);
}

static inline void ember_atomic_int_store_rel(EmberAtomicInt* p, int v) {
    InterlockedExchange(p, (long)v);
}

static inline int ember_atomic_int_fetch_add(EmberAtomicInt* p, int delta) {
    return (int)InterlockedExchangeAdd(p, (long)delta);
}

static inline uint32_t ember_atomic_u32_load_acq(const EmberAtomicU32* p) {
    return (uint32_t)InterlockedCompareExchange((volatile long*)p, 0, 0);
}

static inline void ember_atomic_u32_store_rel(EmberAtomicU32* p, uint32_t v) {
    InterlockedExchange(p, (long)v);
}

static inline bool ember_atomic_bool_load_acq(const EmberAtomicBool* p) {
    return InterlockedCompareExchange((volatile long*)p, 0, 0) != 0;
}

static inline void ember_atomic_bool_store_rel(EmberAtomicBool* p, bool v) {
    InterlockedExchange(p, v ? 1L : 0L);
}

static inline int ember_volatile_int_load_acq(const volatile int* p) {
    return (int)InterlockedCompareExchange((volatile long*)p, 0, 0);
}

static inline int ember_volatile_int_load_rlx(const volatile int* p) {
    return *p;
}

static inline void ember_volatile_int_store_rel(volatile int* p, int v) {
    InterlockedExchange((volatile long*)p, (long)v);
}

static inline wchar_t* ember_utf8_to_wide(const char* utf8, wchar_t* stack_buf, size_t stack_cap) {
    int wlen = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8, -1, NULL, 0);
    if (wlen <= 0) {
        return NULL;
    }
    wchar_t* dst = ((size_t)wlen <= stack_cap) ? stack_buf : (wchar_t*)malloc((size_t)wlen * sizeof(wchar_t));
    if (!dst) {
        return NULL;
    }
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8, -1, dst, wlen) <= 0) {
        if (dst != stack_buf) {
            free(dst);
        }
        return NULL;
    }
    return dst;
}

static inline FILE* ember_fopen_rb(const char* path) {
    if (!path || !path[0]) {
        return NULL;
    }
    wchar_t stack_buf[512];
    wchar_t* wpath = ember_utf8_to_wide(path, stack_buf, sizeof(stack_buf) / sizeof(stack_buf[0]));
    if (!wpath) {
        return NULL;
    }
    FILE* f = _wfopen(wpath, L"rb");
    if (wpath != stack_buf) {
        free(wpath);
    }
    return f;
}

// Read an environment variable as UTF-16. Returns 1 if present (including
// empty ""), 0 if absent (ERROR_ENVVAR_NOT_FOUND), or -1 on API/OOM error.
static inline int ember_getenv_wide(const wchar_t* wname, wchar_t* stack_buf, DWORD stack_cap, wchar_t** out_val) {
    SetLastError(ERROR_SUCCESS);
    DWORD n = GetEnvironmentVariableW(wname, stack_buf, stack_cap);
    if (n == 0) {
        DWORD err = GetLastError();
        if (err == ERROR_ENVVAR_NOT_FOUND) {
            return 0;
        }
        if (err != ERROR_SUCCESS) {
            return -1;
        }
        stack_buf[0] = L'\0';
        *out_val = stack_buf;
        return 1;
    }
    if (n < stack_cap) {
        *out_val = stack_buf;
        return 1;
    }
    wchar_t* heap_buf = (wchar_t*)malloc((size_t)n * sizeof(wchar_t));
    if (!heap_buf) {
        return -1;
    }
    DWORD n2 = GetEnvironmentVariableW(wname, heap_buf, n);
    if (n2 == 0 || n2 >= n) {
        free(heap_buf);
        return -1;
    }
    *out_val = heap_buf;
    return 1;
}

#ifdef WC_ERR_INVALID_CHARS
#define EMBER_WC_UTF8_FLAGS WC_ERR_INVALID_CHARS
#else
#define EMBER_WC_UTF8_FLAGS 0u
#endif

// Read an environment variable into `out` as UTF-8.
// Returns 1 if present and fits in `out`, 0 if unset, or -1 if present but
// oversized or unreadable.
static inline int ember_getenv_utf8(const char* name, char* out, size_t cap) {
    if (!name || !name[0]) {
        return 0;
    }
    if (!out || cap == 0) {
        return -1;
    }
    wchar_t wname_buf[64];
    wchar_t* wname = ember_utf8_to_wide(name, wname_buf, sizeof(wname_buf) / sizeof(wname_buf[0]));
    if (!wname) {
        return -1;
    }
    wchar_t wval_buf[512];
    wchar_t* wval = NULL;
    int rc = ember_getenv_wide(wname, wval_buf, (DWORD)(sizeof(wval_buf) / sizeof(wval_buf[0])), &wval);
    if (wname != wname_buf) {
        free(wname);
    }
    if (rc <= 0) {
        return rc;
    }
    int out_cap = cap > (size_t)INT_MAX ? INT_MAX : (int)cap;
    int ulen = WideCharToMultiByte(CP_UTF8, EMBER_WC_UTF8_FLAGS, wval, -1, out, out_cap, NULL, NULL);
    if (wval != wval_buf) {
        free(wval);
    }
    if (ulen <= 0) {
        out[0] = '\0';
        return -1;
    }
    return 1;
}

#else // POSIX (Linux / macOS / BSD)

#include <pthread.h>
#include <stdatomic.h>
#include <time.h>

typedef pthread_mutex_t EmberMutex;
typedef pthread_cond_t EmberCond;
typedef pthread_t EmberThread;
typedef void* (*EmberThreadFn)(void*);
#define EMBER_THREAD_RET void*
#define EMBER_THREAD_RETURN() return NULL

static inline void ember_mutex_init(EmberMutex* m) {
    pthread_mutex_init(m, NULL);
}

static inline void ember_mutex_destroy(EmberMutex* m) {
    pthread_mutex_destroy(m);
}

static inline void ember_mutex_lock(EmberMutex* m) {
    pthread_mutex_lock(m);
}

static inline void ember_mutex_unlock(EmberMutex* m) {
    pthread_mutex_unlock(m);
}

static inline void ember_cond_init(EmberCond* c) {
    pthread_cond_init(c, NULL);
}

static inline void ember_cond_destroy(EmberCond* c) {
    pthread_cond_destroy(c);
}

static inline void ember_cond_wait(EmberCond* c, EmberMutex* m) {
    pthread_cond_wait(c, m);
}

static inline void ember_cond_broadcast(EmberCond* c) {
    pthread_cond_broadcast(c);
}

static inline int ember_thread_create(EmberThread* t, EmberThreadFn fn, void* arg) {
    return pthread_create(t, NULL, fn, arg) == 0 ? 0 : -1;
}

static inline void ember_thread_join(EmberThread t) {
    pthread_join(t, NULL);
}

static inline void ember_sleep_ms(uint32_t ms) {
    struct timespec ts = { (time_t)(ms / 1000u), (long)((ms % 1000u) * 1000000u) };
    nanosleep(&ts, NULL);
}

typedef atomic_int EmberAtomicInt;
typedef atomic_uint EmberAtomicU32;
typedef atomic_bool EmberAtomicBool;

static inline int ember_atomic_int_load_acq(const EmberAtomicInt* p) {
    return atomic_load_explicit((EmberAtomicInt*)p, memory_order_acquire);
}

static inline void ember_atomic_int_store_rel(EmberAtomicInt* p, int v) {
    atomic_store_explicit(p, v, memory_order_release);
}

static inline int ember_atomic_int_fetch_add(EmberAtomicInt* p, int delta) {
    return atomic_fetch_add_explicit(p, delta, memory_order_acq_rel);
}

static inline uint32_t ember_atomic_u32_load_acq(const EmberAtomicU32* p) {
    return atomic_load_explicit((EmberAtomicU32*)p, memory_order_acquire);
}

static inline void ember_atomic_u32_store_rel(EmberAtomicU32* p, uint32_t v) {
    atomic_store_explicit(p, v, memory_order_release);
}

static inline bool ember_atomic_bool_load_acq(const EmberAtomicBool* p) {
    return atomic_load_explicit((EmberAtomicBool*)p, memory_order_acquire);
}

static inline void ember_atomic_bool_store_rel(EmberAtomicBool* p, bool v) {
    atomic_store_explicit(p, v, memory_order_release);
}

static inline int ember_volatile_int_load_acq(const volatile int* p) {
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}

static inline int ember_volatile_int_load_rlx(const volatile int* p) {
    return __atomic_load_n(p, __ATOMIC_RELAXED);
}

static inline void ember_volatile_int_store_rel(volatile int* p, int v) {
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
}

static inline FILE* ember_fopen_rb(const char* path) {
    if (!path || !path[0]) {
        return NULL;
    }
    return fopen(path, "rb");
}

// Read an environment variable into `out` as UTF-8.
// Returns 1 if present and fits in `out`, 0 if unset, or -1 if present but
// oversized or unreadable.
static inline int ember_getenv_utf8(const char* name, char* out, size_t cap) {
    if (!name || !name[0]) {
        return 0;
    }
    if (!out || cap == 0) {
        return -1;
    }
    const char* val = getenv(name);
    if (!val) {
        return 0;
    }
    int n = snprintf(out, cap, "%s", val);
    if (n < 0 || (size_t)n >= cap) {
        out[0] = '\0';
        return -1;
    }
    return 1;
}

#endif
