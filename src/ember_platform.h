#pragma once

/*
 * ember_platform.h — Thin POSIX / Win32 abstraction for threads, mutexes,
 * condition variables, atomics, sleep, and internal logging.
 */

#include "ember_log.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__GNUC__) || defined(__clang__)
#define EMBER_PRINTF_FMT(fmt_idx, arg_idx) __attribute__((format(printf, fmt_idx, arg_idx)))
#else
#define EMBER_PRINTF_FMT(fmt_idx, arg_idx)
#endif

void ember_logf(Ember_LogLevel level, const char* fmt, ...) EMBER_PRINTF_FMT(2, 3);

#if defined(_WIN32)

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <intrin.h>
#include <process.h>
#include <windows.h>

typedef CRITICAL_SECTION EmberMutex;
typedef CONDITION_VARIABLE EmberCond;
typedef HANDLE EmberThread;
typedef unsigned (__stdcall* EmberThreadFn)(void*);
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

static inline uint32_t ember_aligned_u32_load_rlx(const uint32_t* p) {
    return *(const volatile uint32_t*)p;
}

#else /* POSIX (Linux / macOS / BSD) */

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

static inline uint32_t ember_aligned_u32_load_rlx(const uint32_t* p) {
    return __atomic_load_n(p, __ATOMIC_RELAXED);
}

#endif
