#pragma once

/*
 * ember_eir2_interp.h — dependency-free C reference interpreter for EIR v2
 * (EIR2_VERSION = 6).
 *
 * Deterministic correctness anchor and lockstep oracle for the EIR v2 JIT
 * backends (ADR 0008, issue #133). Executes validated EIR v2 modules over a
 * 4 GiB OS guard-banded flat-memory reservation (ADR 0006 §4) using
 * dynamically sized per-call INT and VEC slot arrays (0..N), atomic PCOPY
 * parallel copies, multi-scalar/vector internal calls and returns, O(1)-stack
 * TAIL_CALL frame reuse, runtime bounds-checked CALL_INDIRECT /
 * TAIL_CALL_INDIRECT, 128-bit SIMD and scalar lane/shuffle primitives,
 * transcendental math callees, extensible CALL_RUNTIME intrinsics, and
 * scoped module-level FTZ/DAZ flushing.
 *
 * Pure C (no LLVM, no Capstone, no libstdc++). Payloads are validated
 * unconditionally through the single authoritative C gate (eir2_module_parse /
 * eir2_validate_payload) before execution.
 */

#include "ember_eir2.h"
#include "ember_eir2_validate.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- 4 GiB OS guard-banded flat-memory reservation (ADR 0006 §3–§4) ------ */

#define EIR2_MEM_RESERVE ((uint64_t)4 << 30) /* 4 GiB u32 VA space */
#define EIR2_MEM_GUARD ((uint64_t)2 << 30)   /* 2 GiB bottom guard & top base */
#define EIR2_MEM_MAX_ACCESS 16u              /* widest access (128-bit v128) */

typedef struct {
    uint8_t* base;     /* virtual address 0 (EIR2_MEM_GUARD bytes into raw map) */
    uint64_t usable;   /* RW bytes from base (page-rounded up from request) */
    uint64_t reserved; /* total mapping size: guard + 4 GiB + (guard + max_access) */
} Eir2Mem;

/* Reserve guard + 4 GiB + top-guard as PROT_NONE and mark the low `usable`
 * bytes RW (lazy anonymous pages via MAP_NORESERVE on POSIX; on Win32 large
 * reservations commit on demand via eir2_mem_commit). Returns 0 on success, -1
 * on failure (message in err). */
int eir2_mem_reserve(Eir2Mem* mem, uint64_t usable, char* err, size_t errlen);

/* Ensure `[offset, offset + size)` inside `mem->base` is backed by RW pages.
 * No-op on POSIX (where `usable` is already lazy RW); commits pages on Win32. */
int eir2_mem_commit(Eir2Mem* mem, uint64_t offset, uint64_t size, char* err, size_t errlen);

/* Release/zero `[offset, offset + size)` inside `mem->base` back to fresh zero
 * pages while leaving both guard bands intact. Returns 0 on success, -1 on error. */
int eir2_mem_reset(Eir2Mem* mem, uint64_t offset, uint64_t size);

/* Unmap a reservation created by eir2_mem_reserve(). Safe on zeroed Eir2Mem. */
void eir2_mem_free(Eir2Mem* mem);

/* ---- Runtime intrinsic callbacks (CALL_RUNTIME) -------------------------- */

/* host_commit(i32 frames) -> (i32 cancelled). Return 0 on success, non-zero
 * to abort execution with an error. */
typedef int (*Eir2HostCommitFn)(void* ud, int32_t frames, int32_t* out_cancelled);

/* gsm_decode(ptr dst_va, ptr src_va, i32 src_bytes, i32 dst_samples) -> (i32 decoded).
 * Interpreter bounds-checks [src_va, src_va + src_bytes) and
 * [dst_va, dst_va + dst_samples * 2) against ctx->mem_size before calling.
 * Return 0 on success, non-zero to abort execution with an error. */
typedef int (*Eir2GsmDecodeFn)(void* ud, uint8_t* mem, uint64_t mem_size, uint32_t dst_va, uint32_t src_va,
                               int32_t src_bytes, int32_t dst_samples, int32_t* out_decoded);

/* ---- Execution context --------------------------------------------------- */

typedef struct {
    uint8_t* mem;                    /* flat linear memory, VA-indexed (e.g. Eir2Mem.base) */
    uint64_t mem_size;               /* usable bytes in flat memory */
    uint32_t alloca_sp;              /* current top of alloca arena (grows down) */
    uint32_t alloca_limit;           /* lowest address the alloca arena may reach */
    uint32_t call_depth;             /* current internal call recursion depth */
    uint32_t max_call_depth;         /* max non-tail recursion depth (0 => default 256) */
    int in_parallel_worker;          /* internal: non-zero inside HOST_PARALLEL_FOR worker */
    uint64_t instr_count;            /* out: instructions executed */
    uint64_t instr_limit;            /* runaway instruction backstop (0 => default 1<<40) */
    const volatile int* cancel_flag; /* optional cooperative cancel flag */

    /* Optional CALL_RUNTIME intrinsic handlers. If host_commit_cb is NULL,
     * HOST_COMMIT returns 1 iff cancel_flag is set and non-zero, else 0. If
     * gsm_decode_cb is NULL, GSM_DECODE runs the built-in pure-C MS-GSM 6.10
     * decoder (ember_gsm_decode_guest). */
    void* runtime_ud;
    Eir2HostCommitFn host_commit_cb;
    Eir2GsmDecodeFn gsm_decode_cb;

    /* Optional per-instruction debug tracing (NULL = disabled). */
    FILE* trace;
    uint64_t trace_from;
    uint64_t trace_cap;
} Eir2ExecCtx;

/* Execute a validated function `fi` (must have signature () -> ()) from block 0
 * until it returns. Honors m->flags & (EIR2_FLAG_FTZ | EIR2_FLAG_RZ) scoped
 * around the call and restores the host FP environment before returning.
 * Returns 0 on clean return, -1 on fault/trap/OOB/cancellation (NUL-terminated
 * message in err). */
int eir2_exec(const Eir2Module* m, uint32_t fi, Eir2ExecCtx* ctx, char* err, size_t errlen);

/* Convenience entry point: validate and parse a decompressed EIR v2 payload
 * through eir2_module_parse() (the single authoritative C validation gate),
 * execute m.entry_func, and free the parsed module. Returns 0 on success, -1
 * on validation or execution failure. */
int eir2_exec_payload(const uint8_t* pay, size_t pay_size, Eir2ExecCtx* ctx, char* err, size_t errlen);

#ifdef __cplusplus
}
#endif
