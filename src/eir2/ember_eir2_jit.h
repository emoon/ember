#pragma once

/*
 * ember_eir2_jit.h — public JIT API for Ember IR v2 (EIR2_VERSION = 6),
 * shared across per-ISA macro-assembler backends (x86-64 in
 * ember_eir2_jit_x64.c; AArch64 in ember_eir2_jit_a64.c).
 *
 * Single-pass, dependency-free pure C compilation from a validated Eir2Module
 * directly to native W^X RX machine code with zero runtime register allocation
 * (ADR 0008, issue #135). Every payload reaches the compiler only after
 * eir2_module_parse() has passed the authoritative C load-time validator
 * (ADR 0006 + ADR 0008), including the CFG must-def-before-use fixpoint, so
 * callees emit zero prologue register zeroing and size their stack frames
 * tightly to actual frame-backed slots, call-save high-water mark, and scratch
 * needs.
 */

#include "ember_eir2_interp.h" /* Eir2Module, Eir2Mem, Eir2ExecCtx, callback typedefs */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Backend availability ------------------------------------------------ */

/* Native JIT backends target System V AMD64 and AAPCS64 (Unix ABI).
 * Windows and unsupported architectures use the portable C interpreter. */
#if !defined(EMBER_DISABLE_EIR_JIT) && !defined(_WIN32) && defined(__x86_64__)
#define EMBER_HAVE_EIR2_JIT 1
#define EMBER_EIR2_JIT_ARCH "x64"
#elif !defined(EMBER_DISABLE_EIR_JIT) && !defined(_WIN32) && defined(__aarch64__)
#define EMBER_HAVE_EIR2_JIT 1
#define EMBER_EIR2_JIT_ARCH "a64"
#else
#define EMBER_EIR2_JIT_ARCH "none"
#endif

/* ---- Compiled EIR v2 module ---------------------------------------------- */

typedef struct {
    uint8_t* code;         /* mmap'd RX buffer */
    size_t code_size;      /* total bytes emitted (code + icall tables + const pool) */
    size_t code_text_size; /* bytes of executable instructions before trailing tables/pool */
    size_t code_cap;       /* page-rounded mmap reservation size */
    uint8_t flags;         /* copy of Eir2Module.flags (EIR2_FLAG_*) */
    void (*entry)(uint8_t* membase);
    void (*parallel_tramp)(uint8_t* membase, const void* fn_addr, uint32_t item_idx, uint32_t ctx_va);
    const void** parallel_targets; /* owned array [parallel_target_count]; NULL for non-(i32,i32)->() tables */
    uint32_t parallel_target_count;
    double compile_ms; /* single-pass wall compile time in milliseconds */
} Eir2JitModule;

/* Compile every function of validated module `m` to host machine code in a
 * single linear pass. Returns 0 on success; -1 with a message in `err` on any
 * unlowerable op or emit failure. */
int eir2_jit_compile_module(const Eir2Module* m, Eir2JitModule* out, char* err, size_t errlen);

/* Unmap a compiled module created by eir2_jit_compile_module(). Safe on zeroed
 * structs. */
void eir2_jit_module_free(Eir2JitModule* mod);

/* ---- Guard-reserved flat memory (self-contained, no interp TU required) -- */

int eir2_jit_mem_reserve(Eir2Mem* mem, uint64_t usable, char* err, size_t errlen);
void eir2_jit_mem_free(Eir2Mem* mem);

/* ---- Thread-local execution state & high-level execution helper ---------- */

/* Seed per-thread alloca arena before invoking mod->entry(membase) directly. */
void eir2_jit_set_alloca(uint64_t sp, uint64_t limit);

/* Execute a compiled EIR v2 module against `ctx` (configuring thread-local
 * alloca arena, cancellation flag, and CALL_RUNTIME callbacks, running
 * mod->entry(ctx->mem) inside a longjmp guard for cancellation/runtime errors,
 * and restoring host thread-local state and MXCSR/FPCR before returning).
 * Returns 0 on clean return, -1 on cancellation or runtime-callout failure
 * (message in `err`). */
int eir2_jit_exec(const Eir2JitModule* mod, Eir2ExecCtx* ctx, char* err, size_t errlen);

#ifdef __cplusplus
}
#endif
