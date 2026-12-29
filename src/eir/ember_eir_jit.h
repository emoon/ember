#pragma once

// ember_eir_jit.h — public JIT API for Ember IR v2 (EIR_VERSION = 6),
// shared across per-ISA macro-assembler backends (x86-64 in
// ember_eir_jit_x64.c; AArch64 in ember_eir_jit_a64.c).
//
// Single-pass, dependency-free pure C compilation from a validated EirModule
// directly to native W^X RX machine code with zero runtime register allocation.
// Every payload reaches the compiler only after eir_module_parse() has passed
// the authoritative C load-time validator, including the CFG must-def-before-use
// fixpoint, so callees emit zero prologue register zeroing and size their stack frames
// tightly to actual frame-backed slots, call-save high-water mark, and scratch
// needs.

#include "ember_eir_interp.h" // EirModule, EirMem, EirExecCtx, callback typedefs

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- Backend availability ------------------------------------------------

// Native JIT backends target System V AMD64 and AAPCS64 (Unix ABI).
// Windows and unsupported architectures use the portable C interpreter.
#ifndef EMBER_JIT_ENABLE
#define EMBER_JIT_ENABLE 1
#endif

#if EMBER_JIT_ENABLE && !defined(_WIN32) && defined(__x86_64__)
#define EMBER_HAVE_EIR_JIT 1
#define EMBER_EIR_JIT_ARCH "x64"
#elif EMBER_JIT_ENABLE && !defined(_WIN32) && defined(__aarch64__)
#define EMBER_HAVE_EIR_JIT 1
#define EMBER_EIR_JIT_ARCH "a64"
#else
#define EMBER_EIR_JIT_ARCH "none"
#endif

// ---- Compiled EIR module ----------------------------------------------

typedef struct {
    uint8_t* code;         // mmap'd RX buffer
    size_t code_size;      // total bytes emitted (code + icall tables + const pool)
    size_t code_text_size; // bytes of executable instructions before trailing tables/pool
    size_t code_cap;       // page-rounded mmap reservation size
    uint8_t flags;         // copy of EirModule.flags (EIR_FLAG_*)
    void (*entry)(uint8_t* membase);
    void (*parallel_tramp)(uint8_t* membase, const void* fn_addr, uint32_t item_idx, uint32_t ctx_va);
    const void** parallel_targets; // owned array [parallel_target_count]; NULL for non-(i32,i32)->() tables
    uint32_t parallel_target_count;
    uint64_t* profile_cost_counter; // non-NULL iff compiled with eir_jit_compile_module_profiled()
    int* profile_active;            // owned atomic in-use guard for profiled modules (NULL if unprofiled)
    double compile_ms;              // single-pass wall compile time in milliseconds
} EirJitModule;

// Compile every function of validated module `m` to host machine code in a
// single linear pass. Returns 0 on success; -1 with a message in `err` on any
// unlowerable op or emit failure.
int eir_jit_compile_module(const EirModule* m, EirJitModule* out, char* err, size_t errlen);

// Compile `m` with per-basic-block deterministic weighted cost instrumentation
// updating `*cost_counter` on each block entry (uses `cost_table`). Passing
// NULL for `cost_table` or `cost_counter` is identical to
// eir_jit_compile_module().
// Lifetime/threading contract: `*cost_counter` must outlive all executions of
// `out` and is owned exclusively by `out` during `eir_jit_exec()` (concurrent
// executions of the same profiled module are rejected). `eir_jit_exec()` binds
// TLS cost accounting to `out->profile_cost_counter`, executes
// HOST_PARALLEL_FOR inline so increments never race, rejects any non-NULL
// `ctx->cost_counter` that differs from `out->profile_cost_counter`, and
// rejects a non-NULL `ctx->cost_counter` on an unprofiled module.
int eir_jit_compile_module_profiled(const EirModule* m, const EirCostTable* cost_table, uint64_t* cost_counter,
                                    EirJitModule* out, char* err, size_t errlen);

// Unmap a compiled module created by eir_jit_compile_module(). Safe on zeroed
// structs.
void eir_jit_module_free(EirJitModule* mod);

// ---- Guard-reserved flat memory (self-contained, no interp TU required) --

int eir_jit_mem_reserve(EirMem* mem, uint64_t usable, char* err, size_t errlen);
void eir_jit_mem_free(EirMem* mem);

// ---- Thread-local execution state & high-level execution helper ----------

// Seed per-thread alloca arena before invoking mod->entry(membase) directly.
void eir_jit_set_alloca(uint64_t sp, uint64_t limit);

// Execute a compiled EIR module against `ctx` (configuring thread-local
// alloca arena, cancellation flag, and CALL_RUNTIME callbacks, running
// mod->entry(ctx->mem) inside a longjmp guard for cancellation/runtime errors,
// and restoring host thread-local state and MXCSR/FPCR before returning).
// Returns 0 on clean return, -1 on cancellation or runtime-callout failure
// (message in `err`).
int eir_jit_exec(const EirJitModule* mod, EirExecCtx* ctx, char* err, size_t errlen);

#ifdef __cplusplus
}
#endif
