/*
 * ember_player_backend.h — Internal EIR v2 execution backend for
 * ember_player_eir.c.
 *
 * Encapsulates module parsing, 4 GiB OS guard-banded flat memory reservation,
 * optional single-pass JIT compilation, entry execution, and teardown so
 * ember_player_eir.c stays focused on pacing, ring readback, seeking, and the
 * public player API.
 */

#ifndef EMBER_PLAYER_BACKEND_H
#define EMBER_PLAYER_BACKEND_H

#include "ember_eir2_interp.h"
#include "ember_eir2_jit.h"

#include <stdint.h>

typedef struct {
    const uint8_t* eir_data;
    uint32_t eir_size;
    uint64_t mem_size;
    int force_interp;
    uint32_t master_ring;
    uint32_t scope_ring;
    int uses_host_commit;
} EirBackendInitArgs;

typedef struct {
    uint8_t* mem;
    uint64_t mem_size;
    uint32_t prog_top;
    const volatile int* cancel_flag;
    int uses_host_commit;
    void* runtime_ud;
    Eir2HostCommitFn host_commit_cb;
} EirBackendExecArgs;

typedef struct {
    int has_mod;
    int has_mem;
    int use_jit;
    uint8_t* mem;
    uint64_t mem_usable;
    Eir2Module mod;
    Eir2JitModule jit;
    Eir2Mem flat_mem;
} EirBackendState;

/* Parse EIR v2 payload, reserve 4 GiB guard-banded flat memory, and optionally
 * compile via the platform JIT (unless `args->force_interp` is non-zero).
 * Returns 0 on success (with `b->mem` and `b->mem_usable` populated), -1 on
 * error (all partial resources cleaned up). */
int eir_backend_init(EirBackendState* b, const EirBackendInitArgs* args);

/* Execute the loaded module's entry function.
 * Returns 0 on completion, EIR_PLAYER_RC_CANCELLED on cooperative/cancel
 * unwind, or -1 on runtime error. */
int eir_backend_exec(EirBackendState* b, const EirBackendExecArgs* args);

/* Release all initialized backend resources (JIT code, flat memory, module).
 * Safe to call on partially initialized or zeroed state. */
void eir_backend_cleanup(EirBackendState* b);

#endif /* EMBER_PLAYER_BACKEND_H */
