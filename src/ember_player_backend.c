// ember_player_backend.c — EIR execution backend (JIT + C reference
// interpreter) for ember_player_eir.c.

#include "ember_player_backend.h"
#include "ember_platform.h"
#include <ember/ember.h>

#include <stdio.h>
#include <string.h>

static int eir_backend_compile(EirBackendState* b, char* err, size_t err_cap, double* out_ms, size_t* out_bytes) {
#if defined(EMBER_HAVE_EIR_JIT)
    if (eir_jit_compile_module(&b->mod, &b->jit, err, err_cap) != 0)
        return -1;
    *out_ms = b->jit.compile_ms;
    *out_bytes = b->jit.code_size;
    return 0;
#else
    (void)b;
    (void)out_ms;
    (void)out_bytes;
    snprintf(err, err_cap, "no EIR JIT on this architecture");
    return -1;
#endif
}

static void eir_backend_try_compile(EirBackendState* b, int force_interp) {
    if (force_interp) {
        ember_logf(EMBER_LOG_INFO, "ember_player: EMBER_EIR_ENGINE=interp — JIT skipped");
        return;
    }
#if !defined(EMBER_HAVE_EIR_JIT)
    (void)b;
    return;
#else
    double compile_ms = 0.0;
    size_t code_bytes = 0;
    char err[256] = { 0 };
    if (eir_backend_compile(b, err, sizeof(err), &compile_ms, &code_bytes) == 0) {
        b->use_jit = 1;
        ember_logf(EMBER_LOG_INFO, "ember_player: %s EIR JIT ready (%u funcs, %.3f ms compile, %zu bytes code)",
                   EMBER_EIR_JIT_ARCH, b->mod.func_count, compile_ms, code_bytes);
        return;
    }
    ember_logf(EMBER_LOG_WARN, "ember_player: EIR JIT compile failed (%s), falling back to interpreter", err);
#endif
}

int eir_backend_init(EirBackendState* b, const EirBackendInitArgs* args) {
    memset(b, 0, sizeof(*b));

    char err[256] = { 0 };
    if (eir_module_parse(args->eir_data, args->eir_size, &b->mod, err, sizeof(err)) != 0) {
        ember_logf(EMBER_LOG_ERROR, "ember_player: bad EIR: %s", err);
        return -1;
    }
    b->has_mod = 1;

    err[0] = '\0';
    if (eir_mem_reserve(&b->flat_mem, args->mem_size, err, sizeof(err)) != 0) {
        ember_logf(EMBER_LOG_ERROR, "ember_player: cannot reserve %llu bytes of flat memory (%s)",
                   (unsigned long long)args->mem_size, err);
        eir_backend_cleanup(b);
        return -1;
    }
    b->mem = b->flat_mem.base;
    b->mem_usable = b->flat_mem.usable;
    b->has_mem = 1;

    eir_backend_try_compile(b, args->force_interp);

    ember_logf(EMBER_LOG_INFO,
               "ember_player: EIR module ready (%u funcs, entry=#%u, %u bytes payload, engine=%s%s, ring=%u/%u, hc=%d)",
               b->mod.func_count, b->mod.entry_func, args->eir_size, b->use_jit ? EMBER_EIR_JIT_ARCH : "interp",
               b->use_jit ? "-jit" : "", args->master_ring, args->scope_ring, args->uses_host_commit);
    return 0;
}

int eir_backend_exec(EirBackendState* b, const EirBackendExecArgs* args) {
    if (!b || !b->has_mod)
        return -1;

    EirExecCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.mem = args->mem;
    ctx.mem_size = args->mem_size;
    ctx.alloca_limit = args->prog_top;
    ctx.alloca_sp = (uint32_t)args->mem_size;
    // Always wire cancel_flag even when HOST_COMMIT is set: cooperative songs
    // still unwind via host_commit_cb, while a hostile .emr that sets
    // EMBER_EIR_FLAG_HOST_COMMIT without issuing HOST_COMMIT opcodes cannot
    // disable cancellation and hang ember_player_destroy().
    ctx.cancel_flag = args->cancel_flag;
    ctx.runtime_ud = args->runtime_ud;
    ctx.host_commit_cb = args->uses_host_commit ? args->host_commit_cb : NULL;

    char err[256] = { 0 };
    int rc = 0;
    if (b->use_jit) {
#if defined(EMBER_HAVE_EIR_JIT)
        rc = eir_jit_exec(&b->jit, &ctx, err, sizeof(err));
#else
        rc = -1;
#endif
    } else {
        rc = eir_exec(&b->mod, b->mod.entry_func, &ctx, err, sizeof(err));
    }

    if (args->cancel_flag && ember_volatile_int_load_rlx(args->cancel_flag) != 0)
        return EMBER_PLAYER_CANCELLED;
    if (rc != 0) {
        ember_logf(EMBER_LOG_ERROR, "ember_player: EIR entry failed: %s", err);
        return -1;
    }
    return 0;
}

void eir_backend_cleanup(EirBackendState* b) {
    if (!b)
        return;
    if (b->use_jit) {
#if defined(EMBER_HAVE_EIR_JIT)
        eir_jit_module_free(&b->jit);
#endif
        b->use_jit = 0;
    }
    if (b->has_mem) {
        eir_mem_free(&b->flat_mem);
        b->has_mem = 0;
        b->mem = NULL;
        b->mem_usable = 0;
    }
    if (b->has_mod) {
        eir_module_free(&b->mod);
        b->has_mod = 0;
    }
}
