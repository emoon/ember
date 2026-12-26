// ember_eir2_interp.c — dependency-free C reference interpreter for EIR v2
// (EIR2_VERSION = 6): guard-banded memory reservation, scoped FTZ/DAZ,
// block-start pre-scan, O(1)-stack TAIL_CALL execution loop, and public API.
// /

#include "ember_eir2_interp_internal.h"

#include <fenv.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_AMD64))
#include <xmmintrin.h>
#endif

typedef struct {
    int active;
#if EIR2_HOST_X64
    uint32_t saved_mxcsr;
#elif EIR2_HOST_A64
    uint64_t saved_fpcr;
#else
    int saved_round;
    int restore_round;
#endif
} FtzScope;

typedef struct {
    uint32_t fi;
    Eir2FuncEntry fe;
    Eir2SigEntry se;
    uint32_t ops_end;
    uint32_t regs_end;
    uint32_t imms_end;
    uint32_t (*bstart)[3];
    uint32_t nblk;
    uint32_t blk;
} ActiveFunc;

typedef enum {
    BLOCK_STEP_CONTINUE = 0,
    BLOCK_STEP_NEXT_BLK = 1,
    BLOCK_STEP_RETURN_OK = 2,
    BLOCK_STEP_ERROR = -1
} BlockStepStatus;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir2_ifail(char* err, size_t errlen, const char* msg) {
    if (err && errlen) {
        strncpy(err, msg, errlen - 1);
        err[errlen - 1] = 0;
    }
    return -1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir2_ifailf(char* err, size_t errlen, const char* fmt, ...) {
    if (err && errlen) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(err, errlen, fmt, ap);
        va_end(ap);
    }
    return -1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void ftz_enter(FtzScope* sc, uint8_t flags) {
    const int want_ftz = (flags & EIR2_FLAG_FTZ) != 0;
    const int want_rz = (flags & EIR2_FLAG_RZ) != 0;
    memset(sc, 0, sizeof(*sc));
    if (!want_ftz && !want_rz) {
        return;
    }
    sc->active = 1;
#if EIR2_HOST_X64
#if defined(_MSC_VER)
    sc->saved_mxcsr = _mm_getcsr();
    uint32_t mask = (want_ftz ? 0x8040u : 0u) | (want_rz ? 0x6000u : 0u); /* FTZ|DAZ, RC=RZ */
    _mm_setcsr(sc->saved_mxcsr | mask);
#else
    __asm__ __volatile__("stmxcsr %0" : "=m"(sc->saved_mxcsr) : : "memory");
    uint32_t mask = (want_ftz ? 0x8040u : 0u) | (want_rz ? 0x6000u : 0u); /* FTZ|DAZ, RC=RZ */
    uint32_t ctrl = sc->saved_mxcsr | mask;
    __asm__ __volatile__("ldmxcsr %0" : : "m"(ctrl) : "memory");
#endif
#elif EIR2_HOST_A64 && !defined(_MSC_VER)
    __asm__ __volatile__("mrs %0, fpcr" : "=r"(sc->saved_fpcr) : : "memory");
    uint64_t mask = (want_ftz ? (UINT64_C(1) << 24) : 0u) | (want_rz ? (UINT64_C(3) << 22) : 0u);
    uint64_t ctrl = sc->saved_fpcr | mask;
    __asm__ __volatile__("msr fpcr, %0" : : "r"(ctrl) : "memory");
#else
    if (want_rz) {
        sc->saved_round = fegetround();
        if (sc->saved_round >= 0 && fesetround(FE_TOWARDZERO) == 0) {
            sc->restore_round = 1;
        }
    }
#endif
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void ftz_leave(const FtzScope* sc) {
    if (!sc->active) {
        return;
    }
#if EIR2_HOST_X64
#if defined(_MSC_VER)
    _mm_setcsr(sc->saved_mxcsr);
#else
    __asm__ __volatile__("ldmxcsr %0" : : "m"(sc->saved_mxcsr) : "memory");
#endif
#elif EIR2_HOST_A64 && !defined(_MSC_VER)
    __asm__ __volatile__("msr fpcr, %0" : : "r"(sc->saved_fpcr) : "memory");
#else
    if (sc->restore_round) {
        (void)fesetround(sc->saved_round);
    }
#endif
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int frame_grow_int(Eir2Frame* F, uint16_t int_slots, char* err, size_t errlen) {
    uint64_t* ni;
    if (int_slots <= F->int_cap) {
        return 0;
    }
    ni = (uint64_t*)realloc(F->i, (size_t)int_slots * sizeof(uint64_t));
    if (!ni) {
        return eir2_ifail(err, errlen, "out of memory allocating INT slots");
    }
    F->i = ni;
    F->int_cap = int_slots;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int frame_grow_vec(Eir2Frame* F, uint16_t vec_slots, char* err, size_t errlen) {
    V128* nv;
    if (vec_slots <= F->vec_cap) {
        return 0;
    }
    nv = (V128*)realloc(F->v, (size_t)vec_slots * sizeof(V128));
    if (!nv) {
        return eir2_ifail(err, errlen, "out of memory allocating VEC slots");
    }
    F->v = nv;
    F->vec_cap = vec_slots;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int frame_prepare(Eir2Frame* F, uint16_t int_slots, uint16_t vec_slots, char* err, size_t errlen) {
    if (frame_grow_int(F, int_slots, err, errlen) != 0 || frame_grow_vec(F, vec_slots, err, errlen) != 0) {
        return -1;
    }
    F->int_cnt = int_slots;
    F->vec_cnt = vec_slots;
    for (uint16_t s = 0; s < int_slots; s++) {
        F->i[s] = EIR2_POISON_U64;
    }
    for (uint16_t s = 0; s < vec_slots; s++) {
        F->v[s].lo = EIR2_POISON_U64;
        F->v[s].hi = EIR2_POISON_U64;
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void frame_free(Eir2Frame* F) {
    free(F->i);
    free(F->v);
    memset(F, 0, sizeof(*F));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int record_next_block(const Eir2Module* m, const Eir2FuncEntry* fe, const Eir2StepCtx* scan,
                             uint32_t (*bstart)[3], uint32_t* blk) {
    if (*blk + 1u >= fe->bb_count) {
        return eir2_ifail(scan->err, scan->errlen, "more blocks than declared bb_count");
    }
    (*blk)++;
    bstart[*blk][0] = (uint32_t)(scan->co.p - m->ops);
    bstart[*blk][1] = (uint32_t)(scan->cr.p - m->regs);
    bstart[*blk][2] = (uint32_t)(scan->ci.p - m->imms);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int scan_func_blocks(const Eir2Module* m, const Eir2FuncEntry* fe, Eir2StepCtx* scan, uint32_t (*bstart)[3]) {
    uint32_t blk = 0;
    bstart[0][0] = fe->ops_off;
    bstart[0][1] = fe->regs_off;
    bstart[0][2] = fe->imms_off;

    while (scan->co.p < scan->co.end) {
        int next = 0;
        int t;
        scan->out_next = &next;
        t = eir2_interp_step(scan);
        if (t < 0) {
            return -1;
        }
        if (t == 1 && scan->co.p < scan->co.end && record_next_block(m, fe, scan, bstart, &blk) != 0) {
            return -1;
        }
    }
    if (blk + 1u != fe->bb_count || scan->cr.p != scan->cr.end || scan->ci.p != scan->ci.end) {
        return eir2_ifail(scan->err, scan->errlen, "function body scan mismatch");
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void init_scan_step_ctx(Eir2StepCtx* scan, const Eir2Module* m, const Eir2FuncEntry* fe, const Eir2SigEntry* se,
                               Eir2ExecCtx* ctx, Eir2Frame* dummy) {
    memset(dummy, 0, sizeof(*dummy));
    memset(scan, 0, sizeof(*scan));
    scan->m = m;
    scan->cur_sig = se;
    scan->ctx = ctx;
    scan->F = dummy;
    cur_init(&scan->co, m->ops, fe->ops_off, fe->ops_len);
    cur_init(&scan->cr, m->regs, fe->regs_off, fe->regs_len);
    cur_init(&scan->ci, m->imms, fe->imms_off, fe->imms_len);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int build_blocks(const Eir2Module* m, uint32_t fi, Eir2ExecCtx* ctx, Eir2RunEnv* env) {
    Eir2FuncEntry fe;
    Eir2SigEntry se;
    Eir2Frame dummy;
    Eir2StepCtx scan;
    uint32_t (*bstart)[3];

    if (env->fb[fi].built) {
        return 0;
    }
    load_func(m, fi, &fe);
    load_sig(m, fe.sig_idx, &se);
    if (fe.bb_count == 0) {
        return eir2_ifail(env->err, env->errlen, "function has zero basic blocks");
    }
    bstart = (uint32_t (*)[3])malloc((size_t)fe.bb_count * sizeof(*bstart));
    if (!bstart) {
        return eir2_ifail(env->err, env->errlen, "out of memory allocating block table");
    }
    init_scan_step_ctx(&scan, m, &fe, &se, ctx, &dummy);
    scan.fb = env->fb;
    scan.err = env->err;
    scan.errlen = env->errlen;

    if (scan_func_blocks(m, &fe, &scan, bstart) != 0) {
        free(bstart);
        return -1;
    }
    env->fb[fi].bstart = bstart;
    env->fb[fi].nblk = fe.bb_count;
    env->fb[fi].built = 1;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void set_active_func_bounds(ActiveFunc* af, uint32_t fi, const FnBlocks2* fbi) {
    af->fi = fi;
    af->ops_end = af->fe.ops_off + af->fe.ops_len;
    af->regs_end = af->fe.regs_off + af->fe.regs_len;
    af->imms_end = af->fe.imms_off + af->fe.imms_len;
    af->bstart = fbi->bstart;
    af->nblk = fbi->nblk;
    af->blk = 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int enter_frame(Eir2StepCtx* step, uint32_t fi, const Eir2CallArgs* args, ActiveFunc* af, Eir2RunEnv* env) {
    load_func(step->m, fi, &af->fe);
    load_sig(step->m, af->fe.sig_idx, &af->se);
    if (frame_prepare(step->F, af->fe.int_slots, af->fe.vec_slots, env->err, env->errlen) != 0) {
        return -1;
    }
    if (args->n_i > step->F->int_cnt || args->n_v > step->F->vec_cnt) {
        return eir2_ifail(env->err, env->errlen, "callee parameter count exceeds declared slot count");
    }
    if (args->n_i) {
        memcpy(step->F->i, args->i, (size_t)args->n_i * sizeof(uint64_t));
    }
    if (args->n_v) {
        memcpy(step->F->v, args->v, (size_t)args->n_v * sizeof(V128));
    }
    if (build_blocks(step->m, fi, step->ctx, env) != 0) {
        return -1;
    }
    set_active_func_bounds(af, fi, &env->fb[fi]);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int should_trace_instr(const Eir2ExecCtx* ctx) {
    if (!ctx->trace) {
        return 0;
    }
    if (ctx->trace_from && ctx->instr_count < ctx->trace_from) {
        return 0;
    }
    return !ctx->trace_cap || ctx->instr_count <= ctx->trace_cap;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int interp_cancel_requested(const Eir2ExecCtx* ctx) {
    if (!ctx->cancel_flag) {
        return 0;
    }
#if defined(_MSC_VER)
    return *ctx->cancel_flag != 0;
#else
    return __atomic_load_n(ctx->cancel_flag, __ATOMIC_RELAXED) != 0;
#endif
}

static int check_exec_limits(Eir2ExecCtx* ctx, uint64_t instr_limit, Eir2RunEnv* env) {
    if (++ctx->instr_count > instr_limit) {
        return eir2_ifail(env->err, env->errlen, "execution exceeded instruction limit");
    }
    if ((ctx->instr_count & 4095u) == 0 && interp_cancel_requested(ctx)) {
        return eir2_ifail(env->err, env->errlen, "cancelled");
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void maybe_trace_instr(const Eir2ExecCtx* ctx, const ActiveFunc* af, const Cur2* co) {
    uint8_t opb;
    if (!should_trace_instr(ctx)) {
        return;
    }
    opb = (co->p < co->end) ? *co->p : 0xffu;
    fprintf(ctx->trace, "#%llu f%u b%u %s\n", (unsigned long long)ctx->instr_count, af->fi, af->blk,
            opb < EIR2_OP_COUNT ? eir2_op_name((Eir2Op)opb) : "?");
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static BlockStepStatus handle_tail_transfer(Eir2StepCtx* step, ActiveFunc* af, uint32_t saved_sp, Eir2RunEnv* env) {
    Eir2CallArgs targs
        = { step->tail_out->arg_i, step->tail_out->n_int_p, step->tail_out->arg_v, step->tail_out->n_vec_p };
    step->ctx->alloca_sp = saved_sp;
    if (enter_frame(step, step->tail_out->target_fi, &targs, af, env) != 0) {
        return BLOCK_STEP_ERROR;
    }
    return BLOCK_STEP_NEXT_BLK;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static BlockStepStatus handle_terminator(Eir2StepCtx* step, ActiveFunc* af, uint32_t saved_sp, int next,
                                         Eir2RunEnv* env) {
    if (next == -1) {
        return BLOCK_STEP_RETURN_OK;
    }
    if (next == -2) {
        eir2_ifailf(env->err, env->errlen, "reached unreachable (func=%u blk=%u)", af->fi, af->blk);
        return BLOCK_STEP_ERROR;
    }
    if (next == -3) {
        eir2_ifailf(env->err, env->errlen, "reached trap (func=%u blk=%u)", af->fi, af->blk);
        return BLOCK_STEP_ERROR;
    }
    if (next == -4 && step->tail_out->is_tail) {
        return handle_tail_transfer(step, af, saved_sp, env);
    }
    if ((uint32_t)next >= af->nblk) {
        eir2_ifail(env->err, env->errlen, "branch target out of range");
        return BLOCK_STEP_ERROR;
    }
    af->blk = (uint32_t)next;
    return BLOCK_STEP_NEXT_BLK;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static BlockStepStatus run_active_block(Eir2StepCtx* step, ActiveFunc* af, uint32_t saved_sp, uint64_t instr_limit,
                                        Eir2RunEnv* env) {
    cur_init(&step->co, step->m->ops, af->bstart[af->blk][0], af->ops_end - af->bstart[af->blk][0]);
    cur_init(&step->cr, step->m->regs, af->bstart[af->blk][1], af->regs_end - af->bstart[af->blk][1]);
    cur_init(&step->ci, step->m->imms, af->bstart[af->blk][2], af->imms_end - af->bstart[af->blk][2]);
    step->cur_sig = &af->se;

    for (;;) {
        TailTransfer tail;
        int next = -1;
        int t;
        if (check_exec_limits(step->ctx, instr_limit, env) != 0) {
            return BLOCK_STEP_ERROR;
        }
        maybe_trace_instr(step->ctx, af, &step->co);
        tail.is_tail = 0;
        step->tail_out = &tail;
        step->out_next = &next;
        t = eir2_interp_step(step);
        if (t < 0) {
            return BLOCK_STEP_ERROR;
        }
        if (t == 1) {
            return handle_terminator(step, af, saved_sp, next, env);
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void init_exec_step_ctx(Eir2StepCtx* step, const Eir2Module* m, Eir2ExecCtx* ctx, Eir2Frame* F,
                               RetVals* out_rets, Eir2RunEnv* env) {
    memset(step, 0, sizeof(*step));
    step->m = m;
    step->exec = 1;
    step->ftz = (m->flags & EIR2_FLAG_FTZ) != 0;
    step->ctx = ctx;
    step->F = F;
    step->out_rets = out_rets;
    step->fb = env->fb;
    step->err = env->err;
    step->errlen = env->errlen;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int run_blocks_until_return(Eir2StepCtx* step, ActiveFunc* af, uint32_t saved_sp, uint64_t instr_limit,
                                   Eir2RunEnv* env) {
    for (;;) {
        BlockStepStatus st = run_active_block(step, af, saved_sp, instr_limit, env);
        if (st == BLOCK_STEP_RETURN_OK) {
            return 0;
        }
        if (st == BLOCK_STEP_ERROR) {
            return -1;
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir2_interp_run_function(const Eir2Module* m, uint32_t fi, Eir2ExecCtx* ctx, const Eir2CallArgs* args,
                             RetVals* out_rets, Eir2RunEnv* env) {
    uint32_t max_depth = ctx->max_call_depth ? ctx->max_call_depth : EIR2_DEFAULT_MAX_DEPTH;
    uint64_t instr_limit = ctx->instr_limit ? ctx->instr_limit : EIR2_DEFAULT_INSTR_LIMIT;
    Eir2Frame F;
    ActiveFunc af;
    Eir2StepCtx step;
    uint32_t saved_sp;
    int rc = -1;

    if (fi >= m->func_count) {
        return eir2_ifail(env->err, env->errlen, "function index out of range");
    }
    if (ctx->call_depth >= max_depth) {
        return eir2_ifail(env->err, env->errlen, "EIR v2 internal call recursion depth exceeded");
    }

    ctx->call_depth++;
    saved_sp = ctx->alloca_sp;
    memset(&F, 0, sizeof(F));
    init_exec_step_ctx(&step, m, ctx, &F, out_rets, env);

    if (enter_frame(&step, fi, args, &af, env) == 0) {
        rc = run_blocks_until_return(&step, &af, saved_sp, instr_limit, env);
    }

    frame_free(&F);
    ctx->alloca_sp = saved_sp;
    ctx->call_depth--;
    return rc;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int check_entry_func_signature(const Eir2Module* m, uint32_t fi, char* err, size_t errlen) {
    Eir2FuncEntry fe;
    Eir2SigEntry se;
    load_func(m, fi, &fe);
    if (fe.sig_idx >= m->sig_count) {
        return eir2_ifail(err, errlen, "entry function sig_idx out of range");
    }
    load_sig(m, fe.sig_idx, &se);
    if (se.param_count != 0 || se.ret_count != 0) {
        return eir2_ifail(err, errlen, "eir2_exec entry function must have signature () -> ()");
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_exec_entry(const Eir2Module* m, uint32_t fi, const Eir2ExecCtx* ctx, char* err, size_t errlen) {
    if (!m || !ctx) {
        return eir2_ifail(err, errlen, "NULL module or execution context");
    }
    if (!ctx->mem && ctx->mem_size > 0) {
        return eir2_ifail(err, errlen, "NULL flat memory with non-zero mem_size");
    }
    if (fi >= m->func_count) {
        return eir2_ifail(err, errlen, "function index out of range");
    }
    return check_entry_func_signature(m, fi, err, errlen);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void free_block_cache(FnBlocks2* fb, uint32_t func_count) {
    for (uint32_t i = 0; i < func_count; i++) {
        free(fb[i].bstart);
    }
    free(fb);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir2_exec(const Eir2Module* m, uint32_t fi, Eir2ExecCtx* ctx, char* err, size_t errlen) {
    FnBlocks2* fb;
    FtzScope ftz_scope;
    Eir2CallArgs no_args = { NULL, 0, NULL, 0 };
    Eir2RunEnv env;
    int rc;

    if (validate_exec_entry(m, fi, ctx, err, errlen) != 0) {
        return -1;
    }
    fb = (FnBlocks2*)calloc(m->func_count, sizeof(FnBlocks2));
    if (!fb) {
        return eir2_ifail(err, errlen, "out of memory allocating block cache");
    }
    env = (Eir2RunEnv) { fb, err, errlen };
    ftz_enter(&ftz_scope, m->flags);
    rc = eir2_interp_run_function(m, fi, ctx, &no_args, NULL, &env);
    ftz_leave(&ftz_scope);
    free_block_cache(fb, m->func_count);
    return rc;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir2_exec_payload(const uint8_t* pay, size_t pay_size, Eir2ExecCtx* ctx, char* err, size_t errlen) {
    Eir2Module m;
    int rc;
    if (eir2_module_parse(pay, pay_size, &m, err, errlen) != 0) {
        return -1;
    }
    rc = eir2_exec(&m, m.entry_func, ctx, err, errlen);
    eir2_module_free(&m);
    return rc;
}
