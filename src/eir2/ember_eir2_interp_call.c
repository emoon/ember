// ember_eir2_interp_call.c — CALL_MATH, CALL_RUNTIME, CALL_INTERNAL,
// TAIL_CALL, CALL_INDIRECT, and TAIL_CALL_INDIRECT execution for EIR v2.
//
// Compiled with -fno-builtin-fmod -ffp-contract=off alongside the rest of
// the EIR v2 interpreter TUs.
// /

#include "ember_eir2_interp_internal.h"
#include "ember_gsm.h"

#include <string.h>

typedef struct {
    const Eir2Type* ptypes;
    unsigned nparam;
    const Eir2Type* rtypes;
    unsigned nret;
    uint8_t flags;
    int is_tail;
    int is_indirect;
    int is_runtime;
    uint64_t target_id;
    uint64_t table_idx;
} CallExecSpec;

typedef struct {
    unsigned dsts[EIR2_MAX_RETURNS];
    unsigned idx_slot;
    uint64_t arg_i[EIR2_MAX_PARAMS];
    V128 arg_v[EIR2_MAX_PARAMS];
    unsigned n_int_p;
    unsigned n_vec_p;
} CallDecoded;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static V128 eval_call_math_vec_f32(uint8_t callee, unsigned lanes, unsigned nsrc, const V128 args[2], int ftz) {
    V128 res = { 0, 0 };
    for (unsigned l = 0; l < lanes; l++) {
        float a = nsrc > 0 ? v128_lane_f32(args[0], l) : 0.0f;
        float b = nsrc > 1 ? v128_lane_f32(args[1], l) : 0.0f;
        v128_set_lane_f32(&res, l, eir2_interp_math_f32(callee, a, b, ftz));
    }
    return res;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static V128 eval_call_math_vec_f64(uint8_t callee, unsigned lanes, unsigned nsrc, const V128 args[2], int ftz) {
    V128 res = { 0, 0 };
    for (unsigned l = 0; l < lanes; l++) {
        double a = nsrc > 0 ? v128_lane_f64(args[0], l) : 0.0;
        double b = nsrc > 1 ? v128_lane_f64(args[1], l) : 0.0;
        v128_set_lane_f64(&res, l, eir2_interp_math_f64(callee, a, b, ftz));
    }
    return res;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static V128 eval_call_math_vec(uint8_t callee, Eir2Type rty, unsigned nsrc, const V128 args[2], int ftz) {
    unsigned lanes = eir2_vec_lanes(rty);
    if (eir2_type_bits(eir2_vec_elem(rty)) == 32u) {
        return eval_call_math_vec_f32(callee, lanes, nsrc, args, ftz);
    }
    return eval_call_math_vec_f64(callee, lanes, nsrc, args, ftz);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static V128 eval_call_math_scalar(uint8_t callee, Eir2Type rty, unsigned nsrc, const V128 args[2], int ftz) {
    if (rty == EIR2_T_F32) {
        float a = nsrc > 0 ? bits_to_f32((uint32_t)args[0].lo) : 0.0f;
        float b = nsrc > 1 ? bits_to_f32((uint32_t)args[1].lo) : 0.0f;
        return v128_from_f32(eir2_interp_math_f32(callee, a, b, ftz));
    }
    double a = nsrc > 0 ? bits_to_f64(args[0].lo) : 0.0;
    double b = nsrc > 1 ? bits_to_f64(args[1].lo) : 0.0;
    return v128_from_f64(eir2_interp_math_f64(callee, a, b, ftz));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static V128 eval_call_math_val(uint8_t callee, Eir2Type rty, unsigned nsrc, const V128 args[2], int ftz) {
    if (eir2_type_is_vec(rty)) {
        return eval_call_math_vec(callee, rty, nsrc, args, ftz);
    }
    return eval_call_math_scalar(callee, rty, nsrc, args, ftz);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_call_math_args(Eir2StepCtx* s, Eir2Type rty, unsigned nsrc, uint8_t immmask, V128 args[2]) {
    for (unsigned k = 0; k < nsrc; k++) {
        Eir2Val val;
        if (eir2_val_decode_typed_operand(s, rty, (immmask >> k) & 1u, 0, &val, "call_math arg") != 0) {
            return -1;
        }
        if (k < 2u) {
            args[k] = val.v;
        }
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir2_interp_step_call_math(Eir2StepCtx* s) {
    uint8_t callee = cur_u8(&s->co);
    Eir2Type rty = (Eir2Type)(cur_u8(&s->co) & 0x0fu);
    uint8_t nsrcf = cur_u8(&s->co);
    unsigned nsrc = nsrcf & EIR2_VAL_NSRC_MASK;
    uint8_t immmask = (nsrcf & EIR2_VAL_HAS_IMM) ? cur_u8(&s->co) : 0;
    unsigned dst = cur_slot(&s->cr);
    V128 args[2] = { { 0, 0 }, { 0, 0 } };

    if (decode_call_math_args(s, rty, nsrc, immmask, args) != 0) {
        return -1;
    }
    if (step_streams_overrun(s)) {
        return eir2_ifail(s->err, s->errlen, "EIR v2 call_math ran past stream end");
    }
    if (callee >= EIR2_MATH_COUNT) {
        return eir2_ifail(s->err, s->errlen, "EIR v2 unknown math callee");
    }
    if (!s->exec) {
        return 0;
    }
    if (eir2_val_check_slot(s, EIR2_RC_VEC, dst, "call_math dst") != 0) {
        return -1;
    }
    s->F->v[dst] = eval_call_math_val(callee, rty, nsrc, args, s->ftz);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_call_idx_slot(Eir2StepCtx* s, const CallExecSpec* cs, CallDecoded* dec) {
    if (!cs->is_indirect) {
        return 0;
    }
    dec->idx_slot = cur_slot(&s->cr);
    return s->exec ? eir2_val_check_slot(s, EIR2_RC_INT, dec->idx_slot, "indirect call index") : 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_call_dsts(Eir2StepCtx* s, const CallExecSpec* cs, CallDecoded* dec) {
    unsigned dst_cnt = cs->is_tail ? 0u : cs->nret;
    for (unsigned i = 0; i < dst_cnt; i++) {
        dec->dsts[i] = cur_slot(&s->cr);
        if (s->exec && eir2_val_check_slot(s, eir2_type_class(cs->rtypes[i]), dec->dsts[i], "call ret dst") != 0) {
            return -1;
        }
    }
    return decode_call_idx_slot(s, cs, dec);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_call_params(Eir2StepCtx* s, const CallExecSpec* cs, const uint8_t immmask[8], CallDecoded* dec) {
    for (unsigned i = 0; i < cs->nparam; i++) {
        Eir2Type pt = cs->ptypes[i];
        Eir2Val val;
        if (eir2_val_decode_typed_operand(s, pt, mask_bit(immmask, i), 1, &val, "call arg") != 0) {
            return -1;
        }
        if (!s->exec) {
            continue;
        }
        if (eir2_type_class(pt) == EIR2_RC_VEC) {
            dec->arg_v[dec->n_vec_p++] = val.v;
        } else {
            dec->arg_i[dec->n_int_p++] = val.i;
        }
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int is_cancel_flag_set(const Eir2ExecCtx* ctx) {
    if (!ctx->cancel_flag) {
        return 0;
    }
#if defined(_MSC_VER)
    return *ctx->cancel_flag != 0;
#else
    return __atomic_load_n(ctx->cancel_flag, __ATOMIC_RELAXED) != 0;
#endif
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int exec_runtime_host_commit(Eir2StepCtx* s, const CallDecoded* dec, int32_t* out_ret) {
    int32_t frames = (int32_t)(uint32_t)dec->arg_i[0];
    if (s->ctx->in_parallel_worker) {
        return eir2_ifail(s->err, s->errlen, "host_commit is not permitted inside host_parallel_for");
    }
    if (frames < 0 || (uint32_t)frames > EIR2_MAX_HOST_COMMIT_FRAMES) {
        return eir2_ifail(s->err, s->errlen, "host_commit frame count out of bounds");
    }
    if (s->ctx->host_commit_cb) {
        if (s->ctx->host_commit_cb(s->ctx->runtime_ud, frames, out_ret) != 0) {
            return eir2_ifail(s->err, s->errlen, "host_commit runtime callback failed");
        }
        return 0;
    }
    if (is_cancel_flag_set(s->ctx)) {
        *out_ret = 1;
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int resolve_parallel_worker_fi(const Eir2StepCtx* s, uint32_t table_idx, uint32_t* out_fi) {
    Eir2IcallTableEntry te;
    Eir2SigEntry se;
    uint32_t callee_fi;
    if (table_idx >= s->m->icall_table_count) {
        return eir2_ifail(s->err, s->errlen, "host_parallel_for table index out of range");
    }
    memcpy(&te, s->m->icall_tables + (size_t)table_idx * sizeof(te), sizeof(te));
    if (te.entry_count == 0 || te.entries_off >= s->m->icall_entry_count) {
        return eir2_ifail(s->err, s->errlen, "host_parallel_for table entry out of bounds");
    }
    if (te.sig_idx >= s->m->sig_count) {
        return eir2_ifail(s->err, s->errlen, "host_parallel_for table sig_idx out of range");
    }
    load_sig(s->m, te.sig_idx, &se);
    if (!eir2_sig_is_parallel_worker(se.param_count, se.ret_count, s->m->sig_types + se.types_off)) {
        return eir2_ifail(s->err, s->errlen, "host_parallel_for table signature must be (i32, i32) -> ()");
    }
    callee_fi = s->m->icall_entries[te.entries_off];
    if (callee_fi >= s->m->func_count) {
        return eir2_ifail(s->err, s->errlen, "host_parallel_for target function out of range");
    }
    *out_fi = callee_fi;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int run_parallel_items(Eir2StepCtx* s, uint32_t callee_fi, uint32_t count, uint32_t ctx_va) {
    Eir2RunEnv env = { s->fb, s->err, s->errlen };
    s->ctx->in_parallel_worker = 1;
    for (uint32_t idx = 0; idx < count; idx++) {
        uint64_t arg_i[2] = { (uint64_t)idx, (uint64_t)ctx_va };
        Eir2CallArgs cargs = { arg_i, 2u, NULL, 0u };
        if (eir2_interp_run_function(s->m, callee_fi, s->ctx, &cargs, NULL, &env) != 0) {
            s->ctx->in_parallel_worker = 0;
            return -1;
        }
    }
    s->ctx->in_parallel_worker = 0;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int check_parallel_for_preconds(const Eir2StepCtx* s, int32_t count) {
    if (s->ctx->in_parallel_worker) {
        return eir2_ifail(s->err, s->errlen, "nested host_parallel_for is not permitted");
    }
    if ((uint32_t)count > EIR2_MAX_PARALLEL_FOR_COUNT) {
        return eir2_ifail(s->err, s->errlen, "host_parallel_for count out of bounds");
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int exec_runtime_parallel_for(Eir2StepCtx* s, const CallDecoded* dec) {
    uint32_t table_idx = (uint32_t)dec->arg_i[0];
    int32_t count = (int32_t)(uint32_t)dec->arg_i[1];
    uint32_t ctx_va = (uint32_t)dec->arg_i[2];
    uint32_t callee_fi = 0;

    if (check_parallel_for_preconds(s, count) != 0 || resolve_parallel_worker_fi(s, table_idx, &callee_fi) != 0) {
        return -1;
    }
    return run_parallel_items(s, callee_fi, (uint32_t)count, ctx_va);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_gsm_decode_args(const Eir2StepCtx* s, uint32_t dst_va, uint32_t src_va, int32_t src_bytes,
                                    int32_t dst_samples) {
    if (src_bytes < 0 || dst_samples < 0) {
        return eir2_ifail(s->err, s->errlen, "gsm_decode negative length argument");
    }
    if (!mem_ok(s->ctx, src_va, (uint64_t)(uint32_t)src_bytes)
        || !mem_ok(s->ctx, dst_va, (uint64_t)(uint32_t)dst_samples * 2u)) {
        return eir2_ifail(s->err, s->errlen, "gsm_decode guest span out of bounds");
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int exec_runtime_gsm_decode(Eir2StepCtx* s, const CallDecoded* dec, int32_t* out_ret) {
    uint32_t dst_va = (uint32_t)dec->arg_i[0];
    uint32_t src_va = (uint32_t)dec->arg_i[1];
    int32_t src_bytes = (int32_t)(uint32_t)dec->arg_i[2];
    int32_t dst_samples = (int32_t)(uint32_t)dec->arg_i[3];
    if (validate_gsm_decode_args(s, dst_va, src_va, src_bytes, dst_samples) != 0) {
        return -1;
    }
    if (s->ctx->gsm_decode_cb) {
        if (s->ctx->gsm_decode_cb(s->ctx->runtime_ud, s->ctx->mem, s->ctx->mem_size, dst_va, src_va, src_bytes,
                                  dst_samples, out_ret)
            != 0) {
            return eir2_ifail(s->err, s->errlen, "gsm_decode runtime callback failed");
        }
        return 0;
    }
    EmberGsmGuestReq req = { s->ctx->mem, s->ctx->mem_size, dst_va, src_va, src_bytes, dst_samples };
    if (ember_gsm_decode_guest(&req, out_ret) != 0) {
        return eir2_ifail(s->err, s->errlen, "gsm_decode invalid or truncated MS-GSM 6.10 input");
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int dispatch_runtime_intrinsic(Eir2StepCtx* s, const CallExecSpec* cs, const CallDecoded* dec,
                                      int32_t* out_ret) {
    if (cs->target_id == EIR2_INTRIN_HOST_COMMIT) {
        return exec_runtime_host_commit(s, dec, out_ret);
    }
    if (cs->target_id == EIR2_INTRIN_GSM_DECODE) {
        return exec_runtime_gsm_decode(s, dec, out_ret);
    }
    if (cs->target_id == EIR2_INTRIN_HOST_PARALLEL_FOR) {
        return exec_runtime_parallel_for(s, dec);
    }
    return eir2_ifailf(s->err, s->errlen, "unknown runtime intrinsic id %llu", (unsigned long long)cs->target_id);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int exec_runtime_call(Eir2StepCtx* s, const CallExecSpec* cs, const CallDecoded* dec) {
    int32_t ret_val = 0;
    if (dispatch_runtime_intrinsic(s, cs, dec, &ret_val) != 0) {
        return -1;
    }
    if (cs->nret > 0) {
        s->F->i[dec->dsts[0]] = (uint64_t)(uint32_t)ret_val;
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int resolve_indirect_callee(const Eir2StepCtx* s, uint64_t table_idx, unsigned idx_slot, uint32_t* out_fi) {
    Eir2IcallTableEntry te;
    uint64_t idx;
    uint32_t callee_fi;
    if (table_idx >= s->m->icall_table_count) {
        return eir2_ifail(s->err, s->errlen, "indirect call table index out of range");
    }
    memcpy(&te, s->m->icall_tables + (size_t)table_idx * sizeof(te), sizeof(te));
    idx = s->F->i[idx_slot];
    if (idx >= (uint64_t)te.entry_count || (uint64_t)te.entries_off + idx >= (uint64_t)s->m->icall_entry_count) {
        return eir2_ifailf(s->err, s->errlen, "indirect call index %llu out of bounds (table %llu has %u entries)",
                           (unsigned long long)idx, (unsigned long long)table_idx, te.entry_count);
    }
    callee_fi = s->m->icall_entries[te.entries_off + (uint32_t)idx];
    if (callee_fi >= s->m->func_count) {
        return eir2_ifail(s->err, s->errlen, "indirect call target function out of range");
    }
    *out_fi = callee_fi;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int resolve_call_target(const Eir2StepCtx* s, const CallExecSpec* cs, const CallDecoded* dec, uint32_t* out_fi) {
    if (cs->is_indirect) {
        return resolve_indirect_callee(s, cs->table_idx, dec->idx_slot, out_fi);
    }
    if (cs->target_id >= s->m->func_count) {
        return eir2_ifail(s->err, s->errlen, "direct call function index out of range");
    }
    *out_fi = (uint32_t)cs->target_id;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int setup_tail_transfer(Eir2StepCtx* s, uint32_t callee_fi, const CallDecoded* dec) {
    s->tail_out->is_tail = 1;
    s->tail_out->target_fi = callee_fi;
    s->tail_out->n_int_p = dec->n_int_p;
    s->tail_out->n_vec_p = dec->n_vec_p;
    if (dec->n_int_p) {
        memcpy(s->tail_out->arg_i, dec->arg_i, (size_t)dec->n_int_p * sizeof(uint64_t));
    }
    if (dec->n_vec_p) {
        memcpy(s->tail_out->arg_v, dec->arg_v, (size_t)dec->n_vec_p * sizeof(V128));
    }
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void store_call_returns(Eir2Frame* F, const CallExecSpec* cs, const CallDecoded* dec, const RetVals* rets) {
    for (unsigned i = 0; i < cs->nret; i++) {
        if (eir2_type_class(cs->rtypes[i]) == EIR2_RC_VEC) {
            F->v[dec->dsts[i]] = rets->v[i];
        } else {
            F->i[dec->dsts[i]] = zext_to(rets->i[i], cs->rtypes[i]);
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int exec_internal_call(Eir2StepCtx* s, const CallExecSpec* cs, const CallDecoded* dec) {
    uint32_t callee_fi = 0;
    RetVals rets;
    Eir2CallArgs cargs;
    Eir2RunEnv env;

    if (resolve_call_target(s, cs, dec, &callee_fi) != 0) {
        return -1;
    }
    if (cs->is_tail) {
        return setup_tail_transfer(s, callee_fi, dec);
    }
    memset(&rets, 0, sizeof(rets));
    cargs = (Eir2CallArgs) { dec->arg_i, dec->n_int_p, dec->arg_v, dec->n_vec_p };
    env = (Eir2RunEnv) { s->fb, s->err, s->errlen };
    if (eir2_interp_run_function(s->m, callee_fi, s->ctx, &cargs, &rets, &env) != 0) {
        return -1;
    }
    store_call_returns(s->F, cs, dec, &rets);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int step_typed_call(Eir2StepCtx* s, const CallExecSpec* cs) {
    uint8_t immmask[8];
    CallDecoded dec;

    memset(&dec, 0, sizeof(dec));
    read_immmask(&s->co, cs->nparam, (cs->flags & EIR2_CALL_HAS_IMM) != 0, immmask);
    if (decode_call_dsts(s, cs, &dec) != 0 || decode_call_params(s, cs, immmask, &dec) != 0) {
        return -1;
    }
    if (step_streams_overrun(s)) {
        return eir2_ifail(s->err, s->errlen, "EIR v2 call ran past stream end");
    }
    if (!s->exec) {
        return cs->is_tail ? 1 : 0;
    }
    return cs->is_runtime ? exec_runtime_call(s, cs, &dec) : exec_internal_call(s, cs, &dec);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir2_interp_step_call_runtime(Eir2StepCtx* s) {
    uint8_t flags = cur_u8(&s->co);
    uint64_t intrin_id = cur_uleb(&s->ci);
    const Eir2IntrinsicSig* isig = eir2_intrinsic_sig(intrin_id);
    CallExecSpec cs;
    if (!isig) {
        return eir2_ifail(s->err, s->errlen, "EIR v2 unknown runtime intrinsic");
    }
    memset(&cs, 0, sizeof(cs));
    cs.ptypes = isig->param_types;
    cs.nparam = isig->param_count;
    cs.rtypes = isig->ret_types;
    cs.nret = isig->ret_count;
    cs.flags = flags;
    cs.is_runtime = 1;
    cs.target_id = intrin_id;
    return step_typed_call(s, &cs);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_call_sig_id(Eir2StepCtx* s, int is_indirect, CallExecSpec* cs, uint64_t* out_sig_idx) {
    if (is_indirect) {
        cs->table_idx = cur_uleb(&s->ci);
        *out_sig_idx = cur_uleb(&s->ci);
        return 0;
    }
    cs->target_id = cur_uleb(&s->ci);
    if (cs->target_id >= s->m->func_count) {
        return eir2_ifail(s->err, s->errlen, "EIR v2 direct call target out of range");
    }
    Eir2FuncEntry cfe;
    load_func(s->m, (uint32_t)cs->target_id, &cfe);
    *out_sig_idx = cfe.sig_idx;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void unpack_sig_types(const Eir2Module* m, const Eir2SigEntry* cse, Eir2Type* ptypes, Eir2Type* rtypes) {
    for (unsigned i = 0; i < cse->param_count; i++) {
        ptypes[i] = (Eir2Type)m->sig_types[cse->types_off + i];
    }
    for (unsigned i = 0; i < cse->ret_count; i++) {
        rtypes[i] = (Eir2Type)m->sig_types[cse->types_off + cse->param_count + i];
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir2_interp_step_call_sig(Eir2StepCtx* s, int is_tail, int is_indirect) {
    CallExecSpec cs;
    uint64_t sig_idx = 0;
    Eir2SigEntry cse;
    Eir2Type ptypes[EIR2_MAX_PARAMS];
    Eir2Type rtypes[EIR2_MAX_RETURNS];
    int r;

    memset(&cs, 0, sizeof(cs));
    cs.flags = cur_u8(&s->co);
    cs.is_tail = is_tail;
    cs.is_indirect = is_indirect;
    if (decode_call_sig_id(s, is_indirect, &cs, &sig_idx) != 0) {
        return -1;
    }
    if (sig_idx >= s->m->sig_count) {
        return eir2_ifail(s->err, s->errlen, "EIR v2 call sig_idx out of range");
    }
    load_sig(s->m, (uint32_t)sig_idx, &cse);
    unpack_sig_types(s->m, &cse, ptypes, rtypes);
    cs.ptypes = ptypes;
    cs.nparam = cse.param_count;
    cs.rtypes = rtypes;
    cs.nret = cse.ret_count;

    r = step_typed_call(s, &cs);
    if (r == 1 && s->exec && is_tail) {
        *s->out_next = -4;
    }
    return r;
}
