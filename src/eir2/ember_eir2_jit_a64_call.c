// ember_eir2_jit_a64_call.c — typed call/return marshaling, indirect call
// resolution, TAIL_CALL, CALL_RUNTIME, and RET for the EIR v2 AArch64 JIT
// backend.
// /

#include "ember_eir2_jit_a64_internal.h"

/* ---- Indirect-call bounds check + target lookup -------------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_icall_resolve(A64Ctx* c, unsigned idx_slot, uint32_t table_idx) {
    Eir2IcallTableEntry te;
    memcpy(&te, c->m->icall_tables + (size_t)table_idx * sizeof(te), sizeof(te));
    a64_jit_load_int_slot(c, A64_S0G, idx_slot);
    a64_jit_emit_cmp_imm(c, 1, A64_S0G, te.entry_count, A64_S1G);
    a64_jit_emit_trap_unless(c, A64_CC_LO, EIR2_TRAP_ICALL_OOB);
    size_t adrp_at = 0;
    a64_jit_emit_rel32_table_load(c, &adrp_at);
    a64_jit_add_icall_fixup(c, adrp_at, table_idx);
    a64_jit_str_sp(&c->a, A64_LDST_X, A64_S0G, c->icall_tmp_off);
}

/* ---- Typed call & return marshaling helpers ------------------------------ */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_call_val_one(A64Ctx* c, A64LowerCur* lc, Eir2Type ty, int is_imm, A64CallArg* out) {
    *out = (A64CallArg) { 0, 0, 0, 0 };
    if (!is_imm) {
        out->slot = eir2_jit_cur_slot(&lc->cr);
        return;
    }
    out->is_imm = 1;
    if (eir2_type_class(ty) == EIR2_RC_VEC) {
        Eir2JitV128 v = a64_jit_read_imm_vec_or_fp(c, &lc->ci, ty);
        out->ilo = v.lo;
        out->ihi = v.hi;
    } else {
        out->ilo = (uint64_t)eir2_jit_cur_sleb(&lc->ci) & eir2_jit_width_mask(eir2_type_bits(ty));
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_call_vals(A64Ctx* c, A64LowerCur* lc, const Eir2Type* types, unsigned count, const uint8_t* immmask,
                             A64CallArg* out) {
    for (unsigned i = 0; i < count; i++) {
        decode_call_val_one(c, lc, types[i], eir2_jit_mask_bit(immmask, i), &out[i]);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void count_type_classes(const Eir2Type* types, unsigned count, unsigned* out_n_int, unsigned* out_n_vec) {
    unsigned ni = 0, nv = 0;
    for (unsigned i = 0; i < count; i++) {
        if (eir2_type_class(types[i]) == EIR2_RC_VEC) {
            nv++;
        } else {
            ni++;
        }
    }
    *out_n_int = ni;
    *out_n_vec = nv;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_xfer_vec_imm_store(A64Ctx* c, Eir2Type ty, const A64CallArg* val, uint32_t off) {
    int sr = a64_jit_vec_or_fp_const_reg(c, ty, (Eir2JitV128) { val->ilo, val->ihi }, A64_S0X);
    a64_ldst_uimm(&c->a, 0, 1, 2, sr, A64_S1G, off / 16u);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_xfer_vec_store(A64Ctx* c, Eir2Type ty, const A64CallArg* val, unsigned vi) {
    uint32_t off = (uint32_t)offsetof(Eir2JitXfer, v) + (vi - A64_NVEC_REG) * 16u;
    if (val->is_imm) {
        emit_xfer_vec_imm_store(c, ty, val, off);
        return;
    }
    int sx = a64_jit_vec_operand(c, val->slot, A64_S0X);
    if (ty == EIR2_T_V2F32) {
        a64_vmov(&c->a, 0, A64_S0X, sx);
        sx = A64_S0X;
    }
    a64_ldst_uimm(&c->a, 0, 1, 2, sx, A64_S1G, off / 16u);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int xfer_int_val_reg(A64Ctx* c, const A64CallArg* val, unsigned bits) {
    if (val->is_imm) {
        return a64_jit_int_const_reg(c, val->ilo & eir2_jit_width_mask(bits), A64_S0G);
    }
    a64_jit_load_int_slot(c, A64_S0G, val->slot);
    if (bits < 64u) {
        a64_jit_mask_reg(c, A64_S0G, bits);
    }
    return A64_S0G;
}

static void emit_xfer_int_store(A64Ctx* c, Eir2Type ty, const A64CallArg* val, unsigned ii) {
    uint32_t off = (uint32_t)offsetof(Eir2JitXfer, i) + (ii - A64_NINT_REG) * 8u;
    int sr = xfer_int_val_reg(c, val, eir2_type_bits(ty));
    a64_ldst_uimm(&c->a, 3, 0, 0, sr, A64_S1G, off / 8u);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_xfer_overflow_one_store(A64Ctx* c, Eir2Type ty, const A64CallArg* val, int is_vec, unsigned idx) {
    if (is_vec && idx >= A64_NVEC_REG) {
        emit_xfer_vec_store(c, ty, val, idx);
    } else if (!is_vec && idx >= A64_NINT_REG) {
        emit_xfer_int_store(c, ty, val, idx);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_xfer_overflow_stores(A64Ctx* c, const Eir2Type* types, unsigned count, const A64CallArg* vals) {
    a64_jit_ldr_sp(&c->a, A64_LDST_X, A64_S1G, c->xfer_ptr_off);
    unsigned ii = 0, vi = 0;
    for (unsigned i = 0; i < count; i++) {
        int is_vec = (eir2_type_class(types[i]) == EIR2_RC_VEC);
        unsigned idx = is_vec ? vi++ : ii++;
        emit_xfer_overflow_one_store(c, types[i], &vals[i], is_vec, idx);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int marshal_hoist_slot(const A64Ctx* c, Eir2Type ty, int is_vec, const A64CallArg* val) {
    if (!is_vec) {
        return a64_jit_hoist_int_slot(c, val->ilo & eir2_jit_width_mask(eir2_type_bits(ty)));
    }
    if (eir2_type_is_vec(ty)) {
        return a64_jit_hoist_v128_reg(c, (Eir2JitV128) { val->ilo, ty == EIR2_T_V2F32 ? 0 : val->ihi });
    }
    return a64_jit_hoist_fp_reg(c, val->ilo, ty == EIR2_T_F32);
}

static A64PcopyOp make_marshal_op(const A64Ctx* c, Eir2Type ty, int is_vec, unsigned dst_idx, const A64CallArg* val) {
    int is_imm = val->is_imm;
    unsigned src = is_imm ? 0u : (is_vec ? a64_vec_loc(c, val->slot) : a64_int_loc(c, val->slot));
    if (is_imm) {
        int hs = marshal_hoist_slot(c, ty, is_vec, val);
        if (hs >= 0) {
            is_imm = 0;
            src = (unsigned)hs;
        }
    }
    return (A64PcopyOp) { is_vec, ty, dst_idx, is_imm, src, val->ilo, is_vec ? val->ihi : 0 };
}

static int emit_hw_marshal(A64Ctx* c, const Eir2Type* types, unsigned count, const A64CallArg* vals) {
    A64PcopyOp mv[A64_NINT_REG + A64_NVEC_REG];
    unsigned nmv = 0, ii = 0, vi = 0;
    for (unsigned i = 0; i < count; i++) {
        Eir2Type ty = types[i];
        int is_vec = (eir2_type_class(ty) == EIR2_RC_VEC);
        unsigned idx = is_vec ? vi++ : ii++;
        if (idx >= (is_vec ? A64_NVEC_REG : A64_NINT_REG)) {
            continue;
        }
        mv[nmv++] = make_marshal_op(c, ty, is_vec, idx, &vals[i]);
    }
    return a64_jit_emit_pcopy_moves(c, mv, nmv);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void mark_ret_skip(const A64Ctx* c, int is_vec, unsigned dst, uint32_t* skip_i, uint32_t* skip_v) {
    unsigned dloc = is_vec ? a64_vec_loc(c, dst) : a64_int_loc(c, dst);
    if (is_vec && dloc < A64_NVEC_REG) {
        *skip_v |= (1u << dloc);
    } else if (!is_vec && dloc < A64_NINT_REG) {
        *skip_i |= (1u << dloc);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_hw_ret_capture(A64Ctx* c, const Eir2Type* rtypes, unsigned dst_cnt, const unsigned* dsts,
                               uint32_t* skip_i, uint32_t* skip_v) {
    A64PcopyOp mv[EIR2_MAX_RETURNS];
    unsigned nmv = 0, ri = 0, rv = 0;
    *skip_i = 0;
    *skip_v = 0;
    for (unsigned i = 0; i < dst_cnt; i++) {
        int is_vec = (eir2_type_class(rtypes[i]) == EIR2_RC_VEC);
        mark_ret_skip(c, is_vec, dsts[i], skip_i, skip_v);
        unsigned idx = is_vec ? rv++ : ri++;
        unsigned dloc = is_vec ? a64_vec_loc(c, dsts[i]) : a64_int_loc(c, dsts[i]);
        mv[nmv++] = (A64PcopyOp) { is_vec, rtypes[i], dloc, 0, idx, 0, 0 };
    }
    return a64_jit_emit_pcopy_moves(c, mv, nmv);
}

/* ---- Typed calls (INTERNAL / INDIRECT / TAIL / RUNTIME) ------------------ */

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
    uint32_t table_idx;
} CallDesc;

typedef struct {
    uint64_t int_live_mask;
    uint64_t vec_live_mask;
    unsigned dsts[EIR2_MAX_RETURNS];
    unsigned dst_cnt;
    unsigned idx_slot;
    A64CallArg args[EIR2_MAX_PARAMS];
    unsigned n_int_p;
    unsigned n_vec_p;
    unsigned n_int_r;
    unsigned n_vec_r;
} DecodedCall;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void scan_call_live_masks(A64Ctx* c, const CallDesc* desc, const DecodedCall* dc) {
    c->has_any_call = 1;
    uint32_t im = (uint32_t)(dc->int_live_mask & A64_ALL_HW_INT_MASK);
    uint32_t vm = (uint32_t)(dc->vec_live_mask & A64_ALL_HW_VEC_MASK);
    if (desc->is_runtime) {
        im &= A64_AAPCS_CALLER_INT_MASK;
        vm &= ~(A64_AAPCS_CALLEE_VEC_SCALAR_MASK & c->cur_scalar_vec_hw_mask);
    }
    c->fn_csave_int_mask |= im;
    c->fn_csave_vec_mask |= vm;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void scan_call_frame_needs(A64Ctx* c, const CallDesc* desc, const DecodedCall* dc) {
    if (!desc->is_tail) {
        scan_call_live_masks(c, desc, dc);
    }
    if (desc->is_indirect) {
        c->has_icall = 1;
    }
    if (desc->is_runtime) {
        c->need_vtmp = 1;
    }
    if (dc->n_int_p > A64_NINT_REG || dc->n_vec_p > A64_NVEC_REG) {
        c->need_xfer = 1;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void stage_runtime_args(A64Ctx* c, unsigned nparam, const A64CallArg* args) {
    for (unsigned i = 0; i < nparam; i++) {
        if (args[i].is_imm) {
            a64_jit_set_int_const(c, A64_S0G, args[i].ilo);
        } else {
            a64_jit_load_int_slot(c, A64_S0G, args[i].slot);
        }
        a64_jit_str_sp(&c->a, A64_LDST_X, A64_S0G, c->vtmp_off + (int32_t)(i * 8u));
    }
    for (unsigned i = 0; i < nparam && i < 4u; i++) {
        a64_jit_ldr_sp(&c->a, A64_LDST_W, (int)i, c->vtmp_off + (int32_t)(i * 8u));
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void* runtime_intrin_fn(uint64_t target_id) {
    static void* const k_fns[EIR2_INTRIN_COUNT] = {
        [EIR2_INTRIN_HOST_COMMIT] = (void*)eir2_jit_rt_host_commit,
        [EIR2_INTRIN_GSM_DECODE] = (void*)eir2_jit_rt_gsm_decode,
        [EIR2_INTRIN_HOST_PARALLEL_FOR] = (void*)eir2_jit_rt_parallel_for,
    };
    return (target_id < (uint64_t)EIR2_INTRIN_COUNT) ? k_fns[target_id] : NULL;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void finish_runtime_call_return(A64Ctx* c, const DecodedCall* dc) {
    if (dc->dst_cnt == 0) {
        a64_jit_restore_live_mask(c, dc->int_live_mask, dc->vec_live_mask, 0, 0, 1);
        return;
    }
    a64_mov_rr(&c->a, 0, A64_S0G, 0);
    unsigned dloc = a64_int_loc(c, dc->dsts[0]);
    uint32_t skip_i = (dloc < A64_NINT_REG) ? (1u << dloc) : 0u;
    a64_jit_restore_live_mask(c, dc->int_live_mask, dc->vec_live_mask, skip_i, 0, 1);
    a64_jit_store_int_slot(c, dc->dsts[0], A64_S0G);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_runtime_call(A64Ctx* c, const CallDesc* desc, const DecodedCall* dc) {
    void* fn = runtime_intrin_fn(desc->target_id);
    if (!fn) {
        return a64_jit_fail(c, "unknown EIR v2 runtime intrinsic");
    }
    a64_jit_save_live_mask(c, dc->int_live_mask, dc->vec_live_mask, 1);
    stage_runtime_args(c, desc->nparam, dc->args);
    a64_jit_emit_call_abs(c, fn);
    finish_runtime_call_return(c, dc);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_tail_branch(A64Ctx* c, const CallDesc* desc) {
    if (desc->is_indirect) {
        a64_jit_ldr_sp(&c->a, A64_LDST_X, A64_S0G, c->icall_tmp_off);
    }
    if (c->has_any_call) {
        a64_jit_ldr_sp(&c->a, A64_LDST_X, 30, c->lr_off);
    }
    a64_adjust_sp(&c->a, 0, c->frame_bytes, A64_S3G);
    if (desc->is_indirect) {
        a64_br(&c->a, A64_S0G);
    } else {
        a64_jit_add_call_fixup(c, c->a.len, (uint32_t)desc->target_id, 1);
        a64_e32(&c->a, 0);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_normal_call_insn(A64Ctx* c, const CallDesc* desc) {
    if (desc->is_indirect) {
        a64_jit_ldr_sp(&c->a, A64_LDST_X, A64_S0G, c->icall_tmp_off);
        a64_blr(&c->a, A64_S0G);
    } else {
        a64_jit_add_call_fixup(c, c->a.len, (uint32_t)desc->target_id, 0);
        a64_e32(&c->a, 0);
        a64_track_reset(&c->a);
    }
    c->flags.valid = 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint64_t a64_low_mask(unsigned count, unsigned max_regs) {
    unsigned n = count < max_regs ? count : max_regs;
    return n == 0 ? 0u : ((UINT64_C(1) << n) - 1u);
}

static void apply_call_ipra_mask(const A64Ctx* c, const CallDesc* desc, DecodedCall* dc) {
    if (desc->is_tail || desc->is_runtime || !c->ipra.funcs) {
        return;
    }
    uint64_t ci = 0;
    uint64_t cv = 0;
    uint64_t cvs = 0;
    if (desc->is_indirect) {
        eir2_jit_ipra_icall_clobber(c->m, &c->ipra, desc->table_idx, &ci, &cv, &cvs);
    } else if (desc->target_id < c->ipra.func_count) {
        ci = c->ipra.funcs[desc->target_id].int_clobber;
        cv = c->ipra.funcs[desc->target_id].vec_clobber;
        cvs = c->ipra.funcs[desc->target_id].vec_scalar_clobber;
    } else {
        return;
    }
    uint64_t abi_v = a64_low_mask(dc->n_vec_p, A64_NVEC_REG) | a64_low_mask(dc->n_vec_r, A64_NVEC_REG);
    ci |= a64_low_mask(dc->n_int_p, A64_NINT_REG) | a64_low_mask(dc->n_int_r, A64_NINT_REG);
    cv |= abi_v;
    cvs |= abi_v;
    uint64_t sc = c->cur_scalar_vec_hw_mask;
    uint64_t eff_cv = (sc & cvs) | (~sc & cv);
    dc->int_live_mask &= ci;
    dc->vec_live_mask &= eff_cv;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_typed_call(A64Ctx* c, A64LowerCur* lc, const CallDesc* desc, DecodedCall* dc) {
    memset(dc, 0, sizeof(*dc));
    dc->dst_cnt = desc->is_tail ? 0u : desc->nret;
    uint8_t immmask[8];
    eir2_jit_read_immmask(&lc->co, desc->nparam, (desc->flags & EIR2_CALL_HAS_IMM) != 0, immmask);
    if (!desc->is_tail) {
        if (c->call_idx >= c->liveness.count) {
            return a64_jit_fail(c, "EIR v2 call liveness index out of range");
        }
        dc->int_live_mask = c->liveness.calls[c->call_idx].int_mask | c->cur_licm.hoist_int_mask;
        dc->vec_live_mask = c->liveness.calls[c->call_idx].vec_mask | c->cur_licm.hoist_vec_mask;
        c->call_idx++;
    }
    for (unsigned i = 0; i < dc->dst_cnt; i++) {
        dc->dsts[i] = eir2_jit_cur_slot(&lc->cr);
    }
    if (desc->is_indirect) {
        dc->idx_slot = eir2_jit_cur_slot(&lc->cr);
    }
    decode_call_vals(c, lc, desc->ptypes, desc->nparam, immmask, dc->args);
    if (a64_cur_overrun(lc)) {
        return a64_jit_fail(c, "EIR v2 call ran past stream end");
    }
    count_type_classes(desc->ptypes, desc->nparam, &dc->n_int_p, &dc->n_vec_p);
    count_type_classes(desc->rtypes, dc->dst_cnt, &dc->n_int_r, &dc->n_vec_r);
    apply_call_ipra_mask(c, desc, dc);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_call_prep(A64Ctx* c, const CallDesc* desc, const DecodedCall* dc) {
    if (!desc->is_tail) {
        a64_jit_save_live_mask(c, dc->int_live_mask, dc->vec_live_mask, 0);
    }
    if (desc->is_indirect) {
        emit_icall_resolve(c, dc->idx_slot, desc->table_idx);
    }
    if (desc->is_tail && c->has_alloca) {
        a64_jit_emit_alloca_restore(c);
    }
    if (dc->n_int_p > A64_NINT_REG || dc->n_vec_p > A64_NVEC_REG) {
        emit_xfer_overflow_stores(c, desc->ptypes, desc->nparam, dc->args);
    }
    return emit_hw_marshal(c, desc->ptypes, desc->nparam, dc->args);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_typed_call(A64Ctx* c, A64LowerCur* lc, const CallDesc* desc) {
    DecodedCall dc;
    if (decode_typed_call(c, lc, desc, &dc) < 0) {
        return -1;
    }
    if (!lc->emit) {
        scan_call_frame_needs(c, desc, &dc);
        return desc->is_tail ? 1 : 0;
    }
    if (desc->is_runtime) {
        return emit_runtime_call(c, desc, &dc);
    }
    if (emit_call_prep(c, desc, &dc) < 0) {
        return -1;
    }
    if (desc->is_tail) {
        emit_tail_branch(c, desc);
        return 1;
    }
    emit_normal_call_insn(c, desc);
    uint32_t skip_i = 0, skip_v = 0;
    if (emit_hw_ret_capture(c, desc->rtypes, dc.dst_cnt, dc.dsts, &skip_i, &skip_v) < 0) {
        return -1;
    }
    a64_jit_restore_live_mask(c, dc.int_live_mask, dc.vec_live_mask, skip_i, skip_v, 0);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_ret_epilogue_jump(A64Ctx* c, uint32_t blk) {
    if (c->frame_bytes == 0 && !c->has_alloca && !c->has_any_call) {
        a64_ret(&c->a);
    } else if (blk + 1u != c->nblk) {
        a64_jit_emit_branch(c, A64_BR_UNCOND, A64_RET_TARGET);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int a64_jit_lower_ret(A64Ctx* c, A64LowerCur* lc) {
    unsigned nret = c->cur_sig.ret_count;
    Eir2Type rtypes[EIR2_MAX_RETURNS];
    for (unsigned i = 0; i < nret; i++) {
        rtypes[i] = (Eir2Type)c->m->sig_types[c->cur_sig.types_off + c->cur_sig.param_count + i];
    }
    uint8_t immmask[8];
    memset(immmask, 0, sizeof(immmask));
    if (nret > 0) {
        uint8_t flags = eir2_jit_cur_u8(&lc->co);
        eir2_jit_read_immmask(&lc->co, nret, (flags & EIR2_RET_HAS_IMM) != 0, immmask);
    }
    A64CallArg rvals[EIR2_MAX_RETURNS];
    decode_call_vals(c, lc, rtypes, nret, immmask, rvals);
    if (a64_cur_overrun(lc)) {
        return a64_jit_fail(c, "EIR v2 ret ran past stream end");
    }
    lc->is_term = 1;
    if (!lc->emit) {
        return 1;
    }
    if (emit_hw_marshal(c, rtypes, nret, rvals) < 0) {
        return -1;
    }
    emit_ret_epilogue_jump(c, lc->blk);
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int resolve_direct_call_sig(A64Ctx* c, A64LowerCur* lc, uint64_t* target_id, uint64_t* sig_idx) {
    *target_id = eir2_jit_cur_uleb(&lc->ci);
    if (*target_id >= c->m->func_count) {
        return a64_jit_fail(c, "EIR v2 call target function out of range");
    }
    Eir2FuncEntry cfe;
    a64_load_func(c->m, (uint32_t)*target_id, &cfe);
    *sig_idx = cfe.sig_idx;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int resolve_call_sig_idx(A64Ctx* c, A64LowerCur* lc, int is_indirect, uint64_t* target_id, uint64_t* table_idx,
                                uint64_t* sig_idx) {
    if (is_indirect) {
        *table_idx = eir2_jit_cur_uleb(&lc->ci);
        *sig_idx = eir2_jit_cur_uleb(&lc->ci);
        if (*table_idx >= c->m->icall_table_count) {
            return a64_jit_fail(c, "EIR v2 icall table_idx out of range");
        }
    } else if (resolve_direct_call_sig(c, lc, target_id, sig_idx) < 0) {
        return -1;
    }
    if (*sig_idx >= c->m->sig_count) {
        return a64_jit_fail(c, "EIR v2 call sig_idx out of range");
    }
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

static int lower_runtime_call_dispatch(A64Ctx* c, uint8_t flags, A64LowerCur* lc) {
    uint64_t intrin_id = eir2_jit_cur_uleb(&lc->ci);
    const Eir2IntrinsicSig* isig = eir2_intrinsic_sig(intrin_id);
    if (!isig) {
        return a64_jit_fail(c, "unknown EIR v2 runtime intrinsic");
    }
    CallDesc desc
        = { isig->param_types, isig->param_count, isig->ret_types, isig->ret_count, flags, 0, 0, 1, intrin_id, 0 };
    return lower_typed_call(c, lc, &desc);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int a64_jit_lower_call_dispatch(A64Ctx* c, A64LowerCur* lc) {
    Eir2Fmt fmt = lc->fmt;
    uint8_t flags = eir2_jit_cur_u8(&lc->co);
    if (fmt == EIR2_FMT_CALL_RUNTIME) {
        return lower_runtime_call_dispatch(c, flags, lc);
    }
    int is_tail = (fmt == EIR2_FMT_TAIL_CALL || fmt == EIR2_FMT_TAIL_CALL_INDIRECT);
    int is_indirect = (fmt == EIR2_FMT_CALL_INDIRECT || fmt == EIR2_FMT_TAIL_CALL_INDIRECT);
    uint64_t target_id = 0, table_idx = 0, sig_idx = 0;
    if (resolve_call_sig_idx(c, lc, is_indirect, &target_id, &table_idx, &sig_idx) < 0) {
        return -1;
    }
    Eir2SigEntry cse;
    a64_load_sig(c->m, (uint32_t)sig_idx, &cse);
    Eir2Type ptypes[EIR2_MAX_PARAMS], rtypes[EIR2_MAX_RETURNS];
    unpack_sig_types(c->m, &cse, ptypes, rtypes);
    if (is_tail) {
        lc->is_term = 1;
    }
    CallDesc desc = { ptypes,  cse.param_count, rtypes, cse.ret_count, flags,
                      is_tail, is_indirect,     0,      target_id,     (uint32_t)table_idx };
    return lower_typed_call(c, lc, &desc);
}
