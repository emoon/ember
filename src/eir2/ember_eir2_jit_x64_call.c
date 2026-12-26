// ember_eir2_jit_x64_call.c — typed call/return marshaling, indirect call
// resolution, TAIL_CALL, CALL_RUNTIME, and RET for the EIR v2 x86-64 JIT
// backend.
// /

#include "ember_eir2_jit_x64_internal.h"

/* ---- Indirect-call bounds check + target lookup -------------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_icall_resolve(X64Ctx* c, unsigned idx_slot, uint32_t table_idx) {
    Eir2IcallTableEntry te;
    memcpy(&te, c->m->icall_tables + (size_t)table_idx * sizeof(te), sizeof(te));
    x64_jit_load_int_slot(c, X64_S0G, idx_slot);
    /* Unsigned 64-bit bounds check: idx < te.entry_count, else abort trap. */
    x64_alu_ri(&c->a, 1, 7, X64_S0G, te.entry_count);
    x64_jit_emit_trap_unless(c, 2, EIR2_TRAP_ICALL_OOB);
    size_t lea_at, lea_end;
    x64_jit_emit_rel32_table_load(c, &lea_at, &lea_end);
    x64_jit_add_icall_fixup(c, lea_at, lea_end, table_idx);
    x64_gpr_rsp(&c->a, 1, 0x89, X64_S0G, c->icall_tmp_off);
}

/* ---- Typed call & return marshaling helpers ------------------------------ */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_call_val_one(X64Ctx* c, X64LowerCur* lc, Eir2Type ty, int is_imm, X64CallArg* out) {
    *out = (X64CallArg) { 0, 0, 0, 0 };
    if (!is_imm) {
        out->slot = eir2_jit_cur_slot(&lc->cr);
        return;
    }
    out->is_imm = 1;
    if (eir2_type_class(ty) == EIR2_RC_VEC) {
        Eir2JitV128 v = x64_jit_read_imm_vec_or_fp(c, &lc->ci, ty);
        out->ilo = v.lo;
        out->ihi = v.hi;
    } else {
        out->ilo = (uint64_t)eir2_jit_cur_sleb(&lc->ci) & eir2_jit_width_mask(eir2_type_bits(ty));
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_call_vals(X64Ctx* c, X64LowerCur* lc, const Eir2Type* types, unsigned count, const uint8_t* immmask,
                             X64CallArg* out) {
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

static void emit_xfer_vec_imm_store(X64Ctx* c, Eir2Type ty, const X64CallArg* val, int32_t off) {
    if (eir2_type_is_vec(ty)) {
        x64_jit_set_xmm_v128(c, X64_S0X, (Eir2JitV128) { val->ilo, ty == EIR2_T_V2F32 ? 0 : val->ihi });
    } else {
        x64_jit_set_xmm_const(c, X64_S0X, val->ilo, ty == EIR2_T_F32);
    }
    x64_sse_base(&c->a, 0x00, 0, 0x11, X64_S0X, X64_S1G, off);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_xfer_vec_store(X64Ctx* c, Eir2Type ty, const X64CallArg* val, unsigned vi) {
    int32_t off = (int32_t)offsetof(Eir2JitXfer, v) + (int32_t)((vi - X64_NVEC_REG) * 16u);
    if (val->is_imm) {
        emit_xfer_vec_imm_store(c, ty, val, off);
        return;
    }
    int sx = x64_jit_vec_operand(c, val->slot, X64_S0X);
    if (ty == EIR2_T_V2F32) {
        x64_movq_clear_hi(&c->a, X64_S0X, sx);
        sx = X64_S0X;
    }
    x64_sse_base(&c->a, 0x00, 0, 0x11, sx, X64_S1G, off);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_xfer_int_store(X64Ctx* c, Eir2Type ty, const X64CallArg* val, unsigned ii) {
    int32_t off = (int32_t)offsetof(Eir2JitXfer, i) + (int32_t)((ii - X64_NINT_REG) * 8u);
    unsigned bits = eir2_type_bits(ty);
    if (val->is_imm) {
        x64_mov_ri(&c->a, 1, X64_S0G, val->ilo & eir2_jit_width_mask(bits));
    } else {
        x64_jit_load_int_slot(c, X64_S0G, val->slot);
        if (bits < 64u) {
            x64_jit_mask_reg(c, X64_S0G, bits);
        }
    }
    x64_gpr_base(&c->a, 1, 0x89, X64_S0G, X64_S1G, off);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_xfer_overflow_one_store(X64Ctx* c, Eir2Type ty, const X64CallArg* val, int is_vec, unsigned idx) {
    if (is_vec && idx >= X64_NVEC_REG) {
        emit_xfer_vec_store(c, ty, val, idx);
    } else if (!is_vec && idx >= X64_NINT_REG) {
        emit_xfer_int_store(c, ty, val, idx);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_xfer_overflow_stores(X64Ctx* c, const Eir2Type* types, unsigned count, const X64CallArg* vals) {
    x64_gpr_rsp(&c->a, 1, 0x8B, X64_S1G, c->xfer_ptr_off); /* rcx = &tls_xfer */
    unsigned ii = 0, vi = 0;
    for (unsigned i = 0; i < count; i++) {
        int is_vec = (eir2_type_class(types[i]) == EIR2_RC_VEC);
        unsigned idx = is_vec ? vi++ : ii++;
        emit_xfer_overflow_one_store(c, types[i], &vals[i], is_vec, idx);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_xfer_vec_load(X64Ctx* c, unsigned dst, unsigned rv) {
    int32_t off = (int32_t)offsetof(Eir2JitXfer, v) + (int32_t)((rv - X64_NVEC_REG) * 16u);
    int dp = x64_vec_slot_phys(c, dst);
    int tx = (dp >= 0) ? dp : X64_S0X;
    x64_sse_base(&c->a, 0x00, 0, 0x10, tx, X64_S1G, off);
    if (dp < 0) {
        x64_jit_store_vec_slot(c, dst, tx);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_xfer_int_load(X64Ctx* c, unsigned dst, unsigned ri) {
    int32_t off = (int32_t)offsetof(Eir2JitXfer, i) + (int32_t)((ri - X64_NINT_REG) * 8u);
    int dp = x64_int_slot_phys(c, dst);
    int tr = (dp >= 0) ? dp : X64_S0G;
    x64_gpr_base(&c->a, 1, 0x8B, tr, X64_S1G, off);
    if (dp < 0) {
        x64_jit_store_int_slot(c, dst, tr);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_xfer_overflow_one_load(X64Ctx* c, unsigned dst, int is_vec, unsigned idx) {
    if (is_vec && idx >= X64_NVEC_REG) {
        emit_xfer_vec_load(c, dst, idx);
    } else if (!is_vec && idx >= X64_NINT_REG) {
        emit_xfer_int_load(c, dst, idx);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_xfer_overflow_loads(X64Ctx* c, const Eir2Type* rtypes, unsigned dst_cnt, const unsigned* dsts) {
    x64_gpr_rsp(&c->a, 1, 0x8B, X64_S1G, c->xfer_ptr_off);
    unsigned ri = 0, rv = 0;
    for (unsigned i = 0; i < dst_cnt; i++) {
        int is_vec = (eir2_type_class(rtypes[i]) == EIR2_RC_VEC);
        unsigned idx = is_vec ? rv++ : ri++;
        emit_xfer_overflow_one_load(c, dsts[i], is_vec, idx);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_hw_marshal(X64Ctx* c, const Eir2Type* types, unsigned count, const X64CallArg* vals) {
    X64PcopyOp mv[X64_NINT_REG + X64_NVEC_REG];
    unsigned nmv = 0, ii = 0, vi = 0;
    for (unsigned i = 0; i < count; i++) {
        Eir2Type ty = types[i];
        int is_vec = (eir2_type_class(ty) == EIR2_RC_VEC);
        unsigned idx = is_vec ? vi++ : ii++;
        if (idx >= (is_vec ? X64_NVEC_REG : X64_NINT_REG)) {
            continue;
        }
        unsigned sloc = vals[i].is_imm ? 0u : (is_vec ? x64_vec_loc(c, vals[i].slot) : x64_int_loc(c, vals[i].slot));
        mv[nmv++] = (X64PcopyOp) { is_vec, ty, idx, vals[i].is_imm, sloc, vals[i].ilo, is_vec ? vals[i].ihi : 0 };
    }
    return x64_jit_emit_pcopy_moves(c, mv, nmv);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void mark_ret_skip(const X64Ctx* c, int is_vec, unsigned dst, uint16_t* skip_i, uint16_t* skip_v) {
    unsigned dloc = is_vec ? x64_vec_loc(c, dst) : x64_int_loc(c, dst);
    if (is_vec && dloc < X64_NVEC_REG) {
        *skip_v |= (uint16_t)(1u << dloc);
    } else if (!is_vec && dloc < X64_NINT_REG) {
        *skip_i |= (uint16_t)(1u << dloc);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_hw_ret_capture(X64Ctx* c, const Eir2Type* rtypes, unsigned dst_cnt, const unsigned* dsts,
                               uint16_t* skip_i, uint16_t* skip_v) {
    X64PcopyOp mv[EIR2_MAX_RETURNS];
    unsigned nmv = 0, ri = 0, rv = 0;
    *skip_i = 0;
    *skip_v = 0;
    for (unsigned i = 0; i < dst_cnt; i++) {
        int is_vec = (eir2_type_class(rtypes[i]) == EIR2_RC_VEC);
        mark_ret_skip(c, is_vec, dsts[i], skip_i, skip_v);
        unsigned idx = is_vec ? rv++ : ri++;
        if (idx < (is_vec ? X64_NVEC_REG : X64_NINT_REG)) {
            unsigned dloc = is_vec ? x64_vec_loc(c, dsts[i]) : x64_int_loc(c, dsts[i]);
            mv[nmv++] = (X64PcopyOp) { is_vec, rtypes[i], dloc, 0, idx, 0, 0 };
        }
    }
    return x64_jit_emit_pcopy_moves(c, mv, nmv);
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
    X64CallArg args[EIR2_MAX_PARAMS];
    unsigned n_int_p;
    unsigned n_vec_p;
    unsigned n_int_r;
    unsigned n_vec_r;
} DecodedCall;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int call_needs_xfer(const DecodedCall* dc) {
    if (dc->n_int_p > X64_NINT_REG || dc->n_vec_p > X64_NVEC_REG) {
        return 1;
    }
    return dc->n_int_r > X64_NINT_REG || dc->n_vec_r > X64_NVEC_REG;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void scan_call_live_masks(X64Ctx* c, const CallDesc* desc, const DecodedCall* dc) {
    c->has_any_call = 1;
    uint16_t im = (uint16_t)(dc->int_live_mask & 0xFFFu);
    if (desc->is_runtime) {
        im &= X64_SYSV_CALLER_INT_MASK;
    }
    c->fn_csave_int_mask |= im;
    c->fn_csave_vec_mask |= (uint16_t)(dc->vec_live_mask & 0xFFFu);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void scan_call_frame_needs(X64Ctx* c, const CallDesc* desc, const DecodedCall* dc) {
    if (!desc->is_tail) {
        scan_call_live_masks(c, desc, dc);
    }
    if (desc->is_indirect) {
        c->has_icall = 1;
    }
    if (desc->is_runtime) {
        c->need_vtmp = 1;
    }
    if (call_needs_xfer(dc)) {
        c->need_xfer = 1;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void stage_runtime_args(X64Ctx* c, unsigned nparam, const X64CallArg* args) {
    static const int k_sysv_arg[4] = { 7 /*rdi*/, 6 /*rsi*/, 2 /*rdx*/, 1 /*rcx*/ };
    for (unsigned i = 0; i < nparam; i++) {
        if (args[i].is_imm) {
            x64_mov_ri(&c->a, 1, X64_S0G, args[i].ilo);
        } else {
            x64_jit_load_int_slot(c, X64_S0G, args[i].slot);
        }
        x64_gpr_rsp(&c->a, 1, 0x89, X64_S0G, c->vtmp_off + (int32_t)(i * 8u));
    }
    for (unsigned i = 0; i < nparam && i < 4u; i++) {
        x64_gpr_rsp(&c->a, 0, 0x8B, k_sysv_arg[i], c->vtmp_off + (int32_t)(i * 8u));
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void* runtime_intrin_fn(uint64_t target_id) {
    if (target_id == EIR2_INTRIN_HOST_COMMIT) {
        return (void*)eir2_jit_rt_host_commit;
    }
    if (target_id == EIR2_INTRIN_GSM_DECODE) {
        return (void*)eir2_jit_rt_gsm_decode;
    }
    if (target_id == EIR2_INTRIN_HOST_PARALLEL_FOR) {
        return (void*)eir2_jit_rt_parallel_for;
    }
    return NULL;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_runtime_call(X64Ctx* c, const CallDesc* desc, const DecodedCall* dc) {
    void* fn = runtime_intrin_fn(desc->target_id);
    if (!fn) {
        return x64_jit_fail(c, "unknown EIR v2 runtime intrinsic");
    }
    x64_jit_save_live_mask(c, dc->int_live_mask, dc->vec_live_mask, 1);
    stage_runtime_args(c, desc->nparam, dc->args);
    x64_jit_emit_call_abs(c, fn);
    if (dc->dst_cnt > 0) {
        x64_mov_rr(&c->a, 0, X64_S0G, 0);
        unsigned dloc = x64_int_loc(c, dc->dsts[0]);
        uint16_t skip_i = (dloc < X64_NINT_REG) ? (uint16_t)(1u << dloc) : 0;
        x64_jit_restore_live_mask(c, dc->int_live_mask, dc->vec_live_mask, skip_i, 0, 1);
        x64_jit_store_int_slot(c, dc->dsts[0], X64_S0G);
    } else {
        x64_jit_restore_live_mask(c, dc->int_live_mask, dc->vec_live_mask, 0, 0, 1);
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_indirect_jmp_or_call(X64Ctx* c, int is_tail) {
    x64_rex(&c->a, 0, 0, 0, X64_S0G, 0);
    x64_e8(&c->a, 0xFF);
    x64_modrm(&c->a, 3, is_tail ? 4 : 2, X64_S0G);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_direct_call_rel32(X64Ctx* c, int is_tail, uint32_t target_id) {
    x64_e8(&c->a, is_tail ? 0xE9 : 0xE8);
    x64_jit_add_call_fixup(c, c->a.len, target_id);
    x64_e32(&c->a, 0);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_call_or_tail_branch(X64Ctx* c, const CallDesc* desc) {
    if (desc->is_indirect) {
        x64_gpr_rsp(&c->a, 1, 0x8B, X64_S0G, c->icall_tmp_off);
    }
    if (desc->is_tail) {
        x64_adjust_rsp(&c->a, 0, c->frame_bytes);
    }
    if (desc->is_indirect) {
        emit_indirect_jmp_or_call(c, desc->is_tail);
    } else {
        emit_direct_call_rel32(c, desc->is_tail, (uint32_t)desc->target_id);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint64_t x64_low_mask(unsigned count, unsigned max_regs) {
    unsigned n = count < max_regs ? count : max_regs;
    return n == 0 ? 0u : ((UINT64_C(1) << n) - 1u);
}

static void apply_call_ipra_mask(const X64Ctx* c, const CallDesc* desc, DecodedCall* dc) {
    if (desc->is_tail || desc->is_runtime || !c->ipra.funcs) {
        return;
    }
    uint64_t ci = 0;
    uint64_t cv = 0;
    if (desc->is_indirect) {
        eir2_jit_ipra_icall_clobber(c->m, &c->ipra, desc->table_idx, &ci, &cv, NULL);
    } else if (desc->target_id < c->ipra.func_count) {
        ci = c->ipra.funcs[desc->target_id].int_clobber;
        cv = c->ipra.funcs[desc->target_id].vec_clobber;
    } else {
        return;
    }
    ci |= x64_low_mask(dc->n_int_p, X64_NINT_REG) | x64_low_mask(dc->n_int_r, X64_NINT_REG);
    cv |= x64_low_mask(dc->n_vec_p, X64_NVEC_REG) | x64_low_mask(dc->n_vec_r, X64_NVEC_REG);
    dc->int_live_mask &= ci;
    dc->vec_live_mask &= cv;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_typed_call(X64Ctx* c, X64LowerCur* lc, const CallDesc* desc, DecodedCall* dc) {
    memset(dc, 0, sizeof(*dc));
    dc->dst_cnt = desc->is_tail ? 0u : desc->nret;

    uint8_t immmask[8];
    eir2_jit_read_immmask(&lc->co, desc->nparam, (desc->flags & EIR2_CALL_HAS_IMM) != 0, immmask);
    if (!desc->is_tail) {
        if (c->call_idx >= c->liveness.count) {
            return x64_jit_fail(c, "EIR v2 call liveness index out of range");
        }
        dc->int_live_mask = c->liveness.calls[c->call_idx].int_mask;
        dc->vec_live_mask = c->liveness.calls[c->call_idx].vec_mask;
        c->call_idx++;
    }
    for (unsigned i = 0; i < dc->dst_cnt; i++) {
        dc->dsts[i] = eir2_jit_cur_slot(&lc->cr);
    }
    if (desc->is_indirect) {
        dc->idx_slot = eir2_jit_cur_slot(&lc->cr);
    }
    decode_call_vals(c, lc, desc->ptypes, desc->nparam, immmask, dc->args);
    if (x64_cur_overrun(lc)) {
        return x64_jit_fail(c, "EIR v2 call ran past stream end");
    }
    count_type_classes(desc->ptypes, desc->nparam, &dc->n_int_p, &dc->n_vec_p);
    count_type_classes(desc->rtypes, dc->dst_cnt, &dc->n_int_r, &dc->n_vec_r);
    apply_call_ipra_mask(c, desc, dc);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_non_tail_call_returns(X64Ctx* c, const CallDesc* desc, const DecodedCall* dc) {
    uint16_t skip_i = 0, skip_v = 0;
    if (emit_hw_ret_capture(c, desc->rtypes, dc->dst_cnt, dc->dsts, &skip_i, &skip_v) < 0) {
        return -1;
    }
    if (dc->n_int_r > X64_NINT_REG || dc->n_vec_r > X64_NVEC_REG) {
        emit_xfer_overflow_loads(c, desc->rtypes, dc->dst_cnt, dc->dsts);
    }
    x64_jit_restore_live_mask(c, dc->int_live_mask, dc->vec_live_mask, skip_i, skip_v, 0);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_call_args_and_branch(X64Ctx* c, const CallDesc* desc, const DecodedCall* dc) {
    if (!desc->is_tail) {
        x64_jit_save_live_mask(c, dc->int_live_mask, dc->vec_live_mask, 0);
    }
    if (desc->is_indirect) {
        emit_icall_resolve(c, dc->idx_slot, desc->table_idx);
    }
    if (desc->is_tail && c->has_alloca) {
        x64_jit_emit_alloca_restore(c);
    }
    if (dc->n_int_p > X64_NINT_REG || dc->n_vec_p > X64_NVEC_REG) {
        emit_xfer_overflow_stores(c, desc->ptypes, desc->nparam, dc->args);
    }
    if (emit_hw_marshal(c, desc->ptypes, desc->nparam, dc->args) < 0) {
        return -1;
    }
    emit_call_or_tail_branch(c, desc);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_typed_call(X64Ctx* c, X64LowerCur* lc, const CallDesc* desc) {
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
    if (emit_call_args_and_branch(c, desc, &dc) < 0) {
        return -1;
    }
    if (desc->is_tail) {
        return 1;
    }
    return emit_non_tail_call_returns(c, desc, &dc);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_ret_epilogue_jump(X64Ctx* c, uint32_t blk) {
    if (c->frame_bytes == 0 && !c->has_alloca) {
        x64_e8(&c->a, 0xC3); /* inline ret for frameless leaf */
    } else if (blk + 1u != c->nblk) {
        x64_jit_emit_branch(c, 0, X64_RET_TARGET);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_ret_values(X64Ctx* c, const Eir2Type* rtypes, unsigned nret, const X64CallArg* rvals) {
    if (c->cur_n_int_r > X64_NINT_REG || c->cur_n_vec_r > X64_NVEC_REG) {
        emit_xfer_overflow_stores(c, rtypes, nret, rvals);
    }
    return emit_hw_marshal(c, rtypes, nret, rvals);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void mark_ret_int_reads(X64Ctx* c, const Eir2Type* rtypes, unsigned nret, const X64CallArg* rvals) {
    for (unsigned i = 0; i < nret; i++) {
        if (!rvals[i].is_imm && eir2_type_class(rtypes[i]) == EIR2_RC_INT) {
            x64_jit_cmp_read_int(c, rvals[i].slot);
        }
    }
    x64_jit_cmp_discard(c);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int x64_jit_lower_ret(X64Ctx* c, X64LowerCur* lc) {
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
    X64CallArg rvals[EIR2_MAX_RETURNS];
    decode_call_vals(c, lc, rtypes, nret, immmask, rvals);
    if (x64_cur_overrun(lc)) {
        return x64_jit_fail(c, "EIR v2 ret ran past stream end");
    }
    lc->is_term = 1;
    if (!lc->emit) {
        return 1;
    }
    mark_ret_int_reads(c, rtypes, nret, rvals);
    if (emit_ret_values(c, rtypes, nret, rvals) < 0) {
        return -1;
    }
    emit_ret_epilogue_jump(c, lc->blk);
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int resolve_direct_call_sig(X64Ctx* c, X64LowerCur* lc, uint64_t* target_id, uint64_t* sig_idx) {
    *target_id = eir2_jit_cur_uleb(&lc->ci);
    if (*target_id >= c->m->func_count) {
        return x64_jit_fail(c, "EIR v2 call target function out of range");
    }
    Eir2FuncEntry cfe;
    x64_load_func(c->m, (uint32_t)*target_id, &cfe);
    *sig_idx = cfe.sig_idx;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int resolve_call_sig_idx(X64Ctx* c, X64LowerCur* lc, int is_indirect, uint64_t* target_id, uint64_t* table_idx,
                                uint64_t* sig_idx) {
    if (is_indirect) {
        *table_idx = eir2_jit_cur_uleb(&lc->ci);
        *sig_idx = eir2_jit_cur_uleb(&lc->ci);
        if (*table_idx >= c->m->icall_table_count) {
            return x64_jit_fail(c, "EIR v2 icall table_idx out of range");
        }
    } else if (resolve_direct_call_sig(c, lc, target_id, sig_idx) < 0) {
        return -1;
    }
    if (*sig_idx >= c->m->sig_count) {
        return x64_jit_fail(c, "EIR v2 call sig_idx out of range");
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

static int lower_runtime_call_dispatch(X64Ctx* c, uint8_t flags, X64LowerCur* lc) {
    uint64_t intrin_id = eir2_jit_cur_uleb(&lc->ci);
    const Eir2IntrinsicSig* isig = eir2_intrinsic_sig(intrin_id);
    if (!isig) {
        return x64_jit_fail(c, "unknown EIR v2 runtime intrinsic");
    }
    CallDesc desc
        = { isig->param_types, isig->param_count, isig->ret_types, isig->ret_count, flags, 0, 0, 1, intrin_id, 0 };
    return lower_typed_call(c, lc, &desc);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int x64_jit_lower_call_dispatch(X64Ctx* c, X64LowerCur* lc) {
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
    x64_load_sig(c->m, (uint32_t)sig_idx, &cse);
    Eir2Type ptypes[EIR2_MAX_PARAMS], rtypes[EIR2_MAX_RETURNS];
    unpack_sig_types(c->m, &cse, ptypes, rtypes);
    if (is_tail) {
        lc->is_term = 1;
    }
    CallDesc desc = { ptypes,  cse.param_count, rtypes, cse.ret_count, flags,
                      is_tail, is_indirect,     0,      target_id,     (uint32_t)table_idx };
    return lower_typed_call(c, lc, &desc);
}
