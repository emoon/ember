// ember_eir2_jit_regalloc_scan.c — EIR v2 instruction scanner and module
// call-graph bottom-up postorder builder for ISA-specific JIT regalloc.

#include "ember_eir2_jit_regalloc_internal.h"

#include <stdlib.h>
#include <string.h>

typedef struct {
    const Eir2Module* m;
    Eir2JitCfgBlock* nodes;
    uint32_t* edges;
    size_t edge_len;
    size_t edge_cap;
    uint32_t cur_fi;
    int failed;
} RaCgBuilder;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static inline int ra_overrun(const RaFuncScan* s) {
    return s->failed || s->co.overrun != EIR2_STREAM_OK || s->cr.overrun != EIR2_STREAM_OK
           || s->ci.overrun != EIR2_STREAM_OK;
}

int eir2_ra_grow_buf(int* failed, void** ptr, size_t len, size_t* cap, size_t elem_sz) {
    if (len < *cap) {
        return 0;
    }
    size_t ncap = *cap ? *cap * 2u : 64u;
    void* g = realloc(*ptr, ncap * elem_sz);
    if (!g) {
        *failed = 1;
        return -1;
    }
    *ptr = g;
    *cap = ncap;
    return 0;
}

void eir2_ra_load_sig(const Eir2Module* m, uint32_t si, Eir2SigEntry* out) {
    memcpy(out, m->sig_table + (size_t)si * sizeof(Eir2SigEntry), sizeof(Eir2SigEntry));
}

void eir2_ra_count_type_list(const uint8_t* types, unsigned count, unsigned* out_i, unsigned* out_v) {
    unsigned ni = 0, nv = 0;
    for (unsigned i = 0; i < count; i++) {
        int is_vec = (eir2_type_class((Eir2Type)types[i]) == EIR2_RC_VEC);
        ni += (unsigned)(!is_vec);
        nv += (unsigned)is_vec;
    }
    *out_i = ni;
    *out_v = nv;
}

/* ---- Per-function instruction scanner helpers ---------------------------- */

static void ra_add_edge(RaFuncScan* s, uint64_t tgt) {
    if (ra_overrun(s) || tgt >= s->fe.bb_count || s->edge_len >= RA_MAX_EDGES) {
        s->failed = 1;
        return;
    }
    if (eir2_ra_grow_buf(&s->failed, (void**)&s->edges, s->edge_len, &s->edge_cap, sizeof(uint32_t)) == 0) {
        s->edges[s->edge_len++] = (uint32_t)tgt;
        s->bbs[s->cur_bb].edge_count++;
    }
}

static void ra_record_slot_common(RaFuncScan* s, int is_vec, unsigned slot, Eir2Type ty) {
    if (is_vec && slot < s->fe.vec_slots && !eir2_type_is_fp_scalar(ty)) {
        s->vec_non_scalar[slot] = 1;
    }
    if (eir2_ra_grow_buf(&s->failed, (void**)&s->uses, s->use_len, &s->use_cap, sizeof(RaSlotUse)) == 0) {
        s->uses[s->use_len++] = (RaSlotUse) { slot, s->cur_bb, (uint8_t)is_vec };
    }
}

static void ra_note_use(RaFuncScan* s, Eir2RegClass cls, unsigned slot, Eir2Type ty) {
    if (cls == EIR2_RC_NONE || s->failed) {
        return;
    }
    int is_vec = (cls == EIR2_RC_VEC);
    ra_record_slot_common(s, is_vec, slot, ty);
    if (slot < EIR2_LIVE_MASK_BITS) {
        uint64_t bit = UINT64_C(1) << slot;
        if (is_vec) {
            s->cur_ins.use_v |= bit;
        } else {
            s->cur_ins.use_i |= bit;
        }
    }
}

static void ra_note_vec_def_bits(RaFuncScan* s, unsigned slot) {
    if (slot < s->fe.vec_slots) {
        s->vec_def[slot] = 1;
    }
    if (slot < EIR2_LIVE_MASK_BITS) {
        s->cur_ins.def_v |= UINT64_C(1) << slot;
    }
}

static void ra_note_int_def_bits(RaFuncScan* s, unsigned slot, Eir2Type ty) {
    if (slot < s->fe.int_slots) {
        s->int_def[slot] = 1;
    }
    if (slot >= EIR2_LIVE_MASK_BITS) {
        return;
    }
    s->cur_ins.def_i |= UINT64_C(1) << slot;
    eir2_jit_note_narrow32_def(ty, slot, &s->cur_n32_set, &s->cur_n32_clr);
    if (ty == EIR2_T_I64) {
        s->narrow32_mask &= ~(UINT64_C(1) << slot);
    }
}

static void ra_note_def(RaFuncScan* s, Eir2RegClass cls, unsigned slot, Eir2Type ty) {
    if (cls == EIR2_RC_NONE || s->failed) {
        return;
    }
    int is_vec = (cls == EIR2_RC_VEC);
    ra_record_slot_common(s, is_vec, slot, ty);
    if (is_vec) {
        ra_note_vec_def_bits(s, slot);
    } else {
        ra_note_int_def_bits(s, slot, ty);
    }
}

static void ra_note_vec_use_non_scalar(RaFuncScan* s, unsigned slot) {
    ra_note_use(s, EIR2_RC_VEC, slot, EIR2_T_V4I32);
}

static void ra_note_vec_def_non_scalar(RaFuncScan* s, unsigned slot) {
    ra_note_def(s, EIR2_RC_VEC, slot, EIR2_T_V4I32);
}

static void ra_add_cg_target(RaFuncScan* s, uint32_t target, int is_icall) {
    if (!s->failed && eir2_ra_grow_buf(&s->failed, (void**)&s->cg_targets, s->cg_len, &s->cg_cap, sizeof(RaCgTarget)) == 0) {
        s->cg_targets[s->cg_len++] = (RaCgTarget) { target, (uint8_t)is_icall };
    }
}

static void ra_note_aff(RaFuncScan* s, int is_vec, unsigned slot, unsigned pref_reg) {
    unsigned limit = is_vec ? s->abi.nvec_reg : s->abi.nint_reg;
    if (s->failed || pref_reg >= limit) {
        return;
    }
    if (eir2_ra_grow_buf(&s->failed, (void**)&s->affs, s->aff_len, &s->aff_cap, sizeof(RaAffinity)) == 0) {
        s->affs[s->aff_len++] = (RaAffinity) { slot, s->cur_bb, (uint8_t)is_vec, (uint8_t)pref_reg };
    }
}

static void ra_add_call(RaFuncScan* s, RaCallSite cs) {
    if (!s->failed && eir2_ra_grow_buf(&s->failed, (void**)&s->calls, s->call_len, &s->call_cap, sizeof(RaCallSite)) == 0) {
        s->calls[s->call_len++] = cs;
    }
}

static void ra_skip_imm(RaFuncScan* s, Eir2Type ty) {
    if (eir2_type_is_vec(ty) || ty == EIR2_T_F32 || ty == EIR2_T_F64) {
        (void)eir2_jit_cur_uleb(&s->ci);
    } else {
        (void)eir2_jit_cur_sleb(&s->ci);
    }
}

static Eir2Type ra_val_src_type(Eir2Op op, Eir2Type rty, Eir2Type aux, unsigned src_idx) {
    if (eir2_op_is_cast(op)) {
        return aux;
    }
    if ((op == EIR2_OP_SELECT && src_idx == 0) || op == EIR2_OP_GEP) {
        return EIR2_T_I64;
    }
    return rty;
}

/* ---- Format scanners ----------------------------------------------------- */

static void scan_fmt_val(RaFuncScan* s, Eir2Op op) {
    uint8_t tb = eir2_jit_cur_u8(&s->co);
    Eir2Type rty = (Eir2Type)(tb & 0x0fu);
    Eir2Type aux = (Eir2Type)(tb >> 4);
    uint8_t nsrcf = eir2_jit_cur_u8(&s->co);
    unsigned nsrc = nsrcf & EIR2_VAL_NSRC_MASK;
    uint8_t immmask = (nsrcf & EIR2_VAL_HAS_IMM) ? eir2_jit_cur_u8(&s->co) : 0;
    ra_note_def(s, eir2_type_class(rty), eir2_jit_cur_slot(&s->cr), rty);
    for (unsigned k = 0; k < nsrc; k++) {
        if ((immmask >> k) & 1u) {
            ra_skip_imm(s, aux);
        } else {
            Eir2Type sty = ra_val_src_type(op, rty, aux, k);
            ra_note_use(s, eir2_val_src_class(op, rty, aux, k), eir2_jit_cur_slot(&s->cr), sty);
        }
    }
}

static void scan_mem_addr(RaFuncScan* s, uint8_t flags) {
    if (flags & EIR2_MEM_HAS_BASE) {
        ra_note_use(s, EIR2_RC_INT, eir2_jit_cur_slot(&s->cr), EIR2_T_I64);
    }
    if (flags & EIR2_MEM_HAS_INDEX) {
        ra_note_use(s, EIR2_RC_INT, eir2_jit_cur_slot(&s->cr), EIR2_T_I64);
    }
    (void)eir2_jit_cur_sleb(&s->ci);
}

static void scan_fmt_load(RaFuncScan* s, Eir2Op op) {
    (void)op;
    Eir2Type rty = (Eir2Type)(eir2_jit_cur_u8(&s->co) & 0x0fu);
    uint8_t flags = eir2_jit_cur_u8(&s->co);
    ra_note_def(s, eir2_type_class(rty), eir2_jit_cur_slot(&s->cr), rty);
    scan_mem_addr(s, flags);
}

static void scan_fmt_store(RaFuncScan* s, Eir2Op op) {
    (void)op;
    Eir2Type vty = (Eir2Type)(eir2_jit_cur_u8(&s->co) & 0x0fu);
    uint8_t flags = eir2_jit_cur_u8(&s->co);
    if (!(flags & EIR2_STORE_VAL_IMM)) {
        ra_note_use(s, eir2_type_class(vty), eir2_jit_cur_slot(&s->cr), vty);
    }
    scan_mem_addr(s, flags);
    if (flags & EIR2_STORE_VAL_IMM) {
        ra_skip_imm(s, vty);
    }
}

static void scan_fmt_memset(RaFuncScan* s, Eir2Op op) {
    (void)op;
    scan_mem_addr(s, eir2_jit_cur_u8(&s->co));
    (void)eir2_jit_cur_sleb(&s->ci);
    (void)eir2_jit_cur_uleb(&s->ci);
}

static void scan_fmt_alloca(RaFuncScan* s, Eir2Op op) {
    (void)op;
    ra_note_def(s, EIR2_RC_INT, eir2_jit_cur_slot(&s->cr), EIR2_T_I32);
    (void)eir2_jit_cur_uleb(&s->ci);
    (void)eir2_jit_cur_uleb(&s->ci);
    s->has_c_call = 1;
}

static void scan_fmt_cmp_common(RaFuncScan* s, int is_brcmp) {
    uint8_t tb = eir2_jit_cur_u8(&s->co);
    Eir2Type rty = is_brcmp ? EIR2_T_VOID : (Eir2Type)(tb & 0x0fu);
    Eir2Type oty = is_brcmp ? (Eir2Type)(tb & 0x0fu) : (Eir2Type)(tb >> 4);
    (void)eir2_jit_cur_u8(&s->co);
    uint8_t flags = eir2_jit_cur_u8(&s->co);
    if (!is_brcmp) {
        ra_note_def(s, eir2_type_class(rty), eir2_jit_cur_slot(&s->cr), rty);
    }
    ra_note_use(s, eir2_type_class(oty), eir2_jit_cur_slot(&s->cr), oty);
    if (flags & EIR2_CMP_B_IMM) {
        ra_skip_imm(s, oty);
    } else {
        ra_note_use(s, eir2_type_class(oty), eir2_jit_cur_slot(&s->cr), oty);
    }
    if (is_brcmp) {
        ra_add_edge(s, eir2_jit_cur_uleb(&s->ci));
        ra_add_edge(s, eir2_jit_cur_uleb(&s->ci));
    }
}

static void scan_fmt_cmp(RaFuncScan* s, Eir2Op op) {
    (void)op;
    scan_fmt_cmp_common(s, 0);
}

static void scan_fmt_brcmp(RaFuncScan* s, Eir2Op op) {
    (void)op;
    scan_fmt_cmp_common(s, 1);
}

static void scan_fmt_br(RaFuncScan* s, Eir2Op op) {
    (void)op;
    ra_add_edge(s, eir2_jit_cur_uleb(&s->ci));
}

static void scan_fmt_br_cond(RaFuncScan* s, Eir2Op op) {
    (void)op;
    ra_note_use(s, EIR2_RC_INT, eir2_jit_cur_slot(&s->cr), EIR2_T_I1);
    ra_add_edge(s, eir2_jit_cur_uleb(&s->ci));
    ra_add_edge(s, eir2_jit_cur_uleb(&s->ci));
}

static void scan_fmt_switch(RaFuncScan* s, Eir2Op op) {
    (void)op;
    (void)eir2_jit_cur_u8(&s->co);
    ra_note_use(s, EIR2_RC_INT, eir2_jit_cur_slot(&s->cr), EIR2_T_I64);
    uint64_t ncases = eir2_jit_cur_uleb(&s->ci);
    if (ra_overrun(s) || ncases >= RA_MAX_EDGES) {
        s->failed = 1;
        return;
    }
    ra_add_edge(s, eir2_jit_cur_uleb(&s->ci));
    for (uint64_t i = 0; i < ncases && !ra_overrun(s); i++) {
        (void)eir2_jit_cur_sleb(&s->ci);
        ra_add_edge(s, eir2_jit_cur_uleb(&s->ci));
    }
}

static void scan_fmt_ret(RaFuncScan* s, Eir2Op op) {
    (void)op;
    unsigned nret = s->cur_sig.ret_count;
    if (nret == 0) {
        return;
    }
    uint8_t flags = eir2_jit_cur_u8(&s->co);
    uint8_t mask[8] = { 0 };
    eir2_jit_read_immmask(&s->co, nret, (flags & EIR2_RET_HAS_IMM) != 0, mask);
    unsigned ri = 0, rv = 0;
    for (unsigned i = 0; i < nret; i++) {
        Eir2Type rt = (Eir2Type)s->m->sig_types[s->cur_sig.types_off + s->cur_sig.param_count + i];
        int is_vec = (eir2_type_class(rt) == EIR2_RC_VEC);
        unsigned idx = is_vec ? rv++ : ri++;
        if (eir2_jit_mask_bit(mask, i)) {
            ra_skip_imm(s, rt);
        } else {
            unsigned slot = eir2_jit_cur_slot(&s->cr);
            ra_note_use(s, is_vec ? EIR2_RC_VEC : EIR2_RC_INT, slot, rt);
            ra_note_aff(s, is_vec, slot, idx);
        }
    }
}

static void scan_fmt_pcopy(RaFuncScan* s, Eir2Op op) {
    (void)op;
    uint64_t n = eir2_jit_cur_uleb(&s->ci);
    if (ra_overrun(s) || n == 0 || n > EIR2_MAX_PCOPY_MOVES) {
        s->failed = 1;
        return;
    }
    for (uint64_t i = 0; i < n && !ra_overrun(s); i++) {
        uint8_t tb = eir2_jit_cur_u8(&s->co);
        Eir2Type mt = (Eir2Type)(tb & 0x0fu);
        Eir2RegClass cls = eir2_type_class(mt);
        ra_note_def(s, cls, eir2_jit_cur_slot(&s->cr), mt);
        if (tb & EIR2_PCOPY_IS_IMM) {
            ra_skip_imm(s, mt);
        } else {
            ra_note_use(s, cls, eir2_jit_cur_slot(&s->cr), mt);
        }
    }
}

static void scan_fmt_call_math(RaFuncScan* s, Eir2Op op) {
    (void)op;
    uint8_t callee = eir2_jit_cur_u8(&s->co);
    Eir2Type rty = (Eir2Type)(eir2_jit_cur_u8(&s->co) & 0x0fu);
    uint8_t nsrcf = eir2_jit_cur_u8(&s->co);
    unsigned nsrc = nsrcf & EIR2_VAL_NSRC_MASK;
    uint8_t immmask = (nsrcf & EIR2_VAL_HAS_IMM) ? eir2_jit_cur_u8(&s->co) : 0;
    ra_note_def(s, EIR2_RC_VEC, eir2_jit_cur_slot(&s->cr), rty);
    int arg1_pm_one = 0;
    for (unsigned k = 0; k < nsrc; k++) {
        if ((immmask >> k) & 1u) {
            if (k == 1u && rty == EIR2_T_F64) {
                uint64_t idx = eir2_jit_cur_uleb(&s->ci);
                arg1_pm_one = !ra_overrun(s) && eir2_jit_f64_pool_is_pm_one(s->m, idx);
            } else {
                ra_skip_imm(s, rty);
            }
        } else {
            ra_note_use(s, EIR2_RC_VEC, eir2_jit_cur_slot(&s->cr), rty);
        }
    }
    uint32_t lv_idx = s->lv_call_count++;
    s->cur_ins.call_idx = (int32_t)lv_idx;
    s->bb_info[s->cur_bb].has_call = 1;
    if (!eir2_jit_call_math_is_inlined(s->abi.inline_math_caps, callee, rty, nsrc, arg1_pm_one)) {
        s->has_c_call = 1;
        ra_add_call(s, (RaCallSite) { s->cur_bb, 0, lv_idx, RA_CALL_C_ABI, 0, 0, 0, 0 });
    }
}

typedef struct {
    const Eir2Type* ptypes;
    unsigned nparam;
    const Eir2Type* rtypes;
    unsigned nret;
    int is_tail;
    int is_indirect;
    uint8_t flags;
    RaCallKind kind;
    uint32_t target;
} RaCallDesc;

static void scan_call_rets(RaFuncScan* s, const RaCallDesc* d, unsigned* out_ri, unsigned* out_rv) {
    unsigned ri = 0, rv = 0;
    for (unsigned i = 0; i < d->nret; i++) {
        int is_vec = (eir2_type_class(d->rtypes[i]) == EIR2_RC_VEC);
        unsigned idx = is_vec ? rv++ : ri++;
        unsigned dst = eir2_jit_cur_slot(&s->cr);
        ra_note_def(s, is_vec ? EIR2_RC_VEC : EIR2_RC_INT, dst, d->rtypes[i]);
        if (d->kind != RA_CALL_C_ABI) {
            ra_note_aff(s, is_vec, dst, idx);
        }
    }
    *out_ri = ri;
    *out_rv = rv;
}

static void scan_call_args(RaFuncScan* s, const RaCallDesc* d, const uint8_t* mask, unsigned* out_pi,
                           unsigned* out_pv) {
    unsigned pi = 0, pv = 0;
    for (unsigned i = 0; i < d->nparam; i++) {
        int is_vec = (eir2_type_class(d->ptypes[i]) == EIR2_RC_VEC);
        unsigned idx = is_vec ? pv++ : pi++;
        if (eir2_jit_mask_bit(mask, i)) {
            ra_skip_imm(s, d->ptypes[i]);
            continue;
        }
        unsigned src = eir2_jit_cur_slot(&s->cr);
        ra_note_use(s, is_vec ? EIR2_RC_VEC : EIR2_RC_INT, src, d->ptypes[i]);
        if (d->kind != RA_CALL_C_ABI) {
            ra_note_aff(s, is_vec, src, idx);
        }
    }
    *out_pi = pi;
    *out_pv = pv;
}

static int sig_overflows_hw(const Eir2JitRegallocAbi* abi, unsigned ni, unsigned nv) {
    return ni > abi->nint_reg || nv > abi->nvec_reg;
}

static void scan_typed_call(RaFuncScan* s, const RaCallDesc* d) {
    uint8_t mask[8] = { 0 };
    eir2_jit_read_immmask(&s->co, d->nparam, (d->flags & EIR2_CALL_HAS_IMM) != 0, mask);
    unsigned ri = 0, rv = 0, pi = 0, pv = 0;
    if (!d->is_tail) {
        scan_call_rets(s, d, &ri, &rv);
    }
    if (d->is_indirect) {
        ra_note_use(s, EIR2_RC_INT, eir2_jit_cur_slot(&s->cr), EIR2_T_I64);
    }
    scan_call_args(s, d, mask, &pi, &pv);
    if (d->kind != RA_CALL_C_ABI) {
        if (pi > s->max_call_ip) {
            s->max_call_ip = (uint8_t)pi;
        }
        if (pv > s->max_call_vp) {
            s->max_call_vp = (uint8_t)pv;
        }
        ra_add_cg_target(s, d->target, d->is_indirect);
    }
    int need_c = sig_overflows_hw(&s->abi, pi, pv) || sig_overflows_hw(&s->abi, ri, rv);
    if (need_c || (!d->is_tail && d->kind == RA_CALL_C_ABI)) {
        s->has_c_call = 1;
    }
    if (!d->is_tail) {
        uint32_t lv_idx = s->lv_call_count++;
        s->cur_ins.call_idx = (int32_t)lv_idx;
        s->bb_info[s->cur_bb].has_call = 1;
        ra_add_call(s, (RaCallSite) { s->cur_bb, d->target, lv_idx, (uint8_t)d->kind, (uint8_t)pi, (uint8_t)pv,
                                      (uint8_t)ri, (uint8_t)rv });
    }
}

static void scan_fmt_call_runtime(RaFuncScan* s, Eir2Op op) {
    (void)op;
    uint8_t flags = eir2_jit_cur_u8(&s->co);
    const Eir2IntrinsicSig* isig = eir2_intrinsic_sig(eir2_jit_cur_uleb(&s->ci));
    if (ra_overrun(s) || !isig) {
        s->failed = 1;
        return;
    }
    RaCallDesc d
        = { isig->param_types, isig->param_count, isig->ret_types, isig->ret_count, 0, 0, flags, RA_CALL_C_ABI, 0 };
    scan_typed_call(s, &d);
}

static int resolve_call_sig(RaFuncScan* s, int is_ind, uint64_t primary, uint32_t* out_sig) {
    if (is_ind) {
        *out_sig = (uint32_t)eir2_jit_cur_uleb(&s->ci);
    } else if (ra_overrun(s) || primary >= s->m->func_count) {
        return -1;
    } else {
        Eir2FuncEntry cfe;
        memcpy(&cfe, s->m->ftab + (size_t)primary * sizeof(cfe), sizeof(cfe));
        *out_sig = cfe.sig_idx;
    }
    return (ra_overrun(s) || *out_sig >= s->m->sig_count) ? -1 : 0;
}

static void scan_sig_call(RaFuncScan* s, Eir2Op op) {
    Eir2Fmt fmt = eir2_op_fmt(op);
    uint8_t flags = eir2_jit_cur_u8(&s->co);
    int is_tail = (fmt == EIR2_FMT_TAIL_CALL || fmt == EIR2_FMT_TAIL_CALL_INDIRECT);
    int is_ind = (fmt == EIR2_FMT_CALL_INDIRECT || fmt == EIR2_FMT_TAIL_CALL_INDIRECT);
    uint64_t primary = eir2_jit_cur_uleb(&s->ci);
    uint32_t sig_idx = 0;
    if (resolve_call_sig(s, is_ind, primary, &sig_idx) < 0) {
        s->failed = 1;
        return;
    }
    Eir2SigEntry se;
    eir2_ra_load_sig(s->m, sig_idx, &se);
    if (se.param_count > EIR2_MAX_PARAMS || se.ret_count > EIR2_MAX_RETURNS
        || (uint64_t)se.types_off + se.param_count + se.ret_count > s->m->sig_types_size) {
        s->failed = 1;
        return;
    }
    Eir2Type ptypes[EIR2_MAX_PARAMS], rtypes[EIR2_MAX_RETURNS];
    for (unsigned i = 0; i < se.param_count; i++) {
        ptypes[i] = (Eir2Type)s->m->sig_types[se.types_off + i];
    }
    for (unsigned i = 0; i < se.ret_count; i++) {
        rtypes[i] = (Eir2Type)s->m->sig_types[se.types_off + se.param_count + i];
    }
    RaCallDesc d = { ptypes,           se.param_count, rtypes, se.ret_count,
                     is_tail,          is_ind,         flags,  is_ind ? RA_CALL_INDIRECT : RA_CALL_INTERNAL,
                     (uint32_t)primary };
    scan_typed_call(s, &d);
}

static void scan_fmt_shuffle(RaFuncScan* s, Eir2Op op) {
    (void)op;
    Eir2Type rty = (Eir2Type)(eir2_jit_cur_u8(&s->co) & 0x0fu);
    uint8_t flags = eir2_jit_cur_u8(&s->co);
    ra_note_vec_def_non_scalar(s, eir2_jit_cur_slot(&s->cr));
    if (flags & EIR2_SHUF_SRC0_IMM) {
        (void)eir2_jit_cur_uleb(&s->ci);
    } else {
        ra_note_vec_use_non_scalar(s, eir2_jit_cur_slot(&s->cr));
    }
    if (flags & EIR2_SHUF_HAS_SRC1) {
        if (flags & EIR2_SHUF_SRC1_IMM) {
            (void)eir2_jit_cur_uleb(&s->ci);
        } else {
            ra_note_vec_use_non_scalar(s, eir2_jit_cur_slot(&s->cr));
        }
    }
    uint64_t nlanes = eir2_jit_cur_uleb(&s->ci);
    if (ra_overrun(s) || nlanes != eir2_vec_lanes(rty)) {
        s->failed = 1;
        return;
    }
    for (uint64_t l = 0; l < nlanes && !ra_overrun(s); l++) {
        (void)eir2_jit_cur_uleb(&s->ci);
    }
}

static void scan_fmt_insertelt(RaFuncScan* s, Eir2Op op) {
    (void)op;
    uint8_t tb = eir2_jit_cur_u8(&s->co);
    Eir2Type ety = (Eir2Type)(tb >> 4);
    uint8_t flags = eir2_jit_cur_u8(&s->co);
    ra_note_vec_def_non_scalar(s, eir2_jit_cur_slot(&s->cr));
    if (flags & EIR2_INS_BASE_IMM) {
        (void)eir2_jit_cur_uleb(&s->ci);
    } else if (!(flags & (EIR2_INS_BASE_ZERO | EIR2_INS_BASE_POISON))) {
        ra_note_vec_use_non_scalar(s, eir2_jit_cur_slot(&s->cr));
    }
    (void)eir2_jit_cur_uleb(&s->ci);
    if (flags & EIR2_INS_ELT_IMM) {
        ra_skip_imm(s, ety);
    } else {
        ra_note_use(s, eir2_type_class(ety), eir2_jit_cur_slot(&s->cr), ety);
    }
}

static void scan_fmt_extractelt(RaFuncScan* s, Eir2Op op) {
    (void)op;
    Eir2Type rty = (Eir2Type)(eir2_jit_cur_u8(&s->co) & 0x0fu);
    ra_note_def(s, eir2_type_class(rty), eir2_jit_cur_slot(&s->cr), rty);
    ra_note_vec_use_non_scalar(s, eir2_jit_cur_slot(&s->cr));
    (void)eir2_jit_cur_uleb(&s->ci);
}

static void scan_fmt_mov(RaFuncScan* s, Eir2Op op) {
    Eir2Type rty = (Eir2Type)(eir2_jit_cur_u8(&s->co) & 0x0fu);
    Eir2RegClass cls = eir2_type_class(rty);
    ra_note_def(s, cls, eir2_jit_cur_slot(&s->cr), rty);
    if (op == EIR2_OP_MOV) {
        ra_note_use(s, cls, eir2_jit_cur_slot(&s->cr), rty);
    } else {
        ra_skip_imm(s, rty);
    }
}

static void scan_fmt_nullary(RaFuncScan* s, Eir2Op op) {
    (void)s;
    (void)op;
}

typedef void (*RaFmtFn)(RaFuncScan* s, Eir2Op op);

static const RaFmtFn s_ra_fmt_fns[24] = {
    [EIR2_FMT_VAL] = scan_fmt_val,
    [EIR2_FMT_LOAD] = scan_fmt_load,
    [EIR2_FMT_STORE] = scan_fmt_store,
    [EIR2_FMT_MEMSET] = scan_fmt_memset,
    [EIR2_FMT_ALLOCA] = scan_fmt_alloca,
    [EIR2_FMT_CMP] = scan_fmt_cmp,
    [EIR2_FMT_BR] = scan_fmt_br,
    [EIR2_FMT_BR_COND] = scan_fmt_br_cond,
    [EIR2_FMT_BR_CMP] = scan_fmt_brcmp,
    [EIR2_FMT_SWITCH] = scan_fmt_switch,
    [EIR2_FMT_RET] = scan_fmt_ret,
    [EIR2_FMT_NULLARY] = scan_fmt_nullary,
    [EIR2_FMT_MOV] = scan_fmt_mov,
    [EIR2_FMT_MOV_IMM] = scan_fmt_mov,
    [EIR2_FMT_PCOPY] = scan_fmt_pcopy,
    [EIR2_FMT_CALL_MATH] = scan_fmt_call_math,
    [EIR2_FMT_CALL_RUNTIME] = scan_fmt_call_runtime,
    [EIR2_FMT_CALL_INTERNAL] = scan_sig_call,
    [EIR2_FMT_TAIL_CALL] = scan_sig_call,
    [EIR2_FMT_CALL_INDIRECT] = scan_sig_call,
    [EIR2_FMT_TAIL_CALL_INDIRECT] = scan_sig_call,
    [EIR2_FMT_SHUFFLE] = scan_fmt_shuffle,
    [EIR2_FMT_INSERTELT] = scan_fmt_insertelt,
    [EIR2_FMT_EXTRACTELT] = scan_fmt_extractelt,
};

static int commit_scanned_ins(RaFuncScan* s, RaBbInfo* bb) {
    bb->use_i |= s->cur_ins.use_i & ~bb->def_i;
    bb->use_v |= s->cur_ins.use_v & ~bb->def_v;
    bb->def_i |= s->cur_ins.def_i;
    bb->def_v |= s->cur_ins.def_v;
    uint64_t eff_set = s->cur_n32_set & ~s->cur_n32_clr;
    s->bb_n32_set[s->cur_bb] = (s->bb_n32_set[s->cur_bb] | eff_set) & ~s->cur_n32_clr;
    s->bb_n32_clr[s->cur_bb] = (s->bb_n32_clr[s->cur_bb] | s->cur_n32_clr) & ~eff_set;
    if (!bb->has_call) {
        return 0;
    }
    if (eir2_ra_grow_buf(&s->failed, (void**)&s->ins, s->ins_len, &s->ins_cap, sizeof(RaLiveIns)) != 0) {
        return -1;
    }
    s->ins[s->ins_len++] = s->cur_ins;
    bb->ins_count++;
    return 0;
}

static int scan_one_block(RaFuncScan* s) {
    RaBbInfo* bb = &s->bb_info[s->cur_bb];
    bb->ins_start = (uint32_t)s->ins_len;
    for (;;) {
        uint8_t opb = eir2_jit_cur_u8(&s->co);
        if (ra_overrun(s) || opb >= EIR2_OP_COUNT) {
            s->failed = 1;
            return -1;
        }
        Eir2Op op = (Eir2Op)opb;
        s->cur_ins = (RaLiveIns) { 0, 0, 0, 0, -1 };
        s->cur_n32_set = 0;
        s->cur_n32_clr = 0;
        s_ra_fmt_fns[eir2_op_fmt(op)](s, op);
        if (ra_overrun(s) || commit_scanned_ins(s, bb) < 0) {
            return -1;
        }
        if (eir2_op_is_terminator(op)) {
            return 0;
        }
    }
}

int eir2_ra_scan_function_body(RaFuncScan* s) {
    for (uint32_t bi = 0; bi < s->fe.bb_count; bi++) {
        s->cur_bb = bi;
        s->bbs[bi].edge_start = (uint32_t)s->edge_len;
        if (scan_one_block(s) < 0) {
            return -1;
        }
    }
    return 0;
}

static void note_sig_overflow(RaFuncScan* s) {
    unsigned ip = 0, vp = 0, ir = 0, vr = 0;
    const uint8_t* st = s->m->sig_types + s->cur_sig.types_off;
    eir2_ra_count_type_list(st, s->cur_sig.param_count, &ip, &vp);
    eir2_ra_count_type_list(st + s->cur_sig.param_count, s->cur_sig.ret_count, &ir, &vr);
    if (sig_overflows_hw(&s->abi, ip, vp) || sig_overflows_hw(&s->abi, ir, vr)) {
        s->has_c_call = 1;
    }
}

static void note_one_sig_param(RaFuncScan* s, Eir2Type pt, int is_vec, unsigned idx, uint64_t* entry_n32) {
    if (is_vec) {
        if (idx < s->fe.vec_slots && !eir2_type_is_fp_scalar(pt)) {
            s->vec_non_scalar[idx] = 1;
        }
    } else if (idx < 64u) {
        if (pt == EIR2_T_I64) {
            s->narrow32_mask &= ~(UINT64_C(1) << idx);
        } else {
            *entry_n32 |= UINT64_C(1) << idx;
        }
    }
    ra_note_aff(s, is_vec, idx, idx);
}

static void note_sig_params(RaFuncScan* s) {
    unsigned ii = 0, vi = 0;
    uint64_t entry_n32 = 0;
    for (unsigned i = 0; i < s->cur_sig.param_count; i++) {
        Eir2Type pt = (Eir2Type)s->m->sig_types[s->cur_sig.types_off + i];
        int is_vec = (eir2_type_class(pt) == EIR2_RC_VEC);
        note_one_sig_param(s, pt, is_vec, is_vec ? vi++ : ii++, &entry_n32);
    }
    s->narrow32_entry_in = entry_n32;
}

static int alloc_scan_buffers(RaFuncScan* s) {
    s->bbs = (Eir2JitCfgBlock*)calloc(s->fe.bb_count, sizeof(Eir2JitCfgBlock));
    s->bb_info = (RaBbInfo*)calloc(s->fe.bb_count, sizeof(RaBbInfo));
    s->bb_n32_set = (uint64_t*)calloc((size_t)s->fe.bb_count * 2u, sizeof(uint64_t));
    s->bb_n32_clr = s->bb_n32_set ? (s->bb_n32_set + s->fe.bb_count) : NULL;
    size_t ni = s->fe.int_slots ? s->fe.int_slots : 1u;
    size_t nv = s->fe.vec_slots ? s->fe.vec_slots : 1u;
    s->vec_non_scalar = (uint8_t*)calloc(nv, 1);
    s->int_def = (uint8_t*)calloc(ni, 1);
    s->vec_def = (uint8_t*)calloc(nv, 1);
    int ok_bb = (s->bbs != NULL) && (s->bb_info != NULL) && (s->bb_n32_set != NULL);
    int ok_sl = (s->vec_non_scalar != NULL) && (s->int_def != NULL) && (s->vec_def != NULL);
    return (ok_bb && ok_sl) ? 0 : -1;
}

static int validate_scan_sig(const Eir2Module* m, const Eir2SigEntry* sig) {
    if (sig->param_count > EIR2_MAX_PARAMS || sig->ret_count > EIR2_MAX_RETURNS) {
        return -1;
    }
    return ((uint64_t)sig->types_off + sig->param_count + sig->ret_count <= m->sig_types_size) ? 0 : -1;
}

int eir2_ra_scan_function_init(const Eir2Module* m, uint32_t fi, const Eir2JitRegallocAbi* abi, RaFuncScan* s) {
    memset(s, 0, sizeof(*s));
    s->m = m;
    s->abi = *abi;
    s->narrow32_mask = ~UINT64_C(0);
    memcpy(&s->fe, m->ftab + (size_t)fi * sizeof(s->fe), sizeof(s->fe));
    if (s->fe.sig_idx >= m->sig_count) {
        return -1;
    }
    eir2_ra_load_sig(m, s->fe.sig_idx, &s->cur_sig);
    if (validate_scan_sig(m, &s->cur_sig) < 0) {
        return -1;
    }
    note_sig_overflow(s);
    if (s->fe.bb_count == 0) {
        return 0;
    }
    if (alloc_scan_buffers(s) < 0) {
        return -1;
    }
    note_sig_params(s);
    eir2_jit_cur_init(&s->co, m->ops, s->fe.ops_off, s->fe.ops_len);
    eir2_jit_cur_init(&s->cr, m->regs, s->fe.regs_off, s->fe.regs_len);
    eir2_jit_cur_init(&s->ci, m->imms, s->fe.imms_off, s->fe.imms_len);
    return 0;
}

void eir2_ra_scan_function_free(RaFuncScan* s) {
    free(s->bbs);
    free(s->bb_info);
    free(s->bb_n32_set);
    free(s->edges);
    free(s->ins);
    free(s->uses);
    free(s->calls);
    free(s->cg_targets);
    free(s->affs);
    free(s->vec_non_scalar);
    free(s->int_def);
    free(s->vec_def);
    memset(s, 0, sizeof(*s));
}

/* ---- Call-graph construction from single-pass scans ---------------------- */

static void cg_add_edge(RaCgBuilder* b, uint32_t callee) {
    if (b->failed || callee >= b->m->func_count || b->edge_len >= RA_MAX_EDGES) {
        b->failed = 1;
        return;
    }
    if (callee == b->cur_fi) {
        return;
    }
    if (eir2_ra_grow_buf(&b->failed, (void**)&b->edges, b->edge_len, &b->edge_cap, sizeof(uint32_t)) == 0) {
        b->edges[b->edge_len++] = callee;
        b->nodes[b->cur_fi].edge_count++;
    }
}

static void cg_add_icall_edges(RaCgBuilder* b, uint64_t table_idx) {
    if (b->failed || table_idx >= b->m->icall_table_count) {
        b->failed = 1;
        return;
    }
    Eir2IcallTableEntry te;
    memcpy(&te, b->m->icall_tables + (size_t)table_idx * sizeof(te), sizeof(te));
    if ((uint64_t)te.entries_off + te.entry_count > b->m->icall_entry_count) {
        b->failed = 1;
        return;
    }
    for (uint32_t i = 0; i < te.entry_count && !b->failed; i++) {
        cg_add_edge(b, b->m->icall_entries[te.entries_off + i]);
    }
}

static int collect_cg_edges_from_scans(RaCgBuilder* b, const RaFuncScan* scans, uint32_t func_count) {
    for (uint32_t fi = 0; fi < func_count && !b->failed; fi++) {
        b->cur_fi = fi;
        b->nodes[fi].edge_start = (uint32_t)b->edge_len;
        for (size_t k = 0; k < scans[fi].cg_len && !b->failed; k++) {
            if (scans[fi].cg_targets[k].is_icall) {
                cg_add_icall_edges(b, scans[fi].cg_targets[k].target);
            } else {
                cg_add_edge(b, scans[fi].cg_targets[k].target);
            }
        }
    }
    return b->failed ? -1 : 0;
}

int eir2_ra_build_cg_from_scans(const Eir2Module* m, const RaFuncScan* scans, uint32_t func_count,
                           Eir2JitCfgBlock** out_nodes, uint32_t** out_edges, uint32_t* out_order) {
    RaCgBuilder b = { 0 };
    b.m = m;
    b.nodes = (Eir2JitCfgBlock*)calloc(func_count, sizeof(Eir2JitCfgBlock));
    int rc = b.nodes ? collect_cg_edges_from_scans(&b, scans, func_count) : -1;
    if (rc == 0) {
        rc = eir2_jit_compute_postorder(b.nodes, func_count, b.edges, m->entry_func, out_order);
    }
    if (rc == 0) {
        *out_nodes = b.nodes;
        *out_edges = b.edges;
    } else {
        free(b.nodes);
        free(b.edges);
    }
    return rc;
}

/* ---- Call-site liveness solved directly from scanned blocks -------------- */

static int update_scan_bb_liveness(RaBbInfo* bb, uint64_t out_i, uint64_t out_v) {
    uint64_t in_i = bb->use_i | (out_i & ~bb->def_i);
    uint64_t in_v = bb->use_v | (out_v & ~bb->def_v);
    int diff = (out_i != bb->live_out_i) | (out_v != bb->live_out_v) | (in_i != bb->live_in_i) | (in_v != bb->live_in_v);
    if (!diff) {
        return 0;
    }
    bb->live_out_i = out_i;
    bb->live_out_v = out_v;
    bb->live_in_i = in_i;
    bb->live_in_v = in_v;
    return 1;
}

static void solve_scan_liveness_dataflow(RaFuncScan* s) {
    int changed = 1;
    while (changed) {
        changed = 0;
        for (uint32_t bi = s->fe.bb_count; bi > 0; bi--) {
            uint32_t b = bi - 1u;
            uint64_t out_i = 0, out_v = 0;
            uint32_t es = s->bbs[b].edge_start;
            uint32_t ec = s->bbs[b].edge_count;
            for (uint32_t e = 0; e < ec; e++) {
                uint32_t succ = s->edges[es + e];
                out_i |= s->bb_info[succ].live_in_i;
                out_v |= s->bb_info[succ].live_in_v;
            }
            if (update_scan_bb_liveness(&s->bb_info[b], out_i, out_v)) {
                changed = 1;
            }
        }
    }
}

static void populate_bb_call_masks(const RaFuncScan* s, const RaBbInfo* bb, Eir2JitCallLive* calls) {
    uint64_t live_i = bb->live_out_i;
    uint64_t live_v = bb->live_out_v;
    for (uint32_t k = bb->ins_count; k > 0; k--) {
        const RaLiveIns* li = &s->ins[bb->ins_start + k - 1u];
        live_i &= ~li->def_i;
        live_v &= ~li->def_v;
        if (li->call_idx >= 0) {
            calls[li->call_idx].int_mask = live_i;
            calls[li->call_idx].vec_mask = live_v;
        }
        live_i |= li->use_i;
        live_v |= li->use_v;
    }
}

static void populate_scan_call_masks(const RaFuncScan* s, Eir2JitCallLive* calls) {
    for (uint32_t bi = 0; bi < s->fe.bb_count; bi++) {
        if (s->bb_info[bi].has_call) {
            populate_bb_call_masks(s, &s->bb_info[bi], calls);
        }
    }
}

int eir2_ra_solve_scan_call_liveness(RaFuncScan* s, Eir2JitFuncLiveness* out) {
    out->count = 0;
    if (s->lv_call_count == 0) {
        return 0;
    }
    if (s->lv_call_count > out->cap) {
        Eir2JitCallLive* g = (Eir2JitCallLive*)realloc(out->calls, s->lv_call_count * sizeof(Eir2JitCallLive));
        if (!g) {
            return -1;
        }
        out->calls = g;
        out->cap = s->lv_call_count;
    }
    solve_scan_liveness_dataflow(s);
    populate_scan_call_masks(s, out->calls);
    out->count = s->lv_call_count;
    return 0;
}
