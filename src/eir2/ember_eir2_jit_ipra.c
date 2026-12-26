// ember_eir2_jit_ipra.c — whole-module inter-procedural register allocation
// (clobber mask) analysis for the EIR v2 JIT backends.
//
// Computes, for each function in an Eir2Module, the exact bitmasks of hardware
// INT and VEC slots that calling the function may transitively modify (via
// local defs, RET/call marshaling, C ABI callouts, and transitive callees).
// Callers intersect their call-site live masks with the callee's clobber mask
// so caller-saved spills/restores only touch registers the callee can modify.

#include "ember_eir2_jit_rt.h"

#include <stdlib.h>
#include <string.h>

#define EIR2_IPRA_MAX_EDGES 524288u

typedef struct {
    const Eir2Module* m;
    Eir2JitIpraAbi abi;
    Eir2JitCur co;
    Eir2JitCur cr;
    Eir2JitCur ci;
    uint64_t def_i;
    uint64_t def_v;
    int need_c_call;
    uint32_t* edges;
    size_t edge_len;
    size_t edge_cap;
    Eir2JitCfgBlock* fn_edges;
    uint32_t cur_fi;
    Eir2SigEntry cur_sig;
    const Eir2JitModuleRegalloc* ra;
    const Eir2JitFuncRegalloc* cur_ra;
    int failed;
} IpraCtx;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static inline uint64_t low_hw_mask(unsigned count, unsigned max_regs) {
    unsigned n = count < max_regs ? count : max_regs;
    if (n == 0) {
        return 0u;
    }
    return (n >= 64u) ? ~UINT64_C(0) : ((UINT64_C(1) << n) - 1u);
}

static inline uint64_t slot_bit(unsigned slot, unsigned max_regs) {
    return (slot < max_regs && slot < 64u) ? (UINT64_C(1) << slot) : 0u;
}

static inline unsigned map_ipra_slot(const IpraCtx* c, Eir2RegClass cls, unsigned slot) {
    if (!c->cur_ra) {
        return slot;
    }
    if (cls == EIR2_RC_VEC) {
        return (slot < c->cur_ra->vec_slot_count) ? c->cur_ra->vec_loc[slot] : c->abi.nvec_reg;
    }
    if (cls == EIR2_RC_INT) {
        return (slot < c->cur_ra->int_slot_count) ? c->cur_ra->int_loc[slot] : c->abi.nint_reg;
    }
    return slot;
}

static inline void mark_def(IpraCtx* c, Eir2RegClass cls, unsigned slot) {
    unsigned p = map_ipra_slot(c, cls, slot);
    if (cls == EIR2_RC_VEC) {
        c->def_v |= slot_bit(p, c->abi.nvec_reg);
    } else if (cls == EIR2_RC_INT) {
        c->def_i |= slot_bit(p, c->abi.nint_reg);
    }
}

static inline int ipra_overrun(const IpraCtx* c) {
    return c->failed || c->co.overrun != EIR2_STREAM_OK || c->cr.overrun != EIR2_STREAM_OK
           || c->ci.overrun != EIR2_STREAM_OK;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void skip_imm(IpraCtx* c, Eir2Type ty) {
    if (eir2_type_is_vec(ty) || ty == EIR2_T_F32 || ty == EIR2_T_F64) {
        (void)eir2_jit_cur_uleb(&c->ci);
    } else {
        (void)eir2_jit_cur_sleb(&c->ci);
    }
}

static void load_sig(const Eir2Module* m, uint32_t si, Eir2SigEntry* out) {
    memcpy(out, m->sig_table + (size_t)si * sizeof(Eir2SigEntry), sizeof(Eir2SigEntry));
}

static void count_type_list(const uint8_t* types, unsigned count, unsigned* out_int, unsigned* out_vec) {
    unsigned ni = 0, nv = 0;
    for (unsigned i = 0; i < count; i++) {
        int is_vec = (eir2_type_class((Eir2Type)types[i]) == EIR2_RC_VEC);
        ni += (unsigned)(!is_vec);
        nv += (unsigned)is_vec;
    }
    *out_int = ni;
    *out_vec = nv;
}

static void count_sig_classes(const Eir2Module* m, const Eir2SigEntry* se, unsigned* out_ip, unsigned* out_vp,
                              unsigned* out_ir, unsigned* out_vr) {
    const uint8_t* base = m->sig_types + se->types_off;
    count_type_list(base, se->param_count, out_ip, out_vp);
    count_type_list(base + se->param_count, se->ret_count, out_ir, out_vr);
}

static int counts_exceed_hw(const Eir2JitIpraAbi* abi, unsigned n_int, unsigned n_vec) {
    return n_int > abi->nint_reg || n_vec > abi->nvec_reg;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void add_call_edge(IpraCtx* c, uint32_t callee) {
    if (ipra_overrun(c) || callee >= c->m->func_count || c->edge_len >= EIR2_IPRA_MAX_EDGES) {
        c->failed = 1;
        return;
    }
    if (callee == c->cur_fi) {
        return;
    }
    if (c->edge_len == c->edge_cap) {
        size_t ncap = c->edge_cap ? c->edge_cap * 2u : 64u;
        uint32_t* g = (uint32_t*)realloc(c->edges, ncap * sizeof(uint32_t));
        if (!g) {
            c->failed = 1;
            return;
        }
        c->edges = g;
        c->edge_cap = ncap;
    }
    c->edges[c->edge_len++] = callee;
    c->fn_edges[c->cur_fi].edge_count++;
}

static void add_icall_edges(IpraCtx* c, uint64_t table_idx) {
    if (ipra_overrun(c) || table_idx >= c->m->icall_table_count) {
        c->failed = 1;
        return;
    }
    Eir2IcallTableEntry te;
    memcpy(&te, c->m->icall_tables + (size_t)table_idx * sizeof(te), sizeof(te));
    if ((uint64_t)te.entries_off + te.entry_count > c->m->icall_entry_count) {
        c->failed = 1;
        return;
    }
    for (uint32_t i = 0; i < te.entry_count && !ipra_overrun(c); i++) {
        uint32_t target = c->m->icall_entries[te.entries_off + i];
        add_call_edge(c, target);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void scan_fmt_val(IpraCtx* c, Eir2Op op) {
    (void)op;
    uint8_t tb = eir2_jit_cur_u8(&c->co);
    Eir2Type rty = (Eir2Type)(tb & 0x0fu);
    Eir2Type aux = (Eir2Type)(tb >> 4);
    uint8_t nsrcf = eir2_jit_cur_u8(&c->co);
    unsigned nsrc = nsrcf & EIR2_VAL_NSRC_MASK;
    uint8_t immmask = (nsrcf & EIR2_VAL_HAS_IMM) ? eir2_jit_cur_u8(&c->co) : 0;
    mark_def(c, eir2_type_class(rty), eir2_jit_cur_slot(&c->cr));
    for (unsigned k = 0; k < nsrc; k++) {
        if ((immmask >> k) & 1u) {
            skip_imm(c, aux);
        } else {
            (void)eir2_jit_cur_slot(&c->cr);
        }
    }
}

static void scan_mem_addr(IpraCtx* c, uint8_t flags) {
    if (flags & EIR2_MEM_HAS_BASE) {
        (void)eir2_jit_cur_slot(&c->cr);
    }
    if (flags & EIR2_MEM_HAS_INDEX) {
        (void)eir2_jit_cur_slot(&c->cr);
    }
    (void)eir2_jit_cur_sleb(&c->ci);
}

static void scan_fmt_load(IpraCtx* c, Eir2Op op) {
    (void)op;
    Eir2Type rty = (Eir2Type)(eir2_jit_cur_u8(&c->co) & 0x0fu);
    uint8_t flags = eir2_jit_cur_u8(&c->co);
    mark_def(c, eir2_type_class(rty), eir2_jit_cur_slot(&c->cr));
    scan_mem_addr(c, flags);
}

static void scan_fmt_store(IpraCtx* c, Eir2Op op) {
    (void)op;
    Eir2Type vty = (Eir2Type)(eir2_jit_cur_u8(&c->co) & 0x0fu);
    uint8_t flags = eir2_jit_cur_u8(&c->co);
    if (!(flags & EIR2_STORE_VAL_IMM)) {
        (void)eir2_jit_cur_slot(&c->cr);
    }
    scan_mem_addr(c, flags);
    if (flags & EIR2_STORE_VAL_IMM) {
        skip_imm(c, vty);
    }
}

static void scan_fmt_memset(IpraCtx* c, Eir2Op op) {
    (void)op;
    scan_mem_addr(c, eir2_jit_cur_u8(&c->co));
    (void)eir2_jit_cur_sleb(&c->ci);
    (void)eir2_jit_cur_uleb(&c->ci);
}

static void scan_fmt_alloca(IpraCtx* c, Eir2Op op) {
    (void)op;
    mark_def(c, EIR2_RC_INT, eir2_jit_cur_slot(&c->cr));
    (void)eir2_jit_cur_uleb(&c->ci);
    (void)eir2_jit_cur_uleb(&c->ci);
    /* Prologue calls eir2_jit_alloca_state() when any ALLOCA is present. */
    c->need_c_call = 1;
}

static void scan_fmt_cmp_common(IpraCtx* c, int is_brcmp) {
    uint8_t tb = eir2_jit_cur_u8(&c->co);
    Eir2Type rty = is_brcmp ? EIR2_T_VOID : (Eir2Type)(tb & 0x0fu);
    Eir2Type oty = is_brcmp ? (Eir2Type)(tb & 0x0fu) : (Eir2Type)(tb >> 4);
    (void)eir2_jit_cur_u8(&c->co); /* pred */
    uint8_t flags = eir2_jit_cur_u8(&c->co);
    if (!is_brcmp) {
        mark_def(c, eir2_type_class(rty), eir2_jit_cur_slot(&c->cr));
    }
    (void)eir2_jit_cur_slot(&c->cr);
    if (flags & EIR2_CMP_B_IMM) {
        skip_imm(c, oty);
    } else {
        (void)eir2_jit_cur_slot(&c->cr);
    }
    if (is_brcmp) {
        (void)eir2_jit_cur_uleb(&c->ci);
        (void)eir2_jit_cur_uleb(&c->ci);
    }
}

static void scan_fmt_cmp(IpraCtx* c, Eir2Op op) {
    (void)op;
    scan_fmt_cmp_common(c, 0);
}

static void scan_fmt_brcmp(IpraCtx* c, Eir2Op op) {
    (void)op;
    scan_fmt_cmp_common(c, 1);
}

static void scan_fmt_br(IpraCtx* c, Eir2Op op) {
    (void)op;
    (void)eir2_jit_cur_uleb(&c->ci);
}

static void scan_fmt_br_cond(IpraCtx* c, Eir2Op op) {
    (void)op;
    (void)eir2_jit_cur_slot(&c->cr);
    (void)eir2_jit_cur_uleb(&c->ci);
    (void)eir2_jit_cur_uleb(&c->ci);
}

static void scan_fmt_switch(IpraCtx* c, Eir2Op op) {
    (void)op;
    (void)eir2_jit_cur_u8(&c->co);
    (void)eir2_jit_cur_slot(&c->cr);
    uint64_t ncases = eir2_jit_cur_uleb(&c->ci);
    if (ipra_overrun(c) || ncases >= EIR2_IPRA_MAX_EDGES) {
        c->failed = 1;
        return;
    }
    (void)eir2_jit_cur_uleb(&c->ci); /* default target */
    for (uint64_t k = 0; k < ncases && !ipra_overrun(c); k++) {
        (void)eir2_jit_cur_sleb(&c->ci);
        (void)eir2_jit_cur_uleb(&c->ci);
    }
}

static void scan_fmt_ret(IpraCtx* c, Eir2Op op) {
    (void)op;
    unsigned nret = c->cur_sig.ret_count;
    if (nret == 0) {
        return;
    }
    uint8_t flags = eir2_jit_cur_u8(&c->co);
    uint8_t mask[8] = { 0 };
    eir2_jit_read_immmask(&c->co, nret, (flags & EIR2_RET_HAS_IMM) != 0, mask);
    const uint8_t* rtypes = c->m->sig_types + c->cur_sig.types_off + c->cur_sig.param_count;
    for (unsigned i = 0; i < nret; i++) {
        Eir2Type rt = (Eir2Type)rtypes[i];
        if (eir2_jit_mask_bit(mask, i)) {
            skip_imm(c, rt);
        } else {
            (void)eir2_jit_cur_slot(&c->cr);
        }
    }
}

static void scan_fmt_nullary(IpraCtx* c, Eir2Op op) {
    (void)c;
    (void)op;
}

static void scan_fmt_mov(IpraCtx* c, Eir2Op op) {
    (void)op;
    Eir2RegClass cls = eir2_type_class((Eir2Type)(eir2_jit_cur_u8(&c->co) & 0x0fu));
    mark_def(c, cls, eir2_jit_cur_slot(&c->cr));
    (void)eir2_jit_cur_slot(&c->cr);
}

static void scan_fmt_mov_imm(IpraCtx* c, Eir2Op op) {
    (void)op;
    Eir2Type rty = (Eir2Type)(eir2_jit_cur_u8(&c->co) & 0x0fu);
    mark_def(c, eir2_type_class(rty), eir2_jit_cur_slot(&c->cr));
    skip_imm(c, rty);
}

static void scan_fmt_pcopy(IpraCtx* c, Eir2Op op) {
    (void)op;
    uint64_t n = eir2_jit_cur_uleb(&c->ci);
    if (ipra_overrun(c) || n == 0 || n > EIR2_MAX_PCOPY_MOVES) {
        c->failed = 1;
        return;
    }
    for (uint64_t k = 0; k < n && !ipra_overrun(c); k++) {
        uint8_t desc = eir2_jit_cur_u8(&c->co);
        Eir2Type mt = (Eir2Type)(desc & 0x0fu);
        mark_def(c, eir2_type_class(mt), eir2_jit_cur_slot(&c->cr));
        if (desc & EIR2_PCOPY_IS_IMM) {
            skip_imm(c, mt);
        } else {
            (void)eir2_jit_cur_slot(&c->cr);
        }
    }
}

static void scan_fmt_call_math(IpraCtx* c, Eir2Op op) {
    (void)op;
    uint8_t callee = eir2_jit_cur_u8(&c->co);
    Eir2Type rty = (Eir2Type)(eir2_jit_cur_u8(&c->co) & 0x0fu);
    uint8_t nsrcf = eir2_jit_cur_u8(&c->co);
    unsigned nsrc = nsrcf & EIR2_VAL_NSRC_MASK;
    uint8_t immmask = (nsrcf & EIR2_VAL_HAS_IMM) ? eir2_jit_cur_u8(&c->co) : 0;
    mark_def(c, EIR2_RC_VEC, eir2_jit_cur_slot(&c->cr));
    int arg1_pm_one = 0;
    for (unsigned k = 0; k < nsrc; k++) {
        if ((immmask >> k) & 1u) {
            if (k == 1u && rty == EIR2_T_F64) {
                uint64_t idx = eir2_jit_cur_uleb(&c->ci);
                arg1_pm_one = !ipra_overrun(c) && eir2_jit_f64_pool_is_pm_one(c->m, idx);
            } else {
                skip_imm(c, rty);
            }
        } else {
            (void)eir2_jit_cur_slot(&c->cr);
        }
    }
    if (!eir2_jit_call_math_is_inlined(c->abi.inline_math_caps, callee, rty, nsrc, arg1_pm_one)) {
        c->need_c_call = 1;
    }
}

static void scan_call_ret_defs(IpraCtx* c, const Eir2Type* rtypes, unsigned nret) {
    for (unsigned i = 0; i < nret; i++) {
        mark_def(c, eir2_type_class(rtypes[i]), eir2_jit_cur_slot(&c->cr));
    }
}

static void scan_call_params(IpraCtx* c, const Eir2Type* ptypes, unsigned nparam, const uint8_t mask[8]) {
    for (unsigned i = 0; i < nparam; i++) {
        if (eir2_jit_mask_bit(mask, i)) {
            skip_imm(c, ptypes[i]);
        } else {
            (void)eir2_jit_cur_slot(&c->cr);
        }
    }
}

static void scan_typed_call_body(IpraCtx* c, const Eir2Type* ptypes, unsigned nparam, const Eir2Type* rtypes,
                                 unsigned nret, int is_tail, int is_indirect, uint8_t flags) {
    uint8_t mask[8] = { 0 };
    eir2_jit_read_immmask(&c->co, nparam, (flags & EIR2_CALL_HAS_IMM) != 0, mask);
    if (!is_tail) {
        scan_call_ret_defs(c, rtypes, nret);
    }
    if (is_indirect) {
        (void)eir2_jit_cur_slot(&c->cr);
    }
    scan_call_params(c, ptypes, nparam, mask);
}

static void scan_sig_call(IpraCtx* c, uint64_t sig_idx, int is_tail, int is_indirect, uint8_t flags) {
    if (sig_idx >= c->m->sig_count) {
        c->failed = 1;
        return;
    }
    Eir2SigEntry se;
    load_sig(c->m, (uint32_t)sig_idx, &se);
    if (se.param_count > EIR2_MAX_PARAMS || se.ret_count > EIR2_MAX_RETURNS) {
        c->failed = 1;
        return;
    }
    Eir2Type ptypes[EIR2_MAX_PARAMS] = { 0 };
    Eir2Type rtypes[EIR2_MAX_RETURNS] = { 0 };
    for (unsigned i = 0; i < se.param_count; i++) {
        ptypes[i] = (Eir2Type)c->m->sig_types[se.types_off + i];
    }
    for (unsigned i = 0; i < se.ret_count; i++) {
        rtypes[i] = (Eir2Type)c->m->sig_types[se.types_off + se.param_count + i];
    }
    scan_typed_call_body(c, ptypes, se.param_count, rtypes, se.ret_count, is_tail, is_indirect, flags);

    unsigned cip = 0, cvp = 0, cir = 0, cvr = 0;
    count_sig_classes(c->m, &se, &cip, &cvp, &cir, &cvr);
    /* Caller marshals callee args into hardware slots 0..cip-1 / 0..cvp-1. */
    c->def_i |= low_hw_mask(cip, c->abi.nint_reg);
    c->def_v |= low_hw_mask(cvp, c->abi.nvec_reg);
    /* Overflow args/returns trigger need_xfer -> eir2_jit_xfer_buf() in prologue. */
    int p_ovf = counts_exceed_hw(&c->abi, cip, cvp);
    int r_ovf = !is_tail && counts_exceed_hw(&c->abi, cir, cvr);
    if (p_ovf || r_ovf) {
        c->need_c_call = 1;
    }
}

static uint32_t resolve_direct_call_sig(IpraCtx* c, uint64_t target) {
    if (ipra_overrun(c) || target >= c->m->func_count) {
        c->failed = 1;
        return 0;
    }
    Eir2FuncEntry cfe;
    memcpy(&cfe, c->m->ftab + (size_t)target * sizeof(Eir2FuncEntry), sizeof(cfe));
    add_call_edge(c, (uint32_t)target);
    return cfe.sig_idx;
}

static void scan_fmt_call_runtime(IpraCtx* c, uint8_t flags) {
    const Eir2IntrinsicSig* isig = eir2_intrinsic_sig(eir2_jit_cur_uleb(&c->ci));
    if (ipra_overrun(c) || !isig) {
        c->failed = 1;
        return;
    }
    scan_typed_call_body(c, isig->param_types, isig->param_count, isig->ret_types, isig->ret_count, 0, 0, flags);
    c->need_c_call = 1;
}

static void scan_fmt_call(IpraCtx* c, Eir2Op op) {
    Eir2Fmt fmt = eir2_op_fmt(op);
    if (fmt == EIR2_FMT_CALL_MATH) {
        scan_fmt_call_math(c, op);
        return;
    }
    uint8_t flags = eir2_jit_cur_u8(&c->co);
    if (fmt == EIR2_FMT_CALL_RUNTIME) {
        scan_fmt_call_runtime(c, flags);
        return;
    }
    int is_tail = (fmt == EIR2_FMT_TAIL_CALL || fmt == EIR2_FMT_TAIL_CALL_INDIRECT);
    int is_ind = (fmt == EIR2_FMT_CALL_INDIRECT || fmt == EIR2_FMT_TAIL_CALL_INDIRECT);
    uint64_t primary = eir2_jit_cur_uleb(&c->ci);
    uint64_t sig_idx = is_ind ? eir2_jit_cur_uleb(&c->ci) : resolve_direct_call_sig(c, primary);
    if (is_ind) {
        add_icall_edges(c, primary);
    }
    if (!ipra_overrun(c)) {
        scan_sig_call(c, sig_idx, is_tail, is_ind, flags);
    }
}

static void scan_fmt_shuffle(IpraCtx* c, Eir2Op op) {
    (void)op;
    Eir2Type rty = (Eir2Type)(eir2_jit_cur_u8(&c->co) & 0x0fu);
    uint8_t flags = eir2_jit_cur_u8(&c->co);
    mark_def(c, EIR2_RC_VEC, eir2_jit_cur_slot(&c->cr));
    if (flags & EIR2_SHUF_SRC0_IMM) {
        (void)eir2_jit_cur_uleb(&c->ci);
    } else {
        (void)eir2_jit_cur_slot(&c->cr);
    }
    if (flags & EIR2_SHUF_HAS_SRC1) {
        if (flags & EIR2_SHUF_SRC1_IMM) {
            (void)eir2_jit_cur_uleb(&c->ci);
        } else {
            (void)eir2_jit_cur_slot(&c->cr);
        }
    }
    uint64_t nlanes = eir2_jit_cur_uleb(&c->ci);
    if (ipra_overrun(c) || nlanes != eir2_vec_lanes(rty)) {
        c->failed = 1;
        return;
    }
    for (uint64_t l = 0; l < nlanes && !ipra_overrun(c); l++) {
        (void)eir2_jit_cur_uleb(&c->ci);
    }
}

static void scan_fmt_insertelt(IpraCtx* c, Eir2Op op) {
    (void)op;
    uint8_t tb = eir2_jit_cur_u8(&c->co);
    Eir2Type ety = (Eir2Type)(tb >> 4);
    uint8_t flags = eir2_jit_cur_u8(&c->co);
    mark_def(c, EIR2_RC_VEC, eir2_jit_cur_slot(&c->cr));
    if (flags & EIR2_INS_BASE_IMM) {
        (void)eir2_jit_cur_uleb(&c->ci);
    } else if (!(flags & (EIR2_INS_BASE_ZERO | EIR2_INS_BASE_POISON))) {
        (void)eir2_jit_cur_slot(&c->cr);
    }
    (void)eir2_jit_cur_uleb(&c->ci); /* lane */
    if (flags & EIR2_INS_ELT_IMM) {
        skip_imm(c, ety);
    } else {
        (void)eir2_jit_cur_slot(&c->cr);
    }
}

static void scan_fmt_extractelt(IpraCtx* c, Eir2Op op) {
    (void)op;
    Eir2Type ety = (Eir2Type)(eir2_jit_cur_u8(&c->co) & 0x0fu);
    mark_def(c, eir2_type_class(ety), eir2_jit_cur_slot(&c->cr));
    (void)eir2_jit_cur_slot(&c->cr);
    (void)eir2_jit_cur_uleb(&c->ci);
}

typedef void (*IpraFmtFn)(IpraCtx* c, Eir2Op op);

static const IpraFmtFn s_ipra_fmt_fns[] = {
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
    [EIR2_FMT_MOV_IMM] = scan_fmt_mov_imm,
    [EIR2_FMT_PCOPY] = scan_fmt_pcopy,
    [EIR2_FMT_CALL_MATH] = scan_fmt_call,
    [EIR2_FMT_CALL_RUNTIME] = scan_fmt_call,
    [EIR2_FMT_CALL_INTERNAL] = scan_fmt_call,
    [EIR2_FMT_TAIL_CALL] = scan_fmt_call,
    [EIR2_FMT_CALL_INDIRECT] = scan_fmt_call,
    [EIR2_FMT_TAIL_CALL_INDIRECT] = scan_fmt_call,
    [EIR2_FMT_SHUFFLE] = scan_fmt_shuffle,
    [EIR2_FMT_INSERTELT] = scan_fmt_insertelt,
    [EIR2_FMT_EXTRACTELT] = scan_fmt_extractelt,
};

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int scan_one_block(IpraCtx* c) {
    for (;;) {
        uint8_t opb = eir2_jit_cur_u8(&c->co);
        if (ipra_overrun(c) || opb >= EIR2_OP_COUNT) {
            c->failed = 1;
            return -1;
        }
        Eir2Op op = (Eir2Op)opb;
        s_ipra_fmt_fns[eir2_op_fmt(op)](c, op);
        if (ipra_overrun(c)) {
            return -1;
        }
        if (eir2_op_is_terminator(op)) {
            return 0;
        }
    }
}

static void mark_remapped_param_defs(IpraCtx* c, unsigned nip, unsigned nvp) {
    if (!c->cur_ra) {
        return;
    }
    for (unsigned p = 0; p < nip && p < c->cur_ra->int_slot_count; p++) {
        if (c->cur_ra->int_loc[p] != p) {
            c->def_i |= slot_bit(c->cur_ra->int_loc[p], c->abi.nint_reg);
        }
    }
    for (unsigned p = 0; p < nvp && p < c->cur_ra->vec_slot_count; p++) {
        if (c->cur_ra->vec_loc[p] != p) {
            c->def_v |= slot_bit(c->cur_ra->vec_loc[p], c->abi.nvec_reg);
        }
    }
}

static void finalize_func_clobber(const Eir2JitIpraAbi* abi, uint64_t def_i, uint64_t def_v, int need_c_call,
                                  Eir2JitFuncClobber* fc) {
    uint64_t def_vs = def_v;
    if (need_c_call) {
        def_i |= abi->c_call_int_mask;
        def_v |= abi->c_call_vec_mask;
        def_vs |= abi->c_call_vec_scalar_mask ? abi->c_call_vec_scalar_mask : abi->c_call_vec_mask;
    }
    uint64_t all_v = low_hw_mask(abi->nvec_reg, abi->nvec_reg);
    fc->int_clobber = def_i & low_hw_mask(abi->nint_reg, abi->nint_reg);
    fc->vec_clobber = def_v & all_v;
    fc->vec_scalar_clobber = def_vs & all_v;
}

static int scan_one_function(IpraCtx* c, uint32_t fi, Eir2JitFuncClobber* fc) {
    Eir2FuncEntry fe;
    memcpy(&fe, c->m->ftab + (size_t)fi * sizeof(Eir2FuncEntry), sizeof(fe));
    if (fe.sig_idx >= c->m->sig_count) {
        return -1;
    }
    load_sig(c->m, fe.sig_idx, &c->cur_sig);
    if (c->cur_sig.param_count > EIR2_MAX_PARAMS || c->cur_sig.ret_count > EIR2_MAX_RETURNS) {
        return -1;
    }

    unsigned nip = 0, nvp = 0, nir = 0, nvr = 0;
    count_sig_classes(c->m, &c->cur_sig, &nip, &nvp, &nir, &nvr);

    c->cur_fi = fi;
    c->cur_ra = (c->ra && fi < c->ra->func_count) ? &c->ra->funcs[fi] : NULL;
    c->fn_edges[fi].edge_start = (uint32_t)c->edge_len;
    c->fn_edges[fi].edge_count = 0;
    c->def_i = low_hw_mask(nir, c->abi.nint_reg);
    c->def_v = low_hw_mask(nvr, c->abi.nvec_reg);
    mark_remapped_param_defs(c, nip, nvp);
    c->need_c_call = counts_exceed_hw(&c->abi, nip, nvp) || counts_exceed_hw(&c->abi, nir, nvr);

    eir2_jit_cur_init(&c->co, c->m->ops, fe.ops_off, fe.ops_len);
    eir2_jit_cur_init(&c->cr, c->m->regs, fe.regs_off, fe.regs_len);
    eir2_jit_cur_init(&c->ci, c->m->imms, fe.imms_off, fe.imms_len);

    for (uint32_t bi = 0; bi < fe.bb_count; bi++) {
        if (scan_one_block(c) < 0) {
            return -1;
        }
    }
    finalize_func_clobber(&c->abi, c->def_i, c->def_v, c->need_c_call, fc);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int propagate_one_func(const IpraCtx* c, Eir2JitFuncClobber* funcs, uint32_t f) {
    const Eir2JitCfgBlock* fe = &c->fn_edges[f];
    uint64_t ci = funcs[f].int_clobber;
    uint64_t cv = funcs[f].vec_clobber;
    uint64_t cvs = funcs[f].vec_scalar_clobber;
    for (uint32_t e = 0; e < fe->edge_count; e++) {
        uint32_t callee = c->edges[fe->edge_start + e];
        ci |= funcs[callee].int_clobber;
        cv |= funcs[callee].vec_clobber;
        cvs |= funcs[callee].vec_scalar_clobber;
    }
    if (ci == funcs[f].int_clobber && cv == funcs[f].vec_clobber && cvs == funcs[f].vec_scalar_clobber) {
        return 0;
    }
    funcs[f].int_clobber = ci;
    funcs[f].vec_clobber = cv;
    funcs[f].vec_scalar_clobber = cvs;
    return 1;
}

static const uint32_t* resolve_call_order(const IpraCtx* c, uint32_t func_count, uint32_t** out_owned) {
    *out_owned = NULL;
    if (c->ra && c->ra->call_order && c->ra->func_count == func_count) {
        return c->ra->call_order;
    }
    uint32_t* buf = (uint32_t*)malloc(func_count * sizeof(uint32_t));
    if (!buf || eir2_jit_compute_postorder(c->fn_edges, func_count, c->edges, c->m->entry_func, buf) < 0) {
        free(buf);
        return NULL;
    }
    *out_owned = buf;
    return buf;
}

static int propagate_call_graph(const IpraCtx* c, Eir2JitFuncClobber* funcs, uint32_t func_count) {
    uint32_t* own_order = NULL;
    const uint32_t* order = resolve_call_order(c, func_count, &own_order);
    if (!order) {
        return -1;
    }
    int changed = 1;
    while (changed) {
        changed = 0;
        for (uint32_t idx = 0; idx < func_count; idx++) {
            changed |= propagate_one_func(c, funcs, order[idx]);
        }
    }
    free(own_order);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void apply_extra_clobbers(Eir2JitFuncClobber* funcs, uint32_t count, const Eir2JitFuncClobber* extra) {
    if (!extra) {
        return;
    }
    for (uint32_t fi = 0; fi < count; fi++) {
        funcs[fi].int_clobber |= extra[fi].int_clobber;
        funcs[fi].vec_clobber |= extra[fi].vec_clobber;
        funcs[fi].vec_scalar_clobber
            |= extra[fi].vec_scalar_clobber ? extra[fi].vec_scalar_clobber : extra[fi].vec_clobber;
    }
}

static int ipra_can_use_ra_summary(const Eir2Module* m, const Eir2JitIpraAbi* abi, const Eir2JitModuleRegalloc* ra) {
    if (!ra || !ra->funcs || !ra->cg_nodes) {
        return 0;
    }
    if (ra->func_count != m->func_count || ra->inline_math_caps != abi->inline_math_caps) {
        return 0;
    }
    return ra->nint_reg == abi->nint_reg && ra->nvec_reg == abi->nvec_reg;
}

static void populate_ipra_from_ra(const Eir2JitIpraAbi* abi, const Eir2JitModuleRegalloc* ra,
                                  Eir2JitFuncClobber* funcs) {
    for (uint32_t fi = 0; fi < ra->func_count; fi++) {
        finalize_func_clobber(abi, ra->funcs[fi].ipra_int_local, ra->funcs[fi].ipra_vec_local,
                              ra->funcs[fi].ipra_need_c_call, &funcs[fi]);
    }
}

static int scan_all_ipra_funcs(IpraCtx* c, Eir2JitFuncClobber* funcs) {
    c->fn_edges = (Eir2JitCfgBlock*)calloc(c->m->func_count, sizeof(Eir2JitCfgBlock));
    if (!c->fn_edges) {
        return -1;
    }
    for (uint32_t fi = 0; fi < c->m->func_count; fi++) {
        if (scan_one_function(c, fi, &funcs[fi]) < 0) {
            return -1;
        }
    }
    return 0;
}

int eir2_jit_compute_ipra(const Eir2Module* m, const Eir2JitIpraAbi* abi, const Eir2JitModuleRegalloc* ra,
                          const Eir2JitFuncClobber* extra_clobbers, Eir2JitIpra* out) {
    memset(out, 0, sizeof(*out));
    if (!m || !abi || m->func_count == 0) {
        return -1;
    }
    Eir2JitFuncClobber* funcs = (Eir2JitFuncClobber*)calloc(m->func_count, sizeof(Eir2JitFuncClobber));
    if (!funcs) {
        return -1;
    }

    IpraCtx c = { 0 };
    c.m = m;
    c.abi = *abi;
    c.ra = ra;

    int own_cg = !ipra_can_use_ra_summary(m, abi, ra);
    int rc = 0;
    if (own_cg) {
        rc = scan_all_ipra_funcs(&c, funcs);
    } else {
        populate_ipra_from_ra(abi, ra, funcs);
        c.fn_edges = ra->cg_nodes;
        c.edges = ra->cg_edges;
    }
    if (rc == 0) {
        apply_extra_clobbers(funcs, m->func_count, extra_clobbers);
        rc = propagate_call_graph(&c, funcs, m->func_count);
    }
    if (own_cg) {
        free(c.edges);
        free(c.fn_edges);
    }
    if (rc == 0) {
        out->funcs = funcs;
        out->func_count = m->func_count;
    } else {
        free(funcs);
    }
    return rc;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir2_jit_ipra_free(Eir2JitIpra* ipra) {
    if (!ipra) {
        return;
    }
    free(ipra->funcs);
    ipra->funcs = NULL;
    ipra->func_count = 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int icall_query_valid(const Eir2Module* m, const Eir2JitIpra* ipra, uint32_t table_idx) {
    if (!m || !ipra || !ipra->funcs) {
        return 0;
    }
    return table_idx < m->icall_table_count;
}

static void write_clobber_out(uint64_t ci, uint64_t cv, uint64_t cvs, uint64_t* out_int, uint64_t* out_vec,
                              uint64_t* out_vec_scalar) {
    *out_int = ci;
    *out_vec = cv;
    if (out_vec_scalar) {
        *out_vec_scalar = cvs;
    }
}

void eir2_jit_ipra_icall_clobber(const Eir2Module* m, const Eir2JitIpra* ipra, uint32_t table_idx, uint64_t* out_int,
                                 uint64_t* out_vec, uint64_t* out_vec_scalar) {
    uint64_t ci = 0, cv = 0, cvs = 0;
    if (!icall_query_valid(m, ipra, table_idx)) {
        write_clobber_out(~UINT64_C(0), ~UINT64_C(0), ~UINT64_C(0), out_int, out_vec, out_vec_scalar);
        return;
    }
    Eir2IcallTableEntry te;
    memcpy(&te, m->icall_tables + (size_t)table_idx * sizeof(te), sizeof(te));
    if ((uint64_t)te.entries_off + te.entry_count > m->icall_entry_count) {
        write_clobber_out(~UINT64_C(0), ~UINT64_C(0), ~UINT64_C(0), out_int, out_vec, out_vec_scalar);
        return;
    }
    for (uint32_t i = 0; i < te.entry_count; i++) {
        uint32_t target = m->icall_entries[te.entries_off + i];
        if (target >= ipra->func_count) {
            write_clobber_out(~UINT64_C(0), ~UINT64_C(0), ~UINT64_C(0), out_int, out_vec, out_vec_scalar);
            return;
        }
        ci |= ipra->funcs[target].int_clobber;
        cv |= ipra->funcs[target].vec_clobber;
        cvs |= ipra->funcs[target].vec_scalar_clobber;
    }
    write_clobber_out(ci, cv, cvs, out_int, out_vec, out_vec_scalar);
}
