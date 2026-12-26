// ember_eir_jit_ipra.c — whole-module inter-procedural register allocation
// (clobber mask) analysis for the EIR JIT backends.
//
// Computes, for each function in an EirModule, the exact bitmasks of hardware
// INT and VEC slots that calling the function may transitively modify (via
// local defs, RET/call marshaling, C ABI callouts, and transitive callees).
// Callers intersect their call-site live masks with the callee's clobber mask
// so caller-saved spills/restores only touch registers the callee can modify.

#include "ember_eir_jit_rt.h"

#include <stdlib.h>
#include <string.h>

#define EIR_IPRA_MAX_EDGES 524288u

typedef struct {
    const EirModule* m;
    EirJitIpraAbi abi;
    EirJitCur co;
    EirJitCur cr;
    EirJitCur ci;
    uint64_t def_i;
    uint64_t def_v;
    int need_c_call;
    uint32_t* edges;
    size_t edge_len;
    size_t edge_cap;
    EirJitCfgBlock* fn_edges;
    uint32_t cur_fi;
    EirSigEntry cur_sig;
    const EirJitModuleRegalloc* ra;
    const EirJitFuncRegalloc* cur_ra;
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

static inline unsigned map_ipra_slot(const IpraCtx* c, EirRegClass cls, unsigned slot) {
    if (!c->cur_ra) {
        return slot;
    }
    if (cls == EIR_RC_VEC) {
        return (slot < c->cur_ra->vec_slot_count) ? c->cur_ra->vec_loc[slot] : c->abi.nvec_reg;
    }
    if (cls == EIR_RC_INT) {
        return (slot < c->cur_ra->int_slot_count) ? c->cur_ra->int_loc[slot] : c->abi.nint_reg;
    }
    return slot;
}

static inline void mark_def(IpraCtx* c, EirRegClass cls, unsigned slot) {
    unsigned p = map_ipra_slot(c, cls, slot);
    if (cls == EIR_RC_VEC) {
        c->def_v |= slot_bit(p, c->abi.nvec_reg);
    } else if (cls == EIR_RC_INT) {
        c->def_i |= slot_bit(p, c->abi.nint_reg);
    }
}

static inline int ipra_overrun(const IpraCtx* c) {
    return c->failed || c->co.overrun != EIR_STREAM_OK || c->cr.overrun != EIR_STREAM_OK
           || c->ci.overrun != EIR_STREAM_OK;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void skip_imm(IpraCtx* c, EirType ty) {
    if (eir_type_is_vec(ty) || ty == EIR_T_F32 || ty == EIR_T_F64) {
        (void)eir_jit_cur_uleb(&c->ci);
    } else {
        (void)eir_jit_cur_sleb(&c->ci);
    }
}

static void load_sig(const EirModule* m, uint32_t si, EirSigEntry* out) {
    memcpy(out, m->sig_table + (size_t)si * sizeof(EirSigEntry), sizeof(EirSigEntry));
}

static void count_type_list(const uint8_t* types, unsigned count, unsigned* out_int, unsigned* out_vec) {
    unsigned ni = 0, nv = 0;
    for (unsigned i = 0; i < count; i++) {
        int is_vec = (eir_type_class((EirType)types[i]) == EIR_RC_VEC);
        ni += (unsigned)(!is_vec);
        nv += (unsigned)is_vec;
    }
    *out_int = ni;
    *out_vec = nv;
}

static void count_sig_classes(const EirModule* m, const EirSigEntry* se, unsigned* out_ip, unsigned* out_vp,
                              unsigned* out_ir, unsigned* out_vr) {
    const uint8_t* base = m->sig_types + se->types_off;
    count_type_list(base, se->param_count, out_ip, out_vp);
    count_type_list(base + se->param_count, se->ret_count, out_ir, out_vr);
}

static int counts_exceed_hw(const EirJitIpraAbi* abi, unsigned n_int, unsigned n_vec) {
    return n_int > abi->nint_reg || n_vec > abi->nvec_reg;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void add_call_edge(IpraCtx* c, uint32_t callee) {
    if (ipra_overrun(c) || callee >= c->m->func_count || c->edge_len >= EIR_IPRA_MAX_EDGES) {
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
    EirIcallTableEntry te;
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

static void scan_fmt_val(IpraCtx* c, EirOp op) {
    (void)op;
    uint8_t tb = eir_jit_cur_u8(&c->co);
    EirType rty = (EirType)(tb & 0x0fu);
    EirType aux = (EirType)(tb >> 4);
    uint8_t nsrcf = eir_jit_cur_u8(&c->co);
    unsigned nsrc = nsrcf & EIR_VAL_NSRC_MASK;
    uint8_t immmask = (nsrcf & EIR_VAL_HAS_IMM) ? eir_jit_cur_u8(&c->co) : 0;
    mark_def(c, eir_type_class(rty), eir_jit_cur_slot(&c->cr));
    for (unsigned k = 0; k < nsrc; k++) {
        if ((immmask >> k) & 1u) {
            skip_imm(c, aux);
        } else {
            (void)eir_jit_cur_slot(&c->cr);
        }
    }
}

static void scan_mem_addr(IpraCtx* c, uint8_t flags) {
    if (flags & EIR_MEM_HAS_BASE) {
        (void)eir_jit_cur_slot(&c->cr);
    }
    if (flags & EIR_MEM_HAS_INDEX) {
        (void)eir_jit_cur_slot(&c->cr);
    }
    (void)eir_jit_cur_sleb(&c->ci);
}

static void scan_fmt_load(IpraCtx* c, EirOp op) {
    (void)op;
    EirType rty = (EirType)(eir_jit_cur_u8(&c->co) & 0x0fu);
    uint8_t flags = eir_jit_cur_u8(&c->co);
    mark_def(c, eir_type_class(rty), eir_jit_cur_slot(&c->cr));
    scan_mem_addr(c, flags);
}

static void scan_fmt_store(IpraCtx* c, EirOp op) {
    (void)op;
    EirType vty = (EirType)(eir_jit_cur_u8(&c->co) & 0x0fu);
    uint8_t flags = eir_jit_cur_u8(&c->co);
    if (!(flags & EIR_STORE_VAL_IMM)) {
        (void)eir_jit_cur_slot(&c->cr);
    }
    scan_mem_addr(c, flags);
    if (flags & EIR_STORE_VAL_IMM) {
        skip_imm(c, vty);
    }
}

static void scan_fmt_memset(IpraCtx* c, EirOp op) {
    (void)op;
    scan_mem_addr(c, eir_jit_cur_u8(&c->co));
    (void)eir_jit_cur_sleb(&c->ci);
    (void)eir_jit_cur_uleb(&c->ci);
}

static void scan_fmt_alloca(IpraCtx* c, EirOp op) {
    (void)op;
    mark_def(c, EIR_RC_INT, eir_jit_cur_slot(&c->cr));
    (void)eir_jit_cur_uleb(&c->ci);
    (void)eir_jit_cur_uleb(&c->ci);
    /* Prologue calls eir_jit_alloca_state() when any ALLOCA is present. */
    c->need_c_call = 1;
}

static void scan_fmt_cmp_common(IpraCtx* c, int is_brcmp) {
    uint8_t tb = eir_jit_cur_u8(&c->co);
    EirType rty = is_brcmp ? EIR_T_VOID : (EirType)(tb & 0x0fu);
    EirType oty = is_brcmp ? (EirType)(tb & 0x0fu) : (EirType)(tb >> 4);
    (void)eir_jit_cur_u8(&c->co); /* pred */
    uint8_t flags = eir_jit_cur_u8(&c->co);
    if (!is_brcmp) {
        mark_def(c, eir_type_class(rty), eir_jit_cur_slot(&c->cr));
    }
    (void)eir_jit_cur_slot(&c->cr);
    if (flags & EIR_CMP_B_IMM) {
        skip_imm(c, oty);
    } else {
        (void)eir_jit_cur_slot(&c->cr);
    }
    if (is_brcmp) {
        (void)eir_jit_cur_uleb(&c->ci);
        (void)eir_jit_cur_uleb(&c->ci);
    }
}

static void scan_fmt_cmp(IpraCtx* c, EirOp op) {
    (void)op;
    scan_fmt_cmp_common(c, 0);
}

static void scan_fmt_brcmp(IpraCtx* c, EirOp op) {
    (void)op;
    scan_fmt_cmp_common(c, 1);
}

static void scan_fmt_br(IpraCtx* c, EirOp op) {
    (void)op;
    (void)eir_jit_cur_uleb(&c->ci);
}

static void scan_fmt_br_cond(IpraCtx* c, EirOp op) {
    (void)op;
    (void)eir_jit_cur_slot(&c->cr);
    (void)eir_jit_cur_uleb(&c->ci);
    (void)eir_jit_cur_uleb(&c->ci);
}

static void scan_fmt_switch(IpraCtx* c, EirOp op) {
    (void)op;
    (void)eir_jit_cur_u8(&c->co);
    (void)eir_jit_cur_slot(&c->cr);
    uint64_t ncases = eir_jit_cur_uleb(&c->ci);
    if (ipra_overrun(c) || ncases >= EIR_IPRA_MAX_EDGES) {
        c->failed = 1;
        return;
    }
    (void)eir_jit_cur_uleb(&c->ci); /* default target */
    for (uint64_t k = 0; k < ncases && !ipra_overrun(c); k++) {
        (void)eir_jit_cur_sleb(&c->ci);
        (void)eir_jit_cur_uleb(&c->ci);
    }
}

static void scan_fmt_ret(IpraCtx* c, EirOp op) {
    (void)op;
    unsigned nret = c->cur_sig.ret_count;
    if (nret == 0) {
        return;
    }
    uint8_t flags = eir_jit_cur_u8(&c->co);
    uint8_t mask[8] = { 0 };
    eir_jit_read_immmask(&c->co, nret, (flags & EIR_RET_HAS_IMM) != 0, mask);
    const uint8_t* rtypes = c->m->sig_types + c->cur_sig.types_off + c->cur_sig.param_count;
    for (unsigned i = 0; i < nret; i++) {
        EirType rt = (EirType)rtypes[i];
        if (eir_jit_mask_bit(mask, i)) {
            skip_imm(c, rt);
        } else {
            (void)eir_jit_cur_slot(&c->cr);
        }
    }
}

static void scan_fmt_nullary(IpraCtx* c, EirOp op) {
    (void)c;
    (void)op;
}

static void scan_fmt_mov(IpraCtx* c, EirOp op) {
    (void)op;
    EirRegClass cls = eir_type_class((EirType)(eir_jit_cur_u8(&c->co) & 0x0fu));
    mark_def(c, cls, eir_jit_cur_slot(&c->cr));
    (void)eir_jit_cur_slot(&c->cr);
}

static void scan_fmt_mov_imm(IpraCtx* c, EirOp op) {
    (void)op;
    EirType rty = (EirType)(eir_jit_cur_u8(&c->co) & 0x0fu);
    mark_def(c, eir_type_class(rty), eir_jit_cur_slot(&c->cr));
    skip_imm(c, rty);
}

static void scan_fmt_pcopy(IpraCtx* c, EirOp op) {
    (void)op;
    uint64_t n = eir_jit_cur_uleb(&c->ci);
    if (ipra_overrun(c) || n == 0 || n > EIR_MAX_PCOPY_MOVES) {
        c->failed = 1;
        return;
    }
    for (uint64_t k = 0; k < n && !ipra_overrun(c); k++) {
        uint8_t desc = eir_jit_cur_u8(&c->co);
        EirType mt = (EirType)(desc & 0x0fu);
        mark_def(c, eir_type_class(mt), eir_jit_cur_slot(&c->cr));
        if (desc & EIR_PCOPY_IS_IMM) {
            skip_imm(c, mt);
        } else {
            (void)eir_jit_cur_slot(&c->cr);
        }
    }
}

static void scan_fmt_call_math(IpraCtx* c, EirOp op) {
    (void)op;
    uint8_t callee = eir_jit_cur_u8(&c->co);
    EirType rty = (EirType)(eir_jit_cur_u8(&c->co) & 0x0fu);
    uint8_t nsrcf = eir_jit_cur_u8(&c->co);
    unsigned nsrc = nsrcf & EIR_VAL_NSRC_MASK;
    uint8_t immmask = (nsrcf & EIR_VAL_HAS_IMM) ? eir_jit_cur_u8(&c->co) : 0;
    mark_def(c, EIR_RC_VEC, eir_jit_cur_slot(&c->cr));
    int arg1_pm_one = 0;
    for (unsigned k = 0; k < nsrc; k++) {
        if ((immmask >> k) & 1u) {
            if (k == 1u && rty == EIR_T_F64) {
                uint64_t idx = eir_jit_cur_uleb(&c->ci);
                arg1_pm_one = !ipra_overrun(c) && eir_jit_f64_pool_is_pm_one(c->m, idx);
            } else {
                skip_imm(c, rty);
            }
        } else {
            (void)eir_jit_cur_slot(&c->cr);
        }
    }
    if (!eir_jit_call_math_is_inlined(c->abi.inline_math_caps, callee, rty, nsrc, arg1_pm_one)) {
        c->need_c_call = 1;
    }
}

static void scan_call_ret_defs(IpraCtx* c, const EirType* rtypes, unsigned nret) {
    for (unsigned i = 0; i < nret; i++) {
        mark_def(c, eir_type_class(rtypes[i]), eir_jit_cur_slot(&c->cr));
    }
}

static void scan_call_params(IpraCtx* c, const EirType* ptypes, unsigned nparam, const uint8_t mask[8]) {
    for (unsigned i = 0; i < nparam; i++) {
        if (eir_jit_mask_bit(mask, i)) {
            skip_imm(c, ptypes[i]);
        } else {
            (void)eir_jit_cur_slot(&c->cr);
        }
    }
}

static void scan_typed_call_body(IpraCtx* c, const EirType* ptypes, unsigned nparam, const EirType* rtypes,
                                 unsigned nret, int is_tail, int is_indirect, uint8_t flags) {
    uint8_t mask[8] = { 0 };
    eir_jit_read_immmask(&c->co, nparam, (flags & EIR_CALL_HAS_IMM) != 0, mask);
    if (!is_tail) {
        scan_call_ret_defs(c, rtypes, nret);
    }
    if (is_indirect) {
        (void)eir_jit_cur_slot(&c->cr);
    }
    scan_call_params(c, ptypes, nparam, mask);
}

static void scan_sig_call(IpraCtx* c, uint64_t sig_idx, int is_tail, int is_indirect, uint8_t flags) {
    if (sig_idx >= c->m->sig_count) {
        c->failed = 1;
        return;
    }
    EirSigEntry se;
    load_sig(c->m, (uint32_t)sig_idx, &se);
    if (se.param_count > EIR_MAX_PARAMS || se.ret_count > EIR_MAX_RETURNS) {
        c->failed = 1;
        return;
    }
    EirType ptypes[EIR_MAX_PARAMS] = { 0 };
    EirType rtypes[EIR_MAX_RETURNS] = { 0 };
    for (unsigned i = 0; i < se.param_count; i++) {
        ptypes[i] = (EirType)c->m->sig_types[se.types_off + i];
    }
    for (unsigned i = 0; i < se.ret_count; i++) {
        rtypes[i] = (EirType)c->m->sig_types[se.types_off + se.param_count + i];
    }
    scan_typed_call_body(c, ptypes, se.param_count, rtypes, se.ret_count, is_tail, is_indirect, flags);

    unsigned cip = 0, cvp = 0, cir = 0, cvr = 0;
    count_sig_classes(c->m, &se, &cip, &cvp, &cir, &cvr);
    /* Caller marshals callee args into hardware slots 0..cip-1 / 0..cvp-1. */
    c->def_i |= low_hw_mask(cip, c->abi.nint_reg);
    c->def_v |= low_hw_mask(cvp, c->abi.nvec_reg);
    /* Overflow args/returns trigger need_xfer -> eir_jit_xfer_buf() in prologue. */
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
    EirFuncEntry cfe;
    memcpy(&cfe, c->m->ftab + (size_t)target * sizeof(EirFuncEntry), sizeof(cfe));
    add_call_edge(c, (uint32_t)target);
    return cfe.sig_idx;
}

static void scan_fmt_call_runtime(IpraCtx* c, uint8_t flags) {
    const EirIntrinsicSig* isig = eir_intrinsic_sig(eir_jit_cur_uleb(&c->ci));
    if (ipra_overrun(c) || !isig) {
        c->failed = 1;
        return;
    }
    scan_typed_call_body(c, isig->param_types, isig->param_count, isig->ret_types, isig->ret_count, 0, 0, flags);
    c->need_c_call = 1;
}

static void scan_fmt_call(IpraCtx* c, EirOp op) {
    EirFmt fmt = eir_op_fmt(op);
    if (fmt == EIR_FMT_CALL_MATH) {
        scan_fmt_call_math(c, op);
        return;
    }
    uint8_t flags = eir_jit_cur_u8(&c->co);
    if (fmt == EIR_FMT_CALL_RUNTIME) {
        scan_fmt_call_runtime(c, flags);
        return;
    }
    int is_tail = (fmt == EIR_FMT_TAIL_CALL || fmt == EIR_FMT_TAIL_CALL_INDIRECT);
    int is_ind = (fmt == EIR_FMT_CALL_INDIRECT || fmt == EIR_FMT_TAIL_CALL_INDIRECT);
    uint64_t primary = eir_jit_cur_uleb(&c->ci);
    uint64_t sig_idx = is_ind ? eir_jit_cur_uleb(&c->ci) : resolve_direct_call_sig(c, primary);
    if (is_ind) {
        add_icall_edges(c, primary);
    }
    if (!ipra_overrun(c)) {
        scan_sig_call(c, sig_idx, is_tail, is_ind, flags);
    }
}

static void scan_fmt_shuffle(IpraCtx* c, EirOp op) {
    (void)op;
    EirType rty = (EirType)(eir_jit_cur_u8(&c->co) & 0x0fu);
    uint8_t flags = eir_jit_cur_u8(&c->co);
    mark_def(c, EIR_RC_VEC, eir_jit_cur_slot(&c->cr));
    if (flags & EIR_SHUF_SRC0_IMM) {
        (void)eir_jit_cur_uleb(&c->ci);
    } else {
        (void)eir_jit_cur_slot(&c->cr);
    }
    if (flags & EIR_SHUF_HAS_SRC1) {
        if (flags & EIR_SHUF_SRC1_IMM) {
            (void)eir_jit_cur_uleb(&c->ci);
        } else {
            (void)eir_jit_cur_slot(&c->cr);
        }
    }
    uint64_t nlanes = eir_jit_cur_uleb(&c->ci);
    if (ipra_overrun(c) || nlanes != eir_vec_lanes(rty)) {
        c->failed = 1;
        return;
    }
    for (uint64_t l = 0; l < nlanes && !ipra_overrun(c); l++) {
        (void)eir_jit_cur_uleb(&c->ci);
    }
}

static void scan_fmt_insertelt(IpraCtx* c, EirOp op) {
    (void)op;
    uint8_t tb = eir_jit_cur_u8(&c->co);
    EirType ety = (EirType)(tb >> 4);
    uint8_t flags = eir_jit_cur_u8(&c->co);
    mark_def(c, EIR_RC_VEC, eir_jit_cur_slot(&c->cr));
    if (flags & EIR_INS_BASE_IMM) {
        (void)eir_jit_cur_uleb(&c->ci);
    } else if (!(flags & (EIR_INS_BASE_ZERO | EIR_INS_BASE_POISON))) {
        (void)eir_jit_cur_slot(&c->cr);
    }
    (void)eir_jit_cur_uleb(&c->ci); /* lane */
    if (flags & EIR_INS_ELT_IMM) {
        skip_imm(c, ety);
    } else {
        (void)eir_jit_cur_slot(&c->cr);
    }
}

static void scan_fmt_extractelt(IpraCtx* c, EirOp op) {
    (void)op;
    EirType ety = (EirType)(eir_jit_cur_u8(&c->co) & 0x0fu);
    mark_def(c, eir_type_class(ety), eir_jit_cur_slot(&c->cr));
    (void)eir_jit_cur_slot(&c->cr);
    (void)eir_jit_cur_uleb(&c->ci);
}

typedef void (*IpraFmtFn)(IpraCtx* c, EirOp op);

static const IpraFmtFn s_ipra_fmt_fns[] = {
    [EIR_FMT_VAL] = scan_fmt_val,
    [EIR_FMT_LOAD] = scan_fmt_load,
    [EIR_FMT_STORE] = scan_fmt_store,
    [EIR_FMT_MEMSET] = scan_fmt_memset,
    [EIR_FMT_ALLOCA] = scan_fmt_alloca,
    [EIR_FMT_CMP] = scan_fmt_cmp,
    [EIR_FMT_BR] = scan_fmt_br,
    [EIR_FMT_BR_COND] = scan_fmt_br_cond,
    [EIR_FMT_BR_CMP] = scan_fmt_brcmp,
    [EIR_FMT_SWITCH] = scan_fmt_switch,
    [EIR_FMT_RET] = scan_fmt_ret,
    [EIR_FMT_NULLARY] = scan_fmt_nullary,
    [EIR_FMT_MOV] = scan_fmt_mov,
    [EIR_FMT_MOV_IMM] = scan_fmt_mov_imm,
    [EIR_FMT_PCOPY] = scan_fmt_pcopy,
    [EIR_FMT_CALL_MATH] = scan_fmt_call,
    [EIR_FMT_CALL_RUNTIME] = scan_fmt_call,
    [EIR_FMT_CALL_INTERNAL] = scan_fmt_call,
    [EIR_FMT_TAIL_CALL] = scan_fmt_call,
    [EIR_FMT_CALL_INDIRECT] = scan_fmt_call,
    [EIR_FMT_TAIL_CALL_INDIRECT] = scan_fmt_call,
    [EIR_FMT_SHUFFLE] = scan_fmt_shuffle,
    [EIR_FMT_INSERTELT] = scan_fmt_insertelt,
    [EIR_FMT_EXTRACTELT] = scan_fmt_extractelt,
};

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int scan_one_block(IpraCtx* c) {
    for (;;) {
        uint8_t opb = eir_jit_cur_u8(&c->co);
        if (ipra_overrun(c) || opb >= EIR_OP_COUNT) {
            c->failed = 1;
            return -1;
        }
        EirOp op = (EirOp)opb;
        s_ipra_fmt_fns[eir_op_fmt(op)](c, op);
        if (ipra_overrun(c)) {
            return -1;
        }
        if (eir_op_is_terminator(op)) {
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

static void finalize_func_clobber(const EirJitIpraAbi* abi, uint64_t def_i, uint64_t def_v, int need_c_call,
                                  EirJitFuncClobber* fc) {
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

static int scan_one_function(IpraCtx* c, uint32_t fi, EirJitFuncClobber* fc) {
    EirFuncEntry fe;
    memcpy(&fe, c->m->ftab + (size_t)fi * sizeof(EirFuncEntry), sizeof(fe));
    if (fe.sig_idx >= c->m->sig_count) {
        return -1;
    }
    load_sig(c->m, fe.sig_idx, &c->cur_sig);
    if (c->cur_sig.param_count > EIR_MAX_PARAMS || c->cur_sig.ret_count > EIR_MAX_RETURNS) {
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

    eir_jit_cur_init(&c->co, c->m->ops, fe.ops_off, fe.ops_len);
    eir_jit_cur_init(&c->cr, c->m->regs, fe.regs_off, fe.regs_len);
    eir_jit_cur_init(&c->ci, c->m->imms, fe.imms_off, fe.imms_len);

    for (uint32_t bi = 0; bi < fe.bb_count; bi++) {
        if (scan_one_block(c) < 0) {
            return -1;
        }
    }
    finalize_func_clobber(&c->abi, c->def_i, c->def_v, c->need_c_call, fc);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int propagate_one_func(const IpraCtx* c, EirJitFuncClobber* funcs, uint32_t f) {
    const EirJitCfgBlock* fe = &c->fn_edges[f];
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
    if (!buf || eir_jit_compute_postorder(c->fn_edges, func_count, c->edges, c->m->entry_func, buf) < 0) {
        free(buf);
        return NULL;
    }
    *out_owned = buf;
    return buf;
}

static int propagate_call_graph(const IpraCtx* c, EirJitFuncClobber* funcs, uint32_t func_count) {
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

static void apply_extra_clobbers(EirJitFuncClobber* funcs, uint32_t count, const EirJitFuncClobber* extra) {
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

static int ipra_can_use_ra_summary(const EirModule* m, const EirJitIpraAbi* abi, const EirJitModuleRegalloc* ra) {
    if (!ra || !ra->funcs || !ra->cg_nodes) {
        return 0;
    }
    if (ra->func_count != m->func_count || ra->inline_math_caps != abi->inline_math_caps) {
        return 0;
    }
    return ra->nint_reg == abi->nint_reg && ra->nvec_reg == abi->nvec_reg;
}

static void populate_ipra_from_ra(const EirJitIpraAbi* abi, const EirJitModuleRegalloc* ra,
                                  EirJitFuncClobber* funcs) {
    for (uint32_t fi = 0; fi < ra->func_count; fi++) {
        finalize_func_clobber(abi, ra->funcs[fi].ipra_int_local, ra->funcs[fi].ipra_vec_local,
                              ra->funcs[fi].ipra_need_c_call, &funcs[fi]);
    }
}

static int scan_all_ipra_funcs(IpraCtx* c, EirJitFuncClobber* funcs) {
    c->fn_edges = (EirJitCfgBlock*)calloc(c->m->func_count, sizeof(EirJitCfgBlock));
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

int eir_jit_compute_ipra(const EirModule* m, const EirJitIpraAbi* abi, const EirJitModuleRegalloc* ra,
                          const EirJitFuncClobber* extra_clobbers, EirJitIpra* out) {
    memset(out, 0, sizeof(*out));
    if (!m || !abi || m->func_count == 0) {
        return -1;
    }
    EirJitFuncClobber* funcs = (EirJitFuncClobber*)calloc(m->func_count, sizeof(EirJitFuncClobber));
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

void eir_jit_ipra_free(EirJitIpra* ipra) {
    if (!ipra) {
        return;
    }
    free(ipra->funcs);
    ipra->funcs = NULL;
    ipra->func_count = 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int icall_query_valid(const EirModule* m, const EirJitIpra* ipra, uint32_t table_idx) {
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

void eir_jit_ipra_icall_clobber(const EirModule* m, const EirJitIpra* ipra, uint32_t table_idx, uint64_t* out_int,
                                 uint64_t* out_vec, uint64_t* out_vec_scalar) {
    uint64_t ci = 0, cv = 0, cvs = 0;
    if (!icall_query_valid(m, ipra, table_idx)) {
        write_clobber_out(~UINT64_C(0), ~UINT64_C(0), ~UINT64_C(0), out_int, out_vec, out_vec_scalar);
        return;
    }
    EirIcallTableEntry te;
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
