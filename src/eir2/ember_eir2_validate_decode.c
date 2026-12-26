// ember_eir2_validate_decode.c — EIR v2 memory, control-flow, move, call,
// vector-lane instruction decoders and top-level instruction dispatch (pure C).
// /

#include "ember_eir2_validate_internal.h"

#include <string.h>

typedef struct {
    const Eir2Type* ptypes;
    unsigned nparam;
    const Eir2Type* rtypes;
    unsigned nret;
    int is_tail;
    int is_indirect;
} Eir2CallSigView;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_call_args(V2State* v, Eir2Streams* st, Eir2Instr* ins, const Eir2CallSigView* cs) {
    unsigned i;
    unsigned reg_i = 0;
    for (i = 0; i < cs->nparam && !v->failed; i++) {
        if (mask_bit(ins->immmask, i)) {
            ins->imms[i] = eir2_val_decode_imm(v, &st->ci, cs->ptypes[i]);
        } else {
            Eir2RegClass cls = eir2_type_class(cs->ptypes[i]);
            unsigned s = eir2_val_read_slot(v, &st->cr, cls);
            ins->srcs[reg_i++] = s;
            eir2_val_cfg_use(v, cls, s);
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_call_dsts(V2State* v, Cur2* cr, Eir2Instr* ins, const Eir2CallSigView* cs) {
    unsigned i;
    for (i = 0; i < ins->nret && !v->failed; i++) {
        ins->dsts[i] = eir2_val_read_slot(v, cr, eir2_type_class(cs->rtypes[i]));
    }
    eir2_val_check_unique_dsts(v, ins->nret, ins->dsts, cs->rtypes);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void finalize_non_tail_call(V2State* v, const Eir2Instr* ins, const Eir2CallSigView* cs) {
    unsigned i;
    for (i = 0; i < ins->nret && !v->failed; i++) {
        eir2_val_cfg_def(v, eir2_type_class(cs->rtypes[i]), ins->dsts[i]);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void copy_call_sig_types(Eir2Instr* ins, const Eir2CallSigView* cs) {
    unsigned i;
    ins->nsrc = cs->nparam;
    ins->nret = cs->is_tail ? 0u : cs->nret;
    for (i = 0; i < cs->nparam; i++) {
        ins->src_types[i] = cs->ptypes[i];
    }
    for (i = 0; i < ins->nret; i++) {
        ins->ret_types[i] = cs->rtypes[i];
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_typed_call(V2State* v, Eir2Streams* st, Eir2Instr* ins, const Eir2CallSigView* cs) {
    if (v->failed) {
        return;
    }
    copy_call_sig_types(ins, cs);
    eir2_val_read_immmask_bytes(v, &st->co, cs->nparam, (ins->flags & EIR2_CALL_HAS_IMM) != 0, ins->immmask);

    decode_call_dsts(v, &st->cr, ins, cs);
    if (cs->is_indirect && !v->failed) {
        ins->idx_slot = eir2_val_read_slot(v, &st->cr, EIR2_RC_INT);
        eir2_val_cfg_use(v, EIR2_RC_INT, ins->idx_slot);
    }

    decode_call_args(v, st, ins, cs);
    if (!cs->is_tail && !v->failed) {
        finalize_non_tail_call(v, ins, cs);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_load(V2State* v, Eir2Streams* st, Eir2Instr* ins) {
    ins->rty = eir2_val_decode_single_type(v, &st->co, "load");
    ins->flags = eir2_val_decode_flags(v, &st->co, EIR2_LOAD_FLAGS_MASK, "load");
    ins->nret = 1;
    ins->dsts[0] = eir2_val_read_slot(v, &st->cr, eir2_type_class(ins->rty));
    eir2_val_decode_mem_base(v, &st->cr, ins);
    ins->disp = eir2_v2_sleb(v, &st->ci);
    eir2_val_cfg_def(v, eir2_type_class(ins->rty), ins->dsts[0]);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_store(V2State* v, Eir2Streams* st, Eir2Instr* ins) {
    ins->rty = eir2_val_decode_single_type(v, &st->co, "store");
    ins->flags = eir2_val_decode_flags(v, &st->co, EIR2_STORE_FLAGS_MASK, "store");
    if (!(ins->flags & EIR2_STORE_VAL_IMM)) {
        ins->srcs[0] = eir2_val_read_slot(v, &st->cr, eir2_type_class(ins->rty));
        eir2_val_cfg_use(v, eir2_type_class(ins->rty), ins->srcs[0]);
    }
    eir2_val_decode_mem_base(v, &st->cr, ins);
    ins->disp = eir2_v2_sleb(v, &st->ci);
    if (ins->flags & EIR2_STORE_VAL_IMM) {
        ins->imms[0] = eir2_val_decode_imm(v, &st->ci, ins->rty);
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_memset(V2State* v, Eir2Streams* st, Eir2Instr* ins) {
    ins->flags = eir2_val_decode_flags(v, &st->co, EIR2_MEM_HAS_BASE, "memset");
    eir2_val_decode_mem_base(v, &st->cr, ins);
    ins->disp = eir2_v2_sleb(v, &st->ci);
    ins->memset_val = eir2_v2_sleb(v, &st->ci);
    ins->memset_len = eir2_v2_uleb(v, &st->ci);
    if (!v->failed && ins->memset_len > EIR2_MAX_MEMSET_LEN) {
        eir2_v2_failf(v, "memset length %llu exceeds 2 GiB top-guard bound", (unsigned long long)ins->memset_len);
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int is_valid_alloca_align(uint64_t align) {
    if (align > EIR2_MAX_ALLOCA_ALIGN) {
        return 0;
    }
    return align == 0 || (align & (align - 1u)) == 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_alloca(V2State* v, Eir2Streams* st, Eir2Instr* ins) {
    ins->nret = 1;
    ins->dsts[0] = eir2_val_read_slot(v, &st->cr, EIR2_RC_INT);
    ins->alloca_size = eir2_v2_uleb(v, &st->ci);
    ins->alloca_align = eir2_v2_uleb(v, &st->ci);
    if (!v->failed && ins->alloca_size > EIR2_MAX_ALLOCA_SIZE) {
        eir2_v2_failf(v, "alloca size %llu exceeds 1 MiB arena", (unsigned long long)ins->alloca_size);
    }
    if (!v->failed && !is_valid_alloca_align(ins->alloca_align)) {
        eir2_v2_fail(v, "alloca alignment must be 0 or power of two <= 4096");
    }
    eir2_val_cfg_def(v, EIR2_RC_INT, ins->dsts[0]);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_br(V2State* v, Eir2Streams* st, Eir2Instr* ins) {
    ins->targets[0] = eir2_v2_uleb(v, &st->ci);
    eir2_val_cfg_add_edge(v, ins->targets[0]);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_br_cond(V2State* v, Eir2Streams* st, Eir2Instr* ins) {
    ins->srcs[0] = eir2_val_read_slot(v, &st->cr, EIR2_RC_INT);
    eir2_val_cfg_use(v, EIR2_RC_INT, ins->srcs[0]);
    ins->targets[0] = eir2_v2_uleb(v, &st->ci);
    ins->targets[1] = eir2_v2_uleb(v, &st->ci);
    eir2_val_cfg_add_edge(v, ins->targets[0]);
    eir2_val_cfg_add_edge(v, ins->targets[1]);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_disasm_instr(const V2State* v, const Eir2Instr* ins) {
    if (v->dis && v->dis->instr && !v->failed) {
        v->dis->instr(v->dis->ud, ins);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_disasm_endl(const V2State* v) {
    if (v->dis && v->dis->endl && !v->failed) {
        v->dis->endl(v->dis->ud);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_disasm_sw_case(const V2State* v, int64_t val, uint64_t tgt) {
    if (v->dis && v->dis->sw_case && !v->failed) {
        v->dis->sw_case(v->dis->ud, val, tgt);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void check_switch_case_limit(V2State* v, uint64_t ncases) {
    if (!v->failed && ncases >= EIR2_MAX_CFG_EDGES) {
        eir2_v2_failf(v, "switch case count %llu exceeds CFG edge limit %u", (unsigned long long)ncases, EIR2_MAX_CFG_EDGES);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_switch(V2State* v, Eir2Streams* st, Eir2Instr* ins) {
    uint64_t ncases;
    uint64_t k;
    ins->aux = eir2_val_decode_single_type(v, &st->co, "switch");
    if (!v->failed && !eir2_type_is_int_scalar(ins->aux)) {
        eir2_v2_fail(v, "switch condition type must be scalar integer");
    }
    ins->srcs[0] = eir2_val_read_slot(v, &st->cr, EIR2_RC_INT);
    eir2_val_cfg_use(v, EIR2_RC_INT, ins->srcs[0]);
    ncases = eir2_v2_uleb(v, &st->ci);
    check_switch_case_limit(v, ncases);
    ins->targets[0] = eir2_v2_uleb(v, &st->ci);
    eir2_val_cfg_add_edge(v, ins->targets[0]);
    emit_disasm_instr(v, ins);
    for (k = 0; k < ncases && !v->failed; k++) {
        int64_t val = eir2_v2_sleb(v, &st->ci);
        uint64_t tgt = eir2_v2_uleb(v, &st->ci);
        eir2_val_cfg_add_edge(v, tgt);
        emit_disasm_sw_case(v, val, tgt);
    }
    emit_disasm_endl(v);
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_ret(V2State* v, Eir2Streams* st, Eir2Instr* ins) {
    unsigned nret = v->cur_sig.ret_count;
    const uint8_t* rtypes = v->sig_types + v->cur_sig.types_off + v->cur_sig.param_count;
    unsigned i;
    unsigned reg_i = 0;
    ins->nret = nret;
    if (nret > 0) {
        ins->flags = eir2_val_decode_flags(v, &st->co, EIR2_RET_HAS_IMM, "ret");
        eir2_val_read_immmask_bytes(v, &st->co, nret, (ins->flags & EIR2_RET_HAS_IMM) != 0, ins->immmask);
    }
    for (i = 0; i < nret && !v->failed; i++) {
        Eir2Type rt = (Eir2Type)rtypes[i];
        ins->ret_types[i] = rt;
        if (mask_bit(ins->immmask, i)) {
            ins->imms[i] = eir2_val_decode_imm(v, &st->ci, rt);
        } else {
            unsigned s = eir2_val_read_slot(v, &st->cr, eir2_type_class(rt));
            ins->srcs[reg_i++] = s;
            eir2_val_cfg_use(v, eir2_type_class(rt), s);
        }
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_nullary(V2State* v, Eir2Streams* st, Eir2Instr* ins) {
    (void)v;
    (void)st;
    (void)ins;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_mov(V2State* v, Eir2Streams* st, Eir2Instr* ins) {
    ins->rty = eir2_val_decode_single_type(v, &st->co, "mov");
    ins->nret = 1;
    ins->dsts[0] = eir2_val_read_slot(v, &st->cr, eir2_type_class(ins->rty));
    ins->srcs[0] = eir2_val_read_slot(v, &st->cr, eir2_type_class(ins->rty));
    eir2_val_cfg_use(v, eir2_type_class(ins->rty), ins->srcs[0]);
    eir2_val_cfg_def(v, eir2_type_class(ins->rty), ins->dsts[0]);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_mov_imm(V2State* v, Eir2Streams* st, Eir2Instr* ins) {
    eir2_val_decode_types(v, &st->co, &ins->rty, &ins->aux);
    eir2_val_check_value_type(v, ins->rty, "mov_imm result");
    eir2_val_check_value_type(v, ins->aux, "mov_imm immediate");
    if (!v->failed && ins->rty != ins->aux) {
        eir2_v2_fail(v, "mov_imm result type and immediate type differ");
        return 0;
    }
    ins->nret = 1;
    ins->dsts[0] = eir2_val_read_slot(v, &st->cr, eir2_type_class(ins->rty));
    ins->imms[0] = eir2_val_decode_imm(v, &st->ci, ins->aux);
    eir2_val_cfg_def(v, eir2_type_class(ins->rty), ins->dsts[0]);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_pcopy_src(V2State* v, Eir2Streams* st, Eir2Type mt, int is_imm, unsigned* src, uint64_t* imm) {
    Eir2RegClass cls = eir2_type_class(mt);
    if (is_imm) {
        *imm = eir2_val_decode_imm(v, &st->ci, mt);
        return;
    }
    *src = eir2_val_read_slot(v, &st->cr, cls);
    eir2_val_cfg_use(v, cls, *src);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void record_pcopy_dst(V2State* v, Eir2RegClass cls, unsigned dst) {
    unsigned bit = slot_bit_index(v, cls, dst);
    if (bs_test(v->pcopy_seen, bit)) {
        eir2_v2_failf(v, "duplicate destination %s slot %u in pcopy", cls == EIR2_RC_INT ? "INT" : "VEC", dst);
        return;
    }
    bs_set(v->pcopy_seen, bit);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_pcopy_move(V2State* v, Eir2Streams* st) {
    uint8_t desc = eir2_v2_u8(v, &st->co);
    Eir2Type mt = (Eir2Type)(desc & 0x0fu);
    int is_imm = (desc & EIR2_PCOPY_IS_IMM) != 0;
    Eir2RegClass cls;
    unsigned dst;
    unsigned src = 0;
    uint64_t imm = 0;

    if (!v->failed && (desc & 0xe0u) != 0) {
        eir2_v2_fail(v, "non-zero reserved bits in pcopy move descriptor");
        return;
    }
    eir2_val_check_value_type(v, mt, "pcopy move");
    if (v->failed) {
        return;
    }
    cls = eir2_type_class(mt);
    dst = eir2_val_read_slot(v, &st->cr, cls);
    decode_pcopy_src(v, st, mt, is_imm, &src, &imm);
    if (v->failed) {
        return;
    }
    record_pcopy_dst(v, cls, dst);
    if (!v->failed && v->dis && v->dis->pcopy_move) {
        v->dis->pcopy_move(v->dis->ud, mt, dst, is_imm, src, imm);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void commit_pcopy_defs(V2State* v) {
    size_t base;
    unsigned w;
    if (v->failed || v->tw == 0) {
        return;
    }
    base = (size_t)v->cur_bb * v->tw;
    for (w = 0; w < v->tw; w++) {
        v->known_def[base + w] |= v->pcopy_seen[w];
        v->killed[base + w] &= ~v->pcopy_seen[w];
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_pcopy(V2State* v, Eir2Streams* st, Eir2Instr* ins) {
    uint64_t count = eir2_v2_uleb(v, &st->ci);
    uint64_t k;
    if (!v->failed && (count == 0 || count > EIR2_MAX_PCOPY_MOVES)) {
        eir2_v2_failf(v, "pcopy move count %llu out of range (1..%u)", (unsigned long long)count, EIR2_MAX_PCOPY_MOVES);
        return 1;
    }
    ins->pcopy_count = count;
    if (v->tw > 0) {
        memset(v->pcopy_seen, 0, (size_t)v->tw * sizeof(uint64_t));
    }
    emit_disasm_instr(v, ins);
    for (k = 0; k < count && !v->failed; k++) {
        decode_pcopy_move(v, st);
    }
    commit_pcopy_defs(v);
    emit_disasm_endl(v);
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_call_math_args(V2State* v, Eir2Streams* st, Eir2Instr* ins, uint8_t immmask_byte) {
    unsigned i;
    unsigned reg_i = 0;
    for (i = 0; i < ins->nsrc && !v->failed; i++) {
        if (immmask_byte & (1u << i)) {
            ins->imms[i] = eir2_val_decode_imm(v, &st->ci, ins->rty);
        } else {
            ins->srcs[reg_i] = eir2_val_read_slot(v, &st->cr, EIR2_RC_VEC);
            eir2_val_cfg_use(v, EIR2_RC_VEC, ins->srcs[reg_i]);
            reg_i++;
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint8_t check_call_math_header(V2State* v, Cur2* co, Eir2Instr* ins) {
    uint8_t immmask_byte;
    unsigned want_args;
    ins->callee = eir2_v2_u8(v, co);
    ins->rty = eir2_val_decode_single_type(v, co, "call_math");
    if (!v->failed && ins->callee >= EIR2_MATH_COUNT) {
        eir2_v2_failf(v, "unknown math callee id %u", (unsigned)ins->callee);
    }
    if (!v->failed && !eir2_type_is_fp_or_fvec(ins->rty)) {
        eir2_v2_fail(v, "call_math result type must be floating-point");
    }
    immmask_byte = eir2_val_decode_nsrc_immmask(v, co, ins, "call_math");
    if (!v->failed && ins->flags != 0) {
        eir2_v2_fail(v, "non-zero reserved flag bits in call_math nsrc byte");
    }
    want_args = eir2_math_callee_arity(ins->callee);
    if (!v->failed && ins->nsrc != want_args) {
        eir2_v2_failf(v, "call_math %s takes %u argument(s), got %u", eir2_math_callee_name(ins->callee), want_args,
                 ins->nsrc);
    }
    return immmask_byte;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_call_math(V2State* v, Eir2Streams* st, Eir2Instr* ins) {
    uint8_t immmask_byte = check_call_math_header(v, &st->co, ins);
    ins->nret = 1;
    ins->dsts[0] = eir2_val_read_slot(v, &st->cr, EIR2_RC_VEC);
    decode_call_math_args(v, st, ins, immmask_byte);
    eir2_val_cfg_def(v, EIR2_RC_VEC, ins->dsts[0]);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_sig_call(V2State* v, Eir2Streams* st, Eir2Instr* ins, uint32_t sig_idx, int is_tail,
                            int is_indirect) {
    Eir2SigEntry cse;
    Eir2Type ptypes[EIR2_MAX_PARAMS];
    Eir2Type rtypes[EIR2_MAX_RETURNS];
    Eir2CallSigView cs;
    unsigned i;

    eir2_val_load_sig(v->sig_table, sig_idx, &cse);
    for (i = 0; i < cse.param_count; i++) {
        ptypes[i] = (Eir2Type)v->sig_types[cse.types_off + i];
    }
    for (i = 0; i < cse.ret_count; i++) {
        rtypes[i] = (Eir2Type)v->sig_types[cse.types_off + cse.param_count + i];
    }
    cs.ptypes = ptypes;
    cs.nparam = cse.param_count;
    cs.rtypes = rtypes;
    cs.nret = cse.ret_count;
    cs.is_tail = is_tail;
    cs.is_indirect = is_indirect;
    decode_typed_call(v, st, ins, &cs);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void check_parallel_for_table_sig(V2State* v, uint64_t table_idx) {
    Eir2IcallTableEntry te;
    Eir2SigEntry se;
    memcpy(&te, v->icall_tables + (size_t)table_idx * sizeof(te), sizeof(te));
    eir2_val_load_sig(v->sig_table, te.sig_idx, &se);
    if (!eir2_sig_is_parallel_worker(se.param_count, se.ret_count, v->sig_types + se.types_off)) {
        eir2_v2_fail(v, "host_parallel_for table signature must be (i32, i32) -> ()");
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void validate_parallel_for_call(V2State* v, const Eir2Instr* ins) {
    if ((ins->immmask[0] & 1u) == 0) {
        eir2_v2_fail(v, "host_parallel_for icall_table_idx must be an immediate");
        return;
    }
    if ((int64_t)ins->imms[0] < 0 || ins->imms[0] >= (uint64_t)v->icall_table_count) {
        eir2_v2_failf(v, "host_parallel_for icall_table_idx %lld out of range", (long long)(int64_t)ins->imms[0]);
        return;
    }
    check_parallel_for_table_sig(v, ins->imms[0]);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_call_runtime(V2State* v, Eir2Streams* st, Eir2Instr* ins) {
    const Eir2IntrinsicSig* isig;
    Eir2CallSigView cs;
    ins->flags = eir2_val_decode_flags(v, &st->co, EIR2_CALL_HAS_IMM, "call_runtime");
    ins->intrin_id = eir2_v2_uleb(v, &st->ci);
    isig = eir2_intrinsic_sig(ins->intrin_id);
    if (v->failed) {
        return 0;
    }
    if (!isig) {
        eir2_v2_failf(v, "unknown runtime intrinsic id %llu", (unsigned long long)ins->intrin_id);
        return 0;
    }
    cs.ptypes = isig->param_types;
    cs.nparam = isig->param_count;
    cs.rtypes = isig->ret_types;
    cs.nret = isig->ret_count;
    cs.is_tail = 0;
    cs.is_indirect = 0;
    decode_typed_call(v, st, ins, &cs);
    if (!v->failed && ins->intrin_id == EIR2_INTRIN_HOST_PARALLEL_FOR) {
        validate_parallel_for_call(v, ins);
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_call_direct(V2State* v, Eir2Streams* st, Eir2Instr* ins) {
    int is_tail = (ins->fmt == EIR2_FMT_TAIL_CALL);
    Eir2FuncEntry cfe;
    ins->flags = eir2_val_decode_flags(v, &st->co, EIR2_CALL_HAS_IMM, "call");
    ins->fidx = eir2_v2_uleb(v, &st->ci);
    if (!v->failed && ins->fidx >= v->func_count) {
        eir2_v2_failf(v, "call target function index %llu out of range", (unsigned long long)ins->fidx);
        return 0;
    }
    if (v->failed) {
        return 0;
    }
    memcpy(&cfe, v->ftab + (size_t)ins->fidx * sizeof(cfe), sizeof(cfe));
    if (is_tail && !eir2_val_sig_returns_equal(v->sig_table, v->sig_types, cfe.sig_idx, v->cur_sig_idx)) {
        eir2_v2_fail(v, "tail_call callee return signature does not match caller return signature");
        return 0;
    }
    decode_sig_call(v, st, ins, cfe.sig_idx, is_tail, 0);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int check_call_indirect_header(V2State* v, const Eir2Instr* ins, int is_tail) {
    Eir2IcallTableEntry te;
    if (ins->table_idx >= v->icall_table_count) {
        eir2_v2_failf(v, "indirect call table index %llu out of range", (unsigned long long)ins->table_idx);
        return -1;
    }
    if (ins->sig_idx >= v->sig_count) {
        eir2_v2_failf(v, "indirect call sig_idx %llu out of range", (unsigned long long)ins->sig_idx);
        return -1;
    }
    memcpy(&te, v->icall_tables + (size_t)ins->table_idx * sizeof(te), sizeof(te));
    if (!eir2_val_sig_equal(v->sig_table, v->sig_types, (uint32_t)ins->sig_idx, te.sig_idx)) {
        eir2_v2_fail(v, "indirect call site signature does not match table signature");
        return -1;
    }
    if (is_tail && !eir2_val_sig_returns_equal(v->sig_table, v->sig_types, (uint32_t)ins->sig_idx, v->cur_sig_idx)) {
        eir2_v2_fail(v, "tail_call_indirect return signature does not match caller return signature");
        return -1;
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_call_indirect(V2State* v, Eir2Streams* st, Eir2Instr* ins) {
    int is_tail = (ins->fmt == EIR2_FMT_TAIL_CALL_INDIRECT);
    ins->flags = eir2_val_decode_flags(v, &st->co, EIR2_CALL_HAS_IMM, "indirect call");
    ins->table_idx = eir2_v2_uleb(v, &st->ci);
    ins->sig_idx = eir2_v2_uleb(v, &st->ci);
    if (v->failed || check_call_indirect_header(v, ins, is_tail) != 0) {
        return 0;
    }
    decode_sig_call(v, st, ins, (uint32_t)ins->sig_idx, is_tail, 1);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_shuffle_src(V2State* v, Eir2Streams* st, Eir2Instr* ins, int is_imm, uint64_t* out_imm,
                               unsigned* reg_i) {
    if (is_imm) {
        *out_imm = eir2_val_decode_imm(v, &st->ci, ins->aux);
        return;
    }
    ins->srcs[*reg_i] = eir2_val_read_slot(v, &st->cr, EIR2_RC_VEC);
    eir2_val_cfg_use(v, EIR2_RC_VEC, ins->srcs[*reg_i]);
    (*reg_i)++;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_shuffle_lanes(V2State* v, Cur2* ci, uint64_t nlanes, unsigned max_sel) {
    uint64_t k;
    for (k = 0; k < nlanes && !v->failed; k++) {
        uint64_t sel = eir2_v2_uleb(v, ci);
        if (!v->failed && sel != EIR2_SHUF_UNDEF && sel >= max_sel) {
            eir2_v2_fail(v, "shuffle lane selector out of range");
            return;
        }
        if (v->dis && v->dis->shuf_lane && !v->failed) {
            v->dis->shuf_lane(v->dis->ud, sel);
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int check_shuffle_header(V2State* v, Eir2Instr* ins, Cur2* co) {
    eir2_val_decode_types(v, co, &ins->rty, &ins->aux);
    if (v->failed) {
        return -1;
    }
    if (!eir2_type_is_vec(ins->rty) || !eir2_type_is_vec(ins->aux)) {
        eir2_v2_fail(v, "shuffle operates on non-vector types");
        return -1;
    }
    if (eir2_vec_elem(ins->rty) != eir2_vec_elem(ins->aux)) {
        eir2_v2_fail(v, "shuffle result and source element types differ");
        return -1;
    }
    ins->flags = eir2_val_decode_flags(v, co, EIR2_SHUF_HAS_SRC1 | EIR2_SHUF_SRC0_IMM | EIR2_SHUF_SRC1_IMM, "shuffle");
    if (v->failed) {
        return -1;
    }
    if ((ins->flags & EIR2_SHUF_SRC1_IMM) && !(ins->flags & EIR2_SHUF_HAS_SRC1)) {
        eir2_v2_fail(v, "shuffle SRC1_IMM set without HAS_SRC1");
        return -1;
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_shuffle(V2State* v, Eir2Streams* st, Eir2Instr* ins) {
    uint64_t nlanes;
    unsigned max_sel;
    unsigned reg_i = 0;
    int has_src1;

    if (check_shuffle_header(v, ins, &st->co) != 0) {
        return 1;
    }
    has_src1 = (ins->flags & EIR2_SHUF_HAS_SRC1) != 0;
    ins->nret = 1;
    ins->dsts[0] = eir2_val_read_slot(v, &st->cr, EIR2_RC_VEC);
    decode_shuffle_src(v, st, ins, (ins->flags & EIR2_SHUF_SRC0_IMM) != 0, &ins->src0_v128_idx, &reg_i);
    if (has_src1) {
        decode_shuffle_src(v, st, ins, (ins->flags & EIR2_SHUF_SRC1_IMM) != 0, &ins->src1_v128_idx, &reg_i);
    }
    nlanes = eir2_v2_uleb(v, &st->ci);
    if (!v->failed && nlanes != eir2_vec_lanes(ins->rty)) {
        eir2_v2_fail(v, "shuffle mask length does not match result vector lane count");
        return 1;
    }
    max_sel = (has_src1 ? 2u : 1u) * eir2_vec_lanes(ins->aux);
    emit_disasm_instr(v, ins);
    decode_shuffle_lanes(v, &st->ci, nlanes, max_sel);
    eir2_val_cfg_def(v, EIR2_RC_VEC, ins->dsts[0]);
    emit_disasm_endl(v);
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int count_insertelt_base_modes(uint8_t flags) {
    return ((flags & EIR2_INS_BASE_IMM) != 0) + ((flags & EIR2_INS_BASE_ZERO) != 0)
           + ((flags & EIR2_INS_BASE_POISON) != 0);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int check_insertelt_header(V2State* v, Eir2Instr* ins, Cur2* co) {
    eir2_val_decode_types(v, co, &ins->rty, &ins->aux);
    if (v->failed) {
        return -1;
    }
    if (!eir2_type_is_vec(ins->rty)) {
        eir2_v2_fail(v, "insertelt result is not a vector type");
        return -1;
    }
    if (ins->aux != eir2_vec_elem(ins->rty)) {
        eir2_v2_fail(v, "insertelt element type does not match vector lane type");
        return -1;
    }
    ins->flags = eir2_val_decode_flags(
        v, co, EIR2_INS_BASE_IMM | EIR2_INS_ELT_IMM | EIR2_INS_BASE_ZERO | EIR2_INS_BASE_POISON, "insertelt");
    if (v->failed) {
        return -1;
    }
    if (count_insertelt_base_modes(ins->flags) > 1) {
        eir2_v2_fail(v, "insertelt BASE_IMM, BASE_ZERO, and BASE_POISON are mutually exclusive");
        return -1;
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_insertelt_base(V2State* v, Eir2Streams* st, Eir2Instr* ins, unsigned* reg_i) {
    uint8_t base_special = EIR2_INS_BASE_IMM | EIR2_INS_BASE_ZERO | EIR2_INS_BASE_POISON;
    if ((ins->flags & base_special) == 0) {
        ins->srcs[*reg_i] = eir2_val_read_slot(v, &st->cr, EIR2_RC_VEC);
        eir2_val_cfg_use(v, EIR2_RC_VEC, ins->srcs[*reg_i]);
        (*reg_i)++;
    } else if (ins->flags & EIR2_INS_BASE_IMM) {
        ins->base_v128_idx = eir2_val_decode_imm(v, &st->ci, ins->rty);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_insertelt_elem(V2State* v, Eir2Streams* st, Eir2Instr* ins, unsigned reg_i) {
    if (ins->flags & EIR2_INS_ELT_IMM) {
        ins->imms[0] = eir2_val_decode_imm(v, &st->ci, ins->aux);
        return;
    }
    ins->srcs[reg_i] = eir2_val_read_slot(v, &st->cr, eir2_type_class(ins->aux));
    eir2_val_cfg_use(v, eir2_type_class(ins->aux), ins->srcs[reg_i]);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_insertelt(V2State* v, Eir2Streams* st, Eir2Instr* ins) {
    unsigned reg_i = 0;
    if (check_insertelt_header(v, ins, &st->co) != 0) {
        return 0;
    }
    ins->nret = 1;
    ins->dsts[0] = eir2_val_read_slot(v, &st->cr, EIR2_RC_VEC);
    decode_insertelt_base(v, st, ins, &reg_i);
    ins->lane = eir2_v2_uleb(v, &st->ci);
    if (!v->failed && ins->lane >= eir2_vec_lanes(ins->rty)) {
        eir2_v2_fail(v, "insertelt lane index out of range");
        return 0;
    }
    decode_insertelt_elem(v, st, ins, reg_i);
    eir2_val_cfg_def(v, EIR2_RC_VEC, ins->dsts[0]);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_extractelt(V2State* v, Eir2Streams* st, Eir2Instr* ins) {
    eir2_val_decode_types(v, &st->co, &ins->rty, &ins->aux);
    if (!v->failed && !eir2_type_is_vec(ins->aux)) {
        eir2_v2_fail(v, "extractelt source is not a vector type");
        return 0;
    }
    if (!v->failed && ins->rty != eir2_vec_elem(ins->aux)) {
        eir2_v2_fail(v, "extractelt result type does not match vector lane type");
        return 0;
    }
    ins->nret = 1;
    ins->dsts[0] = eir2_val_read_slot(v, &st->cr, eir2_type_class(ins->rty));
    ins->srcs[0] = eir2_val_read_slot(v, &st->cr, EIR2_RC_VEC);
    eir2_val_cfg_use(v, EIR2_RC_VEC, ins->srcs[0]);
    ins->lane = eir2_v2_uleb(v, &st->ci);
    if (!v->failed && ins->lane >= eir2_vec_lanes(ins->aux)) {
        eir2_v2_fail(v, "extractelt lane index out of range");
    }
    eir2_val_cfg_def(v, eir2_type_class(ins->rty), ins->dsts[0]);
    return 0;
}

typedef int (*Eir2ValFmtFn)(V2State* v, Eir2Streams* st, Eir2Instr* ins);

static const Eir2ValFmtFn s_fmt_decoders[] = {
    [EIR2_FMT_VAL] = eir2_val_decode_fmt_val,
    [EIR2_FMT_LOAD] = decode_fmt_load,
    [EIR2_FMT_STORE] = decode_fmt_store,
    [EIR2_FMT_MEMSET] = decode_fmt_memset,
    [EIR2_FMT_ALLOCA] = decode_fmt_alloca,
    [EIR2_FMT_CMP] = eir2_val_decode_fmt_cmp,
    [EIR2_FMT_BR] = decode_fmt_br,
    [EIR2_FMT_BR_COND] = decode_fmt_br_cond,
    [EIR2_FMT_BR_CMP] = eir2_val_decode_fmt_brcmp,
    [EIR2_FMT_SWITCH] = decode_fmt_switch,
    [EIR2_FMT_RET] = decode_fmt_ret,
    [EIR2_FMT_NULLARY] = decode_fmt_nullary,
    [EIR2_FMT_MOV] = decode_fmt_mov,
    [EIR2_FMT_MOV_IMM] = decode_fmt_mov_imm,
    [EIR2_FMT_PCOPY] = decode_fmt_pcopy,
    [EIR2_FMT_CALL_MATH] = decode_fmt_call_math,
    [EIR2_FMT_CALL_RUNTIME] = decode_fmt_call_runtime,
    [EIR2_FMT_CALL_INTERNAL] = decode_fmt_call_direct,
    [EIR2_FMT_TAIL_CALL] = decode_fmt_call_direct,
    [EIR2_FMT_CALL_INDIRECT] = decode_fmt_call_indirect,
    [EIR2_FMT_TAIL_CALL_INDIRECT] = decode_fmt_call_indirect,
    [EIR2_FMT_SHUFFLE] = decode_fmt_shuffle,
    [EIR2_FMT_INSERTELT] = decode_fmt_insertelt,
    [EIR2_FMT_EXTRACTELT] = decode_fmt_extractelt,
};

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void advance_block_after_term(V2State* v, const Cur2* co) {
    v->last_was_term = 1;
    v->cur_bb++;
    if (v->cur_bb < v->bb_count && !cur2_at_end(co)) {
        v->edge_off[v->cur_bb] = (uint32_t)v->edge_len;
        if (v->dis && v->dis->block) {
            v->dis->block(v->dis->ud, v->cur_bb);
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void finish_decoded_instr(V2State* v, const Cur2* co, const Eir2Instr* ins, int streamed) {
    if (!streamed) {
        emit_disasm_instr(v, ins);
        emit_disasm_endl(v);
    }
    if (eir2_op_is_terminator(ins->op)) {
        advance_block_after_term(v, co);
    } else {
        v->last_was_term = 0;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir2_val_decode_instr(V2State* v, Eir2Streams* st) {
    Eir2Instr ins;
    uint8_t opb;
    int streamed;

    memset(&ins, 0, sizeof(ins));
    if (v->cur_bb >= v->bb_count) {
        eir2_v2_fail(v, "instructions continue past declared bb_count");
        return;
    }
    opb = eir2_v2_u8(v, &st->co);
    if (v->failed) {
        return;
    }
    if (opb >= EIR2_OP_COUNT) {
        eir2_v2_failf(v, "unknown EIR v2 opcode byte %u", opb);
        return;
    }
    ins.op = (Eir2Op)opb;
    ins.fmt = eir2_op_fmt(ins.op);
    v->instr_count++;

    streamed = s_fmt_decoders[ins.fmt](v, st, &ins);
    if (!v->failed) {
        finish_decoded_instr(v, &st->co, &ins, streamed);
    }
}
