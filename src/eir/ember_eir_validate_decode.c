// ember_eir_validate_decode.c — EIR memory, control-flow, move, call,
// vector-lane instruction decoders and top-level instruction dispatch (pure C).
// /

#include "ember_eir_validate_internal.h"

#include <string.h>

typedef struct {
    const EirType* ptypes;
    unsigned nparam;
    const EirType* rtypes;
    unsigned nret;
    int is_tail;
    int is_indirect;
} EirCallSigView;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_call_args(EirValState* v, EirStreams* st, EirInstr* ins, const EirCallSigView* cs) {
    unsigned i;
    unsigned reg_i = 0;
    for (i = 0; i < cs->nparam && !v->failed; i++) {
        if (mask_bit(ins->immmask, i)) {
            ins->imms[i] = eir_val_decode_imm(v, &st->ci, cs->ptypes[i]);
        } else {
            EirRegClass cls = eir_type_class(cs->ptypes[i]);
            unsigned s = eir_val_read_slot(v, &st->cr, cls);
            ins->srcs[reg_i++] = s;
            eir_val_cfg_use(v, cls, s);
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_call_dsts(EirValState* v, EirCur* cr, EirInstr* ins, const EirCallSigView* cs) {
    unsigned i;
    for (i = 0; i < ins->nret && !v->failed; i++) {
        ins->dsts[i] = eir_val_read_slot(v, cr, eir_type_class(cs->rtypes[i]));
    }
    eir_val_check_unique_dsts(v, ins->nret, ins->dsts, cs->rtypes);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void finalize_non_tail_call(EirValState* v, const EirInstr* ins, const EirCallSigView* cs) {
    unsigned i;
    for (i = 0; i < ins->nret && !v->failed; i++) {
        eir_val_cfg_def(v, eir_type_class(cs->rtypes[i]), ins->dsts[i]);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void copy_call_sig_types(EirInstr* ins, const EirCallSigView* cs) {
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

static void decode_typed_call(EirValState* v, EirStreams* st, EirInstr* ins, const EirCallSigView* cs) {
    if (v->failed) {
        return;
    }
    copy_call_sig_types(ins, cs);
    eir_val_read_immmask_bytes(v, &st->co, cs->nparam, (ins->flags & EIR_CALL_HAS_IMM) != 0, ins->immmask);

    decode_call_dsts(v, &st->cr, ins, cs);
    if (cs->is_indirect && !v->failed) {
        ins->idx_slot = eir_val_read_slot(v, &st->cr, EIR_RC_INT);
        eir_val_cfg_use(v, EIR_RC_INT, ins->idx_slot);
    }

    decode_call_args(v, st, ins, cs);
    if (!cs->is_tail && !v->failed) {
        finalize_non_tail_call(v, ins, cs);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_load(EirValState* v, EirStreams* st, EirInstr* ins) {
    ins->rty = eir_val_decode_single_type(v, &st->co, "load");
    ins->flags = eir_val_decode_flags(v, &st->co, EIR_LOAD_FLAGS_MASK, "load");
    ins->nret = 1;
    ins->dsts[0] = eir_val_read_slot(v, &st->cr, eir_type_class(ins->rty));
    eir_val_decode_mem_base(v, &st->cr, ins);
    ins->disp = eir_vsleb(v, &st->ci);
    eir_val_cfg_def(v, eir_type_class(ins->rty), ins->dsts[0]);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_store(EirValState* v, EirStreams* st, EirInstr* ins) {
    ins->rty = eir_val_decode_single_type(v, &st->co, "store");
    ins->flags = eir_val_decode_flags(v, &st->co, EIR_STORE_FLAGS_MASK, "store");
    if (!(ins->flags & EIR_STORE_VAL_IMM)) {
        ins->srcs[0] = eir_val_read_slot(v, &st->cr, eir_type_class(ins->rty));
        eir_val_cfg_use(v, eir_type_class(ins->rty), ins->srcs[0]);
    }
    eir_val_decode_mem_base(v, &st->cr, ins);
    ins->disp = eir_vsleb(v, &st->ci);
    if (ins->flags & EIR_STORE_VAL_IMM) {
        ins->imms[0] = eir_val_decode_imm(v, &st->ci, ins->rty);
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_memset(EirValState* v, EirStreams* st, EirInstr* ins) {
    ins->flags = eir_val_decode_flags(v, &st->co, EIR_MEM_HAS_BASE, "memset");
    eir_val_decode_mem_base(v, &st->cr, ins);
    ins->disp = eir_vsleb(v, &st->ci);
    ins->memset_val = eir_vsleb(v, &st->ci);
    ins->memset_len = eir_vuleb(v, &st->ci);
    if (!v->failed && ins->memset_len > EIR_MAX_MEMSET_LEN) {
        eir_vfailf(v, "memset length %llu exceeds 2 GiB top-guard bound", (unsigned long long)ins->memset_len);
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int is_valid_alloca_align(uint64_t align) {
    if (align > EIR_MAX_ALLOCA_ALIGN) {
        return 0;
    }
    return align == 0 || (align & (align - 1u)) == 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_alloca(EirValState* v, EirStreams* st, EirInstr* ins) {
    ins->nret = 1;
    ins->dsts[0] = eir_val_read_slot(v, &st->cr, EIR_RC_INT);
    ins->alloca_size = eir_vuleb(v, &st->ci);
    ins->alloca_align = eir_vuleb(v, &st->ci);
    if (!v->failed && ins->alloca_size > EIR_MAX_ALLOCA_SIZE) {
        eir_vfailf(v, "alloca size %llu exceeds 1 MiB arena", (unsigned long long)ins->alloca_size);
    }
    if (!v->failed && !is_valid_alloca_align(ins->alloca_align)) {
        eir_vfail(v, "alloca alignment must be 0 or power of two <= 4096");
    }
    eir_val_cfg_def(v, EIR_RC_INT, ins->dsts[0]);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_br(EirValState* v, EirStreams* st, EirInstr* ins) {
    ins->targets[0] = eir_vuleb(v, &st->ci);
    eir_val_cfg_add_edge(v, ins->targets[0]);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_br_cond(EirValState* v, EirStreams* st, EirInstr* ins) {
    ins->srcs[0] = eir_val_read_slot(v, &st->cr, EIR_RC_INT);
    eir_val_cfg_use(v, EIR_RC_INT, ins->srcs[0]);
    ins->targets[0] = eir_vuleb(v, &st->ci);
    ins->targets[1] = eir_vuleb(v, &st->ci);
    eir_val_cfg_add_edge(v, ins->targets[0]);
    eir_val_cfg_add_edge(v, ins->targets[1]);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_disasm_instr(const EirValState* v, const EirInstr* ins) {
    if (v->dis && v->dis->instr && !v->failed) {
        v->dis->instr(v->dis->ud, ins);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_disasm_endl(const EirValState* v) {
    if (v->dis && v->dis->endl && !v->failed) {
        v->dis->endl(v->dis->ud);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_disasm_sw_case(const EirValState* v, int64_t val, uint64_t tgt) {
    if (v->dis && v->dis->sw_case && !v->failed) {
        v->dis->sw_case(v->dis->ud, val, tgt);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void check_switch_case_limit(EirValState* v, uint64_t ncases) {
    if (!v->failed && ncases >= EIR_MAX_CFG_EDGES) {
        eir_vfailf(v, "switch case count %llu exceeds CFG edge limit %u", (unsigned long long)ncases, EIR_MAX_CFG_EDGES);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_switch(EirValState* v, EirStreams* st, EirInstr* ins) {
    uint64_t ncases;
    uint64_t k;
    ins->aux = eir_val_decode_single_type(v, &st->co, "switch");
    if (!v->failed && !eir_type_is_int_scalar(ins->aux)) {
        eir_vfail(v, "switch condition type must be scalar integer");
    }
    ins->srcs[0] = eir_val_read_slot(v, &st->cr, EIR_RC_INT);
    eir_val_cfg_use(v, EIR_RC_INT, ins->srcs[0]);
    ncases = eir_vuleb(v, &st->ci);
    check_switch_case_limit(v, ncases);
    ins->targets[0] = eir_vuleb(v, &st->ci);
    eir_val_cfg_add_edge(v, ins->targets[0]);
    emit_disasm_instr(v, ins);
    for (k = 0; k < ncases && !v->failed; k++) {
        int64_t val = eir_vsleb(v, &st->ci);
        uint64_t tgt = eir_vuleb(v, &st->ci);
        eir_val_cfg_add_edge(v, tgt);
        emit_disasm_sw_case(v, val, tgt);
    }
    emit_disasm_endl(v);
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_ret(EirValState* v, EirStreams* st, EirInstr* ins) {
    unsigned nret = v->cur_sig.ret_count;
    const uint8_t* rtypes = v->sig_types + v->cur_sig.types_off + v->cur_sig.param_count;
    unsigned i;
    unsigned reg_i = 0;
    ins->nret = nret;
    if (nret > 0) {
        ins->flags = eir_val_decode_flags(v, &st->co, EIR_RET_HAS_IMM, "ret");
        eir_val_read_immmask_bytes(v, &st->co, nret, (ins->flags & EIR_RET_HAS_IMM) != 0, ins->immmask);
    }
    for (i = 0; i < nret && !v->failed; i++) {
        EirType rt = (EirType)rtypes[i];
        ins->ret_types[i] = rt;
        if (mask_bit(ins->immmask, i)) {
            ins->imms[i] = eir_val_decode_imm(v, &st->ci, rt);
        } else {
            unsigned s = eir_val_read_slot(v, &st->cr, eir_type_class(rt));
            ins->srcs[reg_i++] = s;
            eir_val_cfg_use(v, eir_type_class(rt), s);
        }
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_nullary(EirValState* v, EirStreams* st, EirInstr* ins) {
    (void)v;
    (void)st;
    (void)ins;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_mov(EirValState* v, EirStreams* st, EirInstr* ins) {
    ins->rty = eir_val_decode_single_type(v, &st->co, "mov");
    ins->nret = 1;
    ins->dsts[0] = eir_val_read_slot(v, &st->cr, eir_type_class(ins->rty));
    ins->srcs[0] = eir_val_read_slot(v, &st->cr, eir_type_class(ins->rty));
    eir_val_cfg_use(v, eir_type_class(ins->rty), ins->srcs[0]);
    eir_val_cfg_def(v, eir_type_class(ins->rty), ins->dsts[0]);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_mov_imm(EirValState* v, EirStreams* st, EirInstr* ins) {
    eir_val_decode_types(v, &st->co, &ins->rty, &ins->aux);
    eir_val_check_value_type(v, ins->rty, "mov_imm result");
    eir_val_check_value_type(v, ins->aux, "mov_imm immediate");
    if (!v->failed && ins->rty != ins->aux) {
        eir_vfail(v, "mov_imm result type and immediate type differ");
        return 0;
    }
    ins->nret = 1;
    ins->dsts[0] = eir_val_read_slot(v, &st->cr, eir_type_class(ins->rty));
    ins->imms[0] = eir_val_decode_imm(v, &st->ci, ins->aux);
    eir_val_cfg_def(v, eir_type_class(ins->rty), ins->dsts[0]);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_pcopy_src(EirValState* v, EirStreams* st, EirType mt, int is_imm, unsigned* src, uint64_t* imm) {
    EirRegClass cls = eir_type_class(mt);
    if (is_imm) {
        *imm = eir_val_decode_imm(v, &st->ci, mt);
        return;
    }
    *src = eir_val_read_slot(v, &st->cr, cls);
    eir_val_cfg_use(v, cls, *src);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void record_pcopy_dst(EirValState* v, EirRegClass cls, unsigned dst) {
    unsigned bit = slot_bit_index(v, cls, dst);
    if (bs_test(v->pcopy_seen, bit)) {
        eir_vfailf(v, "duplicate destination %s slot %u in pcopy", cls == EIR_RC_INT ? "INT" : "VEC", dst);
        return;
    }
    bs_set(v->pcopy_seen, bit);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_pcopy_move(EirValState* v, EirStreams* st) {
    uint8_t desc = eir_vu8(v, &st->co);
    EirType mt = (EirType)(desc & 0x0fu);
    int is_imm = (desc & EIR_PCOPY_IS_IMM) != 0;
    EirRegClass cls;
    unsigned dst;
    unsigned src = 0;
    uint64_t imm = 0;

    if (!v->failed && (desc & 0xe0u) != 0) {
        eir_vfail(v, "non-zero reserved bits in pcopy move descriptor");
        return;
    }
    eir_val_check_value_type(v, mt, "pcopy move");
    if (v->failed) {
        return;
    }
    cls = eir_type_class(mt);
    dst = eir_val_read_slot(v, &st->cr, cls);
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

static void commit_pcopy_defs(EirValState* v) {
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

static int decode_fmt_pcopy(EirValState* v, EirStreams* st, EirInstr* ins) {
    uint64_t count = eir_vuleb(v, &st->ci);
    uint64_t k;
    if (!v->failed && (count == 0 || count > EIR_MAX_PCOPY_MOVES)) {
        eir_vfailf(v, "pcopy move count %llu out of range (1..%u)", (unsigned long long)count, EIR_MAX_PCOPY_MOVES);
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

static void decode_call_math_args(EirValState* v, EirStreams* st, EirInstr* ins, uint8_t immmask_byte) {
    unsigned i;
    unsigned reg_i = 0;
    for (i = 0; i < ins->nsrc && !v->failed; i++) {
        if (immmask_byte & (1u << i)) {
            ins->imms[i] = eir_val_decode_imm(v, &st->ci, ins->rty);
        } else {
            ins->srcs[reg_i] = eir_val_read_slot(v, &st->cr, EIR_RC_VEC);
            eir_val_cfg_use(v, EIR_RC_VEC, ins->srcs[reg_i]);
            reg_i++;
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint8_t check_call_math_header(EirValState* v, EirCur* co, EirInstr* ins) {
    uint8_t immmask_byte;
    unsigned want_args;
    ins->callee = eir_vu8(v, co);
    ins->rty = eir_val_decode_single_type(v, co, "call_math");
    if (!v->failed && ins->callee >= EIR_MATH_COUNT) {
        eir_vfailf(v, "unknown math callee id %u", (unsigned)ins->callee);
    }
    if (!v->failed && !eir_type_is_fp_or_fvec(ins->rty)) {
        eir_vfail(v, "call_math result type must be floating-point");
    }
    immmask_byte = eir_val_decode_nsrc_immmask(v, co, ins, "call_math");
    if (!v->failed && ins->flags != 0) {
        eir_vfail(v, "non-zero reserved flag bits in call_math nsrc byte");
    }
    want_args = eir_math_callee_arity(ins->callee);
    if (!v->failed && ins->nsrc != want_args) {
        eir_vfailf(v, "call_math %s takes %u argument(s), got %u", eir_math_callee_name(ins->callee), want_args,
                 ins->nsrc);
    }
    return immmask_byte;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_call_math(EirValState* v, EirStreams* st, EirInstr* ins) {
    uint8_t immmask_byte = check_call_math_header(v, &st->co, ins);
    ins->nret = 1;
    ins->dsts[0] = eir_val_read_slot(v, &st->cr, EIR_RC_VEC);
    decode_call_math_args(v, st, ins, immmask_byte);
    eir_val_cfg_def(v, EIR_RC_VEC, ins->dsts[0]);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_sig_call(EirValState* v, EirStreams* st, EirInstr* ins, uint32_t sig_idx, int is_tail,
                            int is_indirect) {
    EirSigEntry cse;
    EirType ptypes[EIR_MAX_PARAMS];
    EirType rtypes[EIR_MAX_RETURNS];
    EirCallSigView cs;
    unsigned i;

    eir_val_load_sig(v->sig_table, sig_idx, &cse);
    for (i = 0; i < cse.param_count; i++) {
        ptypes[i] = (EirType)v->sig_types[cse.types_off + i];
    }
    for (i = 0; i < cse.ret_count; i++) {
        rtypes[i] = (EirType)v->sig_types[cse.types_off + cse.param_count + i];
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

static void check_parallel_for_table_sig(EirValState* v, uint64_t table_idx) {
    EirIcallTableEntry te;
    EirSigEntry se;
    memcpy(&te, v->icall_tables + (size_t)table_idx * sizeof(te), sizeof(te));
    eir_val_load_sig(v->sig_table, te.sig_idx, &se);
    if (!eir_sig_is_parallel_worker(se.param_count, se.ret_count, v->sig_types + se.types_off)) {
        eir_vfail(v, "host_parallel_for table signature must be (i32, i32) -> ()");
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void validate_parallel_for_call(EirValState* v, const EirInstr* ins) {
    if ((ins->immmask[0] & 1u) == 0) {
        eir_vfail(v, "host_parallel_for icall_table_idx must be an immediate");
        return;
    }
    if ((int64_t)ins->imms[0] < 0 || ins->imms[0] >= (uint64_t)v->icall_table_count) {
        eir_vfailf(v, "host_parallel_for icall_table_idx %lld out of range", (long long)(int64_t)ins->imms[0]);
        return;
    }
    check_parallel_for_table_sig(v, ins->imms[0]);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_call_runtime(EirValState* v, EirStreams* st, EirInstr* ins) {
    const EirIntrinsicSig* isig;
    EirCallSigView cs;
    ins->flags = eir_val_decode_flags(v, &st->co, EIR_CALL_HAS_IMM, "call_runtime");
    ins->intrin_id = eir_vuleb(v, &st->ci);
    isig = eir_intrinsic_sig(ins->intrin_id);
    if (v->failed) {
        return 0;
    }
    if (!isig) {
        eir_vfailf(v, "unknown runtime intrinsic id %llu", (unsigned long long)ins->intrin_id);
        return 0;
    }
    cs.ptypes = isig->param_types;
    cs.nparam = isig->param_count;
    cs.rtypes = isig->ret_types;
    cs.nret = isig->ret_count;
    cs.is_tail = 0;
    cs.is_indirect = 0;
    decode_typed_call(v, st, ins, &cs);
    if (!v->failed && ins->intrin_id == EIR_INTRIN_HOST_PARALLEL_FOR) {
        validate_parallel_for_call(v, ins);
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_call_direct(EirValState* v, EirStreams* st, EirInstr* ins) {
    int is_tail = (ins->fmt == EIR_FMT_TAIL_CALL);
    EirFuncEntry cfe;
    ins->flags = eir_val_decode_flags(v, &st->co, EIR_CALL_HAS_IMM, "call");
    ins->fidx = eir_vuleb(v, &st->ci);
    if (!v->failed && ins->fidx >= v->func_count) {
        eir_vfailf(v, "call target function index %llu out of range", (unsigned long long)ins->fidx);
        return 0;
    }
    if (v->failed) {
        return 0;
    }
    memcpy(&cfe, v->ftab + (size_t)ins->fidx * sizeof(cfe), sizeof(cfe));
    if (is_tail && !eir_val_sig_returns_equal(v->sig_table, v->sig_types, cfe.sig_idx, v->cur_sig_idx)) {
        eir_vfail(v, "tail_call callee return signature does not match caller return signature");
        return 0;
    }
    decode_sig_call(v, st, ins, cfe.sig_idx, is_tail, 0);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int check_call_indirect_header(EirValState* v, const EirInstr* ins, int is_tail) {
    EirIcallTableEntry te;
    if (ins->table_idx >= v->icall_table_count) {
        eir_vfailf(v, "indirect call table index %llu out of range", (unsigned long long)ins->table_idx);
        return -1;
    }
    if (ins->sig_idx >= v->sig_count) {
        eir_vfailf(v, "indirect call sig_idx %llu out of range", (unsigned long long)ins->sig_idx);
        return -1;
    }
    memcpy(&te, v->icall_tables + (size_t)ins->table_idx * sizeof(te), sizeof(te));
    if (!eir_val_sig_equal(v->sig_table, v->sig_types, (uint32_t)ins->sig_idx, te.sig_idx)) {
        eir_vfail(v, "indirect call site signature does not match table signature");
        return -1;
    }
    if (is_tail && !eir_val_sig_returns_equal(v->sig_table, v->sig_types, (uint32_t)ins->sig_idx, v->cur_sig_idx)) {
        eir_vfail(v, "tail_call_indirect return signature does not match caller return signature");
        return -1;
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_call_indirect(EirValState* v, EirStreams* st, EirInstr* ins) {
    int is_tail = (ins->fmt == EIR_FMT_TAIL_CALL_INDIRECT);
    ins->flags = eir_val_decode_flags(v, &st->co, EIR_CALL_HAS_IMM, "indirect call");
    ins->table_idx = eir_vuleb(v, &st->ci);
    ins->sig_idx = eir_vuleb(v, &st->ci);
    if (v->failed || check_call_indirect_header(v, ins, is_tail) != 0) {
        return 0;
    }
    decode_sig_call(v, st, ins, (uint32_t)ins->sig_idx, is_tail, 1);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_shuffle_src(EirValState* v, EirStreams* st, EirInstr* ins, int is_imm, uint64_t* out_imm,
                               unsigned* reg_i) {
    if (is_imm) {
        *out_imm = eir_val_decode_imm(v, &st->ci, ins->aux);
        return;
    }
    ins->srcs[*reg_i] = eir_val_read_slot(v, &st->cr, EIR_RC_VEC);
    eir_val_cfg_use(v, EIR_RC_VEC, ins->srcs[*reg_i]);
    (*reg_i)++;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_shuffle_lanes(EirValState* v, EirCur* ci, uint64_t nlanes, unsigned max_sel) {
    uint64_t k;
    for (k = 0; k < nlanes && !v->failed; k++) {
        uint64_t sel = eir_vuleb(v, ci);
        if (!v->failed && sel != EIR_SHUF_UNDEF && sel >= max_sel) {
            eir_vfail(v, "shuffle lane selector out of range");
            return;
        }
        if (v->dis && v->dis->shuf_lane && !v->failed) {
            v->dis->shuf_lane(v->dis->ud, sel);
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int check_shuffle_header(EirValState* v, EirInstr* ins, EirCur* co) {
    eir_val_decode_types(v, co, &ins->rty, &ins->aux);
    if (v->failed) {
        return -1;
    }
    if (!eir_type_is_vec(ins->rty) || !eir_type_is_vec(ins->aux)) {
        eir_vfail(v, "shuffle operates on non-vector types");
        return -1;
    }
    if (eir_vec_elem(ins->rty) != eir_vec_elem(ins->aux)) {
        eir_vfail(v, "shuffle result and source element types differ");
        return -1;
    }
    ins->flags = eir_val_decode_flags(v, co, EIR_SHUF_HAS_SRC1 | EIR_SHUF_SRC0_IMM | EIR_SHUF_SRC1_IMM, "shuffle");
    if (v->failed) {
        return -1;
    }
    if ((ins->flags & EIR_SHUF_SRC1_IMM) && !(ins->flags & EIR_SHUF_HAS_SRC1)) {
        eir_vfail(v, "shuffle SRC1_IMM set without HAS_SRC1");
        return -1;
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_shuffle(EirValState* v, EirStreams* st, EirInstr* ins) {
    uint64_t nlanes;
    unsigned max_sel;
    unsigned reg_i = 0;
    int has_src1;

    if (check_shuffle_header(v, ins, &st->co) != 0) {
        return 1;
    }
    has_src1 = (ins->flags & EIR_SHUF_HAS_SRC1) != 0;
    ins->nret = 1;
    ins->dsts[0] = eir_val_read_slot(v, &st->cr, EIR_RC_VEC);
    decode_shuffle_src(v, st, ins, (ins->flags & EIR_SHUF_SRC0_IMM) != 0, &ins->src0_v128_idx, &reg_i);
    if (has_src1) {
        decode_shuffle_src(v, st, ins, (ins->flags & EIR_SHUF_SRC1_IMM) != 0, &ins->src1_v128_idx, &reg_i);
    }
    nlanes = eir_vuleb(v, &st->ci);
    if (!v->failed && nlanes != eir_vec_lanes(ins->rty)) {
        eir_vfail(v, "shuffle mask length does not match result vector lane count");
        return 1;
    }
    max_sel = (has_src1 ? 2u : 1u) * eir_vec_lanes(ins->aux);
    emit_disasm_instr(v, ins);
    decode_shuffle_lanes(v, &st->ci, nlanes, max_sel);
    eir_val_cfg_def(v, EIR_RC_VEC, ins->dsts[0]);
    emit_disasm_endl(v);
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int count_insertelt_base_modes(uint8_t flags) {
    return ((flags & EIR_INS_BASE_IMM) != 0) + ((flags & EIR_INS_BASE_ZERO) != 0)
           + ((flags & EIR_INS_BASE_POISON) != 0);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int check_insertelt_header(EirValState* v, EirInstr* ins, EirCur* co) {
    eir_val_decode_types(v, co, &ins->rty, &ins->aux);
    if (v->failed) {
        return -1;
    }
    if (!eir_type_is_vec(ins->rty)) {
        eir_vfail(v, "insertelt result is not a vector type");
        return -1;
    }
    if (ins->aux != eir_vec_elem(ins->rty)) {
        eir_vfail(v, "insertelt element type does not match vector lane type");
        return -1;
    }
    ins->flags = eir_val_decode_flags(
        v, co, EIR_INS_BASE_IMM | EIR_INS_ELT_IMM | EIR_INS_BASE_ZERO | EIR_INS_BASE_POISON, "insertelt");
    if (v->failed) {
        return -1;
    }
    if (count_insertelt_base_modes(ins->flags) > 1) {
        eir_vfail(v, "insertelt BASE_IMM, BASE_ZERO, and BASE_POISON are mutually exclusive");
        return -1;
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_insertelt_base(EirValState* v, EirStreams* st, EirInstr* ins, unsigned* reg_i) {
    uint8_t base_special = EIR_INS_BASE_IMM | EIR_INS_BASE_ZERO | EIR_INS_BASE_POISON;
    if ((ins->flags & base_special) == 0) {
        ins->srcs[*reg_i] = eir_val_read_slot(v, &st->cr, EIR_RC_VEC);
        eir_val_cfg_use(v, EIR_RC_VEC, ins->srcs[*reg_i]);
        (*reg_i)++;
    } else if (ins->flags & EIR_INS_BASE_IMM) {
        ins->base_v128_idx = eir_val_decode_imm(v, &st->ci, ins->rty);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_insertelt_elem(EirValState* v, EirStreams* st, EirInstr* ins, unsigned reg_i) {
    if (ins->flags & EIR_INS_ELT_IMM) {
        ins->imms[0] = eir_val_decode_imm(v, &st->ci, ins->aux);
        return;
    }
    ins->srcs[reg_i] = eir_val_read_slot(v, &st->cr, eir_type_class(ins->aux));
    eir_val_cfg_use(v, eir_type_class(ins->aux), ins->srcs[reg_i]);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_insertelt(EirValState* v, EirStreams* st, EirInstr* ins) {
    unsigned reg_i = 0;
    if (check_insertelt_header(v, ins, &st->co) != 0) {
        return 0;
    }
    ins->nret = 1;
    ins->dsts[0] = eir_val_read_slot(v, &st->cr, EIR_RC_VEC);
    decode_insertelt_base(v, st, ins, &reg_i);
    ins->lane = eir_vuleb(v, &st->ci);
    if (!v->failed && ins->lane >= eir_vec_lanes(ins->rty)) {
        eir_vfail(v, "insertelt lane index out of range");
        return 0;
    }
    decode_insertelt_elem(v, st, ins, reg_i);
    eir_val_cfg_def(v, EIR_RC_VEC, ins->dsts[0]);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_fmt_extractelt(EirValState* v, EirStreams* st, EirInstr* ins) {
    eir_val_decode_types(v, &st->co, &ins->rty, &ins->aux);
    if (!v->failed && !eir_type_is_vec(ins->aux)) {
        eir_vfail(v, "extractelt source is not a vector type");
        return 0;
    }
    if (!v->failed && ins->rty != eir_vec_elem(ins->aux)) {
        eir_vfail(v, "extractelt result type does not match vector lane type");
        return 0;
    }
    ins->nret = 1;
    ins->dsts[0] = eir_val_read_slot(v, &st->cr, eir_type_class(ins->rty));
    ins->srcs[0] = eir_val_read_slot(v, &st->cr, EIR_RC_VEC);
    eir_val_cfg_use(v, EIR_RC_VEC, ins->srcs[0]);
    ins->lane = eir_vuleb(v, &st->ci);
    if (!v->failed && ins->lane >= eir_vec_lanes(ins->aux)) {
        eir_vfail(v, "extractelt lane index out of range");
    }
    eir_val_cfg_def(v, eir_type_class(ins->rty), ins->dsts[0]);
    return 0;
}

typedef int (*EirValFmtFn)(EirValState* v, EirStreams* st, EirInstr* ins);

static const EirValFmtFn s_fmt_decoders[] = {
    [EIR_FMT_VAL] = eir_val_decode_fmt_val,
    [EIR_FMT_LOAD] = decode_fmt_load,
    [EIR_FMT_STORE] = decode_fmt_store,
    [EIR_FMT_MEMSET] = decode_fmt_memset,
    [EIR_FMT_ALLOCA] = decode_fmt_alloca,
    [EIR_FMT_CMP] = eir_val_decode_fmt_cmp,
    [EIR_FMT_BR] = decode_fmt_br,
    [EIR_FMT_BR_COND] = decode_fmt_br_cond,
    [EIR_FMT_BR_CMP] = eir_val_decode_fmt_brcmp,
    [EIR_FMT_SWITCH] = decode_fmt_switch,
    [EIR_FMT_RET] = decode_fmt_ret,
    [EIR_FMT_NULLARY] = decode_fmt_nullary,
    [EIR_FMT_MOV] = decode_fmt_mov,
    [EIR_FMT_MOV_IMM] = decode_fmt_mov_imm,
    [EIR_FMT_PCOPY] = decode_fmt_pcopy,
    [EIR_FMT_CALL_MATH] = decode_fmt_call_math,
    [EIR_FMT_CALL_RUNTIME] = decode_fmt_call_runtime,
    [EIR_FMT_CALL_INTERNAL] = decode_fmt_call_direct,
    [EIR_FMT_TAIL_CALL] = decode_fmt_call_direct,
    [EIR_FMT_CALL_INDIRECT] = decode_fmt_call_indirect,
    [EIR_FMT_TAIL_CALL_INDIRECT] = decode_fmt_call_indirect,
    [EIR_FMT_SHUFFLE] = decode_fmt_shuffle,
    [EIR_FMT_INSERTELT] = decode_fmt_insertelt,
    [EIR_FMT_EXTRACTELT] = decode_fmt_extractelt,
};

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void advance_block_after_term(EirValState* v, const EirCur* co) {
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

static void finish_decoded_instr(EirValState* v, const EirCur* co, const EirInstr* ins, int streamed) {
    if (!streamed) {
        emit_disasm_instr(v, ins);
        emit_disasm_endl(v);
    }
    if (eir_op_is_terminator(ins->op)) {
        advance_block_after_term(v, co);
    } else {
        v->last_was_term = 0;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir_val_decode_instr(EirValState* v, EirStreams* st) {
    EirInstr ins;
    uint8_t opb;
    int streamed;

    memset(&ins, 0, sizeof(ins));
    if (v->cur_bb >= v->bb_count) {
        eir_vfail(v, "instructions continue past declared bb_count");
        return;
    }
    opb = eir_vu8(v, &st->co);
    if (v->failed) {
        return;
    }
    if (opb >= EIR_OP_COUNT) {
        eir_vfailf(v, "unknown EIR opcode byte %u", opb);
        return;
    }
    ins.op = (EirOp)opb;
    ins.fmt = eir_op_fmt(ins.op);
    v->instr_count++;

    streamed = s_fmt_decoders[ins.fmt](v, st, &ins);
    if (!v->failed) {
        finish_decoded_instr(v, &st->co, &ins, streamed);
    }
}
