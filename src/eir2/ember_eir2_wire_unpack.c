// ember_eir2_wire_unpack.c — hostile-input-safe EIR v2 wire unpacker
// (packed v7 -> canonical v6).
//
// Pure C, zero LLVM dependencies.

#include "ember_eir2_wire_internal.h"

#define WIRE_MAX_SWITCH_CASES 524288u

typedef struct {
    const Eir2WireHeader* wh;
    const uint8_t* pay;
    const uint8_t* sig_table;
    const uint8_t* sig_types;
    const UnpackFuncMeta* meta;
    WireLayout L;

    int use_mtf;
    int use_disp_delta;

    Eir2SigEntry cur_sig;
    uint32_t cur_bb;
    uint32_t bb_count;
    uint16_t int_slots;
    Eir2Mtf mtf_i;
    Eir2Mtf mtf_v;
    int64_t last_disp[EIR2_MAX_SLOTS + 1u];

    Eir2Cur cur[WS_COUNT];
    WBuf o_ops;
    WBuf o_regs;
    WBuf o_imms;

    int failed;
    char* err;
    size_t errlen;
} UnpackCtx;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void unpack_fail(UnpackCtx* u, const char* msg) {
    if (!u->failed) {
        u->failed = 1;
        eir2_wire_fail(u->err, u->errlen, msg);
    }
}

static unsigned unpack_slot(UnpackCtx* u, Eir2RegClass cls) {
    Eir2Cur* src = (cls == EIR2_RC_INT) ? &u->cur[WS_IREGS] : &u->cur[WS_VREGS];
    unsigned raw = eir2_cur_slot(src);
    if (src->overrun) {
        unpack_fail(u, "wire v7: reg stream overrun or invalid slot");
        return 0;
    }
    unsigned slot = raw;
    if (u->use_mtf) {
        Eir2Mtf* m = (cls == EIR2_RC_INT) ? &u->mtf_i : &u->mtf_v;
        if (eir2_mtf_decode(m, raw, &slot) != 0) {
            unpack_fail(u, "wire v7: MTF position out of range");
            return 0;
        }
    }
    wbuf_slot(&u->o_regs, slot);
    return slot;
}

static void unpack_typed_imm(UnpackCtx* u, Eir2Type ty) {
    if (eir2_wire_imm_is_int(ty)) {
        int64_t v = eir2_cur_sleb(&u->cur[WS_IIMM]);
        wbuf_sleb(&u->o_imms, v);
        if (u->cur[WS_IIMM].overrun) {
            unpack_fail(u, "wire v7: int_imm stream overrun");
        }
        return;
    }
    uint64_t idx = eir2_cur_uleb(&u->cur[WS_CIDX]);
    wbuf_uleb(&u->o_imms, idx);
    if (u->cur[WS_CIDX].overrun) {
        unpack_fail(u, "wire v7: cidx stream overrun");
    }
}

static void unpack_br_target(UnpackCtx* u) {
    int64_t delta = eir2_cur_sleb(&u->cur[WS_BR]);
    if (u->cur[WS_BR].overrun) {
        unpack_fail(u, "wire v7: br_delta stream overrun");
        return;
    }
    if (delta < -(int64_t)u->cur_bb || delta >= (int64_t)u->bb_count - (int64_t)u->cur_bb) {
        unpack_fail(u, "wire v7: branch delta out of range");
        return;
    }
    wbuf_uleb(&u->o_imms, (uint64_t)((int64_t)u->cur_bb + delta));
}

static void unpack_disp(UnpackCtx* u, int has_base, unsigned base_slot) {
    int64_t v = eir2_cur_sleb(&u->cur[WS_DISP]);
    if (u->cur[WS_DISP].overrun) {
        unpack_fail(u, "wire v7: disp stream overrun");
        return;
    }
    if (!u->use_disp_delta) {
        wbuf_sleb(&u->o_imms, v);
        return;
    }
    unsigned key = has_base ? (base_slot + 1u) : 0u;
    if (key > u->int_slots) {
        unpack_fail(u, "wire v7: disp delta base slot out of range");
        return;
    }
    int64_t disp = (int64_t)((uint64_t)u->last_disp[key] + (uint64_t)v);
    u->last_disp[key] = disp;
    wbuf_sleb(&u->o_imms, disp);
}

static void unpack_copy_immmask(UnpackCtx* u, unsigned count, int has_imm, uint8_t mask[8]) {
    memset(mask, 0, 8);
    if (!has_imm) {
        return;
    }
    unsigned nb = (count + 7u) / 8u;
    for (unsigned i = 0; i < nb; i++) {
        mask[i] = eir2_cur_u8(&u->cur[WS_OPS]);
        wbuf_u8(&u->o_ops, mask[i]);
    }
}

static void unpack_mem_addr(UnpackCtx* u, uint8_t fl) {
    unsigned base = 0;
    if (fl & EIR2_MEM_HAS_BASE) {
        base = unpack_slot(u, EIR2_RC_INT);
    }
    if (fl & EIR2_MEM_HAS_INDEX) {
        unpack_slot(u, EIR2_RC_INT);
    }
    unpack_disp(u, (fl & EIR2_MEM_HAS_BASE) != 0, base);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int unpack_val_header(UnpackCtx* u, Eir2Op op, Eir2Type* out_rty, Eir2Type* out_aux, unsigned* out_nsrc) {
    unsigned compact_arity = eir2_wire_compact_val_arity(op);
    if (compact_arity != 0) {
        uint8_t desc = eir2_cur_u8(&u->cur[WS_OPS]);
        if (desc & 0xC0u) {
            unpack_fail(u, "wire v7: reserved bits in compact FMT_VAL descriptor");
            return 0;
        }
        *out_rty = (Eir2Type)(desc & 0x0fu);
        *out_aux = *out_rty;
        *out_nsrc = compact_arity;
        wbuf_u8(&u->o_ops, (uint8_t)((uint8_t)*out_rty | ((uint8_t)*out_aux << 4)));
        wbuf_u8(&u->o_ops, (uint8_t)(compact_arity | (desc & (EIR2_VAL_HAS_IMM | EIR2_VAL_FLAG_NNAN))));
        return (desc & EIR2_VAL_HAS_IMM) != 0;
    }
    uint8_t types = eir2_cur_u8(&u->cur[WS_OPS]);
    uint8_t nsrcf = eir2_cur_u8(&u->cur[WS_OPS]);
    *out_rty = (Eir2Type)(types & 0x0fu);
    *out_aux = (Eir2Type)(types >> 4);
    *out_nsrc = nsrcf & EIR2_VAL_NSRC_MASK;
    wbuf_u8(&u->o_ops, types);
    wbuf_u8(&u->o_ops, nsrcf);
    return (nsrcf & EIR2_VAL_HAS_IMM) != 0;
}

static void unpack_fmt_val(UnpackCtx* u, Eir2Op op) {
    Eir2Type rty = EIR2_T_VOID;
    Eir2Type aux = EIR2_T_VOID;
    unsigned nsrc = 0;
    uint8_t immmask[8];
    int has_imm = unpack_val_header(u, op, &rty, &aux, &nsrc);
    if (u->failed || !eir2_type_is_valid_value(rty) || !eir2_type_is_valid_value(aux)) {
        unpack_fail(u, "wire v7: invalid FMT_VAL result or aux type");
        return;
    }
    unpack_copy_immmask(u, nsrc, has_imm, immmask);
    unpack_slot(u, eir2_type_class(rty));
    for (unsigned i = 0; i < nsrc && !u->failed; i++) {
        if (eir2_mask_bit(immmask, i)) {
            unpack_typed_imm(u, aux);
        } else {
            unpack_slot(u, eir2_val_src_class(op, rty, aux, i));
        }
    }
}

static int unpack_mem_header(UnpackCtx* u, Eir2Type* out_rty, uint8_t* out_fl) {
    uint8_t ty = eir2_cur_u8(&u->cur[WS_OPS]);
    uint8_t fl = eir2_cur_u8(&u->cur[WS_OPS]);
    Eir2Type rty = (Eir2Type)(ty & 0x0fu);
    if (!eir2_type_is_valid_value(rty)) {
        unpack_fail(u, "wire v7: invalid mem op type");
        return -1;
    }
    wbuf_u8(&u->o_ops, ty);
    wbuf_u8(&u->o_ops, fl);
    *out_rty = rty;
    *out_fl = fl;
    return 0;
}

static void unpack_fmt_load(UnpackCtx* u, Eir2Op op) {
    (void)op;
    Eir2Type rty;
    uint8_t fl;
    if (unpack_mem_header(u, &rty, &fl) != 0) {
        return;
    }
    unpack_slot(u, eir2_type_class(rty));
    unpack_mem_addr(u, fl);
}

static void unpack_fmt_store(UnpackCtx* u, Eir2Op op) {
    (void)op;
    Eir2Type rty;
    uint8_t fl;
    if (unpack_mem_header(u, &rty, &fl) != 0) {
        return;
    }
    if (!(fl & EIR2_STORE_VAL_IMM)) {
        unpack_slot(u, eir2_type_class(rty));
    }
    unpack_mem_addr(u, fl);
    if (fl & EIR2_STORE_VAL_IMM) {
        unpack_typed_imm(u, rty);
    }
}

static void unpack_fmt_memset(UnpackCtx* u, Eir2Op op) {
    (void)op;
    uint8_t fl = eir2_cur_u8(&u->cur[WS_OPS]);
    wbuf_u8(&u->o_ops, fl);
    unpack_mem_addr(u, fl & EIR2_MEM_HAS_BASE);
    wbuf_sleb(&u->o_imms, eir2_cur_sleb(&u->cur[WS_OTHER]));
    wbuf_uleb(&u->o_imms, eir2_cur_uleb(&u->cur[WS_OTHER]));
}

static void unpack_fmt_alloca(UnpackCtx* u, Eir2Op op) {
    (void)op;
    unpack_slot(u, EIR2_RC_INT);
    wbuf_uleb(&u->o_imms, eir2_cur_uleb(&u->cur[WS_OTHER]));
    wbuf_uleb(&u->o_imms, eir2_cur_uleb(&u->cur[WS_OTHER]));
}

static void unpack_cmp_operands(UnpackCtx* u, Eir2Type oty, uint8_t fl) {
    unpack_slot(u, eir2_type_class(oty));
    if (fl & EIR2_CMP_B_IMM) {
        unpack_typed_imm(u, oty);
    } else {
        unpack_slot(u, eir2_type_class(oty));
    }
}

static void unpack_fmt_cmp(UnpackCtx* u, Eir2Op op) {
    (void)op;
    uint8_t types = eir2_cur_u8(&u->cur[WS_OPS]);
    uint8_t pf = eir2_cur_u8(&u->cur[WS_OPS]);
    Eir2Type rty = (Eir2Type)(types & 0x0fu);
    Eir2Type aux = (Eir2Type)(types >> 4);
    uint8_t fl = (pf & 0x80u) ? EIR2_CMP_B_IMM : 0u;
    if (!eir2_type_is_valid_value(rty) || !eir2_type_is_valid_value(aux)) {
        unpack_fail(u, "wire v7: invalid cmp type");
        return;
    }
    wbuf_u8(&u->o_ops, types);
    wbuf_u8(&u->o_ops, pf & 0x7fu);
    wbuf_u8(&u->o_ops, fl);
    unpack_slot(u, eir2_type_class(rty));
    unpack_cmp_operands(u, aux, fl);
}

static void unpack_fmt_br(UnpackCtx* u, Eir2Op op) {
    (void)op;
    unpack_br_target(u);
}

static void unpack_fmt_br_cond(UnpackCtx* u, Eir2Op op) {
    (void)op;
    unpack_slot(u, EIR2_RC_INT);
    unpack_br_target(u);
    unpack_br_target(u);
}

static void unpack_fmt_brcmp(UnpackCtx* u, Eir2Op op) {
    (void)op;
    uint8_t oty_b = eir2_cur_u8(&u->cur[WS_OPS]);
    uint8_t pf = eir2_cur_u8(&u->cur[WS_OPS]);
    Eir2Type oty = (Eir2Type)(oty_b & 0x0fu);
    uint8_t fl = (pf & 0x80u) ? EIR2_CMP_B_IMM : 0u;
    if (!eir2_type_is_valid_value(oty)) {
        unpack_fail(u, "wire v7: invalid br_cmp type");
        return;
    }
    wbuf_u8(&u->o_ops, oty_b);
    wbuf_u8(&u->o_ops, pf & 0x7fu);
    wbuf_u8(&u->o_ops, fl);
    unpack_cmp_operands(u, oty, fl);
    unpack_br_target(u);
    unpack_br_target(u);
}

static void unpack_fmt_switch(UnpackCtx* u, Eir2Op op) {
    (void)op;
    wbuf_u8(&u->o_ops, eir2_cur_u8(&u->cur[WS_OPS]));
    unpack_slot(u, EIR2_RC_INT);
    uint64_t ncases = eir2_cur_uleb(&u->cur[WS_OTHER]);
    if (u->cur[WS_OTHER].overrun || ncases >= WIRE_MAX_SWITCH_CASES) {
        unpack_fail(u, "wire v7: switch case count out of range");
        return;
    }
    wbuf_uleb(&u->o_imms, ncases);
    unpack_br_target(u);
    for (uint64_t k = 0; k < ncases && !u->failed; k++) {
        wbuf_sleb(&u->o_imms, eir2_cur_sleb(&u->cur[WS_IIMM]));
        unpack_br_target(u);
    }
}

static void unpack_fmt_ret(UnpackCtx* u, Eir2Op op) {
    (void)op;
    unsigned nret = u->cur_sig.ret_count;
    const uint8_t* rtypes = u->sig_types + u->cur_sig.types_off + u->cur_sig.param_count;
    uint8_t immmask[8] = { 0 };
    if (nret > 0) {
        uint8_t fl = eir2_cur_u8(&u->cur[WS_OPS]);
        wbuf_u8(&u->o_ops, fl);
        unpack_copy_immmask(u, nret, (fl & EIR2_RET_HAS_IMM) != 0, immmask);
    }
    for (unsigned i = 0; i < nret && !u->failed; i++) {
        Eir2Type rt = (Eir2Type)rtypes[i];
        if (!eir2_type_is_valid_value(rt)) {
            unpack_fail(u, "wire v7: invalid ret type in signature");
            return;
        }
        if (eir2_mask_bit(immmask, i)) {
            unpack_typed_imm(u, rt);
        } else {
            unpack_slot(u, eir2_type_class(rt));
        }
    }
}

static void unpack_fmt_nullary(UnpackCtx* u, Eir2Op op) {
    (void)u;
    (void)op;
}

static void unpack_fmt_mov(UnpackCtx* u, Eir2Op op) {
    (void)op;
    uint8_t ty = eir2_cur_u8(&u->cur[WS_OPS]);
    Eir2Type rty = (Eir2Type)(ty & 0x0fu);
    if (!eir2_type_is_valid_value(rty)) {
        unpack_fail(u, "wire v7: invalid mov type");
        return;
    }
    Eir2RegClass cls = eir2_type_class(rty);
    wbuf_u8(&u->o_ops, ty);
    unpack_slot(u, cls);
    unpack_slot(u, cls);
}

static void unpack_fmt_mov_imm(UnpackCtx* u, Eir2Op op) {
    (void)op;
    uint8_t ty = eir2_cur_u8(&u->cur[WS_OPS]);
    Eir2Type rty = (Eir2Type)(ty & 0x0fu);
    if (!eir2_type_is_valid_value(rty) || (ty & 0xf0u) != 0) {
        unpack_fail(u, "wire v7: invalid mov_imm type");
        return;
    }
    wbuf_u8(&u->o_ops, (uint8_t)((uint8_t)rty | ((uint8_t)rty << 4)));
    unpack_slot(u, eir2_type_class(rty));
    unpack_typed_imm(u, rty);
}

static void unpack_fmt_pcopy(UnpackCtx* u, Eir2Op op) {
    (void)op;
    uint64_t count = eir2_cur_uleb(&u->cur[WS_OTHER]);
    if (u->cur[WS_OTHER].overrun || count == 0 || count > EIR2_MAX_PCOPY_MOVES) {
        unpack_fail(u, "wire v7: pcopy count out of range");
        return;
    }
    wbuf_uleb(&u->o_imms, count);
    for (uint64_t k = 0; k < count && !u->failed; k++) {
        uint8_t desc = eir2_cur_u8(&u->cur[WS_OPS]);
        Eir2Type mt = (Eir2Type)(desc & 0x0fu);
        if (!eir2_type_is_valid_value(mt)) {
            unpack_fail(u, "wire v7: invalid pcopy move type");
            return;
        }
        wbuf_u8(&u->o_ops, desc);
        unpack_slot(u, eir2_type_class(mt));
        if (desc & EIR2_PCOPY_IS_IMM) {
            unpack_typed_imm(u, mt);
        } else {
            unpack_slot(u, eir2_type_class(mt));
        }
    }
}

typedef struct {
    const Eir2Type* ptypes;
    unsigned nparam;
    const Eir2Type* rtypes;
    unsigned nret;
    int is_tail;
    int is_indirect;
} UnpackCallView;

static void unpack_call_arg(UnpackCtx* u, const uint8_t immmask[8], unsigned i, Eir2Type pty) {
    if (eir2_mask_bit(immmask, i)) {
        unpack_typed_imm(u, pty);
    } else {
        unpack_slot(u, eir2_type_class(pty));
    }
}

static void unpack_typed_call_body(UnpackCtx* u, uint8_t fl, const UnpackCallView* cv) {
    uint8_t immmask[8];
    unpack_copy_immmask(u, cv->nparam, (fl & EIR2_CALL_HAS_IMM) != 0, immmask);
    for (unsigned i = 0; !cv->is_tail && i < cv->nret && !u->failed; i++) {
        unpack_slot(u, eir2_type_class(cv->rtypes[i]));
    }
    if (cv->is_indirect && !u->failed) {
        unpack_slot(u, EIR2_RC_INT);
    }
    for (unsigned i = 0; i < cv->nparam && !u->failed; i++) {
        unpack_call_arg(u, immmask, i, cv->ptypes[i]);
    }
}

static int load_valid_sig_types(UnpackCtx* u, const uint8_t* src, unsigned count, Eir2Type* dst) {
    for (unsigned i = 0; i < count; i++) {
        dst[i] = (Eir2Type)src[i];
        if (!eir2_type_is_valid_value(dst[i])) {
            unpack_fail(u, "wire v7: invalid call signature type");
            return -1;
        }
    }
    return 0;
}

static void unpack_sig_call(UnpackCtx* u, uint8_t fl, uint32_t sig_idx, int is_tail, int is_indirect) {
    Eir2SigEntry se;
    Eir2Type ptypes[EIR2_MAX_PARAMS];
    Eir2Type rtypes[EIR2_MAX_RETURNS];
    memcpy(&se, u->sig_table + (size_t)sig_idx * sizeof(se), sizeof(se));
    if (load_valid_sig_types(u, u->sig_types + se.types_off, se.param_count, ptypes) != 0
        || load_valid_sig_types(u, u->sig_types + se.types_off + se.param_count, se.ret_count, rtypes) != 0) {
        return;
    }
    UnpackCallView cv = { ptypes, se.param_count, rtypes, se.ret_count, is_tail, is_indirect };
    unpack_typed_call_body(u, fl, &cv);
}

static void unpack_fmt_call_math(UnpackCtx* u, Eir2Op op) {
    (void)op;
    uint8_t callee = eir2_cur_u8(&u->cur[WS_OPS]);
    uint8_t ty = eir2_cur_u8(&u->cur[WS_OPS]);
    uint8_t nsrcf = eir2_cur_u8(&u->cur[WS_OPS]);
    Eir2Type rty = (Eir2Type)(ty & 0x0fu);
    unsigned nsrc = nsrcf & EIR2_VAL_NSRC_MASK;
    uint8_t immmask[8];
    if (!eir2_type_is_fp_or_fvec(rty)) {
        unpack_fail(u, "wire v7: invalid call_math type");
        return;
    }
    wbuf_u8(&u->o_ops, callee);
    wbuf_u8(&u->o_ops, ty);
    wbuf_u8(&u->o_ops, nsrcf);
    unpack_copy_immmask(u, nsrc, (nsrcf & EIR2_VAL_HAS_IMM) != 0, immmask);
    unpack_slot(u, EIR2_RC_VEC);
    for (unsigned i = 0; i < nsrc && !u->failed; i++) {
        unpack_call_arg(u, immmask, i, rty);
    }
}

static void unpack_fmt_call_runtime(UnpackCtx* u, Eir2Op op) {
    (void)op;
    uint8_t fl = eir2_cur_u8(&u->cur[WS_OPS]);
    uint64_t id = eir2_cur_uleb(&u->cur[WS_OTHER]);
    const Eir2IntrinsicSig* isig = eir2_intrinsic_sig(id);
    if (u->cur[WS_OTHER].overrun || !isig) {
        unpack_fail(u, "wire v7: invalid runtime intrinsic id");
        return;
    }
    wbuf_u8(&u->o_ops, fl);
    wbuf_uleb(&u->o_imms, id);
    UnpackCallView cv = { isig->param_types, isig->param_count, isig->ret_types, isig->ret_count, 0, 0 };
    unpack_typed_call_body(u, fl, &cv);
}

static void unpack_fmt_call_sig(UnpackCtx* u, Eir2Op op) {
    int is_ind = (op == EIR2_OP_CALL_INDIRECT || op == EIR2_OP_TAIL_CALL_INDIRECT);
    int is_tail = (op == EIR2_OP_TAIL_CALL || op == EIR2_OP_TAIL_CALL_INDIRECT);
    uint8_t fl = eir2_cur_u8(&u->cur[WS_OPS]);
    uint64_t primary = eir2_cur_uleb(&u->cur[WS_OTHER]);
    uint64_t sidx = is_ind ? eir2_cur_uleb(&u->cur[WS_OTHER]) : 0u;
    if (u->cur[WS_OTHER].overrun || (is_ind ? (sidx >= u->wh->sig_count) : (primary >= u->wh->func_count))) {
        unpack_fail(u, "wire v7: call target or sig out of range");
        return;
    }
    wbuf_u8(&u->o_ops, fl);
    wbuf_uleb(&u->o_imms, primary);
    if (is_ind) {
        wbuf_uleb(&u->o_imms, sidx);
    }
    uint32_t sig_id = is_ind ? (uint32_t)sidx : u->meta[primary].sig_idx;
    unpack_sig_call(u, fl, sig_id, is_tail, is_ind);
}

static void unpack_shuffle_src(UnpackCtx* u, Eir2Type aux, int is_imm) {
    if (is_imm) {
        unpack_typed_imm(u, aux);
    } else {
        unpack_slot(u, EIR2_RC_VEC);
    }
}

static void unpack_fmt_shuffle(UnpackCtx* u, Eir2Op op) {
    (void)op;
    uint8_t types = eir2_cur_u8(&u->cur[WS_OPS]);
    uint8_t fl = eir2_cur_u8(&u->cur[WS_OPS]);
    Eir2Type rty = (Eir2Type)(types & 0x0fu);
    Eir2Type aux = (Eir2Type)(types >> 4);
    unsigned nlanes = eir2_vec_lanes(rty);
    if (nlanes == 0 || !eir2_type_is_vec(aux)) {
        unpack_fail(u, "wire v7: invalid shuffle types");
        return;
    }
    wbuf_u8(&u->o_ops, types);
    wbuf_u8(&u->o_ops, fl);
    unpack_slot(u, EIR2_RC_VEC);
    unpack_shuffle_src(u, aux, (fl & EIR2_SHUF_SRC0_IMM) != 0);
    if (fl & EIR2_SHUF_HAS_SRC1) {
        unpack_shuffle_src(u, aux, (fl & EIR2_SHUF_SRC1_IMM) != 0);
    }
    wbuf_uleb(&u->o_imms, nlanes);
    for (unsigned k = 0; k < nlanes && !u->failed; k++) {
        wbuf_uleb(&u->o_imms, eir2_cur_uleb(&u->cur[WS_OTHER]));
    }
}

static void unpack_fmt_insertelt(UnpackCtx* u, Eir2Op op) {
    (void)op;
    uint8_t types = eir2_cur_u8(&u->cur[WS_OPS]);
    uint8_t fl = eir2_cur_u8(&u->cur[WS_OPS]);
    Eir2Type rty = (Eir2Type)(types & 0x0fu);
    Eir2Type ety = (Eir2Type)(types >> 4);
    uint8_t base_special = EIR2_INS_BASE_IMM | EIR2_INS_BASE_ZERO | EIR2_INS_BASE_POISON;
    if (!eir2_type_is_vec(rty) || !eir2_type_is_valid_value(ety)) {
        unpack_fail(u, "wire v7: invalid insertelt types");
        return;
    }
    wbuf_u8(&u->o_ops, types);
    wbuf_u8(&u->o_ops, fl);
    unpack_slot(u, EIR2_RC_VEC);
    if ((fl & base_special) == 0) {
        unpack_slot(u, EIR2_RC_VEC);
    } else if (fl & EIR2_INS_BASE_IMM) {
        unpack_typed_imm(u, rty);
    }
    if (fl & EIR2_INS_ELT_IMM) {
        unpack_typed_imm(u, ety);
    } else {
        unpack_slot(u, eir2_type_class(ety));
    }
    wbuf_uleb(&u->o_imms, eir2_cur_uleb(&u->cur[WS_OTHER]));
}

static void unpack_fmt_extractelt(UnpackCtx* u, Eir2Op op) {
    (void)op;
    uint8_t types = eir2_cur_u8(&u->cur[WS_OPS]);
    Eir2Type rty = (Eir2Type)(types & 0x0fu);
    if (!eir2_type_is_valid_value(rty)) {
        unpack_fail(u, "wire v7: invalid extractelt type");
        return;
    }
    wbuf_u8(&u->o_ops, types);
    unpack_slot(u, eir2_type_class(rty));
    unpack_slot(u, EIR2_RC_VEC);
    wbuf_uleb(&u->o_imms, eir2_cur_uleb(&u->cur[WS_OTHER]));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

typedef void (*UnpackFmtFn)(UnpackCtx*, Eir2Op);

static const UnpackFmtFn s_unpack_fmt[] = {
    [EIR2_FMT_VAL] = unpack_fmt_val,
    [EIR2_FMT_LOAD] = unpack_fmt_load,
    [EIR2_FMT_STORE] = unpack_fmt_store,
    [EIR2_FMT_MEMSET] = unpack_fmt_memset,
    [EIR2_FMT_ALLOCA] = unpack_fmt_alloca,
    [EIR2_FMT_CMP] = unpack_fmt_cmp,
    [EIR2_FMT_BR] = unpack_fmt_br,
    [EIR2_FMT_BR_COND] = unpack_fmt_br_cond,
    [EIR2_FMT_BR_CMP] = unpack_fmt_brcmp,
    [EIR2_FMT_SWITCH] = unpack_fmt_switch,
    [EIR2_FMT_RET] = unpack_fmt_ret,
    [EIR2_FMT_NULLARY] = unpack_fmt_nullary,
    [EIR2_FMT_MOV] = unpack_fmt_mov,
    [EIR2_FMT_MOV_IMM] = unpack_fmt_mov_imm,
    [EIR2_FMT_PCOPY] = unpack_fmt_pcopy,
    [EIR2_FMT_CALL_MATH] = unpack_fmt_call_math,
    [EIR2_FMT_CALL_RUNTIME] = unpack_fmt_call_runtime,
    [EIR2_FMT_CALL_INTERNAL] = unpack_fmt_call_sig,
    [EIR2_FMT_TAIL_CALL] = unpack_fmt_call_sig,
    [EIR2_FMT_CALL_INDIRECT] = unpack_fmt_call_sig,
    [EIR2_FMT_TAIL_CALL_INDIRECT] = unpack_fmt_call_sig,
    [EIR2_FMT_SHUFFLE] = unpack_fmt_shuffle,
    [EIR2_FMT_INSERTELT] = unpack_fmt_insertelt,
    [EIR2_FMT_EXTRACTELT] = unpack_fmt_extractelt,
};

static void unpack_one_instr(UnpackCtx* u) {
    if (u->cur_bb >= u->bb_count) {
        unpack_fail(u, "wire v7: instruction after final basic block");
        return;
    }
    uint8_t raw_op = eir2_cur_u8(&u->cur[WS_OPS]);
    if (raw_op >= EIR2_OP_COUNT) {
        unpack_fail(u, "wire v7: unknown opcode");
        return;
    }
    Eir2Op op = (Eir2Op)raw_op;
    wbuf_u8(&u->o_ops, raw_op);
    s_unpack_fmt[eir2_op_fmt(op)](u, op);
    if (eir2_op_is_terminator(op)) {
        u->cur_bb++;
    }
}

static int check_func_cursors_clean(const UnpackCtx* u) {
    for (unsigned s = 0; s < WS_COUNT; s++) {
        if (u->cur[s].overrun || !eir2_cur_at_end(&u->cur[s])) {
            return 0;
        }
    }
    return 1;
}

static void init_func_unpack_state(UnpackCtx* u, const UnpackFuncMeta* fm) {
    memcpy(&u->cur_sig, u->sig_table + (size_t)fm->sig_idx * sizeof(Eir2SigEntry), sizeof(Eir2SigEntry));
    u->cur_bb = 0;
    u->bb_count = fm->bb_count;
    u->int_slots = fm->int_slots;
    if (u->use_mtf) {
        eir2_mtf_init(&u->mtf_i, fm->int_slots);
        eir2_mtf_init(&u->mtf_v, fm->vec_slots);
    }
    if (u->use_disp_delta) {
        memset(u->last_disp, 0, ((size_t)fm->int_slots + 1u) * sizeof(int64_t));
    }
    for (unsigned s = 0; s < WS_COUNT; s++) {
        eir2_cur_init(&u->cur[s], u->pay + u->L.stream_off[s], fm->off[s], fm->len[s]);
    }
}

static void unpack_function(UnpackCtx* u, uint32_t fi, Eir2FuncEntry* out_fe) {
    const UnpackFuncMeta* fm = &u->meta[fi];
    init_func_unpack_state(u, fm);
    size_t s_ops = u->o_ops.len;
    size_t s_regs = u->o_regs.len;
    size_t s_imms = u->o_imms.len;

    while (!eir2_cur_at_end(&u->cur[WS_OPS]) && !u->failed) {
        unpack_one_instr(u);
    }
    if (!u->failed && u->cur_bb != u->bb_count) {
        unpack_fail(u, "wire v7: basic block count mismatch");
    }
    if (!u->failed && !check_func_cursors_clean(u)) {
        unpack_fail(u, "wire v7: function stream overrun or trailing bytes");
    }
    if (u->o_ops.oom || u->o_regs.oom || u->o_imms.oom) {
        unpack_fail(u, "wire v7: unpacked payload exceeds size limit or OOM");
    }
    *out_fe = (Eir2FuncEntry) { fm->sig_idx,
                                (uint32_t)s_ops,
                                (uint32_t)(u->o_ops.len - s_ops),
                                (uint32_t)s_regs,
                                (uint32_t)(u->o_regs.len - s_regs),
                                (uint32_t)s_imms,
                                (uint32_t)(u->o_imms.len - s_imms),
                                fm->bb_count,
                                fm->int_slots,
                                fm->vec_slots };
}

static int assemble_v6_output(const UnpackCtx* u, const Eir2FuncEntry* ftab, uint8_t** out_buf, size_t* out_size) {
    Eir2SectionHeader h;
    WBuf out = { 0 };
    memset(&h, 0, sizeof(h));
    memcpy(h.magic, u->wh->magic, 4);
    h.version = EIR2_VERSION;
    h.flags = u->wh->flags & EIR2_FLAGS_KNOWN;
    h.entry_func = u->wh->entry_func;
    h.func_count = u->wh->func_count;
    h.sig_count = u->wh->sig_count;
    h.icall_table_count = u->wh->icall_table_count;
    h.icall_entry_count = u->wh->icall_entry_count;
    h.v128_count = u->wh->v128_count;
    h.f64_count = u->wh->f64_count;
    h.f32_count = u->wh->f32_count;
    h.sig_types_size = u->wh->sig_types_size;
    h.ops_size = (uint32_t)u->o_ops.len;
    h.regs_size = (uint32_t)u->o_regs.len;
    h.imms_size = (uint32_t)u->o_imms.len;

    wbuf_bytes(&out, &h, sizeof(h));
    wbuf_bytes(&out, u->pay + sizeof(Eir2WireHeader), u->L.prefix_len);
    wbuf_bytes(&out, ftab, (size_t)h.func_count * sizeof(Eir2FuncEntry));
    wbuf_bytes(&out, u->o_ops.data, u->o_ops.len);
    wbuf_bytes(&out, u->o_regs.data, u->o_regs.len);
    wbuf_bytes(&out, u->o_imms.data, u->o_imms.len);
    if (out.oom) {
        wbuf_free(&out);
        return -1;
    }
    *out_buf = out.data;
    *out_size = out.len;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int run_unpack_all(UnpackCtx* u, Eir2FuncEntry* ftab, uint8_t** out_buf, size_t* out_size) {
    for (uint32_t fi = 0; fi < u->wh->func_count && !u->failed; fi++) {
        unpack_function(u, fi, &ftab[fi]);
    }
    if (u->failed) {
        return -1;
    }
    if (assemble_v6_output(u, ftab, out_buf, out_size) != 0) {
        return eir2_wire_fail(u->err, u->errlen, "wire v7: failed assembling v6 payload");
    }
    return 0;
}

int eir2_wire_unpack(const uint8_t* v7_pay, size_t v7_size, Eir2WireOut* out, char* err, size_t errlen) {
    Eir2WireHeader wh;
    WireLayout L;
    int rc = -1;

    if (!out || !out->data || !out->size) {
        return eir2_wire_fail(err, errlen, "wire v7: NULL output pointer");
    }
    *out->data = NULL;
    *out->size = 0;
    if (eir2_wire_validate_header(v7_pay, v7_size, &wh, &L, err, errlen) != 0
        || eir2_wire_validate_sigs(&wh, v7_pay + L.sig_tab_off, err, errlen) != 0) {
        return -1;
    }
    UnpackCtx* u = (UnpackCtx*)calloc(1, sizeof(*u));
    UnpackFuncMeta* meta = (UnpackFuncMeta*)calloc(wh.func_count, sizeof(*meta));
    Eir2FuncEntry* ftab = (Eir2FuncEntry*)calloc(wh.func_count, sizeof(*ftab));
    if (!u || !meta || !ftab) {
        free(u);
        free(meta);
        free(ftab);
        return eir2_wire_fail(err, errlen, "wire v7: out of memory");
    }
    if (eir2_wire_decode_soa_ftab(&wh, v7_pay + L.ftab_off, meta, err, errlen) == 0) {
        u->wh = &wh;
        u->pay = v7_pay;
        u->L = L;
        u->sig_table = v7_pay + L.sig_tab_off;
        u->sig_types = v7_pay + L.sig_types_off;
        u->meta = meta;
        u->use_mtf = (wh.flags & EIR2_WIRE_FLAG_REG_MTF) != 0;
        u->use_disp_delta = (wh.flags & EIR2_WIRE_FLAG_DISP_DELTA) != 0;
        u->err = err;
        u->errlen = errlen;
        rc = run_unpack_all(u, ftab, out->data, out->size);
    }
    wbuf_free(&u->o_ops);
    wbuf_free(&u->o_regs);
    wbuf_free(&u->o_imms);
    free(u);
    free(meta);
    free(ftab);
    return rc;
}
