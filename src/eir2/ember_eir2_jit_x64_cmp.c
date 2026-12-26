// ember_eir2_jit_x64_cmp.c — ICMP/FCMP tables, scalar and vector comparisons,
// and fused BR_CMP lowering for the EIR v2 x86-64 JIT backend.
// /

#include "ember_eir2_jit_x64_internal.h"

typedef struct {
    uint8_t cc;
    uint8_t is_signed;
} IcmpInfo;

static const IcmpInfo s_icmp_info[10] = {
    [EIR2_ICMP_EQ] = { 4, 0 },   [EIR2_ICMP_NE] = { 5, 0 },   [EIR2_ICMP_UGT] = { 7, 0 },  [EIR2_ICMP_UGE] = { 3, 0 },
    [EIR2_ICMP_ULT] = { 2, 0 },  [EIR2_ICMP_ULE] = { 6, 0 },  [EIR2_ICMP_SGT] = { 15, 1 }, [EIR2_ICMP_SGE] = { 13, 1 },
    [EIR2_ICMP_SLT] = { 12, 1 }, [EIR2_ICMP_SLE] = { 14, 1 },
};

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static const IcmpInfo* icmp_info(uint8_t pred) {
    return &s_icmp_info[(pred <= EIR2_ICMP_SLE) ? pred : 0u];
}

typedef struct {
    uint8_t imm;
    uint8_t swap;
    uint8_t combine;
    uint8_t imm2;
    int8_t constval;
    uint8_t br_mode;
    uint8_t br_swap;
    uint8_t br_cc;
    uint8_t br_p_to_t;
    uint8_t avx_imm;
} FcmpInfo;

static const FcmpInfo s_fcmp_info[16] = {
    [EIR2_FCMP_FALSE - EIR2_FCMP_FALSE] = { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x0b },
    [EIR2_FCMP_OEQ - EIR2_FCMP_FALSE] = { 0, 0, 0, 0, -1, 2, 0, 4, 0, 0x00 },
    [EIR2_FCMP_OGT - EIR2_FCMP_FALSE] = { 1, 1, 0, 0, -1, 1, 0, 7, 0, 0x1e },
    [EIR2_FCMP_OGE - EIR2_FCMP_FALSE] = { 2, 1, 0, 0, -1, 1, 0, 3, 0, 0x1d },
    [EIR2_FCMP_OLT - EIR2_FCMP_FALSE] = { 1, 0, 0, 0, -1, 1, 1, 7, 0, 0x11 },
    [EIR2_FCMP_OLE - EIR2_FCMP_FALSE] = { 2, 0, 0, 0, -1, 1, 1, 3, 0, 0x12 },
    [EIR2_FCMP_ONE - EIR2_FCMP_FALSE] = { 4, 0, 2, 7, -1, 2, 0, 5, 0, 0x0c },
    [EIR2_FCMP_ORD - EIR2_FCMP_FALSE] = { 7, 0, 0, 0, -1, 1, 0, 11, 0, 0x07 },
    [EIR2_FCMP_UNO - EIR2_FCMP_FALSE] = { 3, 0, 0, 0, -1, 1, 0, 10, 0, 0x03 },
    [EIR2_FCMP_UEQ - EIR2_FCMP_FALSE] = { 0, 0, 1, 3, -1, 2, 0, 4, 1, 0x08 },
    [EIR2_FCMP_UGT - EIR2_FCMP_FALSE] = { 6, 0, 0, 0, -1, 1, 1, 2, 0, 0x16 },
    [EIR2_FCMP_UGE - EIR2_FCMP_FALSE] = { 5, 0, 0, 0, -1, 1, 1, 6, 0, 0x15 },
    [EIR2_FCMP_ULT - EIR2_FCMP_FALSE] = { 6, 1, 0, 0, -1, 1, 0, 2, 0, 0x19 },
    [EIR2_FCMP_ULE - EIR2_FCMP_FALSE] = { 5, 1, 0, 0, -1, 1, 0, 6, 0, 0x1a },
    [EIR2_FCMP_UNE - EIR2_FCMP_FALSE] = { 4, 0, 0, 0, -1, 2, 0, 5, 1, 0x04 },
    [EIR2_FCMP_TRUE - EIR2_FCMP_FALSE] = { 0, 0, 0, 0, 1, 0, 0, 0, 0, 0x0f },
};

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static const FcmpInfo* fcmp_info(uint8_t pred) {
    return (pred >= EIR2_FCMP_FALSE && pred <= EIR2_FCMP_TRUE) ? &s_fcmp_info[pred - EIR2_FCMP_FALSE] : NULL;
}

typedef struct {
    uint8_t pred;
    unsigned oty_bits;
    unsigned a_slot;
    int b_is_imm;
    unsigned b_slot;
    uint64_t b_imm;
} IcmpReq;

typedef struct {
    Eir2Type oty;
    uint8_t pred;
    int b_imm;
    unsigned dst;
    unsigned lhs;
    unsigned rhs;
    uint64_t iimm;
    Eir2JitV128 vimm;
} CmpOp;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lastcmp_matches(const X64Ctx* c, const IcmpReq* req) {
    if (!c->lastcmp_prev.valid || c->lastcmp_prev.bits != req->oty_bits) {
        return 0;
    }
    if (c->lastcmp_prev.a_slot != req->a_slot || c->lastcmp_prev.b_is_imm != req->b_is_imm) {
        return 0;
    }
    return req->b_is_imm ? (c->lastcmp_prev.b_imm == req->b_imm) : (c->lastcmp_prev.b_slot == req->b_slot);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_icmp_wide(X64Ctx* c, const IcmpReq* req) {
    int w = (req->oty_bits == 64u);
    int ap = x64_jit_int_operand(c, req->a_slot, X64_S0G);
    if (!req->b_is_imm) {
        int bp = x64_jit_int_operand(c, req->b_slot, X64_S1G);
        x64_cmp_rr(&c->a, w, ap, bp);
    } else if (!w || (int64_t)(int32_t)req->b_imm == (int64_t)req->b_imm) {
        x64_alu_ri(&c->a, w, 7, ap, (uint32_t)req->b_imm);
    } else {
        x64_mov_ri(&c->a, 1, X64_S1G, req->b_imm);
        x64_cmp_rr(&c->a, w, ap, X64_S1G);
    }
    c->lastcmp.valid = 1;
    c->lastcmp.bits = req->oty_bits;
    c->lastcmp.a_slot = req->a_slot;
    c->lastcmp.b_is_imm = req->b_is_imm;
    c->lastcmp.b_slot = req->b_slot;
    c->lastcmp.b_imm = req->b_imm;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void extend_icmp_reg(X64Ctx* c, int reg, int sgn, unsigned bits) {
    if (sgn) {
        x64_jit_sext_reg(c, reg, bits);
    } else {
        x64_jit_zext_reg(c, reg, bits);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void load_narrow_icmp_rhs(X64Ctx* c, const IcmpReq* req, int sgn) {
    if (!req->b_is_imm) {
        x64_jit_load_int_slot(c, X64_S1G, req->b_slot);
        extend_icmp_reg(c, X64_S1G, sgn, req->oty_bits);
        return;
    }
    uint64_t v = sgn ? req->b_imm : (req->b_imm & eir2_jit_width_mask(req->oty_bits));
    x64_mov_ri(&c->a, 1, X64_S1G, v);
    if (sgn) {
        x64_jit_sext_reg(c, X64_S1G, req->oty_bits);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_icmp_flags(X64Ctx* c, const IcmpReq* req) {
    const IcmpInfo* ii = icmp_info(req->pred);
    if (req->oty_bits == 32u || req->oty_bits == 64u) {
        if (lastcmp_matches(c, req)) {
            c->lastcmp = c->lastcmp_prev;
            return ii->cc;
        }
        emit_icmp_wide(c, req);
        return ii->cc;
    }
    x64_jit_load_int_slot(c, X64_S0G, req->a_slot);
    extend_icmp_reg(c, X64_S0G, ii->is_signed, req->oty_bits);
    load_narrow_icmp_rhs(c, req, ii->is_signed);
    x64_cmp_rr(&c->a, 1, X64_S0G, X64_S1G);
    return ii->cc;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_fcmp_combine(X64Ctx* c, uint8_t cmp_pfx, uint8_t comb_pfx, const FcmpInfo* fi, int lx, int rx) {
    x64_movaps_rr(&c->a, X64_S2X, lx);
    x64_sse_rr_imm(&c->a, cmp_pfx, 0xC2, X64_S2X, rx, fi->imm);
    if (!fi->combine) {
        return;
    }
    x64_movaps_rr(&c->a, X64_S3X, lx);
    x64_sse_rr_imm(&c->a, cmp_pfx, 0xC2, X64_S3X, rx, fi->imm2);
    x64_sse_rr(&c->a, comb_pfx, 0, fi->combine == 1 ? 0x56 : 0x54, X64_S2X, X64_S3X);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_fcmp_bool(X64Ctx* c, uint8_t pred, int is32, int lhs_x, int rhs_x, int dst_g) {
    const FcmpInfo* fi = fcmp_info(pred);
    if (!fi) {
        x64_jit_fail(c, "unhandled fcmp predicate");
        return;
    }
    if (fi->constval >= 0) {
        x64_mov_ri(&c->a, 1, dst_g, (uint64_t)(unsigned)fi->constval);
        return;
    }
    int lx = fi->swap ? rhs_x : lhs_x;
    int rx = fi->swap ? lhs_x : rhs_x;
    uint8_t comb_pfx = is32 ? 0x00 : 0x66;
    emit_fcmp_combine(c, is32 ? 0xF3 : 0xF2, comb_pfx, fi, lx, rx);
    x64_sse_rr(&c->a, comb_pfx, 0, 0x50, dst_g, X64_S2X);
    x64_alu_ri(&c->a, 1, 4, dst_g, 1);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vec_fcmp_const(X64Ctx* c, unsigned dst, int constval) {
    int dx = x64_jit_vec_result_reg(c, dst, X64_S0X);
    if (constval == 0) {
        x64_pxor_rr(&c->a, dx, dx);
    } else {
        x64_jit_set_xmm_v128(c, dx, (Eir2JitV128) { ~UINT64_C(0), ~UINT64_C(0) });
    }
    x64_jit_vec_result_store(c, dst, dx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_vec_fcmp(X64Ctx* c, const CmpOp* cm) {
    const FcmpInfo* fi = fcmp_info(cm->pred);
    if (!fi) {
        return x64_jit_fail(c, "unhandled vector fcmp predicate");
    }
    if (fi->constval >= 0) {
        emit_vec_fcmp_const(c, cm->dst, fi->constval);
        return 0;
    }
    unsigned ebits = eir2_type_bits(eir2_vec_elem(cm->oty));
    int ax = x64_jit_vec_operand(c, cm->lhs, X64_S0X);
    int bx
        = cm->b_imm ? (x64_jit_set_xmm_v128(c, X64_S1X, cm->vimm), X64_S1X) : x64_jit_vec_operand(c, cm->rhs, X64_S1X);
    emit_fcmp_combine(c, (ebits == 32u) ? 0x00 : 0x66, 0x00, fi, fi->swap ? bx : ax, fi->swap ? ax : bx);
    if (cm->oty == EIR2_T_V2F32) {
        x64_pshufd(&c->a, X64_S2X, X64_S2X, 0x50);
    }
    x64_jit_store_vec_slot(c, cm->dst, X64_S2X);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vec_icmp_lane(X64Ctx* c, const IcmpInfo* ii, unsigned ebits, unsigned lane) {
    x64_jit_emit_vec_lane_step2(c, lane, ebits, ii->is_signed);
    x64_cmp_rr(&c->a, 1, X64_S0G, X64_S1G);
    x64_setcc(&c->a, ii->cc, X64_S0G);
    x64_movzx8(&c->a, X64_S0G, X64_S0G);
    x64_neg_r(&c->a, 1, X64_S0G);
    x64_jit_emit_insert_int_lane_reg(c, X64_S2X, X64_S0G, ebits, lane);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

typedef struct {
    uint8_t is_eq;
    uint8_t is_unsigned;
    uint8_t swap;
    uint8_t invert;
} V4IcmpDesc;

static const V4IcmpDesc s_v4_icmp[10] = {
    [EIR2_ICMP_EQ] = { 1, 0, 0, 0 },  [EIR2_ICMP_NE] = { 1, 0, 0, 1 },  [EIR2_ICMP_UGT] = { 0, 1, 0, 0 },
    [EIR2_ICMP_UGE] = { 0, 1, 1, 1 }, [EIR2_ICMP_ULT] = { 0, 1, 1, 0 }, [EIR2_ICMP_ULE] = { 0, 1, 0, 1 },
    [EIR2_ICMP_SGT] = { 0, 0, 0, 0 }, [EIR2_ICMP_SGE] = { 0, 0, 1, 1 }, [EIR2_ICMP_SLT] = { 0, 0, 1, 0 },
    [EIR2_ICMP_SLE] = { 0, 0, 0, 1 },
};

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vec_invert_mask(X64Ctx* c, int reg) {
    x64_pcmpeqd_rr(&c->a, X64_S3X, X64_S3X);
    x64_pxor_rr(&c->a, reg, X64_S3X);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vec_icmp_v4i32(X64Ctx* c, const CmpOp* cm) {
    const V4IcmpDesc* d = &s_v4_icmp[(cm->pred <= EIR2_ICMP_SLE) ? cm->pred : 0u];
    if (d->is_unsigned) {
        Eir2JitV128 sign_flip = { UINT64_C(0x8000000080000000), UINT64_C(0x8000000080000000) };
        x64_jit_sse_pool(c, 0x66, 0xEF, X64_S0X, sign_flip);
        x64_jit_sse_pool(c, 0x66, 0xEF, X64_S1X, sign_flip);
    }
    int lhs = d->swap ? X64_S1X : X64_S0X;
    int rhs = d->swap ? X64_S0X : X64_S1X;
    if (d->is_eq) {
        x64_pcmpeqd_rr(&c->a, lhs, rhs);
    } else {
        x64_pcmpgtd_rr(&c->a, lhs, rhs);
    }
    if (d->invert) {
        emit_vec_invert_mask(c, lhs);
    }
    x64_jit_store_vec_slot(c, cm->dst, lhs);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_vec_icmp(X64Ctx* c, const CmpOp* cm) {
    unsigned lanes = eir2_vec_lanes(cm->oty);
    unsigned ebits = eir2_type_bits(eir2_vec_elem(cm->oty));
    x64_jit_load_vec_slot(c, X64_S0X, cm->lhs);
    if (cm->b_imm) {
        x64_jit_set_xmm_v128(c, X64_S1X, cm->vimm);
    } else {
        x64_jit_load_vec_slot(c, X64_S1X, cm->rhs);
    }
    if (cm->oty == EIR2_T_V4I32) {
        emit_vec_icmp_v4i32(c, cm);
        return 0;
    }
    x64_pxor_rr(&c->a, X64_S2X, X64_S2X);
    const IcmpInfo* ii = icmp_info(cm->pred);
    for (unsigned l = 0; l < lanes; l++) {
        emit_vec_icmp_lane(c, ii, ebits, l);
    }
    x64_jit_store_vec_slot(c, cm->dst, X64_S2X);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int load_scalar_fp_rhs(X64Ctx* c, const CmpOp* cm, int is32) {
    if (cm->b_imm) {
        x64_jit_set_xmm_const(c, X64_S1X, cm->vimm.lo, is32);
        return X64_S1X;
    }
    return x64_jit_vec_operand(c, cm->rhs, X64_S1X);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_scalar_icmp(X64Ctx* c, const CmpOp* cm, int r) {
    IcmpReq req = { cm->pred, eir2_type_bits(cm->oty), cm->lhs, cm->b_imm, cm->rhs, cm->iimm };
    int cc = emit_icmp_flags(c, &req);
    x64_setcc(&c->a, cc, r);
    x64_movzx8(&c->a, r, r);
    if (cm->dst == cm->lhs || (!cm->b_imm && cm->dst == cm->rhs)) {
        c->lastcmp.valid = 0;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_scalar_cmp(X64Ctx* c, Eir2Op op, const CmpOp* cm) {
    int r = x64_jit_int_result_reg(c, cm->dst);
    if (op == EIR2_OP_ICMP) {
        emit_scalar_icmp(c, cm, r);
    } else {
        int is32 = (cm->oty == EIR2_T_F32);
        int ax = x64_jit_vec_operand(c, cm->lhs, X64_S0X);
        int bx = load_scalar_fp_rhs(c, cm, is32);
        emit_fcmp_bool(c, cm->pred, is32, ax, bx, r);
    }
    x64_jit_int_result_store(c, cm->dst, r);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_cmp_rhs_imm(X64Ctx* c, X64LowerCur* lc, int is_vec_or_fp, CmpOp* cm) {
    if (!cm->b_imm) {
        return;
    }
    if (is_vec_or_fp) {
        cm->vimm = x64_jit_read_imm_vec_or_fp(c, &lc->ci, cm->oty);
    } else {
        cm->iimm = (uint64_t)eir2_jit_cur_sleb(&lc->ci);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int ensure_ver_buf(X64Ctx* c, uint32_t** buf, size_t* cap, size_t need) {
    if (need > *cap) {
        size_t nc = *cap ? *cap : 64u;
        while (nc < need) {
            nc *= 2u;
        }
        uint32_t* p = (uint32_t*)realloc(*buf, nc * sizeof(uint32_t));
        if (!p) {
            return x64_jit_fail(c, "out of memory (cmp version table)");
        }
        *buf = p;
        *cap = nc;
    }
    if (need > 0) {
        memset(*buf, 0, need * sizeof(uint32_t));
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int x64_jit_cmp_prepare_func(X64Ctx* c) {
    if (ensure_ver_buf(c, &c->cmp.int_ver, &c->cmp.int_ver_cap, c->cur_fe.int_slots) < 0) {
        return -1;
    }
    return ensure_ver_buf(c, &c->cmp.vec_ver, &c->cmp.vec_ver_cap, c->cur_fe.vec_slots);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_cmp_free(X64Ctx* c) {
    free(c->cmp.ent);
    free(c->cmp.int_ver);
    free(c->cmp.vec_ver);
    free(c->cmp.defs);
    c->cmp.ent = NULL;
    c->cmp.int_ver = NULL;
    c->cmp.vec_ver = NULL;
    c->cmp.defs = NULL;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_cmp_block_begin(X64Ctx* c, int pass) {
    memset(c->cmp.live, 0, sizeof(c->cmp.live));
    c->cmp.ndef = 0;
    c->cmp.pass = pass;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int cmp_slot_live(const X64CmpFuse* cf, unsigned slot) {
    return slot < X64_CMP_FUSE_SLOTS && (((cf->live[slot >> 6] >> (slot & 63u)) & 1u) != 0);
}

static void cmp_mark_need(X64Ctx* c, uint32_t def) {
    if (c->cmp.pass == 0 && def < c->cmp.def_cap) {
        c->cmp.defs[def].need = 1u;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_cmp_flush(X64Ctx* c) {
    for (unsigned w = 0; w < X64_CMP_FUSE_SLOTS / 64u; w++) {
        uint64_t mask = c->cmp.live[w];
        while (mask != 0) {
            unsigned bit = (unsigned)__builtin_ctzll(mask);
            unsigned slot = (w << 6) + bit;
            cmp_mark_need(c, c->cmp.ent[slot].def);
            mask &= mask - 1u;
        }
        c->cmp.live[w] = 0;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_cmp_discard(X64Ctx* c) {
    memset(c->cmp.live, 0, sizeof(c->cmp.live));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void cmp_propagate_deps(X64Ctx* c, uint32_t idx) {
    for (int k = 0; k < 2; k++) {
        uint32_t dep = c->cmp.defs[idx].chain[k];
        if (dep < idx) {
            c->cmp.defs[dep].need = 1u;
        }
    }
}

int x64_jit_cmp_pass0_finish(X64Ctx* c) {
    x64_jit_cmp_flush(c);
    int any = 0;
    for (uint32_t d = c->cmp.ndef; d > 0u; d--) {
        uint32_t idx = d - 1u;
        if (c->cmp.defs[idx].need) {
            any = 1;
            cmp_propagate_deps(c, idx);
        }
    }
    return any;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_cmp_read_int(X64Ctx* c, unsigned slot) {
    if (cmp_slot_live(&c->cmp, slot)) {
        cmp_mark_need(c, c->cmp.ent[slot].def);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_cmp_def_int(X64Ctx* c, unsigned slot) {
    if (slot < c->cmp.int_ver_cap) {
        c->cmp.int_ver[slot]++;
    }
    if (slot < X64_CMP_FUSE_SLOTS) {
        c->cmp.live[slot >> 6] &= ~(UINT64_C(1) << (slot & 63u));
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_cmp_def_vec(X64Ctx* c, unsigned slot) {
    if (slot < c->cmp.vec_ver_cap) {
        c->cmp.vec_ver[slot]++;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int cmp_item_ok(const X64CmpFuse* cf, const X64CmpItem* it) {
    const uint32_t* ver = (it->kind == 1u) ? cf->vec_ver : cf->int_ver;
    size_t cap = (it->kind == 1u) ? cf->vec_ver_cap : cf->int_ver_cap;
    if (it->a >= cap || ver[it->a] != it->va) {
        return 0;
    }
    return it->b_imm || (it->b < cap && ver[it->b] == it->vb);
}

static int cmp_ent_ok(const X64CmpFuse* cf, unsigned slot) {
    if (!cmp_slot_live(cf, slot)) {
        return 0;
    }
    const X64CmpEnt* e = &cf->ent[slot];
    for (unsigned i = 0; i < e->n; i++) {
        if (!cmp_item_ok(cf, &e->c[i])) {
            return 0;
        }
    }
    return (int)e->n;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int cmp_reserve_def(X64Ctx* c, uint32_t* out_def) {
    if (!c->cmp.ent) {
        c->cmp.ent = (X64CmpEnt*)malloc(X64_CMP_FUSE_SLOTS * sizeof(X64CmpEnt));
        if (!c->cmp.ent) {
            return x64_jit_fail(c, "out of memory (cmp fuse table)");
        }
    }
    uint32_t d = c->cmp.ndef;
    if (x64_jit_grow(c, (void**)&c->cmp.defs, &c->cmp.def_cap, d, sizeof(*c->cmp.defs), "out of memory (cmp defs)")
        < 0) {
        return -1;
    }
    if (c->cmp.pass == 0) {
        c->cmp.defs[d].need = 0;
        c->cmp.defs[d].chain[0] = UINT32_MAX;
        c->cmp.defs[d].chain[1] = UINT32_MAX;
    }
    *out_def = d;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void cmp_record_def(X64Ctx* c, unsigned dst, const X64CmpEnt* e) {
    x64_jit_cmp_def_int(c, dst);
    c->cmp.ndef = e->def + 1u;
    c->cmp.ent[dst] = *e;
    c->cmp.live[dst >> 6] |= UINT64_C(1) << (dst & 63u);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int cmp_pair_combinable(const X64CmpFuse* cf, unsigned s0, unsigned s1) {
    if (cmp_ent_ok(cf, s0) != 1 || cmp_ent_ok(cf, s1) != 1) {
        return 0;
    }
    const X64CmpItem* a = &cf->ent[s0].c[0];
    const X64CmpItem* b = &cf->ent[s1].c[0];
    return a->kind == 1u && b->kind == 1u && a->bits == b->bits;
}

int x64_jit_cmp_try_combine_i1(X64Ctx* c, Eir2Op op, unsigned dst, unsigned s0, unsigned s1, int* out_emit) {
    if (!x64_jit_host_has_avx() || dst >= X64_CMP_FUSE_SLOTS || !cmp_pair_combinable(&c->cmp, s0, s1)) {
        return 0;
    }
    const X64CmpEnt* ea = &c->cmp.ent[s0];
    const X64CmpEnt* eb = &c->cmp.ent[s1];
    uint32_t d = 0;
    if (cmp_reserve_def(c, &d) < 0) {
        return -1;
    }
    if (c->cmp.pass == 0) {
        c->cmp.defs[d].chain[0] = ea->def;
        c->cmp.defs[d].chain[1] = eb->def;
    }
    *out_emit = (c->cmp.pass == 1) ? (int)c->cmp.defs[d].need : 0;
    X64CmpEnt e = { { ea->c[0], eb->c[0] }, d, 2u, (op == EIR2_OP_AND) ? 1u : 2u };
    cmp_record_def(c, dst, &e);
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_fcmp_mask_avx(X64Ctx* c, const X64CmpItem* p, int dst_x) {
    int p32 = (p->bits == 32u);
    uint8_t pfx = p32 ? 0xF3 : 0xF2;
    uint8_t imm = fcmp_info(p->pred)->avx_imm;
    X64VexOp vop = { pfx, 1, 0, 0xC2 };
    int ax = x64_jit_vec_operand(c, p->a, X64_S0X);
    if (p->b_imm) {
        uint64_t lo = p32 ? (p->bi & 0xffffffffu) : p->bi;
        x64_jit_vex_pool_imm(c, vop, dst_x, ax, (Eir2JitV128) { lo, 0 }, imm);
        return;
    }
    int bx = x64_jit_vec_operand(c, p->b, X64_S1X);
    x64_vex_rr_imm(&c->a, vop, dst_x, ax, bx, imm);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_fcmp_mask_sse(X64Ctx* c, const X64CmpItem* p) {
    const FcmpInfo* fi = fcmp_info(p->pred);
    int p32 = (p->bits == 32u);
    int ax = x64_jit_vec_operand(c, p->a, X64_S0X);
    int bx
        = p->b_imm ? (x64_jit_set_xmm_const(c, X64_S1X, p->bi, p32), X64_S1X) : x64_jit_vec_operand(c, p->b, X64_S1X);
    emit_fcmp_combine(c, p32 ? 0xF3 : 0xF2, p32 ? 0x00 : 0x66, fi, fi->swap ? bx : ax, fi->swap ? ax : bx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_fcmp_mask_avx_entry(X64Ctx* c, const X64CmpEnt* e, int is32) {
    emit_fcmp_mask_avx(c, &e->c[0], X64_S2X);
    if (e->n == 2u) {
        emit_fcmp_mask_avx(c, &e->c[1], X64_S3X);
        X64VexOp comb = { 0x00, 1, 0, (e->op == 1u) ? 0x54 : 0x56 };
        x64_vex_rr(&c->a, comb, X64_S2X, X64_S2X, X64_S3X);
    }
    if (!is32 && e->c[0].bits == 32u) {
        x64_vex_rr_imm(&c->a, (X64VexOp) { 0x66, 1, 0, 0x70 }, X64_S2X, 0, X64_S2X, 0x00);
    }
}

int x64_jit_try_emit_fcmp_mask(X64Ctx* c, unsigned slot, int is32) {
    if (!cmp_ent_ok(&c->cmp, slot)) {
        return 0;
    }
    const X64CmpEnt* e = &c->cmp.ent[slot];
    if (e->c[0].kind != 1u) {
        return 0;
    }
    if (x64_jit_host_has_avx()) {
        emit_fcmp_mask_avx_entry(c, e, is32);
        return 1;
    }
    if (e->n != 1u) {
        return 0;
    }
    emit_fcmp_mask_sse(c, &e->c[0]);
    if (!is32 && e->c[0].bits == 32u) {
        x64_pshufd(&c->a, X64_S2X, X64_S2X, 0x00);
    }
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int x64_jit_emit_cond_cc(X64Ctx* c, unsigned slot, int scratch) {
    if (cmp_ent_ok(&c->cmp, slot) == 1 && c->cmp.ent[slot].c[0].kind == 2u) {
        const X64CmpItem* it = &c->cmp.ent[slot].c[0];
        IcmpReq req = { it->pred, it->bits, it->a, it->b_imm, it->b, it->bi };
        return emit_icmp_flags(c, &req);
    }
    x64_jit_cmp_read_int(c, slot);
    int p = x64_jit_int_operand(c, slot, scratch);
    x64_test_r8_i(&c->a, p, 1u);
    return 5;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int cmp_operands_in_ver(const CmpOp* cm, size_t cap) {
    return cm->lhs < cap && (cm->b_imm || cm->rhs < cap);
}

static int fcmp_can_defer(const X64Ctx* c, const CmpOp* cm) {
    const FcmpInfo* fi = fcmp_info(cm->pred);
    return fi && fi->constval < 0 && cmp_operands_in_ver(cm, c->cmp.vec_ver_cap);
}

static int icmp_can_defer(const X64Ctx* c, const CmpOp* cm) {
    unsigned bits = eir2_type_bits(cm->oty);
    if (bits != 32u && bits != 64u) {
        return 0;
    }
    if (cm->dst == cm->lhs || (!cm->b_imm && cm->dst == cm->rhs)) {
        return 0;
    }
    return cmp_operands_in_ver(cm, c->cmp.int_ver_cap);
}

static int scalar_cmp_can_defer(const X64Ctx* c, Eir2Op op, const CmpOp* cm) {
    if (cm->dst >= X64_CMP_FUSE_SLOTS) {
        return 0;
    }
    return (op == EIR2_OP_FCMP) ? fcmp_can_defer(c, cm) : icmp_can_defer(c, cm);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_scalar_cmp_tracked(X64Ctx* c, Eir2Op op, const CmpOp* cm) {
    if (!scalar_cmp_can_defer(c, op, cm)) {
        emit_scalar_cmp(c, op, cm);
        x64_jit_cmp_def_int(c, cm->dst);
        return 0;
    }
    uint32_t d = 0;
    if (cmp_reserve_def(c, &d) < 0) {
        return -1;
    }
    int is_fcmp = (op == EIR2_OP_FCMP);
    const uint32_t* ver = is_fcmp ? c->cmp.vec_ver : c->cmp.int_ver;
    X64CmpItem it = {
        is_fcmp ? 1u : 2u,
        cm->pred,
        (uint8_t)eir2_type_bits(cm->oty),
        (uint8_t)cm->b_imm,
        cm->lhs,
        cm->rhs,
        is_fcmp ? cm->vimm.lo : cm->iimm,
        ver[cm->lhs],
        cm->b_imm ? 0u : ver[cm->rhs],
    };
    X64CmpEnt e = { { it, { 0 } }, d, 1u, 0u };
    if (c->cmp.pass == 1 && c->cmp.defs[d].need) {
        emit_scalar_cmp(c, op, cm);
    }
    cmp_record_def(c, cm->dst, &e);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int x64_jit_lower_cmp(X64Ctx* c, X64LowerCur* lc) {
    Eir2Op op = lc->op;
    CmpOp cm = { 0 };
    uint8_t tb = eir2_jit_cur_u8(&lc->co);
    cm.oty = (Eir2Type)(tb >> 4);
    cm.pred = eir2_jit_cur_u8(&lc->co);
    cm.b_imm = (eir2_jit_cur_u8(&lc->co) & EIR2_CMP_B_IMM) != 0;
    cm.dst = eir2_jit_cur_slot(&lc->cr);
    cm.lhs = eir2_jit_cur_slot(&lc->cr);
    cm.rhs = cm.b_imm ? 0 : eir2_jit_cur_slot(&lc->cr);
    decode_cmp_rhs_imm(c, lc, eir2_type_class(cm.oty) == EIR2_RC_VEC, &cm);
    if (x64_cur_overrun(lc)) {
        return x64_jit_fail(c, "EIR v2 cmp ran past stream end");
    }
    if (!lc->emit) {
        return 0;
    }
    if (eir2_type_is_vec(cm.oty)) {
        int rc = (op == EIR2_OP_FCMP) ? emit_vec_fcmp(c, &cm) : emit_vec_icmp(c, &cm);
        x64_jit_cmp_def_vec(c, cm.dst);
        return rc;
    }
    if (op == EIR2_OP_ICMP) {
        x64_jit_cmp_read_int(c, cm.lhs);
        if (!cm.b_imm) {
            x64_jit_cmp_read_int(c, cm.rhs);
        }
    }
    return lower_scalar_cmp_tracked(c, op, &cm);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_br_fcmp_ucomi(X64Ctx* c, const FcmpInfo* fi, uint32_t t, uint32_t fl, uint32_t blk) {
    if (fi->br_mode == 1) {
        x64_jit_emit_branch_pair(c, fi->br_cc, t, fl, blk);
        return;
    }
    x64_jit_emit_branch(c, 10, fi->br_p_to_t ? t : fl);
    x64_jit_emit_branch(c, fi->br_cc, t);
    if (fl != blk + 1u) {
        x64_jit_emit_branch(c, 0, fl);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_br_fcmp(X64Ctx* c, const CmpOp* cm, uint32_t t, uint32_t fl, uint32_t blk) {
    const FcmpInfo* fi = fcmp_info(cm->pred);
    if (!fi) {
        return x64_jit_fail(c, "unhandled fcmp predicate in br_cmp");
    }
    if (fi->br_mode == 0) {
        uint32_t tgt = fi->constval ? t : fl;
        if (tgt != blk + 1u) {
            x64_jit_emit_branch(c, 0, tgt);
        }
        return 1;
    }
    int is32 = (cm->oty == EIR2_T_F32);
    int ax = x64_jit_vec_operand(c, cm->lhs, X64_S0X);
    int bx = load_scalar_fp_rhs(c, cm, is32);
    x64_sse_rr(&c->a, is32 ? 0x00 : 0x66, 0, 0x2E, fi->br_swap ? bx : ax, fi->br_swap ? ax : bx);
    emit_br_fcmp_ucomi(c, fi, t, fl, blk);
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int x64_jit_lower_br_cmp(X64Ctx* c, X64LowerCur* lc) {
    CmpOp cm = { 0 };
    uint8_t tb = eir2_jit_cur_u8(&lc->co);
    cm.oty = (Eir2Type)(tb & 0x0fu);
    int is_fcmp = (tb & EIR2_BRCMP_IS_FCMP) != 0;
    cm.pred = eir2_jit_cur_u8(&lc->co);
    cm.b_imm = (eir2_jit_cur_u8(&lc->co) & EIR2_CMP_B_IMM) != 0;
    cm.lhs = eir2_jit_cur_slot(&lc->cr);
    cm.rhs = cm.b_imm ? 0 : eir2_jit_cur_slot(&lc->cr);
    decode_cmp_rhs_imm(c, lc, is_fcmp, &cm);
    uint64_t t = eir2_jit_cur_uleb(&lc->ci);
    uint64_t fl = eir2_jit_cur_uleb(&lc->ci);
    if (x64_cur_overrun(lc)) {
        return x64_jit_fail(c, "EIR v2 br_cmp ran past stream end");
    }
    lc->is_term = 1;
    if (!lc->emit) {
        return 1;
    }
    if (is_fcmp) {
        return emit_br_fcmp(c, &cm, (uint32_t)t, (uint32_t)fl, lc->blk);
    }
    IcmpReq req = { cm.pred, eir2_type_bits(cm.oty), cm.lhs, cm.b_imm, cm.rhs, cm.iimm };
    int cc = emit_icmp_flags(c, &req);
    x64_jit_emit_branch_pair(c, cc, (uint32_t)t, (uint32_t)fl, lc->blk);
    return 1;
}
