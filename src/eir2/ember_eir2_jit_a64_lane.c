// ember_eir2_jit_a64_lane.c — register-direct NEON SHUFFLE (fast permute
// matcher + TBL fallback), INSERTELT, and EXTRACTELT lowering for the EIR v2
// AArch64 JIT backend.
// /

#include "ember_eir2_jit_a64_internal.h"

/* ---- 128-bit constant-fold lane helpers ---------------------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint64_t v128_get_lane(Eir2JitV128 v, unsigned ebits, unsigned lane) {
    if (ebits == 64u) {
        return lane ? v.hi : v.lo;
    }
    uint64_t w = (lane < 2u) ? v.lo : v.hi;
    return (w >> (32u * (lane & 1u))) & 0xffffffffull;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void v128_put_lane(Eir2JitV128* v, unsigned ebits, unsigned lane, uint64_t bits) {
    if (ebits == 64u) {
        if (lane) {
            v->hi = bits;
        } else {
            v->lo = bits;
        }
        return;
    }
    uint64_t* w = (lane < 2u) ? &v->lo : &v->hi;
    unsigned sh = 32u * (lane & 1u);
    *w = (*w & ~(UINT64_C(0xffffffff) << sh)) | ((bits & UINT64_C(0xffffffff)) << sh);
}

/* ---- Single-instruction NEON permute pattern matcher --------------------- */

typedef enum {
    SHUF_FAST_NONE = 0,
    SHUF_FAST_MOV,
    SHUF_FAST_DUP,
    SHUF_FAST_PERM,
    SHUF_FAST_REV64,
    SHUF_FAST_EXT,
} ShufFastKind;

typedef struct {
    ShufFastKind kind;
    int Q;
    int size;
    unsigned arg;
} ShufFastPlan;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int match_single_src_mov_or_dup(unsigned nlanes, const uint64_t* sel, ShufFastPlan* plan) {
    unsigned ident = 1, same = 1;
    for (unsigned i = 0; i < nlanes; i++) {
        ident &= (sel[i] == i);
        same &= (sel[i] == sel[0]);
    }
    if (ident) {
        plan->kind = SHUF_FAST_MOV;
        return 1;
    }
    if (same) {
        plan->kind = SHUF_FAST_DUP;
        plan->arg = (unsigned)sel[0];
        return 1;
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint64_t perm_trn_lane(unsigned p, unsigned i, unsigned rhs_base) {
    return (uint64_t)(i & 1u) * rhs_base + (i & ~1u) + (p & 1u);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint64_t perm_zip_lane(unsigned p, unsigned i, unsigned h, unsigned rhs_base) {
    return (uint64_t)(i & 1u) * rhs_base + (uint64_t)(p & 1u) * h + (i >> 1);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint64_t perm_uzp_lane(unsigned p, unsigned i, unsigned h, unsigned rhs_base) {
    unsigned base = p & 1u;
    if (i < h) {
        return 2u * i + base;
    }
    return rhs_base + 2u * (i - h) + base;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint64_t expected_perm_lane(unsigned p, unsigned i, unsigned h, unsigned rhs_base) {
    if (p < 2u) {
        return perm_trn_lane(p, i, rhs_base);
    }
    if (p < 4u) {
        return perm_zip_lane(p, i, h, rhs_base);
    }
    return perm_uzp_lane(p, i, h, rhs_base);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int match_one_perm(unsigned p, unsigned nlanes, const uint64_t* sel, unsigned rhs_base) {
    unsigned h = nlanes / 2u;
    for (unsigned i = 0; i < nlanes; i++) {
        if (sel[i] != expected_perm_lane(p, i, h, rhs_base)) {
            return 0;
        }
    }
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int match_perm_family(unsigned nlanes, const uint64_t* sel, unsigned rhs_base, ShufFastPlan* plan) {
    static const int k_perms[6] = {
        A64_PERM_TRN1, A64_PERM_TRN2, A64_PERM_ZIP1, A64_PERM_ZIP2, A64_PERM_UZP1, A64_PERM_UZP2,
    };
    for (unsigned p = 0; p < 6u; p++) {
        if (match_one_perm(p, nlanes, sel, rhs_base)) {
            plan->kind = SHUF_FAST_PERM;
            plan->arg = (unsigned)k_perms[p];
            return 1;
        }
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int match_rev64(unsigned nlanes, unsigned esz, const uint64_t* sel, int single_src, ShufFastPlan* plan) {
    if (!single_src || esz != 4u) {
        return 0;
    }
    for (unsigned i = 0; i < nlanes; i++) {
        if (sel[i] != (i ^ 1u)) {
            return 0;
        }
    }
    plan->kind = SHUF_FAST_REV64;
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int match_ext(unsigned nlanes, unsigned esz, const uint64_t* sel, int single_src, ShufFastPlan* plan) {
    uint64_t start = sel[0];
    if (start == 0 || start >= nlanes) {
        return 0;
    }
    for (unsigned i = 1; i < nlanes; i++) {
        uint64_t want = single_src ? ((start + i) % nlanes) : (start + i);
        if (sel[i] != want) {
            return 0;
        }
    }
    plan->kind = SHUF_FAST_EXT;
    plan->arg = (unsigned)(start * esz);
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int match_neon_shuffle_fast(unsigned nlanes, unsigned ebits, const uint64_t* sel, int single_src,
                                   ShufFastPlan* plan) {
    unsigned esz = ebits / 8u;
    unsigned total = nlanes * esz;
    if ((total != 8u && total != 16u) || nlanes < 2u) {
        return 0;
    }
    plan->Q = (total == 16u);
    plan->size = (esz == 4u) ? 2 : 3;
    if (single_src && match_single_src_mov_or_dup(nlanes, sel, plan)) {
        return 1;
    }
    if (match_perm_family(nlanes, sel, single_src ? 0u : nlanes, plan)) {
        return 1;
    }
    if (match_rev64(nlanes, esz, sel, single_src, plan)) {
        return 1;
    }
    return match_ext(nlanes, esz, sel, single_src, plan);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_neon_shuffle_fast(A64Ctx* c, const ShufFastPlan* plan, unsigned ebits, int rd, int r0, int r1) {
    if (plan->kind == SHUF_FAST_MOV) {
        a64_vmov(&c->a, plan->Q, rd, r0);
    } else if (plan->kind == SHUF_FAST_DUP) {
        a64_vdup_elt(&c->a, plan->Q, ebits, rd, r0, plan->arg);
    } else if (plan->kind == SHUF_FAST_PERM) {
        a64_vperm(&c->a, plan->Q, plan->size, (int)plan->arg, rd, r0, r1);
    } else if (plan->kind == SHUF_FAST_REV64) {
        a64_vrev(&c->a, plan->Q, 2, 0, 0, rd, r0);
    } else if (plan->kind == SHUF_FAST_EXT) {
        a64_vext(&c->a, plan->Q, rd, r0, r1, plan->arg);
    }
}

/* ---- SHUFFLE lowering ---------------------------------------------------- */

typedef struct {
    Eir2Type rty;
    Eir2Type sty;
    unsigned dst;
    int has_src1;
    int src0_imm;
    int src1_imm;
    unsigned s0_slot;
    unsigned s1_slot;
    Eir2JitV128 s0_v;
    Eir2JitV128 s1_v;
    unsigned nlanes;
    uint64_t sel[4];
    unsigned ebits;
    unsigned esz;
    unsigned src_lanes;
    int uses_s0;
    int uses_s1;
    int any_undef;
} ShufInfo;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void scan_shuffle_usage(ShufInfo* sh) {
    sh->ebits = eir2_type_bits(eir2_vec_elem(sh->rty));
    sh->esz = sh->ebits / 8u;
    sh->src_lanes = eir2_vec_lanes(sh->sty);
    for (unsigned l = 0; l < sh->nlanes; l++) {
        if (sh->sel[l] == EIR2_SHUF_UNDEF) {
            sh->any_undef = 1;
        } else if (sh->sel[l] < sh->src_lanes) {
            sh->uses_s0 = 1;
        } else {
            sh->uses_s1 = 1;
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_shuffle_sources(A64Ctx* c, A64LowerCur* lc, ShufInfo* sh) {
    sh->dst = eir2_jit_cur_slot(&lc->cr);
    sh->s0_slot = sh->src0_imm ? 0 : eir2_jit_cur_slot(&lc->cr);
    sh->s1_slot = (sh->has_src1 && !sh->src1_imm) ? eir2_jit_cur_slot(&lc->cr) : 0;
    if (sh->src0_imm) {
        sh->s0_v = a64_jit_read_imm_v128(c, &lc->ci, sh->sty);
    }
    if (sh->has_src1 && sh->src1_imm) {
        sh->s1_v = a64_jit_read_imm_v128(c, &lc->ci, sh->sty);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_shuffle(A64Ctx* c, A64LowerCur* lc, ShufInfo* sh) {
    memset(sh, 0, sizeof(*sh));
    uint8_t tb = eir2_jit_cur_u8(&lc->co);
    sh->rty = (Eir2Type)(tb & 0x0fu);
    sh->sty = (Eir2Type)(tb >> 4);
    uint8_t flags = eir2_jit_cur_u8(&lc->co);
    sh->has_src1 = (flags & EIR2_SHUF_HAS_SRC1) != 0;
    sh->src0_imm = (flags & EIR2_SHUF_SRC0_IMM) != 0;
    sh->src1_imm = (flags & EIR2_SHUF_SRC1_IMM) != 0;
    decode_shuffle_sources(c, lc, sh);

    uint64_t nlanes = eir2_jit_cur_uleb(&lc->ci);
    if (nlanes > 4u) {
        return a64_jit_fail(c, "EIR v2 shuffle lane count out of range");
    }
    sh->nlanes = (unsigned)nlanes;
    for (unsigned l = 0; l < sh->nlanes && !lc->ci.overrun; l++) {
        sh->sel[l] = eir2_jit_cur_uleb(&lc->ci);
    }
    if (a64_cur_overrun(lc)) {
        return a64_jit_fail(c, "EIR v2 shuffle ran past stream end");
    }
    scan_shuffle_usage(sh);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int load_shuffle_src(A64Ctx* c, int is_imm, unsigned slot, Eir2JitV128 imm, int dst_reg, int allow_direct) {
    if (is_imm) {
        if (allow_direct) {
            return a64_jit_vec_const_reg(c, imm, dst_reg);
        }
        a64_jit_set_vec_const(c, dst_reg, imm);
        return dst_reg;
    }
    if (allow_direct) {
        return a64_jit_vec_operand(c, slot, dst_reg);
    }
    a64_jit_load_vec_slot(c, dst_reg, slot);
    return dst_reg;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int shuffle_is_const_foldable(const ShufInfo* sh) {
    int s0_const = !sh->uses_s0 || sh->src0_imm;
    int s1_const = !sh->uses_s1 || (sh->has_src1 && sh->src1_imm);
    return s0_const && s1_const;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void copy_shuffle_const_lane(const ShufInfo* sh, unsigned l, Eir2JitV128* res) {
    uint64_t sel = sh->sel[l];
    if (sel == EIR2_SHUF_UNDEF) {
        return;
    }
    Eir2JitV128 sv = sh->s0_v;
    unsigned sl = (unsigned)sel;
    if (sel >= sh->src_lanes) {
        sv = sh->s1_v;
        sl = (unsigned)(sel - sh->src_lanes);
    }
    v128_put_lane(res, sh->ebits, l, v128_get_lane(sv, sh->ebits, sl));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_shuffle_const_fold(A64Ctx* c, const ShufInfo* sh) {
    Eir2JitV128 res = { 0, 0 };
    for (unsigned l = 0; l < sh->nlanes; l++) {
        copy_shuffle_const_lane(sh, l, &res);
    }
    int dx = a64_jit_vec_result_reg(c, sh->dst, A64_S0X);
    a64_jit_set_vec_const(c, dx, res);
    a64_jit_vec_result_store(c, sh->dst, dx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void normalize_single_src_sel(const ShufInfo* sh, uint64_t norm[4]) {
    for (unsigned l = 0; l < sh->nlanes; l++) {
        norm[l] = (sh->sel[l] < sh->src_lanes) ? sh->sel[l] : (sh->sel[l] - sh->src_lanes);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_shuffle_fast_plan(A64Ctx* c, const ShufInfo* sh, const ShufFastPlan* plan, int dx, int two_reg) {
    int r0, r1;
    if (!two_reg) {
        r0 = sh->uses_s0 ? load_shuffle_src(c, sh->src0_imm, sh->s0_slot, sh->s0_v, A64_S0X, 1)
                         : load_shuffle_src(c, sh->src1_imm, sh->s1_slot, sh->s1_v, A64_S0X, 1);
        r1 = r0;
    } else {
        r0 = load_shuffle_src(c, sh->src0_imm, sh->s0_slot, sh->s0_v, A64_S0X, 1);
        r1 = load_shuffle_src(c, sh->src1_imm, sh->s1_slot, sh->s1_v, A64_S1X, 1);
    }
    emit_neon_shuffle_fast(c, plan, sh->ebits, dx, r0, r1);
    a64_jit_vec_result_store(c, sh->dst, dx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int try_emit_shuffle_fast(A64Ctx* c, const ShufInfo* sh, int dx, int two_reg) {
    if (sh->any_undef || sh->nlanes != sh->src_lanes) {
        return 0;
    }
    uint64_t norm[4];
    const uint64_t* match_sel = sh->sel;
    if (!two_reg) {
        normalize_single_src_sel(sh, norm);
        match_sel = norm;
    }
    ShufFastPlan plan = { 0 };
    if (!match_neon_shuffle_fast(sh->nlanes, sh->ebits, match_sel, !two_reg, &plan)) {
        return 0;
    }
    emit_shuffle_fast_plan(c, sh, &plan, dx, two_reg);
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void fill_tbl_one_lane(const ShufInfo* sh, int two_reg, unsigned l, uint8_t idx_bytes[16]) {
    uint64_t sel = sh->sel[l];
    if (sel == EIR2_SHUF_UNDEF) {
        return;
    }
    unsigned base_byte = (unsigned)sel * sh->esz;
    if (sel >= sh->src_lanes) {
        base_byte = (two_reg ? 16u : 0u) + (unsigned)(sel - sh->src_lanes) * sh->esz;
    }
    for (unsigned b = 0; b < sh->esz; b++) {
        idx_bytes[l * sh->esz + b] = (uint8_t)(base_byte + b);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void fill_tbl_index_bytes(const ShufInfo* sh, int two_reg, uint8_t idx_bytes[16]) {
    memset(idx_bytes, 0xFF, 16);
    for (unsigned l = 0; l < sh->nlanes; l++) {
        fill_tbl_one_lane(sh, two_reg, l, idx_bytes);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void load_tbl_sources(A64Ctx* c, const ShufInfo* sh, int two_reg) {
    if (two_reg) {
        load_shuffle_src(c, sh->src0_imm, sh->s0_slot, sh->s0_v, A64_S0X, 0);
        load_shuffle_src(c, sh->src1_imm, sh->s1_slot, sh->s1_v, A64_S1X, 0);
    } else if (sh->uses_s0) {
        load_shuffle_src(c, sh->src0_imm, sh->s0_slot, sh->s0_v, A64_S0X, 0);
    } else {
        load_shuffle_src(c, sh->src1_imm, sh->s1_slot, sh->s1_v, A64_S0X, 0);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_shuffle_tbl(A64Ctx* c, const ShufInfo* sh, int dx, int two_reg) {
    load_tbl_sources(c, sh, two_reg);
    uint8_t idx_bytes[16];
    fill_tbl_index_bytes(sh, two_reg, idx_bytes);
    Eir2JitV128 idx_v = { 0, 0 };
    memcpy(&idx_v.lo, idx_bytes, 8);
    memcpy(&idx_v.hi, idx_bytes + 8, 8);
    a64_jit_set_vec_const(c, A64_S2X, idx_v);
    a64_vtbl(&c->a, two_reg ? 1 : 0, dx, A64_S0X, A64_S2X);
    a64_jit_vec_result_store(c, sh->dst, dx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_shuffle_runtime(A64Ctx* c, const ShufInfo* sh) {
    int dx = a64_jit_vec_result_reg(c, sh->dst, A64_S3X);
    int two_reg = (sh->uses_s0 && sh->uses_s1);
    if (!try_emit_shuffle_fast(c, sh, dx, two_reg)) {
        emit_shuffle_tbl(c, sh, dx, two_reg);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int a64_jit_lower_shuffle(A64Ctx* c, A64LowerCur* lc) {
    ShufInfo sh;
    if (decode_shuffle(c, lc, &sh) < 0 || !lc->emit) {
        return c->failed ? -1 : 0;
    }
    if (shuffle_is_const_foldable(&sh)) {
        emit_shuffle_const_fold(c, &sh);
    } else {
        emit_shuffle_runtime(c, &sh);
    }
    return 0;
}

/* ---- INSERTELT & EXTRACTELT lowering ------------------------------------- */

typedef struct {
    Eir2Type rty;
    Eir2Type ety;
    unsigned dst;
    int base_imm;
    int elt_imm;
    int base_zero_or_poison;
    unsigned base_slot;
    unsigned elt_slot;
    Eir2JitV128 base_v;
    unsigned lane;
    uint64_t elt_bits;
} InsInfo;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_insertelt_elt_imm(A64Ctx* c, A64LowerCur* lc, InsInfo* ins) {
    if (!ins->elt_imm) {
        return;
    }
    if (eir2_type_class(ins->ety) == EIR2_RC_VEC) {
        ins->elt_bits = a64_jit_read_imm_vec_or_fp(c, &lc->ci, ins->ety).lo;
    } else {
        ins->elt_bits = (uint64_t)eir2_jit_cur_sleb(&lc->ci) & eir2_jit_width_mask(eir2_type_bits(ins->ety));
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_insertelt(A64Ctx* c, A64LowerCur* lc, InsInfo* ins) {
    memset(ins, 0, sizeof(*ins));
    uint8_t tb = eir2_jit_cur_u8(&lc->co);
    ins->rty = (Eir2Type)(tb & 0x0fu);
    ins->ety = (Eir2Type)(tb >> 4);
    uint8_t flags = eir2_jit_cur_u8(&lc->co);
    ins->base_imm = (flags & EIR2_INS_BASE_IMM) != 0;
    ins->elt_imm = (flags & EIR2_INS_ELT_IMM) != 0;
    ins->base_zero_or_poison = (flags & (EIR2_INS_BASE_ZERO | EIR2_INS_BASE_POISON)) != 0;

    ins->dst = eir2_jit_cur_slot(&lc->cr);
    ins->base_slot = (!ins->base_zero_or_poison && !ins->base_imm) ? eir2_jit_cur_slot(&lc->cr) : 0;
    ins->elt_slot = ins->elt_imm ? 0 : eir2_jit_cur_slot(&lc->cr);
    if (ins->base_imm) {
        ins->base_v = a64_jit_read_imm_v128(c, &lc->ci, ins->rty);
    }
    ins->lane = (unsigned)eir2_jit_cur_uleb(&lc->ci);
    decode_insertelt_elt_imm(c, lc, ins);
    if (a64_cur_overrun(lc)) {
        return a64_jit_fail(c, "EIR v2 insertelt ran past stream end");
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_insertelt_const_fold(A64Ctx* c, const InsInfo* ins, int dp) {
    unsigned ebits = eir2_type_bits(ins->ety);
    Eir2JitV128 res = ins->base_zero_or_poison ? (Eir2JitV128) { 0, 0 } : ins->base_v;
    if (ins->rty == EIR2_T_V2F32) {
        res.hi = 0;
    }
    v128_put_lane(&res, ebits, ins->lane, ins->elt_bits & eir2_jit_width_mask(ebits));
    int dx = (dp >= 0) ? dp : A64_S0X;
    a64_jit_set_vec_const(c, dx, res);
    a64_jit_vec_result_store(c, ins->dst, dx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_insertelt_zero_lane0_int(A64Ctx* c, int dx, unsigned elt_slot, unsigned ebits) {
    int er = a64_jit_int_operand(c, elt_slot, A64_S0G);
    if (ebits == 64u) {
        a64_fmov_x_to_d(&c->a, dx, er);
    } else {
        a64_fmov_w_to_s(&c->a, dx, er);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_insertelt_zero_lane0(A64Ctx* c, const InsInfo* ins, int dp) {
    unsigned ebits = eir2_type_bits(ins->ety);
    int dx = (dp >= 0) ? dp : A64_S0X;
    if (eir2_type_class(ins->ety) == EIR2_RC_VEC) {
        int ex = a64_jit_vec_operand(c, ins->elt_slot, A64_S1X);
        a64_fp1(&c->a, ebits == 64u ? A64_FP_D : A64_FP_S, A64_FP1_FMOV, dx, ex);
    } else {
        emit_insertelt_zero_lane0_int(c, dx, ins->elt_slot, ebits);
    }
    a64_jit_vec_result_store(c, ins->dst, dx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void load_insertelt_base(A64Ctx* c, const InsInfo* ins, int bx, int half) {
    if (ins->base_zero_or_poison) {
        a64_vzero(&c->a, bx);
    } else if (ins->base_imm) {
        Eir2JitV128 bv = { ins->base_v.lo, half ? 0 : ins->base_v.hi };
        a64_jit_set_vec_const(c, bx, bv);
    } else {
        a64_jit_load_vec_slot(c, bx, ins->base_slot);
        if (half) {
            a64_vmov(&c->a, 0, bx, bx);
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void finish_insertelt_store(A64Ctx* c, unsigned dst, int bx, int half) {
    if (half) {
        a64_vmov(&c->a, 0, bx, bx);
    }
    a64_jit_vec_result_store(c, dst, bx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_insertelt_general_fp(A64Ctx* c, const InsInfo* ins, unsigned ebits, int half, int dp) {
    int ex = A64_S1X;
    if (ins->elt_imm) {
        a64_jit_set_fp_const(c, A64_S1X, ins->elt_bits, ebits == 32u);
    } else {
        ex = a64_jit_vec_operand(c, ins->elt_slot, A64_S1X);
    }
    int bx = (dp >= 0 && dp != ex) ? dp : A64_S0X;
    load_insertelt_base(c, ins, bx, half);
    a64_ins_elt(&c->a, ebits, bx, ins->lane, ex, 0);
    finish_insertelt_store(c, ins->dst, bx, half);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_insertelt_general_int(A64Ctx* c, const InsInfo* ins, unsigned ebits, int half, int dp) {
    int er = A64_S1G;
    if (ins->elt_imm) {
        er = a64_jit_int_const_reg(c, ins->elt_bits & eir2_jit_width_mask(ebits), A64_S1G);
    } else {
        er = a64_jit_int_operand(c, ins->elt_slot, A64_S1G);
    }
    int bx = (dp >= 0) ? dp : A64_S0X;
    load_insertelt_base(c, ins, bx, half);
    a64_ins_gpr(&c->a, ebits, bx, ins->lane, er);
    finish_insertelt_store(c, ins->dst, bx, half);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_insertelt_dispatch(A64Ctx* c, const InsInfo* ins, int dp) {
    if ((ins->base_zero_or_poison || ins->base_imm) && ins->elt_imm) {
        emit_insertelt_const_fold(c, ins, dp);
    } else if (ins->base_zero_or_poison && ins->lane == 0) {
        emit_insertelt_zero_lane0(c, ins, dp);
    } else if (eir2_type_class(ins->ety) == EIR2_RC_VEC) {
        emit_insertelt_general_fp(c, ins, eir2_type_bits(ins->ety), ins->rty == EIR2_T_V2F32, dp);
    } else {
        emit_insertelt_general_int(c, ins, eir2_type_bits(ins->ety), ins->rty == EIR2_T_V2F32, dp);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int a64_jit_lower_insertelt(A64Ctx* c, A64LowerCur* lc) {
    InsInfo ins;
    if (decode_insertelt(c, lc, &ins) < 0 || !lc->emit) {
        return c->failed ? -1 : 0;
    }
    emit_insertelt_dispatch(c, &ins, a64_vec_slot_phys(c, ins.dst));
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_extract_fp_lane(A64Ctx* c, unsigned dst, int sx, unsigned ebits, unsigned lane) {
    int dx = a64_jit_vec_result_reg(c, dst, A64_S1X);
    if (lane == 0) {
        a64_fp1(&c->a, ebits == 64u ? A64_FP_D : A64_FP_S, A64_FP1_FMOV, dx, sx);
    } else {
        a64_dup_scalar(&c->a, ebits, dx, sx, lane);
    }
    a64_jit_vec_result_store(c, dst, dx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_extract_int_lane(A64Ctx* c, Eir2Type ety, unsigned dst, int sx, unsigned ebits, unsigned lane) {
    int r = a64_jit_int_result_reg(c, dst);
    a64_umov(&c->a, ebits, r, sx, lane);
    if (eir2_type_bits(ety) < ebits) {
        a64_jit_mask_reg(c, r, eir2_type_bits(ety));
    }
    a64_jit_int_result_store(c, dst, r);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int a64_jit_lower_extractelt(A64Ctx* c, A64LowerCur* lc) {
    uint8_t tb = eir2_jit_cur_u8(&lc->co);
    Eir2Type ety = (Eir2Type)(tb & 0x0fu);
    Eir2Type vty = (Eir2Type)(tb >> 4);
    unsigned dst = eir2_jit_cur_slot(&lc->cr);
    unsigned src = eir2_jit_cur_slot(&lc->cr);
    uint64_t lane = eir2_jit_cur_uleb(&lc->ci);
    if (a64_cur_overrun(lc)) {
        return a64_jit_fail(c, "EIR v2 extractelt ran past stream end");
    }
    if (!lc->emit) {
        return 0;
    }
    unsigned ebits = eir2_type_bits(eir2_vec_elem(vty));
    int sx = a64_jit_vec_operand(c, src, A64_S0X);
    if (eir2_type_class(ety) == EIR2_RC_VEC) {
        emit_extract_fp_lane(c, dst, sx, ebits, (unsigned)lane);
    } else {
        emit_extract_int_lane(c, ety, dst, sx, ebits, (unsigned)lane);
    }
    return 0;
}
