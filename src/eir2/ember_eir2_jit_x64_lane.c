// ember_eir2_jit_x64_lane.c — register-direct SHUFFLE, INSERTELT, and
// EXTRACTELT lowering for the EIR v2 x86-64 JIT backend.
// /

#include "ember_eir2_jit_x64_internal.h"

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
    unsigned src_lanes;
    int uses_s0;
    int uses_s1;
    int any_undef;
} ShufInfo;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void scan_shuffle_usage(ShufInfo* sh) {
    sh->ebits = eir2_type_bits(eir2_vec_elem(sh->rty));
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

static void decode_shuffle_sources(X64Ctx* c, X64LowerCur* lc, ShufInfo* sh) {
    sh->dst = eir2_jit_cur_slot(&lc->cr);
    sh->s0_slot = sh->src0_imm ? 0 : eir2_jit_cur_slot(&lc->cr);
    sh->s1_slot = (sh->has_src1 && !sh->src1_imm) ? eir2_jit_cur_slot(&lc->cr) : 0;
    if (sh->src0_imm) {
        sh->s0_v = x64_jit_read_imm_v128(c, &lc->ci, sh->sty);
    }
    if (sh->has_src1 && sh->src1_imm) {
        sh->s1_v = x64_jit_read_imm_v128(c, &lc->ci, sh->sty);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_shuffle(X64Ctx* c, X64LowerCur* lc, ShufInfo* sh) {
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
        return x64_jit_fail(c, "EIR v2 shuffle lane count out of range");
    }
    sh->nlanes = (unsigned)nlanes;
    for (unsigned l = 0; l < sh->nlanes && !lc->ci.overrun; l++) {
        sh->sel[l] = eir2_jit_cur_uleb(&lc->ci);
    }
    if (x64_cur_overrun(lc)) {
        return x64_jit_fail(c, "EIR v2 shuffle ran past stream end");
    }
    scan_shuffle_usage(sh);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int shuffle_is_const_foldable(const ShufInfo* sh) {
    int s0_const = !sh->uses_s0 || sh->src0_imm;
    int s1_const = !sh->uses_s1 || (sh->has_src1 && sh->src1_imm);
    return s0_const && s1_const;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void store_const_v128_or_zero(X64Ctx* c, unsigned dst, Eir2JitV128 res, int dp) {
    int dx = (dp >= 0) ? dp : X64_S0X;
    if (res.lo == 0 && res.hi == 0) {
        x64_pxor_rr(&c->a, dx, dx);
    } else {
        x64_jit_set_xmm_v128(c, dx, res);
    }
    x64_jit_vec_result_store(c, dst, dx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void copy_shuffle_const_lane(const ShufInfo* sh, unsigned l, Eir2JitV128* res) {
    uint64_t sel = sh->sel[l];
    if (sel == EIR2_SHUF_UNDEF) {
        return;
    }
    Eir2JitV128 src = sh->s0_v;
    unsigned sl = (unsigned)sel;
    if (sel >= sh->src_lanes) {
        src = sh->s1_v;
        sl = (unsigned)(sel - sh->src_lanes);
    }
    x64_v128_put_lane(res, sh->ebits, l, x64_v128_get_lane(src, sh->ebits, sl));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_shuffle_const_fold(X64Ctx* c, const ShufInfo* sh) {
    Eir2JitV128 res = { 0, 0 };
    for (unsigned l = 0; l < sh->nlanes; l++) {
        copy_shuffle_const_lane(sh, l, &res);
    }
    store_const_v128_or_zero(c, sh->dst, res, x64_vec_slot_phys(c, sh->dst));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int materialize_shuffle_src(X64Ctx* c, int used, int is_imm, Eir2JitV128 iv, unsigned slot, int scratch) {
    if (!used) {
        return -1;
    }
    if (is_imm) {
        x64_jit_set_xmm_v128(c, scratch, iv);
        return scratch;
    }
    return x64_jit_vec_operand(c, slot, scratch);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_shuffle_64_live_lo(X64Ctx* c, unsigned dst, int sx, unsigned lane, int dp) {
    int outx = (dp >= 0) ? dp : X64_S2X;
    if (lane == 0) {
        x64_movq_clear_hi(&c->a, outx, sx);
    } else {
        if (outx != sx) {
            x64_movaps_rr(&c->a, outx, sx);
        }
        x64_psrldq_imm(&c->a, outx, 8);
    }
    x64_jit_vec_result_store(c, dst, outx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_shuffle_64_both(X64Ctx* c, const ShufInfo* sh, int x0, int x1, int dp) {
    int first = (sh->sel[0] < 2u) ? x0 : x1;
    int second = (sh->sel[1] < 2u) ? x0 : x1;
    uint8_t imm = (uint8_t)((sh->sel[0] & 1u) | ((sh->sel[1] & 1u) << 1));
    int outx = (dp >= 0 && dp != second) ? dp : X64_S2X;
    if (outx != first) {
        x64_movaps_rr(&c->a, outx, first);
    }
    x64_shufpd(&c->a, outx, second, imm);
    x64_jit_vec_result_store(c, sh->dst, outx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_shuffle_64_live_hi(X64Ctx* c, unsigned dst, int sx, unsigned lane, int dp) {
    int outx = (dp >= 0 && dp != sx) ? dp : X64_S2X;
    x64_pxor_rr(&c->a, outx, outx);
    x64_shufpd(&c->a, outx, sx, (uint8_t)(lane << 1));
    x64_jit_vec_result_store(c, dst, outx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_shuffle_64(X64Ctx* c, const ShufInfo* sh, int x0, int x1, int dp) {
    if (!sh->any_undef) {
        emit_shuffle_64_both(c, sh, x0, x1, dp);
        return;
    }
    if (sh->sel[0] != EIR2_SHUF_UNDEF) {
        int sx = (sh->sel[0] < 2u) ? x0 : x1;
        emit_shuffle_64_live_lo(c, sh->dst, sx, (unsigned)(sh->sel[0] & 1u), dp);
        return;
    }
    int sx = (sh->sel[1] < 2u) ? x0 : x1;
    emit_shuffle_64_live_hi(c, sh->dst, sx, (unsigned)(sh->sel[1] & 1u), dp);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint8_t pack_shuf32_imm(const ShufInfo* sh) {
    uint8_t imm = 0;
    for (unsigned l = 0; l < 4u; l++) {
        unsigned sl = (unsigned)(sh->sel[l] < sh->src_lanes ? sh->sel[l] : sh->sel[l] - sh->src_lanes);
        imm |= (uint8_t)((sl & 3u) << (2u * l));
    }
    return imm;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int match_sel4(const uint64_t sel[4], uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
    const uint64_t want[4] = { a, b, c, d };
    return memcmp(sel, want, sizeof(want)) == 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_unpck_ps(X64Ctx* c, uint8_t opc, unsigned dst, int x0, int x1, int dp) {
    int outx = (dp >= 0 && dp != x1) ? dp : X64_S2X;
    if (outx != x0) {
        x64_movaps_rr(&c->a, outx, x0);
    }
    x64_sse_rr(&c->a, 0x00, 0, opc, outx, x1);
    x64_jit_vec_result_store(c, dst, outx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int try_emit_shufps_2src(X64Ctx* c, const ShufInfo* sh, int x0, int x1, int dp) {
    int lo0 = (sh->sel[0] < sh->src_lanes), lo1 = (sh->sel[1] < sh->src_lanes);
    int hi0 = (sh->sel[2] < sh->src_lanes), hi1 = (sh->sel[3] < sh->src_lanes);
    if (lo0 != lo1 || hi0 != hi1) {
        return 0;
    }
    int first = lo0 ? x0 : x1;
    int second = hi0 ? x0 : x1;
    int outx = (dp >= 0 && dp != second) ? dp : X64_S2X;
    if (outx != first) {
        x64_movaps_rr(&c->a, outx, first);
    }
    x64_shufps(&c->a, outx, second, pack_shuf32_imm(sh));
    x64_jit_vec_result_store(c, sh->dst, outx);
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int try_emit_unpck_ps(X64Ctx* c, const ShufInfo* sh, int x0, int x1, int dp) {
    if (sh->src_lanes != 4u) {
        return 0;
    }
    if (match_sel4(sh->sel, 0, 4, 1, 5)) {
        emit_unpck_ps(c, 0x14, sh->dst, x0, x1, dp);
        return 1;
    }
    if (match_sel4(sh->sel, 2, 6, 3, 7)) {
        emit_unpck_ps(c, 0x15, sh->dst, x0, x1, dp);
        return 1;
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_shuffle_32_1src(X64Ctx* c, const ShufInfo* sh, int x0, int x1, int dp) {
    int sx = sh->uses_s0 ? x0 : x1;
    int outx = (dp >= 0) ? dp : X64_S2X;
    x64_pshufd(&c->a, outx, sx, pack_shuf32_imm(sh));
    x64_jit_vec_result_store(c, sh->dst, outx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int try_emit_shuffle_32_fast(X64Ctx* c, const ShufInfo* sh, int x0, int x1, int dp) {
    if (sh->any_undef || sh->nlanes != 4u) {
        return 0;
    }
    if (!sh->uses_s1 || !sh->uses_s0) {
        emit_shuffle_32_1src(c, sh, x0, x1, dp);
        return 1;
    }
    if (try_emit_shufps_2src(c, sh, x0, x1, dp)) {
        return 1;
    }
    return try_emit_unpck_ps(c, sh, x0, x1, dp);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_shuffle_32_lane(X64Ctx* c, int rx, int sx, unsigned sl, unsigned l) {
    if (x64_jit_host_has_sse41()) {
        x64_insertps(&c->a, rx, sx, (uint8_t)((sl << 6) | (l << 4)));
        return;
    }
    int src_l0 = sx;
    if (sl != 0) {
        x64_pshufd(&c->a, X64_S3X, sx, (uint8_t)sl);
        src_l0 = X64_S3X;
    }
    x64_jit_emit_sse2_insert_f32_lane(c, rx, src_l0, l);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_shuffle_32_sel_lane(X64Ctx* c, const ShufInfo* sh, int rx, int x0, int x1, unsigned l) {
    uint64_t sel = sh->sel[l];
    if (sel == EIR2_SHUF_UNDEF) {
        return;
    }
    int sx = x0;
    unsigned sl = (unsigned)sel;
    if (sel >= sh->src_lanes) {
        sx = x1;
        sl = (unsigned)(sel - sh->src_lanes);
    }
    emit_shuffle_32_lane(c, rx, sx, sl, l);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_shuffle_32_general(X64Ctx* c, const ShufInfo* sh, int x0, int x1, int dp) {
    int rx = (dp >= 0 && dp != x0 && dp != x1) ? dp : X64_S2X;
    x64_pxor_rr(&c->a, rx, rx);
    for (unsigned l = 0; l < sh->nlanes; l++) {
        emit_shuffle_32_sel_lane(c, sh, rx, x0, x1, l);
    }
    x64_jit_vec_result_store(c, sh->dst, rx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_shuffle_runtime(X64Ctx* c, const ShufInfo* sh) {
    int x0 = materialize_shuffle_src(c, sh->uses_s0, sh->src0_imm, sh->s0_v, sh->s0_slot, X64_S0X);
    int x1 = materialize_shuffle_src(c, sh->uses_s1, sh->src1_imm, sh->s1_v, sh->s1_slot, X64_S1X);
    int dp = x64_vec_slot_phys(c, sh->dst);
    if (sh->ebits == 64u) {
        emit_shuffle_64(c, sh, x0, x1, dp);
    } else if (!try_emit_shuffle_32_fast(c, sh, x0, x1, dp)) {
        emit_shuffle_32_general(c, sh, x0, x1, dp);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int x64_jit_lower_shuffle(X64Ctx* c, X64LowerCur* lc) {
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

static void decode_insertelt_imm(X64Ctx* c, X64LowerCur* lc, InsInfo* ins) {
    if (!ins->elt_imm) {
        return;
    }
    if (eir2_type_class(ins->ety) == EIR2_RC_VEC) {
        ins->elt_bits = x64_jit_read_imm_vec_or_fp(c, &lc->ci, ins->ety).lo;
    } else {
        ins->elt_bits = (uint64_t)eir2_jit_cur_sleb(&lc->ci) & eir2_jit_width_mask(eir2_type_bits(ins->ety));
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_insertelt(X64Ctx* c, X64LowerCur* lc, InsInfo* ins) {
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
        ins->base_v = x64_jit_read_imm_v128(c, &lc->ci, ins->rty);
    }
    ins->lane = (unsigned)eir2_jit_cur_uleb(&lc->ci);
    decode_insertelt_imm(c, lc, ins);
    if (x64_cur_overrun(lc)) {
        return x64_jit_fail(c, "EIR v2 insertelt ran past stream end");
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_insertelt_zero_lane0_f32_sse2(X64Ctx* c, int dx, int ex) {
    if (dx == ex) {
        x64_movd_g_x(&c->a, X64_S0G, ex);
        x64_movd_x_g(&c->a, dx, X64_S0G);
    } else {
        x64_pxor_rr(&c->a, dx, dx);
        x64_movss_merge_rr(&c->a, dx, ex);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_insertelt_zero_lane0_fp(X64Ctx* c, int dx, int ex, unsigned ebits) {
    if (ebits == 64u) {
        x64_movq_clear_hi(&c->a, dx, ex);
    } else if (x64_jit_host_has_sse41()) {
        x64_insertps(&c->a, dx, ex, 0x0E);
    } else {
        emit_insertelt_zero_lane0_f32_sse2(c, dx, ex);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_insertelt_zero_lane0_int(X64Ctx* c, int dx, unsigned elt_slot, unsigned ebits) {
    int er = x64_jit_int_operand(c, elt_slot, X64_S0G);
    if (ebits == 64u) {
        x64_movq_x_g(&c->a, dx, er);
    } else {
        x64_movd_x_g(&c->a, dx, er);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_insertelt_zero_lane0(X64Ctx* c, const InsInfo* ins, int dp) {
    unsigned ebits = eir2_type_bits(ins->ety);
    int dx = (dp >= 0) ? dp : X64_S0X;
    if (eir2_type_class(ins->ety) == EIR2_RC_VEC) {
        int ex = x64_jit_vec_operand(c, ins->elt_slot, X64_S1X);
        emit_insertelt_zero_lane0_fp(c, dx, ex, ebits);
    } else {
        emit_insertelt_zero_lane0_int(c, dx, ins->elt_slot, ebits);
    }
    x64_jit_vec_result_store(c, ins->dst, dx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_insertelt_const_fold(X64Ctx* c, const InsInfo* ins, int dp) {
    unsigned ebits = eir2_type_bits(ins->ety);
    Eir2JitV128 res = ins->base_zero_or_poison ? (Eir2JitV128) { 0, 0 } : ins->base_v;
    if (ins->rty == EIR2_T_V2F32) {
        res.hi = 0;
    }
    x64_v128_put_lane(&res, ebits, ins->lane, ins->elt_bits & eir2_jit_width_mask(ebits));
    store_const_v128_or_zero(c, ins->dst, res, dp);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int load_insertelt_elt_fp(X64Ctx* c, const InsInfo* ins, unsigned ebits) {
    if (ins->elt_imm) {
        x64_jit_set_xmm_const(c, X64_S1X, ins->elt_bits, ebits == 32u);
        return X64_S1X;
    }
    return x64_jit_vec_operand(c, ins->elt_slot, X64_S1X);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int load_insertelt_elt_int(X64Ctx* c, const InsInfo* ins, unsigned ebits) {
    if (ins->elt_imm) {
        x64_mov_ri(&c->a, 1, X64_S1G, ins->elt_bits & eir2_jit_width_mask(ebits));
        return X64_S1G;
    }
    return x64_jit_int_operand(c, ins->elt_slot, X64_S1G);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void load_insertelt_base(X64Ctx* c, const InsInfo* ins, int bx, int half) {
    if (ins->base_zero_or_poison) {
        x64_pxor_rr(&c->a, bx, bx);
    } else if (ins->base_imm) {
        Eir2JitV128 bv = { ins->base_v.lo, half ? 0 : ins->base_v.hi };
        x64_jit_set_xmm_v128(c, bx, bv);
    } else {
        x64_jit_load_vec_slot(c, bx, ins->base_slot);
        if (half) {
            x64_movq_clear_hi(&c->a, bx, bx);
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void finish_insertelt_store(X64Ctx* c, unsigned dst, int bx, int half) {
    if (half) {
        x64_movq_clear_hi(&c->a, bx, bx);
    }
    x64_jit_vec_result_store(c, dst, bx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_insertelt_general_fp(X64Ctx* c, const InsInfo* ins, unsigned ebits, int half, int dp) {
    int ex = load_insertelt_elt_fp(c, ins, ebits);
    int bx = (dp >= 0 && dp != ex) ? dp : X64_S0X;
    load_insertelt_base(c, ins, bx, half);
    x64_jit_emit_insert_fp_lane_reg(c, bx, ex, ebits, ins->lane);
    finish_insertelt_store(c, ins->dst, bx, half);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_insertelt_general_int(X64Ctx* c, const InsInfo* ins, unsigned ebits, int half, int dp) {
    int er = load_insertelt_elt_int(c, ins, ebits);
    int bx = (dp >= 0) ? dp : X64_S0X;
    load_insertelt_base(c, ins, bx, half);
    x64_jit_emit_insert_int_lane_reg(c, bx, er, ebits, ins->lane);
    finish_insertelt_store(c, ins->dst, bx, half);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_insertelt_general(X64Ctx* c, const InsInfo* ins, int dp) {
    unsigned ebits = eir2_type_bits(ins->ety);
    int half = (ins->rty == EIR2_T_V2F32);
    if (eir2_type_class(ins->ety) == EIR2_RC_VEC) {
        emit_insertelt_general_fp(c, ins, ebits, half, dp);
    } else {
        emit_insertelt_general_int(c, ins, ebits, half, dp);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_insertelt_dispatch(X64Ctx* c, const InsInfo* ins, int dp) {
    if ((ins->base_zero_or_poison || ins->base_imm) && ins->elt_imm) {
        emit_insertelt_const_fold(c, ins, dp);
    } else if (ins->base_zero_or_poison && ins->lane == 0) {
        emit_insertelt_zero_lane0(c, ins, dp);
    } else {
        emit_insertelt_general(c, ins, dp);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int x64_jit_lower_insertelt(X64Ctx* c, X64LowerCur* lc) {
    InsInfo ins;
    if (decode_insertelt(c, lc, &ins) < 0 || !lc->emit) {
        return c->failed ? -1 : 0;
    }
    emit_insertelt_dispatch(c, &ins, x64_vec_slot_phys(c, ins.dst));
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_extract_fp64_lane(X64Ctx* c, int dx, int sx, unsigned lane) {
    if (lane == 0) {
        x64_movq_clear_hi(&c->a, dx, sx);
        return;
    }
    if (dx != sx) {
        x64_movaps_rr(&c->a, dx, sx);
    }
    x64_psrldq_imm(&c->a, dx, 8);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_extract_fp_lane(X64Ctx* c, unsigned dst, int sx, unsigned ebits, unsigned lane) {
    int dx = x64_jit_vec_result_reg(c, dst, X64_S1X);
    if (ebits == 64u) {
        emit_extract_fp64_lane(c, dx, sx, lane);
    } else if (lane != 0) {
        x64_pshufd(&c->a, dx, sx, (uint8_t)lane);
    } else if (dx != sx) {
        x64_movaps_rr(&c->a, dx, sx);
    }
    x64_jit_vec_result_store(c, dst, dx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_extract_int_lane_slot(X64Ctx* c, Eir2Type ety, unsigned dst, int sx, unsigned ebits, unsigned lane) {
    int r = x64_jit_int_result_reg(c, dst);
    x64_jit_emit_extract_int_lane_reg(c, r, sx, ebits, lane);
    if (eir2_type_bits(ety) < ebits) {
        x64_jit_mask_reg(c, r, eir2_type_bits(ety));
    }
    x64_jit_int_result_store(c, dst, r);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int x64_jit_lower_extractelt(X64Ctx* c, X64LowerCur* lc) {
    uint8_t tb = eir2_jit_cur_u8(&lc->co);
    Eir2Type ety = (Eir2Type)(tb & 0x0fu);
    Eir2Type vty = (Eir2Type)(tb >> 4);
    unsigned dst = eir2_jit_cur_slot(&lc->cr);
    unsigned src = eir2_jit_cur_slot(&lc->cr);
    uint64_t lane = eir2_jit_cur_uleb(&lc->ci);
    if (x64_cur_overrun(lc)) {
        return x64_jit_fail(c, "EIR v2 extractelt ran past stream end");
    }
    if (!lc->emit) {
        return 0;
    }

    unsigned ebits = eir2_type_bits(eir2_vec_elem(vty));
    int sx = x64_jit_vec_operand(c, src, X64_S0X);
    if (eir2_type_class(ety) == EIR2_RC_VEC) {
        emit_extract_fp_lane(c, dst, sx, ebits, (unsigned)lane);
    } else {
        emit_extract_int_lane_slot(c, ety, dst, sx, ebits, (unsigned)lane);
    }
    return 0;
}
