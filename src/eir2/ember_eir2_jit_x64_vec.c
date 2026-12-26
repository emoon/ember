// ember_eir2_jit_x64_vec.c — register-direct SSE2/SSE4.1 lane helpers and
// packed vector arithmetic/shift/select/cast lowering for the EIR v2 x86-64
// JIT backend.
// /

#include "ember_eir2_jit_x64_internal.h"

/* ---- Register-direct lane helpers (ZERO stack scratch round-trips) ------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

/* Self-inverse pshufd immediate swapping lane 0 with lane `k` (k in 1..3). */
static uint8_t pshufd_swap0(unsigned k) {
    static const uint8_t k_tbl[4] = { 0xE4, 0xE1, 0xC6, 0x27 };
    return k_tbl[k & 3u];
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_extract_int_lane0(X64Ctx* c, int dst_g, int sx, unsigned ebits) {
    if (ebits == 64u) {
        x64_movq_g_x(&c->a, dst_g, sx);
    } else {
        x64_movd_g_x(&c->a, dst_g, sx);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_extract_int_lane_sse41(X64Ctx* c, int dst_g, int sx, unsigned ebits, unsigned lane) {
    if (ebits == 64u) {
        x64_pextrq(&c->a, dst_g, sx, 1);
    } else {
        x64_pextrd(&c->a, dst_g, sx, (uint8_t)lane);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_extract_int_lane_sse2(X64Ctx* c, int dst_g, int sx, unsigned ebits, unsigned lane) {
    if (ebits == 64u) {
        x64_movaps_rr(&c->a, X64_S2X, sx);
        x64_psrldq_imm(&c->a, X64_S2X, 8);
        x64_movq_g_x(&c->a, dst_g, X64_S2X);
    } else {
        x64_pshufd(&c->a, X64_S2X, sx, (uint8_t)lane);
        x64_movd_g_x(&c->a, dst_g, X64_S2X);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_emit_extract_int_lane_reg(X64Ctx* c, int dst_g, int sx, unsigned ebits, unsigned lane) {
    if (lane == 0) {
        emit_extract_int_lane0(c, dst_g, sx, ebits);
    } else if (x64_jit_host_has_sse41()) {
        emit_extract_int_lane_sse41(c, dst_g, sx, ebits, lane);
    } else {
        emit_extract_int_lane_sse2(c, dst_g, sx, ebits, lane);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_emit_sse2_insert_f32_lane(X64Ctx* c, int dst_x, int src_x, unsigned lane) {
    if (lane == 0) {
        if (dst_x != src_x) {
            x64_movss_merge_rr(&c->a, dst_x, src_x);
        }
        return;
    }
    uint8_t sw = pshufd_swap0(lane);
    x64_pshufd(&c->a, dst_x, dst_x, sw);
    x64_movss_merge_rr(&c->a, dst_x, src_x);
    x64_pshufd(&c->a, dst_x, dst_x, sw);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_insert_int64_lane(X64Ctx* c, int dst_x, int src_g, unsigned lane) {
    if (x64_jit_host_has_sse41()) {
        x64_pinsrq(&c->a, dst_x, src_g, (uint8_t)lane);
        return;
    }
    x64_movq_x_g(&c->a, X64_S3X, src_g);
    if (lane == 0) {
        x64_movsd_merge_rr(&c->a, dst_x, X64_S3X);
    } else {
        x64_movlhps_rr(&c->a, dst_x, X64_S3X);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_emit_insert_int_lane_reg(X64Ctx* c, int dst_x, int src_g, unsigned ebits, unsigned lane) {
    if (ebits == 64u) {
        emit_insert_int64_lane(c, dst_x, src_g, lane);
        return;
    }
    if (x64_jit_host_has_sse41()) {
        x64_pinsrd(&c->a, dst_x, src_g, (uint8_t)lane);
    } else {
        x64_movd_x_g(&c->a, X64_S3X, src_g);
        x64_jit_emit_sse2_insert_f32_lane(c, dst_x, X64_S3X, lane);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_emit_insert_fp_lane_reg(X64Ctx* c, int dst_x, int src_x, unsigned ebits, unsigned lane) {
    if (ebits == 64u) {
        if (lane != 0) {
            x64_movlhps_rr(&c->a, dst_x, src_x);
        } else if (dst_x != src_x) {
            x64_movsd_merge_rr(&c->a, dst_x, src_x);
        }
    } else if (x64_jit_host_has_sse41()) {
        x64_insertps(&c->a, dst_x, src_x, (uint8_t)(lane << 4));
    } else {
        x64_jit_emit_sse2_insert_f32_lane(c, dst_x, src_x, lane);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vec_lane_step1(X64Ctx* c, unsigned lane, unsigned src_ebits, int extract_gpr, int sext_32) {
    if (lane > 0) {
        x64_psrldq_imm(&c->a, X64_S0X, src_ebits == 64u ? 8 : 4);
    }
    if (!extract_gpr) {
        return;
    }
    if (src_ebits == 64u) {
        x64_movq_g_x(&c->a, X64_S0G, X64_S0X);
        return;
    }
    x64_movd_g_x(&c->a, X64_S0G, X64_S0X);
    if (sext_32) {
        x64_movsxd(&c->a, X64_S0G, X64_S0G);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_emit_vec_lane_step2(X64Ctx* c, unsigned lane, unsigned ebits, int sext_32) {
    if (lane > 0) {
        uint8_t bytes = (ebits == 64u) ? 8 : 4;
        x64_psrldq_imm(&c->a, X64_S0X, bytes);
        x64_psrldq_imm(&c->a, X64_S1X, bytes);
    }
    if (ebits == 64u) {
        x64_movq_g_x(&c->a, X64_S0G, X64_S0X);
        x64_movq_g_x(&c->a, X64_S1G, X64_S1X);
        return;
    }
    x64_movd_g_x(&c->a, X64_S0G, X64_S0X);
    x64_movd_g_x(&c->a, X64_S1G, X64_S1X);
    if (sext_32) {
        x64_movsxd(&c->a, X64_S0G, X64_S0G);
        x64_movsxd(&c->a, X64_S1G, X64_S1G);
    }
}

/* ---- Packed vector FMT_VAL lowering -------------------------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void load_vec_src(X64Ctx* c, int into, const X64VecSrc* s) {
    if (s->is_imm) {
        x64_jit_set_xmm_v128(c, into, s->vimm);
    } else {
        x64_jit_load_vec_slot(c, into, s->slot);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_sse_op_with_vec_src(X64Ctx* c, uint8_t pfx, uint8_t opc, int dx, const X64VecSrc* s) {
    int sp = s->is_imm ? -1 : x64_vec_slot_phys(c, s->slot);
    if (sp >= 0) {
        x64_sse_rr(&c->a, pfx, 0, opc, dx, sp);
    } else if (s->is_imm) {
        x64_jit_sse_pool(c, pfx, opc, dx, s->vimm);
    } else {
        x64_sse_rsp(&c->a, pfx, 0, opc, dx, x64_vec_home_off(c, s->slot));
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vex_op_with_vec_src(X64Ctx* c, uint8_t pfx, uint8_t opc, int dx, int nds, const X64VecSrc* s) {
    int sp = s->is_imm ? -1 : x64_vec_slot_phys(c, s->slot);
    X64VexOp vop = { pfx, 1, 0, opc };
    if (sp >= 0) {
        x64_vex_rr(&c->a, vop, dx, nds, sp);
    } else if (s->is_imm) {
        x64_jit_vex_pool(c, pfx, opc, dx, nds, s->vimm);
    } else {
        x64_vex_rsp(&c->a, vop, dx, nds, x64_vec_home_off(c, s->slot));
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vex_vec_binop(X64Ctx* c, const X64VecBinop* op, int dx, const X64VecSrc* a, const X64VecSrc* b) {
    int ap = a->is_imm ? -1 : x64_vec_slot_phys(c, a->slot);
    int bp = b->is_imm ? -1 : x64_vec_slot_phys(c, b->slot);
    if (ap >= 0) {
        emit_vex_op_with_vec_src(c, op->pfx, op->opc, dx, ap, b);
    } else if (bp >= 0 && op->commut) {
        emit_vex_op_with_vec_src(c, op->pfx, op->opc, dx, bp, a);
    } else {
        int lhs = (bp == dx) ? X64_S0X : dx;
        load_vec_src(c, lhs, a);
        emit_vex_op_with_vec_src(c, op->pfx, op->opc, dx, lhs, b);
    }
    x64_jit_vec_result_store(c, op->dst, dx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_vec_binop_dst(X64Ctx* c, const X64VecBinop* op, const X64VecSrc* a, const X64VecSrc* b) {
    int dp = x64_vec_slot_phys(c, op->dst);
    int dx = (dp >= 0) ? dp : X64_S0X;
    if (x64_jit_host_has_avx()) {
        emit_vex_vec_binop(c, op, dx, a, b);
        return;
    }
    int ap = a->is_imm ? -1 : x64_vec_slot_phys(c, a->slot);
    int bp = b->is_imm ? -1 : x64_vec_slot_phys(c, b->slot);

    if (bp == dx && ap != dx) {
        if (op->commut) {
            emit_sse_op_with_vec_src(c, op->pfx, op->opc, dx, a);
            x64_jit_vec_result_store(c, op->dst, dx);
            return;
        }
        load_vec_src(c, X64_S0X, a);
        x64_sse_rr(&c->a, op->pfx, 0, op->opc, X64_S0X, dx);
        x64_jit_vec_result_store(c, op->dst, X64_S0X);
        return;
    }

    load_vec_src(c, dx, a);
    emit_sse_op_with_vec_src(c, op->pfx, op->opc, dx, b);
    x64_jit_vec_result_store(c, op->dst, dx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vec_binop_maybe_half(X64Ctx* c, const X64VecBinop* op, int half, const X64VecSrc* src) {
    if (!half) {
        x64_jit_vec_binop_dst(c, op, &src[0], &src[1]);
        return;
    }
    int dp = x64_vec_slot_phys(c, op->dst);
    if (dp >= 0) {
        x64_jit_vec_binop_dst(c, op, &src[0], &src[1]);
        x64_movq_clear_hi(&c->a, dp, dp);
        return;
    }
    load_vec_src(c, X64_S0X, &src[0]);
    emit_sse_op_with_vec_src(c, op->pfx, op->opc, X64_S0X, &src[1]);
    x64_movq_clear_hi(&c->a, X64_S0X, X64_S0X);
    x64_jit_store_vec_slot(c, op->dst, X64_S0X);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int vec_src_operand(X64Ctx* c, const X64VecSrc* s, int scratch) {
    if (s->is_imm) {
        x64_jit_set_xmm_v128(c, scratch, s->vimm);
        return scratch;
    }
    return x64_jit_vec_operand(c, s->slot, scratch);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_vec_int_mul(X64Ctx* c, unsigned lanes, unsigned ebits, unsigned dst, const X64VecSrc* src) {
    if (ebits == 32u && x64_jit_host_has_avx()) {
        int dx = x64_jit_vec_result_reg(c, dst, X64_S0X);
        int ax = vec_src_operand(c, &src[0], X64_S0X);
        int bx = vec_src_operand(c, &src[1], X64_S1X);
        X64VexOp vop = { 0x66, 2, 0, 0x40 };
        x64_vex_rr(&c->a, vop, dx, ax, bx); /* vpmulld */
        x64_jit_vec_result_store(c, dst, dx);
        return 0;
    }
    load_vec_src(c, X64_S0X, &src[0]);
    load_vec_src(c, X64_S1X, &src[1]);
    if (ebits == 32u && x64_jit_host_has_sse41()) {
        x64_sse38_rr(&c->a, 0, 0x40, X64_S0X, X64_S1X); /* pmulld */
        x64_jit_store_vec_slot(c, dst, X64_S0X);
        return 0;
    }
    x64_pxor_rr(&c->a, X64_S2X, X64_S2X);
    for (unsigned l = 0; l < lanes; l++) {
        x64_jit_emit_vec_lane_step2(c, l, ebits, 0);
        x64_imul_rr(&c->a, ebits == 64u ? 1 : 0, X64_S0G, X64_S1G);
        x64_jit_emit_insert_int_lane_reg(c, X64_S2X, X64_S0G, ebits, l);
    }
    x64_jit_store_vec_slot(c, dst, X64_S2X);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vec_shift_lane(X64Ctx* c, Eir2Op op, unsigned ebits, unsigned lane) {
    int is64 = (ebits == 64u);
    int ext = x64_shift_ext[op - EIR2_OP_SHL];
    x64_jit_emit_vec_lane_step2(c, lane, ebits, 0);
    x64_alu_ri(&c->a, 1, 7, X64_S1G, ebits);
    size_t jae_at = x64_jcc8(&c->a, 3);
    x64_shift_cl(&c->a, is64, ext, X64_S0G);
    size_t jmp_at = x64_jmp8(&c->a);
    x64_patch_rel8(&c->a, jae_at);
    if (op == EIR2_OP_ASHR) {
        x64_shift_imm(&c->a, is64, 7, X64_S0G, (uint8_t)(ebits - 1u));
    } else {
        x64_mov_ri(&c->a, 0, X64_S0G, 0);
    }
    x64_patch_rel8(&c->a, jmp_at);
    x64_jit_emit_insert_int_lane_reg(c, X64_S2X, X64_S0G, ebits, lane);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vec_splat_shift_op(X64Ctx* c, Eir2Op op, unsigned ebits, int dx, uint64_t k) {
    static const int k_ext[3] = { 6, 2, 4 }; /* SHL, LSHR, ASHR */
    uint8_t opc = (ebits == 64u) ? 0x73 : 0x72;
    uint8_t cnt = (k >= ebits) ? (uint8_t)(ebits - 1u) : (uint8_t)k;
    x64_pshift_imm(&c->a, opc, k_ext[op - EIR2_OP_SHL], dx, cnt);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int try_lower_vec_splat_shift(X64Ctx* c, Eir2Op op, unsigned ebits, unsigned dst, const X64VecSrc* src) {
    uint64_t k = 0;
    if (!src[1].is_imm || !eir2_jit_vec_imm_splat_u64(src[1].vimm, ebits, &k)) {
        return 0;
    }
    /* SSE2 has no 64-bit arithmetic right shift (psraq); only handle k == 0 for v2i64 ashr. */
    if (ebits == 64u && op == EIR2_OP_ASHR && k != 0) {
        return 0;
    }
    int dx = x64_jit_vec_result_reg(c, dst, X64_S0X);
    if (k >= ebits && op != EIR2_OP_ASHR) {
        x64_pxor_rr(&c->a, dx, dx);
    } else {
        load_vec_src(c, dx, &src[0]);
        if (k > 0) {
            emit_vec_splat_shift_op(c, op, ebits, dx, k);
        }
    }
    x64_jit_vec_result_store(c, dst, dx);
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_vec_int_shift(X64Ctx* c, Eir2Op op, unsigned lanes, unsigned ebits, unsigned dst,
                               const X64VecSrc* src) {
    if (try_lower_vec_splat_shift(c, op, ebits, dst, src)) {
        return 0;
    }
    load_vec_src(c, X64_S0X, &src[0]);
    load_vec_src(c, X64_S1X, &src[1]);
    x64_pxor_rr(&c->a, X64_S2X, X64_S2X);
    for (unsigned l = 0; l < lanes; l++) {
        emit_vec_shift_lane(c, op, ebits, l);
    }
    x64_jit_store_vec_slot(c, dst, X64_S2X);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vec_blend_term(X64Ctx* c, uint8_t opc, int acc_x, int scratch_x, const X64VecSrc* s) {
    if (s->is_imm) {
        x64_jit_sse_pool(c, 0x00, opc, acc_x, s->vimm);
    } else {
        int px = x64_jit_vec_operand(c, s->slot, scratch_x);
        x64_sse_rr(&c->a, 0x00, 0, opc, acc_x, px);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int load_vec_select_mask(X64Ctx* c, int half, const X64VecSrc* mask) {
    if (!half && !mask->is_imm && x64_vec_slot_phys(c, mask->slot) >= 0) {
        return x64_vec_slot_phys(c, mask->slot);
    }
    load_vec_src(c, X64_S3X, mask);
    if (half) {
        x64_pshufd(&c->a, X64_S3X, X64_S3X, 0x08);
    }
    return X64_S3X;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_vex_vec_select(X64Ctx* c, int half, unsigned dst, const X64VecSrc* src) {
    int dx = x64_jit_vec_result_reg(c, dst, X64_S2X);
    int mx = load_vec_select_mask(c, half, &src[0]);
    int fx = vec_src_operand(c, &src[2], X64_S0X);
    int tx = vec_src_operand(c, &src[1], X64_S1X);
    x64_vex_blendv_rr(&c->a, 0x4A, dx, fx, tx, mx);
    if (half) {
        x64_movq_clear_hi(&c->a, dx, dx);
    }
    x64_jit_vec_result_store(c, dst, dx);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_vec_select(X64Ctx* c, int half, unsigned dst, const X64VecSrc* src) {
    if (x64_jit_host_has_avx()) {
        return emit_vex_vec_select(c, half, dst, src);
    }
    load_vec_src(c, X64_S2X, &src[0]);
    if (half) {
        x64_pshufd(&c->a, X64_S2X, X64_S2X, 0x08);
    }
    x64_movaps_rr(&c->a, X64_S3X, X64_S2X);
    emit_vec_blend_term(c, 0x54, X64_S2X, X64_S0X, &src[1]);
    emit_vec_blend_term(c, 0x55, X64_S3X, X64_S1X, &src[2]);
    x64_sse_rr(&c->a, 0x00, 0, 0x56, X64_S2X, X64_S3X);
    if (half) {
        x64_movq_clear_hi(&c->a, X64_S2X, X64_S2X);
    }
    x64_jit_store_vec_slot(c, dst, X64_S2X);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vec_itofp_lane(X64Ctx* c, Eir2Op op, unsigned src_ebits, unsigned ebits, unsigned lane) {
    int dst_f32 = (ebits == 32u);
    emit_vec_lane_step1(c, lane, src_ebits, 1, op == EIR2_OP_SITOFP);
    if (op == EIR2_OP_UITOFP && src_ebits == 64u) {
        x64_jit_emit_uitofp_u64(c, X64_S2X, X64_S0G, dst_f32);
    } else {
        x64_pxor_rr(&c->a, X64_S2X, X64_S2X);
        x64_sse_rr(&c->a, dst_f32 ? 0xF3 : 0xF2, 1, 0x2A, X64_S2X, X64_S0G);
    }
    x64_jit_emit_insert_fp_lane_reg(c, X64_S1X, X64_S2X, ebits, lane);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vec_fptoi_lane(X64Ctx* c, Eir2Op op, unsigned src_ebits, unsigned ebits, unsigned lane) {
    int src_f32 = (src_ebits == 32u);
    emit_vec_lane_step1(c, lane, src_ebits, 0, 0);
    if (op == EIR2_OP_FPTOSI) {
        x64_sse_rr(&c->a, src_f32 ? 0xF3 : 0xF2, ebits == 64u ? 1 : 0, 0x2C, X64_S0G, X64_S0X);
    } else {
        x64_jit_emit_fptoui_scalar(c, X64_S0G, X64_S0X, src_f32, ebits);
    }
    x64_jit_emit_insert_int_lane_reg(c, X64_S1X, X64_S0G, ebits, lane);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int try_emit_vec_cvt_fast(X64Ctx* c, Eir2Op op, Eir2Type rty, Eir2Type aux, unsigned dst, const X64VecSrc* src) {
    uint8_t pfx;
    if (op == EIR2_OP_SITOFP && aux == EIR2_T_V4I32 && rty == EIR2_T_V4F32) {
        pfx = 0x00; /* cvtdq2ps */
    } else if (op == EIR2_OP_FPTOSI && aux == EIR2_T_V4F32 && rty == EIR2_T_V4I32) {
        pfx = 0xF3; /* cvttps2dq */
    } else {
        return 0;
    }
    int dx = x64_jit_vec_result_reg(c, dst, X64_S0X);
    load_vec_src(c, X64_S0X, &src[0]);
    x64_sse_rr(&c->a, pfx, 0, 0x5B, dx, X64_S0X);
    x64_jit_vec_result_store(c, dst, dx);
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_vec_cvt_int_fp(X64Ctx* c, Eir2Op op, Eir2Type rty, Eir2Type aux, unsigned dst, const X64VecSrc* src) {
    if (try_emit_vec_cvt_fast(c, op, rty, aux, dst, src)) {
        return 0;
    }
    unsigned lanes = eir2_vec_lanes(rty);
    unsigned ebits = eir2_type_bits(eir2_vec_elem(rty));
    unsigned src_ebits = eir2_type_bits(eir2_vec_elem(aux));
    int to_fp = (op == EIR2_OP_SITOFP || op == EIR2_OP_UITOFP);
    load_vec_src(c, X64_S0X, &src[0]);
    x64_pxor_rr(&c->a, X64_S1X, X64_S1X);
    for (unsigned l = 0; l < lanes; l++) {
        if (to_fp) {
            emit_vec_itofp_lane(c, op, src_ebits, ebits, l);
        } else {
            emit_vec_fptoi_lane(c, op, src_ebits, ebits, l);
        }
    }
    if (rty == EIR2_T_V2F32) {
        x64_movq_clear_hi(&c->a, X64_S1X, X64_S1X);
    }
    x64_jit_store_vec_slot(c, dst, X64_S1X);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_vec_fp_ext_trunc(X64Ctx* c, Eir2Op op, Eir2Type rty, Eir2Type aux, unsigned dst,
                                  const X64VecSrc* src) {
    int is_ext = (op == EIR2_OP_FPEXT);
    int ok = is_ext ? (aux == EIR2_T_V2F32 && rty == EIR2_T_V2F64) : (aux == EIR2_T_V2F64 && rty == EIR2_T_V2F32);
    if (!ok) {
        return x64_jit_fail(c, "EIR v2 packed fpext/fptrunc unexpected types");
    }
    int dx = x64_jit_vec_result_reg(c, dst, X64_S0X);
    load_vec_src(c, X64_S0X, &src[0]);
    x64_sse_rr(&c->a, is_ext ? 0x00 : 0x66, 0, 0x5A, dx, X64_S0X);
    x64_jit_vec_result_store(c, dst, dx);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vec_fneg(X64Ctx* c, unsigned ebits, int half, unsigned dst, const X64VecSrc* src) {
    Eir2JitV128 m;
    m.lo = (ebits == 64u) ? UINT64_C(0x8000000000000000) : UINT64_C(0x8000000080000000);
    m.hi = half ? 0 : m.lo;
    int dx = x64_jit_vec_result_reg(c, dst, X64_S0X);
    load_vec_src(c, dx, &src[0]);
    x64_jit_sse_pool(c, 0x00, 0x57, dx, m);
    if (half) {
        x64_movq_clear_hi(&c->a, dx, dx);
    }
    x64_jit_vec_result_store(c, dst, dx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vec_fp_binop(X64Ctx* c, Eir2Op op, unsigned ebits, int half, unsigned dst, const X64VecSrc* src) {
    X64VecBinop b = { (ebits == 64u) ? 0x66 : 0x00, x64_fp_binop_opc[op - EIR2_OP_FADD], dst,
                      op == EIR2_OP_FADD || op == EIR2_OP_FMUL };
    emit_vec_binop_maybe_half(c, &b, half, src);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vec_int_addsub(X64Ctx* c, Eir2Op op, unsigned ebits, unsigned dst, const X64VecSrc* src) {
    uint8_t opc = (op == EIR2_OP_ADD) ? (ebits == 64u ? 0xD4 : 0xFE) : (ebits == 64u ? 0xFB : 0xFA);
    X64VecBinop b = { 0x66, opc, dst, op == EIR2_OP_ADD };
    x64_jit_vec_binop_dst(c, &b, &src[0], &src[1]);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vec_bitwise(X64Ctx* c, Eir2Op op, int half, unsigned dst, const X64VecSrc* src) {
    uint8_t opc = (op == EIR2_OP_AND) ? 0x54 : (op == EIR2_OP_OR) ? 0x56 : 0x57;
    X64VecBinop b = { 0x00, opc, dst, 1 };
    emit_vec_binop_maybe_half(c, &b, half, src);
}

typedef struct {
    Eir2Op op;
    Eir2Type rty;
    Eir2Type aux;
    unsigned dst;
    unsigned lanes;
    unsigned ebits;
    int half;
} VecValArgs;

typedef int (*VecValFn)(X64Ctx* c, const VecValArgs* a, const X64VecSrc* src);

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int vv_fp_binop(X64Ctx* c, const VecValArgs* a, const X64VecSrc* src) {
    emit_vec_fp_binop(c, a->op, a->ebits, a->half, a->dst, src);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int vv_fneg(X64Ctx* c, const VecValArgs* a, const X64VecSrc* src) {
    emit_vec_fneg(c, a->ebits, a->half, a->dst, src);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int vv_int_addsub(X64Ctx* c, const VecValArgs* a, const X64VecSrc* src) {
    emit_vec_int_addsub(c, a->op, a->ebits, a->dst, src);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int vv_int_mul(X64Ctx* c, const VecValArgs* a, const X64VecSrc* src) {
    return lower_vec_int_mul(c, a->lanes, a->ebits, a->dst, src);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int vv_int_shift(X64Ctx* c, const VecValArgs* a, const X64VecSrc* src) {
    return lower_vec_int_shift(c, a->op, a->lanes, a->ebits, a->dst, src);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int vv_bitwise(X64Ctx* c, const VecValArgs* a, const X64VecSrc* src) {
    emit_vec_bitwise(c, a->op, a->half, a->dst, src);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int vv_select(X64Ctx* c, const VecValArgs* a, const X64VecSrc* src) {
    return lower_vec_select(c, a->half, a->dst, src);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int vv_fp_ext_trunc(X64Ctx* c, const VecValArgs* a, const X64VecSrc* src) {
    return lower_vec_fp_ext_trunc(c, a->op, a->rty, a->aux, a->dst, src);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int vv_cvt_int_fp(X64Ctx* c, const VecValArgs* a, const X64VecSrc* src) {
    return lower_vec_cvt_int_fp(c, a->op, a->rty, a->aux, a->dst, src);
}

static int vv_unary_fp(X64Ctx* c, const VecValArgs* a, const X64VecSrc* src) {
    x64_jit_emit_unary_fp_vec(c, a->op, a->rty, a->dst, src);
    return 0;
}

static int vv_fma(X64Ctx* c, const VecValArgs* a, const X64VecSrc* src) {
    x64_jit_emit_fma_vec(c, a->rty, a->dst, src);
    return 0;
}

static int vv_copysign(X64Ctx* c, const VecValArgs* a, const X64VecSrc* src) {
    x64_jit_emit_copysign_vec(c, a->rty, a->dst, src);
    return 0;
}

static const VecValFn s_vec_val_fn[EIR2_OP_COUNT] = {
    [EIR2_OP_FADD] = vv_fp_binop,
    [EIR2_OP_FSUB] = vv_fp_binop,
    [EIR2_OP_FMUL] = vv_fp_binop,
    [EIR2_OP_FDIV] = vv_fp_binop,
    [EIR2_OP_FMIN] = vv_fp_binop,
    [EIR2_OP_FMAX] = vv_fp_binop,
    [EIR2_OP_FNEG] = vv_fneg,
    [EIR2_OP_SQRT] = vv_unary_fp,
    [EIR2_OP_FABS] = vv_unary_fp,
    [EIR2_OP_FLOOR] = vv_unary_fp,
    [EIR2_OP_CEIL] = vv_unary_fp,
    [EIR2_OP_FTRUNC] = vv_unary_fp,
    [EIR2_OP_RINT] = vv_unary_fp,
    [EIR2_OP_NEARBYINT] = vv_unary_fp,
    [EIR2_OP_ROUND] = vv_unary_fp,
    [EIR2_OP_FMA] = vv_fma,
    [EIR2_OP_COPYSIGN] = vv_copysign,
    [EIR2_OP_ADD] = vv_int_addsub,
    [EIR2_OP_SUB] = vv_int_addsub,
    [EIR2_OP_MUL] = vv_int_mul,
    [EIR2_OP_SHL] = vv_int_shift,
    [EIR2_OP_LSHR] = vv_int_shift,
    [EIR2_OP_ASHR] = vv_int_shift,
    [EIR2_OP_AND] = vv_bitwise,
    [EIR2_OP_OR] = vv_bitwise,
    [EIR2_OP_XOR] = vv_bitwise,
    [EIR2_OP_SELECT] = vv_select,
    [EIR2_OP_FPEXT] = vv_fp_ext_trunc,
    [EIR2_OP_FPTRUNC] = vv_fp_ext_trunc,
    [EIR2_OP_SITOFP] = vv_cvt_int_fp,
    [EIR2_OP_UITOFP] = vv_cvt_int_fp,
    [EIR2_OP_FPTOSI] = vv_cvt_int_fp,
    [EIR2_OP_FPTOUI] = vv_cvt_int_fp,
};

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int x64_jit_lower_vec_val(X64Ctx* c, Eir2Op op, Eir2Type rty, Eir2Type aux, unsigned dst, const X64VecSrc* src) {
    VecValFn fn = ((unsigned)op < EIR2_OP_COUNT) ? s_vec_val_fn[op] : NULL;
    if (!fn) {
        return x64_jit_fail(c, "unhandled EIR v2 vector op in x64 backend");
    }
    VecValArgs a = { op, rty, aux, dst, eir2_vec_lanes(rty), eir2_type_bits(eir2_vec_elem(rty)), rty == EIR2_T_V2F32 };
    return fn(c, &a, src);
}
