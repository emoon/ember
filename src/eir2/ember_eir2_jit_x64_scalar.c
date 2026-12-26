// ember_eir2_jit_x64_scalar.c — scalar integer ALU, shifts, funnel shifts,
// divide/remainder, scalar FP binop/fneg, SELECT, GEP, and FMT_VAL dispatch
// for the EIR v2 x86-64 JIT backend.
// /

#include "ember_eir2_jit_x64_internal.h"

static const struct {
    uint8_t rr_opc;
    uint8_t rm_opc;
    int ri_ext;
} k_int_alu_enc[6] = {
    { 0x01, 0x03, 0 }, { 0x29, 0x2B, 5 }, { 0x00, 0x00, 0 }, { 0x21, 0x23, 4 }, { 0x09, 0x0B, 1 }, { 0x31, 0x33, 6 },
};

/* ---- Opcode classification predicates ------------------------------------ */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int scalar_op_needs_vtmp(Eir2Op op) {
    return op == EIR2_OP_FSHL || op == EIR2_OP_FSHR || (op >= EIR2_OP_UDIV && op <= EIR2_OP_SREM);
}

/* ---- Scalar integer ALU -------------------------------------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void load_scalar_int_into(X64Ctx* c, int reg, const X64ScalarSrc* s) {
    if (s->is_imm) {
        x64_mov_ri(&c->a, 1, reg, s->ival);
    } else {
        x64_jit_load_int_slot(c, reg, s->slot);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int try_emit_lea32_add(X64Ctx* c, int r, int ap, int bp, const X64ScalarSrc* src) {
    if (ap >= 0 && bp >= 0) {
        x64_lea32_bis(&c->a, r, ap, bp, 0);
        return 1;
    }
    if (ap >= 0 && src[1].is_imm) {
        x64_lea32_bd(&c->a, r, ap, (int32_t)(uint32_t)src[1].ival);
        return 1;
    }
    if (bp >= 0 && src[0].is_imm) {
        x64_lea32_bd(&c->a, r, bp, (int32_t)(uint32_t)src[0].ival);
        return 1;
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_alu_with_imm(X64Ctx* c, Eir2Op op, int sz, int r, uint64_t ival) {
    uint8_t rr_opc = k_int_alu_enc[op - EIR2_OP_ADD].rr_opc;
    int ri_ext = k_int_alu_enc[op - EIR2_OP_ADD].ri_ext;
    if (op == EIR2_OP_MUL) {
        if (sz == 0 || (int64_t)(int32_t)ival == (int64_t)ival) {
            x64_imul_rri(&c->a, sz, r, r, (int32_t)(uint32_t)ival);
        } else {
            x64_mov_ri(&c->a, 1, X64_S1G, ival);
            x64_imul_rr(&c->a, sz, r, X64_S1G);
        }
    } else if (sz == 0 || (int64_t)(int32_t)ival == (int64_t)ival) {
        x64_alu_ri(&c->a, sz, ri_ext, r, (uint32_t)ival);
    } else {
        x64_mov_ri(&c->a, 1, X64_S1G, ival);
        x64_alu_rr(&c->a, sz, rr_opc, r, X64_S1G);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_alu_with_rhs(X64Ctx* c, Eir2Op op, int sz, int r, const X64ScalarSrc* rhs) {
    if (rhs->is_imm) {
        emit_alu_with_imm(c, op, sz, r, rhs->ival);
        return;
    }
    int rp = x64_int_slot_phys(c, rhs->slot);
    if (op == EIR2_OP_MUL) {
        int rhs_reg = (rp >= 0) ? rp : x64_jit_int_operand(c, rhs->slot, X64_S1G);
        x64_imul_rr(&c->a, sz, r, rhs_reg);
    } else if (rp >= 0) {
        x64_alu_rr(&c->a, sz, k_int_alu_enc[op - EIR2_OP_ADD].rr_opc, r, rp);
    } else {
        x64_gpr_rsp(&c->a, sz, k_int_alu_enc[op - EIR2_OP_ADD].rm_opc, r, x64_int_home_off(c, rhs->slot));
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int scalar_src_phys(const X64Ctx* c, const X64ScalarSrc* s) {
    return s->is_imm ? -2 : x64_int_slot_phys(c, s->slot);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int scalar_aliases_dst(const X64ScalarSrc* s, int phys, int dst_r) {
    return !s->is_imm && phys == dst_r && dst_r != X64_S0G;
}

typedef struct {
    Eir2Op op;
    int sz;
    int r;
    int a_alias;
    int b_alias;
} IntAluPlan;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int can_use_lea32_add(Eir2Op op, unsigned wbits, const IntAluPlan* p) {
    if (op != EIR2_OP_ADD || wbits != 32u || p->r == X64_S0G) {
        return 0;
    }
    return !p->a_alias && !p->b_alias;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_int_alu_body(X64Ctx* c, const IntAluPlan* p, const X64ScalarSrc* src) {
    if (p->b_alias && !p->a_alias && p->op == EIR2_OP_SUB) {
        x64_mov_rr(&c->a, 1, X64_S1G, p->r);
        load_scalar_int_into(c, p->r, &src[0]);
        x64_alu_rr(&c->a, p->sz, 0x29, p->r, X64_S1G);
        return;
    }
    if (p->b_alias && !p->a_alias) {
        emit_alu_with_rhs(c, p->op, p->sz, p->r, &src[0]);
        return;
    }
    if (!p->a_alias) {
        load_scalar_int_into(c, p->r, &src[0]);
    }
    emit_alu_with_rhs(c, p->op, p->sz, p->r, &src[1]);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_scalar_int_alu(X64Ctx* c, Eir2Op op, unsigned wbits, unsigned dst, const X64ScalarSrc* src) {
    int r = x64_jit_int_result_reg(c, dst);
    int ap = scalar_src_phys(c, &src[0]);
    int bp = scalar_src_phys(c, &src[1]);
    IntAluPlan plan
        = { op, (wbits <= 32u) ? 0 : 1, r, scalar_aliases_dst(&src[0], ap, r), scalar_aliases_dst(&src[1], bp, r) };

    if (can_use_lea32_add(op, wbits, &plan) && try_emit_lea32_add(c, r, ap, bp, src)) {
        return 0;
    }
    emit_int_alu_body(c, &plan, src);
    if (wbits < 32u) {
        x64_jit_mask_reg(c, r, wbits);
    }
    x64_jit_int_result_store(c, dst, r);
    return 0;
}

/* ---- Shifts, funnel shifts & divide/rem ---------------------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int try_emit_shift32_imm(X64Ctx* c, int ext, unsigned wbits, unsigned dst, const X64ScalarSrc* src) {
    if (wbits != 32u || !src[1].is_imm || (src[1].ival & 63u) >= 32u) {
        return 0;
    }
    int r = x64_jit_int_result_reg(c, dst);
    uint8_t cnt = (uint8_t)(src[1].ival & 63u);
    if (src[0].is_imm) {
        x64_mov_ri(&c->a, 1, r, src[0].ival & 0xffffffffull);
    } else {
        x64_jit_load_int_slot(c, r, src[0].slot);
    }
    if (cnt) {
        x64_shift_imm(&c->a, 0, ext, r, cnt);
    } else {
        x64_jit_zext_reg(c, r, 32u);
    }
    x64_jit_int_result_store(c, dst, r);
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void load_shift_lhs(X64Ctx* c, Eir2Op op, unsigned wbits, int r, const X64ScalarSrc* lhs) {
    if (lhs->is_imm) {
        uint64_t v = (op == EIR2_OP_LSHR) ? (lhs->ival & eir2_jit_width_mask(wbits)) : lhs->ival;
        x64_mov_ri(&c->a, 1, r, v);
        if (op == EIR2_OP_ASHR) {
            x64_jit_sext_reg(c, r, wbits);
        }
        return;
    }
    x64_jit_load_int_slot(c, r, lhs->slot);
    if (op == EIR2_OP_LSHR && wbits < 64u) {
        x64_jit_zext_reg(c, r, wbits);
    } else if (op == EIR2_OP_ASHR) {
        x64_jit_sext_reg(c, r, wbits);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_scalar_shift(X64Ctx* c, Eir2Op op, unsigned wbits, unsigned dst, const X64ScalarSrc* src) {
    int ext = x64_shift_ext[op - EIR2_OP_SHL];
    if (try_emit_shift32_imm(c, ext, wbits, dst, src)) {
        return 0;
    }
    if (!src[1].is_imm) {
        x64_jit_load_int_slot(c, X64_S1G, src[1].slot);
        if (wbits < 64u) {
            x64_jit_zext_reg(c, X64_S1G, wbits);
        }
    }
    int r = x64_jit_int_result_reg(c, dst);
    load_shift_lhs(c, op, wbits, r, &src[0]);
    if (src[1].is_imm) {
        x64_shift_imm(&c->a, 1, ext, r, (uint8_t)((src[1].ival & eir2_jit_width_mask(wbits)) & 63u));
    } else {
        x64_shift_cl(&c->a, 1, ext, r);
    }
    if (op != EIR2_OP_LSHR) {
        x64_jit_mask_reg(c, r, wbits);
    }
    x64_jit_int_result_store(c, dst, r);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_scalar_funnel_shift(X64Ctx* c, Eir2Op op, unsigned wbits, unsigned dst, const X64ScalarSrc* src) {
    unsigned w = wbits ? wbits : 1u;
    int primary = (op == EIR2_OP_FSHL) ? 0 : 1;

    load_scalar_int_into(c, X64_S0G, &src[1 - primary]);
    x64_jit_zext_reg(c, X64_S0G, w);
    x64_gpr_rsp(&c->a, 1, 0x89, X64_S0G, c->vtmp_off);

    load_scalar_int_into(c, X64_S0G, &src[primary]);
    x64_jit_zext_reg(c, X64_S0G, w);

    load_scalar_int_into(c, X64_S1G, &src[2]);
    x64_alu_ri(&c->a, 1, 4, X64_S1G, w - 1u);
    x64_test_rr(&c->a, 1, X64_S1G);
    size_t jz_at = x64_jcc8(&c->a, 4);

    int sh_primary = (op == EIR2_OP_FSHL) ? 4 : 5;
    int sh_other = (op == EIR2_OP_FSHL) ? 5 : 4;
    x64_shift_cl(&c->a, 1, sh_primary, X64_S0G);
    x64_neg_r(&c->a, 1, X64_S1G);
    x64_alu_ri(&c->a, 1, 0, X64_S1G, w);
    x64_gpr_rsp(&c->a, 1, 0xD3, sh_other, c->vtmp_off);
    x64_gpr_rsp(&c->a, 1, 0x0B, X64_S0G, c->vtmp_off);

    x64_patch_rel8(&c->a, jz_at);
    x64_jit_mask_reg(c, X64_S0G, wbits);
    x64_jit_store_int_slot(c, dst, X64_S0G);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void load_divrem_arg(X64Ctx* c, int reg, const X64ScalarSrc* s, int sgn, unsigned wbits) {
    load_scalar_int_into(c, reg, s);
    if (sgn) {
        x64_jit_sext_reg(c, reg, wbits);
    } else {
        x64_jit_zext_reg(c, reg, wbits);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static size_t emit_sdiv64_ovf_guard(X64Ctx* c, int want_rem) {
    x64_mov_ri(&c->a, 1, 2, (uint64_t)INT64_MIN);
    x64_alu_rr(&c->a, 1, 0x39, 0, 2);
    size_t jne1 = x64_jcc8(&c->a, 5);
    x64_mov_ri(&c->a, 1, 2, ~UINT64_C(0));
    x64_alu_rr(&c->a, 1, 0x39, X64_S1G, 2);
    size_t jne2 = x64_jcc8(&c->a, 5);
    if (want_rem) {
        x64_alu_rr(&c->a, 1, 0x31, X64_S0G, X64_S0G);
    }
    size_t jmp_ovf = x64_jmp8(&c->a);
    x64_patch_rel8(&c->a, jne1);
    x64_patch_rel8(&c->a, jne2);
    return jmp_ovf;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_div_instruction(X64Ctx* c, int sgn) {
    if (sgn) {
        x64_rex(&c->a, 1, 0, 0, 0, 0);
        x64_e8(&c->a, 0x99); /* cqo */
    } else {
        x64_alu_rr(&c->a, 0, 0x31, 2, 2);
    }
    x64_rex(&c->a, 1, 0, 0, X64_S1G, 0);
    x64_e8(&c->a, 0xF7);
    x64_modrm(&c->a, 3, sgn ? 7 : 6, X64_S1G); /* idiv/div rcx */
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_scalar_divrem(X64Ctx* c, Eir2Op op, unsigned wbits, unsigned dst, const X64ScalarSrc* src) {
    int sgn = (op == EIR2_OP_SDIV || op == EIR2_OP_SREM);
    int want_rem = (op == EIR2_OP_UREM || op == EIR2_OP_SREM);
    load_divrem_arg(c, X64_S0G, &src[0], sgn, wbits);
    load_divrem_arg(c, X64_S1G, &src[1], sgn, wbits);

    x64_gpr_rsp(&c->a, 1, 0x89, 0, c->vtmp_off);
    x64_gpr_rsp(&c->a, 1, 0x89, 2, c->vtmp_off + 8);
    x64_test_rr(&c->a, 1, X64_S1G);
    size_t jz_at = x64_jcc8(&c->a, 4);
    x64_mov_rr(&c->a, 1, 0, X64_S0G);

    size_t jmp_ovf = 0;
    int has_ovf = (sgn && wbits == 64u);
    if (has_ovf) {
        jmp_ovf = emit_sdiv64_ovf_guard(c, want_rem);
    }
    emit_div_instruction(c, sgn);

    x64_mov_rr(&c->a, 1, X64_S0G, want_rem ? 2 : 0);
    size_t jmp_at = x64_jmp8(&c->a);
    x64_patch_rel8(&c->a, jz_at);
    x64_alu_rr(&c->a, 1, 0x31, X64_S0G, X64_S0G);
    x64_patch_rel8(&c->a, jmp_at);
    if (has_ovf) {
        x64_patch_rel8(&c->a, jmp_ovf);
    }
    x64_gpr_rsp(&c->a, 1, 0x8B, 0, c->vtmp_off);
    x64_gpr_rsp(&c->a, 1, 0x8B, 2, c->vtmp_off + 8);
    x64_jit_mask_reg(c, X64_S0G, wbits);
    x64_jit_store_int_slot(c, dst, X64_S0G);
    return 0;
}

/* ---- Scalar FP binop, FNEG, SELECT & GEP --------------------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_scalar_fp_binop(X64Ctx* c, Eir2Op op, Eir2Type rty, unsigned dst, const X64ScalarSrc* src) {
    int is32 = (rty == EIR2_T_F32);
    X64VecSrc a = { src[0].is_imm, src[0].slot, { is32 ? (src[0].fbits & 0xffffffffull) : src[0].fbits, 0 } };
    X64VecSrc b = { src[1].is_imm, src[1].slot, { is32 ? (src[1].fbits & 0xffffffffull) : src[1].fbits, 0 } };
    X64VecBinop desc
        = { is32 ? 0xF3 : 0xF2, x64_fp_binop_opc[op - EIR2_OP_FADD], dst, op == EIR2_OP_FADD || op == EIR2_OP_FMUL };
    x64_jit_vec_binop_dst(c, &desc, &a, &b);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_scalar_fneg(X64Ctx* c, Eir2Type rty, unsigned dst, const X64ScalarSrc* src) {
    int is32 = (rty == EIR2_T_F32);
    int dx = x64_jit_vec_result_reg(c, dst, X64_S0X);
    uint64_t sign = is32 ? UINT64_C(0x80000000) : UINT64_C(0x8000000000000000);
    if (src[0].is_imm) {
        x64_jit_set_xmm_const(c, dx, src[0].fbits ^ sign, is32);
    } else {
        x64_jit_load_vec_slot(c, dx, src[0].slot);
        x64_jit_sse_pool(c, 0x00, 0x57, dx, (Eir2JitV128) { sign, 0 });
    }
    x64_jit_vec_result_store(c, dst, dx);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int scalar_fp_is_pos_zero(const X64ScalarSrc* s, int is32) {
    if (!s->is_imm) {
        return 0;
    }
    uint64_t bits = is32 ? (s->fbits & 0xffffffffull) : s->fbits;
    return bits == 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_scalar_fp_blend_term(X64Ctx* c, uint8_t opc, int acc_x, int scratch_x, const X64ScalarSrc* s,
                                      int is32) {
    if (s->is_imm) {
        Eir2JitV128 v = { is32 ? (s->fbits & 0xffffffffull) : s->fbits, 0 };
        x64_jit_sse_pool(c, 0x00, opc, acc_x, v);
    } else {
        int px = x64_jit_vec_operand(c, s->slot, scratch_x);
        x64_sse_rr(&c->a, 0x00, 0, opc, acc_x, px);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_scalar_fp_zero_blend(X64Ctx* c, uint8_t opc, unsigned dst, const X64ScalarSrc* s, int is32) {
    if (x64_jit_host_has_avx()) {
        int dx = x64_jit_vec_result_reg(c, dst, X64_S2X);
        if (s->is_imm) {
            Eir2JitV128 v = { is32 ? (s->fbits & 0xffffffffull) : s->fbits, 0 };
            x64_jit_vex_pool(c, 0x00, opc, dx, X64_S2X, v);
        } else {
            int px = x64_jit_vec_operand(c, s->slot, X64_S0X);
            x64_vex_rr(&c->a, (X64VexOp) { 0x00, 1, 0, opc }, dx, X64_S2X, px);
        }
        x64_jit_vec_result_store(c, dst, dx);
        return;
    }
    emit_scalar_fp_blend_term(c, opc, X64_S2X, X64_S0X, s, is32);
    x64_jit_store_vec_slot(c, dst, X64_S2X);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_scalar_select_vec(X64Ctx* c, Eir2Type rty, unsigned dst, const X64ScalarSrc* src) {
    int is32 = (rty == EIR2_T_F32);
    int fused = !src[0].is_imm && x64_jit_try_emit_fcmp_mask(c, src[0].slot, is32);
    if (!fused) {
        if (!src[0].is_imm) {
            x64_jit_cmp_read_int(c, src[0].slot);
        }
        load_scalar_int_into(c, X64_S1G, &src[0]);
        /* Build 64-bit all-ones / all-zeros mask from cond bit 0 for branchless blend. */
        x64_alu_ri(&c->a, 1, 4, X64_S1G, 1);
        x64_neg_r(&c->a, 1, X64_S1G);
        x64_movq_x_g(&c->a, X64_S2X, X64_S1G);
    }
    if (scalar_fp_is_pos_zero(&src[2], is32)) {
        emit_scalar_fp_zero_blend(c, 0x54, dst, &src[1], is32); /* andps / vandps */
        return 0;
    }
    if (scalar_fp_is_pos_zero(&src[1], is32)) {
        emit_scalar_fp_zero_blend(c, 0x55, dst, &src[2], is32); /* andnps / vandnps */
        return 0;
    }
    if (x64_jit_host_has_avx()) {
        int dx = x64_jit_vec_result_reg(c, dst, X64_S2X);
        int fx = src[2].is_imm ? (x64_jit_set_xmm_const(c, X64_S0X, src[2].fbits, is32), X64_S0X)
                               : x64_jit_vec_operand(c, src[2].slot, X64_S0X);
        int tx = src[1].is_imm ? (x64_jit_set_xmm_const(c, X64_S1X, src[1].fbits, is32), X64_S1X)
                               : x64_jit_vec_operand(c, src[1].slot, X64_S1X);
        x64_vex_blendv_rr(&c->a, is32 ? 0x4A : 0x4B, dx, fx, tx, X64_S2X);
        x64_jit_vec_result_store(c, dst, dx);
        return 0;
    }
    x64_movaps_rr(&c->a, X64_S3X, X64_S2X);
    emit_scalar_fp_blend_term(c, 0x54, X64_S2X, X64_S0X, &src[1], is32); /* andps */
    emit_scalar_fp_blend_term(c, 0x55, X64_S3X, X64_S1X, &src[2], is32); /* andnps */
    x64_sse_rr(&c->a, 0x00, 0, 0x56, X64_S2X, X64_S3X);                  /* orps */
    x64_jit_store_vec_slot(c, dst, X64_S2X);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void load_select_int_val(X64Ctx* c, int w, unsigned wbits, int reg, const X64ScalarSrc* s) {
    if (s->is_imm) {
        x64_mov_ri(&c->a, w, reg, s->ival & eir2_jit_width_mask(wbits));
    } else {
        x64_jit_load_int_slot(c, reg, s->slot);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_select_int_cmov(X64Ctx* c, int w, unsigned wbits, int cc, int r, const X64ScalarSrc* src) {
    int tp = scalar_src_phys(c, &src[1]);
    if (tp >= 0 && tp == r) {
        int fp = scalar_src_phys(c, &src[2]);
        if (fp == r) {
            if (wbits == 32u) {
                x64_mov_rr(&c->a, 0, r, r);
            }
            return;
        }
        if (fp < 0) {
            load_select_int_val(c, w, wbits, X64_S1G, &src[2]);
            fp = X64_S1G;
        }
        x64_cmovcc(&c->a, w, cc ^ 1, r, fp);
        return;
    }
    if (tp < 0) {
        load_select_int_val(c, w, wbits, X64_S1G, &src[1]);
        tp = X64_S1G;
    }
    load_select_int_val(c, w, wbits, r, &src[2]);
    x64_cmovcc(&c->a, w, cc, r, tp);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_select_int_const_cond(X64Ctx* c, int w, unsigned wbits, unsigned dst, int r, const X64ScalarSrc* src) {
    const X64ScalarSrc* chosen = &src[(src[0].ival & 1u) ? 1 : 2];
    load_select_int_val(c, w, wbits, r, chosen);
    if (wbits < 64u && !chosen->is_imm) {
        x64_jit_mask_reg(c, r, wbits);
    }
    x64_jit_int_result_store(c, dst, r);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void finalize_select_int_flags(X64Ctx* c, unsigned wbits, unsigned dst, int r) {
    if (wbits < 32u) {
        x64_jit_mask_reg(c, r, wbits);
        c->lastcmp.valid = 0;
        return;
    }
    if (!c->lastcmp.valid) {
        return;
    }
    int clobbers_a = (dst == c->lastcmp.a_slot);
    int clobbers_b = (!c->lastcmp.b_is_imm && dst == c->lastcmp.b_slot);
    if (clobbers_a || clobbers_b) {
        c->lastcmp.valid = 0;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_scalar_select_int(X64Ctx* c, unsigned wbits, unsigned dst, const X64ScalarSrc* src) {
    int w = (wbits == 64u) ? 1 : 0;
    int r = x64_jit_int_result_reg(c, dst);
    if (src[0].is_imm) {
        return emit_select_int_const_cond(c, w, wbits, dst, r, src);
    }
    int cc = x64_jit_emit_cond_cc(c, src[0].slot, X64_S1G);
    emit_select_int_cmov(c, w, wbits, cc, r, src);
    finalize_select_int_flags(c, wbits, dst, r);
    x64_jit_int_result_store(c, dst, r);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_scalar_select(X64Ctx* c, Eir2Type rty, unsigned dst, const X64ScalarSrc* src) {
    if (eir2_type_class(rty) == EIR2_RC_VEC) {
        return lower_scalar_select_vec(c, rty, dst, src);
    }
    return lower_scalar_select_int(c, eir2_type_bits(rty), dst, src);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_fast_gep_lea(X64Ctx* c, int r, int nregsrc, const int regp[2], uint32_t isum) {
    if (nregsrc == 2) {
        x64_lea32_bis(&c->a, r, regp[0], regp[1], (int32_t)isum);
    } else if (nregsrc == 1 && isum != 0) {
        x64_lea32_bd(&c->a, r, regp[0], (int32_t)isum);
    } else if (nregsrc == 1) {
        x64_mov_rr(&c->a, 0, r, regp[0]);
    } else {
        x64_mov_ri(&c->a, 0, r, isum);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int try_emit_fast_gep(X64Ctx* c, unsigned dst, unsigned nsrc, const X64ScalarSrc* src) {
    int nregsrc = 0, regp[2] = { 0, 0 };
    uint32_t isum = 0;
    for (unsigned k = 0; k < nsrc; k++) {
        if (src[k].is_imm) {
            isum += (uint32_t)src[k].ival;
            continue;
        }
        int p = x64_int_slot_phys(c, src[k].slot);
        if (p < 0 || nregsrc == 2) {
            return 0;
        }
        regp[nregsrc++] = p;
    }
    int r = x64_jit_int_result_reg(c, dst);
    emit_fast_gep_lea(c, r, nregsrc, regp, isum);
    x64_jit_int_result_store(c, dst, r);
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_gep_add_term(X64Ctx* c, const X64ScalarSrc* term) {
    if (term->is_imm) {
        if ((uint32_t)term->ival != 0) {
            x64_alu_ri(&c->a, 0, 0, X64_S0G, (uint32_t)term->ival);
        }
        return;
    }
    int sp = x64_jit_int_operand(c, term->slot, X64_S1G);
    x64_alu_rr(&c->a, 0, 0x01, X64_S0G, sp);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_scalar_gep(X64Ctx* c, unsigned dst, unsigned nsrc, const X64ScalarSrc* src) {
    if (try_emit_fast_gep(c, dst, nsrc, src)) {
        return 0;
    }
    if (src[0].is_imm) {
        x64_mov_ri(&c->a, 0, X64_S0G, (uint32_t)src[0].ival);
    } else {
        x64_jit_load_int_slot32(c, X64_S0G, src[0].slot);
    }
    for (unsigned k = 1; k < nsrc; k++) {
        emit_gep_add_term(c, &src[k]);
    }
    x64_jit_store_int_slot(c, dst, X64_S0G);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

typedef struct {
    Eir2Op op;
    Eir2Type rty;
    Eir2Type aux;
    unsigned dst;
    unsigned nsrc;
    uint8_t val_flags;
} ScalarValArgs;

typedef int (*ScalarValFn)(X64Ctx* c, const ScalarValArgs* a, const X64ScalarSrc* src);

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int sv_int_alu(X64Ctx* c, const ScalarValArgs* a, const X64ScalarSrc* src) {
    return lower_scalar_int_alu(c, a->op, eir2_type_bits(a->rty), a->dst, src);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int sv_shift(X64Ctx* c, const ScalarValArgs* a, const X64ScalarSrc* src) {
    return lower_scalar_shift(c, a->op, eir2_type_bits(a->rty), a->dst, src);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int sv_funnel(X64Ctx* c, const ScalarValArgs* a, const X64ScalarSrc* src) {
    return lower_scalar_funnel_shift(c, a->op, eir2_type_bits(a->rty), a->dst, src);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int sv_divrem(X64Ctx* c, const ScalarValArgs* a, const X64ScalarSrc* src) {
    return lower_scalar_divrem(c, a->op, eir2_type_bits(a->rty), a->dst, src);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int sv_fp_binop(X64Ctx* c, const ScalarValArgs* a, const X64ScalarSrc* src) {
    return lower_scalar_fp_binop(c, a->op, a->rty, a->dst, src);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int sv_fneg(X64Ctx* c, const ScalarValArgs* a, const X64ScalarSrc* src) {
    return lower_scalar_fneg(c, a->rty, a->dst, src);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int sv_select(X64Ctx* c, const ScalarValArgs* a, const X64ScalarSrc* src) {
    return lower_scalar_select(c, a->rty, a->dst, src);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int sv_gep(X64Ctx* c, const ScalarValArgs* a, const X64ScalarSrc* src) {
    return lower_scalar_gep(c, a->dst, a->nsrc, src);
}

static int sv_unary_fp(X64Ctx* c, const ScalarValArgs* a, const X64ScalarSrc* src) {
    x64_jit_emit_unary_fp_scalar(c, a->op, a->rty, a->dst, src);
    return 0;
}

static int sv_fma(X64Ctx* c, const ScalarValArgs* a, const X64ScalarSrc* src) {
    x64_jit_emit_fma_scalar(c, a->rty, a->dst, src);
    return 0;
}

static int sv_copysign(X64Ctx* c, const ScalarValArgs* a, const X64ScalarSrc* src) {
    x64_jit_emit_copysign_scalar(c, a->rty, a->dst, src);
    return 0;
}

static const ScalarValFn s_scalar_val_fn[EIR2_OP_COUNT] = {
    [EIR2_OP_ADD] = sv_int_alu,        [EIR2_OP_SUB] = sv_int_alu,     [EIR2_OP_MUL] = sv_int_alu,
    [EIR2_OP_AND] = sv_int_alu,        [EIR2_OP_OR] = sv_int_alu,      [EIR2_OP_XOR] = sv_int_alu,
    [EIR2_OP_SHL] = sv_shift,          [EIR2_OP_LSHR] = sv_shift,      [EIR2_OP_ASHR] = sv_shift,
    [EIR2_OP_FSHL] = sv_funnel,        [EIR2_OP_FSHR] = sv_funnel,     [EIR2_OP_UDIV] = sv_divrem,
    [EIR2_OP_SDIV] = sv_divrem,        [EIR2_OP_UREM] = sv_divrem,     [EIR2_OP_SREM] = sv_divrem,
    [EIR2_OP_FADD] = sv_fp_binop,      [EIR2_OP_FSUB] = sv_fp_binop,   [EIR2_OP_FMUL] = sv_fp_binop,
    [EIR2_OP_FDIV] = sv_fp_binop,      [EIR2_OP_FMIN] = sv_fp_binop,   [EIR2_OP_FMAX] = sv_fp_binop,
    [EIR2_OP_FNEG] = sv_fneg,          [EIR2_OP_SELECT] = sv_select,   [EIR2_OP_GEP] = sv_gep,
    [EIR2_OP_SQRT] = sv_unary_fp,      [EIR2_OP_FABS] = sv_unary_fp,   [EIR2_OP_FLOOR] = sv_unary_fp,
    [EIR2_OP_CEIL] = sv_unary_fp,      [EIR2_OP_FTRUNC] = sv_unary_fp, [EIR2_OP_RINT] = sv_unary_fp,
    [EIR2_OP_NEARBYINT] = sv_unary_fp, [EIR2_OP_ROUND] = sv_unary_fp,  [EIR2_OP_FMA] = sv_fma,
    [EIR2_OP_COPYSIGN] = sv_copysign,
};

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_scalar_val(X64Ctx* c, const ScalarValArgs* a, const X64ScalarSrc* src) {
    ScalarValFn fn = ((unsigned)a->op < EIR2_OP_COUNT) ? s_scalar_val_fn[a->op] : NULL;
    if (fn) {
        return fn(c, a, src);
    }
    return x64_jit_lower_scalar_misc(c, a->op, a->rty, a->aux, a->dst, a->val_flags, src);
}

/* ---- FMT_VAL top-level decoder & dispatch -------------------------------- */

typedef struct {
    Eir2Type rty;
    Eir2Type aux;
    unsigned dst;
    unsigned nsrc;
    uint8_t immmask;
    uint8_t val_flags;
} ValHead;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_vec_val_srcs(X64Ctx* c, X64LowerCur* lc, Eir2Type aux, unsigned nsrc, uint8_t immmask,
                                X64VecSrc* out) {
    memset(out, 0, sizeof(X64VecSrc) * EIR2_MAX_OP_SRCS);
    for (unsigned k = 0; k < nsrc; k++) {
        if ((immmask >> k) & 1u) {
            out[k].is_imm = 1;
            out[k].vimm = x64_jit_read_imm_v128(c, &lc->ci, aux);
        } else {
            out[k].slot = eir2_jit_cur_slot(&lc->cr);
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_scalar_val_srcs(X64Ctx* c, X64LowerCur* lc, Eir2Type aux, unsigned nsrc, uint8_t immmask,
                                   X64ScalarSrc* out) {
    memset(out, 0, sizeof(X64ScalarSrc) * EIR2_MAX_OP_SRCS);
    for (unsigned k = 0; k < nsrc; k++) {
        int is_imm = (immmask >> k) & 1u;
        out[k].is_imm = is_imm;
        if (!is_imm) {
            out[k].slot = eir2_jit_cur_slot(&lc->cr);
            continue;
        }
        if (eir2_type_class(aux) == EIR2_RC_VEC) {
            Eir2JitV128 fv = x64_jit_read_imm_vec_or_fp(c, &lc->ci, aux);
            out[k].fbits = fv.lo;
            out[k].ival = fv.lo;
        } else {
            out[k].ival = (uint64_t)eir2_jit_cur_sleb(&lc->ci);
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void scan_val_legacy_callout(X64Ctx* c, Eir2Op op) {
    int need_call
        = (op == EIR2_OP_FMA && !x64_jit_host_has_fma())
          || (eir2_op_is_unary_fp_math(op) && op != EIR2_OP_SQRT && op != EIR2_OP_FABS && !x64_jit_host_has_sse41());
    if (need_call) {
        c->has_any_call = 1;
        c->fn_csave_int_mask |= X64_SYSV_CALLER_INT_MASK;
        c->fn_csave_vec_mask |= 0xFFFu;
        c->need_vtmp = 1;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_val_vec(X64Ctx* c, Eir2Op op, X64LowerCur* lc, const ValHead* vh) {
    X64VecSrc vsrc[EIR2_MAX_OP_SRCS];
    decode_vec_val_srcs(c, lc, vh->aux, vh->nsrc, vh->immmask, vsrc);
    if (x64_cur_overrun(lc)) {
        return x64_jit_fail(c, "EIR v2 vector value op ran past stream end");
    }
    if (!lc->emit) {
        scan_val_legacy_callout(c, op);
        return 0;
    }
    int rc = x64_jit_lower_vec_val(c, op, vh->rty, vh->aux, vh->dst, vsrc);
    x64_jit_cmp_def_vec(c, vh->dst);
    return rc;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void mark_scalar_val_reads(X64Ctx* c, const ScalarValArgs* a, const X64ScalarSrc* src) {
    for (unsigned k = 0; k < a->nsrc; k++) {
        if (src[k].is_imm || (a->op == EIR2_OP_SELECT && k == 0)) {
            continue;
        }
        if (eir2_val_src_class(a->op, a->rty, a->aux, k) == EIR2_RC_INT) {
            x64_jit_cmp_read_int(c, src[k].slot);
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int try_lower_i1_cmp_combine(X64Ctx* c, const ScalarValArgs* a, const X64ScalarSrc* src, int* out_rc) {
    if (a->rty != EIR2_T_I1 || (a->op != EIR2_OP_AND && a->op != EIR2_OP_OR)) {
        return 0;
    }
    if (src[0].is_imm || src[1].is_imm) {
        return 0;
    }
    int emit_val = 0;
    int comb = x64_jit_cmp_try_combine_i1(c, a->op, a->dst, src[0].slot, src[1].slot, &emit_val);
    if (comb < 0) {
        *out_rc = -1;
        return 1;
    }
    if (!comb) {
        return 0;
    }
    *out_rc = emit_val ? lower_scalar_val(c, a, src) : 0;
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_scalar_val_tracked(X64Ctx* c, const ScalarValArgs* a, const X64ScalarSrc* src) {
    int rc = 0;
    if (try_lower_i1_cmp_combine(c, a, src, &rc)) {
        return rc;
    }
    mark_scalar_val_reads(c, a, src);
    rc = lower_scalar_val(c, a, src);
    x64_jit_cmp_def(c, eir2_type_class(a->rty) == EIR2_RC_VEC, a->dst);
    return rc;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int x64_jit_lower_val(X64Ctx* c, X64LowerCur* lc) {
    Eir2Op op = lc->op;
    uint8_t tb = eir2_jit_cur_u8(&lc->co);
    uint8_t nsrcf = eir2_jit_cur_u8(&lc->co);
    ValHead vh;
    vh.rty = (Eir2Type)(tb & 0x0fu);
    vh.aux = (Eir2Type)(tb >> 4);
    vh.nsrc = nsrcf & EIR2_VAL_NSRC_MASK;
    vh.val_flags = nsrcf & (EIR2_VAL_FLAG_NNAN | EIR2_VAL_FLAG_IN_RANGE);
    vh.immmask = (nsrcf & EIR2_VAL_HAS_IMM) ? eir2_jit_cur_u8(&lc->co) : 0;
    vh.dst = eir2_jit_cur_slot(&lc->cr);

    if (op == EIR2_OP_BITCAST) {
        return x64_jit_lower_bitcast(c, lc, vh.rty, vh.aux, vh.immmask, vh.dst);
    }
    if (eir2_type_is_vec(vh.rty)) {
        return lower_val_vec(c, op, lc, &vh);
    }

    X64ScalarSrc src[EIR2_MAX_OP_SRCS];
    decode_scalar_val_srcs(c, lc, vh.aux, vh.nsrc, vh.immmask, src);
    if (x64_cur_overrun(lc)) {
        return x64_jit_fail(c, "EIR v2 value op ran past stream end");
    }
    if (!lc->emit) {
        if (scalar_op_needs_vtmp(op)) {
            c->need_vtmp = 1;
        }
        scan_val_legacy_callout(c, op);
        return 0;
    }
    ScalarValArgs a = { op, vh.rty, vh.aux, vh.dst, vh.nsrc, vh.val_flags };
    return emit_scalar_val_tracked(c, &a, src);
}
