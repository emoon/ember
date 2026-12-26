// ember_eir2_jit_x64_cast.c — scalar FP conversions (UITOFP/FPTOUI/SITOFP/
// FPTOSI/FPEXT/FPTRUNC), integer casts (SEXT/ZEXT/TRUNC/PTRTOINT/INTTOPTR),
// and BITCAST lowering for the EIR v2 x86-64 JIT backend.
// /

#include "ember_eir2_jit_x64_internal.h"

/* ---- Exact scalar FP conversion helpers (UITOFP / FPTOUI) ---------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

// Convert GPR `src_g` (64-bit unsigned value) to f32 (is32) or f64 (!is32) in
// `dst_x` with exact IEEE-754 single rounding (no double rounding on f32).
void x64_jit_emit_uitofp_u64(X64Ctx* c, int dst_x, int src_g, int is32) {
    uint8_t pfx = is32 ? 0xF3 : 0xF2;
    x64_pxor_rr(&c->a, dst_x, dst_x);
    x64_test_rr(&c->a, 1, src_g);
    size_t js_at = x64_jcc8(&c->a, 8);             /* js Lhigh */
    x64_sse_rr(&c->a, pfx, 1, 0x2A, dst_x, src_g); /* cvtsi2ss/sd dst, src */
    size_t jmp_at = x64_jmp8(&c->a);               /* jmp Ldone */
    x64_patch_rel8(&c->a, js_at);
    int tmp = (src_g == X64_S0G) ? X64_S1G : X64_S0G;
    x64_mov_rr(&c->a, 1, tmp, src_g);
    x64_shift_imm(&c->a, 1, 5, tmp, 1);
    x64_alu_ri(&c->a, 1, 4, src_g, 1);
    x64_alu_rr(&c->a, 1, 0x09, tmp, src_g);
    x64_sse_rr(&c->a, pfx, 1, 0x2A, dst_x, tmp);
    x64_sse_rr(&c->a, pfx, 0, 0x58, dst_x, dst_x);
    x64_patch_rel8(&c->a, jmp_at);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_fptoui_narrow(X64Ctx* c, int dst_g, int src_x, int is32, unsigned wbits) {
    uint8_t upfx = is32 ? 0x00 : 0x66;
    uint8_t spfx = is32 ? 0xF3 : 0xF2;
    x64_pxor_rr(&c->a, X64_S2X, X64_S2X);
    x64_sse_rr(&c->a, upfx, 0, 0x2E, src_x, X64_S2X);
    size_t jp_at = x64_jcc8(&c->a, 10);
    size_t jb_at = x64_jcc8(&c->a, 2);

    uint64_t lim = is32 ? UINT64_C(0x4F800000) : UINT64_C(0x41F0000000000000);
    x64_jit_set_xmm_const(c, X64_S2X, lim, is32);
    x64_sse_rr(&c->a, upfx, 0, 0x2E, src_x, X64_S2X);
    size_t jae_at = x64_jcc8(&c->a, 3);
    x64_sse_rr(&c->a, spfx, 1, 0x2C, dst_g, src_x);
    x64_jit_mask_reg(c, dst_g, wbits);
    size_t jmp_at = x64_jmp8(&c->a);

    x64_patch_rel8(&c->a, jp_at);
    x64_patch_rel8(&c->a, jb_at);
    x64_patch_rel8(&c->a, jae_at);
    x64_mov_ri(&c->a, 0, dst_g, 0);
    x64_patch_rel8(&c->a, jmp_at);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_fptoui_u64_high(X64Ctx* c, int dst_g, int src_x, uint8_t spfx) {
    x64_movaps_rr(&c->a, X64_S3X, src_x);
    x64_sse_rr(&c->a, spfx, 0, 0x5C, X64_S3X, X64_S2X);
    x64_sse_rr(&c->a, spfx, 1, 0x2C, dst_g, X64_S3X);
    int tmp = (dst_g == X64_S0G) ? X64_S1G : X64_S0G;
    x64_mov_ri(&c->a, 1, tmp, UINT64_C(0x8000000000000000));
    x64_alu_rr(&c->a, 1, 0x31, dst_g, tmp);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_emit_fptoui_scalar(X64Ctx* c, int dst_g, int src_x, int is32, unsigned wbits) {
    if (wbits <= 32u) {
        emit_fptoui_narrow(c, dst_g, src_x, is32, wbits);
        return;
    }
    uint8_t upfx = is32 ? 0x00 : 0x66;
    uint8_t spfx = is32 ? 0xF3 : 0xF2;
    x64_pxor_rr(&c->a, X64_S2X, X64_S2X);
    x64_sse_rr(&c->a, upfx, 0, 0x2E, src_x, X64_S2X);
    size_t jp_at = x64_jcc8(&c->a, 10);
    size_t jb_at = x64_jcc8(&c->a, 2);

    x64_jit_set_xmm_const(c, X64_S2X, is32 ? UINT64_C(0x5F800000) : UINT64_C(0x43F0000000000000), is32);
    x64_sse_rr(&c->a, upfx, 0, 0x2E, src_x, X64_S2X);
    size_t jae64_at = x64_jcc8(&c->a, 3);

    x64_jit_set_xmm_const(c, X64_S2X, is32 ? UINT64_C(0x5F000000) : UINT64_C(0x43E0000000000000), is32);
    x64_sse_rr(&c->a, upfx, 0, 0x2E, src_x, X64_S2X);
    size_t jae63_at = x64_jcc8(&c->a, 3);
    x64_sse_rr(&c->a, spfx, 1, 0x2C, dst_g, src_x);
    size_t jmp_lo = x64_jmp8(&c->a);

    x64_patch_rel8(&c->a, jae63_at);
    emit_fptoui_u64_high(c, dst_g, src_x, spfx);
    size_t jmp_hi = x64_jmp8(&c->a);

    x64_patch_rel8(&c->a, jp_at);
    x64_patch_rel8(&c->a, jb_at);
    x64_patch_rel8(&c->a, jae64_at);
    x64_mov_ri(&c->a, 0, dst_g, 0);

    x64_patch_rel8(&c->a, jmp_lo);
    x64_patch_rel8(&c->a, jmp_hi);
}

/* ---- BITCAST lowering ---------------------------------------------------- */

typedef struct {
    Eir2Type rty;
    Eir2Type aux;
    unsigned dst;
    int is_imm;
    unsigned s_slot;
    uint64_t ilo;
    Eir2JitV128 iv;
} BitcastOp;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_bitcast_vec_to_vec(X64Ctx* c, const BitcastOp* bc, int dx, unsigned rbits) {
    if (bc->is_imm) {
        if (eir2_type_is_vec(bc->rty)) {
            x64_jit_set_xmm_v128(c, dx, (Eir2JitV128) { bc->iv.lo, rbits == 128u ? bc->iv.hi : 0 });
        } else {
            x64_jit_set_xmm_const(c, dx, bc->iv.lo, rbits == 32u);
        }
        return;
    }
    x64_jit_load_vec_slot(c, dx, bc->s_slot);
    if (rbits == 64u) {
        x64_movq_clear_hi(&c->a, dx, dx);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_bitcast_int_to_vec(X64Ctx* c, const BitcastOp* bc, int dx, unsigned rbits) {
    if (bc->is_imm) {
        x64_jit_set_xmm_const(c, dx, bc->ilo, rbits == 32u);
        return;
    }
    int sp = x64_jit_int_operand(c, bc->s_slot, X64_S0G);
    if (rbits == 32u) {
        x64_movd_x_g(&c->a, dx, sp);
    } else {
        x64_movq_x_g(&c->a, dx, sp);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_bitcast_to_vec(X64Ctx* c, const BitcastOp* bc, int avec) {
    unsigned rbits = eir2_type_bits(bc->rty);
    int dx = x64_jit_vec_result_reg(c, bc->dst, X64_S0X);
    if (avec) {
        emit_bitcast_vec_to_vec(c, bc, dx, rbits);
    } else {
        emit_bitcast_int_to_vec(c, bc, dx, rbits);
    }
    x64_jit_vec_result_store(c, bc->dst, dx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_bitcast_vec_to_int(X64Ctx* c, const BitcastOp* bc, int r, unsigned rbits) {
    if (bc->is_imm) {
        x64_mov_ri(&c->a, 1, r, bc->iv.lo & eir2_jit_width_mask(rbits));
    } else {
        int sx = x64_jit_vec_operand(c, bc->s_slot, X64_S0X);
        if (rbits == 32u) {
            x64_movd_g_x(&c->a, r, sx);
        } else {
            x64_movq_g_x(&c->a, r, sx);
        }
    }
    if (rbits < 32u) {
        x64_jit_mask_reg(c, r, rbits);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_bitcast_to_int(X64Ctx* c, const BitcastOp* bc, int avec) {
    unsigned rbits = eir2_type_bits(bc->rty);
    int r = x64_jit_int_result_reg(c, bc->dst);
    if (avec) {
        emit_bitcast_vec_to_int(c, bc, r, rbits);
    } else if (bc->is_imm) {
        x64_mov_ri(&c->a, 1, r, bc->ilo & eir2_jit_width_mask(rbits));
    } else if (rbits == 32u) {
        x64_jit_load_int_slot32(c, r, bc->s_slot);
    } else {
        x64_jit_load_int_slot(c, r, bc->s_slot);
        x64_jit_mask_reg(c, r, rbits);
    }
    x64_jit_int_result_store(c, bc->dst, r);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int x64_jit_lower_bitcast(X64Ctx* c, X64LowerCur* lc, Eir2Type rty, Eir2Type aux, uint8_t immmask, unsigned dst) {
    BitcastOp bc = { 0 };
    bc.rty = rty;
    bc.aux = aux;
    bc.dst = dst;
    bc.is_imm = (immmask & 1u) != 0;
    bc.s_slot = bc.is_imm ? 0 : eir2_jit_cur_slot(&lc->cr);
    int avec = (eir2_type_class(aux) == EIR2_RC_VEC);
    if (bc.is_imm) {
        if (avec) {
            bc.iv = x64_jit_read_imm_vec_or_fp(c, &lc->ci, aux);
        } else {
            bc.ilo = (uint64_t)eir2_jit_cur_sleb(&lc->ci) & eir2_jit_width_mask(eir2_type_bits(aux));
        }
    }
    if (x64_cur_overrun(lc)) {
        return x64_jit_fail(c, "EIR v2 bitcast ran past stream end");
    }
    if (!lc->emit) {
        return 0;
    }
    if (!bc.is_imm && !avec) {
        x64_jit_cmp_read_int(c, bc.s_slot);
    }
    int rvec = (eir2_type_class(rty) == EIR2_RC_VEC);
    if (rvec) {
        emit_bitcast_to_vec(c, &bc, avec);
    } else {
        emit_bitcast_to_int(c, &bc, avec);
    }
    x64_jit_cmp_def(c, rvec, dst);
    return 0;
}

/* ---- Scalar int/fp casts ------------------------------------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int scalar_fp_operand(X64Ctx* c, const X64ScalarSrc* s, int is32) {
    if (s->is_imm) {
        x64_jit_set_xmm_const(c, X64_S0X, s->fbits, is32);
        return X64_S0X;
    }
    return x64_jit_vec_operand(c, s->slot, X64_S0X);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_scalar_sext(X64Ctx* c, int r, unsigned abits, unsigned wbits, const X64ScalarSrc* s) {
    if (s->is_imm) {
        x64_mov_ri(&c->a, 1, r, s->ival);
        x64_jit_sext_reg(c, r, abits);
    } else if (abits == 32u) {
        x64_movsxd(&c->a, r, x64_jit_int_operand(c, s->slot, r));
    } else {
        x64_jit_load_int_slot(c, r, s->slot);
        x64_jit_sext_reg(c, r, abits);
    }
    x64_jit_mask_reg(c, r, wbits);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_scalar_zext(X64Ctx* c, int r, unsigned abits, const X64ScalarSrc* s) {
    if (s->is_imm) {
        x64_mov_ri(&c->a, 1, r, s->ival & eir2_jit_width_mask(abits));
        return;
    }
    x64_jit_load_int_slot(c, r, s->slot);
    int already = c->lastzext_prev.valid && c->lastzext_prev.slot == s->slot;
    if (!already || c->lastzext_prev.bits > abits) {
        x64_jit_zext_reg(c, r, abits);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_scalar_trunc_ptr(X64Ctx* c, int r, unsigned mask_bits, const X64ScalarSrc* s) {
    if (s->is_imm) {
        x64_mov_ri(&c->a, 1, r, s->ival & eir2_jit_width_mask(mask_bits));
    } else if (mask_bits == 32u) {
        x64_jit_load_int_slot32(c, r, s->slot);
    } else {
        x64_jit_load_int_slot(c, r, s->slot);
        x64_jit_mask_reg(c, r, mask_bits);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_scalar_int_cast(X64Ctx* c, Eir2Op op, Eir2Type rty, Eir2Type aux, unsigned dst,
                                 const X64ScalarSrc* src) {
    unsigned wbits = eir2_type_bits(rty);
    unsigned abits = eir2_type_bits(aux);
    int r = x64_jit_int_result_reg(c, dst);
    if (op == EIR2_OP_SEXT) {
        emit_scalar_sext(c, r, abits, wbits, &src[0]);
    } else if (op == EIR2_OP_ZEXT) {
        emit_scalar_zext(c, r, abits, &src[0]);
    } else {
        unsigned mask_bits = (op == EIR2_OP_TRUNC) ? wbits : (abits < wbits ? abits : wbits);
        emit_scalar_trunc_ptr(c, r, mask_bits, &src[0]);
    }
    x64_jit_int_result_store(c, dst, r);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_scalar_uitofp(X64Ctx* c, unsigned abits, int is32, int dx, const X64ScalarSrc* s) {
    if (s->is_imm) {
        x64_mov_ri(&c->a, 1, X64_S0G, s->ival & eir2_jit_width_mask(abits));
    } else {
        x64_jit_load_int_slot(c, X64_S0G, s->slot);
        x64_jit_zext_reg(c, X64_S0G, abits);
    }
    if (abits == 64u) {
        x64_jit_emit_uitofp_u64(c, dx, X64_S0G, is32);
    } else {
        x64_pxor_rr(&c->a, dx, dx);
        x64_sse_rr(&c->a, is32 ? 0xF3 : 0xF2, 1, 0x2A, dx, X64_S0G);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int load_sitofp_src(X64Ctx* c, unsigned abits, const X64ScalarSrc* s) {
    if (s->is_imm) {
        if (abits == 32u) {
            x64_mov_ri(&c->a, 0, X64_S0G, (uint32_t)s->ival);
            return X64_S0G;
        }
        x64_mov_ri(&c->a, 1, X64_S0G, s->ival);
        x64_jit_sext_reg(c, X64_S0G, abits);
        return X64_S0G;
    }
    if (abits == 32u || abits == 64u) {
        return x64_jit_int_operand(c, s->slot, X64_S0G);
    }
    x64_jit_load_int_slot(c, X64_S0G, s->slot);
    x64_jit_sext_reg(c, X64_S0G, abits);
    return X64_S0G;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_scalar_sitofp(X64Ctx* c, unsigned abits, int is32, int dx, const X64ScalarSrc* s) {
    int sx = load_sitofp_src(c, abits, s);
    int w = (abits == 32u) ? 0 : 1;
    uint8_t pfx = is32 ? 0xF3 : 0xF2;
    if (x64_jit_host_has_avx()) {
        x64_vex_rr(&c->a, (X64VexOp) { 0x66, 1, 0, 0x57 }, dx, dx, dx);
        x64_vex_rr(&c->a, (X64VexOp) { pfx, 1, (uint8_t)w, 0x2A }, dx, dx, sx);
    } else {
        x64_pxor_rr(&c->a, dx, dx);
        x64_sse_rr(&c->a, pfx, w, 0x2A, dx, sx);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_scalar_itofp(X64Ctx* c, Eir2Op op, Eir2Type rty, Eir2Type aux, unsigned dst, const X64ScalarSrc* src) {
    unsigned abits = eir2_type_bits(aux);
    int is32 = (rty == EIR2_T_F32);
    int dx = x64_jit_vec_result_reg(c, dst, X64_S0X);
    if (op == EIR2_OP_UITOFP) {
        emit_scalar_uitofp(c, abits, is32, dx, &src[0]);
    } else {
        emit_scalar_sitofp(c, abits, is32, dx, &src[0]);
    }
    x64_jit_vec_result_store(c, dst, dx);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_scalar_fptoi(X64Ctx* c, Eir2Op op, int is32, unsigned wbits, uint8_t val_flags, int r, int sx) {
    if (op == EIR2_OP_FPTOUI) {
        if ((val_flags & EIR2_VAL_FLAG_IN_RANGE) && wbits <= 32u) {
            x64_sse_rr(&c->a, is32 ? 0xF3 : 0xF2, 1, 0x2C, r, sx);
            x64_jit_mask_reg(c, r, wbits);
            return;
        }
        x64_jit_emit_fptoui_scalar(c, r, sx, is32, wbits);
        return;
    }
    int cvt_w = (wbits <= 32u) ? 0 : 1;
    x64_sse_rr(&c->a, is32 ? 0xF3 : 0xF2, cvt_w, 0x2C, r, sx);
    if (!(cvt_w == 0 && wbits == 32u)) {
        x64_jit_mask_reg(c, r, wbits);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_scalar_fp_ext_trunc(X64Ctx* c, int is_ext, unsigned dst, const X64ScalarSrc* src) {
    int dx = x64_jit_vec_result_reg(c, dst, X64_S0X);
    int sx = scalar_fp_operand(c, &src[0], is_ext);
    uint8_t pfx = is_ext ? 0xF3 : 0xF2;
    if (x64_jit_host_has_avx()) {
        X64VexOp vop = { pfx, 1, 0, 0x5A };
        x64_vex_rr(&c->a, vop, dx, sx, sx);
    } else {
        if (dx != sx) {
            x64_pxor_rr(&c->a, dx, dx);
        }
        x64_sse_rr(&c->a, pfx, 0, 0x5A, dx, sx);
    }
    x64_jit_vec_result_store(c, dst, dx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_scalar_fp_cast(X64Ctx* c, Eir2Op op, Eir2Type rty, Eir2Type aux, unsigned dst, uint8_t val_flags,
                                const X64ScalarSrc* src) {
    if (op == EIR2_OP_FPEXT || op == EIR2_OP_FPTRUNC) {
        emit_scalar_fp_ext_trunc(c, op == EIR2_OP_FPEXT, dst, src);
        return 0;
    }
    if (op == EIR2_OP_SITOFP || op == EIR2_OP_UITOFP) {
        return lower_scalar_itofp(c, op, rty, aux, dst, src);
    }
    int is32 = (aux == EIR2_T_F32);
    int sx = scalar_fp_operand(c, &src[0], is32);
    int r = x64_jit_int_result_reg(c, dst);
    emit_scalar_fptoi(c, op, is32, eir2_type_bits(rty), val_flags, r, sx);
    x64_jit_int_result_store(c, dst, r);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int x64_jit_lower_scalar_misc(X64Ctx* c, Eir2Op op, Eir2Type rty, Eir2Type aux, unsigned dst, uint8_t val_flags,
                              const X64ScalarSrc* src) {
    static const uint8_t k_kind[EIR2_OP_COUNT] = {
        [EIR2_OP_SEXT] = 1,     [EIR2_OP_ZEXT] = 1,   [EIR2_OP_TRUNC] = 1,   [EIR2_OP_PTRTOINT] = 1,
        [EIR2_OP_INTTOPTR] = 1, [EIR2_OP_FPEXT] = 2,  [EIR2_OP_FPTRUNC] = 2, [EIR2_OP_SITOFP] = 2,
        [EIR2_OP_UITOFP] = 2,   [EIR2_OP_FPTOSI] = 2, [EIR2_OP_FPTOUI] = 2,
    };
    uint8_t kind = ((unsigned)op < EIR2_OP_COUNT) ? k_kind[op] : 0;
    if (kind == 1) {
        return lower_scalar_int_cast(c, op, rty, aux, dst, src);
    }
    if (kind == 2) {
        return lower_scalar_fp_cast(c, op, rty, aux, dst, val_flags, src);
    }
    return x64_jit_fail(c, "unhandled EIR v2 scalar op in x64 backend");
}
