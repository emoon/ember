// ember_eir2_jit_x64_mem_ctrl.c — flat-memory LOAD/STORE/MEMSET/ALLOCA,
// SWITCH, simple branches/moves, and top-level instruction dispatch for the
// EIR v2 x86-64 JIT backend.
// /

#include "ember_eir2_jit_x64_internal.h"

#include <stdlib.h>

/* ---- Trap emission ------------------------------------------------------- */

void x64_jit_emit_trap(X64Ctx* c, uint32_t kind) {
    /* Align rsp to 16 bytes before SysV C call; trap unwinds via longjmp and never returns. */
    x64_e8(&c->a, 0x48);
    x64_e8(&c->a, 0x83);
    x64_e8(&c->a, 0xE4);
    x64_e8(&c->a, 0xF0); /* and rsp, -16 */
    x64_mov_ri(&c->a, 0, 7, kind);
    x64_jit_emit_call_abs(c, (void*)eir2_jit_rt_trap);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_emit_trap_unless(X64Ctx* c, uint8_t cc, uint32_t kind) {
    size_t skip = x64_jcc8(&c->a, cc);
    x64_jit_emit_trap(c, kind);
    x64_patch_rel8(&c->a, skip);
}

/* ---- Flat memory addressing (ADR 0006 §3 / ADR 0008 row 14) -------------- */

typedef struct {
    int has_base;
    int has_index;
    uint8_t scale;
    unsigned base_slot;
    unsigned idx_slot;
    int64_t disp;
    int idx;
    int32_t adisp;
} FlatAddr;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

/* Always materialize narrowed 32-bit guest address into X64_S0G (for MEMSET). */
static void emit_flat_addr_folded(X64Ctx* c, int has_base, unsigned base_slot, int64_t disp) {
    if (!has_base) {
        x64_mov_ri(&c->a, 0, X64_S0G, (uint32_t)(uint64_t)disp);
        return;
    }
    int bp = x64_int_slot_phys(c, base_slot);
    if (bp < 0) {
        x64_jit_load_int_slot32(c, X64_S1G, base_slot);
        bp = X64_S1G;
    }
    x64_lea32_bd(&c->a, X64_S0G, bp, (int32_t)(uint32_t)(uint64_t)disp);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int slot_is_narrow32(const X64Ctx* c, unsigned slot) {
    return slot < 64u && (((c->cur_narrow32 >> slot) & 1u) != 0);
}

static int can_direct_narrow_addr(const X64Ctx* c, int phys_reg, unsigned slot, uint32_t d32) {
    if (phys_reg < 0 || !slot_is_narrow32(c, slot)) {
        return 0;
    }
    return d32 == 0u;
}

static void emit_flat_addr_with_base(X64Ctx* c, FlatAddr* fa) {
    int bp = x64_int_slot_phys(c, fa->base_slot);
    uint32_t d32 = (uint32_t)(uint64_t)fa->disp;
    if (can_direct_narrow_addr(c, bp, fa->base_slot, d32)) {
        fa->idx = bp;
        fa->adisp = 0;
        return;
    }
    if (bp < 0) {
        x64_jit_load_int_slot32(c, X64_S0G, fa->base_slot);
        bp = X64_S0G;
    }
    if (d32 == 0u) {
        if (bp != X64_S0G) {
            x64_mov_rr(&c->a, 0, X64_S0G, bp); /* 32-bit mov zero-extends */
        }
        return;
    }
    /* Always wrap (base + disp) mod 2^32 for cross-ISA parity with AArch64 and
     * the C interpreter (32-bit lea truncates mod 2^32 and zero-extends). */
    x64_lea32_bd(&c->a, X64_S0G, bp, (int32_t)d32);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

/* Narrow 32-bit guest base before folding with r15; populate fa->idx & fa->adisp. */
static int load_int32_reg(X64Ctx* c, unsigned slot, int scratch) {
    int reg = x64_int_slot_phys(c, slot);
    if (reg >= 0) {
        return reg;
    }
    x64_jit_load_int_slot32(c, scratch, slot);
    return scratch;
}

static void emit_flat_addr_with_index(X64Ctx* c, FlatAddr* fa) {
    int32_t d32 = (int32_t)(uint32_t)(uint64_t)fa->disp;
    if (!fa->has_base && fa->scale == 0u) {
        int ip_phys = x64_int_slot_phys(c, fa->idx_slot);
        if (can_direct_narrow_addr(c, ip_phys, fa->idx_slot, (uint32_t)d32)) {
            fa->idx = ip_phys;
            fa->adisp = 0;
            return;
        }
    }
    int ip = load_int32_reg(c, fa->idx_slot, X64_S1G);
    if (fa->has_base) {
        int bp = load_int32_reg(c, fa->base_slot, X64_S0G);
        x64_lea32_bisd(&c->a, X64_S0G, bp, ip, fa->scale, d32);
    } else {
        x64_lea32_isd(&c->a, X64_S0G, ip, fa->scale, d32);
    }
}

static void emit_flat_addr_indexed(X64Ctx* c, FlatAddr* fa) {
    fa->idx = X64_S0G;
    fa->adisp = 0;
    if (fa->has_index) {
        emit_flat_addr_with_index(c, fa);
        return;
    }
    if (fa->has_base) {
        emit_flat_addr_with_base(c, fa);
        return;
    }
    if ((uint32_t)(uint64_t)fa->disp < 0x80000000u) {
        fa->idx = -1;
        fa->adisp = (int32_t)(uint32_t)(uint64_t)fa->disp;
    } else {
        x64_mov_ri(&c->a, 0, X64_S0G, (uint32_t)(uint64_t)fa->disp);
    }
}

/* ---- LOAD / STORE / MEMSET / ALLOCA -------------------------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_r15_modrm(X64Ctx* c, int reg, const FlatAddr* fa) {
    if (fa->idx >= 0) {
        x64_modrm_r15_bd(&c->a, reg, fa->idx, fa->adisp);
    } else {
        x64_modrm_r15_disp(&c->a, reg, fa->adisp);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_load_int_insn(X64Ctx* c, int w, int into, unsigned nb, const FlatAddr* fa) {
    uint8_t opc = (nb == 1u) ? 0xB6 : (nb == 2u) ? 0xB7 : 0x8B;
    if (fa->idx >= 0) {
        x64_mem_r15_idx(&c->a, w, into, fa->idx);
    } else {
        x64_mem_r15_disp(&c->a, w, into);
    }
    if (nb <= 2u) {
        x64_e8(&c->a, 0x0F);
    }
    x64_e8(&c->a, opc);
    emit_r15_modrm(c, into, fa);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_load_int(X64Ctx* c, Eir2Type rty, unsigned dst, const FlatAddr* fa) {
    unsigned nb = eir2_type_bits(rty) / 8u;
    if (nb == 0) {
        nb = 1u;
    }
    int dp = x64_int_slot_phys(c, dst);
    int into = (dp >= 0) ? dp : X64_S1G;
    emit_load_int_insn(c, (nb == 4u) ? 0 : 1, into, nb, fa);
    if (rty == EIR2_T_I1) {
        x64_alu_ri(&c->a, 0, 4, into, 1);
    }
    if (dp < 0) {
        x64_jit_store_int_slot(c, dst, X64_S1G);
    }
    if (nb <= 2u) {
        c->lastzext.valid = 1;
        c->lastzext.slot = dst;
        c->lastzext.bits = (rty == EIR2_T_I1) ? 1u : (nb * 8u);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_load_vec(X64Ctx* c, Eir2Type rty, unsigned dst, const FlatAddr* fa) {
    int dx = x64_jit_vec_result_reg(c, dst, X64_S0X);
    uint8_t pfx = x64_sse_mem_pfx(rty);
    if (fa->idx >= 0) {
        x64_sse_mem(&c->a, pfx, 0, 0x10, dx, fa->idx, fa->adisp);
    } else {
        x64_sse_mem_disp(&c->a, pfx, 0x10, dx, fa->adisp);
    }
    x64_jit_vec_result_store(c, dst, dx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void mark_flat_addr_reads(X64Ctx* c, const FlatAddr* fa) {
    if (fa->has_base) {
        x64_jit_cmp_read_int(c, fa->base_slot);
    }
    if (fa->has_index) {
        x64_jit_cmp_read_int(c, fa->idx_slot);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int try_consume_adjacent_fpext(X64LowerCur* lc, unsigned dst) {
    Eir2JitCur co = lc->co;
    Eir2JitCur cr = lc->cr;
    if (eir2_jit_cur_u8(&co) != EIR2_OP_FPEXT) {
        return 0;
    }
    uint8_t tb = eir2_jit_cur_u8(&co);
    uint8_t nsrcf = eir2_jit_cur_u8(&co);
    if (tb != (uint8_t)(EIR2_T_F64 | (EIR2_T_F32 << 4)) || nsrcf != 1u) {
        return 0;
    }
    unsigned fdst = eir2_jit_cur_slot(&cr);
    unsigned fsrc = eir2_jit_cur_slot(&cr);
    if (co.overrun || cr.overrun) {
        return 0;
    }
    if (fdst != dst || fsrc != dst) {
        return 0;
    }
    lc->co = co;
    lc->cr = cr;
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_load_f32_fpext(X64Ctx* c, unsigned dst, const FlatAddr* fa) {
    int dx = x64_jit_vec_result_reg(c, dst, X64_S0X);
    if (x64_jit_host_has_avx()) {
        /* Zero dx first (rename-eliminated idiom) so dx[127:64] is deterministically 0
         * with no false dependency and no leak of host register bits (ADR 0006). */
        x64_vex_rr(&c->a, (X64VexOp) { 0x00, 1, 0, 0x57 }, dx, dx, dx);
        x64_vex_mem_r15(&c->a, (X64VexOp) { 0xF3, 1, 0, 0x5A }, dx, dx, fa->idx, fa->adisp);
    } else {
        x64_pxor_rr(&c->a, dx, dx);
        if (fa->idx >= 0) {
            x64_sse_mem(&c->a, 0xF3, 0, 0x5A, dx, fa->idx, fa->adisp);
        } else {
            x64_sse_mem_disp(&c->a, 0xF3, 0x5A, dx, fa->adisp);
        }
    }
    x64_jit_vec_result_store(c, dst, dx);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_load_vec_or_fpext(X64Ctx* c, X64LowerCur* lc, Eir2Type rty, unsigned dst, const FlatAddr* fa) {
    if (rty == EIR2_T_F32 && try_consume_adjacent_fpext(lc, dst)) {
        emit_load_f32_fpext(c, dst, fa);
    } else {
        emit_load_vec(c, rty, dst, fa);
    }
    x64_jit_cmp_def_vec(c, dst);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_load(X64Ctx* c, X64LowerCur* lc) {
    Eir2Type rty = (Eir2Type)(eir2_jit_cur_u8(&lc->co) & 0x0fu);
    uint8_t flags = eir2_jit_cur_u8(&lc->co);
    int has_base = (flags & EIR2_MEM_HAS_BASE) != 0;
    int has_index = (flags & EIR2_MEM_HAS_INDEX) != 0;
    uint8_t scale = (uint8_t)((flags & EIR2_MEM_SCALE_MASK) >> EIR2_MEM_SCALE_SHIFT);
    unsigned dst = eir2_jit_cur_slot(&lc->cr);
    unsigned base_slot = has_base ? eir2_jit_cur_slot(&lc->cr) : 0;
    unsigned idx_slot = has_index ? eir2_jit_cur_slot(&lc->cr) : 0;
    int64_t disp = eir2_jit_cur_sleb(&lc->ci);
    if (x64_cur_overrun(lc)) {
        return x64_jit_fail(c, "EIR v2 load ran past stream end");
    }
    if (!lc->emit) {
        return 0;
    }

    FlatAddr fa = { has_base, has_index, scale, base_slot, idx_slot, disp, 0, 0 };
    mark_flat_addr_reads(c, &fa);
    emit_flat_addr_indexed(c, &fa);
    if (eir2_type_class(rty) == EIR2_RC_VEC) {
        emit_load_vec_or_fpext(c, lc, rty, dst, &fa);
    } else {
        emit_load_int(c, rty, dst, &fa);
        x64_jit_cmp_def_int(c, dst);
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int load_store_int_val(X64Ctx* c, Eir2Type vty, int val_imm, unsigned val_slot, uint64_t iimm) {
    if (val_imm) {
        x64_mov_ri(&c->a, 1, X64_S1G, iimm & eir2_jit_width_mask(eir2_type_bits(vty)));
        return X64_S1G;
    }
    if (vty == EIR2_T_I1) {
        x64_jit_load_int_slot(c, X64_S1G, val_slot);
        x64_alu_ri(&c->a, 0, 4, X64_S1G, 1);
        return X64_S1G;
    }
    return x64_jit_int_operand(c, val_slot, X64_S1G);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_store_int(X64Ctx* c, Eir2Type vty, int val_imm, unsigned val_slot, uint64_t iimm, const FlatAddr* fa) {
    unsigned nb = eir2_type_bits(vty) / 8u;
    if (nb == 0) {
        nb = 1u;
    }
    int vphys = load_store_int_val(c, vty, val_imm, val_slot, iimm);
    if (nb == 2u) {
        x64_e8(&c->a, 0x66);
    }
    int w = (nb == 8u) ? 1 : 0;
    uint8_t opc = (nb == 1u) ? 0x88 : 0x89;
    x64_rex(&c->a, w, vphys, fa->idx >= 0 ? fa->idx : 0, 15, nb == 1u);
    x64_e8(&c->a, opc);
    emit_r15_modrm(c, vphys, fa);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_store_vec(X64Ctx* c, Eir2Type vty, int val_imm, unsigned val_slot, Eir2JitV128 vimm,
                           const FlatAddr* fa) {
    int vx;
    if (!val_imm) {
        vx = x64_jit_vec_operand(c, val_slot, X64_S1X);
    } else if (eir2_type_is_vec(vty)) {
        x64_jit_set_xmm_v128(c, X64_S1X, vimm);
        vx = X64_S1X;
    } else {
        x64_jit_set_xmm_const(c, X64_S1X, vimm.lo, vty == EIR2_T_F32);
        vx = X64_S1X;
    }
    uint8_t pfx = x64_sse_mem_pfx(vty);
    if (fa->idx >= 0) {
        x64_sse_mem(&c->a, pfx, 0, 0x11, vx, fa->idx, fa->adisp);
    } else {
        x64_sse_mem_disp(&c->a, pfx, 0x11, vx, fa->adisp);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_store_imm(X64Ctx* c, X64LowerCur* lc, Eir2Type vty, int rvec, uint64_t* iimm, Eir2JitV128* vimm) {
    if (rvec) {
        *vimm = x64_jit_read_imm_vec_or_fp(c, &lc->ci, vty);
    } else {
        *iimm = (uint64_t)eir2_jit_cur_sleb(&lc->ci);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_store(X64Ctx* c, X64LowerCur* lc) {
    Eir2Type vty = (Eir2Type)(eir2_jit_cur_u8(&lc->co) & 0x0fu);
    uint8_t flags = eir2_jit_cur_u8(&lc->co);
    int has_base = (flags & EIR2_MEM_HAS_BASE) != 0;
    int has_index = (flags & EIR2_MEM_HAS_INDEX) != 0;
    uint8_t scale = (uint8_t)((flags & EIR2_MEM_SCALE_MASK) >> EIR2_MEM_SCALE_SHIFT);
    int val_imm = (flags & EIR2_STORE_VAL_IMM) != 0;
    unsigned val_slot = val_imm ? 0 : eir2_jit_cur_slot(&lc->cr);
    unsigned base_slot = has_base ? eir2_jit_cur_slot(&lc->cr) : 0;
    unsigned idx_slot = has_index ? eir2_jit_cur_slot(&lc->cr) : 0;
    int64_t disp = eir2_jit_cur_sleb(&lc->ci);
    uint64_t iimm = 0;
    Eir2JitV128 vimm = { 0, 0 };
    int rvec = (eir2_type_class(vty) == EIR2_RC_VEC);
    if (val_imm) {
        decode_store_imm(c, lc, vty, rvec, &iimm, &vimm);
    }
    if (x64_cur_overrun(lc)) {
        return x64_jit_fail(c, "EIR v2 store ran past stream end");
    }
    if (!lc->emit) {
        return 0;
    }
    if (!val_imm && !rvec) {
        x64_jit_cmp_read_int(c, val_slot);
    }

    FlatAddr fa = { has_base, has_index, scale, base_slot, idx_slot, disp, 0, 0 };
    mark_flat_addr_reads(c, &fa);
    emit_flat_addr_indexed(c, &fa);
    if (rvec) {
        emit_store_vec(c, vty, val_imm, val_slot, vimm, &fa);
    } else {
        emit_store_int(c, vty, val_imm, val_slot, iimm, &fa);
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_memset_qwords(X64Ctx* c, uint8_t b, uint64_t len, uint64_t* io_off) {
    uint64_t pat8 = 0;
    for (int i = 0; i < 8; i++) {
        pat8 |= (uint64_t)b << (8 * i);
    }
    x64_mov_ri(&c->a, 1, X64_S1G, pat8);
    while (len - *io_off >= 8u) {
        x64_mem_r15_idx(&c->a, 1, X64_S1G, X64_S0G);
        x64_e8(&c->a, 0x89);
        x64_modrm_r15_bd(&c->a, X64_S1G, X64_S0G, (int32_t)*io_off);
        *io_off += 8u;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_memset_inline(X64Ctx* c, uint8_t b, uint64_t len) {
    uint64_t off = 0;
    if (len >= 8u) {
        emit_memset_qwords(c, b, len, &off);
    }
    if (off >= len) {
        return;
    }
    x64_mov_ri(&c->a, 0, X64_S1G, b);
    while (off < len) {
        x64_mem_r15_idx(&c->a, 0, X64_S1G, X64_S0G);
        x64_e8(&c->a, 0x88);
        x64_modrm_r15_bd(&c->a, X64_S1G, X64_S0G, (int32_t)off);
        off += 1u;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_memset_rep(X64Ctx* c, uint8_t b, uint64_t len) {
    x64_gpr_rsp(&c->a, 1, 0x89, 7, c->vtmp_off);
    x64_gpr_rsp(&c->a, 1, 0x89, 0, c->vtmp_off + 8);
    x64_mov_rr(&c->a, 1, 7, X64_HB);
    x64_alu_rr(&c->a, 1, 0x01, 7, X64_S0G);
    x64_mov_ri(&c->a, 0, 0, b);
    x64_mov_ri(&c->a, 1, X64_S1G, len);
    x64_e8(&c->a, 0xF3);
    x64_e8(&c->a, 0xAA); /* rep stosb */
    x64_gpr_rsp(&c->a, 1, 0x8B, 7, c->vtmp_off);
    x64_gpr_rsp(&c->a, 1, 0x8B, 0, c->vtmp_off + 8);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_memset_dispatch(X64Ctx* c, uint8_t b, uint64_t len) {
    if (len <= 32u) {
        emit_memset_inline(c, b, len);
    } else {
        emit_memset_rep(c, b, len);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_memset(X64Ctx* c, X64LowerCur* lc) {
    uint8_t flags = eir2_jit_cur_u8(&lc->co);
    int has_base = (flags & EIR2_MEM_HAS_BASE) != 0;
    unsigned base_slot = has_base ? eir2_jit_cur_slot(&lc->cr) : 0;
    int64_t disp = eir2_jit_cur_sleb(&lc->ci);
    int64_t val = eir2_jit_cur_sleb(&lc->ci);
    uint64_t len = eir2_jit_cur_uleb(&lc->ci);
    if (x64_cur_overrun(lc)) {
        return x64_jit_fail(c, "EIR v2 memset ran past stream end");
    }
    if (len > EIR2_MAX_MEMSET_LEN) {
        return x64_jit_fail(c, "EIR v2 memset length exceeds top-guard bound");
    }
    if (!lc->emit) {
        if (len > 32u) {
            c->need_vtmp = 1;
        }
        return 0;
    }
    if (len == 0) {
        return 0;
    }
    emit_flat_addr_folded(c, has_base, base_slot, disp);
    emit_memset_dispatch(c, (uint8_t)(val & 0xff), len);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_alloca_body(X64Ctx* c, unsigned dst, uint64_t size, uint64_t align) {
    x64_gpr_rsp(&c->a, 1, 0x8B, X64_S1G, c->alloca_ptr_off);
    x64_gpr_base(&c->a, 1, 0x8B, X64_S0G, X64_S1G, 0);
    x64_alu_ri(&c->a, 1, 7, X64_S0G, (uint32_t)size);
    x64_jit_emit_trap_unless(c, 3, EIR2_TRAP_ALLOCA);
    x64_alu_ri(&c->a, 1, 5, X64_S0G, (uint32_t)size);
    if (align > 1u) {
        x64_alu_ri(&c->a, 1, 4, X64_S0G, (uint32_t)~(align - 1u));
    }
    x64_gpr_base(&c->a, 1, 0x3B, X64_S0G, X64_S1G, 8);
    x64_jit_emit_trap_unless(c, 3, EIR2_TRAP_ALLOCA);
    x64_gpr_base(&c->a, 1, 0x89, X64_S0G, X64_S1G, 0);
    x64_jit_store_int_slot(c, dst, X64_S0G);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_alloca_args(X64Ctx* c, uint64_t size, uint64_t* io_align) {
    if (size > EIR2_MAX_ALLOCA_SIZE) {
        return x64_jit_fail(c, "EIR v2 alloca size exceeds arena limit");
    }
    if (*io_align == 0) {
        *io_align = 1;
    }
    if (*io_align > EIR2_MAX_ALLOCA_ALIGN || (*io_align & (*io_align - 1u)) != 0) {
        return x64_jit_fail(c, "EIR v2 alloca alignment invalid");
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_alloca(X64Ctx* c, X64LowerCur* lc) {
    unsigned dst = eir2_jit_cur_slot(&lc->cr);
    uint64_t size = eir2_jit_cur_uleb(&lc->ci);
    uint64_t align = eir2_jit_cur_uleb(&lc->ci);
    if (x64_cur_overrun(lc)) {
        return x64_jit_fail(c, "EIR v2 alloca ran past stream end");
    }
    if (validate_alloca_args(c, size, &align) < 0) {
        return -1;
    }
    if (!lc->emit) {
        c->has_alloca = 1;
        c->has_any_call = 1;
        return 0;
    }
    emit_alloca_body(c, dst, size, align);
    return 0;
}

/* ---- SWITCH lowering ----------------------------------------------------- */

static void emit_switch_bsearch(X64Ctx* c, const Eir2JitSwitchCase* cases, uint32_t lo, uint32_t hi, uint32_t def) {
    uint32_t n = hi - lo;
    if (n <= 4u) {
        for (uint32_t k = lo; k < hi; k++) {
            x64_mov_ri(&c->a, 1, X64_S1G, cases[k].cval);
            x64_cmp_rr(&c->a, 1, X64_S0G, X64_S1G);
            x64_jit_emit_branch(c, 4, cases[k].tgt);
        }
        x64_jit_emit_branch(c, 0, def);
        return;
    }
    uint32_t mid = lo + n / 2u;
    x64_mov_ri(&c->a, 1, X64_S1G, cases[mid].cval);
    x64_cmp_rr(&c->a, 1, X64_S0G, X64_S1G);
    x64_jit_emit_branch(c, 4, cases[mid].tgt);
    x64_e8(&c->a, 0x0F);
    x64_e8(&c->a, 0x87); /* ja rel32 */
    size_t ja_at = c->a.len;
    x64_e32(&c->a, 0);
    size_t ja_end = c->a.len;
    emit_switch_bsearch(c, cases, lo, mid, def);
    if (!c->a.oom && ja_at + 4 <= c->a.len) {
        int32_t rel = (int32_t)(c->a.len - ja_end);
        memcpy(c->a.buf + ja_at, &rel, 4);
    }
    emit_switch_bsearch(c, cases, mid + 1u, hi, def);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_switch_case_cmp(X64Ctx* c, uint64_t cval, uint32_t tgt) {
    x64_mov_ri(&c->a, 1, X64_S1G, cval);
    x64_cmp_rr(&c->a, 1, X64_S0G, X64_S1G);
    x64_jit_emit_branch(c, 4, tgt);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_switch_sub_min(X64Ctx* c, uint64_t min_v) {
    if (min_v == 0) {
        return;
    }
    if (min_v <= 0x7fffffffu) {
        x64_alu_ri(&c->a, 1, 5, X64_S0G, (uint32_t)min_v);
    } else {
        x64_mov_ri(&c->a, 1, X64_S1G, min_v);
        x64_alu_rr(&c->a, 1, 0x29, X64_S0G, X64_S1G);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_switch_dense(X64Ctx* c, const Eir2JitSwitchCase* cases, uint64_t ncases, uint64_t min_v, uint32_t span,
                             uint32_t def) {
    uint32_t* targets = (uint32_t*)malloc(span * sizeof(uint32_t));
    if (!targets) {
        return x64_jit_fail(c, "out of memory (jump table targets)");
    }
    eir2_jit_switch_fill_targets(targets, span, def, cases, ncases, min_v);
    emit_switch_sub_min(c, min_v);
    x64_alu_ri(&c->a, 1, 7, X64_S0G, span - 1u);
    x64_jit_emit_branch(c, 7, def);
    size_t lea_at, lea_end;
    x64_jit_emit_rel32_table_load(c, &lea_at, &lea_end);
    x64_rex(&c->a, 0, 0, 0, X64_S0G, 0);
    x64_e8(&c->a, 0xFF);
    x64_modrm(&c->a, 3, 4, X64_S0G); /* jmp r11 */
    x64_jit_add_jtab(c, lea_at, lea_end, span, targets);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_switch_sorted_bsearch(X64Ctx* c, const Eir2JitSwitchCase* cases, uint32_t ncases, uint32_t def) {
    Eir2JitSwitchCase scases[EIR2_JIT_JTAB_MAX_CASES];
    uint32_t nuniq = eir2_jit_switch_sort_dedup(cases, ncases, scases);
    emit_switch_bsearch(c, scases, 0, nuniq, def);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_switch_linear_cases(X64Ctx* c, const Eir2JitSwitchCase* cases, uint64_t ncases, uint32_t def,
                                     uint32_t blk) {
    for (uint64_t k = 0; k < ncases; k++) {
        emit_switch_case_cmp(c, cases[k].cval, cases[k].tgt);
    }
    if (def != blk + 1u) {
        x64_jit_emit_branch(c, 0, def);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_switch_buffered(X64Ctx* c, X64LowerCur* lc, unsigned cond, unsigned obits, uint64_t ncases,
                                uint32_t def) {
    Eir2JitSwitchCase cases[EIR2_JIT_JTAB_MAX_CASES];
    eir2_jit_switch_decode_cases(&lc->ci, ncases, eir2_jit_width_mask(obits), cases);
    if (x64_cur_overrun(lc)) {
        return x64_jit_fail(c, "EIR v2 switch ran past stream end");
    }
    x64_jit_load_int_slot(c, X64_S0G, cond);
    x64_jit_zext_reg(c, X64_S0G, obits);

    uint64_t min_v = 0;
    uint32_t span = 0;
    if (eir2_jit_switch_dense_span(cases, ncases, &min_v, &span)) {
        return emit_switch_dense(c, cases, ncases, min_v, span, def);
    }
    if (ncases > 6u) {
        emit_switch_sorted_bsearch(c, cases, (uint32_t)ncases, def);
        return 0;
    }
    emit_switch_linear_cases(c, cases, ncases, def, lc->blk);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_switch(X64Ctx* c, X64LowerCur* lc) {
    Eir2Type oty = (Eir2Type)(eir2_jit_cur_u8(&lc->co) & 0x0fu);
    unsigned cond = eir2_jit_cur_slot(&lc->cr);
    uint64_t ncases = eir2_jit_cur_uleb(&lc->ci);
    uint32_t def = (uint32_t)eir2_jit_cur_uleb(&lc->ci);
    unsigned obits = eir2_type_bits(oty);

    lc->is_term = 1;
    if (lc->emit && ncases <= EIR2_JIT_JTAB_MAX_CASES) {
        return emit_switch_buffered(c, lc, cond, obits, ncases, def) < 0 ? -1 : 1;
    }
    if (lc->emit) {
        x64_jit_load_int_slot(c, X64_S0G, cond);
        x64_jit_zext_reg(c, X64_S0G, obits);
    }
    uint64_t mask = eir2_jit_width_mask(obits);
    for (uint64_t k = 0; k < ncases && !lc->ci.overrun; k++) {
        int64_t val = eir2_jit_cur_sleb(&lc->ci);
        uint32_t tgt = (uint32_t)eir2_jit_cur_uleb(&lc->ci);
        if (lc->emit) {
            x64_mov_ri(&c->a, 1, X64_S1G, (uint64_t)val & mask);
            x64_cmp_rr(&c->a, 1, X64_S0G, X64_S1G);
            x64_jit_emit_branch(c, 4, tgt);
        }
    }
    if (x64_cur_overrun(lc)) {
        return x64_jit_fail(c, "EIR v2 switch ran past stream end");
    }
    if (lc->emit && def != lc->blk + 1u) {
        x64_jit_emit_branch(c, 0, def);
    }
    return 1;
}

/* ---- Simple terminators, moves & top-level dispatcher -------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_br(X64Ctx* c, X64LowerCur* lc) {
    uint64_t t = eir2_jit_cur_uleb(&lc->ci);
    if (lc->co.overrun || lc->ci.overrun) {
        return x64_jit_fail(c, "EIR v2 br ran past stream end");
    }
    lc->is_term = 1;
    if (lc->emit && (uint32_t)t != lc->blk + 1u) {
        x64_jit_emit_branch(c, 0, (uint32_t)t);
    }
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_br_cond(X64Ctx* c, X64LowerCur* lc) {
    unsigned cond = eir2_jit_cur_slot(&lc->cr);
    uint64_t t = eir2_jit_cur_uleb(&lc->ci);
    uint64_t fl = eir2_jit_cur_uleb(&lc->ci);
    if (x64_cur_overrun(lc)) {
        return x64_jit_fail(c, "EIR v2 br_cond ran past stream end");
    }
    lc->is_term = 1;
    if (lc->emit) {
        int cc = x64_jit_emit_cond_cc(c, cond, X64_S0G);
        x64_jit_emit_branch_pair(c, cc, (uint32_t)t, (uint32_t)fl, lc->blk);
    }
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_mov(X64Ctx* c, X64LowerCur* lc) {
    Eir2Type ty = (Eir2Type)(eir2_jit_cur_u8(&lc->co) & 0x0fu);
    unsigned dst = eir2_jit_cur_slot(&lc->cr);
    unsigned src = eir2_jit_cur_slot(&lc->cr);
    if (lc->co.overrun || lc->cr.overrun) {
        return x64_jit_fail(c, "EIR v2 mov ran past stream end");
    }
    if (!lc->emit) {
        return 0;
    }
    int is_vec = (eir2_type_class(ty) == EIR2_RC_VEC);
    if (!is_vec) {
        x64_jit_cmp_read_int(c, src);
    }
    unsigned dloc = is_vec ? x64_vec_loc(c, dst) : x64_int_loc(c, dst);
    unsigned sloc = is_vec ? x64_vec_loc(c, src) : x64_int_loc(c, src);
    X64PcopyOp mv = { is_vec, ty, dloc, 0, sloc, 0, 0 };
    x64_jit_emit_single_move(c, &mv, X64_S0G, X64_S0X);
    x64_jit_cmp_def(c, is_vec, dst);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_mov_imm(X64Ctx* c, X64LowerCur* lc) {
    uint8_t tb = eir2_jit_cur_u8(&lc->co);
    Eir2Type ty = (Eir2Type)(tb & 0x0fu);
    Eir2Type aux = (Eir2Type)(tb >> 4);
    unsigned dst = eir2_jit_cur_slot(&lc->cr);
    uint64_t ilo = 0, ihi = 0;
    if (eir2_type_class(aux) == EIR2_RC_VEC) {
        Eir2JitV128 v = x64_jit_read_imm_vec_or_fp(c, &lc->ci, aux);
        ilo = v.lo;
        ihi = v.hi;
    } else {
        ilo = (uint64_t)eir2_jit_cur_sleb(&lc->ci);
    }
    if (x64_cur_overrun(lc)) {
        return x64_jit_fail(c, "EIR v2 mov_imm ran past stream end");
    }
    if (!lc->emit) {
        return 0;
    }
    int is_vec = (eir2_type_class(ty) == EIR2_RC_VEC);
    unsigned dloc = is_vec ? x64_vec_loc(c, dst) : x64_int_loc(c, dst);
    X64PcopyOp mv = { is_vec, ty, dloc, 1, 0, ilo, ihi };
    x64_jit_emit_single_move(c, &mv, X64_S0G, X64_S0X);
    x64_jit_cmp_def(c, is_vec, dst);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_nullary(X64Ctx* c, X64LowerCur* lc) {
    lc->is_term = 1;
    if (lc->emit) {
        x64_jit_cmp_discard(c);
        uint32_t kind = (lc->op == EIR2_OP_TRAP) ? EIR2_TRAP_TRAP : EIR2_TRAP_UNREACHABLE;
        x64_jit_emit_trap(c, kind);
    }
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

typedef int (*X64FmtHandler)(X64Ctx* c, X64LowerCur* lc);

static const X64FmtHandler s_fmt_handlers[EIR2_FMT_EXTRACTELT + 1] = {
    [EIR2_FMT_VAL] = x64_jit_lower_val,
    [EIR2_FMT_LOAD] = lower_load,
    [EIR2_FMT_STORE] = lower_store,
    [EIR2_FMT_MEMSET] = lower_memset,
    [EIR2_FMT_ALLOCA] = lower_alloca,
    [EIR2_FMT_CMP] = x64_jit_lower_cmp,
    [EIR2_FMT_BR] = lower_br,
    [EIR2_FMT_BR_COND] = lower_br_cond,
    [EIR2_FMT_BR_CMP] = x64_jit_lower_br_cmp,
    [EIR2_FMT_SWITCH] = lower_switch,
    [EIR2_FMT_RET] = x64_jit_lower_ret,
    [EIR2_FMT_NULLARY] = lower_nullary,
    [EIR2_FMT_MOV] = lower_mov,
    [EIR2_FMT_MOV_IMM] = lower_mov_imm,
    [EIR2_FMT_PCOPY] = x64_jit_lower_pcopy,
    [EIR2_FMT_CALL_MATH] = x64_jit_lower_call_math,
    [EIR2_FMT_CALL_RUNTIME] = x64_jit_lower_call_dispatch,
    [EIR2_FMT_CALL_INTERNAL] = x64_jit_lower_call_dispatch,
    [EIR2_FMT_TAIL_CALL] = x64_jit_lower_call_dispatch,
    [EIR2_FMT_CALL_INDIRECT] = x64_jit_lower_call_dispatch,
    [EIR2_FMT_TAIL_CALL_INDIRECT] = x64_jit_lower_call_dispatch,
    [EIR2_FMT_SHUFFLE] = x64_jit_lower_shuffle,
    [EIR2_FMT_INSERTELT] = x64_jit_lower_insertelt,
    [EIR2_FMT_EXTRACTELT] = x64_jit_lower_extractelt,
};

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int fmt_keeps_cmp(Eir2Fmt fmt) {
    static const uint8_t k_keep[EIR2_FMT_EXTRACTELT + 1] = {
        [EIR2_FMT_VAL] = 1,     [EIR2_FMT_LOAD] = 1, [EIR2_FMT_STORE] = 1,
        [EIR2_FMT_CMP] = 1,     [EIR2_FMT_MOV] = 1,  [EIR2_FMT_MOV_IMM] = 1,
        [EIR2_FMT_BR_COND] = 1, [EIR2_FMT_RET] = 1,  [EIR2_FMT_NULLARY] = 1,
    };
    return k_keep[fmt] != 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void peek_narrow32_runtime_rets(const X64Ctx* c, const X64LowerCur* lc, uint64_t* iset, uint64_t* iclr) {
    (void)c;
    Eir2JitCur cr = lc->cr;
    Eir2JitCur ci = lc->ci;
    const Eir2IntrinsicSig* isig = eir2_intrinsic_sig(eir2_jit_cur_uleb(&ci));
    if (ci.overrun || !isig) {
        return;
    }
    for (unsigned i = 0; i < isig->ret_count; i++) {
        eir2_jit_note_narrow32_def(isig->ret_types[i], eir2_jit_cur_slot(&cr), iset, iclr);
    }
}

static int peek_narrow32_call_sig(const X64Ctx* c, const X64LowerCur* lc, uint64_t* out_sig) {
    Eir2JitCur ci = lc->ci;
    uint64_t primary = eir2_jit_cur_uleb(&ci);
    if (lc->fmt == EIR2_FMT_CALL_INDIRECT) {
        *out_sig = eir2_jit_cur_uleb(&ci);
        return (!ci.overrun && *out_sig < c->m->sig_count) ? 0 : -1;
    }
    if (ci.overrun || primary >= c->m->func_count) {
        return -1;
    }
    Eir2FuncEntry cfe;
    x64_load_func(c->m, (uint32_t)primary, &cfe);
    *out_sig = cfe.sig_idx;
    return (*out_sig < c->m->sig_count) ? 0 : -1;
}

static void peek_narrow32_call_rets(const X64Ctx* c, const X64LowerCur* lc, uint64_t* iset, uint64_t* iclr) {
    uint64_t sig_idx = 0;
    if (peek_narrow32_call_sig(c, lc, &sig_idx) < 0) {
        return;
    }
    Eir2SigEntry se;
    x64_load_sig(c->m, (uint32_t)sig_idx, &se);
    if (se.ret_count > EIR2_MAX_RETURNS
        || (uint64_t)se.types_off + se.param_count + se.ret_count > c->m->sig_types_size) {
        return;
    }
    Eir2JitCur cr = lc->cr;
    const uint8_t* rtypes = c->m->sig_types + se.types_off + se.param_count;
    for (unsigned i = 0; i < se.ret_count; i++) {
        eir2_jit_note_narrow32_def((Eir2Type)rtypes[i], eir2_jit_cur_slot(&cr), iset, iclr);
    }
}

static void peek_narrow32_pcopy(const X64Ctx* c, const X64LowerCur* lc, uint64_t* iset, uint64_t* iclr) {
    (void)c;
    Eir2JitCur co = lc->co;
    Eir2JitCur cr = lc->cr;
    Eir2JitCur ci = lc->ci;
    uint64_t n = eir2_jit_cur_uleb(&ci);
    if (ci.overrun || n > EIR2_MAX_PCOPY_MOVES) {
        return;
    }
    for (uint64_t k = 0; k < n && !co.overrun && !cr.overrun; k++) {
        uint8_t desc = eir2_jit_cur_u8(&co);
        unsigned dst = eir2_jit_cur_slot(&cr);
        if (!(desc & EIR2_PCOPY_IS_IMM)) {
            (void)eir2_jit_cur_slot(&cr);
        }
        eir2_jit_note_narrow32_def((Eir2Type)(desc & 0x0fu), dst, iset, iclr);
    }
}

static void peek_narrow32_single(const X64Ctx* c, const X64LowerCur* lc, uint64_t* iset, uint64_t* iclr) {
    (void)c;
    Eir2JitCur co = lc->co;
    Eir2JitCur cr = lc->cr;
    Eir2Type ty = (Eir2Type)(eir2_jit_cur_u8(&co) & 0x0fu);
    unsigned dst = eir2_jit_cur_slot(&cr);
    if (!co.overrun && !cr.overrun) {
        eir2_jit_note_narrow32_def(ty, dst, iset, iclr);
    }
}

static void peek_narrow32_alloca(const X64Ctx* c, const X64LowerCur* lc, uint64_t* iset, uint64_t* iclr) {
    (void)c;
    Eir2JitCur cr = lc->cr;
    unsigned dst = eir2_jit_cur_slot(&cr);
    if (!cr.overrun) {
        eir2_jit_note_narrow32_def(EIR2_T_I32, dst, iset, iclr);
    }
}

typedef void (*X64PeekN32Fn)(const X64Ctx* c, const X64LowerCur* lc, uint64_t* iset, uint64_t* iclr);

static void peek_narrow32_defs(const X64Ctx* c, const X64LowerCur* lc, uint64_t* iset, uint64_t* iclr) {
    static const X64PeekN32Fn s_peek_fns[EIR2_FMT_EXTRACTELT + 1] = {
        [EIR2_FMT_VAL] = peek_narrow32_single,
        [EIR2_FMT_LOAD] = peek_narrow32_single,
        [EIR2_FMT_CMP] = peek_narrow32_single,
        [EIR2_FMT_MOV] = peek_narrow32_single,
        [EIR2_FMT_MOV_IMM] = peek_narrow32_single,
        [EIR2_FMT_EXTRACTELT] = peek_narrow32_single,
        [EIR2_FMT_ALLOCA] = peek_narrow32_alloca,
        [EIR2_FMT_PCOPY] = peek_narrow32_pcopy,
        [EIR2_FMT_CALL_RUNTIME] = peek_narrow32_runtime_rets,
        [EIR2_FMT_CALL_INTERNAL] = peek_narrow32_call_rets,
        [EIR2_FMT_CALL_INDIRECT] = peek_narrow32_call_rets,
    };
    *iset = 0;
    *iclr = 0;
    X64PeekN32Fn fn = s_peek_fns[lc->fmt];
    if (fn) {
        fn(c, lc, iset, iclr);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int x64_jit_lower_one(X64Ctx* c, X64LowerCur* lc) {
    lc->is_term = 0;
    c->lastcmp_prev = c->lastcmp;
    c->lastcmp.valid = 0;
    c->lastzext_prev = c->lastzext;
    c->lastzext.valid = 0;

    uint8_t opb = eir2_jit_cur_u8(&lc->co);
    if (lc->co.overrun) {
        return x64_jit_fail(c, "EIR v2 ops stream overrun");
    }
    if (opb >= EIR2_OP_COUNT) {
        return x64_jit_fail(c, "unknown EIR v2 opcode");
    }
    Eir2Op op = (Eir2Op)opb;
    Eir2Fmt fmt = eir2_op_fmt(op);
    if ((unsigned)fmt > (unsigned)EIR2_FMT_EXTRACTELT || !s_fmt_handlers[fmt]) {
        return x64_jit_fail(c, "internal: unhandled EIR v2 format in x64 backend");
    }
    lc->op = op;
    lc->fmt = fmt;
    uint64_t n32_set = 0, n32_clr = 0;
    if (lc->emit) {
        peek_narrow32_defs(c, lc, &n32_set, &n32_clr);
        if (!fmt_keeps_cmp(fmt)) {
            x64_jit_cmp_flush(c);
        }
    }
    int rc = s_fmt_handlers[fmt](c, lc);
    if (lc->emit && rc >= 0) {
        c->cur_narrow32 = eir2_jit_narrow32_step(c->cur_narrow32, n32_set, n32_clr);
    }
    return rc;
}
