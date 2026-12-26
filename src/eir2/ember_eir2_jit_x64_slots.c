// ember_eir2_jit_x64_slots.c — slot load/store helpers, live-mask caller
// save/restore, and stack-free O(n) parallel-copy scheduler for the EIR v2
// x86-64 JIT backend.
// /

#include "ember_eir2_jit_x64_internal.h"

#include <stdlib.h>

/* ---- INT slot access & extension helpers --------------------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void xfer_int_loc(X64Ctx* c, unsigned loc, int reg, int is_store, int width32) {
    int p = x64_phys_int_reg(loc);
    if (p < 0) {
        uint8_t opc = is_store ? 0x89 : 0x8B;
        x64_gpr_rsp(&c->a, width32 ? 0 : 1, opc, reg, x64_phys_int_home_off(c, loc));
        return;
    }
    if (width32) {
        x64_mov_rr(&c->a, 0, reg, p);
    } else if (p != reg) {
        x64_mov_rr(&c->a, 1, is_store ? p : reg, is_store ? reg : p);
    }
}

static void xfer_int_slot(X64Ctx* c, unsigned slot, int reg, int is_store, int width32) {
    if (slot >= c->cur_fe.int_slots && slot >= X64_NINT_REG) {
        x64_jit_fail(c, "EIR v2 INT slot out of range");
        return;
    }
    xfer_int_loc(c, x64_int_loc(c, slot), reg, is_store, width32);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_load_int_slot(X64Ctx* c, int into, unsigned slot) {
    xfer_int_slot(c, slot, into, 0, 0);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_load_int_slot32(X64Ctx* c, int into, unsigned slot) {
    xfer_int_slot(c, slot, into, 0, 1);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_store_int_slot(X64Ctx* c, unsigned slot, int from) {
    xfer_int_slot(c, slot, from, 1, 0);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int x64_jit_int_operand(X64Ctx* c, unsigned slot, int scratch) {
    int p = x64_int_slot_phys(c, slot);
    if (p >= 0) {
        return p;
    }
    x64_jit_load_int_slot(c, scratch, slot);
    return scratch;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int x64_jit_int_result_reg(const X64Ctx* c, unsigned dst) {
    int p = x64_int_slot_phys(c, dst);
    return (p >= 0) ? p : X64_S0G;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_int_result_store(X64Ctx* c, unsigned dst, int r) {
    if (r == X64_S0G) {
        x64_jit_store_int_slot(c, dst, X64_S0G);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_zext_reg(X64Ctx* c, int r, unsigned bits) {
    if (bits >= 64u) {
        return;
    }
    if (bits == 32u) {
        x64_mov_rr(&c->a, 0, r, r);
    } else {
        x64_alu_ri(&c->a, 1, 4, r, (uint32_t)eir2_jit_width_mask(bits));
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_sext_reg(X64Ctx* c, int r, unsigned bits) {
    if (bits >= 64u) {
        return;
    }
    if (bits == 32u) {
        x64_movsxd(&c->a, r, r);
    } else {
        x64_shift_imm(&c->a, 1, 4, r, (uint8_t)(64u - bits));
        x64_shift_imm(&c->a, 1, 7, r, (uint8_t)(64u - bits));
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_mask_reg(X64Ctx* c, int r, unsigned bits) {
    x64_jit_zext_reg(c, r, bits);
}

/* ---- VEC / FP operand access --------------------------------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_set_xmm_const(X64Ctx* c, int x, uint64_t bits, int is32) {
    uint64_t lo = is32 ? (bits & 0xffffffffull) : bits;
    if (lo == 0) {
        x64_pxor_rr(&c->a, x, x);
        return;
    }
    Eir2JitV128 v = { lo, 0 };
    x64_jit_sse_pool(c, is32 ? 0xF3 : 0xF2, 0x10, x, v);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_set_xmm_v128(X64Ctx* c, int x, Eir2JitV128 v) {
    if (v.lo == 0 && v.hi == 0) {
        x64_pxor_rr(&c->a, x, x);
        return;
    }
    x64_jit_sse_pool(c, 0x00, 0x10, x, v);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void xfer_vec_loc(X64Ctx* c, unsigned loc, int reg, int is_store) {
    int p = x64_phys_vec_reg(loc);
    if (p < 0) {
        int32_t off = x64_phys_vec_home_off(c, loc);
        if (is_store) {
            x64_movups_store_rsp(&c->a, reg, off);
        } else {
            x64_movups_load_rsp(&c->a, reg, off);
        }
        return;
    }
    if (p != reg) {
        x64_movaps_rr(&c->a, is_store ? p : reg, is_store ? reg : p);
    }
}

static void xfer_vec_slot(X64Ctx* c, unsigned slot, int reg, int is_store) {
    if (slot >= c->cur_fe.vec_slots && slot >= X64_NVEC_REG) {
        x64_jit_fail(c, "EIR v2 VEC slot out of range");
        return;
    }
    xfer_vec_loc(c, x64_vec_loc(c, slot), reg, is_store);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_load_vec_slot(X64Ctx* c, int into, unsigned slot) {
    xfer_vec_slot(c, slot, into, 0);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_store_vec_slot(X64Ctx* c, unsigned slot, int from) {
    xfer_vec_slot(c, slot, from, 1);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int x64_jit_vec_operand(X64Ctx* c, unsigned slot, int scratch) {
    int p = x64_vec_slot_phys(c, slot);
    if (p >= 0) {
        return p;
    }
    x64_jit_load_vec_slot(c, scratch, slot);
    return scratch;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int x64_jit_vec_result_reg(const X64Ctx* c, unsigned dst, int fallback) {
    int p = x64_vec_slot_phys(c, dst);
    return (p >= 0) ? p : fallback;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_vec_result_store(X64Ctx* c, unsigned dst, int r) {
    int p = x64_vec_slot_phys(c, dst);
    if (p < 0) {
        x64_jit_store_vec_slot(c, dst, r);
    } else if (p != r) {
        x64_movaps_rr(&c->a, p, r);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

Eir2JitV128 x64_jit_read_imm_v128(X64Ctx* c, Eir2JitCur* ci, Eir2Type ty) {
    uint64_t idx = eir2_jit_cur_uleb(ci);
    Eir2JitV128 r = { 0, 0 };
    if (idx >= c->m->v128_count) {
        ci->overrun = 1;
        return r;
    }
    memcpy(&r.lo, c->m->v128_pool + idx * 16u, 8);
    if (ty != EIR2_T_V2F32) {
        memcpy(&r.hi, c->m->v128_pool + idx * 16u + 8u, 8);
    }
    return r;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

Eir2JitV128 x64_jit_read_imm_vec_or_fp(X64Ctx* c, Eir2JitCur* ci, Eir2Type ty) {
    Eir2JitV128 r = { 0, 0 };
    if (eir2_type_is_vec(ty)) {
        return x64_jit_read_imm_v128(c, ci, ty);
    }
    uint64_t idx = eir2_jit_cur_uleb(ci);
    if (ty == EIR2_T_F32) {
        if (idx >= c->m->f32_count) {
            ci->overrun = 1;
            return r;
        }
        uint32_t bits;
        memcpy(&bits, &c->m->f32_pool[idx], 4);
        r.lo = bits;
        return r;
    }
    if (idx >= c->m->f64_count) {
        ci->overrun = 1;
        return r;
    }
    memcpy(&r.lo, &c->m->f64_pool[idx], 8);
    return r;
}

/* ---- Live-mask-driven caller save/restore -------------------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void transfer_vec_live_mask(X64Ctx* c, uint16_t vm, int is_restore) {
    for (unsigned s = 0; s < X64_NVEC_REG; s++) {
        if (!((vm >> s) & 1u)) {
            continue;
        }
        if (is_restore) {
            x64_movups_load_rsp(&c->a, (int)s, c->csave_vec_off[s]);
        } else {
            x64_movups_store_rsp(&c->a, (int)s, c->csave_vec_off[s]);
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void transfer_live_mask(X64Ctx* c, uint16_t im, uint16_t vm, int is_restore) {
    uint8_t gpr_opc = is_restore ? 0x8B : 0x89;
    for (unsigned s = 0; s < X64_NINT_REG; s++) {
        if ((im >> s) & 1u) {
            x64_gpr_rsp(&c->a, 1, gpr_opc, x64_int_slot[s], c->csave_int_off[s]);
        }
    }
    transfer_vec_live_mask(c, vm, is_restore);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_save_live_mask(X64Ctx* c, uint64_t int_mask, uint64_t vec_mask, int c_abi) {
    uint16_t im = (uint16_t)(int_mask & 0xFFFu);
    if (c_abi) {
        im &= X64_SYSV_CALLER_INT_MASK;
    }
    transfer_live_mask(c, im, (uint16_t)(vec_mask & 0xFFFu), 0);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_restore_live_mask(X64Ctx* c, uint64_t int_mask, uint64_t vec_mask, uint16_t skip_int, uint16_t skip_vec,
                               int c_abi) {
    uint16_t im = (uint16_t)((int_mask & 0xFFFu) & (uint16_t)~skip_int);
    if (c_abi) {
        im &= X64_SYSV_CALLER_INT_MASK;
    }
    uint16_t vm = (uint16_t)((vec_mask & 0xFFFu) & (uint16_t)~skip_vec);
    transfer_live_mask(c, im, vm, 1);
}

/* ---- Stack-free O(n) parallel-copy engine (PCOPY + call/ret marshaling) -- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vec_imm_move(X64Ctx* c, const X64PcopyOp* mv, int dp, int tmp_x) {
    int tx = (dp >= 0) ? dp : tmp_x;
    if (eir2_type_is_vec(mv->ty)) {
        Eir2JitV128 v = { mv->imm_lo, (mv->ty == EIR2_T_V2F32) ? 0 : mv->imm_hi };
        x64_jit_set_xmm_v128(c, tx, v);
    } else {
        x64_jit_set_xmm_const(c, tx, mv->imm_lo, mv->ty == EIR2_T_F32);
    }
    if (dp < 0) {
        xfer_vec_loc(c, mv->dst, tx, 1);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vec_load_home(X64Ctx* c, int dst_x, unsigned src_loc, int is_half) {
    if (is_half) {
        x64_sse_rsp(&c->a, 0xF2, 0, 0x10, dst_x, x64_phys_vec_home_off(c, src_loc));
    } else {
        x64_movups_load_rsp(&c->a, dst_x, x64_phys_vec_home_off(c, src_loc));
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vec_self_move(X64Ctx* c, const X64PcopyOp* mv, int dp, int tmp_x) {
    if (mv->ty != EIR2_T_V2F32) {
        return;
    }
    int sx = (dp >= 0) ? dp : tmp_x;
    if (dp < 0) {
        xfer_vec_loc(c, mv->src, sx, 0);
    }
    x64_movq_clear_hi(&c->a, sx, sx);
    if (dp < 0) {
        xfer_vec_loc(c, mv->dst, sx, 1);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vec_store_from_reg(X64Ctx* c, unsigned dst_loc, int sp, int is_half, int tmp_x) {
    int sr = sp;
    if (is_half) {
        x64_movq_clear_hi(&c->a, tmp_x, sp);
        sr = tmp_x;
    }
    x64_movups_store_rsp(&c->a, sr, x64_phys_vec_home_off(c, dst_loc));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vec_move(X64Ctx* c, const X64PcopyOp* mv, int tmp_x) {
    int dp = x64_phys_vec_reg(mv->dst);
    int is_half = (mv->ty == EIR2_T_V2F32);
    if (mv->src_is_imm) {
        emit_vec_imm_move(c, mv, dp, tmp_x);
        return;
    }
    if (mv->src == mv->dst) {
        emit_vec_self_move(c, mv, dp, tmp_x);
        return;
    }
    int sp = x64_phys_vec_reg(mv->src);
    if (dp >= 0 && sp >= 0) {
        if (is_half) {
            x64_movq_clear_hi(&c->a, dp, sp);
        } else {
            x64_movaps_rr(&c->a, dp, sp);
        }
        return;
    }
    if (dp >= 0) {
        emit_vec_load_home(c, dp, mv->src, is_half);
        return;
    }
    if (sp >= 0) {
        emit_vec_store_from_reg(c, mv->dst, sp, is_half, tmp_x);
        return;
    }
    emit_vec_load_home(c, tmp_x, mv->src, is_half);
    emit_vec_store_from_reg(c, mv->dst, tmp_x, 0, tmp_x);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_int_self_move(X64Ctx* c, const X64PcopyOp* mv, int dp, int tr, unsigned bits) {
    if (bits >= 64u) {
        return;
    }
    if (dp < 0) {
        xfer_int_loc(c, mv->src, tr, 0, 0);
    }
    x64_jit_mask_reg(c, tr, bits);
    if (dp < 0) {
        xfer_int_loc(c, mv->dst, tr, 1, 0);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_int_copy_reg(X64Ctx* c, const X64PcopyOp* mv, int dp, int tr, unsigned bits) {
    if (bits == 32u) {
        xfer_int_loc(c, mv->src, tr, 0, 1);
    } else {
        xfer_int_loc(c, mv->src, tr, 0, 0);
        if (bits < 64u) {
            x64_jit_mask_reg(c, tr, bits);
        }
    }
    if (dp < 0) {
        xfer_int_loc(c, mv->dst, tr, 1, 0);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_int_move(X64Ctx* c, const X64PcopyOp* mv, int tmp_g) {
    unsigned bits = eir2_type_bits(mv->ty);
    int dp = x64_phys_int_reg(mv->dst);
    int tr = (dp >= 0) ? dp : tmp_g;
    if (mv->src_is_imm) {
        x64_mov_ri(&c->a, 1, tr, mv->imm_lo & eir2_jit_width_mask(bits));
        if (dp < 0) {
            xfer_int_loc(c, mv->dst, tr, 1, 0);
        }
        return;
    }
    if (mv->src == mv->dst) {
        emit_int_self_move(c, mv, dp, tr, bits);
        return;
    }
    emit_int_copy_reg(c, mv, dp, tr, bits);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_emit_single_move(X64Ctx* c, const X64PcopyOp* mv, int tmp_g, int tmp_x) {
    if (mv->is_vec) {
        emit_vec_move(c, mv, tmp_x);
    } else {
        emit_int_move(c, mv, tmp_g);
    }
}

static void x64_pcopy_emit_move_cb(void* ud, const Eir2JitPcopyOp* mv, int scratch_pair) {
    X64Ctx* c = (X64Ctx*)ud;
    if (scratch_pair == 0) {
        x64_jit_emit_single_move(c, mv, X64_S0G, X64_S0X);
    } else {
        x64_jit_emit_single_move(c, mv, X64_S1G, X64_S1X);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void x64_pcopy_save_head_cb(void* ud, int is_vec, unsigned loc) {
    X64Ctx* c = (X64Ctx*)ud;
    if (is_vec) {
        xfer_vec_loc(c, loc, X64_S0X, 0);
    } else {
        xfer_int_loc(c, loc, X64_S0G, 0, 0);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void x64_pcopy_store_head_cb(void* ud, const Eir2JitPcopyOp* mv) {
    X64Ctx* c = (X64Ctx*)ud;
    if (mv->is_vec) {
        if (mv->ty == EIR2_T_V2F32) {
            x64_movq_clear_hi(&c->a, X64_S0X, X64_S0X);
        }
        xfer_vec_loc(c, mv->dst, X64_S0X, 1);
        return;
    }
    unsigned bits = eir2_type_bits(mv->ty);
    if (bits < 64u) {
        x64_jit_mask_reg(c, X64_S0G, bits);
    }
    xfer_int_loc(c, mv->dst, X64_S0G, 1, 0);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int x64_jit_emit_pcopy_moves(X64Ctx* c, const X64PcopyOp* mv, unsigned n) {
    static const Eir2JitPcopyOps k_ops = {
        x64_pcopy_emit_move_cb,
        x64_pcopy_save_head_cb,
        x64_pcopy_store_head_cb,
    };
    unsigned min_int = c->cur_ra ? (X64_NINT_REG + c->cur_ra->int_spill_count)
                                 : (c->cur_fe.int_slots > X64_NINT_REG ? c->cur_fe.int_slots : X64_NINT_REG);
    unsigned min_vec = c->cur_ra ? (X64_NVEC_REG + c->cur_ra->vec_spill_count)
                                 : (c->cur_fe.vec_slots > X64_NVEC_REG ? c->cur_fe.vec_slots : X64_NVEC_REG);
    if (eir2_jit_schedule_pcopy(mv, n, min_int, min_vec, &k_ops, c) < 0) {
        return x64_jit_fail(c, "out of memory (pcopy scheduler)");
    }
    return c->failed ? -1 : 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_pcopy_entry(X64Ctx* c, X64LowerCur* lc, X64PcopyOp* out) {
    uint8_t desc = eir2_jit_cur_u8(&lc->co);
    Eir2Type mt = (Eir2Type)(desc & 0x0fu);
    int is_imm = (desc & EIR2_PCOPY_IS_IMM) != 0;
    int is_vec = (eir2_type_class(mt) == EIR2_RC_VEC);
    unsigned dst = eir2_jit_cur_slot(&lc->cr);
    unsigned src = is_imm ? 0 : eir2_jit_cur_slot(&lc->cr);
    uint64_t ilo = 0, ihi = 0;
    if (is_imm) {
        if (is_vec) {
            Eir2JitV128 v = x64_jit_read_imm_vec_or_fp(c, &lc->ci, mt);
            ilo = v.lo;
            ihi = v.hi;
        } else {
            ilo = (uint64_t)eir2_jit_cur_sleb(&lc->ci);
        }
    }
    if (out) {
        unsigned dloc = is_vec ? x64_vec_loc(c, dst) : x64_int_loc(c, dst);
        unsigned sloc = is_imm ? 0 : (is_vec ? x64_vec_loc(c, src) : x64_int_loc(c, src));
        *out = (X64PcopyOp) { is_vec, mt, dloc, is_imm, sloc, ilo, ihi };
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int x64_jit_lower_pcopy(X64Ctx* c, X64LowerCur* lc) {
    uint64_t count = eir2_jit_cur_uleb(&lc->ci);
    if (count == 0 || count > EIR2_MAX_PCOPY_MOVES) {
        return x64_jit_fail(c, "EIR v2 pcopy count out of range");
    }
    X64PcopyOp stk_mv[64];
    X64PcopyOp* mv = (lc->emit && count > 64u) ? (X64PcopyOp*)malloc((size_t)count * sizeof(X64PcopyOp)) : stk_mv;
    if (!mv) {
        return x64_jit_fail(c, "out of memory (pcopy buffer)");
    }
    for (uint64_t k = 0; k < count; k++) {
        decode_pcopy_entry(c, lc, lc->emit ? &mv[k] : NULL);
    }
    int rc = 0;
    if (x64_cur_overrun(lc)) {
        rc = x64_jit_fail(c, "EIR v2 pcopy ran past stream end");
    } else if (lc->emit) {
        rc = x64_jit_emit_pcopy_moves(c, mv, (unsigned)count);
    }
    if (mv != stk_mv) {
        free(mv);
    }
    return rc;
}
