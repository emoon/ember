// ember_eir2_jit_a64_mem_ctrl.c — ADR 0006 UXTW flat-memory addressing,
// LOAD/STORE/MEMSET/ALLOCA, SWITCH, simple branches/moves, and top-level
// instruction dispatch for the EIR v2 AArch64 JIT backend.
// /

#include "ember_eir2_jit_a64_internal.h"

#include <stdlib.h>

/* ---- ADR 0006 §3 / ADR 0008 row 14: flat guest-memory addressing --------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

// Unsigned negation ensures d32 == 0x80000000 (INT32_MIN) never triggers UB
// or miscompiles to `sub #0`.
void a64_jit_emit_add_u32_imm(A64Ctx* c, int rd, int rn, uint32_t d32, int tmp) {
    A64AddSubImm op = { 0, 0, rd, rn, tmp };
    a64_jit_emit_addsub_imm_val(c, &op, d32);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_flat_addr(A64Ctx* c, int has_base, unsigned base_slot, int64_t disp) {
    if (has_base) {
        int bp = a64_jit_int_operand(c, base_slot, A64_S2G);
        uint32_t d32 = (uint32_t)(uint64_t)disp;
        if (d32 == 0) {
            return bp;
        }
        a64_jit_emit_add_u32_imm(c, A64_S2G, bp, d32, A64_S3G);
        return A64_S2G;
    }
    a64_mov_ri(&c->a, A64_S2G, (uint32_t)(uint64_t)disp);
    return A64_S2G;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

typedef struct {
    int has_base;
    int has_index;
    uint8_t scale;
    unsigned base_slot;
    unsigned idx_slot;
    int64_t disp;
} FlatMemAddr;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_flat_addr_ex(A64Ctx* c, const FlatMemAddr* addr) {
    if (!addr->has_index) {
        return emit_flat_addr(c, addr->has_base, addr->base_slot, addr->disp);
    }
    uint32_t d32 = (uint32_t)(uint64_t)addr->disp;
    if (addr->has_base) {
        /* Load base first into S0G while S3G (x15) is free as a64_jit_ldst_sp's
         * large-frame (>=32 KiB) temp; stores hold their value in S1G (x17).
         * Loading index into S3G next uses S2G (x14) as temp, preserving S0G/S1G. */
        int bp = a64_jit_int_operand(c, addr->base_slot, A64_S0G);
        int ip = a64_jit_int_operand(c, addr->idx_slot, A64_S3G);
        a64_addsub_reg(&c->a, 0, 0, 0, A64_S2G, bp, ip, 0, addr->scale);
    } else {
        int ip = a64_jit_int_operand(c, addr->idx_slot, A64_S3G);
        if (addr->scale == 0 && d32 == 0) {
            return ip;
        }
        a64_addsub_reg(&c->a, 0, 0, 0, A64_S2G, A64_ZR, ip, 0, addr->scale);
    }
    if (d32 != 0) {
        a64_jit_emit_add_u32_imm(c, A64_S2G, A64_S2G, d32, A64_S3G);
    }
    return A64_S2G;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int find_hoisted_page_reg(const A64Ctx* c, uint32_t page_va) {
    for (uint32_t k = 0; k < c->cur_licm.page_count; k++) {
        if (c->cur_licm.pages[k].page_va == page_va) {
            return a64_int_slot[c->cur_licm.pages[k].slot];
        }
    }
    return -1;
}

static void emit_static_va_ldst(A64Ctx* c, const A64LdstDesc* d, int opc, int reg, uint32_t va) {
    uint32_t mode = a64_ldst_mode(d->size, d->V, opc);
    if ((va % d->nb) == 0u && (va / d->nb) <= 0xfffu) {
        a64_ldst_uimm(&c->a, d->size, d->V, opc, reg, HB, va / d->nb);
        return;
    }
    if (va <= 255u) {
        a64_ldst_simm9(&c->a, mode, reg, HB, (int)va);
        return;
    }
    if (va >= 4096u) {
        int page_reg = find_hoisted_page_reg(c, va & ~0xfffu);
        if (page_reg >= 0) {
            uint32_t off = va & 0xfffu;
            if ((off % d->nb) == 0u) {
                a64_ldst_uimm(&c->a, d->size, d->V, opc, reg, page_reg, off / d->nb);
            } else if (off <= 255u) {
                a64_ldst_simm9(&c->a, mode, reg, page_reg, (int)off);
            } else {
                a64_addsub_imm(&c->a, 1, 0, 0, A64_S2G, page_reg, off, 0);
                a64_ldst_uimm(&c->a, d->size, d->V, opc, reg, A64_S2G, 0);
            }
            return;
        }
    }
    int idx = a64_jit_int_const_reg(c, va, A64_S2G);
    a64_ldst_reg_uxtw(&c->a, d->size, d->V, opc, reg, HB, idx);
}

static void emit_flat_ldst(A64Ctx* c, Eir2Type ty, int is_load, int reg, const FlatMemAddr* addr) {
    const A64LdstDesc* d = &a64_ldst_desc[a64_jit_ldst_kind_for_type(ty)];
    int opc = is_load ? d->load_opc : d->store_opc;
    if (!addr->has_base && !addr->has_index) {
        emit_static_va_ldst(c, d, opc, reg, (uint32_t)(uint64_t)addr->disp);
        return;
    }
    int idx = emit_flat_addr_ex(c, addr);
    a64_ldst_reg_uxtw(&c->a, d->size, d->V, opc, reg, HB, idx);
}

/* ---- LOAD / STORE / MEMSET / ALLOCA -------------------------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_load_value(A64Ctx* c, Eir2Type rty, unsigned dst, const FlatMemAddr* addr) {
    if (eir2_type_class(rty) == EIR2_RC_VEC) {
        int dx = a64_jit_vec_result_reg(c, dst, A64_S0X);
        emit_flat_ldst(c, rty, 1, dx, addr);
        a64_jit_vec_result_store(c, dst, dx);
        return;
    }
    int r = a64_jit_int_result_reg(c, dst);
    emit_flat_ldst(c, rty, 1, r, addr);
    if (rty == EIR2_T_I1) {
        a64_ubfx_w(&c->a, r, r, 1u);
    }
    a64_jit_int_result_store(c, dst, r);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_load(A64Ctx* c, A64LowerCur* lc) {
    Eir2Type rty = (Eir2Type)(eir2_jit_cur_u8(&lc->co) & 0x0fu);
    uint8_t flags = eir2_jit_cur_u8(&lc->co);
    FlatMemAddr addr = { 0 };
    addr.has_base = (flags & EIR2_MEM_HAS_BASE) != 0;
    addr.has_index = (flags & EIR2_MEM_HAS_INDEX) != 0;
    addr.scale = (uint8_t)((flags & EIR2_MEM_SCALE_MASK) >> EIR2_MEM_SCALE_SHIFT);
    unsigned dst = eir2_jit_cur_slot(&lc->cr);
    addr.base_slot = addr.has_base ? eir2_jit_cur_slot(&lc->cr) : 0;
    addr.idx_slot = addr.has_index ? eir2_jit_cur_slot(&lc->cr) : 0;
    addr.disp = eir2_jit_cur_sleb(&lc->ci);
    if (a64_cur_overrun(lc)) {
        return a64_jit_fail(c, "EIR v2 load ran past stream end");
    }
    if (!lc->emit) {
        return 0;
    }
    emit_load_value(c, rty, dst, &addr);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int load_store_vec_reg(A64Ctx* c, Eir2Type vty, int val_imm, unsigned val_slot, Eir2JitV128 vimm) {
    if (!val_imm) {
        return a64_jit_vec_operand(c, val_slot, A64_S1X);
    }
    return a64_jit_vec_or_fp_const_reg(c, vty, vimm, A64_S1X);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int load_store_i1_reg(A64Ctx* c, unsigned val_slot) {
    int p = a64_jit_int_operand(c, val_slot, A64_S1G);
    if (a64_gpr_is_zext(&c->a, p, 1u)) {
        return p;
    }
    a64_ubfx_w(&c->a, A64_S1G, p, 1u);
    return A64_S1G;
}

static int load_store_int_reg(A64Ctx* c, Eir2Type vty, int val_imm, unsigned val_slot, uint64_t iimm) {
    if (val_imm) {
        uint64_t v = iimm & eir2_jit_width_mask(eir2_type_bits(vty));
        if (v == 0u) {
            return A64_ZR;
        }
        return a64_jit_int_const_reg(c, v, A64_S1G);
    }
    if (vty == EIR2_T_I1) {
        return load_store_i1_reg(c, val_slot);
    }
    return a64_jit_int_operand(c, val_slot, A64_S1G);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_store(A64Ctx* c, A64LowerCur* lc) {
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
        if (rvec) {
            vimm = a64_jit_read_imm_vec_or_fp(c, &lc->ci, vty);
        } else {
            iimm = (uint64_t)eir2_jit_cur_sleb(&lc->ci);
        }
    }
    if (a64_cur_overrun(lc)) {
        return a64_jit_fail(c, "EIR v2 store ran past stream end");
    }
    if (!lc->emit) {
        return 0;
    }
    FlatMemAddr addr = { has_base, has_index, scale, base_slot, idx_slot, disp };
    int reg = rvec ? load_store_vec_reg(c, vty, val_imm, val_slot, vimm)
                   : load_store_int_reg(c, vty, val_imm, val_slot, iimm);
    emit_flat_ldst(c, vty, 0, reg, &addr);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_memset_inline(A64Ctx* c, uint64_t len) {
    uint64_t off = 0;
    while (len - off >= 8u) {
        a64_ldst_uimm(&c->a, 3, 0, 0, A64_S1G, A64_S0G, (uint32_t)(off / 8u));
        off += 8u;
    }
    while (off < len) {
        a64_ldst_uimm(&c->a, 0, 0, 0, A64_S1G, A64_S0G, (uint32_t)off);
        off += 1u;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_memset_loop(A64Ctx* c, uint64_t len) {
    uint64_t n8 = len / 8u;
    uint64_t tail = len & 7u;
    a64_mov_ri(&c->a, A64_S2G, n8);
    size_t loop = c->a.len;
    a64_ldst_post(&c->a, 3, 0, 0, A64_S1G, A64_S0G, 8);
    a64_addsub_imm(&c->a, 1, 1, 1, A64_S2G, A64_S2G, 1, 0);
    int32_t back = (int32_t)(((int64_t)loop - (int64_t)c->a.len) / 4);
    a64_e32(&c->a, a64_enc_bcond(back, A64_CC_NE));
    for (uint64_t t = 0; t < tail; t++) {
        a64_ldst_uimm(&c->a, 0, 0, 0, A64_S1G, A64_S0G, (uint32_t)t);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_memset_pattern(A64Ctx* c, uint8_t b, uint64_t len) {
    uint64_t pat8 = 0;
    for (int i = 0; i < 8; i++) {
        pat8 |= (uint64_t)b << (8 * i);
    }
    a64_mov_ri(&c->a, A64_S1G, len >= 8u ? pat8 : (uint64_t)b);
    if (len <= 64u) {
        emit_memset_inline(c, len);
    } else {
        emit_memset_loop(c, len);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_memset(A64Ctx* c, A64LowerCur* lc) {
    int has_base = (eir2_jit_cur_u8(&lc->co) & EIR2_MEM_HAS_BASE) != 0;
    unsigned base_slot = has_base ? eir2_jit_cur_slot(&lc->cr) : 0;
    int64_t disp = eir2_jit_cur_sleb(&lc->ci);
    int64_t val = eir2_jit_cur_sleb(&lc->ci);
    uint64_t len = eir2_jit_cur_uleb(&lc->ci);
    if (a64_cur_overrun(lc)) {
        return a64_jit_fail(c, "EIR v2 memset ran past stream end");
    }
    if (len > EIR2_MAX_MEMSET_LEN) {
        return a64_jit_fail(c, "EIR v2 memset length exceeds top-guard bound");
    }
    if (!lc->emit || len == 0) {
        return 0;
    }
    int idx = emit_flat_addr(c, has_base, base_slot, disp);
    a64_add_uxtw(&c->a, A64_S0G, HB, idx);
    emit_memset_pattern(c, (uint8_t)(val & 0xff), len);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_alloca_body(A64Ctx* c, unsigned dst, uint64_t size, uint64_t align) {
    a64_jit_ldr_sp(&c->a, A64_LDST_X, A64_S1G, c->alloca_ptr_off);
    a64_ldst_uimm(&c->a, 3, 0, 1, A64_S0G, A64_S1G, 0);
    a64_jit_emit_cmp_imm(c, 1, A64_S0G, size, A64_S2G);
    a64_jit_emit_trap_unless(c, A64_CC_HS, EIR2_TRAP_ALLOCA);
    A64AddSubImm sub_sz = { 1, 1, A64_S0G, A64_S0G, A64_S2G };
    a64_jit_emit_addsub_imm_val(c, &sub_sz, size);
    if (align > 1u) {
        A64LogicImm lop = { 1, 0, A64_S0G, A64_S0G, A64_S2G };
        a64_jit_emit_logic_imm(c, &lop, ~(align - 1u));
    }
    a64_ldst_uimm(&c->a, 3, 0, 1, A64_S2G, A64_S1G, 1);
    a64_addsub_reg(&c->a, 1, 1, 1, A64_ZR, A64_S0G, A64_S2G, 0, 0);
    a64_jit_emit_trap_unless(c, A64_CC_HS, EIR2_TRAP_ALLOCA);
    a64_ldst_uimm(&c->a, 3, 0, 0, A64_S0G, A64_S1G, 0);
    a64_jit_store_int_slot(c, dst, A64_S0G);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_alloca_args(A64Ctx* c, uint64_t size, uint64_t* io_align) {
    if (size > EIR2_MAX_ALLOCA_SIZE) {
        return a64_jit_fail(c, "EIR v2 alloca size exceeds arena limit");
    }
    if (*io_align == 0) {
        *io_align = 1;
    }
    if (*io_align > EIR2_MAX_ALLOCA_ALIGN || (*io_align & (*io_align - 1u)) != 0) {
        return a64_jit_fail(c, "EIR v2 alloca alignment invalid");
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_alloca(A64Ctx* c, A64LowerCur* lc) {
    unsigned dst = eir2_jit_cur_slot(&lc->cr);
    uint64_t size = eir2_jit_cur_uleb(&lc->ci);
    uint64_t align = eir2_jit_cur_uleb(&lc->ci);
    if (a64_cur_overrun(lc)) {
        return a64_jit_fail(c, "EIR v2 alloca ran past stream end");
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

static void emit_switch_bsearch(A64Ctx* c, const Eir2JitSwitchCase* cases, uint32_t lo, uint32_t hi, uint32_t def) {
    uint32_t n = hi - lo;
    if (n <= 4u) {
        for (uint32_t k = lo; k < hi; k++) {
            a64_jit_emit_cmp_imm(c, 1, A64_S0G, cases[k].cval, A64_S1G);
            a64_jit_emit_branch(c, A64_CC_EQ, cases[k].tgt);
        }
        a64_jit_emit_branch(c, A64_BR_UNCOND, def);
        return;
    }
    uint32_t mid = lo + n / 2u;
    a64_jit_emit_cmp_imm(c, 1, A64_S0G, cases[mid].cval, A64_S1G);
    a64_jit_emit_branch(c, A64_CC_EQ, cases[mid].tgt);
    size_t hi_hole = a64_hole(&c->a);
    emit_switch_bsearch(c, cases, lo, mid, def);
    a64_patch_bcond(&c->a, hi_hole, A64_CC_HI);
    emit_switch_bsearch(c, cases, mid + 1u, hi, def);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_switch_dense(A64Ctx* c, const Eir2JitSwitchCase* cases, uint64_t ncases, uint64_t min_v, uint32_t span,
                             uint32_t def) {
    uint32_t* targets = (uint32_t*)malloc(span * sizeof(uint32_t));
    if (!targets) {
        return a64_jit_fail(c, "out of memory (jump table targets)");
    }
    eir2_jit_switch_fill_targets(targets, span, def, cases, ncases, min_v);
    if (min_v != 0) {
        A64AddSubImm sub_min = { 1, 1, A64_S0G, A64_S0G, A64_S1G };
        a64_jit_emit_addsub_imm_val(c, &sub_min, min_v);
    }
    a64_jit_emit_cmp_imm(c, 1, A64_S0G, span - 1u, A64_S1G);
    a64_jit_emit_branch(c, A64_CC_HI, def);
    size_t adrp_at = 0;
    a64_jit_emit_rel32_table_load(c, &adrp_at);
    a64_br(&c->a, A64_S0G);
    a64_jit_add_jtab(c, adrp_at, span, targets);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_switch_sorted_bsearch(A64Ctx* c, const Eir2JitSwitchCase* cases, uint32_t ncases, uint32_t def) {
    Eir2JitSwitchCase scases[EIR2_JIT_JTAB_MAX_CASES];
    uint32_t nuniq = eir2_jit_switch_sort_dedup(cases, ncases, scases);
    emit_switch_bsearch(c, scases, 0, nuniq, def);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_switch_linear_cases(A64Ctx* c, const Eir2JitSwitchCase* cases, uint64_t ncases, uint32_t def,
                                     uint32_t blk) {
    for (uint64_t k = 0; k < ncases; k++) {
        a64_jit_emit_cmp_imm(c, 1, A64_S0G, cases[k].cval, A64_S1G);
        a64_jit_emit_branch(c, A64_CC_EQ, cases[k].tgt);
    }
    if (def != blk + 1u) {
        a64_jit_emit_branch(c, A64_BR_UNCOND, def);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_switch_buffered(A64Ctx* c, A64LowerCur* lc, unsigned cond, unsigned obits, uint64_t ncases,
                                uint32_t def) {
    Eir2JitSwitchCase cases[EIR2_JIT_JTAB_MAX_CASES];
    eir2_jit_switch_decode_cases(&lc->ci, ncases, eir2_jit_width_mask(obits), cases);
    if (a64_cur_overrun(lc)) {
        return a64_jit_fail(c, "EIR v2 switch ran past stream end");
    }
    a64_jit_load_int_slot(c, A64_S0G, cond);
    a64_jit_zext_reg(c, A64_S0G, obits);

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

static int emit_switch_streaming(A64Ctx* c, A64LowerCur* lc, unsigned cond, unsigned obits, uint64_t ncases,
                                 uint32_t def) {
    if (lc->emit) {
        a64_jit_load_int_slot(c, A64_S0G, cond);
        a64_jit_zext_reg(c, A64_S0G, obits);
    }
    uint64_t mask = eir2_jit_width_mask(obits);
    for (uint64_t k = 0; k < ncases && !lc->ci.overrun; k++) {
        int64_t val = eir2_jit_cur_sleb(&lc->ci);
        uint32_t tgt = (uint32_t)eir2_jit_cur_uleb(&lc->ci);
        if (lc->emit) {
            a64_jit_emit_cmp_imm(c, 1, A64_S0G, (uint64_t)val & mask, A64_S1G);
            a64_jit_emit_branch(c, A64_CC_EQ, tgt);
        }
    }
    if (a64_cur_overrun(lc)) {
        return a64_jit_fail(c, "EIR v2 switch ran past stream end");
    }
    if (lc->emit && def != lc->blk + 1u) {
        a64_jit_emit_branch(c, A64_BR_UNCOND, def);
    }
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_switch(A64Ctx* c, A64LowerCur* lc) {
    Eir2Type oty = (Eir2Type)(eir2_jit_cur_u8(&lc->co) & 0x0fu);
    unsigned cond = eir2_jit_cur_slot(&lc->cr);
    uint64_t ncases = eir2_jit_cur_uleb(&lc->ci);
    uint32_t def = (uint32_t)eir2_jit_cur_uleb(&lc->ci);
    unsigned obits = eir2_type_bits(oty);

    lc->is_term = 1;
    if (lc->emit && ncases <= EIR2_JIT_JTAB_MAX_CASES) {
        return emit_switch_buffered(c, lc, cond, obits, ncases, def) < 0 ? -1 : 1;
    }
    return emit_switch_streaming(c, lc, cond, obits, ncases, def);
}

/* ---- Simple terminators, moves & top-level dispatcher -------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_br(A64Ctx* c, A64LowerCur* lc) {
    uint64_t t = eir2_jit_cur_uleb(&lc->ci);
    if (lc->co.overrun || lc->ci.overrun) {
        return a64_jit_fail(c, "EIR v2 br ran past stream end");
    }
    lc->is_term = 1;
    if (lc->emit && (uint32_t)t != lc->blk + 1u) {
        a64_jit_emit_branch(c, A64_BR_UNCOND, (uint32_t)t);
    }
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_br_cond_body(A64Ctx* c, unsigned cond, uint32_t t, uint32_t fl, uint32_t blk) {
    int cc = A64_CC_NE;
    if (a64_jit_flags_match_slot(c, cond, &cc)) {
        a64_jit_emit_branch_pair(c, cc, t, fl, blk);
        return;
    }
    int p = a64_jit_int_operand(c, cond, A64_S0G);
    if (!c->no_tbz) {
        a64_jit_emit_tbz_branch_pair(c, p, t, fl, blk);
        return;
    }
    a64_tst_bit0(&c->a, p);
    a64_jit_emit_branch_pair(c, A64_CC_NE, t, fl, blk);
}

/* ---- Conservative per-block dead-slot lookahead (for dead cset elision) -- */

static void peek_skip_imm(Eir2JitCur* ci, Eir2Type ty) {
    if (eir2_type_class(ty) == EIR2_RC_VEC) {
        (void)eir2_jit_cur_uleb(ci);
    } else {
        (void)eir2_jit_cur_sleb(ci);
    }
}

static int peek_cmp_dead(const A64Ctx* c, A64LowerCur* p, Eir2Op op, unsigned target_loc) {
    (void)op;
    uint8_t tb = eir2_jit_cur_u8(&p->co);
    Eir2Type oty = (Eir2Type)(tb >> 4);
    (void)eir2_jit_cur_u8(&p->co);
    int b_imm = (eir2_jit_cur_u8(&p->co) & EIR2_CMP_B_IMM) != 0;
    unsigned dst = eir2_jit_cur_slot(&p->cr);
    unsigned lhs = eir2_jit_cur_slot(&p->cr);
    unsigned rhs = b_imm ? 0u : eir2_jit_cur_slot(&p->cr);
    if (b_imm) {
        peek_skip_imm(&p->ci, oty);
    }
    if (a64_cur_overrun(p)) {
        return -1;
    }
    if (eir2_type_class(oty) == EIR2_RC_INT) {
        if (a64_int_loc(c, lhs) == target_loc) {
            return -1;
        }
        if (!b_imm && a64_int_loc(c, rhs) == target_loc) {
            return -1;
        }
    }
    return (!eir2_type_is_vec(oty) && a64_int_loc(c, dst) == target_loc) ? 1 : 0;
}

typedef struct {
    Eir2Op op;
    Eir2Type rty;
    Eir2Type aux;
    unsigned target_loc;
} PeekValCtx;

static int peek_val_one_src(const A64Ctx* c, A64LowerCur* p, const PeekValCtx* v, unsigned k, int is_imm) {
    if (is_imm) {
        peek_skip_imm(&p->ci, v->aux);
        return 0;
    }
    unsigned s = eir2_jit_cur_slot(&p->cr);
    return (eir2_val_src_class(v->op, v->rty, v->aux, k) == EIR2_RC_INT && a64_int_loc(c, s) == v->target_loc) ? -1
                                                                                                                : 0;
}

static int peek_val_dead(const A64Ctx* c, A64LowerCur* p, Eir2Op op, unsigned target_loc) {
    uint8_t tb = eir2_jit_cur_u8(&p->co);
    uint8_t nsrcf = eir2_jit_cur_u8(&p->co);
    PeekValCtx v = { op, (Eir2Type)(tb & 0x0fu), (Eir2Type)(tb >> 4), target_loc };
    unsigned nsrc = nsrcf & EIR2_VAL_NSRC_MASK;
    uint8_t immmask = (nsrcf & EIR2_VAL_HAS_IMM) ? eir2_jit_cur_u8(&p->co) : 0u;
    unsigned dst = eir2_jit_cur_slot(&p->cr);
    if (op == EIR2_OP_SELECT && (immmask & 1u)) {
        return -1;
    }
    for (unsigned k = 0; k < nsrc; k++) {
        if (peek_val_one_src(c, p, &v, k, (immmask >> k) & 1u) < 0) {
            return -1;
        }
    }
    if (a64_cur_overrun(p)) {
        return -1;
    }
    return (eir2_type_class(v.rty) == EIR2_RC_INT && a64_int_loc(c, dst) == target_loc) ? 1 : 0;
}

static int peek_mem_addr_reads(const A64Ctx* c, A64LowerCur* p, uint8_t flags, unsigned target_loc) {
    int read = 0;
    if (flags & EIR2_MEM_HAS_BASE) {
        read |= (a64_int_loc(c, eir2_jit_cur_slot(&p->cr)) == target_loc);
    }
    if (flags & EIR2_MEM_HAS_INDEX) {
        read |= (a64_int_loc(c, eir2_jit_cur_slot(&p->cr)) == target_loc);
    }
    (void)eir2_jit_cur_sleb(&p->ci);
    return read;
}

static int peek_load_dead(const A64Ctx* c, A64LowerCur* p, Eir2Op op, unsigned target_loc) {
    (void)op;
    Eir2Type ty = (Eir2Type)(eir2_jit_cur_u8(&p->co) & 0x0fu);
    uint8_t flags = eir2_jit_cur_u8(&p->co);
    unsigned dst = eir2_jit_cur_slot(&p->cr);
    int addr_read = peek_mem_addr_reads(c, p, flags, target_loc);
    if (a64_cur_overrun(p) || addr_read) {
        return -1;
    }
    return (eir2_type_class(ty) == EIR2_RC_INT && a64_int_loc(c, dst) == target_loc) ? 1 : 0;
}

static int peek_store_dead(const A64Ctx* c, A64LowerCur* p, Eir2Op op, unsigned target_loc) {
    (void)op;
    Eir2Type ty = (Eir2Type)(eir2_jit_cur_u8(&p->co) & 0x0fu);
    uint8_t flags = eir2_jit_cur_u8(&p->co);
    int val_imm = (flags & EIR2_STORE_VAL_IMM) != 0;
    unsigned val = val_imm ? 0u : eir2_jit_cur_slot(&p->cr);
    int addr_read = peek_mem_addr_reads(c, p, flags, target_loc);
    if (val_imm) {
        peek_skip_imm(&p->ci, ty);
    }
    if (a64_cur_overrun(p) || addr_read) {
        return -1;
    }
    if (!val_imm && eir2_type_class(ty) == EIR2_RC_INT && a64_int_loc(c, val) == target_loc) {
        return -1;
    }
    return 0;
}

static int peek_mov_dead(const A64Ctx* c, A64LowerCur* p, Eir2Op op, unsigned target_loc) {
    int is_imm = (op == EIR2_OP_MOV_IMM);
    uint8_t tb = eir2_jit_cur_u8(&p->co);
    Eir2Type ty = (Eir2Type)(tb & 0x0fu);
    unsigned dst = eir2_jit_cur_slot(&p->cr);
    unsigned src = is_imm ? 0u : eir2_jit_cur_slot(&p->cr);
    if (is_imm) {
        peek_skip_imm(&p->ci, (Eir2Type)(tb >> 4));
    }
    if (a64_cur_overrun(p)) {
        return -1;
    }
    if (eir2_type_class(ty) != EIR2_RC_INT) {
        return 0;
    }
    if (!is_imm && a64_int_loc(c, src) == target_loc) {
        return -1;
    }
    return (a64_int_loc(c, dst) == target_loc) ? 1 : 0;
}

static int peek_ret_dead(const A64Ctx* c, A64LowerCur* p, Eir2Op op, unsigned target_loc) {
    (void)op;
    unsigned nret = c->cur_sig.ret_count;
    if (nret == 0u) {
        return 1;
    }
    uint8_t flags = eir2_jit_cur_u8(&p->co);
    uint8_t mask[8] = { 0 };
    eir2_jit_read_immmask(&p->co, nret, (flags & EIR2_RET_HAS_IMM) != 0, mask);
    const uint8_t* rtypes = c->m->sig_types + c->cur_sig.types_off + c->cur_sig.param_count;
    for (unsigned i = 0; i < nret; i++) {
        if (!eir2_jit_mask_bit(mask, i)) {
            unsigned s = eir2_jit_cur_slot(&p->cr);
            if (eir2_type_class((Eir2Type)rtypes[i]) == EIR2_RC_INT && a64_int_loc(c, s) == target_loc) {
                return -1;
            }
        }
    }
    return a64_cur_overrun(p) ? -1 : 1;
}

static int peek_nullary_dead(const A64Ctx* c, A64LowerCur* p, Eir2Op op, unsigned target_loc) {
    (void)c;
    (void)p;
    (void)op;
    (void)target_loc;
    return 1;
}

typedef int (*PeekFmtFn)(const A64Ctx* c, A64LowerCur* p, Eir2Op op, unsigned target_loc);

static const PeekFmtFn s_peek_fns[EIR2_FMT_EXTRACTELT + 1] = {
    [EIR2_FMT_CMP] = peek_cmp_dead,         [EIR2_FMT_VAL] = peek_val_dead,
    [EIR2_FMT_LOAD] = peek_load_dead,       [EIR2_FMT_STORE] = peek_store_dead,
    [EIR2_FMT_MOV] = peek_mov_dead,         [EIR2_FMT_MOV_IMM] = peek_mov_dead,
    [EIR2_FMT_RET] = peek_ret_dead,         [EIR2_FMT_NULLARY] = peek_nullary_dead,
};

static int peek_step_dead(const A64Ctx* c, A64LowerCur* p, unsigned target_loc) {
    if (p->co.p >= p->co.end) {
        return -1;
    }
    uint8_t opb = eir2_jit_cur_u8(&p->co);
    if (p->co.overrun || opb >= EIR2_OP_COUNT) {
        return -1;
    }
    Eir2Op op = (Eir2Op)opb;
    Eir2Fmt fmt = eir2_op_fmt(op);
    PeekFmtFn fn = ((unsigned)fmt <= (unsigned)EIR2_FMT_EXTRACTELT) ? s_peek_fns[fmt] : NULL;
    return fn ? fn(c, p, op, target_loc) : -1;
}

int a64_jit_loc_dead_in_block(const A64Ctx* c, const A64LowerCur* lc, unsigned target_loc) {
    A64LowerCur peek = *lc;
    for (unsigned step = 0; step < 8u; step++) {
        int st = peek_step_dead(c, &peek, target_loc);
        if (st != 0) {
            return st > 0;
        }
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_br_cond(A64Ctx* c, A64LowerCur* lc) {
    unsigned cond = eir2_jit_cur_slot(&lc->cr);
    uint64_t t = eir2_jit_cur_uleb(&lc->ci);
    uint64_t fl = eir2_jit_cur_uleb(&lc->ci);
    if (a64_cur_overrun(lc)) {
        return a64_jit_fail(c, "EIR v2 br_cond ran past stream end");
    }
    lc->is_term = 1;
    if (lc->emit) {
        emit_br_cond_body(c, cond, (uint32_t)t, (uint32_t)fl, lc->blk);
    }
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_mov(A64Ctx* c, A64LowerCur* lc) {
    Eir2Type ty = (Eir2Type)(eir2_jit_cur_u8(&lc->co) & 0x0fu);
    unsigned dst = eir2_jit_cur_slot(&lc->cr);
    unsigned src = eir2_jit_cur_slot(&lc->cr);
    if (lc->co.overrun || lc->cr.overrun) {
        return a64_jit_fail(c, "EIR v2 mov ran past stream end");
    }
    if (!lc->emit) {
        return 0;
    }
    int is_vec = (eir2_type_class(ty) == EIR2_RC_VEC);
    unsigned dloc = is_vec ? a64_vec_loc(c, dst) : a64_int_loc(c, dst);
    unsigned sloc = is_vec ? a64_vec_loc(c, src) : a64_int_loc(c, src);
    A64PcopyOp mv = { is_vec, ty, dloc, 0, sloc, 0, 0 };
    a64_jit_emit_single_move(c, &mv, A64_S0G, A64_S0X);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_mov_imm_value(A64Ctx* c, A64LowerCur* lc, Eir2Type aux, uint64_t* ilo, uint64_t* ihi) {
    if (eir2_type_class(aux) == EIR2_RC_VEC) {
        Eir2JitV128 v = a64_jit_read_imm_vec_or_fp(c, &lc->ci, aux);
        *ilo = v.lo;
        *ihi = v.hi;
    } else {
        *ilo = (uint64_t)eir2_jit_cur_sleb(&lc->ci);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_mov_imm(A64Ctx* c, A64LowerCur* lc) {
    uint8_t tb = eir2_jit_cur_u8(&lc->co);
    Eir2Type ty = (Eir2Type)(tb & 0x0fu);
    Eir2Type aux = (Eir2Type)(tb >> 4);
    unsigned dst = eir2_jit_cur_slot(&lc->cr);
    uint64_t ilo = 0, ihi = 0;
    decode_mov_imm_value(c, lc, aux, &ilo, &ihi);
    if (a64_cur_overrun(lc)) {
        return a64_jit_fail(c, "EIR v2 mov_imm ran past stream end");
    }
    if (!lc->emit) {
        return 0;
    }
    int is_vec = (eir2_type_class(ty) == EIR2_RC_VEC);
    unsigned dloc = is_vec ? a64_vec_loc(c, dst) : a64_int_loc(c, dst);
    A64PcopyOp mv = { is_vec, ty, dloc, 1, 0, ilo, ihi };
    a64_jit_emit_single_move(c, &mv, A64_S0G, A64_S0X);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int lower_nullary(A64Ctx* c, A64LowerCur* lc) {
    lc->is_term = 1;
    if (lc->emit) {
        uint32_t kind = (lc->op == EIR2_OP_TRAP) ? EIR2_TRAP_TRAP : EIR2_TRAP_UNREACHABLE;
        a64_jit_emit_trap(c, kind);
    }
    return 1;
}

typedef int (*A64FmtHandler)(A64Ctx* c, A64LowerCur* lc);

static const A64FmtHandler s_fmt_handlers[EIR2_FMT_EXTRACTELT + 1] = {
    [EIR2_FMT_VAL] = a64_jit_lower_val,
    [EIR2_FMT_LOAD] = lower_load,
    [EIR2_FMT_STORE] = lower_store,
    [EIR2_FMT_MEMSET] = lower_memset,
    [EIR2_FMT_ALLOCA] = lower_alloca,
    [EIR2_FMT_CMP] = a64_jit_lower_cmp,
    [EIR2_FMT_BR] = lower_br,
    [EIR2_FMT_BR_COND] = lower_br_cond,
    [EIR2_FMT_BR_CMP] = a64_jit_lower_br_cmp,
    [EIR2_FMT_SWITCH] = lower_switch,
    [EIR2_FMT_RET] = a64_jit_lower_ret,
    [EIR2_FMT_NULLARY] = lower_nullary,
    [EIR2_FMT_MOV] = lower_mov,
    [EIR2_FMT_MOV_IMM] = lower_mov_imm,
    [EIR2_FMT_PCOPY] = a64_jit_lower_pcopy,
    [EIR2_FMT_CALL_MATH] = a64_jit_lower_call_math,
    [EIR2_FMT_CALL_RUNTIME] = a64_jit_lower_call_dispatch,
    [EIR2_FMT_CALL_INTERNAL] = a64_jit_lower_call_dispatch,
    [EIR2_FMT_TAIL_CALL] = a64_jit_lower_call_dispatch,
    [EIR2_FMT_CALL_INDIRECT] = a64_jit_lower_call_dispatch,
    [EIR2_FMT_TAIL_CALL_INDIRECT] = a64_jit_lower_call_dispatch,
    [EIR2_FMT_SHUFFLE] = a64_jit_lower_shuffle,
    [EIR2_FMT_INSERTELT] = a64_jit_lower_insertelt,
    [EIR2_FMT_EXTRACTELT] = a64_jit_lower_extractelt,
};

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int a64_jit_lower_one(A64Ctx* c, A64LowerCur* lc) {
    lc->is_term = 0;
    uint8_t opb = eir2_jit_cur_u8(&lc->co);
    if (lc->co.overrun) {
        return a64_jit_fail(c, "EIR v2 ops stream overrun");
    }
    if (opb >= EIR2_OP_COUNT) {
        return a64_jit_fail(c, "unknown EIR v2 opcode");
    }
    Eir2Op op = (Eir2Op)opb;
    Eir2Fmt fmt = eir2_op_fmt(op);
    if ((unsigned)fmt > (unsigned)EIR2_FMT_EXTRACTELT || !s_fmt_handlers[fmt]) {
        return a64_jit_fail(c, "internal: unhandled EIR v2 format in a64 backend");
    }
    lc->op = op;
    lc->fmt = fmt;
    return s_fmt_handlers[fmt](c, lc);
}
