// ember_eir2_jit_a64_slots.c — slot/frame access, immediate helpers,
// live-register mask save/restore, and O(n) parallel-copy (PCOPY) engine for
// the EIR v2 AArch64 JIT backend.
// /

#include "ember_eir2_jit_a64_internal.h"

#include <stdlib.h>

/* INT slots 0..9 -> AAPCS64 callee-saved x19..x27, x29; 10..23 -> caller-saved x0..x13. */
const int a64_int_slot[A64_NINT_REG] = {
    19, 20, 21, 22, 23, 24, 25, 26, 27, 29,                 /* 0..9:  callee-saved */
    0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, /* 10..23: caller-saved */
};

const A64LdstDesc a64_ldst_desc[7] = {
    [A64_LDST_B] = { 0, 0, 1, 0, 1 },  [A64_LDST_H] = { 1, 0, 1, 0, 2 }, [A64_LDST_W] = { 2, 0, 1, 0, 4 },
    [A64_LDST_X] = { 3, 0, 1, 0, 8 },  [A64_LDST_S] = { 2, 1, 1, 0, 4 }, [A64_LDST_D] = { 3, 1, 1, 0, 8 },
    [A64_LDST_Q] = { 0, 1, 3, 2, 16 },
};

/* ---- SP load/store & immediate add/sub/cmp helpers ----------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

A64LdstKind a64_jit_ldst_kind_for_type(Eir2Type ty) {
    if (eir2_type_class(ty) == EIR2_RC_VEC) {
        if (eir2_type_bits(ty) == 128u) {
            return A64_LDST_Q;
        }
        return (ty == EIR2_T_F32) ? A64_LDST_S : A64_LDST_D;
    }
    unsigned bits = eir2_type_bits(ty);
    if (bits <= 8u) {
        return A64_LDST_B;
    }
    if (bits == 16u) {
        return A64_LDST_H;
    }
    return (bits == 32u) ? A64_LDST_W : A64_LDST_X;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_ldst_sp(A64Asm* a, A64LdstKind k, int is_load, int Rt, int32_t off) {
    const A64LdstDesc* d = &a64_ldst_desc[k];
    int addr_tmp = (!d->V && Rt == A64_S3G) ? A64_S2G : A64_S3G;
    a64_ldst_sp(a, d->size, d->V, is_load ? d->load_opc : d->store_opc, d->nb, Rt, off, addr_tmp);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_ldr_sp(A64Asm* a, A64LdstKind k, int Rt, int32_t off) {
    a64_jit_ldst_sp(a, k, 1, Rt, off);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_str_sp(A64Asm* a, A64LdstKind k, int Rt, int32_t off) {
    a64_jit_ldst_sp(a, k, 0, Rt, off);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int try_emit_addsub_imm12(A64Asm* a, const A64AddSubImm* op, int sub, int setflags, uint64_t val) {
    if (val <= 0xfffu) {
        a64_addsub_imm(a, op->sf, sub, setflags, op->rd, op->rn, (uint32_t)val, 0);
        return 1;
    }
    if ((val & 0xfffu) == 0u && (val >> 12) <= 0xfffu) {
        a64_addsub_imm(a, op->sf, sub, setflags, op->rd, op->rn, (uint32_t)(val >> 12), 1);
        return 1;
    }
    return 0;
}

static void emit_addsub_imm_core(A64Ctx* c, const A64AddSubImm* op, int setflags, uint64_t imm) {
    uint64_t u = op->sf ? imm : (imm & 0xffffffffull);
    if (try_emit_addsub_imm12(&c->a, op, op->sub, setflags, u)) {
        return;
    }
    uint64_t neg = op->sf ? (0ull - u) : ((0ull - u) & 0xffffffffull);
    if (neg != 0u && try_emit_addsub_imm12(&c->a, op, op->sub ^ 1, setflags, neg)) {
        return;
    }
    int rhs = a64_jit_int_const_reg(c, u, op->tmp);
    a64_addsub_reg(&c->a, op->sf, op->sub, setflags, op->rd, op->rn, rhs, 0, 0);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_emit_cmp_imm(A64Ctx* c, int sf, int rn, uint64_t imm, int tmp) {
    A64AddSubImm op = { sf, 1, A64_ZR, rn, tmp };
    emit_addsub_imm_core(c, &op, 1, imm);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_emit_addsub_imm_val(A64Ctx* c, const A64AddSubImm* op, uint64_t imm) {
    uint64_t u = op->sf ? imm : (imm & 0xffffffffull);
    if (u == 0) {
        a64_mov_rr(&c->a, op->sf, op->rd, op->rn);
        return;
    }
    emit_addsub_imm_core(c, op, 0, u);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int try_emit_logic_imm_zero(A64Ctx* c, const A64LogicImm* op) {
    if (op->opc == 0) {
        a64_mov_ri(&c->a, op->rd, 0u);
    } else {
        a64_mov_rr(&c->a, op->sf, op->rd, op->rn);
    }
    return 1;
}

static int try_emit_logic_imm_all(A64Ctx* c, const A64LogicImm* op) {
    if (op->opc == 0) {
        a64_mov_rr(&c->a, op->sf, op->rd, op->rn);
        return 1;
    }
    if (op->opc == 1) {
        a64_mov_wide(&c->a, op->sf, 0, op->rd, 0, 0); /* movn rd, #0 == all-ones */
        return 1;
    }
    return 0;
}

void a64_jit_emit_logic_imm(A64Ctx* c, const A64LogicImm* op, uint64_t imm) {
    uint64_t all = op->sf ? ~UINT64_C(0) : UINT64_C(0xffffffff);
    uint64_t u = imm & all;
    if (u == 0u && try_emit_logic_imm_zero(c, op)) {
        return;
    }
    if (u == all && try_emit_logic_imm_all(c, op)) {
        return;
    }
    uint32_t enc = 0;
    if (a64_try_encode_bitmask_imm(u, op->sf, &enc)) {
        a64_logic_imm(&c->a, op->sf, op->opc, op->rd, op->rn, enc);
    } else {
        int rhs = a64_jit_int_const_reg(c, u, op->tmp);
        a64_logic_reg(&c->a, op->sf, op->opc, op->rd, op->rn, rhs);
    }
    if (op->opc == 0) {
        uint8_t z = a64_u64_zext_width(u);
        if (z != 0u && (op->sf || z < 32u)) {
            a64_gpr_set_zext(&c->a, op->rd, z);
        }
    }
}

/* ---- Live NZCV flag tracking (compare -> select / br_cond) --------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int a64_jit_flags_match_slot(const A64Ctx* c, unsigned slot, int* out_cc) {
    if (!c->flags.valid || c->flags.nzcv_gen != c->a.nzcv_gen) {
        return 0;
    }
    unsigned loc = a64_int_loc(c, slot);
    if (loc != c->flags.loc) {
        return 0;
    }
    int pr = a64_phys_int_reg(loc);
    if (pr >= 0 && c->flags.reg_gen != c->a.gpr_gen[pr]) {
        return 0;
    }
    *out_cc = c->flags.cc;
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_flags_set(A64Ctx* c, unsigned dst_slot, int cc, size_t cset_at, uint8_t prev_zext) {
    unsigned loc = a64_int_loc(c, dst_slot);
    int pr = a64_phys_int_reg(loc);
    c->flags.valid = 1;
    c->flags.loc = loc;
    c->flags.cc = cc;
    c->flags.nzcv_gen = c->a.nzcv_gen;
    c->flags.reg_gen = (pr >= 0) ? c->a.gpr_gen[pr] : 0u;
    c->flags.cset_at = cset_at;
    c->flags.cset_prev_zext = prev_zext;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_flags_rewind_cset(A64Ctx* c) {
    int pr = a64_phys_int_reg(c->flags.loc);
    if (!c->flags.valid || pr < 0) {
        return;
    }
    if (c->a.oom || c->a.len != c->flags.cset_at + 4u) {
        return;
    }
    c->a.len = c->flags.cset_at;
    a64_gpr_set_zext(&c->a, pr, c->flags.cset_prev_zext);
    c->flags.valid = 0;
}

/* ---- INT slot access & extension helpers --------------------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void xfer_int_loc(A64Ctx* c, int reg, unsigned loc, int is_load, int width32) {
    if (!is_load && c->flags.valid && loc == c->flags.loc) {
        c->flags.valid = 0;
    }
    int p = a64_phys_int_reg(loc);
    if (p < 0) {
        a64_jit_ldst_sp(&c->a, width32 ? A64_LDST_W : A64_LDST_X, is_load, reg, a64_phys_int_home_off(c, loc));
    } else if (width32) {
        a64_mov_rr(&c->a, 0, reg, p);
    } else if (p != reg) {
        a64_mov_rr(&c->a, 1, is_load ? reg : p, is_load ? p : reg);
    }
}

static void xfer_int_slot(A64Ctx* c, int reg, unsigned slot, int is_load, int width32) {
    if (slot >= c->cur_fe.int_slots && slot >= A64_NINT_REG) {
        a64_jit_fail(c, "EIR v2 INT slot out of range");
        return;
    }
    xfer_int_loc(c, reg, a64_int_loc(c, slot), is_load, width32);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_load_int_slot(A64Ctx* c, int into, unsigned slot) {
    xfer_int_slot(c, into, slot, 1, 0);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_load_int_slot32(A64Ctx* c, int into, unsigned slot) {
    xfer_int_slot(c, into, slot, 1, 1);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_store_int_slot(A64Ctx* c, unsigned slot, int from) {
    xfer_int_slot(c, from, slot, 0, 0);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int a64_jit_int_operand(A64Ctx* c, unsigned slot, int scratch) {
    int p = a64_int_slot_phys(c, slot);
    if (p >= 0) {
        return p;
    }
    a64_jit_load_int_slot(c, scratch, slot);
    return scratch;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int a64_jit_int_result_reg(const A64Ctx* c, unsigned dst) {
    int p = a64_int_slot_phys(c, dst);
    return (p >= 0) ? p : A64_S0G;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_int_result_store(A64Ctx* c, unsigned dst, int r) {
    if (r == A64_S0G) {
        a64_jit_store_int_slot(c, dst, A64_S0G);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_zext_reg(A64Ctx* c, int r, unsigned bits) {
    if (bits >= 64u || a64_gpr_is_zext(&c->a, r, bits)) {
        return;
    }
    if (bits == 32u) {
        a64_mov_rr(&c->a, 0, r, r);
    } else {
        a64_ubfx_w(&c->a, r, r, bits);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_sext_reg(A64Ctx* c, int r, unsigned bits) {
    if (bits < 64u) {
        a64_sbfx_w(&c->a, r, r, bits);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_mask_reg(A64Ctx* c, int r, unsigned bits) {
    a64_jit_zext_reg(c, r, bits);
}

/* ---- Hoisted INT / VEC / FP constant materializers ----------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int a64_jit_hoist_int_slot(const A64Ctx* c, uint64_t val) {
    for (uint32_t k = 0; k < c->cur_licm.int_count; k++) {
        if (c->cur_licm.ints[k].val == val) {
            return (int)c->cur_licm.ints[k].slot;
        }
    }
    return -1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int hoist_int_reg(const A64Ctx* c, uint64_t val) {
    int slot = a64_jit_hoist_int_slot(c, val);
    return (slot >= 0) ? a64_int_slot[slot] : -1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int a64_jit_int_const_reg(A64Ctx* c, uint64_t val, int scratch) {
    int hr = hoist_int_reg(c, val);
    if (hr >= 0) {
        return hr;
    }
    a64_mov_ri(&c->a, scratch, val);
    return scratch;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_set_int_const(A64Ctx* c, int rd, uint64_t val) {
    int hr = hoist_int_reg(c, val);
    if (hr >= 0) {
        a64_mov_rr(&c->a, 1, rd, hr);
        return;
    }
    a64_mov_ri(&c->a, rd, val);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int a64_jit_hoist_fp_reg(const A64Ctx* c, uint64_t bits, int is32) {
    uint64_t lo = is32 ? (bits & 0xffffffffull) : bits;
    for (uint32_t k = 0; k < c->cur_licm.fp_count; k++) {
        if (c->cur_licm.fps[k].is_f32 == (uint8_t)(is32 != 0) && c->cur_licm.fps[k].fbits == lo) {
            return (int)c->cur_licm.fps[k].slot;
        }
    }
    return -1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int a64_jit_hoist_v128_reg(const A64Ctx* c, Eir2JitV128 v) {
    for (uint32_t k = 0; k < c->cur_licm.v128_count; k++) {
        if (c->cur_licm.v128s[k].val.lo == v.lo && c->cur_licm.v128s[k].val.hi == v.hi) {
            return (int)c->cur_licm.v128s[k].slot;
        }
    }
    return -1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_set_fp_const_raw(A64Ctx* c, int vd, uint64_t bits, int is32) {
    uint64_t lo = is32 ? (bits & 0xffffffffull) : bits;
    if (lo == 0) {
        a64_vzero(&c->a, vd);
        return;
    }
    uint8_t imm8 = 0;
    if (a64_try_encode_fp_imm8(lo, is32, &imm8)) {
        a64_fmov_imm(&c->a, is32 ? A64_FP_S : A64_FP_D, vd, imm8);
        return;
    }
    a64_jit_pool_ldr(c, is32 ? 0 : 1, vd, (Eir2JitV128) { lo, 0 });
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_set_fp_const(A64Ctx* c, int vd, uint64_t bits, int is32) {
    int hr = a64_jit_hoist_fp_reg(c, bits, is32);
    if (hr >= 0) {
        a64_vmov(&c->a, 1, vd, hr);
        return;
    }
    a64_jit_set_fp_const_raw(c, vd, bits, is32);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void set_vec_const_raw(A64Ctx* c, int vd, Eir2JitV128 v) {
    if (v.lo == 0 && v.hi == 0) {
        a64_vzero(&c->a, vd);
        return;
    }
    a64_jit_pool_ldr(c, 2, vd, v);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int a64_jit_vec_const_reg(A64Ctx* c, Eir2JitV128 v, int scratch) {
    int hr = a64_jit_hoist_v128_reg(c, v);
    if (hr >= 0) {
        return hr;
    }
    set_vec_const_raw(c, scratch, v);
    return scratch;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int a64_jit_vec_or_fp_const_reg(A64Ctx* c, Eir2Type ty, Eir2JitV128 v, int scratch) {
    if (eir2_type_is_vec(ty)) {
        return a64_jit_vec_const_reg(c, (Eir2JitV128) { v.lo, ty == EIR2_T_V2F32 ? 0 : v.hi }, scratch);
    }
    int is32 = (ty == EIR2_T_F32);
    int hr = a64_jit_hoist_fp_reg(c, v.lo, is32);
    if (hr >= 0) {
        return hr;
    }
    a64_jit_set_fp_const_raw(c, scratch, v.lo, is32);
    return scratch;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_set_vec_const(A64Ctx* c, int vd, Eir2JitV128 v) {
    int hr = a64_jit_hoist_v128_reg(c, v);
    if (hr >= 0) {
        a64_vmov(&c->a, 1, vd, hr);
        return;
    }
    set_vec_const_raw(c, vd, v);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void xfer_vec_loc(A64Ctx* c, int reg, unsigned loc, int is_load) {
    int p = a64_phys_vec_reg(loc);
    if (p < 0) {
        A64LdstKind ldk = a64_phys_vec_spill_is_scalar(c, loc) ? A64_LDST_D : A64_LDST_Q;
        a64_jit_ldst_sp(&c->a, ldk, is_load, reg, a64_phys_vec_home_off(c, loc));
    } else if (p != reg) {
        a64_vmov(&c->a, 1, is_load ? reg : p, is_load ? p : reg);
    }
}

static void xfer_vec_slot(A64Ctx* c, int reg, unsigned slot, int is_load) {
    if (slot >= c->cur_fe.vec_slots && slot >= A64_NVEC_REG) {
        a64_jit_fail(c, "EIR v2 VEC slot out of range");
        return;
    }
    xfer_vec_loc(c, reg, a64_vec_loc(c, slot), is_load);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_load_vec_slot(A64Ctx* c, int into, unsigned slot) {
    xfer_vec_slot(c, into, slot, 1);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_store_vec_slot(A64Ctx* c, unsigned slot, int from) {
    xfer_vec_slot(c, from, slot, 0);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int a64_jit_vec_operand(A64Ctx* c, unsigned slot, int scratch) {
    int p = a64_vec_slot_phys(c, slot);
    if (p >= 0) {
        return p;
    }
    a64_jit_load_vec_slot(c, scratch, slot);
    return scratch;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int a64_jit_vec_result_reg(const A64Ctx* c, unsigned dst, int fallback) {
    int p = a64_vec_slot_phys(c, dst);
    return (p >= 0) ? p : fallback;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_vec_result_store(A64Ctx* c, unsigned dst, int r) {
    int p = a64_vec_slot_phys(c, dst);
    if (p < 0) {
        a64_jit_store_vec_slot(c, dst, r);
    } else if (p != r) {
        a64_vmov(&c->a, 1, p, r);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

Eir2JitV128 a64_jit_read_imm_v128(A64Ctx* c, Eir2JitCur* ci, Eir2Type ty) {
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

Eir2JitV128 a64_jit_read_imm_vec_or_fp(A64Ctx* c, Eir2JitCur* ci, Eir2Type ty) {
    if (eir2_type_is_vec(ty)) {
        return a64_jit_read_imm_v128(c, ci, ty);
    }
    Eir2JitV128 r = { 0, 0 };
    uint64_t idx = eir2_jit_cur_uleb(ci);
    if (ty == EIR2_T_F32) {
        if (idx >= c->m->f32_count) {
            ci->overrun = 1;
            return r;
        }
        uint32_t bits = 0;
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

static unsigned collect_mask_slots(uint32_t mask, unsigned limit, unsigned* out) {
    unsigned n = 0;
    for (unsigned s = 0; s < limit; s++) {
        if ((mask >> s) & 1u) {
            out[n++] = s;
        }
    }
    return n;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int can_pair_csave(int32_t off0, int32_t off1, int32_t step, int32_t max_off) {
    return off1 == off0 + step && off0 >= 0 && off0 <= max_off && (off0 & (step - 1)) == 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void transfer_live_int_mask(A64Ctx* c, uint32_t im, int is_load) {
    unsigned active[A64_NINT_REG];
    unsigned n = collect_mask_slots(im, A64_NINT_REG, active);
    for (unsigned i = 0; i < n; i++) {
        unsigned s0 = active[i];
        int32_t off0 = c->csave_int_off[s0];
        if (i + 1u < n && can_pair_csave(off0, c->csave_int_off[active[i + 1u]], 8, 504)) {
            a64_ldp_stp64_sp(&c->a, 0, is_load, a64_int_slot[s0], a64_int_slot[active[++i]], off0);
            continue;
        }
        a64_jit_ldst_sp(&c->a, A64_LDST_X, is_load, a64_int_slot[s0], off0);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void transfer_live_vec128_mask(A64Ctx* c, uint32_t vm, int is_load) {
    unsigned active[A64_NVEC_REG];
    unsigned n = collect_mask_slots(vm, A64_NVEC_REG, active);
    for (unsigned i = 0; i < n; i++) {
        unsigned s0 = active[i];
        int32_t off0 = c->csave_vec_off[s0];
        if (i + 1u < n && can_pair_csave(off0, c->csave_vec_off[active[i + 1u]], 16, 1008)) {
            a64_ldp_stp128_sp(&c->a, is_load, (int)s0, (int)active[++i], off0);
            continue;
        }
        a64_jit_ldst_sp(&c->a, A64_LDST_Q, is_load, (int)s0, off0);
    }
}

static void transfer_live_vec64_mask(A64Ctx* c, uint32_t vm, int is_load) {
    unsigned active[A64_NVEC_REG];
    unsigned n = collect_mask_slots(vm, A64_NVEC_REG, active);
    for (unsigned i = 0; i < n; i++) {
        unsigned s0 = active[i];
        int32_t off0 = c->csave_vec_off[s0];
        if (i + 1u < n && can_pair_csave(off0, c->csave_vec_off[active[i + 1u]], 8, 504)) {
            a64_ldp_stp64_sp(&c->a, 1, is_load, (int)s0, (int)active[++i], off0);
            continue;
        }
        a64_jit_ldst_sp(&c->a, A64_LDST_D, is_load, (int)s0, off0);
    }
}

static void transfer_live_vec_mask(A64Ctx* c, uint32_t vm, int is_load) {
    transfer_live_vec128_mask(c, vm & ~c->cur_scalar_vec_hw_mask, is_load);
    transfer_live_vec64_mask(c, vm & c->cur_scalar_vec_hw_mask, is_load);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void transfer_live_mask(A64Ctx* c, uint32_t im, uint32_t vm, int is_load) {
    transfer_live_int_mask(c, im, is_load);
    transfer_live_vec_mask(c, vm, is_load);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint32_t a64_c_abi_vec_mask(const A64Ctx* c, uint64_t vec_mask) {
    uint32_t vm = (uint32_t)(vec_mask & A64_ALL_HW_VEC_MASK);
    return vm & ~(A64_AAPCS_CALLEE_VEC_SCALAR_MASK & c->cur_scalar_vec_hw_mask);
}

void a64_jit_emit_prologue_hoists(A64Ctx* c) {
    for (uint32_t k = 0; k < c->cur_licm.page_count; k++) {
        int pr = a64_int_slot[c->cur_licm.pages[k].slot];
        a64_mov_ri(&c->a, pr, c->cur_licm.pages[k].page_va);
        a64_addsub_reg(&c->a, 1, 0, 0, pr, HB, pr, 0, 0); /* add x_page, x28, x_page */
    }
    for (uint32_t k = 0; k < c->cur_licm.int_count; k++) {
        a64_mov_ri(&c->a, a64_int_slot[c->cur_licm.ints[k].slot], c->cur_licm.ints[k].val);
    }
    for (uint32_t k = 0; k < c->cur_licm.fp_count; k++) {
        a64_jit_set_fp_const_raw(c, (int)c->cur_licm.fps[k].slot, c->cur_licm.fps[k].fbits, c->cur_licm.fps[k].is_f32);
    }
    for (uint32_t k = 0; k < c->cur_licm.v128_count; k++) {
        set_vec_const_raw(c, (int)c->cur_licm.v128s[k].slot, c->cur_licm.v128s[k].val);
    }
    uint32_t save_int = (uint32_t)c->cur_licm.hoist_int_mask & c->fn_csave_int_mask;
    uint32_t save_vec = (uint32_t)c->cur_licm.hoist_vec_mask & c->fn_csave_vec_mask;
    if (save_int != 0u || save_vec != 0u) {
        a64_jit_save_live_mask(c, save_int, save_vec, 0);
    }
    c->hoists_saved = 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_save_live_mask(A64Ctx* c, uint64_t int_mask, uint64_t vec_mask, int c_abi) {
    uint32_t im = (uint32_t)(int_mask & A64_ALL_HW_INT_MASK);
    uint32_t vm = (uint32_t)(vec_mask & A64_ALL_HW_VEC_MASK);
    if (c_abi) {
        im &= A64_AAPCS_CALLER_INT_MASK;
        vm = a64_c_abi_vec_mask(c, vec_mask);
    }
    if (c->hoists_saved) {
        im &= ~(uint32_t)c->cur_licm.hoist_int_mask;
        vm &= ~(uint32_t)c->cur_licm.hoist_vec_mask;
    }
    transfer_live_mask(c, im, vm, 0);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_restore_live_mask(A64Ctx* c, uint64_t int_mask, uint64_t vec_mask, uint32_t skip_int, uint32_t skip_vec,
                               int c_abi) {
    uint32_t im = (uint32_t)(int_mask & A64_ALL_HW_INT_MASK) & ~skip_int;
    uint32_t vm = (uint32_t)(vec_mask & A64_ALL_HW_VEC_MASK) & ~skip_vec;
    if (c_abi) {
        im &= A64_AAPCS_CALLER_INT_MASK;
        vm = a64_c_abi_vec_mask(c, vec_mask) & ~skip_vec;
    }
    transfer_live_mask(c, im, vm, 1);
}

/* ---- Stack-free O(n) parallel-copy engine (physical location space) ------ */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vec_move_imm(A64Ctx* c, const A64PcopyOp* mv, int dp, int tmp_x) {
    Eir2JitV128 v = { mv->imm_lo, (mv->ty == EIR2_T_V2F32) ? 0 : mv->imm_hi };
    if (dp < 0) {
        xfer_vec_loc(c, a64_jit_vec_or_fp_const_reg(c, mv->ty, v, tmp_x), mv->dst, 0);
    } else if (eir2_type_is_vec(mv->ty)) {
        a64_jit_set_vec_const(c, dp, v);
    } else {
        a64_jit_set_fp_const(c, dp, mv->imm_lo, mv->ty == EIR2_T_F32);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vec_move_reg_mem(A64Ctx* c, const A64PcopyOp* mv, int dp, int sp, int half, int tmp_x) {
    A64LdstKind sldk = (half || a64_phys_vec_spill_is_scalar(c, mv->src)) ? A64_LDST_D : A64_LDST_Q;
    A64LdstKind dldk = a64_phys_vec_spill_is_scalar(c, mv->dst) ? A64_LDST_D : A64_LDST_Q;
    if (dp >= 0 && sp >= 0) {
        a64_vmov(&c->a, half ? 0 : 1, dp, sp);
    } else if (dp >= 0) {
        a64_jit_ldr_sp(&c->a, sldk, dp, a64_phys_vec_home_off(c, mv->src));
    } else if (sp >= 0) {
        int wr = sp;
        if (half) {
            a64_vmov(&c->a, 0, tmp_x, sp);
            wr = tmp_x;
        }
        a64_jit_str_sp(&c->a, dldk, wr, a64_phys_vec_home_off(c, mv->dst));
    } else {
        a64_jit_ldr_sp(&c->a, sldk, tmp_x, a64_phys_vec_home_off(c, mv->src));
        a64_jit_str_sp(&c->a, dldk, tmp_x, a64_phys_vec_home_off(c, mv->dst));
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vec_single_move(A64Ctx* c, const A64PcopyOp* mv, int tmp_x) {
    int dp = a64_phys_vec_reg(mv->dst);
    if (mv->src_is_imm) {
        emit_vec_move_imm(c, mv, dp, tmp_x);
        return;
    }
    int half = (mv->ty == EIR2_T_V2F32);
    if (mv->src == mv->dst) {
        if (half) {
            int sx = (dp >= 0) ? dp : tmp_x;
            if (dp < 0) {
                xfer_vec_loc(c, sx, mv->src, 1);
            }
            a64_vmov(&c->a, 0, sx, sx);
            if (dp < 0) {
                xfer_vec_loc(c, sx, mv->dst, 0);
            }
        }
        return;
    }
    emit_vec_move_reg_mem(c, mv, dp, a64_phys_vec_reg(mv->src), half, tmp_x);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_int_self_mask(A64Ctx* c, unsigned loc, unsigned bits, int dp, int tr) {
    if (bits >= 64u) {
        return;
    }
    if (dp < 0) {
        xfer_int_loc(c, tr, loc, 1, 0);
    }
    a64_jit_mask_reg(c, tr, bits);
    if (dp < 0) {
        xfer_int_loc(c, tr, loc, 0, 0);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_int_single_move(A64Ctx* c, const A64PcopyOp* mv, int tmp_g) {
    unsigned bits = eir2_type_bits(mv->ty);
    int dp = a64_phys_int_reg(mv->dst);
    int tr = (dp >= 0) ? dp : tmp_g;
    if (mv->src_is_imm) {
        uint64_t v = mv->imm_lo & eir2_jit_width_mask(bits);
        if (dp < 0) {
            xfer_int_loc(c, a64_jit_int_const_reg(c, v, tmp_g), mv->dst, 0, 0);
        } else {
            a64_jit_set_int_const(c, dp, v);
        }
        return;
    }
    if (mv->src == mv->dst) {
        emit_int_self_mask(c, mv->dst, bits, dp, tr);
        return;
    }
    if (bits == 32u) {
        xfer_int_loc(c, tr, mv->src, 1, 1);
    } else {
        xfer_int_loc(c, tr, mv->src, 1, 0);
        a64_jit_mask_reg(c, tr, bits);
    }
    if (dp < 0) {
        xfer_int_loc(c, tr, mv->dst, 0, 0);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_emit_single_move(A64Ctx* c, const A64PcopyOp* mv, int tmp_g, int tmp_x) {
    if (mv->is_vec) {
        emit_vec_single_move(c, mv, tmp_x);
    } else {
        emit_int_single_move(c, mv, tmp_g);
    }
}

static void a64_pcopy_emit_move_cb(void* ud, const Eir2JitPcopyOp* mv, int scratch_pair) {
    A64Ctx* c = (A64Ctx*)ud;
    if (scratch_pair == 0) {
        a64_jit_emit_single_move(c, mv, A64_S0G, A64_S0X);
    } else {
        a64_jit_emit_single_move(c, mv, A64_S1G, A64_S1X);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void a64_pcopy_save_head_cb(void* ud, int is_vec, unsigned loc) {
    A64Ctx* c = (A64Ctx*)ud;
    if (is_vec) {
        xfer_vec_loc(c, A64_S0X, loc, 1);
    } else {
        xfer_int_loc(c, A64_S0G, loc, 1, 0);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void a64_pcopy_store_head_cb(void* ud, const Eir2JitPcopyOp* op) {
    A64Ctx* c = (A64Ctx*)ud;
    if (op->is_vec) {
        if (op->ty == EIR2_T_V2F32) {
            a64_vmov(&c->a, 0, A64_S0X, A64_S0X);
        }
        xfer_vec_loc(c, A64_S0X, op->dst, 0);
        return;
    }
    a64_jit_mask_reg(c, A64_S0G, eir2_type_bits(op->ty));
    xfer_int_loc(c, A64_S0G, op->dst, 0, 0);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int a64_jit_emit_pcopy_moves(A64Ctx* c, const A64PcopyOp* mv, unsigned n) {
    static const Eir2JitPcopyOps k_ops = {
        a64_pcopy_emit_move_cb,
        a64_pcopy_save_head_cb,
        a64_pcopy_store_head_cb,
    };
    unsigned min_int = c->cur_ra ? (A64_NINT_REG + c->cur_ra->int_spill_count)
                                 : (c->cur_fe.int_slots > A64_NINT_REG ? c->cur_fe.int_slots : A64_NINT_REG);
    unsigned min_vec = c->cur_ra ? (A64_NVEC_REG + c->cur_ra->vec_spill_count)
                                 : (c->cur_fe.vec_slots > A64_NVEC_REG ? c->cur_fe.vec_slots : A64_NVEC_REG);
    if (eir2_jit_schedule_pcopy(mv, n, min_int, min_vec, &k_ops, c) < 0) {
        return a64_jit_fail(c, "out of memory (pcopy scheduler)");
    }
    return c->failed ? -1 : 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static A64PcopyOp decode_one_pcopy(A64Ctx* c, A64LowerCur* lc) {
    uint8_t desc = eir2_jit_cur_u8(&lc->co);
    Eir2Type mt = (Eir2Type)(desc & 0x0fu);
    int is_imm = (desc & EIR2_PCOPY_IS_IMM) != 0;
    int is_vec = (eir2_type_class(mt) == EIR2_RC_VEC);
    unsigned dst = eir2_jit_cur_slot(&lc->cr);
    unsigned src = is_imm ? 0 : eir2_jit_cur_slot(&lc->cr);
    uint64_t ilo = 0, ihi = 0;
    if (is_imm) {
        if (is_vec) {
            Eir2JitV128 v = a64_jit_read_imm_vec_or_fp(c, &lc->ci, mt);
            ilo = v.lo;
            ihi = v.hi;
        } else {
            ilo = (uint64_t)eir2_jit_cur_sleb(&lc->ci);
        }
    }
    unsigned dloc = is_vec ? a64_vec_loc(c, dst) : a64_int_loc(c, dst);
    unsigned sloc = is_imm ? 0 : (is_vec ? a64_vec_loc(c, src) : a64_int_loc(c, src));
    return (A64PcopyOp) { is_vec, mt, dloc, is_imm, sloc, ilo, ihi };
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int a64_jit_lower_pcopy(A64Ctx* c, A64LowerCur* lc) {
    uint64_t count = eir2_jit_cur_uleb(&lc->ci);
    if (count == 0 || count > EIR2_MAX_PCOPY_MOVES) {
        return a64_jit_fail(c, "EIR v2 pcopy count out of range");
    }
    A64PcopyOp stk_mv[64];
    A64PcopyOp* mv = (lc->emit && count > 64u) ? (A64PcopyOp*)malloc((size_t)count * sizeof(A64PcopyOp)) : stk_mv;
    if (!mv) {
        return a64_jit_fail(c, "out of memory (pcopy buffer)");
    }
    for (uint64_t k = 0; k < count; k++) {
        A64PcopyOp op = decode_one_pcopy(c, lc);
        if (lc->emit) {
            mv[k] = op;
        }
    }
    int rc = 0;
    if (a64_cur_overrun(lc)) {
        rc = a64_jit_fail(c, "EIR v2 pcopy ran past stream end");
    } else if (lc->emit) {
        rc = a64_jit_emit_pcopy_moves(c, mv, (unsigned)count);
    }
    if (mv != stk_mv) {
        free(mv);
    }
    return rc;
}
