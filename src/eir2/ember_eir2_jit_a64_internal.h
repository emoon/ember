#pragma once

// ember_eir2_jit_a64_internal.h — shared compiler state, register layout, and
// internal cross-module prototypes for the EIR v2 AArch64 (NEON) JIT backend.
//
// Register roles (AAPCS64):
//   x28 (HB)       : pinned flat-memory base (host pointer to guest VA 0)
//   x19..x27       : EIR v2 INT slots 0..8  (AAPCS64 callee-saved)
//   x0..x13        : EIR v2 INT slots 9..22 (AAPCS64 caller-saved)
//   [sp+home]      : EIR v2 INT slots 23..N (tight per-function frame slots)
//   x16 (S0G), x17 (S1G) : primary value / cycle-head scratch GPRs (IP0/IP1)
//   x14 (S2G)      : address / secondary scratch GPR
//   x15 (S3G)      : ephemeral scratch GPR (large-frame SP offset / local temps)
//   x18            : platform register — NEVER touched
//   v0..v27        : EIR v2 VEC slots 0..27 (full 128-bit NEON registers)
//   [sp+home]      : EIR v2 VEC slots 28..N (tight 16-byte per-function frame slots)
//   v28..v31       : scratch NEON registers (S0X=28, S1X=29 consecutive for TBL)
// /

#include "ember_eir2_a64_asm.h"
#include "ember_eir2_jit.h"
#include "ember_eir2_jit_rt.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* ---- Register role constants --------------------------------------------- */

#define HB 28 /* x28: pinned flat-memory base (also referenced by eir2_a64_test_harness.h) */

#define A64_S0G 16 /* x16: scratch GPR 0 (IP0) */
#define A64_S1G 17 /* x17: scratch GPR 1 (IP1) */
#define A64_S2G 14 /* x14: scratch GPR 2 (flat guest VA / aux) */
#define A64_S3G 15 /* x15: scratch GPR 3 (ephemeral / large-frame SP address) */

#define A64_S0X 28 /* v28: scratch VEC 0 */
#define A64_S1X 29 /* v29: scratch VEC 1 */
#define A64_S2X 30 /* v30: scratch VEC 2 */
#define A64_S3X 31 /* v31: scratch VEC 3 */
_Static_assert(A64_S1X == A64_S0X + 1, "two-register NEON TBL requires consecutive S0X/S1X");
_Static_assert(offsetof(Eir2JitXfer, v) % 16 == 0, "Eir2JitXfer.v must be 16-byte aligned");

#define A64_NINT_REG 24u
#define A64_NVEC_REG 28u
_Static_assert(EIR2_MAX_RETURNS <= A64_NINT_REG && EIR2_MAX_RETURNS <= A64_NVEC_REG,
               "all EIR v2 return values fit in AArch64 hardware registers");

#define A64_ALL_HW_INT_MASK ((1u << A64_NINT_REG) - 1u)
#define A64_ALL_HW_VEC_MASK ((1u << A64_NVEC_REG) - 1u)
/* INT slots 0..9 -> AAPCS64 callee-saved x19..x27, x29; 10..23 -> caller-saved x0..x13. */
#define A64_AAPCS_CALLER_INT_MASK (A64_ALL_HW_INT_MASK & ~((1u << 10) - 1u))
/* AAPCS64 preserves low 64 bits of v8..v15 (d8..d15) across C ABI calls. */
#define A64_AAPCS_CALLEE_VEC_SCALAR_MASK (0xFFu << 8)
#define A64_AAPCS_CALLER_VEC_SCALAR_MASK (A64_ALL_HW_VEC_MASK & ~A64_AAPCS_CALLEE_VEC_SCALAR_MASK)

#define A64_BR_UNCOND 16
#define A64_BR_TBZ0 17
#define A64_BR_TBNZ0 18
#define A64_BR_CBZ32 19
#define A64_BR_CBNZ32 20
#define A64_BR_CBZ64 21
#define A64_BR_CBNZ64 22
#define A64_RET_TARGET 0xffffffffu
enum {
    A64_STUB_EXP2 = 0,
    A64_STUB_SIN = 1,
    A64_STUB_COS = 2,
    A64_STUB_COUNT = 3,
};
#define A64_STUB_TARGET(id) (0xffffffffu - (uint32_t)(id))
#define A64_STUB_BIT(id) ((uint8_t)(1u << (id)))

/* ---- Unified AArch64 load/store descriptor table ------------------------- */

typedef enum {
    A64_LDST_B = 0, /* 1-byte GPR */
    A64_LDST_H,     /* 2-byte GPR */
    A64_LDST_W,     /* 4-byte GPR */
    A64_LDST_X,     /* 8-byte GPR */
    A64_LDST_S,     /* 4-byte FP */
    A64_LDST_D,     /* 8-byte FP/VEC */
    A64_LDST_Q,     /* 16-byte VEC */
} A64LdstKind;

typedef struct {
    uint8_t size;
    uint8_t V;
    uint8_t load_opc;
    uint8_t store_opc;
    uint8_t nb;
} A64LdstDesc;

extern const int a64_int_slot[A64_NINT_REG];
extern const A64LdstDesc a64_ldst_desc[7];

/* ---- Compiler state & fixup records -------------------------------------- */

typedef struct {
    int kind; /* A64_BR_UNCOND, A64_BR_TBZ0/TBNZ0, A64_BR_CBZ32..CBNZ64, or A64_CC_* */
    int rt;   /* tested GPR for A64_BR_TBZ0/TBNZ0 and A64_BR_CBZ32..CBNZ64 */
    size_t at;
    uint32_t blk;
} A64Fixup;

typedef struct {
    size_t at;
    uint32_t func;
    int is_tail; /* 0 = bl, 1 = b */
} A64CallFixup;

typedef struct {
    size_t adrp_at; /* offset of adrp S1G + add S1G pair */
    uint32_t table_idx;
} A64IcallFixup;

typedef struct {
    size_t at;
    int opc; /* 0=s, 1=d, 2=q */
    int rt;
    uint32_t idx;
    int is_lit; /* 1 = 1-insn PC-rel ldr literal, 0 = 2-insn adrp+ldr */
} A64PoolFixup;

typedef struct {
    size_t adrp_at;
    size_t tbl_off;
    uint32_t count;
    uint32_t* targets;
    size_t* target_code;
} A64JTab;

typedef struct {
    int valid;
    unsigned loc;
    int cc;
    uint32_t nzcv_gen;
    uint32_t reg_gen;
    size_t cset_at;
    uint8_t cset_prev_zext;
} A64FlagTrack;

typedef struct {
    const Eir2Module* m;
    A64Asm a;
    A64FlagTrack flags;

    /* Per-function metadata & tight frame layout. */
    Eir2FuncEntry cur_fe;
    Eir2SigEntry cur_sig;
    unsigned cur_n_int_p;
    unsigned cur_n_vec_p;
    uint32_t nblk;
    uint32_t capblk;
    uint32_t (*bstart)[3];
    size_t* blk_code;
    int no_tbz;

    int has_alloca;
    int need_xfer;
    int need_vtmp;
    int has_icall;
    int has_any_call; /* true iff function executes bl / blr (needs LR save) */
    int hoists_saved; /* true once hoisted constants are stored to csave slots in prologue */
    uint32_t fn_csave_int_mask;
    uint32_t fn_csave_vec_mask;

    int32_t vtmp_off;
    int32_t lr_off;
    int32_t alloca_save_off;
    int32_t alloca_ptr_off;
    int32_t xfer_ptr_off;
    int32_t icall_tmp_off;
    int32_t csave_vec_off[A64_NVEC_REG];
    int32_t csave_int_off[A64_NINT_REG];
    int32_t* vec_home_offs;
    size_t cap_vec_home_offs;
    int32_t vec_home_base;
    int32_t int_home_base;
    uint32_t frame_bytes;
    uint32_t cur_scalar_vec_hw_mask;

    size_t epilogue_at;
    A64Fixup* fx;
    size_t nfx;
    size_t capfx;

    Eir2JitFuncLiveness liveness;
    Eir2JitModuleRegalloc ra;
    const Eir2JitFuncRegalloc* cur_ra;
    Eir2JitIpra ipra;
    Eir2JitFuncLicm* licm;
    Eir2JitFuncLicm cur_licm;
    uint32_t call_idx;

    /* Module-wide tables & fixups (emitted after funcs_end). */
    size_t* func_code;
    size_t parallel_tramp_off;
    size_t math_stub_off[A64_STUB_COUNT];
    uint8_t math_stubs_used;
    A64CallFixup* cfx;
    size_t ncfx;
    size_t capcfx;
    A64IcallFixup* icfx;
    size_t nicfx;
    size_t capicfx;
    A64JTab* jtabs;
    size_t njtabs;
    size_t capjtabs;
    Eir2JitPool pool;
    A64PoolFixup* pfx;
    size_t npfx;
    size_t cappfx;

    char* err;
    size_t errlen;
    int failed;
    int force_adrp_pool;
    int lit_overflow;
} A64Ctx;

typedef struct {
    Eir2JitCur co;
    Eir2JitCur cr;
    Eir2JitCur ci;
    int emit;
    uint32_t blk;
    int is_term;
    Eir2Op op;
    Eir2Fmt fmt;
} A64LowerCur;

typedef Eir2JitPcopyOp A64PcopyOp;

typedef struct {
    int is_imm;
    unsigned slot;
    Eir2JitV128 vimm;
} A64VecSrc;

typedef struct {
    int is_imm;
    unsigned slot;
    uint64_t ival;
    uint64_t fbits;
} A64ScalarSrc;

typedef struct {
    int is_imm;
    unsigned slot;
    uint64_t ilo;
    uint64_t ihi;
} A64CallArg;

/* ---- Small inline utilities ---------------------------------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static inline void a64_load_sig(const Eir2Module* m, uint32_t si, Eir2SigEntry* out) {
    memcpy(out, m->sig_table + (size_t)si * sizeof(Eir2SigEntry), sizeof(Eir2SigEntry));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static inline void a64_load_func(const Eir2Module* m, uint32_t fi, Eir2FuncEntry* out) {
    memcpy(out, m->ftab + (size_t)fi * sizeof(Eir2FuncEntry), sizeof(Eir2FuncEntry));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static inline unsigned a64_int_loc(const A64Ctx* c, unsigned slot) {
    if (c->cur_ra && slot < c->cur_ra->int_slot_count) {
        return c->cur_ra->int_loc[slot];
    }
    return slot;
}

static inline unsigned a64_vec_loc(const A64Ctx* c, unsigned slot) {
    if (c->cur_ra && slot < c->cur_ra->vec_slot_count) {
        return c->cur_ra->vec_loc[slot];
    }
    return slot;
}

static inline int32_t a64_phys_int_home_off(const A64Ctx* c, unsigned loc) {
    return c->int_home_base + (int32_t)(loc - A64_NINT_REG) * 8;
}

static inline int32_t a64_phys_vec_home_off(const A64Ctx* c, unsigned loc) {
    unsigned idx = loc - A64_NVEC_REG;
    if (c->vec_home_offs && idx < c->cap_vec_home_offs) {
        return c->vec_home_offs[idx];
    }
    return c->vec_home_base + (int32_t)idx * 16;
}

static inline int a64_phys_vec_spill_is_scalar(const A64Ctx* c, unsigned loc) {
    if (!c->cur_ra || !c->cur_ra->vec_spill_is_scalar || loc < A64_NVEC_REG) {
        return 0;
    }
    unsigned idx = loc - A64_NVEC_REG;
    return (idx < c->cur_ra->vec_spill_count) ? (int)c->cur_ra->vec_spill_is_scalar[idx] : 0;
}

static inline int32_t a64_int_home_off(const A64Ctx* c, unsigned slot) {
    return a64_phys_int_home_off(c, a64_int_loc(c, slot));
}

static inline int32_t a64_vec_home_off(const A64Ctx* c, unsigned slot) {
    return a64_phys_vec_home_off(c, a64_vec_loc(c, slot));
}

static inline int a64_phys_int_reg(unsigned loc) {
    return (loc < A64_NINT_REG) ? a64_int_slot[loc] : -1;
}

static inline int a64_phys_vec_reg(unsigned loc) {
    return (loc < A64_NVEC_REG) ? (int)loc : -1;
}

static inline int a64_int_slot_phys(const A64Ctx* c, unsigned slot) {
    return a64_phys_int_reg(a64_int_loc(c, slot));
}

static inline int a64_vec_slot_phys(const A64Ctx* c, unsigned slot) {
    return a64_phys_vec_reg(a64_vec_loc(c, slot));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static inline int a64_cur_overrun(const A64LowerCur* lc) {
    return lc->co.overrun || lc->cr.overrun || lc->ci.overrun;
}

/* ---- Core context & fixup helpers (ember_eir2_jit_a64.c) ----------------- */

int a64_jit_fail(A64Ctx* c, const char* msg);
void a64_jit_add_jtab(A64Ctx* c, size_t adrp_at, uint32_t count, uint32_t* targets);
void a64_jit_add_call_fixup(A64Ctx* c, size_t at, uint32_t func, int is_tail);
void a64_jit_add_icall_fixup(A64Ctx* c, size_t adrp_at, uint32_t table_idx);
void a64_jit_pool_ldr(A64Ctx* c, int opc, int rt, Eir2JitV128 v);
void a64_jit_emit_branch(A64Ctx* c, int kind, uint32_t blk);
void a64_jit_emit_branch_pair(A64Ctx* c, int cc, uint32_t t, uint32_t fl, uint32_t cur);
void a64_jit_emit_tbz_branch_pair(A64Ctx* c, int rt, uint32_t t, uint32_t fl, uint32_t cur);
void a64_jit_emit_cbz_branch_pair(A64Ctx* c, int cbz_kind, int rt, uint32_t t, uint32_t fl, uint32_t cur);
void a64_jit_emit_trap(A64Ctx* c, uint32_t kind);
void a64_jit_emit_trap_unless(A64Ctx* c, int cc, uint32_t kind);
void a64_jit_emit_rel32_table_load(A64Ctx* c, size_t* adrp_at);
void a64_jit_emit_call_abs(A64Ctx* c, void* fn);
void a64_jit_emit_alloca_restore(A64Ctx* c);

/* ---- Slot access, immediates, live masks & PCOPY (ember_eir2_jit_a64_slots.c) */

typedef struct {
    int sf;
    int sub;
    int rd;
    int rn;
    int tmp;
} A64AddSubImm;

typedef struct {
    int sf;
    int opc;
    int rd;
    int rn;
    int tmp;
} A64LogicImm;

A64LdstKind a64_jit_ldst_kind_for_type(Eir2Type ty);
void a64_jit_ldst_sp(A64Asm* a, A64LdstKind k, int is_load, int Rt, int32_t off);
void a64_jit_ldr_sp(A64Asm* a, A64LdstKind k, int Rt, int32_t off);
void a64_jit_str_sp(A64Asm* a, A64LdstKind k, int Rt, int32_t off);
void a64_jit_emit_cmp_imm(A64Ctx* c, int sf, int rn, uint64_t imm, int tmp);
void a64_jit_emit_addsub_imm_val(A64Ctx* c, const A64AddSubImm* op, uint64_t imm);
void a64_jit_emit_logic_imm(A64Ctx* c, const A64LogicImm* op, uint64_t imm);
int a64_jit_flags_match_slot(const A64Ctx* c, unsigned slot, int* out_cc);
void a64_jit_flags_set(A64Ctx* c, unsigned dst_slot, int cc, size_t cset_at, uint8_t prev_zext);
void a64_jit_flags_rewind_cset(A64Ctx* c);

void a64_jit_load_int_slot(A64Ctx* c, int into, unsigned slot);
void a64_jit_load_int_slot32(A64Ctx* c, int into, unsigned slot);
void a64_jit_store_int_slot(A64Ctx* c, unsigned slot, int from);
int a64_jit_int_operand(A64Ctx* c, unsigned slot, int scratch);
int a64_jit_int_result_reg(const A64Ctx* c, unsigned dst);
void a64_jit_int_result_store(A64Ctx* c, unsigned dst, int r);
void a64_jit_zext_reg(A64Ctx* c, int r, unsigned bits);
void a64_jit_sext_reg(A64Ctx* c, int r, unsigned bits);
void a64_jit_mask_reg(A64Ctx* c, int r, unsigned bits);

int a64_jit_hoist_int_slot(const A64Ctx* c, uint64_t val);
int a64_jit_int_const_reg(A64Ctx* c, uint64_t val, int scratch);
void a64_jit_set_int_const(A64Ctx* c, int rd, uint64_t val);
void a64_jit_set_fp_const_raw(A64Ctx* c, int vd, uint64_t bits, int is32);
void a64_jit_set_fp_const(A64Ctx* c, int vd, uint64_t bits, int is32);
int a64_jit_hoist_fp_reg(const A64Ctx* c, uint64_t bits, int is32);
int a64_jit_hoist_v128_reg(const A64Ctx* c, Eir2JitV128 v);
int a64_jit_vec_const_reg(A64Ctx* c, Eir2JitV128 v, int scratch);
int a64_jit_vec_or_fp_const_reg(A64Ctx* c, Eir2Type ty, Eir2JitV128 v, int scratch);
void a64_jit_set_vec_const(A64Ctx* c, int vd, Eir2JitV128 v);
void a64_jit_load_vec_slot(A64Ctx* c, int into, unsigned slot);
void a64_jit_store_vec_slot(A64Ctx* c, unsigned slot, int from);
int a64_jit_vec_operand(A64Ctx* c, unsigned slot, int scratch);
int a64_jit_vec_result_reg(const A64Ctx* c, unsigned dst, int fallback);
void a64_jit_vec_result_store(A64Ctx* c, unsigned dst, int r);
Eir2JitV128 a64_jit_read_imm_v128(A64Ctx* c, Eir2JitCur* ci, Eir2Type ty);
Eir2JitV128 a64_jit_read_imm_vec_or_fp(A64Ctx* c, Eir2JitCur* ci, Eir2Type ty);

void a64_jit_emit_prologue_hoists(A64Ctx* c);
void a64_jit_save_live_mask(A64Ctx* c, uint64_t int_mask, uint64_t vec_mask, int c_abi);
void a64_jit_restore_live_mask(A64Ctx* c, uint64_t int_mask, uint64_t vec_mask, uint32_t skip_int, uint32_t skip_vec,
                               int c_abi);
void a64_jit_emit_single_move(A64Ctx* c, const A64PcopyOp* mv, int tmp_g, int tmp_x);
int a64_jit_emit_pcopy_moves(A64Ctx* c, const A64PcopyOp* mv, unsigned n);
int a64_jit_lower_pcopy(A64Ctx* c, A64LowerCur* lc);

/* ---- Compare & blend helpers (ember_eir2_jit_a64_cmp.c) ------------------ */

void a64_jit_load_int_src_ext(A64Ctx* c, int dst_g, const A64ScalarSrc* s, unsigned bits, int is_signed);
void a64_jit_emit_blend(A64Ctx* c, int Q, int dx, int m, int ar, int br);
int a64_jit_lower_cmp(A64Ctx* c, A64LowerCur* lc);
int a64_jit_lower_br_cmp(A64Ctx* c, A64LowerCur* lc);

/* ---- Scalar & FMT_VAL lowering (ember_eir2_jit_a64_scalar.c / _cast.c) --- */

int a64_jit_scalar_int_reg(A64Ctx* c, const A64ScalarSrc* s, int scratch, uint64_t mask);
int a64_jit_scalar_fp_reg(A64Ctx* c, const A64ScalarSrc* s, int is32, int scratch);
int a64_jit_lower_val(A64Ctx* c, A64LowerCur* lc);

void a64_jit_emit_fptoi_scalar(A64Ctx* c, int dst_g, int src_x, int is32, unsigned wbits, int is_unsigned);
int a64_jit_lower_bitcast(A64Ctx* c, A64LowerCur* lc, Eir2Type rty, Eir2Type aux, uint8_t immmask, unsigned dst);
int a64_jit_lower_scalar_cast(A64Ctx* c, Eir2Op op, Eir2Type rty, Eir2Type aux, unsigned dst, uint8_t val_flags,
                              const A64ScalarSrc* src);

/* ---- Vector & lane lowering (ember_eir2_jit_a64_vec.c / _lane.c) --------- */

int a64_jit_vec_src_reg(A64Ctx* c, const A64VecSrc* s, int scratch);
int a64_jit_lower_vec_val(A64Ctx* c, Eir2Op op, Eir2Type rty, Eir2Type aux, unsigned dst, uint8_t val_flags,
                          const A64VecSrc* src);

int a64_jit_lower_shuffle(A64Ctx* c, A64LowerCur* lc);
int a64_jit_lower_insertelt(A64Ctx* c, A64LowerCur* lc);
int a64_jit_lower_extractelt(A64Ctx* c, A64LowerCur* lc);

/* ---- Memory, control flow & dispatcher (ember_eir2_jit_a64_mem_ctrl.c) --- */

void a64_jit_emit_add_u32_imm(A64Ctx* c, int rd, int rn, uint32_t d32, int tmp);
int a64_jit_loc_dead_in_block(const A64Ctx* c, const A64LowerCur* lc, unsigned target_loc);
int a64_jit_lower_one(A64Ctx* c, A64LowerCur* lc);

/* ---- Calls, returns & math (ember_eir2_jit_a64_call.c / _math.c) --------- */

void a64_jit_emit_unary_fp_scalar(A64Ctx* c, Eir2Op op, Eir2Type rty, unsigned dst, const A64ScalarSrc* src);
void a64_jit_emit_unary_fp_vec(A64Ctx* c, Eir2Op op, Eir2Type rty, unsigned dst, const A64VecSrc* src);
void a64_jit_emit_fma_scalar(A64Ctx* c, Eir2Type rty, unsigned dst, const A64ScalarSrc* src);
void a64_jit_emit_fma_vec(A64Ctx* c, Eir2Type rty, unsigned dst, const A64VecSrc* src);
void a64_jit_emit_copysign_scalar(A64Ctx* c, Eir2Type rty, unsigned dst, const A64ScalarSrc* src);
void a64_jit_emit_copysign_vec(A64Ctx* c, Eir2Type rty, unsigned dst, const A64VecSrc* src);
int a64_jit_lower_ret(A64Ctx* c, A64LowerCur* lc);
int a64_jit_lower_call_dispatch(A64Ctx* c, A64LowerCur* lc);
int a64_jit_lower_call_math(A64Ctx* c, A64LowerCur* lc);
void a64_jit_emit_exp2_stub(A64Ctx* c);
void a64_jit_emit_sincos_stub(A64Ctx* c);
