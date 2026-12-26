#pragma once

// ember_eir_jit_x64_internal.h — internal state, register roles, and
// cross-module declarations for the EIR x86-64 JIT backend.
// /

#include "ember_eir_jit.h"
#include "ember_eir_jit_rt.h"
#include "ember_eir_x64_asm.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

// ---- Register role constants (System V AMD64) ----------------------------

#define X64_HB 15  // r15: pinned flat-memory base
#define X64_S0G 11 // r11: scratch GPR 0
#define X64_S1G 1  // rcx: scratch GPR 1 / shift count
#define X64_S2X 12 // xmm12: scratch XMM 2
#define X64_S3X 13 // xmm13: scratch XMM 3
#define X64_S0X 14 // xmm14: scratch XMM 0
#define X64_S1X 15 // xmm15: scratch XMM 1

#define X64_NINT_REG 12u
#define X64_NVEC_REG 12u

// SysV caller-saved subset of X64_INT_SLOT: indices 0(rax), 2(rdx), 3(rsi),
// 4(rdi), 6(r8), 7(r9), 8(r10). Indices 1(rbx), 5(rbp), 9(r12), 10(r13),
// 11(r14) are preserved by C callees.
#define X64_SYSV_CALLER_INT_MASK 0x1DDu
#define X64_RET_TARGET 0xffffffffu
enum {
    X64_STUB_EXP2 = 0,
    X64_STUB_SIN = 1,
    X64_STUB_COS = 2,
    X64_STUB_COUNT = 3,
};
#define X64_STUB_TARGET(id) (0xffffffffu - (uint32_t)(id))
#define X64_STUB_BIT(id) ((uint8_t)(1u << (id)))

extern const int x64_int_slot[X64_NINT_REG];
extern const uint8_t x64_fp_binop_opc[7];
extern const int x64_shift_ext[3];

// ---- Fixup & compiler context types --------------------------------------

typedef struct {
    size_t at;
    uint32_t blk;
} X64Fixup;

typedef struct {
    size_t at; // offset of rel32 field of call or tail-jmp
    uint32_t func;
} X64CallFixup;

typedef struct {
    size_t lea_at;
    size_t lea_end;
    uint32_t table_idx;
} X64IcallFixup;

typedef struct {
    size_t at;
    size_t end;
    uint32_t idx;
} X64PoolFixup;

typedef struct {
    size_t lea_at;
    size_t lea_end;
    size_t tbl_off;
    uint32_t count;
    uint32_t* targets;
} X64JTab;

#define X64_CMP_FUSE_SLOTS 256u

typedef struct {
    uint8_t kind; // 0 = none, 1 = fcmp, 2 = icmp
    uint8_t pred;
    uint8_t bits;
    uint8_t b_imm;
    unsigned a;
    unsigned b;
    uint64_t bi;
    uint32_t va;
    uint32_t vb;
} X64CmpItem;

typedef struct {
    X64CmpItem c[2];
    uint32_t def;
    uint8_t n;  // 1 = single cmp, 2 = and/or of two fcmps
    uint8_t op; // 0 = single, 1 = and, 2 = or
} X64CmpEnt;

typedef struct {
    uint32_t chain[2];
    uint8_t need;
} X64CmpDef;

typedef struct {
    X64CmpEnt* ent;
    uint64_t live[X64_CMP_FUSE_SLOTS / 64u];
    uint32_t* int_ver;
    size_t int_ver_cap;
    uint32_t* vec_ver;
    size_t vec_ver_cap;
    X64CmpDef* defs;
    uint32_t ndef;
    size_t def_cap;
    int pass;
} X64CmpFuse;

typedef struct {
    EmberArena arena;
    const EirModule* m;
    const EirCostTable* cost_table;
    uint64_t* cost_counter;
    uint32_t cur_fi;
    X64Asm a;

    // Per-function metadata & tight frame layout.
    EirFuncEntry cur_fe;
    EirSigEntry cur_sig;
    unsigned cur_n_int_p, cur_n_vec_p;
    unsigned cur_n_int_r, cur_n_vec_r;
    uint32_t nblk;
    uint32_t capblk;
    uint32_t (*bstart)[3];
    size_t* blk_code;

    int has_alloca;
    int need_xfer;
    int need_vtmp;
    int has_icall;
    int has_any_call;
    uint16_t fn_csave_int_mask;
    uint16_t fn_csave_vec_mask;

    int32_t vtmp_off;
    int32_t csave_vec_off[X64_NVEC_REG];
    int32_t vec_home_base;
    int32_t csave_int_off[X64_NINT_REG];
    int32_t int_home_base;
    int32_t alloca_save_off;
    int32_t alloca_ptr_off;
    int32_t xfer_ptr_off;
    int32_t icall_tmp_off;
    uint32_t frame_bytes;

    size_t epilogue_at;
    X64Fixup* fx;
    size_t nfx, capfx;
    X64JTab* jtabs;
    size_t njtabs, capjtabs;

    // Single-instruction EFLAGS / zext reuse windows.
    struct {
        int valid;
        unsigned bits;
        unsigned a_slot;
        int b_is_imm;
        unsigned b_slot;
        uint64_t b_imm;
    } lastcmp, lastcmp_prev;

    struct {
        int valid;
        unsigned slot;
        unsigned bits;
    } lastzext, lastzext_prev;

    X64CmpFuse cmp;

    EirJitFuncLiveness liveness;
    EirJitModuleRegalloc ra;
    const EirJitFuncRegalloc* cur_ra;
    EirJitIpra ipra;
    uint64_t cur_narrow32;
    uint32_t call_idx;

    // Module-wide tables & fixups.
    size_t* func_code;
    size_t parallel_tramp_off;
    size_t math_stub_off[X64_STUB_COUNT];
    uint8_t math_stubs_used;
    X64CallFixup* cfx;
    size_t ncfx, capcfx;
    X64IcallFixup* icfx;
    size_t nicfx, capicfx;
    EirJitPool pool;
    X64PoolFixup* pfx;
    size_t npfx, cappfx;

    char* err;
    size_t errlen;
    int failed;
} X64Ctx;

// Bundled stream cursors & per-instruction lowering state.
typedef struct {
    EirJitCur co;
    EirJitCur cr;
    EirJitCur ci;
    int emit;
    uint32_t blk;
    uint32_t cost_seg;
    int is_term;
    EirOp op;
    EirFmt fmt;
} X64LowerCur;

typedef EirJitPcopyOp X64PcopyOp;

typedef struct {
    int is_imm;
    unsigned slot;
    EirJitV128 vimm;
} X64VecSrc;

typedef struct {
    int is_imm;
    unsigned slot;
    uint64_t ival;
    uint64_t fbits;
} X64ScalarSrc;

typedef struct {
    int is_imm;
    unsigned slot;
    uint64_t ilo;
    uint64_t ihi;
} X64CallArg;

typedef struct {
    uint8_t pfx;
    uint8_t opc;
    unsigned dst;
    int commut;
} X64VecBinop;

// ---- Inline utility helpers ----------------------------------------------

static inline void x64_load_sig(const EirModule* m, uint32_t si, EirSigEntry* out) {
    memcpy(out, m->sig_table + (size_t)si * sizeof(EirSigEntry), sizeof(EirSigEntry));
}

static inline void x64_load_func(const EirModule* m, uint32_t fi, EirFuncEntry* out) {
    memcpy(out, m->ftab + (size_t)fi * sizeof(EirFuncEntry), sizeof(EirFuncEntry));
}

static inline unsigned x64_int_loc(const X64Ctx* c, unsigned slot) {
    if (c->cur_ra && slot < c->cur_ra->int_slot_count) {
        return c->cur_ra->int_loc[slot];
    }
    return slot;
}

static inline unsigned x64_vec_loc(const X64Ctx* c, unsigned slot) {
    if (c->cur_ra && slot < c->cur_ra->vec_slot_count) {
        return c->cur_ra->vec_loc[slot];
    }
    return slot;
}

static inline int32_t x64_phys_int_home_off(const X64Ctx* c, unsigned loc) {
    return c->int_home_base + (int32_t)(loc - X64_NINT_REG) * 8;
}

static inline int32_t x64_phys_vec_home_off(const X64Ctx* c, unsigned loc) {
    return c->vec_home_base + (int32_t)(loc - X64_NVEC_REG) * 16;
}

static inline int32_t x64_int_home_off(const X64Ctx* c, unsigned slot) {
    return x64_phys_int_home_off(c, x64_int_loc(c, slot));
}

static inline int32_t x64_vec_home_off(const X64Ctx* c, unsigned slot) {
    return x64_phys_vec_home_off(c, x64_vec_loc(c, slot));
}

static inline int x64_phys_int_reg(unsigned loc) {
    return (loc < X64_NINT_REG) ? x64_int_slot[loc] : -1;
}

static inline int x64_phys_vec_reg(unsigned loc) {
    return (loc < X64_NVEC_REG) ? (int)loc : -1;
}

static inline int x64_int_slot_phys(const X64Ctx* c, unsigned slot) {
    return x64_phys_int_reg(x64_int_loc(c, slot));
}

static inline int x64_vec_slot_phys(const X64Ctx* c, unsigned slot) {
    return x64_phys_vec_reg(x64_vec_loc(c, slot));
}

static inline int x64_cur_overrun(const X64LowerCur* lc) {
    return lc->co.overrun || lc->cr.overrun || lc->ci.overrun;
}

static inline uint8_t x64_sse_mem_pfx(EirType ty) {
    if (eir_type_bits(ty) == 128u) {
        return 0x00; // movups
    }
    if (ty == EIR_T_F32) {
        return 0xF3; // movss (zeroes hi 96 on load)
    }
    return 0xF2; // movsd (f64 / v2f32; zeroes hi 64 on load)
}

static inline uint64_t x64_v128_get_lane(EirJitV128 v, unsigned ebits, unsigned lane) {
    if (ebits == 64u) {
        return lane ? v.hi : v.lo;
    }
    uint64_t w = (lane < 2u) ? v.lo : v.hi;
    return (w >> (32u * (lane & 1u))) & 0xffffffffull;
}

static inline void x64_v128_put_lane(EirJitV128* v, unsigned ebits, unsigned lane, uint64_t bits) {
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

// ---- Core context & codegen helpers (ember_eir_jit_x64.c) ---------------

int x64_jit_host_has_sse41(void);
int x64_jit_host_has_avx(void);
int x64_jit_host_has_fma(void);
void x64_jit_set_avx_override(int mode);
int x64_jit_fail(X64Ctx* c, const char* msg);
int x64_jit_grow(X64Ctx* c, void** buf, size_t* cap, size_t len, size_t elem_sz, const char* what);
int x64_jit_patch_rel32(X64Ctx* c, size_t at, size_t target, size_t from, const char* what);
int x64_jit_emit_rel32_entry(X64Ctx* c, size_t target, size_t base, const char* what);
void x64_jit_add_fixup(X64Ctx* c, size_t at, uint32_t blk);
void x64_jit_add_jtab(X64Ctx* c, size_t lea_at, size_t lea_end, uint32_t count, uint32_t* targets);
void x64_jit_add_call_fixup(X64Ctx* c, size_t at, uint32_t func);
void x64_jit_add_icall_fixup(X64Ctx* c, size_t lea_at, size_t lea_end, uint32_t table_idx);
void x64_jit_sse_pool(X64Ctx* c, uint8_t pfx, uint8_t opc, int reg, EirJitV128 v);
void x64_jit_vex_pool(X64Ctx* c, uint8_t pfx, uint8_t opc, int reg, int nds, EirJitV128 v);
void x64_jit_vex_pool_imm(X64Ctx* c, X64VexOp op, int reg, int nds, EirJitV128 v, uint8_t imm);
void x64_jit_emit_branch(X64Ctx* c, int kind, uint32_t blk);
void x64_jit_emit_branch_pair(X64Ctx* c, int cc, uint32_t t, uint32_t fl, uint32_t cur);
void x64_jit_emit_trap(X64Ctx* c, uint32_t kind);
void x64_jit_emit_trap_unless(X64Ctx* c, uint8_t cc, uint32_t kind);
void x64_jit_emit_alloca_restore(X64Ctx* c);
void x64_jit_emit_rel32_table_load(X64Ctx* c, size_t* lea_at, size_t* lea_end);
void x64_jit_emit_call_abs(X64Ctx* c, void* fn);

// ---- Slot access, live masks & parallel copy (ember_eir_jit_x64_slots.c)

void x64_jit_load_int_slot(X64Ctx* c, int into, unsigned slot);
void x64_jit_load_int_slot32(X64Ctx* c, int into, unsigned slot);
void x64_jit_store_int_slot(X64Ctx* c, unsigned slot, int from);
int x64_jit_int_operand(X64Ctx* c, unsigned slot, int scratch);
int x64_jit_int_result_reg(const X64Ctx* c, unsigned dst);
void x64_jit_int_result_store(X64Ctx* c, unsigned dst, int r);
void x64_jit_zext_reg(X64Ctx* c, int r, unsigned bits);
void x64_jit_sext_reg(X64Ctx* c, int r, unsigned bits);
void x64_jit_mask_reg(X64Ctx* c, int r, unsigned bits);

void x64_jit_set_xmm_const(X64Ctx* c, int x, uint64_t bits, int is32);
void x64_jit_set_xmm_v128(X64Ctx* c, int x, EirJitV128 v);
void x64_jit_load_vec_slot(X64Ctx* c, int into, unsigned slot);
void x64_jit_store_vec_slot(X64Ctx* c, unsigned slot, int from);
int x64_jit_vec_operand(X64Ctx* c, unsigned slot, int scratch);
int x64_jit_vec_result_reg(const X64Ctx* c, unsigned dst, int fallback);
void x64_jit_vec_result_store(X64Ctx* c, unsigned dst, int r);
EirJitV128 x64_jit_read_imm_v128(X64Ctx* c, EirJitCur* ci, EirType ty);
EirJitV128 x64_jit_read_imm_vec_or_fp(X64Ctx* c, EirJitCur* ci, EirType ty);

void x64_jit_save_live_mask(X64Ctx* c, uint64_t int_mask, uint64_t vec_mask, int c_abi);
void x64_jit_restore_live_mask(X64Ctx* c, uint64_t int_mask, uint64_t vec_mask, uint16_t skip_int, uint16_t skip_vec,
                               int c_abi);

void x64_jit_emit_single_move(X64Ctx* c, const X64PcopyOp* mv, int tmp_g, int tmp_x);
int x64_jit_emit_pcopy_moves(X64Ctx* c, const X64PcopyOp* mv, unsigned n);
int x64_jit_lower_pcopy(X64Ctx* c, X64LowerCur* lc);

// ---- Scalar lowering (ember_eir_jit_x64_scalar.c & _cast.c) -------------

void x64_jit_emit_uitofp_u64(X64Ctx* c, int dst_x, int src_g, int is32);
void x64_jit_emit_fptoui_scalar(X64Ctx* c, int dst_g, int src_x, int is32, unsigned wbits);
int x64_jit_lower_bitcast(X64Ctx* c, X64LowerCur* lc, EirType rty, EirType aux, uint8_t immmask, unsigned dst);
int x64_jit_lower_scalar_misc(X64Ctx* c, EirOp op, EirType rty, EirType aux, unsigned dst, uint8_t val_flags,
                              const X64ScalarSrc* src);
int x64_jit_lower_val(X64Ctx* c, X64LowerCur* lc);

// ---- Vector & lane lowering (ember_eir_jit_x64_vec.c & _lane.c) ---------

void x64_jit_emit_extract_int_lane_reg(X64Ctx* c, int dst_g, int sx, unsigned ebits, unsigned lane);
void x64_jit_emit_sse2_insert_f32_lane(X64Ctx* c, int dst_x, int src_x, unsigned lane);
void x64_jit_emit_insert_int_lane_reg(X64Ctx* c, int dst_x, int src_g, unsigned ebits, unsigned lane);
void x64_jit_emit_insert_fp_lane_reg(X64Ctx* c, int dst_x, int src_x, unsigned ebits, unsigned lane);
void x64_jit_emit_vec_lane_step2(X64Ctx* c, unsigned lane, unsigned ebits, int sext_32);
void x64_jit_vec_binop_dst(X64Ctx* c, const X64VecBinop* op, const X64VecSrc* a, const X64VecSrc* b);
int x64_jit_lower_vec_val(X64Ctx* c, EirOp op, EirType rty, EirType aux, unsigned dst, const X64VecSrc* src);
int x64_jit_lower_shuffle(X64Ctx* c, X64LowerCur* lc);
int x64_jit_lower_insertelt(X64Ctx* c, X64LowerCur* lc);
int x64_jit_lower_extractelt(X64Ctx* c, X64LowerCur* lc);

// ---- Memory, control-flow & dispatch (ember_eir_jit_x64_mem_ctrl.c) -----

int x64_jit_lower_one(X64Ctx* c, X64LowerCur* lc);

// ---- Compare & conditional branch (ember_eir_jit_x64_cmp.c) -------------

int x64_jit_cmp_prepare_func(X64Ctx* c);
void x64_jit_cmp_block_begin(X64Ctx* c, int pass);
int x64_jit_cmp_pass0_finish(X64Ctx* c);
void x64_jit_cmp_flush(X64Ctx* c);
void x64_jit_cmp_discard(X64Ctx* c);
void x64_jit_cmp_read_int(X64Ctx* c, unsigned slot);
void x64_jit_cmp_def_int(X64Ctx* c, unsigned slot);
void x64_jit_cmp_def_vec(X64Ctx* c, unsigned slot);
static inline void x64_jit_cmp_def(X64Ctx* c, int is_vec, unsigned slot) {
    if (is_vec) {
        x64_jit_cmp_def_vec(c, slot);
    } else {
        x64_jit_cmp_def_int(c, slot);
    }
}
int x64_jit_cmp_try_combine_i1(X64Ctx* c, EirOp op, unsigned dst, unsigned s0, unsigned s1, int* out_emit);
int x64_jit_try_emit_fcmp_mask(X64Ctx* c, unsigned slot, int is32);
int x64_jit_emit_cond_cc(X64Ctx* c, unsigned slot, int scratch);
int x64_jit_lower_cmp(X64Ctx* c, X64LowerCur* lc);
int x64_jit_lower_br_cmp(X64Ctx* c, X64LowerCur* lc);

// ---- Calls & math callouts (ember_eir_jit_x64_call.c / _math.c) ---------

void x64_jit_emit_unary_fp_scalar(X64Ctx* c, EirOp op, EirType rty, unsigned dst, const X64ScalarSrc* src);
void x64_jit_emit_unary_fp_vec(X64Ctx* c, EirOp op, EirType rty, unsigned dst, const X64VecSrc* src);
void x64_jit_emit_fma_scalar(X64Ctx* c, EirType rty, unsigned dst, const X64ScalarSrc* src);
void x64_jit_emit_fma_vec(X64Ctx* c, EirType rty, unsigned dst, const X64VecSrc* src);
void x64_jit_emit_copysign_scalar(X64Ctx* c, EirType rty, unsigned dst, const X64ScalarSrc* src);
void x64_jit_emit_copysign_vec(X64Ctx* c, EirType rty, unsigned dst, const X64VecSrc* src);
int x64_jit_lower_ret(X64Ctx* c, X64LowerCur* lc);
int x64_jit_lower_call_math(X64Ctx* c, X64LowerCur* lc);
void x64_jit_emit_exp2_stub(X64Ctx* c);
void x64_jit_emit_sincos_stub(X64Ctx* c);
void x64_jit_emit_profile_segment_cost(X64Ctx* c, uint32_t blk, uint32_t seg);
int x64_jit_lower_call_dispatch(X64Ctx* c, X64LowerCur* lc);
