#pragma once

// ember_eir_jit_rt.h — ISA-independent runtime and decoder helpers shared
// by the EIR JIT backends (x86-64 and AArch64).
//
// Keeps math kernels (bit-exact with ember_eir_interp.c), CALL_RUNTIME
// intrinsic dispatchers, per-thread alloca & overflow argument/return transfer
// state, stream cursors, and switch jump-table planning in one place so the
// per-ISA files own machine codegen and nothing else.

#include "ember_arena.h"
#include "ember_eir.h"
#include "ember_eir_jit.h"
#include "ember_eir_math.h"
#include "ember_eir_stream.h"

#include <setjmp.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- Transcendental / rounding math callouts (bit-exact with interp) -----

double eir_jit_math_f64(int callee, double a, double b);
float eir_jit_math_f32(int callee, float a, float b);
double eir_jit_fma_f64(double a, double b, double c);
float eir_jit_fma_f32(float a, float b, float c);
double eir_jit_call_sin_f64(double a);
double eir_jit_call_cos_f64(double a);
#if EIR_X64_SSE41_RT
double eir_jit_call_sin_f64_sse41(double a);
double eir_jit_call_cos_f64_sse41(double a);
#endif

// ---- Extensible CALL_RUNTIME intrinsic callouts --------------------------

int32_t eir_jit_rt_host_commit(int32_t frames);
int32_t eir_jit_rt_gsm_decode(uint32_t dst_va, uint32_t src_va, int32_t src_bytes, int32_t dst_samples);
int32_t eir_jit_rt_pulsejet_decode(uint32_t dst_va, uint32_t src_va, int32_t src_bytes, int32_t dst_samples);
void eir_jit_rt_parallel_for(uint32_t table_idx, int32_t count, uint32_t ctx_va);

// ---- Internal runtime state shared between jit_rt and jit_parallel -------

struct EirParallelPool;

typedef struct {
    const EirJitModule* mod;
    uint8_t* mem;
    uint64_t mem_size;
    const volatile int* cancel_flag;
    void* runtime_ud;
    EirHostCommitFn host_commit_cb;
    EirGsmDecodeFn gsm_decode_cb;
    jmp_buf* abort_jmp;
    char* err;
    size_t errlen;
    int in_parallel_worker;
    uint32_t parallel_worker_count;
    struct EirParallelPool* parallel_pool;
    uint64_t* parallel_cost_counter;
} EirJitTlsRt;

typedef struct {
    int active;
    uint64_t saved;
} EirJitFpCtrlSave;

// Maximum per-function native stack frame (bytes). Covers EIR_MAX_SLOTS (4096
// INT + 4096 VEC ≈ 96 KiB). Frames > 4096 bytes emit 4 KiB stack probes so OS
// stack guard pages reliably catch runaway recursion without being skipped.
#define EIR_JIT_MAX_FRAME_BYTES (128u * 1024u)

typedef enum {
    EIR_TRAP_TRAP = 0,
    EIR_TRAP_UNREACHABLE,
    EIR_TRAP_ALLOCA,
    EIR_TRAP_ICALL_OOB,
} EirTrapKind;

EirJitTlsRt* eir_jit_rt_tls(void);
void eir_jit_rt_abort(const char* msg);
void eir_jit_rt_trap(uint32_t kind);
void eir_jit_rt_cancel_abort(void);
void eir_jit_rt_check_cancel(void);
const uint32_t* eir_jit_rt_cancel_armed_ptr(void);
int eir_jit_rt_tls_cancel_offset(int64_t* out_off);
void eir_jit_rt_set_tls_cancel_override(int mode);
int eir_jit_rt_tls_cancel_disabled(void);
EirJitFpCtrlSave eir_jit_rt_save_fp_ctrl(uint8_t flags);
void eir_jit_rt_restore_fp_ctrl(EirJitFpCtrlSave st);
void eir_jit_parallel_pool_destroy(struct EirParallelPool* pool);

// ---- Per-thread alloca state & overflow parameter/return transfer --------

// Per-thread [0] = alloca_sp, [1] = alloca_limit.
uint64_t* eir_jit_alloca_state(void);

// Per-thread transfer buffer used ONLY when a function passes >12 INT/VEC
// arguments or returns >12 INT/VEC values on x86-64 (or >23/>28 on a64).
// Caller fills immediately before call/tail-jump and callee drains at entry
// (and symmetrically on return), so it is re-entrant across nested calls and
// preserves O(1) stack space for arbitrary TAIL_CALL argument counts.
typedef struct {
    uint64_t lo;
    uint64_t hi;
} EirJitV128;

typedef struct {
    uint64_t i[EIR_MAX_PARAMS];
    EirJitV128 v[EIR_MAX_PARAMS];
} EirJitXfer;

EirJitXfer* eir_jit_xfer_buf(void);

// ---- Timing --------------------------------------------------------------

double eir_jit_now_ms(void);

// ---- EIR byte-stream cursor -------------------------------------------

typedef EirCur EirJitCur;

static inline void eir_jit_cur_init(EirJitCur* c, const uint8_t* base, uint32_t off, uint32_t len) {
    eir_cur_init(c, base, off, len);
}

static inline uint8_t eir_jit_cur_u8(EirJitCur* c) {
    return eir_cur_u8(c);
}

static inline uint64_t eir_jit_cur_uleb(EirJitCur* c) {
    return eir_cur_uleb(c);
}

static inline int64_t eir_jit_cur_sleb(EirJitCur* c) {
    return eir_cur_sleb(c);
}

static inline unsigned eir_jit_cur_slot(EirJitCur* cr) {
    return eir_cur_slot(cr);
}

static inline void eir_jit_read_immmask(EirJitCur* co, unsigned count, int has_imm, uint8_t mask[8]) {
    eir_cur_read_immmask(co, count, has_imm, mask);
}

static inline int eir_jit_mask_bit(const uint8_t mask[8], unsigned i) {
    return eir_mask_bit(mask, i);
}

static inline uint64_t eir_jit_width_mask(unsigned bits) {
    return bits >= 64u ? ~UINT64_C(0) : ((UINT64_C(1) << bits) - 1u);
}

static inline uint64_t eir_jit_sext_u64(uint64_t v, unsigned bits) {
    if (bits == 0u || bits >= 64u) {
        return v;
    }
    uint64_t sign = UINT64_C(1) << (bits - 1u);
    return ((v & ((sign << 1) - 1u)) ^ sign) - sign;
}

static inline int eir_jit_is_f64_pm_one(uint64_t fbits) {
    return (fbits & UINT64_C(0x7fffffffffffffff)) == UINT64_C(0x3ff0000000000000);
}

// Capability flags for CALL_MATH ops lowered inline without a C-ABI call.
#define EIR_JIT_MATH_INLINE_BASIC 0x01u      // sqrt, fabs (nsrc == 1)
#define EIR_JIT_MATH_INLINE_ROUND 0x02u      // floor, ceil, trunc, rint, nearbyint (nsrc == 1)
#define EIR_JIT_MATH_INLINE_ROUND_AWAY 0x04u // round (nsrc == 1; A64 FRINTA)
#define EIR_JIT_MATH_INLINE_FMOD1 0x08u      // fmod.f64(x, +-1.0)
#define EIR_JIT_MATH_INLINE_EXP2_F64 0x10u   // scalar exp2.f64 via zero-clobber JIT stub
#define EIR_JIT_MATH_INLINE_SINCOS_F64 0x20u // scalar sin/cos.f64 via zero-clobber JIT stub

static inline uint64_t eir_jit_f64_to_u64(double v) {
    uint64_t bits = 0;
    memcpy(&bits, &v, sizeof(bits));
    return bits;
}

static inline int eir_jit_f64_pool_is_pm_one(const EirModule* m, uint64_t idx) {
    if (!m || idx >= m->f64_count) {
        return 0;
    }
    return eir_jit_is_f64_pm_one(eir_jit_f64_to_u64(m->f64_pool[idx]));
}

static inline int eir_jit_call_math_is_inlined(uint8_t caps, uint8_t callee, EirType rty, unsigned nsrc,
                                                int arg1_is_f64_pm_one) {
    if (callee >= EIR_MATH_COUNT) {
        return 0;
    }
    if (callee == EIR_MATH_FMOD && rty == EIR_T_F64 && nsrc == 2u) {
        return (caps & EIR_JIT_MATH_INLINE_FMOD1) != 0 && arg1_is_f64_pm_one;
    }
    if (nsrc != 1u) {
        return 0;
    }
    static const uint8_t k_f64_stub_cap[EIR_MATH_COUNT] = {
        [EIR_MATH_EXP2] = EIR_JIT_MATH_INLINE_EXP2_F64,
        [EIR_MATH_SIN] = EIR_JIT_MATH_INLINE_SINCOS_F64,
        [EIR_MATH_COS] = EIR_JIT_MATH_INLINE_SINCOS_F64,
    };
    if (rty == EIR_T_F64 && (caps & k_f64_stub_cap[callee]) != 0) {
        return 1;
    }
    static const uint8_t k_unary_cap[EIR_MATH_COUNT] = {
        [EIR_MATH_SQRT] = EIR_JIT_MATH_INLINE_BASIC,  [EIR_MATH_FABS] = EIR_JIT_MATH_INLINE_BASIC,
        [EIR_MATH_FLOOR] = EIR_JIT_MATH_INLINE_ROUND, [EIR_MATH_CEIL] = EIR_JIT_MATH_INLINE_ROUND,
        [EIR_MATH_TRUNC] = EIR_JIT_MATH_INLINE_ROUND, [EIR_MATH_NEARBYINT] = EIR_JIT_MATH_INLINE_ROUND,
        [EIR_MATH_RINT] = EIR_JIT_MATH_INLINE_ROUND,  [EIR_MATH_ROUND] = EIR_JIT_MATH_INLINE_ROUND_AWAY,
    };
    return (caps & k_unary_cap[callee]) != 0;
}

// Even/odd degree-13 Horner coefficient pairs matching eir_inline_exp2 in ember_eir_math.h.
static inline void eir_jit_exp2_coeff_pair(unsigned i, EirJitV128* out) {
    static const double k_even[7] = {
        2.5678435993488196e-11, 7.0549116208011209e-09, 1.3215439195445939e-06, 1.5403530393381606e-04,
        9.6181291076284769e-03, 2.4022650695910069e-01, 1.0,
    };
    static const double k_odd[7] = {
        1.3691488853904124e-12, 4.4455382718708101e-10, 1.0178086009239696e-07, 1.5252733804059841e-05,
        1.3333558146428443e-03, 5.5504108664821580e-02, 6.9314718055994529e-01,
    };
    out->lo = eir_jit_f64_to_u64(k_even[i]);
    out->hi = eir_jit_f64_to_u64(k_odd[i]);
}

// Degree-19 Estrin Taylor sin(x) constants matching eir_inline_sin_body in ember_eir_math.h.
enum {
    EIR_SIN_C_INV_2PI = 0,
    EIR_SIN_C_TWO_PI_HI,
    EIR_SIN_C_TWO_PI_LO,
    EIR_SIN_C_HALF_PI,
    EIR_SIN_C_NEG_HALF_PI,
    EIR_SIN_C_PI,
    EIR_SIN_C_NEG_PI,
    EIR_SIN_C_C8,
    EIR_SIN_C_C9,
};

static inline uint64_t eir_jit_sin_scalar_const(unsigned id) {
    static const double k_sc[9] = {
        1.0 / (2.0 * 3.14159265358979323846),
        6.283185307179586,
        2.4492935982947064e-16,
        1.5707963267948966,
        -1.5707963267948966,
        3.14159265358979323846,
        -3.14159265358979323846,
        2.8114572543455206e-15,
        -8.2206352466243297e-18,
    };
    return eir_jit_f64_to_u64(k_sc[id]);
}

// Paired Estrin coefficients: 0={c1,c5}, 1={c0,c4}, 2={c3,c7}, 3={c2,c6}.
static inline void eir_jit_sin_coeff_pair(unsigned i, EirJitV128* out) {
    static const double k_lo[4] = {
        -1.6666666666666666e-01,
        1.0,
        -1.9841269841269841e-04,
        8.3333333333333332e-03,
    };
    static const double k_hi[4] = {
        -2.5052108385441718e-08,
        2.7557319223985893e-06,
        -7.6471637318198165e-13,
        1.6059043836821613e-10,
    };
    out->lo = eir_jit_f64_to_u64(k_lo[i]);
    out->hi = eir_jit_f64_to_u64(k_hi[i]);
}

static inline int eir_jit_vec_imm_splat_u64(EirJitV128 v, unsigned ebits, uint64_t* out) {
    if (ebits == 64u) {
        if (v.lo != v.hi) {
            return 0;
        }
        *out = v.lo;
        return 1;
    }
    uint32_t lane0 = (uint32_t)v.lo;
    if ((uint32_t)(v.lo >> 32) != lane0 || (uint32_t)v.hi != lane0 || (uint32_t)(v.hi >> 32) != lane0) {
        return 0;
    }
    *out = lane0;
    return 1;
}

// ---- Open-addressed constant pool intern table ---------------------------

typedef struct {
    EirJitV128* entries;
    size_t count;
    size_t cap;
    uint32_t* ht; // stores (idx + 1); 0 = empty
    size_t ht_cap;
} EirJitPool;

int eir_jit_pool_intern(EirJitPool* p, EirJitV128 v, uint32_t* out_idx);
void eir_jit_pool_free(EirJitPool* p);
int eir_jit_ensure_blk_tables(uint32_t (**bstart)[3], size_t** blk_code, uint32_t* capblk, uint32_t nblk);

// ---- PCOPY topological & cycle-peeling scheduler -------------------------

typedef struct {
    int is_vec;
    EirType ty;
    unsigned dst;
    int src_is_imm;
    unsigned src;
    uint64_t imm_lo;
    uint64_t imm_hi;
} EirJitPcopyOp;

typedef struct {
    void (*emit_move)(void* ctx, const EirJitPcopyOp* mv, int scratch_pair);
    void (*save_head)(void* ctx, int is_vec, unsigned slot);
    void (*store_head)(void* ctx, const EirJitPcopyOp* mv);
} EirJitPcopyOps;

int eir_jit_schedule_pcopy(const EirJitPcopyOp* mv, unsigned n, unsigned min_int_slots, unsigned min_vec_slots,
                            const EirJitPcopyOps* ops, void* ctx);

// ---- Switch jump-table & binary-search planning --------------------------

#define EIR_JIT_JTAB_MAX_CASES 512u

typedef struct {
    uint64_t cval;
    uint32_t tgt;
} EirJitSwitchCase;

void eir_jit_switch_decode_cases(EirJitCur* ci, uint64_t ncases, uint64_t mask, EirJitSwitchCase* cases);
int eir_jit_switch_dense_span(const EirJitSwitchCase* cases, uint64_t ncases, uint64_t* out_min, uint32_t* out_span);
void eir_jit_switch_fill_targets(uint32_t* targets, uint32_t span, uint32_t def, const EirJitSwitchCase* cases,
                                  uint64_t ncases, uint64_t min_v);
uint32_t eir_jit_switch_sort_dedup(const EirJitSwitchCase* in, uint32_t ncases, EirJitSwitchCase* out);

// ---- CFG dominators & natural loop weights (ember_eir_jit_cfg.c) --------

typedef struct {
    uint32_t edge_start;
    uint32_t edge_count;
} EirJitCfgBlock;

int eir_jit_compute_loop_weights(const EirJitCfgBlock* blocks, uint32_t bb_count, const uint32_t* edges,
                                  size_t edge_len, uint32_t* out_weights);
int eir_jit_compute_loop_weights_arena(const EirJitCfgBlock* blocks, uint32_t bb_count, const uint32_t* edges,
                                        size_t edge_len, uint32_t* out_weights, EmberArena* scratch);
int eir_jit_compute_postorder(const EirJitCfgBlock* nodes, uint32_t node_count, const uint32_t* edges,
                               uint32_t entry_node, uint32_t* out_order);
int eir_jit_compute_postorder_arena(const EirJitCfgBlock* nodes, uint32_t node_count, const uint32_t* edges,
                                     uint32_t entry_node, uint32_t* out_order, EmberArena* scratch);

// ---- Per-function call-site liveness (ember_eir_jit_liveness.c) ---------

typedef struct {
    uint64_t int_mask;
    uint64_t vec_mask;
} EirJitCallLive;

typedef struct {
    EirJitCallLive* calls;
    size_t count;
    size_t cap;
} EirJitFuncLiveness;

// ---- ISA-specific JIT register allocation (ember_eir_jit_regalloc.c) ----

typedef struct {
    unsigned nint_reg;               // hardware INT reg count (12 on x64, 24 on a64)
    unsigned nvec_reg;               // hardware VEC reg count (12 on x64, 28 on a64)
    uint64_t c_call_int_mask;        // HW INT regs clobbered by a C ABI call
    uint64_t c_call_vec_scalar_mask; // HW VEC regs clobbered by a C ABI call for scalar f32/f64
    uint64_t c_call_vec_full_mask;   // HW VEC regs clobbered by a C ABI call for 128-bit/v2f32
    uint8_t inline_math_caps;        // EIR_JIT_MATH_INLINE_* bitmask
} EirJitRegallocAbi;

typedef struct {
    uint16_t* int_loc;            // [int_slot_count]: < nint_reg = HW reg, >= nint_reg = spill home
    uint16_t* vec_loc;            // [vec_slot_count]: < nvec_reg = HW reg, >= nvec_reg = spill home
    uint8_t* vec_spill_is_scalar; // [vec_spill_count]: 1 iff spill slot only holds scalar f32/f64
    uint32_t int_slot_count;
    uint32_t vec_slot_count;
    uint32_t int_spill_count;
    uint32_t vec_spill_count;
    uint64_t used_hw_int_mask;   // HW INT regs assigned to virtual slots
    uint64_t used_hw_vec_mask;   // HW VEC regs assigned to virtual slots
    uint64_t scalar_vec_hw_mask; // HW VEC regs that ONLY hold scalar f32/f64
    uint32_t* bb_weights;        // [bb_count]: natural loop weights (shared with LICM)
    uint32_t bb_count;
    // Single-decode summaries shared with x64 narrow32, IPRA, and post-RA liveness.
    uint64_t narrow32_int_mask; // function-wide narrow32 mask
    uint64_t* bb_narrow32_in;   // [bb_count]: per-block entry narrow32 mask
    uint64_t ipra_int_local;    // local HW INT clobber mask (excluding C-call mask)
    uint64_t ipra_vec_local;    // local HW VEC clobber mask (excluding C-call mask)
    uint8_t ipra_need_c_call;   // 1 iff function performs a C-ABI call / alloca / xfer
    uint8_t call_live_ready;    // 1 iff call_live[] holds exact post-RA physical masks
    uint8_t call_live_nint;     // nint_reg used to materialize call_live[]
    uint8_t call_live_nvec;     // nvec_reg used to materialize call_live[]
    EirJitCallLive* call_live; // [call_live_count]: post-RA physical live masks
    uint32_t call_live_count;
} EirJitFuncRegalloc;

typedef struct {
    EmberArena arena;
    EirJitFuncRegalloc* funcs;
    uint32_t* call_order;      // [func_count]: bottom-up call-graph order (shared with IPRA)
    EirJitCfgBlock* cg_nodes; // [func_count]: module call graph (including tail calls)
    uint32_t* cg_edges;        // flat call-graph targets (shared with IPRA)
    uint32_t func_count;
    unsigned nint_reg;
    unsigned nvec_reg;
    uint8_t inline_math_caps;
} EirJitModuleRegalloc;

int eir_jit_compute_regalloc(const EirModule* m, const EirJitRegallocAbi* abi, EirJitModuleRegalloc* out);
void eir_jit_regalloc_free(EirJitModuleRegalloc* ra);

int eir_jit_compute_call_liveness(const EirModule* m, uint32_t fi, const EirJitFuncRegalloc* ra, unsigned nint_reg,
                                   unsigned nvec_reg, EirJitFuncLiveness* out);
int eir_jit_resolve_call_liveness(const EirModule* m, uint32_t fi, const EirJitFuncRegalloc* ra, unsigned nint_reg,
                                   unsigned nvec_reg, EirJitFuncLiveness* out);
void eir_jit_func_liveness_free(EirJitFuncLiveness* lv);

// ---- Whole-module IPRA clobber masks (ember_eir_jit_ipra.c) -------------

typedef struct {
    unsigned nint_reg;               // hardware INT slot count (12 on x64, 24 on a64)
    unsigned nvec_reg;               // hardware VEC slot count (12 on x64, 28 on a64)
    uint64_t c_call_int_mask;        // INT hardware slots clobbered by a C ABI call
    uint64_t c_call_vec_mask;        // VEC hardware slots clobbered by a C ABI call (128-bit)
    uint64_t c_call_vec_scalar_mask; // VEC hardware slots clobbered by a C ABI call (scalar 64-bit)
    uint8_t inline_math_caps;        // EIR_JIT_MATH_INLINE_* bitmask
} EirJitIpraAbi;

typedef struct {
    uint64_t int_clobber;
    uint64_t vec_clobber;
    uint64_t vec_scalar_clobber;
} EirJitFuncClobber;

typedef struct {
    EirJitFuncClobber* funcs;
    uint32_t func_count;
} EirJitIpra;

int eir_jit_compute_ipra(const EirModule* m, const EirJitIpraAbi* abi, const EirJitModuleRegalloc* ra,
                          const EirJitFuncClobber* extra_clobbers, EirJitIpra* out);
void eir_jit_ipra_free(EirJitIpra* ipra);
void eir_jit_ipra_icall_clobber(const EirModule* m, const EirJitIpra* ipra, uint32_t table_idx, uint64_t* out_int,
                                 uint64_t* out_vec, uint64_t* out_vec_scalar);

// ---- Per-point 32-bit base narrowing helpers (regalloc scan & x64 emit) --

static inline void eir_jit_note_narrow32_def(EirType ty, unsigned slot, uint64_t* iset, uint64_t* iclr) {
    if (slot >= 64u || eir_type_class(ty) != EIR_RC_INT) {
        return;
    }
    uint64_t bit = UINT64_C(1) << slot;
    if (ty == EIR_T_I64) {
        *iclr |= bit;
    } else {
        *iset |= bit;
    }
}

static inline uint64_t eir_jit_narrow32_step(uint64_t mask, uint64_t iset, uint64_t iclr) {
    return (mask | iset) & ~iclr;
}

// ---- Loop-scoped LICM (ember_eir_jit_licm.c) ----------------------------

#define EIR_JIT_MAX_HOIST_PAGES 8u
#define EIR_JIT_MAX_HOIST_INT 16u
#define EIR_JIT_MAX_HOIST_FP 16u
#define EIR_JIT_MAX_HOIST_V128 16u

typedef struct {
    uint32_t page_va; // 4 KiB-aligned guest VA (va & ~0xfffu), >= 4096
    uint8_t slot;     // assigned free hardware INT slot (< nint_reg)
} EirJitHoistPage;

typedef struct {
    uint64_t val; // exact 64-bit integer value materialized into hardware INT slot
    uint8_t slot; // assigned free hardware INT slot (< nint_reg)
} EirJitHoistInt;

typedef struct {
    uint64_t fbits; // raw f32 (low 32 bits) or f64 bits
    uint8_t is_f32; // 1 = f32, 0 = f64
    uint8_t slot;   // assigned free hardware VEC slot (< nvec_reg)
} EirJitHoistFp;

typedef struct {
    EirJitV128 val; // exact 128-bit value materialized into hardware VEC slot
    uint8_t slot;    // assigned free hardware VEC slot (< nvec_reg)
} EirJitHoistV128;

typedef struct {
    uint64_t narrow32_int_mask; // bit s = 1 iff virtual INT slot s is proven 32-bit zero-extended
    uint64_t hoist_int_mask;    // free hardware INT slots claimed for hoisted pages & int consts
    uint64_t hoist_vec_mask;    // free hardware VEC slots claimed for hoisted FP & v128 consts
    uint64_t hoist_v128_mask;   // subset of hoist_vec_mask holding 128-bit v128 consts (non-scalar)
    EirJitHoistPage pages[EIR_JIT_MAX_HOIST_PAGES];
    uint32_t page_count;
    EirJitHoistInt ints[EIR_JIT_MAX_HOIST_INT];
    uint32_t int_count;
    EirJitHoistFp fps[EIR_JIT_MAX_HOIST_FP];
    uint32_t fp_count;
    EirJitHoistV128 v128s[EIR_JIT_MAX_HOIST_V128];
    uint32_t v128_count;
} EirJitFuncLicm;

typedef struct {
    unsigned nint_reg;
    unsigned nvec_reg;
    uint64_t c_call_int_mask;
    uint64_t c_call_vec_scalar_mask;
    int hoist_pages;
    int hoist_fps;
    uint8_t inline_math_caps; // EIR_JIT_MATH_INLINE_* bitmask
    uint8_t hoist_ints;       // hoist non-encodable integer constants into free INT regs
    uint8_t hoist_v128;       // hoist non-zero v128 constants into free VEC regs
} EirJitLicmAbi;

int eir_jit_compute_licm(const EirModule* m, uint32_t fi, const EirJitLicmAbi* abi, const EirJitFuncRegalloc* ra,
                          EirJitFuncLicm* out);
int eir_jit_compute_licm_arena(const EirModule* m, uint32_t fi, const EirJitLicmAbi* abi, const EirJitFuncRegalloc* ra,
                                EirJitFuncLicm* out, EmberArena* scratch);

// Finalize a compiled JIT module: bind the profile exclusivity guard when
// `cost_table && cost_counter`, record `compile_ms`, and free `out` on OOM.
int eir_jit_finalize_profiled_module(EirJitModule* out, const EirCostTable* cost_table, uint64_t* cost_counter,
                                     double start_ms, char* err, size_t errlen);

#ifdef __cplusplus
}
#endif
