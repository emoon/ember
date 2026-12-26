#pragma once

// ember_eir_interp_internal.h — internal types, inline bit/vector helpers,
// and cross-TU declarations for the EIR C reference interpreter.
// /

#include "ember_arena.h"
#include "ember_eir_interp.h"
#include "ember_eir_stream.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64)
#define EIR_HOST_X64 1
#define EIR_HOST_A64 0
#elif defined(__aarch64__) || defined(_M_ARM64)
#define EIR_HOST_X64 0
#define EIR_HOST_A64 1
#else
#define EIR_HOST_X64 0
#define EIR_HOST_A64 0
#endif

#define EIR_POISON_U64 UINT64_C(0xDEADBEEFCAFEBABE)
#define EIR_DEFAULT_MAX_DEPTH 256u
#define EIR_DEFAULT_INSTR_LIMIT (UINT64_C(1) << 40)

typedef struct {
    uint64_t lo;
    uint64_t hi;
} V128;

typedef struct {
    uint64_t i;
    V128 v;
} EirVal;

typedef struct {
    uint64_t* i;
    V128* v;
    uint16_t int_cap;
    uint16_t vec_cap;
    uint16_t int_cnt;
    uint16_t vec_cnt;
} EirFrame;

typedef struct {
    uint32_t (*bstart)[3];
    uint32_t nblk;
    int built;
} EirFnBlocks;

typedef struct {
    uint64_t i[EIR_MAX_RETURNS];
    V128 v[EIR_MAX_RETURNS];
} RetVals;

typedef struct {
    int is_tail;
    uint32_t target_fi;
    uint64_t arg_i[EIR_MAX_PARAMS];
    V128 arg_v[EIR_MAX_PARAMS];
    unsigned n_int_p;
    unsigned n_vec_p;
} TailTransfer;

typedef struct {
    const uint64_t* i;
    unsigned n_i;
    const V128* v;
    unsigned n_v;
} EirCallArgs;

typedef struct {
    EmberArena* block_arena;
    EirFnBlocks* fb;
    char* err;
    size_t errlen;
} EirRunEnv;

typedef struct {
    const EirModule* m;
    const EirSigEntry* cur_sig;
    EirCur co;
    EirCur cr;
    EirCur ci;
    int exec;
    int ftz;
    EirExecCtx* ctx;
    EirFrame* F;
    RetVals* out_rets;
    TailTransfer* tail_out;
    int* out_next;
    uint32_t cost_fi;
    uint32_t cost_bb;
    uint32_t cost_seg;
    EmberArena* block_arena;
    EirFnBlocks* fb;
    char* err;
    size_t errlen;
} EirStepCtx;

typedef struct {
    EirOp op;
    EirType rty;
    EirType aux;
    unsigned nsrc;
    unsigned dst;
    const EirVal* ops;
} EirValEvalReq;

// ---- Inline cursor & bit/vector helpers ----------------------------------

static inline void cur_init(EirCur* c, const uint8_t* base, uint32_t off, uint32_t len) {
    eir_cur_init(c, base, off, len);
}

static inline uint8_t cur_u8(EirCur* c) {
    return eir_cur_u8(c);
}

static inline uint64_t cur_uleb(EirCur* c) {
    return eir_cur_uleb(c);
}

static inline int64_t cur_sleb(EirCur* c) {
    return eir_cur_sleb(c);
}

static inline unsigned cur_slot(EirCur* cr) {
    return eir_cur_slot(cr);
}

static inline void read_immmask(EirCur* co, unsigned count, int has_imm, uint8_t mask[8]) {
    eir_cur_read_immmask(co, count, has_imm, mask);
}

static inline int step_streams_overrun(const EirStepCtx* s) {
    return s->co.overrun || s->cr.overrun || s->ci.overrun;
}

static inline int mask_bit(const uint8_t mask[8], unsigned i) {
    return eir_mask_bit(mask, i);
}

static inline uint64_t width_mask(unsigned bits) {
    return bits >= 64u ? ~UINT64_C(0) : ((UINT64_C(1) << bits) - 1u);
}

static inline uint64_t zext_to(uint64_t v, EirType t) {
    return v & width_mask(eir_type_bits(t));
}

static inline uint64_t v128_lane(V128 v, unsigned elem_bits, unsigned lane) {
    uint64_t word;
    if (elem_bits == 64u) {
        return lane ? v.hi : v.lo;
    }
    word = (lane < 2u) ? v.lo : v.hi;
    return (word >> (32u * (lane & 1u))) & UINT64_C(0xffffffff);
}

static inline void v128_set_lane(V128* v, unsigned elem_bits, unsigned lane, uint64_t bits) {
    uint64_t* word;
    unsigned sh;
    if (elem_bits == 64u) {
        if (lane) {
            v->hi = bits;
        } else {
            v->lo = bits;
        }
        return;
    }
    word = (lane < 2u) ? &v->lo : &v->hi;
    sh = 32u * (lane & 1u);
    *word = (*word & ~(UINT64_C(0xffffffff) << sh)) | ((bits & UINT64_C(0xffffffff)) << sh);
}

static inline float bits_to_f32(uint32_t b) {
    float f;
    memcpy(&f, &b, 4);
    return f;
}

static inline uint32_t f32_to_bits(float f) {
    uint32_t b;
    memcpy(&b, &f, 4);
    return b;
}

static inline double bits_to_f64(uint64_t b) {
    double d;
    memcpy(&d, &b, 8);
    return d;
}

static inline uint64_t f64_to_bits(double d) {
    uint64_t b;
    memcpy(&b, &d, 8);
    return b;
}

static inline V128 v128_from_f32(float f) {
    V128 v = { (uint64_t)f32_to_bits(f), 0 };
    return v;
}

static inline V128 v128_from_f64(double d) {
    V128 v = { f64_to_bits(d), 0 };
    return v;
}

static inline float v128_lane_f32(V128 v, unsigned lane) {
    return bits_to_f32((uint32_t)v128_lane(v, 32u, lane));
}

static inline double v128_lane_f64(V128 v, unsigned lane) {
    return bits_to_f64(v128_lane(v, 64u, lane));
}

static inline void v128_set_lane_f32(V128* v, unsigned lane, float f) {
    v128_set_lane(v, 32u, lane, (uint64_t)f32_to_bits(f));
}

static inline void v128_set_lane_f64(V128* v, unsigned lane, double d) {
    v128_set_lane(v, 64u, lane, f64_to_bits(d));
}

static inline int mem_ok(const EirExecCtx* ctx, uint64_t addr, uint64_t n) {
    return addr + n <= ctx->mem_size && addr + n >= addr;
}

static inline unsigned type_mem_bytes(EirType t) {
    unsigned nb = eir_type_bits(t) / 8u;
    return nb ? nb : 1u; // i1 occupies 1 byte
}

static inline void load_sig(const EirModule* m, uint32_t si, EirSigEntry* out) {
    memcpy(out, m->sig_table + (size_t)si * sizeof(EirSigEntry), sizeof(EirSigEntry));
}

static inline void load_func(const EirModule* m, uint32_t fi, EirFuncEntry* out) {
    memcpy(out, m->ftab + (size_t)fi * sizeof(EirFuncEntry), sizeof(EirFuncEntry));
}

// ---- Core error & function execution (ember_eir_interp.c) ---------------

int eir_ifail(char* err, size_t errlen, const char* msg);
int eir_ifailf(char* err, size_t errlen, const char* fmt, ...);
int eir_interp_run_function(const EirModule* m, uint32_t fi, EirExecCtx* ctx, const EirCallArgs* args,
                             RetVals* out_rets, EirRunEnv* env);

// ---- Math, cmp, and FMT_VAL evaluators (ember_eir_interp_math.c) --------

double eir_interp_math_f64(uint8_t callee, double a, double b, int ftz);
float eir_interp_math_f32(uint8_t callee, float a, float b, int ftz);
int eir_interp_eval_icmp(uint8_t pred, uint64_t a, uint64_t b, EirType oty);
int eir_interp_eval_fcmp_f64(uint8_t pred, double a, double b, int ftz);
int eir_interp_eval_fcmp_f32(uint8_t pred, float a, float b, int ftz);
int eir_interp_eval_scalar_cmp(int is_fcmp, EirType oty, uint8_t pred, EirVal lhs, EirVal rhs, int ftz);
int eir_interp_exec_val(EirStepCtx* s, const EirValEvalReq* req);

// ---- Stream decode & instruction dispatch (ember_eir_interp_ops.c) ------

EirVal eir_val_read_typed_imm(const EirModule* m, EirCur* ci, EirType ty);
int eir_val_check_slot(const EirStepCtx* s, EirRegClass cls, unsigned slot, const char* what);
int eir_val_read_typed_slot(const EirStepCtx* s, EirType ty, unsigned slot, int mask_int, EirVal* out, const char* what);
int eir_val_decode_typed_operand(EirStepCtx* s, EirType ty, int is_imm, int mask_int, EirVal* out, const char* what);
int eir_interp_step(EirStepCtx* s);

// ---- Call handlers (ember_eir_interp_call.c) ----------------------------

int eir_interp_step_call_math(EirStepCtx* s);
int eir_interp_step_call_runtime(EirStepCtx* s);
int eir_interp_step_call_sig(EirStepCtx* s, int is_tail, int is_indirect);
