#pragma once

// ember_eir2_interp_internal.h — internal types, inline bit/vector helpers,
// and cross-TU declarations for the EIR v2 C reference interpreter.
// /

#include "ember_eir2_interp.h"
#include "ember_eir2_stream.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64)
#define EIR2_HOST_X64 1
#define EIR2_HOST_A64 0
#elif defined(__aarch64__) || defined(_M_ARM64)
#define EIR2_HOST_X64 0
#define EIR2_HOST_A64 1
#else
#define EIR2_HOST_X64 0
#define EIR2_HOST_A64 0
#endif

#define EIR2_POISON_U64 UINT64_C(0xDEADBEEFCAFEBABE)
#define EIR2_DEFAULT_MAX_DEPTH 256u
#define EIR2_DEFAULT_INSTR_LIMIT (UINT64_C(1) << 40)

typedef Eir2Cur Cur2;

typedef struct {
    uint64_t lo;
    uint64_t hi;
} V128;

typedef struct {
    uint64_t i;
    V128 v;
} Eir2Val;

typedef struct {
    uint64_t* i;
    V128* v;
    uint16_t int_cap;
    uint16_t vec_cap;
    uint16_t int_cnt;
    uint16_t vec_cnt;
} Eir2Frame;

typedef struct {
    uint32_t (*bstart)[3];
    uint32_t nblk;
    int built;
} FnBlocks2;

typedef struct {
    uint64_t i[EIR2_MAX_RETURNS];
    V128 v[EIR2_MAX_RETURNS];
} RetVals;

typedef struct {
    int is_tail;
    uint32_t target_fi;
    uint64_t arg_i[EIR2_MAX_PARAMS];
    V128 arg_v[EIR2_MAX_PARAMS];
    unsigned n_int_p;
    unsigned n_vec_p;
} TailTransfer;

typedef struct {
    const uint64_t* i;
    unsigned n_i;
    const V128* v;
    unsigned n_v;
} Eir2CallArgs;

typedef struct {
    FnBlocks2* fb;
    char* err;
    size_t errlen;
} Eir2RunEnv;

typedef struct {
    const Eir2Module* m;
    const Eir2SigEntry* cur_sig;
    Cur2 co;
    Cur2 cr;
    Cur2 ci;
    int exec;
    int ftz;
    Eir2ExecCtx* ctx;
    Eir2Frame* F;
    RetVals* out_rets;
    TailTransfer* tail_out;
    int* out_next;
    FnBlocks2* fb;
    char* err;
    size_t errlen;
} Eir2StepCtx;

typedef struct {
    Eir2Op op;
    Eir2Type rty;
    Eir2Type aux;
    unsigned nsrc;
    unsigned dst;
    const Eir2Val* ops;
} Eir2ValEvalReq;

/* ---- Inline cursor & bit/vector helpers ---------------------------------- */

static inline void cur_init(Cur2* c, const uint8_t* base, uint32_t off, uint32_t len) {
    eir2_cur_init(c, base, off, len);
}

static inline uint8_t cur_u8(Cur2* c) {
    return eir2_cur_u8(c);
}

static inline uint64_t cur_uleb(Cur2* c) {
    return eir2_cur_uleb(c);
}

static inline int64_t cur_sleb(Cur2* c) {
    return eir2_cur_sleb(c);
}

static inline unsigned cur_slot(Cur2* cr) {
    return eir2_cur_slot(cr);
}

static inline void read_immmask(Cur2* co, unsigned count, int has_imm, uint8_t mask[8]) {
    eir2_cur_read_immmask(co, count, has_imm, mask);
}

static inline int step_streams_overrun(const Eir2StepCtx* s) {
    return s->co.overrun || s->cr.overrun || s->ci.overrun;
}

static inline int mask_bit(const uint8_t mask[8], unsigned i) {
    return eir2_mask_bit(mask, i);
}

static inline uint64_t width_mask(unsigned bits) {
    return bits >= 64u ? ~UINT64_C(0) : ((UINT64_C(1) << bits) - 1u);
}

static inline uint64_t zext_to(uint64_t v, Eir2Type t) {
    return v & width_mask(eir2_type_bits(t));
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

static inline int mem_ok(const Eir2ExecCtx* ctx, uint64_t addr, uint64_t n) {
    return addr + n <= ctx->mem_size && addr + n >= addr;
}

static inline unsigned type_mem_bytes(Eir2Type t) {
    unsigned nb = eir2_type_bits(t) / 8u;
    return nb ? nb : 1u; /* i1 occupies 1 byte */
}

static inline void load_sig(const Eir2Module* m, uint32_t si, Eir2SigEntry* out) {
    memcpy(out, m->sig_table + (size_t)si * sizeof(Eir2SigEntry), sizeof(Eir2SigEntry));
}

static inline void load_func(const Eir2Module* m, uint32_t fi, Eir2FuncEntry* out) {
    memcpy(out, m->ftab + (size_t)fi * sizeof(Eir2FuncEntry), sizeof(Eir2FuncEntry));
}

/* ---- Core error & function execution (ember_eir2_interp.c) --------------- */

int eir2_ifail(char* err, size_t errlen, const char* msg);
int eir2_ifailf(char* err, size_t errlen, const char* fmt, ...);
int eir2_interp_run_function(const Eir2Module* m, uint32_t fi, Eir2ExecCtx* ctx, const Eir2CallArgs* args,
                             RetVals* out_rets, Eir2RunEnv* env);

/* ---- Math, cmp, and FMT_VAL evaluators (ember_eir2_interp_math.c) -------- */

double eir2_interp_math_f64(uint8_t callee, double a, double b, int ftz);
float eir2_interp_math_f32(uint8_t callee, float a, float b, int ftz);
int eir2_interp_eval_icmp(uint8_t pred, uint64_t a, uint64_t b, Eir2Type oty);
int eir2_interp_eval_fcmp_f64(uint8_t pred, double a, double b, int ftz);
int eir2_interp_eval_fcmp_f32(uint8_t pred, float a, float b, int ftz);
int eir2_interp_eval_scalar_cmp(int is_fcmp, Eir2Type oty, uint8_t pred, Eir2Val lhs, Eir2Val rhs, int ftz);
int eir2_interp_exec_val(Eir2StepCtx* s, const Eir2ValEvalReq* req);

/* ---- Stream decode & instruction dispatch (ember_eir2_interp_ops.c) ------ */

Eir2Val eir2_val_read_typed_imm(const Eir2Module* m, Cur2* ci, Eir2Type ty);
int eir2_val_check_slot(const Eir2StepCtx* s, Eir2RegClass cls, unsigned slot, const char* what);
int eir2_val_read_typed_slot(const Eir2StepCtx* s, Eir2Type ty, unsigned slot, int mask_int, Eir2Val* out, const char* what);
int eir2_val_decode_typed_operand(Eir2StepCtx* s, Eir2Type ty, int is_imm, int mask_int, Eir2Val* out, const char* what);
int eir2_interp_step(Eir2StepCtx* s);

/* ---- Call handlers (ember_eir2_interp_call.c) ---------------------------- */

int eir2_interp_step_call_math(Eir2StepCtx* s);
int eir2_interp_step_call_runtime(Eir2StepCtx* s);
int eir2_interp_step_call_sig(Eir2StepCtx* s, int is_tail, int is_indirect);
