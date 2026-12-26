// ember_eir2_interp_math.c — FP math callees, predicate evaluators, and
// scalar/vector FMT_VAL execution semantics for the EIR v2 C interpreter.
//
// Compiled with -fno-builtin-fmod -ffp-contract=off for bit-exact parity
// with the JIT runtime across x86-64 and AArch64.
// /

#include "ember_eir2_interp_internal.h"

#include "ember_eir_math.h"

#include <math.h>

#if EIR_COMPILER_CLANG
#pragma STDC FP_CONTRACT OFF
#endif

#if !EIR2_HOST_X64 && !EIR2_HOST_A64

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static inline float sw_ftz_f32(float x, int ftz) {
    return (ftz && fpclassify(x) == FP_SUBNORMAL) ? copysignf(0.0f, x) : x;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static inline double sw_ftz_f64(double x, int ftz) {
    return (ftz && fpclassify(x) == FP_SUBNORMAL) ? copysign(0.0, x) : x;
}
#else

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static inline float sw_ftz_f32(float x, int ftz) {
    (void)ftz;
    return x;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static inline double sw_ftz_f64(double x, int ftz) {
    (void)ftz;
    return x;
}
#endif

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int64_t sext_of(uint64_t v, unsigned bits) {
    uint64_t m;
    if (bits == 0 || bits >= 64u) {
        return (int64_t)v;
    }
    m = width_mask(bits);
    v &= m;
    if (v & (UINT64_C(1) << (bits - 1u))) {
        v |= ~m;
    }
    return (int64_t)v;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint64_t ashr_u64(int64_t sa, unsigned s) {
    uint64_t shifted;
    if (s == 0) {
        return (uint64_t)sa;
    }
    shifted = ((uint64_t)sa) >> s;
    if (sa < 0) {
        shifted |= (~UINT64_C(0)) << (64u - s);
    }
    return shifted;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// x86 cvttsd2si / cvttss2si saturation semantics (matches legacy interp #73).

static uint64_t fptosi_x86(double x, unsigned wbits) {
    if (wbits > 32u) {
        if (!(x >= -9223372036854775808.0 && x < 9223372036854775808.0)) {
            return UINT64_C(0x8000000000000000);
        }
        return (uint64_t)(int64_t)x;
    }
    if (!(x >= -2147483648.0 && x < 2147483648.0)) {
        return UINT64_C(0x80000000) & width_mask(wbits);
    }
    return (uint64_t)(int64_t)(int32_t)x & width_mask(wbits);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint64_t fptoui_safe(double x, unsigned wbits) {
    if (wbits > 32u) {
        if (!(x >= 0.0 && x < 18446744073709551616.0)) {
            return 0;
        }
        return (uint64_t)x;
    }
    if (!(x >= 0.0 && x < 4294967296.0)) {
        return 0;
    }
    return (uint64_t)(uint32_t)x & width_mask(wbits);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static float eval_fp_binop_f32(Eir2Op op, float a, float b, int ftz) {
    float r = 0.0f;
    a = sw_ftz_f32(a, ftz);
    b = sw_ftz_f32(b, ftz);
    if (op == EIR2_OP_FADD) {
        r = a + b;
    } else if (op == EIR2_OP_FSUB) {
        r = a - b;
    } else if (op == EIR2_OP_FMUL) {
        r = a * b;
    } else if (op == EIR2_OP_FDIV) {
        r = a / b;
    } else if (op == EIR2_OP_FMIN) {
        r = (a < b) ? a : b;
    } else if (op == EIR2_OP_FMAX) {
        r = (a > b) ? a : b;
    }
    return sw_ftz_f32(r, ftz);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static double eval_fp_binop_f64(Eir2Op op, double a, double b, int ftz) {
    double r = 0.0;
    a = sw_ftz_f64(a, ftz);
    b = sw_ftz_f64(b, ftz);
    if (op == EIR2_OP_FADD) {
        r = a + b;
    } else if (op == EIR2_OP_FSUB) {
        r = a - b;
    } else if (op == EIR2_OP_FMUL) {
        r = a * b;
    } else if (op == EIR2_OP_FDIV) {
        r = a / b;
    } else if (op == EIR2_OP_FMIN) {
        r = (a < b) ? a : b;
    } else if (op == EIR2_OP_FMAX) {
        r = (a > b) ? a : b;
    }
    return sw_ftz_f64(r, ftz);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static inline uint64_t eval_fp_neg_bits(uint64_t bits, unsigned ebits) {
    uint64_t sign = (ebits == 32u) ? UINT64_C(0x80000000) : UINT64_C(0x8000000000000000);
    return (bits & width_mask(ebits)) ^ sign;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static double decode_fp_elem_to_f64(uint64_t src_bits, unsigned src_bits_w, int ftz) {
    if (src_bits_w == 32u) {
        return (double)sw_ftz_f32(bits_to_f32((uint32_t)src_bits), ftz);
    }
    return sw_ftz_f64(bits_to_f64(src_bits), ftz);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint64_t eval_itofp_elem(int is_signed, uint64_t src_bits, unsigned src_w, unsigned dst_bits, int ftz) {
    if (is_signed) {
        int64_t sv = sext_of(src_bits, src_w);
        return (dst_bits == 32u) ? (uint64_t)f32_to_bits(sw_ftz_f32((float)sv, ftz))
                                 : f64_to_bits(sw_ftz_f64((double)sv, ftz));
    }
    uint64_t uv = src_bits & width_mask(src_w);
    return (dst_bits == 32u) ? (uint64_t)f32_to_bits(sw_ftz_f32((float)uv, ftz))
                             : f64_to_bits(sw_ftz_f64((double)uv, ftz));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint64_t eval_fp_cast_elem(Eir2Op op, Eir2Type dst_elem, Eir2Type src_elem, uint64_t src_bits, int ftz) {
    unsigned dst_bits = eir2_type_bits(dst_elem);
    unsigned src_bits_w = eir2_type_bits(src_elem);
    if (op == EIR2_OP_FPEXT) {
        return f64_to_bits(sw_ftz_f64((double)sw_ftz_f32(bits_to_f32((uint32_t)src_bits), ftz), ftz));
    }
    if (op == EIR2_OP_FPTRUNC) {
        return (uint64_t)f32_to_bits(sw_ftz_f32((float)sw_ftz_f64(bits_to_f64(src_bits), ftz), ftz));
    }
    if (op == EIR2_OP_SITOFP || op == EIR2_OP_UITOFP) {
        return eval_itofp_elem(op == EIR2_OP_SITOFP, src_bits, src_bits_w, dst_bits, ftz);
    }
    if (op == EIR2_OP_FPTOSI) {
        return fptosi_x86(decode_fp_elem_to_f64(src_bits, src_bits_w, ftz), dst_bits);
    }
    if (op == EIR2_OP_FPTOUI) {
        return fptoui_safe(decode_fp_elem_to_f64(src_bits, src_bits_w, ftz), dst_bits);
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static double inline_sin(double x) {
    double inv_2pi = 1.0 / (2.0 * 3.14159265358979323846);
    double n = eir_round_llvm_x86_f64(x * inv_2pi);
    return eir_inline_sin_body(x, n);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static double math_f64_floor(double a, double b) {
    (void)b;
    return floor(a);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static double math_f64_ceil(double a, double b) {
    (void)b;
    return ceil(a);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static double math_f64_trunc(double a, double b) {
    (void)b;
    return trunc(a);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static double math_f64_round(double a, double b) {
    (void)b;
    return eir_round_llvm_x86_f64(a);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static double math_f64_nearbyint(double a, double b) {
    (void)b;
    return nearbyint(a);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static double math_f64_rint(double a, double b) {
    (void)b;
    return rint(a);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static double math_f64_sqrt(double a, double b) {
    (void)b;
    return sqrt(a);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static double math_f64_sin(double a, double b) {
    (void)b;
    return inline_sin(a);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static double math_f64_cos(double a, double b) {
    (void)b;
    return inline_sin(a + 1.5707963267948966);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static double math_f64_exp2(double a, double b) {
    (void)b;
    return eir_inline_exp2(a);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static double math_f64_log2(double a, double b) {
    (void)b;
    return eir_inline_log2(a);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static double math_f64_pow(double a, double b) {
    return pow(a, b);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static double math_f64_fmod(double a, double b) {
    return fmod(a, b);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static double math_f64_atan2(double a, double b) {
    return atan2(a, b);
}

typedef double (*MathF64Fn)(double a, double b);

static const MathF64Fn s_math_f64[EIR2_MATH_COUNT] = {
    [EIR2_MATH_FLOOR] = math_f64_floor,
    [EIR2_MATH_CEIL] = math_f64_ceil,
    [EIR2_MATH_TRUNC] = math_f64_trunc,
    [EIR2_MATH_ROUND] = math_f64_round,
    [EIR2_MATH_NEARBYINT] = math_f64_nearbyint,
    [EIR2_MATH_RINT] = math_f64_rint,
    [EIR2_MATH_SQRT] = math_f64_sqrt,
    [EIR2_MATH_SIN] = math_f64_sin,
    [EIR2_MATH_COS] = math_f64_cos,
    [EIR2_MATH_EXP2] = math_f64_exp2,
    [EIR2_MATH_LOG2] = math_f64_log2,
    [EIR2_MATH_POW] = math_f64_pow,
    [EIR2_MATH_FMOD] = math_f64_fmod,
    [EIR2_MATH_ATAN2] = math_f64_atan2,
};

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static double flush_subnormal_f64(double x, int ftz) {
    uint64_t bits = f64_to_bits(x);
    if (ftz && (bits & UINT64_C(0x7ff0000000000000)) == 0) {
        return bits_to_f64(bits & UINT64_C(0x8000000000000000));
    }
    return x;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

double eir2_interp_math_f64(uint8_t callee, double a, double b, int ftz) {
    MathF64Fn fn;
    if (callee == EIR2_MATH_FABS) {
        return bits_to_f64(f64_to_bits(a) & UINT64_C(0x7fffffffffffffff));
    }
    if (callee >= EIR2_MATH_COUNT || !s_math_f64[callee]) {
        return 0.0;
    }
    /* glibc fmod() takes an integer bit-manipulation fast path for |a| < |b|
     * that bypasses hardware MXCSR DAZ/FTZ; flush explicitly to match hardware
     * FP lowering on x86-64/AArch64 and the software-FTZ path above. */
    if (callee == EIR2_MATH_FMOD && ftz) {
        return flush_subnormal_f64(fmod(flush_subnormal_f64(a, 1), flush_subnormal_f64(b, 1)), 1);
    }
    fn = s_math_f64[callee];
    return sw_ftz_f64(fn(sw_ftz_f64(a, ftz), sw_ftz_f64(b, ftz)), ftz);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

float eir2_interp_math_f32(uint8_t callee, float a, float b, int ftz) {
    float r;
    if (callee == EIR2_MATH_FABS) {
        return bits_to_f32(f32_to_bits(a) & 0x7fffffffu);
    }
    a = sw_ftz_f32(a, ftz);
    b = sw_ftz_f32(b, ftz);
    if (callee == EIR2_MATH_FLOOR) {
        r = floorf(a);
    } else if (callee == EIR2_MATH_CEIL) {
        r = ceilf(a);
    } else if (callee == EIR2_MATH_TRUNC) {
        r = truncf(a);
    } else if (callee == EIR2_MATH_ROUND) {
        r = eir_round_llvm_x86_f32(a);
    } else if (callee == EIR2_MATH_NEARBYINT) {
        r = nearbyintf(a);
    } else if (callee == EIR2_MATH_RINT) {
        r = rintf(a);
    } else if (callee == EIR2_MATH_SQRT) {
        r = sqrtf(a);
    } else {
        r = (float)eir2_interp_math_f64(callee, (double)a, (double)b, ftz);
    }
    return sw_ftz_f32(r, ftz);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int eval_icmp_unsigned(uint8_t pred, uint64_t ua, uint64_t ub) {
    if (pred == EIR2_ICMP_EQ) {
        return ua == ub;
    }
    if (pred == EIR2_ICMP_NE) {
        return ua != ub;
    }
    if (pred == EIR2_ICMP_UGT) {
        return ua > ub;
    }
    if (pred == EIR2_ICMP_UGE) {
        return ua >= ub;
    }
    if (pred == EIR2_ICMP_ULT) {
        return ua < ub;
    }
    return pred == EIR2_ICMP_ULE && ua <= ub;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int eval_icmp_signed(uint8_t pred, int64_t sa, int64_t sb) {
    if (pred == EIR2_ICMP_SGT) {
        return sa > sb;
    }
    if (pred == EIR2_ICMP_SGE) {
        return sa >= sb;
    }
    if (pred == EIR2_ICMP_SLT) {
        return sa < sb;
    }
    return pred == EIR2_ICMP_SLE && sa <= sb;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir2_interp_eval_icmp(uint8_t pred, uint64_t a, uint64_t b, Eir2Type oty) {
    unsigned bits = eir2_type_bits(oty);
    if (pred <= EIR2_ICMP_ULE) {
        return eval_icmp_unsigned(pred, a & width_mask(bits), b & width_mask(bits));
    }
    return eval_icmp_signed(pred, sext_of(a, bits), sext_of(b, bits));
}

enum { FCMP_EQ = 1u, FCMP_LT = 2u, FCMP_GT = 4u, FCMP_UNO = 8u };

static const uint8_t s_fcmp_mask[16] = {
    [EIR2_FCMP_FALSE - EIR2_FCMP_FALSE] = 0,
    [EIR2_FCMP_OEQ - EIR2_FCMP_FALSE] = FCMP_EQ,
    [EIR2_FCMP_OGT - EIR2_FCMP_FALSE] = FCMP_GT,
    [EIR2_FCMP_OGE - EIR2_FCMP_FALSE] = FCMP_GT | FCMP_EQ,
    [EIR2_FCMP_OLT - EIR2_FCMP_FALSE] = FCMP_LT,
    [EIR2_FCMP_OLE - EIR2_FCMP_FALSE] = FCMP_LT | FCMP_EQ,
    [EIR2_FCMP_ONE - EIR2_FCMP_FALSE] = FCMP_LT | FCMP_GT,
    [EIR2_FCMP_ORD - EIR2_FCMP_FALSE] = FCMP_LT | FCMP_GT | FCMP_EQ,
    [EIR2_FCMP_UNO - EIR2_FCMP_FALSE] = FCMP_UNO,
    [EIR2_FCMP_UEQ - EIR2_FCMP_FALSE] = FCMP_UNO | FCMP_EQ,
    [EIR2_FCMP_UGT - EIR2_FCMP_FALSE] = FCMP_UNO | FCMP_GT,
    [EIR2_FCMP_UGE - EIR2_FCMP_FALSE] = FCMP_UNO | FCMP_GT | FCMP_EQ,
    [EIR2_FCMP_ULT - EIR2_FCMP_FALSE] = FCMP_UNO | FCMP_LT,
    [EIR2_FCMP_ULE - EIR2_FCMP_FALSE] = FCMP_UNO | FCMP_LT | FCMP_EQ,
    [EIR2_FCMP_UNE - EIR2_FCMP_FALSE] = FCMP_UNO | FCMP_LT | FCMP_GT,
    [EIR2_FCMP_TRUE - EIR2_FCMP_FALSE] = FCMP_UNO | FCMP_LT | FCMP_GT | FCMP_EQ,
};

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int eval_fcmp_mask(uint8_t pred, unsigned rel) {
    if (pred < EIR2_FCMP_FALSE || pred > EIR2_FCMP_TRUE) {
        return 0;
    }
    return (s_fcmp_mask[pred - EIR2_FCMP_FALSE] & rel) != 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir2_interp_eval_fcmp_f64(uint8_t pred, double a, double b, int ftz) {
    unsigned rel;
    a = sw_ftz_f64(a, ftz);
    b = sw_ftz_f64(b, ftz);
    rel = (a < b) ? FCMP_LT : (a > b) ? FCMP_GT : (a == b) ? FCMP_EQ : FCMP_UNO;
    return eval_fcmp_mask(pred, rel);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir2_interp_eval_fcmp_f32(uint8_t pred, float a, float b, int ftz) {
    unsigned rel;
    a = sw_ftz_f32(a, ftz);
    b = sw_ftz_f32(b, ftz);
    rel = (a < b) ? FCMP_LT : (a > b) ? FCMP_GT : (a == b) ? FCMP_EQ : FCMP_UNO;
    return eval_fcmp_mask(pred, rel);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir2_interp_eval_scalar_cmp(int is_fcmp, Eir2Type oty, uint8_t pred, Eir2Val lhs, Eir2Val rhs, int ftz) {
    if (!is_fcmp) {
        return eir2_interp_eval_icmp(pred, lhs.i, rhs.i, oty);
    }
    if (oty == EIR2_T_F32) {
        return eir2_interp_eval_fcmp_f32(pred, bits_to_f32((uint32_t)lhs.v.lo), bits_to_f32((uint32_t)rhs.v.lo), ftz);
    }
    return eir2_interp_eval_fcmp_f64(pred, bits_to_f64(lhs.v.lo), bits_to_f64(rhs.v.lo), ftz);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int exec_fmt_val_bitcast(Eir2Frame* F, const Eir2ValEvalReq* req) {
    unsigned abits = eir2_type_bits(req->aux);
    unsigned rbits = eir2_type_bits(req->rty);
    Eir2Val src = req->ops[0];
    uint64_t lo;
    uint64_t hi = 0;

    if (eir2_type_class(req->aux) == EIR2_RC_INT) {
        lo = src.i & width_mask(abits);
    } else {
        lo = (abits == 32u) ? (src.v.lo & UINT64_C(0xffffffff)) : src.v.lo;
        hi = (abits == 128u) ? src.v.hi : 0;
    }
    if (eir2_type_class(req->rty) == EIR2_RC_INT) {
        F->i[req->dst] = lo & width_mask(rbits);
    } else {
        F->v[req->dst].lo = (rbits == 32u) ? (lo & UINT64_C(0xffffffff)) : lo;
        F->v[req->dst].hi = (rbits == 128u) ? hi : 0;
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint64_t eval_vec_int_lane(Eir2Op op, uint64_t a, uint64_t b, unsigned ebits) {
    if (op == EIR2_OP_ADD) {
        return a + b;
    }
    if (op == EIR2_OP_SUB) {
        return a - b;
    }
    if (op == EIR2_OP_MUL) {
        return a * b;
    }
    if (op == EIR2_OP_SHL) {
        return (b >= ebits) ? 0 : (a << (unsigned)b);
    }
    if (op == EIR2_OP_LSHR) {
        return (b >= ebits) ? 0 : ((a & width_mask(ebits)) >> (unsigned)b);
    }
    int64_t sa = sext_of(a, ebits);
    return (b >= ebits) ? (sa < 0 ? ~UINT64_C(0) : 0) : ashr_u64(sa, (unsigned)b);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static V128 exec_vec_int_binop(Eir2Op op, Eir2Type rty, V128 v0, V128 v1) {
    unsigned lanes = eir2_vec_lanes(rty);
    unsigned ebits = eir2_type_bits(eir2_vec_elem(rty));
    V128 res = { 0, 0 };
    for (unsigned l = 0; l < lanes; l++) {
        uint64_t r = eval_vec_int_lane(op, v128_lane(v0, ebits, l), v128_lane(v1, ebits, l), ebits);
        v128_set_lane(&res, ebits, l, r & width_mask(ebits));
    }
    return res;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static V128 exec_vec_fp_binop(Eir2Op op, Eir2Type rty, V128 v0, V128 v1, int ftz) {
    unsigned lanes = eir2_vec_lanes(rty);
    unsigned ebits = eir2_type_bits(eir2_vec_elem(rty));
    V128 res = { 0, 0 };
    for (unsigned l = 0; l < lanes; l++) {
        if (ebits == 32u) {
            v128_set_lane_f32(&res, l, eval_fp_binop_f32(op, v128_lane_f32(v0, l), v128_lane_f32(v1, l), ftz));
        } else {
            v128_set_lane_f64(&res, l, eval_fp_binop_f64(op, v128_lane_f64(v0, l), v128_lane_f64(v1, l), ftz));
        }
    }
    return res;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static V128 exec_vec_bitwise(Eir2Op op, Eir2Type rty, V128 v0, V128 v1) {
    V128 res = { 0, 0 };
    if (op == EIR2_OP_AND) {
        res.lo = v0.lo & v1.lo;
        res.hi = (rty == EIR2_T_V2F32) ? 0 : (v0.hi & v1.hi);
    } else if (op == EIR2_OP_OR) {
        res.lo = v0.lo | v1.lo;
        res.hi = (rty == EIR2_T_V2F32) ? 0 : (v0.hi | v1.hi);
    } else {
        res.lo = v0.lo ^ v1.lo;
        res.hi = (rty == EIR2_T_V2F32) ? 0 : (v0.hi ^ v1.hi);
    }
    return res;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static V128 exec_vec_select(Eir2Type rty, V128 v0, V128 v1, V128 v2) {
    V128 res = { 0, 0 };
    if (rty == EIR2_T_V2F32) {
        /* 2-lane compare mask is V2I64 (lane 0 in lo, lane 1 in hi). */
        uint64_t m64 = (v0.lo & UINT64_C(0xffffffff)) | ((v0.hi & UINT64_C(0xffffffff)) << 32);
        res.lo = (m64 & v1.lo) | (~m64 & v2.lo);
        return res;
    }
    res.lo = (v0.lo & v1.lo) | (~v0.lo & v2.lo);
    res.hi = (v0.hi & v1.hi) | (~v0.hi & v2.hi);
    return res;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static V128 exec_vec_fp_cast(const Eir2ValEvalReq* req, int ftz) {
    unsigned lanes = eir2_vec_lanes(req->rty);
    Eir2Type elem = eir2_vec_elem(req->rty);
    Eir2Type src_elem = eir2_vec_elem(req->aux);
    unsigned ebits = eir2_type_bits(elem);
    unsigned src_ebits = eir2_type_bits(src_elem);
    V128 res = { 0, 0 };
    for (unsigned l = 0; l < lanes; l++) {
        uint64_t sb = v128_lane(req->ops[0].v, src_ebits, l);
        v128_set_lane(&res, ebits, l, eval_fp_cast_elem(req->op, elem, src_elem, sb, ftz));
    }
    return res;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static V128 exec_vec_fneg(Eir2Type rty, V128 v0) {
    unsigned lanes = eir2_vec_lanes(rty);
    unsigned ebits = eir2_type_bits(eir2_vec_elem(rty));
    V128 res = { 0, 0 };
    for (unsigned l = 0; l < lanes; l++) {
        v128_set_lane(&res, ebits, l, eval_fp_neg_bits(v128_lane(v0, ebits, l), ebits));
    }
    return res;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int is_vec_int_op(Eir2Op op) {
    return op == EIR2_OP_ADD || op == EIR2_OP_SUB || op == EIR2_OP_MUL || op == EIR2_OP_SHL || op == EIR2_OP_LSHR
           || op == EIR2_OP_ASHR;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int is_fp_binop(Eir2Op op) {
    return op == EIR2_OP_FADD || op == EIR2_OP_FSUB || op == EIR2_OP_FMUL || op == EIR2_OP_FDIV || op == EIR2_OP_FMIN
           || op == EIR2_OP_FMAX;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int is_fp_cast_op(Eir2Op op) {
    return op == EIR2_OP_FPEXT || op == EIR2_OP_FPTRUNC || op == EIR2_OP_SITOFP || op == EIR2_OP_UITOFP
           || op == EIR2_OP_FPTOSI || op == EIR2_OP_FPTOUI;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint8_t unary_math_op_to_callee(Eir2Op op) {
    switch (op) {
        case EIR2_OP_SQRT:
            return EIR2_MATH_SQRT;
        case EIR2_OP_FABS:
            return EIR2_MATH_FABS;
        case EIR2_OP_FLOOR:
            return EIR2_MATH_FLOOR;
        case EIR2_OP_CEIL:
            return EIR2_MATH_CEIL;
        case EIR2_OP_FTRUNC:
            return EIR2_MATH_TRUNC;
        case EIR2_OP_RINT:
            return EIR2_MATH_RINT;
        case EIR2_OP_NEARBYINT:
            return EIR2_MATH_NEARBYINT;
        case EIR2_OP_ROUND:
            return EIR2_MATH_ROUND;
        default:
            return EIR2_MATH_COUNT;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint64_t eval_copysign_bits(uint64_t mag, uint64_t sgn, unsigned bits) {
    uint64_t sbit = (bits == 32u) ? UINT64_C(0x80000000) : UINT64_C(0x8000000000000000);
    uint64_t mask = (bits == 32u) ? UINT64_C(0x7fffffff) : UINT64_C(0x7fffffffffffffff);
    return (mag & mask) | (sgn & sbit);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static V128 exec_vec_unary_math(Eir2Op op, Eir2Type rty, V128 v0, int ftz) {
    uint8_t callee = unary_math_op_to_callee(op);
    unsigned lanes = eir2_vec_lanes(rty);
    unsigned ebits = eir2_type_bits(eir2_vec_elem(rty));
    V128 res = { 0, 0 };
    for (unsigned l = 0; l < lanes; l++) {
        if (ebits == 32u) {
            v128_set_lane_f32(&res, l, eir2_interp_math_f32(callee, v128_lane_f32(v0, l), 0.0f, ftz));
        } else {
            v128_set_lane_f64(&res, l, eir2_interp_math_f64(callee, v128_lane_f64(v0, l), 0.0, ftz));
        }
    }
    return res;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static V128 exec_vec_copysign(Eir2Type rty, V128 v0, V128 v1) {
    unsigned lanes = eir2_vec_lanes(rty);
    unsigned ebits = eir2_type_bits(eir2_vec_elem(rty));
    V128 res = { 0, 0 };
    for (unsigned l = 0; l < lanes; l++) {
        uint64_t r = eval_copysign_bits(v128_lane(v0, ebits, l), v128_lane(v1, ebits, l), ebits);
        v128_set_lane(&res, ebits, l, r);
    }
    return res;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static V128 exec_vec_fma(Eir2Type rty, V128 v0, V128 v1, V128 v2, int ftz) {
    unsigned lanes = eir2_vec_lanes(rty);
    unsigned ebits = eir2_type_bits(eir2_vec_elem(rty));
    V128 res = { 0, 0 };
    for (unsigned l = 0; l < lanes; l++) {
        if (ebits == 32u) {
            float a = sw_ftz_f32(v128_lane_f32(v0, l), ftz);
            float b = sw_ftz_f32(v128_lane_f32(v1, l), ftz);
            float c = sw_ftz_f32(v128_lane_f32(v2, l), ftz);
            v128_set_lane_f32(&res, l, sw_ftz_f32(fmaf(a, b, c), ftz));
        } else {
            double a = sw_ftz_f64(v128_lane_f64(v0, l), ftz);
            double b = sw_ftz_f64(v128_lane_f64(v1, l), ftz);
            double c = sw_ftz_f64(v128_lane_f64(v2, l), ftz);
            v128_set_lane_f64(&res, l, sw_ftz_f64(fma(a, b, c), ftz));
        }
    }
    return res;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int exec_fmt_val_vec(Eir2StepCtx* s, const Eir2ValEvalReq* req) {
    Eir2Op op = req->op;
    V128 v0 = req->ops[0].v;
    V128 v1 = req->ops[1].v;
    V128 res;

    if (is_vec_int_op(op)) {
        res = exec_vec_int_binop(op, req->rty, v0, v1);
    } else if (is_fp_binop(op)) {
        res = exec_vec_fp_binop(op, req->rty, v0, v1, s->ftz);
    } else if (op == EIR2_OP_FNEG) {
        res = exec_vec_fneg(req->rty, v0);
    } else if (eir2_op_is_unary_fp_math(op)) {
        res = exec_vec_unary_math(op, req->rty, v0, s->ftz);
    } else if (op == EIR2_OP_COPYSIGN) {
        res = exec_vec_copysign(req->rty, v0, v1);
    } else if (op == EIR2_OP_FMA) {
        res = exec_vec_fma(req->rty, v0, v1, req->ops[2].v, s->ftz);
    } else if (op == EIR2_OP_AND || op == EIR2_OP_OR || op == EIR2_OP_XOR) {
        res = exec_vec_bitwise(op, req->rty, v0, v1);
    } else if (op == EIR2_OP_SELECT) {
        res = exec_vec_select(req->rty, v0, v1, req->ops[2].v);
    } else if (is_fp_cast_op(op)) {
        res = exec_vec_fp_cast(req, s->ftz);
    } else {
        return eir2_ifailf(s->err, s->errlen, "unhandled EIR v2 vector op '%s' (rty=%s)", eir2_op_name(op),
                           eir2_type_name(req->rty));
    }
    s->F->v[req->dst] = res;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint64_t eval_scalar_sdiv_srem(Eir2Op op, uint64_t raw_a, uint64_t raw_b, unsigned wbits) {
    int64_t a = sext_of(raw_a, wbits);
    int64_t b = sext_of(raw_b, wbits);
    if (b == 0) {
        return 0;
    }
    if (a == INT64_MIN && b == -1) {
        return op == EIR2_OP_SDIV ? (uint64_t)INT64_MIN : 0;
    }
    return op == EIR2_OP_SDIV ? (uint64_t)(a / b) : (uint64_t)(a % b);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint64_t eval_scalar_funnel(Eir2Op op, const Eir2ValEvalReq* req, unsigned wbits) {
    unsigned w = wbits ? wbits : 1u;
    uint64_t a = zext_to(req->ops[0].i, req->rty);
    uint64_t b = zext_to(req->ops[1].i, req->rty);
    unsigned sh = (unsigned)(zext_to(req->ops[2].i, req->rty) % w);
    if (op == EIR2_OP_FSHL) {
        return (sh == 0) ? a : ((a << sh) | (b >> (w - sh)));
    }
    return (sh == 0) ? b : ((a << (w - sh)) | (b >> sh));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int try_exec_scalar_alu(Eir2Frame* F, const Eir2ValEvalReq* req, uint64_t wmask) {
    uint64_t a = req->ops[0].i;
    uint64_t b = req->ops[1].i;
    Eir2Op op = req->op;
    if (op == EIR2_OP_ADD) {
        F->i[req->dst] = (a + b) & wmask;
    } else if (op == EIR2_OP_SUB) {
        F->i[req->dst] = (a - b) & wmask;
    } else if (op == EIR2_OP_MUL) {
        F->i[req->dst] = (a * b) & wmask;
    } else if (op == EIR2_OP_AND) {
        F->i[req->dst] = (a & b) & wmask;
    } else if (op == EIR2_OP_OR) {
        F->i[req->dst] = (a | b) & wmask;
    } else if (op == EIR2_OP_XOR) {
        F->i[req->dst] = (a ^ b) & wmask;
    } else {
        return 0;
    }
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int try_exec_scalar_div(Eir2Frame* F, const Eir2ValEvalReq* req, unsigned wbits, uint64_t wmask) {
    Eir2Op op = req->op;
    uint64_t ua = zext_to(req->ops[0].i, req->rty);
    uint64_t ub = zext_to(req->ops[1].i, req->rty);
    if (op == EIR2_OP_UDIV) {
        F->i[req->dst] = ub ? ((ua / ub) & wmask) : 0;
    } else if (op == EIR2_OP_UREM) {
        F->i[req->dst] = ub ? ((ua % ub) & wmask) : 0;
    } else if (op == EIR2_OP_SDIV || op == EIR2_OP_SREM) {
        F->i[req->dst] = eval_scalar_sdiv_srem(op, req->ops[0].i, req->ops[1].i, wbits) & wmask;
    } else {
        return 0;
    }
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int try_exec_scalar_shift(Eir2Frame* F, const Eir2ValEvalReq* req, unsigned wbits, uint64_t wmask) {
    Eir2Op op = req->op;
    uint64_t ua = zext_to(req->ops[0].i, req->rty);
    uint64_t ub = zext_to(req->ops[1].i, req->rty);
    if (op == EIR2_OP_SHL) {
        F->i[req->dst] = (req->ops[0].i << (unsigned)(ub & 63u)) & wmask;
    } else if (op == EIR2_OP_LSHR) {
        F->i[req->dst] = (ua >> (unsigned)(ub & 63u)) & wmask;
    } else if (op == EIR2_OP_ASHR) {
        F->i[req->dst] = ashr_u64(sext_of(req->ops[0].i, wbits), (unsigned)(ub & 63u)) & wmask;
    } else if (op == EIR2_OP_FSHL || op == EIR2_OP_FSHR) {
        F->i[req->dst] = eval_scalar_funnel(op, req, wbits) & wmask;
    } else {
        return 0;
    }
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void exec_scalar_select(Eir2Frame* F, const Eir2ValEvalReq* req, uint64_t wmask) {
    if (eir2_type_class(req->rty) == EIR2_RC_VEC) {
        V128 chosen = (req->ops[0].i & 1u) ? req->ops[1].v : req->ops[2].v;
        F->v[req->dst].lo = (req->rty == EIR2_T_F32) ? (chosen.lo & UINT64_C(0xffffffff)) : chosen.lo;
        F->v[req->dst].hi = 0;
    } else {
        F->i[req->dst] = ((req->ops[0].i & 1u) ? req->ops[1].i : req->ops[2].i) & wmask;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void exec_scalar_fp_op(Eir2Frame* F, const Eir2ValEvalReq* req, unsigned wbits, int ftz) {
    if (req->op == EIR2_OP_FNEG) {
        F->v[req->dst].lo = eval_fp_neg_bits(req->ops[0].v.lo, wbits);
        F->v[req->dst].hi = 0;
        return;
    }
    if (req->op == EIR2_OP_COPYSIGN) {
        F->v[req->dst].lo = eval_copysign_bits(req->ops[0].v.lo, req->ops[1].v.lo, wbits);
        F->v[req->dst].hi = 0;
        return;
    }
    if (eir2_op_is_unary_fp_math(req->op)) {
        uint8_t callee = unary_math_op_to_callee(req->op);
        if (req->rty == EIR2_T_F32) {
            F->v[req->dst]
                = v128_from_f32(eir2_interp_math_f32(callee, bits_to_f32((uint32_t)req->ops[0].v.lo), 0.0f, ftz));
        } else {
            F->v[req->dst] = v128_from_f64(eir2_interp_math_f64(callee, bits_to_f64(req->ops[0].v.lo), 0.0, ftz));
        }
        return;
    }
    if (req->op == EIR2_OP_FMA) {
        if (req->rty == EIR2_T_F32) {
            float a = sw_ftz_f32(bits_to_f32((uint32_t)req->ops[0].v.lo), ftz);
            float b = sw_ftz_f32(bits_to_f32((uint32_t)req->ops[1].v.lo), ftz);
            float c = sw_ftz_f32(bits_to_f32((uint32_t)req->ops[2].v.lo), ftz);
            F->v[req->dst] = v128_from_f32(sw_ftz_f32(fmaf(a, b, c), ftz));
        } else {
            double a = sw_ftz_f64(bits_to_f64(req->ops[0].v.lo), ftz);
            double b = sw_ftz_f64(bits_to_f64(req->ops[1].v.lo), ftz);
            double c = sw_ftz_f64(bits_to_f64(req->ops[2].v.lo), ftz);
            F->v[req->dst] = v128_from_f64(sw_ftz_f64(fma(a, b, c), ftz));
        }
        return;
    }
    if (req->rty == EIR2_T_F32) {
        F->v[req->dst] = v128_from_f32(eval_fp_binop_f32(req->op, bits_to_f32((uint32_t)req->ops[0].v.lo),
                                                         bits_to_f32((uint32_t)req->ops[1].v.lo), ftz));
        return;
    }
    F->v[req->dst]
        = v128_from_f64(eval_fp_binop_f64(req->op, bits_to_f64(req->ops[0].v.lo), bits_to_f64(req->ops[1].v.lo), ftz));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void exec_scalar_fp_cast(Eir2Frame* F, const Eir2ValEvalReq* req, int ftz) {
    if (req->op == EIR2_OP_FPTOSI || req->op == EIR2_OP_FPTOUI) {
        F->i[req->dst] = eval_fp_cast_elem(req->op, req->rty, req->aux, req->ops[0].v.lo, ftz);
        return;
    }
    uint64_t sb = (eir2_type_class(req->aux) == EIR2_RC_VEC) ? req->ops[0].v.lo : req->ops[0].i;
    F->v[req->dst].lo = eval_fp_cast_elem(req->op, req->rty, req->aux, sb, ftz);
    F->v[req->dst].hi = 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void exec_scalar_gep(Eir2Frame* F, const Eir2ValEvalReq* req, uint64_t wmask) {
    uint64_t a = req->ops[0].i;
    for (unsigned k = 1; k < req->nsrc; k++) {
        a += req->ops[k].i;
    }
    F->i[req->dst] = a & wmask;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int try_exec_scalar_int_cast(Eir2Frame* F, const Eir2ValEvalReq* req, uint64_t wmask) {
    Eir2Op op = req->op;
    if (op == EIR2_OP_SEXT) {
        F->i[req->dst] = (uint64_t)sext_of(req->ops[0].i, eir2_type_bits(req->aux)) & wmask;
    } else if (op == EIR2_OP_ZEXT || op == EIR2_OP_PTRTOINT || op == EIR2_OP_INTTOPTR) {
        F->i[req->dst] = zext_to(req->ops[0].i, req->aux) & wmask;
    } else if (op == EIR2_OP_TRUNC) {
        F->i[req->dst] = req->ops[0].i & wmask;
    } else if (op == EIR2_OP_GEP) {
        exec_scalar_gep(F, req, wmask);
    } else {
        return 0;
    }
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int exec_fmt_val_scalar(Eir2StepCtx* s, const Eir2ValEvalReq* req) {
    unsigned wbits = eir2_type_bits(req->rty);
    uint64_t wmask = width_mask(wbits);
    Eir2Op op = req->op;

    if (try_exec_scalar_alu(s->F, req, wmask) || try_exec_scalar_div(s->F, req, wbits, wmask)) {
        return 0;
    }
    if (try_exec_scalar_shift(s->F, req, wbits, wmask) || try_exec_scalar_int_cast(s->F, req, wmask)) {
        return 0;
    }
    if (op == EIR2_OP_SELECT) {
        exec_scalar_select(s->F, req, wmask);
        return 0;
    }
    if (is_fp_binop(op) || op == EIR2_OP_FNEG || eir2_op_is_unary_fp_math(op) || op == EIR2_OP_COPYSIGN
        || op == EIR2_OP_FMA) {
        exec_scalar_fp_op(s->F, req, wbits, s->ftz);
        return 0;
    }
    if (is_fp_cast_op(op)) {
        exec_scalar_fp_cast(s->F, req, s->ftz);
        return 0;
    }
    return eir2_ifailf(s->err, s->errlen, "unhandled EIR v2 scalar op '%s'", eir2_op_name(op));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir2_interp_exec_val(Eir2StepCtx* s, const Eir2ValEvalReq* req) {
    if (req->op == EIR2_OP_BITCAST) {
        return exec_fmt_val_bitcast(s->F, req);
    }
    if (eir2_type_is_vec(req->rty)) {
        return exec_fmt_val_vec(s, req);
    }
    return exec_fmt_val_scalar(s, req);
}
