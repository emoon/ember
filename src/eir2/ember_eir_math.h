#pragma once

// Shared non-contracted math kernels and compiler/ISA detection macros used by
// the EIR v2 reference interpreter (ember_eir2_interp_math.c) and JIT runtime
// (ember_eir2_jit_rt.c) so the two cannot drift. Callers compile with
// -ffp-contract=off (and the clang pragma below) to keep AArch64 and x86-64
// bit-exact.

#include <math.h>
#include <stdint.h>
#include <string.h>

#if defined(__clang__)
#define EIR_COMPILER_CLANG 1
#else
#define EIR_COMPILER_CLANG 0
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define EIR_X64_SSE41_RT 1
#else
#define EIR_X64_SSE41_RT 0
#endif

#if EIR_COMPILER_CLANG
#pragma STDC FP_CONTRACT OFF
#endif

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Degree-19 Estrin Taylor sin(x) body given precomputed period index n.
// Matches x86_lift_math.cpp eval_sin_poly and ember_eir2_jit_rt.c.

static inline double eir_inline_sin_body(double x, double n) {
    double two_pi_hi = 6.283185307179586;
    double two_pi_lo = 2.4492935982947064e-16;
    double xr = (x - n * two_pi_hi) - n * two_pi_lo;
    double half_pi = 1.5707963267948966;
    double pi_val = 3.14159265358979323846;
    if (xr > half_pi) {
        xr = pi_val - xr;
    } else if (xr < -half_pi) {
        xr = -pi_val - xr;
    }
    double x2 = xr * xr;
    double x4 = x2 * x2;
    double x8 = x4 * x4;
    double p01 = 1.0 + (-1.6666666666666666e-01) * x2;
    double p23 = 8.3333333333333332e-03 + (-1.9841269841269841e-04) * x2;
    double p45 = 2.7557319223985893e-06 + (-2.5052108385441718e-08) * x2;
    double p67 = 1.6059043836821613e-10 + (-7.6471637318198165e-13) * x2;
    double p89 = 2.8114572543455206e-15 + (-8.2206352466243297e-18) * x2;
    double q03 = p01 + p23 * x4;
    double q47 = p45 + p67 * x4;
    double r = q03 + (q47 + p89 * x8) * x8;
    return xr * r;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Degree-13 even/odd Horner exp2(x) matching x86_lift_math.cpp build_inline_exp2.
// Guards NaN, underflow (<= -1023.0 -> 0.0), and overflow (>= 1024.0 -> +Inf)
// before float-to-int conversion and shifts the biased exponent in uint64_t.

static inline double eir_inline_exp2(double x) {
    if (isnan(x)) {
        return x;
    }
    if (x <= -1023.0) {
        return 0.0;
    }
    if (x >= 1024.0) {
        return INFINITY;
    }
    double xi = floor(x);
    double xf = x - xi;
    double x2 = xf * xf;
    double even = 2.5678435993488196e-11;
    double odd = 1.3691488853904124e-12;
    even = 7.0549116208011209e-09 + even * x2;
    odd = 4.4455382718708101e-10 + odd * x2;
    even = 1.3215439195445939e-06 + even * x2;
    odd = 1.0178086009239696e-07 + odd * x2;
    even = 1.5403530393381606e-04 + even * x2;
    odd = 1.5252733804059841e-05 + odd * x2;
    even = 9.6181291076284769e-03 + even * x2;
    odd = 1.3333558146428443e-03 + odd * x2;
    even = 2.4022650695910069e-01 + even * x2;
    odd = 5.5504108664821580e-02 + odd * x2;
    even = 1.0 + even * x2;
    odd = 6.9314718055994529e-01 + odd * x2;
    double r = even + odd * xf;
    uint64_t bits = (uint64_t)((int64_t)xi + 1023) << 52;
    double pow2i;
    memcpy(&pow2i, &bits, 8);
    return r * pow2i;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Inline log2(x) via IEEE-754 exponent extraction + odd-series mantissa expansion.
// Special-input contract (matches IEEE-754 log2):
//   NaN -> NaN, x < 0 -> NaN, +-0.0 -> -Inf, +Inf -> +Inf;
//   positive subnormals are normalized by 2^52 before exponent extraction.

static inline double eir_inline_log2(double x) {
    if (isnan(x)) {
        return x;
    }
    if (x < 0.0) {
        return NAN;
    }
    if (x == 0.0) {
        return -INFINITY;
    }
    if (isinf(x)) {
        return INFINITY;
    }
    uint64_t bits;
    memcpy(&bits, &x, 8);
    int64_t exp_bias = 1023;
    int64_t e_raw = (int64_t)((bits >> 52) & 0x7ffu);
    if (e_raw == 0) {
        x *= 4503599627370496.0; /* 2^52: normalize subnormal */
        memcpy(&bits, &x, 8);
        e_raw = (int64_t)((bits >> 52) & 0x7ffu);
        exp_bias = 1023 + 52;
    }
    double e_f64 = (double)(e_raw - exp_bias);
    uint64_t mant_bits = (bits & UINT64_C(0x000FFFFFFFFFFFFF)) | UINT64_C(0x3FF0000000000000);
    double mm;
    memcpy(&mm, &mant_bits, 8);
    double y = (mm - 1.0) / (mm + 1.0);
    double w = y * y;
    double r = 1.0 / 15.0;
    r = 1.0 / 13.0 + r * w;
    r = 1.0 / 11.0 + r * w;
    r = 1.0 / 9.0 + r * w;
    r = 1.0 / 7.0 + r * w;
    r = 1.0 / 5.0 + r * w;
    r = 1.0 / 3.0 + r * w;
    r = 1.0 + r * w;
    double ln_m = 2.0 * (y * r);
    return e_f64 + ln_m * 1.4426950408889634;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// LLVM x86 round() lowering: round half away from zero via trunc(x + copysign(0.5, x)).

static inline double eir_round_llvm_x86_f64(double x) {
    return trunc(x + copysign(0.5, x));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static inline float eir_round_llvm_x86_f32(float x) {
    return truncf(x + copysignf(0.5f, x));
}
