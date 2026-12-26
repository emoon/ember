#pragma once

/*
 * eir2_sincos_test_common.h — shared edge-case inputs and bit-exact output
 * verifier for x86-64 and AArch64 sin.f64 / cos.f64 zero-clobber JIT stubs.
 */

static uint64_t sincos_test_d2u(double v) {
    uint64_t b = 0;
    memcpy(&b, &v, 8);
    return b;
}

static double sincos_test_u2d(uint64_t b) {
    double v = 0.0;
    memcpy(&v, &b, 8);
    return v;
}

static double sincos_ref_sin(double x) {
    double inv_2pi = 1.0 / (2.0 * 3.14159265358979323846);
    double n = eir_round_llvm_x86_f64(x * inv_2pi);
    return eir_inline_sin_body(x, n);
}

static const double k_sincos_edge_vals[] = {
    -INFINITY,
    -1e300,
    -1e20,
    -0x1p53,
    -0x1p52,
    -1e15,
    -1e9,
    -1e6,
    -3.0 * 3.14159265358979323846,
    -2.0 * 3.14159265358979323846,
    -1.5 * 3.14159265358979323846,
    -3.14159265358979323846,
    -1.5707963267948966,
    -0.7853981633974483,
    -1.0,
    -1e-17,
    -1e-300,
    -0x1p-1022,
    -0x1p-1023,
    -0x1p-1074,
    -0.0,
    0.0,
    0x1p-1074,
    0x1p-1023,
    0x1p-1022,
    1e-300,
    1e-17,
    1.0,
    0.7853981633974483,
    1.5707963267948966,
    3.14159265358979323846,
    1.5 * 3.14159265358979323846,
    2.0 * 3.14159265358979323846,
    3.0 * 3.14159265358979323846,
    1e6,
    1e9,
    1e15,
    0x1p52,
    0x1p53,
    1e20,
    1e300,
    INFINITY,
};

static unsigned build_sincos_edge_inputs(uint64_t* out) {
    static const double k_pi = 3.14159265358979323846;
    static const double k_half_pi = 1.5707963267948966;
    static const double k_two_pi = 6.28318530717958647692;
    unsigned n = 0;
    for (unsigned i = 0; i < (unsigned)(sizeof(k_sincos_edge_vals) / sizeof(k_sincos_edge_vals[0])); i++) {
        out[n++] = sincos_test_d2u(k_sincos_edge_vals[i]);
    }
    /* Quadrant boundaries and half-way tie boundaries (e.g. nextafter(pi, 0) tests
     * trunc(t + copysign(0.5, t)) != FRINTA(t) on AArch64). */
    out[n++] = sincos_test_d2u(nextafter(k_half_pi, 0.0));
    out[n++] = sincos_test_d2u(nextafter(k_half_pi, INFINITY));
    out[n++] = sincos_test_d2u(nextafter(-k_half_pi, 0.0));
    out[n++] = sincos_test_d2u(nextafter(-k_half_pi, -INFINITY));
    out[n++] = sincos_test_d2u(nextafter(k_pi, 0.0));
    out[n++] = sincos_test_d2u(nextafter(k_pi, INFINITY));
    out[n++] = sincos_test_d2u(nextafter(-k_pi, 0.0));
    out[n++] = sincos_test_d2u(nextafter(-k_pi, -INFINITY));
    out[n++] = sincos_test_d2u(nextafter(k_two_pi, 0.0));
    out[n++] = sincos_test_d2u(nextafter(-k_two_pi, 0.0));
    out[n++] = sincos_test_d2u(nextafter(3.0 * k_pi, 0.0));
    out[n++] = sincos_test_d2u(nextafter(-3.0 * k_pi, 0.0));
    /* Distinct NaN payloads (qNaN & sNaN, positive & negative). */
    out[n++] = UINT64_C(0x7ff8000000001234);
    out[n++] = UINT64_C(0xfff800000000abcd);
    out[n++] = UINT64_C(0x7ff0000000000001);
    out[n++] = UINT64_C(0xfff0000000000042);
    return n;
}

static void verify_sincos_vs_inline(const char* arch, const char* tag, uint8_t callee, const uint64_t* inputs,
                                    unsigned n, const uint8_t* out) {
    for (unsigned i = 0; i < n; i++) {
        double x = sincos_test_u2d(inputs[i]);
        double ref = (callee == EIR2_MATH_SIN) ? sincos_ref_sin(x) : sincos_ref_sin(x + 1.5707963267948966);
        uint64_t want = sincos_test_d2u(ref);
        for (unsigned form = 0; form < 4u; form++) {
            uint64_t got = 0;
            memcpy(&got, out + ((size_t)i * 4u + form) * 8u, 8);
            CHECK(got == want, "%s %s mismatch (%s i=%u form=%u x=0x%016llx): got=0x%016llx want=0x%016llx", arch,
                  callee == EIR2_MATH_SIN ? "sin" : "cos", tag, i, form, (unsigned long long)inputs[i],
                  (unsigned long long)got, (unsigned long long)want);
        }
    }
}
