#pragma once

/*
 * eir2_exp2_test_common.h — shared edge-case inputs and bit-exact output
 * verifier for x86-64 and AArch64 exp2.f64 stub tests.
 */

static uint64_t exp2_test_d2u(double v) {
    uint64_t b = 0;
    memcpy(&b, &v, 8);
    return b;
}

static double exp2_test_u2d(uint64_t b) {
    double v = 0.0;
    memcpy(&v, &b, 8);
    return v;
}

static unsigned build_exp2_edge_inputs(uint64_t* out) {
    static const double k_vals[] = {
        -INFINITY, -1e20, -1024.0, -1023.0, -1022.5, -1022.0, -10.75, -1.0,   -0.5,   -1e-17, -1e-300, -0.0,
        0.0,       0.125, 0.5,     1.0,     10.75,   100.25,  1023.0, 1023.5, 1024.0, 1025.0, 1e20,    INFINITY,
    };
    unsigned n = 0;
    for (unsigned i = 0; i < (unsigned)(sizeof(k_vals) / sizeof(k_vals[0])); i++) {
        out[n++] = exp2_test_d2u(k_vals[i]);
    }
    out[n++] = exp2_test_d2u(nextafter(-1023.0, -INFINITY));
    out[n++] = exp2_test_d2u(nextafter(-1023.0, 0.0));
    out[n++] = exp2_test_d2u(nextafter(-1022.0, -INFINITY));
    out[n++] = exp2_test_d2u(nextafter(-1022.0, 0.0));
    out[n++] = exp2_test_d2u(nextafter(1024.0, 0.0));
    out[n++] = exp2_test_d2u(nextafter(1024.0, INFINITY));
    out[n++] = exp2_test_d2u(-0x1p-54);
    out[n++] = UINT64_C(0x7ff8000000001234); /* positive qNaN payload */
    out[n++] = UINT64_C(0xfff800000000abcd); /* negative qNaN payload */
    out[n++] = UINT64_C(0x7ff0000000000001); /* positive sNaN payload */
    out[n++] = UINT64_C(0xfff0000000000042); /* negative sNaN payload */
    return n;
}

static void verify_exp2_nan_payloads(const char* arch, const char* tag, const uint64_t* inputs, unsigned n,
                                     const uint8_t* out) {
    for (unsigned i = n - 4u; i < n; i++) {
        for (unsigned form = 0; form < 4u; form++) {
            uint64_t got = 0;
            memcpy(&got, out + ((size_t)i * 4u + form) * 8u, 8);
            CHECK(got == inputs[i], "%s exp2 NaN payload altered (%s i=%u form=%u): 0x%016llx != 0x%016llx", arch, tag,
                  i, form, (unsigned long long)got, (unsigned long long)inputs[i]);
        }
    }
}

static void verify_exp2_vs_inline(const char* arch, const uint64_t* inputs, unsigned n, const uint8_t* out) {
    for (unsigned i = 0; i < n; i++) {
        uint64_t want = exp2_test_d2u(eir_inline_exp2(exp2_test_u2d(inputs[i])));
        uint64_t got = 0;
        memcpy(&got, out + (size_t)i * 32u, 8);
        CHECK(got == want, "%s exp2 vs eir_inline_exp2 mismatch (i=%u): 0x%016llx != 0x%016llx", arch, i,
              (unsigned long long)got, (unsigned long long)want);
    }
}

static void verify_exp2_edge_outputs(const char* arch, const char* tag, uint8_t flags, const uint64_t* inputs,
                                     unsigned n, const uint8_t* out) {
    verify_exp2_nan_payloads(arch, tag, inputs, n, out);
    if (flags == 0u) {
        verify_exp2_vs_inline(arch, inputs, n, out);
    }
}
