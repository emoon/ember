#pragma once

/*
 * ember_eir2_a64_asm.h — dependency-free pure-C AArch64 + NEON instruction
 * encoder shared by tools/ember_eir2_jit_a64.c and
 * tests/test_eir2_jit_a64_encode.c (ADR 0008, issue #136).
 *
 * Every emitter produces one or more 32-bit little-endian AArch64 words.
 * Frame SP helpers transparently widen offsets past the 12-bit scaled
 * immediate range using scratch GPR S3G (x15) so functions with up to
 * EIR2_MAX_SLOTS (4096) INT/VEC slots compile without range overflow.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Cap generated code size well below the 2 GiB / 4 GiB branch & ADRP ceilings. */
#ifndef EIR2_JIT_MAX_CODE_BYTES
#define EIR2_JIT_MAX_CODE_BYTES (256u * 1024u * 1024u)
#endif

typedef struct {
    uint8_t* buf;
    size_t len;
    size_t cap;
    int oom;
    int range_err;
    /* Per-block physical-GPR known zero-extended width (bits): 0 = unknown,
     * 1..32 = bits [w..63] guaranteed 0 by emitted instructions in this block. */
    uint8_t gpr_zext[32];
    uint32_t gpr_gen[32];
    uint32_t nzcv_gen;
} A64Asm;

static inline void a64_gpr_set_zext(A64Asm* a, int rd, uint8_t bits) {
    if ((unsigned)rd < 31u) {
        a->gpr_zext[rd] = bits;
        a->gpr_gen[rd]++;
    }
}

static inline int a64_gpr_is_zext(const A64Asm* a, int r, unsigned bits) {
    if (r == 31) {
        return 1;
    }
    return (unsigned)r < 31u && a->gpr_zext[r] != 0u && a->gpr_zext[r] <= bits;
}

static inline uint8_t a64_u64_zext_width(uint64_t v) {
    if (v <= 1u) {
        return 1u;
    }
    if (v <= 0xffu) {
        return 8u;
    }
    if (v <= 0xffffu) {
        return 16u;
    }
    return (v <= 0xffffffffull) ? 32u : 0u;
}

static inline void a64_track_reset(A64Asm* a) {
    memset(a->gpr_zext, 0, sizeof(a->gpr_zext));
    a->nzcv_gen++;
}

static inline void a64_reserve(A64Asm* a, size_t n) {
    if (a->oom)
        return;
    if (n > EIR2_JIT_MAX_CODE_BYTES || a->len > EIR2_JIT_MAX_CODE_BYTES - n) {
        a->oom = 1;
        return;
    }
    if (a->len + n <= a->cap)
        return;
    size_t nc = a->cap ? a->cap * 2u : 4096u;
    while (nc < a->len + n)
        nc *= 2u;
    if (nc > EIR2_JIT_MAX_CODE_BYTES)
        nc = EIR2_JIT_MAX_CODE_BYTES;
    uint8_t* nb = (uint8_t*)realloc(a->buf, nc);
    if (!nb) {
        a->oom = 1;
        return;
    }
    a->buf = nb;
    a->cap = nc;
}

static inline void a64_e32(A64Asm* a, uint32_t w) {
    a64_reserve(a, 4);
    if (a->oom)
        return;
    a->buf[a->len++] = (uint8_t)(w & 0xffu);
    a->buf[a->len++] = (uint8_t)((w >> 8) & 0xffu);
    a->buf[a->len++] = (uint8_t)((w >> 16) & 0xffu);
    a->buf[a->len++] = (uint8_t)((w >> 24) & 0xffu);
}

static inline void a64_e64(A64Asm* a, uint64_t v) {
    a64_e32(a, (uint32_t)v);
    a64_e32(a, (uint32_t)(v >> 32));
}

static inline void a64_patch32(A64Asm* a, size_t at, uint32_t w) {
    if (a->oom || at + 4u > a->len)
        return;
    a->buf[at] = (uint8_t)(w & 0xffu);
    a->buf[at + 1] = (uint8_t)((w >> 8) & 0xffu);
    a->buf[at + 2] = (uint8_t)((w >> 16) & 0xffu);
    a->buf[at + 3] = (uint8_t)((w >> 24) & 0xffu);
}

static inline int a64_fits_signed(int64_t v, unsigned bits) {
    int64_t lo = -(INT64_C(1) << (bits - 1u));
    int64_t hi = (INT64_C(1) << (bits - 1u)) - 1;
    return v >= lo && v <= hi;
}

/* ---- Condition codes (invert == cc ^ 1) ---------------------------------- */

#define A64_CC_EQ 0
#define A64_CC_NE 1
#define A64_CC_HS 2
#define A64_CC_LO 3
#define A64_CC_MI 4
#define A64_CC_PL 5
#define A64_CC_VS 6
#define A64_CC_VC 7
#define A64_CC_HI 8
#define A64_CC_LS 9
#define A64_CC_GE 10
#define A64_CC_LT 11
#define A64_CC_GT 12
#define A64_CC_LE 13

#define A64_ZR 31 /* XZR/WZR in shifted-register & logical forms */
#define A64_SP 31 /* SP in add/sub immediate & base-register forms */

/* ---- Data processing (GPR) ----------------------------------------------- */

/* MOVZ/MOVN/MOVK: opc 0=MOVN, 2=MOVZ, 3=MOVK. */
static inline void a64_mov_wide(A64Asm* a, int sf, int opc, int Rd, uint16_t imm, int shift) {
    a64_e32(a, ((uint32_t)sf << 31) | ((uint32_t)opc << 29) | (0x25u << 23) | ((uint32_t)shift << 21)
                   | ((uint32_t)imm << 5) | (uint32_t)Rd);
    if (opc == 2) {
        uint64_t v = (uint64_t)imm << (16 * shift);
        if (!sf) {
            v &= 0xffffffffull;
        }
        a64_gpr_set_zext(a, Rd, a64_u64_zext_width(v));
    } else {
        a64_gpr_set_zext(a, Rd, sf ? 0u : 32u);
    }
}

/* Number of MOVZ/MOVN/MOVK instructions emitted by a64_mov_ri(a, Rd, imm). */
static inline unsigned a64_mov_ri_insns(uint64_t imm) {
    if (imm == 0u) {
        return 1u;
    }
    unsigned nz = 0u, no = 0u;
    for (int i = 0; i < 4; i++) {
        uint16_t h = (uint16_t)(imm >> (16 * i));
        nz += (h != 0u);
        no += (h != 0xffffu);
    }
    return (no == 0u) ? 1u : (no < nz ? no : nz);
}

static inline int a64_addsub_imm12_ok(uint64_t u) {
    return u <= 0xfffu || ((u & 0xfffu) == 0u && (u >> 12) <= 0xfffu);
}

static inline int a64_addsub_imm_ok(uint64_t val, int sf) {
    uint64_t u = sf ? val : (val & 0xffffffffull);
    if (a64_addsub_imm12_ok(u)) {
        return 1;
    }
    uint64_t neg = sf ? (0ull - u) : ((0ull - u) & 0xffffffffull);
    return neg != 0u && a64_addsub_imm12_ok(neg);
}

/* Materialize a 64-bit constant using MOVZ/MOVN + minimal MOVKs. */
static inline void a64_mov_ri(A64Asm* a, int Rd, uint64_t imm) {
    if (imm == 0) {
        a64_mov_wide(a, 1, 2, Rd, 0, 0);
        return;
    }
    unsigned nz = 0, no = 0;
    for (int i = 0; i < 4; i++) {
        uint16_t h = (uint16_t)(imm >> (16 * i));
        if (h != 0)
            nz++;
        if (h != 0xffffu)
            no++;
    }
    if (no < nz) {
        uint64_t inv = ~imm;
        int first = -1;
        for (int i = 0; i < 4 && first < 0; i++) {
            if ((uint16_t)(inv >> (16 * i)))
                first = i;
        }
        if (first < 0) {
            a64_mov_wide(a, 1, 0, Rd, 0, 0); /* movn Rd, #0 == ~0 */
            return;
        }
        a64_mov_wide(a, 1, 0, Rd, (uint16_t)(inv >> (16 * first)), first);
        for (int i = 0; i < 4; i++) {
            if (i == first)
                continue;
            uint16_t h = (uint16_t)(imm >> (16 * i));
            if (h != 0xffffu)
                a64_mov_wide(a, 1, 3, Rd, h, i);
        }
        a64_gpr_set_zext(a, Rd, a64_u64_zext_width(imm));
        return;
    }
    int first = -1;
    for (int i = 0; i < 4 && first < 0; i++) {
        if ((uint16_t)(imm >> (16 * i)))
            first = i;
    }
    a64_mov_wide(a, 1, 2, Rd, (uint16_t)(imm >> (16 * first)), first);
    for (int i = first + 1; i < 4; i++) {
        uint16_t h = (uint16_t)(imm >> (16 * i));
        if (h)
            a64_mov_wide(a, 1, 3, Rd, h, i);
    }
    a64_gpr_set_zext(a, Rd, a64_u64_zext_width(imm));
}

/* ADD/SUB (immediate). Rd/Rn == 31 means SP when S == 0; Rd == 31 means ZR when S == 1. */
static inline void a64_addsub_imm(A64Asm* a, int sf, int op, int S, int Rd, int Rn, uint32_t imm12, int sh) {
    a64_e32(a, ((uint32_t)sf << 31) | ((uint32_t)op << 30) | ((uint32_t)S << 29) | (0x22u << 23) | ((uint32_t)sh << 22)
                   | ((imm12 & 0xfffu) << 10) | ((uint32_t)Rn << 5) | (uint32_t)Rd);
    if (S) {
        a->nzcv_gen++;
    }
    a64_gpr_set_zext(a, Rd, sf ? 0u : 32u);
}

/* ADD/SUB (shifted register); Rd/Rn/Rm == 31 means XZR/WZR. */
static inline void a64_addsub_reg(A64Asm* a, int sf, int op, int S, int Rd, int Rn, int Rm, int shift, int imm6) {
    a64_e32(a, ((uint32_t)sf << 31) | ((uint32_t)op << 30) | ((uint32_t)S << 29) | (0x0Bu << 24)
                   | ((uint32_t)shift << 22) | ((uint32_t)Rm << 16) | ((uint32_t)imm6 << 10) | ((uint32_t)Rn << 5)
                   | (uint32_t)Rd);
    if (S) {
        a->nzcv_gen++;
    }
    a64_gpr_set_zext(a, Rd, sf ? 0u : 32u);
}

/* ADD (extended register), 64-bit: `add Xd, Xn, Wm, uxtw #0`.
 * ADR 0006 §3 / ADR 0008 row 14: bounds guest VA to the 4 GiB window. */
static inline void a64_add_uxtw(A64Asm* a, int Rd, int Rn, int Rm) {
    a64_e32(a, (1u << 31) | (0x0Bu << 24) | (1u << 21) | ((uint32_t)Rm << 16) | (0x2u << 13) | ((uint32_t)Rn << 5)
                   | (uint32_t)Rd);
    a64_gpr_set_zext(a, Rd, 0u);
}

/* ADD/SUB SP, SP, Xm (extended register, UXTX #0). */
static inline void a64_addsub_sp_reg(A64Asm* a, int sub, int Rm) {
    a64_e32(a, (1u << 31) | ((uint32_t)sub << 30) | (0x0Bu << 24) | (1u << 21) | ((uint32_t)Rm << 16) | (0x3u << 13)
                   | (31u << 5) | 31u);
}

/* Adjust SP by `bytes` (16-aligned). Fits up to 16 MiB in 1–2 instructions. */
static inline void a64_adjust_sp(A64Asm* a, int sub, uint32_t bytes, int scratch_g) {
    if (bytes == 0)
        return;
    uint32_t hi = (bytes >> 12) & 0xfffu;
    uint32_t lo = bytes & 0xfffu;
    if ((bytes >> 24) == 0) {
        if (hi)
            a64_addsub_imm(a, 1, sub, 0, A64_SP, A64_SP, hi, 1);
        if (lo)
            a64_addsub_imm(a, 1, sub, 0, A64_SP, A64_SP, lo, 0);
    } else {
        a64_mov_ri(a, scratch_g, bytes);
        a64_addsub_sp_reg(a, sub, scratch_g);
    }
}

/* AND/ORR/EOR/ANDS (shifted register): opc 0=AND, 1=ORR, 2=EOR, 3=ANDS. */
static inline void a64_logic_reg(A64Asm* a, int sf, int opc, int Rd, int Rn, int Rm) {
    a64_e32(a, ((uint32_t)sf << 31) | ((uint32_t)opc << 29) | (0x0Au << 24) | ((uint32_t)Rm << 16) | ((uint32_t)Rn << 5)
                   | (uint32_t)Rd);
    if (opc == 3) {
        a->nzcv_gen++;
    }
    a64_gpr_set_zext(a, Rd, sf ? 0u : 32u);
}

static inline unsigned a64_ctz64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (unsigned)__builtin_ctzll(x);
#else
    unsigned n = 0;
    while ((x & 1u) == 0u) {
        x >>= 1;
        n++;
    }
    return n;
#endif
}

static inline unsigned a64_popcount64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (unsigned)__builtin_popcountll(x);
#else
    unsigned n = 0;
    while (x) {
        x &= x - 1u;
        n++;
    }
    return n;
#endif
}

static inline unsigned a64_bitmask_min_size(uint64_t val, unsigned size) {
    while (size > 2u) {
        unsigned half = size >> 1;
        uint64_t mask = (UINT64_C(1) << half) - 1u;
        if ((val & mask) != ((val >> half) & mask)) {
            break;
        }
        size = half;
    }
    return size;
}

/* Encode an AArch64 logical bitmask immediate for AND/ORR/EOR/ANDS.
 * Returns 1 and writes (N << 12) | (immr << 6) | imms to *out, or 0 if unencodable. */
static inline int a64_try_encode_bitmask_imm(uint64_t val, int sf, uint32_t* out) {
    uint64_t reg_mask = sf ? ~UINT64_C(0) : UINT64_C(0xffffffff);
    val &= reg_mask;
    if (val == 0u || val == reg_mask) {
        return 0;
    }
    unsigned size = a64_bitmask_min_size(val, sf ? 64u : 32u);
    uint64_t elem_mask = (size == 64u) ? ~UINT64_C(0) : ((UINT64_C(1) << size) - 1u);
    uint64_t elem = val & elem_mask;
    unsigned ones = a64_popcount64(elem);
    unsigned start = ((elem & 1u) == 0u) ? a64_ctz64(elem) : ((a64_ctz64((~elem) & elem_mask) + (size - ones)) & (size - 1u));
    unsigned immr = (size - start) & (size - 1u);
    uint64_t base = (UINT64_C(1) << ones) - 1u;
    uint64_t expect = (immr == 0u) ? base : (((base >> immr) | (base << (size - immr))) & elem_mask);
    if (expect != elem) {
        return 0;
    }
    uint32_t N = (size == 64u) ? 1u : 0u;
    uint32_t imms = ((~(size * 2u - 1u)) & 0x3fu) | (uint32_t)(ones - 1u);
    *out = (N << 12) | ((uint32_t)immr << 6) | imms;
    return 1;
}

/* AND/ORR/EOR/ANDS (immediate): opc 0=AND, 1=ORR, 2=EOR, 3=ANDS.
 * n_immr_imms is the 13-bit (N<<12)|(immr<<6)|imms from a64_try_encode_bitmask_imm. */
static inline void a64_logic_imm(A64Asm* a, int sf, int opc, int Rd, int Rn, uint32_t n_immr_imms) {
    a64_e32(a, ((uint32_t)sf << 31) | ((uint32_t)opc << 29) | (0x24u << 23) | ((n_immr_imms & 0x1fffu) << 10)
                   | ((uint32_t)Rn << 5) | (uint32_t)Rd);
    if (opc == 3) {
        a->nzcv_gen++;
    }
    a64_gpr_set_zext(a, Rd, sf ? 0u : 32u);
}

static inline void a64_mov_rr(A64Asm* a, int sf, int Rd, int Rm) {
    if (Rd != Rm || (!sf && !a64_gpr_is_zext(a, Rm, 32u))) {
        uint8_t src_z = (Rm == A64_ZR) ? 1u : ((unsigned)Rm < 31u ? a->gpr_zext[Rm] : 0u);
        a64_logic_reg(a, sf, 1, Rd, A64_ZR, Rm); /* orr Rd, zr, Rm */
        uint8_t dst_z = sf ? src_z : ((src_z != 0u && src_z < 32u) ? src_z : 32u);
        a64_gpr_set_zext(a, Rd, dst_z);
    }
}

static inline uint8_t a64_bfm_zext(int opc, int immr, int imms, int width) {
    uint8_t def = (width == 32) ? 32u : 0u;
    if (opc != 2) {
        return def;
    }
    if (immr == 0 && (unsigned)imms < 32u) {
        return (uint8_t)(imms + 1);
    }
    if (imms == width - 1 && immr > 0 && immr < width) {
        int rem = width - immr;
        return (rem <= 32) ? (uint8_t)rem : 0u;
    }
    return def;
}

/* SBFM/BFM/UBFM (64-bit): opc 0=SBFM, 1=BFM, 2=UBFM. */
static inline void a64_bfm(A64Asm* a, int opc, int Rd, int Rn, int immr, int imms) {
    a64_e32(a, (1u << 31) | ((uint32_t)opc << 29) | (0x26u << 23) | (1u << 22) | (((uint32_t)immr & 63u) << 16)
                   | (((uint32_t)imms & 63u) << 10) | ((uint32_t)Rn << 5) | (uint32_t)Rd);
    a64_gpr_set_zext(a, Rd, a64_bfm_zext(opc, immr, imms, 64));
}

static inline void a64_lsl_imm(A64Asm* a, int Rd, int Rn, unsigned s) {
    if (s == 0) {
        a64_mov_rr(a, 1, Rd, Rn);
        return;
    }
    a64_bfm(a, 2, Rd, Rn, (int)((64u - s) & 63u), (int)(63u - s));
}

static inline void a64_lsr_imm(A64Asm* a, int Rd, int Rn, unsigned s) {
    if (s == 0) {
        a64_mov_rr(a, 1, Rd, Rn);
        return;
    }
    a64_bfm(a, 2, Rd, Rn, (int)s, 63);
}

static inline void a64_asr_imm(A64Asm* a, int Rd, int Rn, unsigned s) {
    if (s == 0) {
        a64_mov_rr(a, 1, Rd, Rn);
        return;
    }
    a64_bfm(a, 0, Rd, Rn, (int)s, 63);
}

static inline void a64_bfm_w(A64Asm* a, int opc, int Rd, int Rn, int immr, int imms) {
    a64_e32(a, ((uint32_t)opc << 29) | (0x26u << 23) | (((uint32_t)immr & 31u) << 16) | (((uint32_t)imms & 31u) << 10)
                   | ((uint32_t)Rn << 5) | (uint32_t)Rd);
    a64_gpr_set_zext(a, Rd, a64_bfm_zext(opc, immr, imms, 32));
}

static inline void a64_lsl_imm32(A64Asm* a, int Rd, int Rn, unsigned s) {
    if (s == 0) {
        a64_mov_rr(a, 0, Rd, Rn);
        return;
    }
    a64_bfm_w(a, 2, Rd, Rn, (int)((32u - s) & 31u), (int)(31u - s));
}

static inline void a64_lsr_imm32(A64Asm* a, int Rd, int Rn, unsigned s) {
    if (s == 0) {
        a64_mov_rr(a, 0, Rd, Rn);
        return;
    }
    a64_bfm_w(a, 2, Rd, Rn, (int)s, 31);
}

static inline void a64_asr_imm32(A64Asm* a, int Rd, int Rn, unsigned s) {
    if (s == 0) {
        a64_mov_rr(a, 0, Rd, Rn);
        return;
    }
    a64_bfm_w(a, 0, Rd, Rn, (int)s, 31);
}

/* TST Wn, #1 (ANDS WZR, Wn, #1): sets Z=1 iff bit 0 of Wn is 0. */
static inline void a64_tst_bit0(A64Asm* a, int Rn) {
    a64_e32(a, 0x7200001fu | ((uint32_t)(Rn & 31) << 5));
    a->nzcv_gen++;
}

static inline void a64_ubfx_w(A64Asm* a, int Rd, int Rn, unsigned bits) {
    if (bits == 0 || bits >= 64u) {
        a64_mov_rr(a, 1, Rd, Rn);
        return;
    }
    a64_bfm(a, 2, Rd, Rn, 0, (int)bits - 1);
}

static inline void a64_sbfx_w(A64Asm* a, int Rd, int Rn, unsigned bits) {
    if (bits == 0 || bits >= 64u) {
        a64_mov_rr(a, 1, Rd, Rn);
        return;
    }
    a64_bfm(a, 0, Rd, Rn, 0, (int)bits - 1);
}

/* MADD/MSUB: Rd = Ra +/- Rn * Rm (sub=1 selects MSUB). */
static inline void a64_madd(A64Asm* a, int sf, int Rd, int Rn, int Rm, int Ra, int sub) {
    a64_e32(a, ((uint32_t)sf << 31) | (0x1Bu << 24) | ((uint32_t)Rm << 16) | ((uint32_t)sub << 15)
                   | ((uint32_t)Ra << 10) | ((uint32_t)Rn << 5) | (uint32_t)Rd);
    a64_gpr_set_zext(a, Rd, sf ? 0u : 32u);
}

/* UDIV (sgn=0) / SDIV (sgn=1). Returns 0 on div-by-zero; INT_MIN/-1 -> INT_MIN. */
static inline void a64_divr(A64Asm* a, int sf, int Rd, int Rn, int Rm, int sgn) {
    a64_e32(a, ((uint32_t)sf << 31) | (0xD6u << 21) | ((uint32_t)Rm << 16) | (1u << 11) | ((uint32_t)sgn << 10)
                   | ((uint32_t)Rn << 5) | (uint32_t)Rd);
    a64_gpr_set_zext(a, Rd, sf ? 0u : 32u);
}

/* LSLV (op2=0), LSRV (op2=1), ASRV (op2=2). */
static inline void a64_shiftv(A64Asm* a, int sf, int Rd, int Rn, int Rm, int op2) {
    a64_e32(a, ((uint32_t)sf << 31) | (0xD6u << 21) | ((uint32_t)Rm << 16) | (0x2u << 12) | ((uint32_t)op2 << 10)
                   | ((uint32_t)Rn << 5) | (uint32_t)Rd);
    a64_gpr_set_zext(a, Rd, sf ? 0u : 32u);
}

static inline uint8_t a64_gpr_zext_of(const A64Asm* a, int r) {
    if (r == A64_ZR) {
        return 1u;
    }
    return ((unsigned)r < 31u) ? a->gpr_zext[r] : 0u;
}

static inline uint8_t a64_zext_clamp_w(int sf, uint8_t z) {
    if (sf) {
        return z;
    }
    return (z == 0u || z > 32u) ? 32u : z;
}

static inline uint8_t a64_csel_zext(const A64Asm* a, int sf, int Rn, int Rm, int op2) {
    uint8_t z = 0u;
    if (op2 == 1 && Rn == A64_ZR && Rm == A64_ZR) {
        return 1u;
    }
    if (op2 == 0) {
        uint8_t zn = a64_gpr_zext_of(a, Rn);
        uint8_t zm = a64_gpr_zext_of(a, Rm);
        if (zn != 0u && zm != 0u) {
            z = (zn > zm) ? zn : zm;
        }
    }
    return a64_zext_clamp_w(sf, z);
}

/* CSEL (op2=0) / CSINC (op2=1). */
static inline void a64_csel(A64Asm* a, int sf, int Rd, int Rn, int Rm, int cond, int op2) {
    uint8_t z = a64_csel_zext(a, sf, Rn, Rm, op2);
    a64_e32(a, ((uint32_t)sf << 31) | (0xD4u << 21) | ((uint32_t)Rm << 16) | ((uint32_t)cond << 12)
                   | ((uint32_t)op2 << 10) | ((uint32_t)Rn << 5) | (uint32_t)Rd);
    a64_gpr_set_zext(a, Rd, z);
}

static inline void a64_cset(A64Asm* a, int Rd, int cond) {
    a64_csel(a, 1, Rd, A64_ZR, A64_ZR, cond ^ 1, 1); /* csinc Rd, xzr, xzr, !cond */
}

/* ---- Branches, PC-relative addressing, and traps ------------------------- */

static inline uint32_t a64_enc_b(int32_t words) {
    return 0x14000000u | ((uint32_t)words & 0x03ffffffu);
}

static inline uint32_t a64_enc_bl(int32_t words) {
    return 0x94000000u | ((uint32_t)words & 0x03ffffffu);
}

static inline uint32_t a64_enc_bcond(int32_t words, int cond) {
    return 0x54000000u | (((uint32_t)words & 0x7ffffu) << 5) | (uint32_t)cond;
}

static inline uint32_t a64_enc_cbz(int sf, int nz, int Rt, int32_t words) {
    return ((uint32_t)sf << 31) | (nz ? 0x35000000u : 0x34000000u) | (((uint32_t)words & 0x7ffffu) << 5) | (uint32_t)Rt;
}

/* TBZ / TBNZ Wt, #0, label (14-bit signed word displacement = +/- 32 KiB). */
static inline uint32_t a64_enc_tbz0(int nz, int Rt, int32_t words) {
    return (nz ? 0x37000000u : 0x36000000u) | (((uint32_t)words & 0x3fffu) << 5) | (uint32_t)Rt;
}

static inline void a64_blr(A64Asm* a, int Rn) {
    a64_e32(a, 0xD63F0000u | ((uint32_t)Rn << 5));
    a64_track_reset(a);
}

static inline void a64_br(A64Asm* a, int Rn) {
    a64_e32(a, 0xD61F0000u | ((uint32_t)Rn << 5));
}

static inline void a64_ret(A64Asm* a) {
    a64_e32(a, 0xD65F03C0u);
}

static inline void a64_brk(A64Asm* a, uint16_t imm16) {
    a64_e32(a, 0xD4200000u | ((uint32_t)imm16 << 5));
}

/* ADRP Xd, #pages (page offset, +/- 4 GiB; requires 4 KiB-aligned code base). */
static inline uint32_t a64_enc_adrp(int Rd, int32_t pages) {
    uint32_t u = (uint32_t)pages;
    return 0x90000000u | ((u & 3u) << 29) | (((u >> 2) & 0x7ffffu) << 5) | (uint32_t)Rd;
}

/* LDRSW Xt, [Xn, Xm, LSL #2] — signed 32-bit table offset load. */
static inline void a64_ldrsw_reg_lsl2(A64Asm* a, int Rt, int Rn, int Rm) {
    a64_e32(a, 0xB8A07800u | ((uint32_t)Rm << 16) | ((uint32_t)Rn << 5) | (uint32_t)Rt);
    a64_gpr_set_zext(a, Rt, 0u);
}

static inline size_t a64_hole(A64Asm* a) {
    size_t at = a->len;
    a64_e32(a, 0);
    return at;
}

static inline int64_t a64_hole_words(A64Asm* a, size_t at) {
    int64_t words = ((int64_t)a->len - (int64_t)at) / 4;
    if (!a64_fits_signed(words, 19))
        a->range_err = 1;
    return words;
}

static inline void a64_patch_bcond(A64Asm* a, size_t at, int cond) {
    a64_patch32(a, at, a64_enc_bcond((int32_t)a64_hole_words(a, at), cond));
    a64_track_reset(a);
}

static inline void a64_patch_b(A64Asm* a, size_t at) {
    int64_t words = ((int64_t)a->len - (int64_t)at) / 4;
    if (!a64_fits_signed(words, 26))
        a->range_err = 1;
    a64_patch32(a, at, a64_enc_b((int32_t)words));
    a64_track_reset(a);
}

static inline void a64_patch_cbz(A64Asm* a, size_t at, int sf, int nz, int Rt) {
    a64_patch32(a, at, a64_enc_cbz(sf, nz, Rt, (int32_t)a64_hole_words(a, at)));
    a64_track_reset(a);
}

/* ---- System registers (FPCR / TPIDR_EL0) --------------------------------- */

static inline void a64_mrs_tpidr_el0(A64Asm* a, int Rt) {
    a64_e32(a, 0xD53BD040u | (uint32_t)Rt);
    a64_gpr_set_zext(a, Rt, 0u);
}

static inline void a64_mrs_fpcr(A64Asm* a, int Rt) {
    a64_e32(a, 0xD53B4400u | (uint32_t)Rt);
    a64_gpr_set_zext(a, Rt, 0u);
}

static inline void a64_msr_fpcr(A64Asm* a, int Rt) {
    a64_e32(a, 0xD51B4400u | (uint32_t)Rt);
}

/* ---- Load / store -------------------------------------------------------- */

/* Scaled unsigned-offset form [Rn, #scaled*access_size]; Rn == 31 means SP. */
static inline uint32_t a64_enc_ldst_uimm(int size, int V, int opc, int Rt, int Rn, uint32_t scaled) {
    return ((uint32_t)size << 30) | (0x7u << 27) | ((uint32_t)V << 26) | (1u << 24) | ((uint32_t)opc << 22)
           | ((scaled & 0xfffu) << 10) | ((uint32_t)Rn << 5) | (uint32_t)Rt;
}

static inline void a64_track_gpr_load(A64Asm* a, int size, int V, int opc, int Rt) {
    if (!V && opc == 1) {
        static const uint8_t k_ld_z[4] = { 8u, 16u, 32u, 0u };
        a64_gpr_set_zext(a, Rt, k_ld_z[size & 3]);
    }
}

static inline void a64_ldst_uimm(A64Asm* a, int size, int V, int opc, int Rt, int Rn, uint32_t scaled) {
    a64_e32(a, a64_enc_ldst_uimm(size, V, opc, Rt, Rn, scaled));
    a64_track_gpr_load(a, size, V, opc, Rt);
}

/* Pack (size, V, opc) for unscaled load/store emitters. */
static inline uint32_t a64_ldst_mode(int size, int V, int opc) {
    return ((uint32_t)size << 30) | ((uint32_t)V << 26) | ((uint32_t)opc << 22);
}

/* Unscaled signed-offset form [Rn, #imm9] (-256..+255, arbitrary alignment). */
static inline void a64_ldst_simm9(A64Asm* a, uint32_t mode, int Rt, int Rn, int imm9) {
    a64_e32(a, mode | (0x7u << 27) | (((uint32_t)imm9 & 0x1ffu) << 12) | ((uint32_t)Rn << 5) | (uint32_t)Rt);
    a64_track_gpr_load(a, (int)(mode >> 30), (int)((mode >> 26) & 1u), (int)((mode >> 22) & 3u), Rt);
}

/* Signed-offset pair load/store [sp, #off] for 64-bit GPR (V=0, opc=2) or
 * 64-bit FP D-reg (V=1, opc=1); `off` must be 8-byte aligned in [-512, 504]. */
static inline void a64_ldp_stp64_sp(A64Asm* a, int V, int is_load, int Rt, int Rt2, int32_t off) {
    uint32_t opc = V ? 1u : 2u;
    uint32_t imm7 = ((uint32_t)(off / 8)) & 0x7fu;
    a64_e32(a, (opc << 30) | (0x5u << 27) | ((uint32_t)V << 26) | (0x2u << 23) | ((uint32_t)is_load << 22)
                   | (imm7 << 15) | ((uint32_t)Rt2 << 10) | (31u << 5) | (uint32_t)Rt);
    if (!V && is_load) {
        a64_gpr_set_zext(a, Rt, 0u);
        a64_gpr_set_zext(a, Rt2, 0u);
    }
}

/* Signed-offset pair load/store [sp, #off] for 128-bit Q-reg (V=1, opc=2);
 * `off` must be 16-byte aligned in [-1024, 1008]. */
static inline void a64_ldp_stp128_sp(A64Asm* a, int is_load, int Rt, int Rt2, int32_t off) {
    uint32_t imm7 = ((uint32_t)(off / 16)) & 0x7fu;
    a64_e32(a, (2u << 30) | (0x5u << 27) | (1u << 26) | (0x2u << 23) | ((uint32_t)is_load << 22) | (imm7 << 15)
                   | ((uint32_t)Rt2 << 10) | (31u << 5) | (uint32_t)Rt);
}

/* Register-offset form [Rn, Wm, UXTW #0] — ADR 0006 §3 guest-memory containment. */
static inline void a64_ldst_reg_uxtw(A64Asm* a, int size, int V, int opc, int Rt, int Rn, int Rm) {
    a64_e32(a, ((uint32_t)size << 30) | (0x7u << 27) | ((uint32_t)V << 26) | ((uint32_t)opc << 22) | (1u << 21)
                   | ((uint32_t)Rm << 16) | (0x2u << 13) | (0x2u << 10) | ((uint32_t)Rn << 5) | (uint32_t)Rt);
    a64_track_gpr_load(a, size, V, opc, Rt);
}

/* Post-index form [Rn], #imm9 (memset store loop). */
static inline void a64_ldst_post(A64Asm* a, int size, int V, int opc, int Rt, int Rn, int imm9) {
    a64_e32(a, ((uint32_t)size << 30) | (0x7u << 27) | ((uint32_t)V << 26) | ((uint32_t)opc << 22)
                   | (((uint32_t)imm9 & 0x1ffu) << 12) | (1u << 10) | ((uint32_t)Rn << 5) | (uint32_t)Rt);
    a64_gpr_set_zext(a, Rn, 0u);
    a64_track_gpr_load(a, size, V, opc, Rt);
}

/* PC-relative literal load: opc 0=32-bit, 1=64-bit, 2=128-bit (V=1). */
static inline uint32_t a64_enc_ldr_lit(int opc, int V, int Rt, int32_t words) {
    return ((uint32_t)opc << 30) | (0x3u << 27) | ((uint32_t)V << 26) | (((uint32_t)words & 0x7ffffu) << 5)
           | (uint32_t)Rt;
}

/* Arbitrary SP-relative load/store supporting large frames (up to 16 MiB).
 * Uses `addr_tmp` ONLY when `off` exceeds the scaled 12-bit immediate range. */
static inline void a64_ldst_sp(A64Asm* a, int size, int V, int opc, unsigned scale, int Rt, int32_t off, int addr_tmp) {
    uint32_t uoff = (uint32_t)off;
    uint32_t scaled = uoff / scale;
    if (off >= 0 && (uoff % scale) == 0 && scaled <= 0xfffu) {
        a64_ldst_uimm(a, size, V, opc, Rt, A64_SP, scaled);
        return;
    }
    uint32_t hi = (uoff >> 12) & 0xfffu;
    uint32_t lo = uoff & 0xfffu;
    if ((uoff >> 24) == 0 && (lo % scale) == 0) {
        a64_addsub_imm(a, 1, 0, 0, addr_tmp, A64_SP, hi, 1); /* add tmp, sp, #hi, lsl #12 */
        a64_ldst_uimm(a, size, V, opc, Rt, addr_tmp, lo / scale);
    } else {
        a64_mov_ri(a, addr_tmp, uoff);
        a64_e32(a, (1u << 31) | (0x0Bu << 24) | (1u << 21) | ((uint32_t)addr_tmp << 16) | (0x3u << 13) | (31u << 5)
                       | (uint32_t)addr_tmp); /* add tmp, sp, tmp, uxtx */
        a64_gpr_set_zext(a, addr_tmp, 0u);
        a64_ldst_uimm(a, size, V, opc, Rt, addr_tmp, 0);
    }
}

/* ---- Scalar FP ----------------------------------------------------------- */

#define A64_FP_S 0
#define A64_FP_D 1

#define A64_FP1_FMOV 0x00
#define A64_FP1_FABS 0x01
#define A64_FP1_FNEG 0x02
#define A64_FP1_FSQRT 0x03
#define A64_FP1_FCVT_S 0x04
#define A64_FP1_FCVT_D 0x05
#define A64_FP1_FRINTP 0x09
#define A64_FP1_FRINTM 0x0A
#define A64_FP1_FRINTZ 0x0B
#define A64_FP1_FRINTA 0x0C
#define A64_FP1_FRINTI 0x0F

#define A64_FP2_FMUL 0x0
#define A64_FP2_FDIV 0x1
#define A64_FP2_FADD 0x2
#define A64_FP2_FSUB 0x3
#define A64_FP2_FMAXNM 0x6
#define A64_FP2_FMINNM 0x7

static inline void a64_fp2(A64Asm* a, int type, int opcode, int Rd, int Rn, int Rm) {
    a64_e32(a, (0x1Eu << 24) | ((uint32_t)type << 22) | (1u << 21) | ((uint32_t)Rm << 16) | ((uint32_t)opcode << 12)
                   | (0x2u << 10) | ((uint32_t)Rn << 5) | (uint32_t)Rd);
}

/* Scalar FMADD Rd, Rn, Rm, Ra  (Rd = Ra + Rn * Rm). */
static inline void a64_fmadd(A64Asm* a, int type, int Rd, int Rn, int Rm, int Ra) {
    a64_e32(a, (0x1Fu << 24) | ((uint32_t)type << 22) | ((uint32_t)Rm << 16) | ((uint32_t)Ra << 10)
                   | ((uint32_t)Rn << 5) | (uint32_t)Rd);
}

static inline void a64_fp1(A64Asm* a, int type, int opcode, int Rd, int Rn) {
    a64_e32(a, (0x1Eu << 24) | ((uint32_t)type << 22) | (1u << 21) | ((uint32_t)opcode << 15) | (0x10u << 10)
                   | ((uint32_t)Rn << 5) | (uint32_t)Rd);
}

static inline void a64_fmov_imm(A64Asm* a, int type, int Rd, uint8_t imm8) {
    a64_e32(a, 0x1E201000u | ((uint32_t)type << 22) | ((uint32_t)imm8 << 13) | (uint32_t)Rd);
}

static inline int a64_try_encode_fp_imm8(uint64_t bits, int is32, uint8_t* out_imm8) {
    if (is32) {
        uint32_t u = (uint32_t)bits;
        uint32_t exp_u = (u >> 23) & 0xffu;
        uint32_t mant = u & 0x7fffffu;
        if ((mant & 0x7ffffu) != 0u || exp_u < 124u || exp_u > 131u) {
            return 0;
        }
        uint32_t sign = u >> 31;
        uint32_t b = (exp_u < 128u) ? 1u : 0u;
        *out_imm8 = (uint8_t)((sign << 7) | (b << 6) | ((exp_u & 3u) << 4) | (mant >> 19));
        return 1;
    }
    uint32_t exp_u = (uint32_t)((bits >> 52) & 0x7ffu);
    uint64_t mant = bits & ((UINT64_C(1) << 52) - 1u);
    if ((mant & ((UINT64_C(1) << 48) - 1u)) != 0u || exp_u < 1020u || exp_u > 1027u) {
        return 0;
    }
    uint32_t sign = (uint32_t)(bits >> 63);
    uint32_t b = (exp_u < 1024u) ? 1u : 0u;
    *out_imm8 = (uint8_t)((sign << 7) | (b << 6) | ((exp_u & 3u) << 4) | (uint32_t)(mant >> 48));
    return 1;
}

static inline void a64_fcmp_rr(A64Asm* a, int type, int Rn, int Rm) {
    a64_e32(a, (0x1Eu << 24) | ((uint32_t)type << 22) | (1u << 21) | ((uint32_t)Rm << 16) | (0x8u << 10)
                   | ((uint32_t)Rn << 5));
    a->nzcv_gen++;
}

static inline void a64_fcmp_zero(A64Asm* a, int type, int Rn) {
    a64_e32(a, (0x1Eu << 24) | ((uint32_t)type << 22) | (1u << 21) | (0x8u << 10) | ((uint32_t)Rn << 5) | 0x8u);
    a->nzcv_gen++;
}

static inline void a64_fcsel(A64Asm* a, int type, int Rd, int Rn, int Rm, int cond) {
    a64_e32(a, (0x1Eu << 24) | ((uint32_t)type << 22) | (1u << 21) | ((uint32_t)Rm << 16) | ((uint32_t)cond << 12)
                   | (0x3u << 10) | ((uint32_t)Rn << 5) | (uint32_t)Rd);
}

static inline void a64_fpint(A64Asm* a, int sf, int type, int rmode, int opcode, int Rd, int Rn) {
    a64_e32(a, ((uint32_t)sf << 31) | (0x1Eu << 24) | ((uint32_t)type << 22) | (1u << 21) | ((uint32_t)rmode << 19)
                   | ((uint32_t)opcode << 16) | ((uint32_t)Rn << 5) | (uint32_t)Rd);
    /* Opcodes 0/1 (FCVTZS/U), 4/5 (FCVTAS/U), and 6 (FMOV FP->GPR) write GPR Rd. */
    if ((unsigned)opcode < 8u && (((1u << (unsigned)opcode) & 0x73u) != 0u)) {
        a64_gpr_set_zext(a, Rd, sf ? 0u : 32u);
    }
}

static inline void a64_fmov_x_to_d(A64Asm* a, int Rd, int Rn) {
    a64_fpint(a, 1, A64_FP_D, 0, 7, Rd, Rn);
}
static inline void a64_fmov_d_to_x(A64Asm* a, int Rd, int Rn) {
    a64_fpint(a, 1, A64_FP_D, 0, 6, Rd, Rn);
}
static inline void a64_fmov_w_to_s(A64Asm* a, int Rd, int Rn) {
    a64_fpint(a, 0, A64_FP_S, 0, 7, Rd, Rn);
}
static inline void a64_fmov_s_to_w(A64Asm* a, int Rd, int Rn) {
    a64_fpint(a, 0, A64_FP_S, 0, 6, Rd, Rn);
}

/* ---- NEON (AdvSIMD) ------------------------------------------------------ */

static inline void a64_simd3(A64Asm* a, int Q, int U, int size, int opcode, int Rd, int Rn, int Rm) {
    a64_e32(a, ((uint32_t)Q << 30) | ((uint32_t)U << 29) | (0x0Eu << 24) | ((uint32_t)size << 22) | (1u << 21)
                   | ((uint32_t)Rm << 16) | ((uint32_t)opcode << 11) | (1u << 10) | ((uint32_t)Rn << 5) | (uint32_t)Rd);
}

static inline void a64_simd2(A64Asm* a, int Q, int U, int size, int opcode, int Rd, int Rn) {
    a64_e32(a, ((uint32_t)Q << 30) | ((uint32_t)U << 29) | (0x0Eu << 24) | ((uint32_t)size << 22) | (0x10u << 17)
                   | ((uint32_t)opcode << 12) | (0x2u << 10) | ((uint32_t)Rn << 5) | (uint32_t)Rd);
}

/* INS Vd.S[dl], Vn.S[sl] (ebits==32) or INS Vd.D[dl], Vn.D[sl] (ebits==64). */
static inline void a64_ins_elt(A64Asm* a, unsigned ebits, int Rd, unsigned dlane, int Rn, unsigned slane) {
    uint32_t imm5 = (ebits == 64u) ? ((dlane << 4) | 8u) : ((dlane << 3) | 4u);
    uint32_t imm4 = (ebits == 64u) ? (slane << 3) : (slane << 2);
    a64_e32(a, 0x6E000400u | (imm5 << 16) | (imm4 << 11) | ((uint32_t)Rn << 5) | (uint32_t)Rd);
}

/* INS Vd.S[dl], Wn (ebits==32) or INS Vd.D[dl], Xn (ebits==64). */
static inline void a64_ins_gpr(A64Asm* a, unsigned ebits, int Rd, unsigned dlane, int Rn) {
    uint32_t imm5 = (ebits == 64u) ? ((dlane << 4) | 8u) : ((dlane << 3) | 4u);
    a64_e32(a, 0x4E001C00u | (imm5 << 16) | ((uint32_t)Rn << 5) | (uint32_t)Rd);
}

/* UMOV Wd, Vn.S[lane] (ebits==32) or UMOV Xd, Vn.D[lane] (ebits==64). */
static inline void a64_umov(A64Asm* a, unsigned ebits, int Rd, int Rn, unsigned lane) {
    int Q = (ebits == 64u) ? 1 : 0;
    uint32_t imm5 = (ebits == 64u) ? ((lane << 4) | 8u) : ((lane << 3) | 4u);
    a64_e32(a, ((uint32_t)Q << 30) | (0x0Eu << 24) | (imm5 << 16) | (0x7u << 11) | (1u << 10) | ((uint32_t)Rn << 5)
                   | (uint32_t)Rd);
    a64_gpr_set_zext(a, Rd, (ebits == 32u) ? 32u : 0u);
}

/* Scalar DUP Sd, Vn.S[lane] (ebits==32) or DUP Dd, Vn.D[lane] (ebits==64).
 * Copies a single lane to lane 0 and zeroes all upper bits of Vd. */
static inline void a64_dup_scalar(A64Asm* a, unsigned ebits, int Rd, int Rn, unsigned lane) {
    uint32_t imm5 = (ebits == 64u) ? ((lane << 4) | 8u) : ((lane << 3) | 4u);
    a64_e32(a, 0x5E000400u | (imm5 << 16) | ((uint32_t)Rn << 5) | (uint32_t)Rd);
}

/* Vector DUP Vd.<T>, Vn.<T>[lane] (broadcast). */
static inline void a64_vdup_elt(A64Asm* a, int Q, unsigned ebits, int Rd, int Rn, unsigned lane) {
    uint32_t imm5 = (ebits == 64u) ? ((lane << 4) | 8u) : ((lane << 3) | 4u);
    a64_e32(a, ((uint32_t)Q << 30) | (0x0Eu << 24) | (imm5 << 16) | (1u << 10) | ((uint32_t)Rn << 5) | (uint32_t)Rd);
}

/* Vector move (Q=1: 16B full move; Q=0: 8B move zeroing upper 64 bits). */
static inline void a64_vmov(A64Asm* a, int Q, int Rd, int Rn) {
    if (Rd != Rn || !Q)
        a64_simd3(a, Q, 0, 2, 0x03, Rd, Rn, Rn); /* orr Vd, Vn, Vn */
}

static inline void a64_vzero(A64Asm* a, int Rd) {
    a64_simd3(a, 1, 1, 0, 0x03, Rd, Rd, Rd); /* eor Vd.16b, Vd.16b, Vd.16b */
}

static inline void a64_vnot(A64Asm* a, int Q, int Rd, int Rn) {
    a64_simd2(a, Q, 1, 0, 0x05, Rd, Rn); /* not Vd, Vn */
}

/* NEON FMLA Vd.<T>, Vn.<T>, Vm.<T> (Vd = Vd + Vn * Vm). */
static inline void a64_vfmla(A64Asm* a, int Q, int dbl, int Rd, int Rn, int Rm) {
    a64_simd3(a, Q, 0, dbl, 0x19, Rd, Rn, Rm);
}

/* NEON FMAXNM / FMINNM Vd.<T>, Vn.<T>, Vm.<T>. */
static inline void a64_vfmaxnm(A64Asm* a, int Q, int dbl, int Rd, int Rn, int Rm) {
    a64_simd3(a, Q, 0, dbl, 0x18, Rd, Rn, Rm);
}

static inline void a64_vfminnm(A64Asm* a, int Q, int dbl, int Rd, int Rn, int Rm) {
    a64_simd3(a, Q, 0, 2 | dbl, 0x18, Rd, Rn, Rm);
}

/* TBL Vd.16b, {Vn.16b (, Vn+1.16b if len==1)}, Vm.16b. Out-of-range index bytes yield 0. */
static inline void a64_vtbl(A64Asm* a, int len, int Rd, int Rn, int Rm) {
    a64_e32(a, 0x4E000000u | ((uint32_t)Rm << 16) | ((uint32_t)len << 13) | ((uint32_t)Rn << 5) | (uint32_t)Rd);
}

/* EXT Vd.16b, Vn.16b, Vm.16b, #imm4 (byte extract across 2 vectors). */
static inline void a64_vext(A64Asm* a, int Q, int Rd, int Rn, int Rm, uint32_t imm4) {
    a64_e32(a, ((uint32_t)Q << 30) | (0x2Eu << 24) | ((uint32_t)Rm << 16) | ((imm4 & 0xfu) << 11) | ((uint32_t)Rn << 5)
                   | (uint32_t)Rd);
}

#define A64_PERM_UZP1 1
#define A64_PERM_TRN1 2
#define A64_PERM_ZIP1 3
#define A64_PERM_UZP2 5
#define A64_PERM_TRN2 6
#define A64_PERM_ZIP2 7

static inline void a64_vperm(A64Asm* a, int Q, int size, int opcode, int Rd, int Rn, int Rm) {
    a64_e32(a, ((uint32_t)Q << 30) | (0x0Eu << 24) | ((uint32_t)size << 22) | ((uint32_t)Rm << 16)
                   | ((uint32_t)opcode << 12) | (2u << 10) | ((uint32_t)Rn << 5) | (uint32_t)Rd);
}

static inline void a64_vrev(A64Asm* a, int Q, int size, int U, int opc, int Rd, int Rn) {
    a64_e32(a, ((uint32_t)Q << 30) | ((uint32_t)U << 29) | (0x0Eu << 24) | ((uint32_t)size << 22) | (0x10u << 17)
                   | ((uint32_t)opc << 12) | (2u << 10) | ((uint32_t)Rn << 5) | (uint32_t)Rd);
}

/* Packed integer / bitwise / float NEON helpers. */
static inline void a64_vadd(A64Asm* a, int Q, int size, int Rd, int Rn, int Rm) {
    a64_simd3(a, Q, 0, size, 0x10, Rd, Rn, Rm);
}
static inline void a64_vsub(A64Asm* a, int Q, int size, int Rd, int Rn, int Rm) {
    a64_simd3(a, Q, 1, size, 0x10, Rd, Rn, Rm);
}
static inline void a64_vmul_4s(A64Asm* a, int Rd, int Rn, int Rm) {
    a64_simd3(a, 1, 0, 2, 0x13, Rd, Rn, Rm); /* mul Vd.4s, Vn.4s, Vm.4s */
}
/* AdvSIMD shift by immediate (.4s when ebits==32, .2d when ebits==64). */
static inline void a64_vshift_imm(A64Asm* a, int U, uint32_t imm7, uint32_t opcode, int Rd, int Rn) {
    a64_e32(a, (1u << 30) | ((uint32_t)U << 29) | (0x0Fu << 24) | ((imm7 & 0x7fu) << 16) | (opcode << 11) | (1u << 10)
                   | ((uint32_t)Rn << 5) | (uint32_t)Rd);
}
static inline void a64_vshl_imm(A64Asm* a, unsigned ebits, int Rd, int Rn, unsigned shift) {
    a64_vshift_imm(a, 0, ebits + shift, 0x0Au, Rd, Rn);
}
static inline void a64_vushr_imm(A64Asm* a, unsigned ebits, int Rd, int Rn, unsigned shift) {
    a64_vshift_imm(a, 1, 2u * ebits - shift, 0x00u, Rd, Rn);
}
static inline void a64_vsshr_imm(A64Asm* a, unsigned ebits, int Rd, int Rn, unsigned shift) {
    a64_vshift_imm(a, 0, 2u * ebits - shift, 0x00u, Rd, Rn);
}
/* Vector integer compare a64_simd3 (U, opc) pairs (shared with k_icmp_info). */
#define A64_VCM_EQ_U 1
#define A64_VCM_EQ_OPC 0x11
#define A64_VCM_GT_U 0
#define A64_VCM_GT_OPC 0x06
#define A64_VCM_GE_U 0
#define A64_VCM_GE_OPC 0x07
#define A64_VCM_HI_U 1
#define A64_VCM_HI_OPC 0x06
#define A64_VCM_HS_U 1
#define A64_VCM_HS_OPC 0x07

/* Vector FP rounding a64_simd2 (U, size_hi, opc) tuples (FRINTM/P/Z/I). */
#define A64_VFRINTM_U 0
#define A64_VFRINTM_SZHI 0
#define A64_VFRINTM_OPC 0x19
#define A64_VFRINTP_U 0
#define A64_VFRINTP_SZHI 2
#define A64_VFRINTP_OPC 0x18
#define A64_VFRINTZ_U 0
#define A64_VFRINTZ_SZHI 2
#define A64_VFRINTZ_OPC 0x19
#define A64_VFRINTA_U 1
#define A64_VFRINTA_SZHI 0
#define A64_VFRINTA_OPC 0x18
#define A64_VFRINTI_U 1
#define A64_VFRINTI_SZHI 2
#define A64_VFRINTI_OPC 0x19
static inline void a64_vfadd(A64Asm* a, int Q, int dbl, int Rd, int Rn, int Rm) {
    a64_simd3(a, Q, 0, dbl, 0x1A, Rd, Rn, Rm);
}
static inline void a64_vfsub(A64Asm* a, int Q, int dbl, int Rd, int Rn, int Rm) {
    a64_simd3(a, Q, 0, 2 | dbl, 0x1A, Rd, Rn, Rm);
}
static inline void a64_vfmul(A64Asm* a, int Q, int dbl, int Rd, int Rn, int Rm) {
    a64_simd3(a, Q, 1, dbl, 0x1B, Rd, Rn, Rm);
}
static inline void a64_vfdiv(A64Asm* a, int Q, int dbl, int Rd, int Rn, int Rm) {
    a64_simd3(a, Q, 1, dbl, 0x1F, Rd, Rn, Rm);
}
static inline void a64_vfcmeq(A64Asm* a, int Q, int dbl, int Rd, int Rn, int Rm) {
    a64_simd3(a, Q, 0, dbl, 0x1C, Rd, Rn, Rm);
}
static inline void a64_vfcmge(A64Asm* a, int Q, int dbl, int Rd, int Rn, int Rm) {
    a64_simd3(a, Q, 1, dbl, 0x1C, Rd, Rn, Rm);
}
static inline void a64_vfcmgt(A64Asm* a, int Q, int dbl, int Rd, int Rn, int Rm) {
    a64_simd3(a, Q, 1, 2 | dbl, 0x1C, Rd, Rn, Rm);
}
static inline void a64_vbsl(A64Asm* a, int Q, int Rd, int Rn, int Rm) {
    a64_simd3(a, Q, 1, 1, 0x03, Rd, Rn, Rm);
}
static inline void a64_vbit(A64Asm* a, int Q, int Rd, int Rn, int Rm) {
    a64_simd3(a, Q, 1, 2, 0x03, Rd, Rn, Rm);
}
static inline void a64_vbif(A64Asm* a, int Q, int Rd, int Rn, int Rm) {
    a64_simd3(a, Q, 1, 3, 0x03, Rd, Rn, Rm);
}
static inline void a64_vand(A64Asm* a, int Q, int Rd, int Rn, int Rm) {
    a64_simd3(a, Q, 0, 0, 0x03, Rd, Rn, Rm);
}
static inline void a64_vorr(A64Asm* a, int Q, int Rd, int Rn, int Rm) {
    a64_simd3(a, Q, 0, 2, 0x03, Rd, Rn, Rm);
}
static inline void a64_veor(A64Asm* a, int Q, int Rd, int Rn, int Rm) {
    a64_simd3(a, Q, 1, 0, 0x03, Rd, Rn, Rm);
}
/* Vector conversions: SCVTF / UCVTF / FCVTZS / FCVTZU (2-reg misc). */
static inline void a64_vscvtf(A64Asm* a, int Q, int dbl, int Rd, int Rn) {
    a64_simd2(a, Q, 0, dbl, 0x1D, Rd, Rn);
}
static inline void a64_vucvtf(A64Asm* a, int Q, int dbl, int Rd, int Rn) {
    a64_simd2(a, Q, 1, dbl, 0x1D, Rd, Rn);
}
static inline void a64_vfcvtzs(A64Asm* a, int Q, int dbl, int Rd, int Rn) {
    a64_simd2(a, Q, 0, 2 | dbl, 0x1B, Rd, Rn);
}
static inline void a64_vfcvtzu(A64Asm* a, int Q, int dbl, int Rd, int Rn) {
    a64_simd2(a, Q, 1, 2 | dbl, 0x1B, Rd, Rn);
}
static inline void a64_vfcvtn_2s(A64Asm* a, int Rd, int Rn) {
    a64_simd2(a, 0, 0, 1, 0x16, Rd, Rn); /* fcvtn Vd.2s, Vn.2d */
}
static inline void a64_vfcvtl_2d(A64Asm* a, int Rd, int Rn) {
    a64_simd2(a, 0, 0, 1, 0x17, Rd, Rn); /* fcvtl Vd.2d, Vn.2s */
}
static inline void a64_vfneg(A64Asm* a, int Q, int dbl, int Rd, int Rn) {
    a64_simd2(a, Q, 1, 2 | dbl, 0x0F, Rd, Rn);
}
static inline void a64_vfabs(A64Asm* a, int Q, int dbl, int Rd, int Rn) {
    a64_simd2(a, Q, 0, 2 | dbl, 0x0F, Rd, Rn);
}
static inline void a64_vfsqrt(A64Asm* a, int Q, int dbl, int Rd, int Rn) {
    a64_simd2(a, Q, 1, 2 | dbl, 0x1F, Rd, Rn);
}

#ifdef __cplusplus
}
#endif
