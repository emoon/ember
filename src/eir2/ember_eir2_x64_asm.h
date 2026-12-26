#pragma once

/*
 * ember_eir2_x64_asm.h — dependency-free x86-64 (SSE2 + SSE4.1) machine-code
 * emitter used exclusively by tools/ember_eir2_jit_x64.c.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

/* Cap generated code size well below the 2 GiB rel32 ceiling. */
#define EIR2_JIT_MAX_CODE_BYTES (256u * 1024u * 1024u)

typedef struct {
    uint8_t* buf;
    size_t len;
    size_t cap;
    int oom;
} X64Asm;

static inline void x64_reserve(X64Asm* a, size_t n) {
    if (a->oom)
        return;
    if (n > EIR2_JIT_MAX_CODE_BYTES || a->len > EIR2_JIT_MAX_CODE_BYTES - n) {
        a->oom = 1;
        return;
    }
    if (a->len + n <= a->cap)
        return;
    size_t nc = a->cap ? a->cap * 2 : 4096;
    while (nc < a->len + n)
        nc *= 2;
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

static inline void x64_e8(X64Asm* a, uint8_t b) {
    x64_reserve(a, 1);
    if (a->oom)
        return;
    a->buf[a->len++] = b;
}

static inline void x64_e32(X64Asm* a, uint32_t v) {
    x64_e8(a, (uint8_t)(v & 0xffu));
    x64_e8(a, (uint8_t)((v >> 8) & 0xffu));
    x64_e8(a, (uint8_t)((v >> 16) & 0xffu));
    x64_e8(a, (uint8_t)((v >> 24) & 0xffu));
}

static inline void x64_e64(X64Asm* a, uint64_t v) {
    x64_e32(a, (uint32_t)v);
    x64_e32(a, (uint32_t)(v >> 32));
}

static inline size_t x64_jcc8(X64Asm* a, uint8_t cc) {
    x64_e8(a, (uint8_t)(0x70u + (cc & 0xFu)));
    size_t at = a->len;
    x64_e8(a, 0);
    return at;
}

static inline size_t x64_jmp8(X64Asm* a) {
    x64_e8(a, 0xEB);
    size_t at = a->len;
    x64_e8(a, 0);
    return at;
}

static inline void x64_patch_rel8(X64Asm* a, size_t at) {
    if (a->oom || at >= a->len)
        return;
    int64_t rel = (int64_t)a->len - (int64_t)(at + 1);
    if (rel < -128 || rel > 127) {
        a->oom = 1;
        return;
    }
    a->buf[at] = (uint8_t)(int8_t)rel;
}

static inline void x64_adjust_rsp(X64Asm* a, int is_sub, uint32_t bytes) {
    if (bytes == 0)
        return;
    uint8_t modrm = is_sub ? 0xEC : 0xC4;
    if (bytes <= 127u) {
        x64_e8(a, 0x48);
        x64_e8(a, 0x83);
        x64_e8(a, modrm);
        x64_e8(a, (uint8_t)bytes);
    } else {
        x64_e8(a, 0x48);
        x64_e8(a, 0x81);
        x64_e8(a, modrm);
        x64_e32(a, bytes);
    }
}

static inline void x64_rex(X64Asm* a, int w, int r, int x, int b, int force) {
    uint8_t v = (uint8_t)(0x40 | (w << 3) | ((r >= 8) << 2) | ((x >= 8) << 1) | (b >= 8));
    if (w || r >= 8 || x >= 8 || b >= 8 || force)
        x64_e8(a, v);
}

static inline void x64_modrm(X64Asm* a, int mod, int reg, int rm) {
    x64_e8(a, (uint8_t)((mod << 6) | ((reg & 7) << 3) | (rm & 7)));
}

static inline void x64_op_rr(X64Asm* a, int w, uint8_t opcode, int reg, int rm) {
    x64_rex(a, w, reg, 0, rm, 0);
    x64_e8(a, opcode);
    x64_modrm(a, 3, reg, rm);
}

static inline void x64_mov_rr(X64Asm* a, int w, int dst, int src) {
    x64_op_rr(a, w, 0x89, src, dst);
}

static inline void x64_mov_ri(X64Asm* a, int w, int dst, uint64_t imm) {
    if (!w || imm <= 0xffffffffull) {
        x64_rex(a, 0, 0, 0, dst, 0);
        x64_e8(a, (uint8_t)(0xB8 + (dst & 7)));
        x64_e32(a, (uint32_t)imm);
    } else {
        x64_rex(a, 1, 0, 0, dst, 0);
        x64_e8(a, (uint8_t)(0xB8 + (dst & 7)));
        x64_e64(a, imm);
    }
}

/* ALU reg, imm8/imm32 (0x83 /ext ib when sign-extended imm8 fits, else 0x81 /ext id):
 * ADD=0 OR=1 AND=4 SUB=5 XOR=6 CMP=7. */
static inline void x64_alu_ri(X64Asm* a, int w, int ext, int rm, uint32_t imm) {
    int32_t simm = (int32_t)imm;
    x64_rex(a, w, 0, 0, rm, 0);
    if (simm >= -128 && simm <= 127) {
        x64_e8(a, 0x83);
        x64_modrm(a, 3, ext, rm);
        x64_e8(a, (uint8_t)simm);
    } else {
        x64_e8(a, 0x81);
        x64_modrm(a, 3, ext, rm);
        x64_e32(a, imm);
    }
}

static inline void x64_alu_rr(X64Asm* a, int w, uint8_t opcode, int dst, int src) {
    x64_op_rr(a, w, opcode, src, dst);
}

static inline void x64_imul_rr(X64Asm* a, int w, int dst, int src) {
    x64_rex(a, w, dst, 0, src, 0);
    x64_e8(a, 0x0F);
    x64_e8(a, 0xAF);
    x64_modrm(a, 3, dst, src);
}

/* 3-operand imul dst, src, imm8/imm32 (0x6B ib or 0x69 id). */
static inline void x64_imul_rri(X64Asm* a, int w, int dst, int src, int32_t imm) {
    x64_rex(a, w, dst, 0, src, 0);
    if (imm >= -128 && imm <= 127) {
        x64_e8(a, 0x6B);
        x64_modrm(a, 3, dst, src);
        x64_e8(a, (uint8_t)imm);
    } else {
        x64_e8(a, 0x69);
        x64_modrm(a, 3, dst, src);
        x64_e32(a, (uint32_t)imm);
    }
}

/* shift rm by CL: 0xD3 /ext (SHL=4 SHR=5 SAR=7). */
static inline void x64_shift_cl(X64Asm* a, int w, int ext, int rm) {
    x64_rex(a, w, 0, 0, rm, 0);
    x64_e8(a, 0xD3);
    x64_modrm(a, 3, ext, rm);
}

static inline void x64_shift_imm(X64Asm* a, int w, int ext, int rm, uint8_t cnt) {
    x64_rex(a, w, 0, 0, rm, 0);
    x64_e8(a, 0xC1);
    x64_modrm(a, 3, ext, rm);
    x64_e8(a, cnt);
}

static inline void x64_cmp_rr(X64Asm* a, int w, int lhs, int rhs) {
    x64_op_rr(a, w, 0x39, rhs, lhs);
}

static inline void x64_test_rr(X64Asm* a, int w, int r) {
    x64_op_rr(a, w, 0x85, r, r);
}

static inline void x64_test_r8_i(X64Asm* a, int rm, uint8_t imm) {
    x64_rex(a, 0, 0, 0, rm, rm >= 4);
    x64_e8(a, 0xF6);
    x64_modrm(a, 3, 0, rm);
    x64_e8(a, imm);
}

static inline void x64_neg_r(X64Asm* a, int w, int rm) {
    x64_rex(a, w, 0, 0, rm, 0);
    x64_e8(a, 0xF7);
    x64_modrm(a, 3, 3, rm);
}

static inline void x64_movzx8(X64Asm* a, int dst, int src) {
    x64_rex(a, 1, dst, 0, src, 1);
    x64_e8(a, 0x0F);
    x64_e8(a, 0xB6);
    x64_modrm(a, 3, dst, src);
}

static inline void x64_movsxd(X64Asm* a, int dst, int src) {
    x64_rex(a, 1, dst, 0, src, 0);
    x64_e8(a, 0x63);
    x64_modrm(a, 3, dst, src);
}

static inline void x64_setcc(X64Asm* a, int cc, int rm) {
    x64_rex(a, 0, 0, 0, rm, 1);
    x64_e8(a, 0x0F);
    x64_e8(a, (uint8_t)(0x90 + cc));
    x64_modrm(a, 3, 0, rm);
}

static inline void x64_cmovcc(X64Asm* a, int w, int cc, int dst, int src) {
    x64_rex(a, w, dst, 0, src, 0);
    x64_e8(a, 0x0F);
    x64_e8(a, (uint8_t)(0x40 + cc));
    x64_modrm(a, 3, dst, src);
}

static inline void x64_ud2(X64Asm* a) {
    x64_e8(a, 0x0F);
    x64_e8(a, 0x0B);
}

/* 32-bit lea dst, [base + disp] (truncates mod 2^32 and zero-extends). */
static inline void x64_lea32_bd(X64Asm* a, int dst, int base, int32_t disp) {
    x64_rex(a, 0, dst, 0, base, 0);
    x64_e8(a, 0x8D);
    int mod = (disp >= -128 && disp <= 127) ? 1 : 2;
    if ((base & 7) == 4) {
        x64_modrm(a, mod, dst, 4);
        x64_e8(a, 0x24);
    } else {
        x64_modrm(a, mod, dst, base);
    }
    if (mod == 1)
        x64_e8(a, (uint8_t)disp);
    else
        x64_e32(a, (uint32_t)disp);
}

/* 32-bit lea dst, [base + idx + disp] (idx != rsp). */
static inline void x64_lea32_bis(X64Asm* a, int dst, int base, int idx, int32_t disp) {
    x64_rex(a, 0, dst, idx, base, 0);
    x64_e8(a, 0x8D);
    int mod = (disp == 0 && (base & 7) != 5) ? 0 : (disp >= -128 && disp <= 127) ? 1 : 2;
    x64_modrm(a, mod, dst, 4);
    x64_e8(a, (uint8_t)((0 << 6) | ((idx & 7) << 3) | (base & 7)));
    if (mod == 1)
        x64_e8(a, (uint8_t)disp);
    else if (mod == 2)
        x64_e32(a, (uint32_t)disp);
}

/* ---- [r15 + idx + disp] and [r15 + disp32] flat-memory addressing -------- */

static inline void x64_mem_r15_idx(X64Asm* a, int w, int reg, int idx) {
    x64_rex(a, w, reg, idx, 15, 0);
}

static inline void x64_modrm_r15_bd(X64Asm* a, int reg, int idx, int32_t disp) {
    int mod = (disp == 0) ? 0 : (disp >= -128 && disp <= 127) ? 1 : 2;
    x64_modrm(a, mod, reg, 4);
    x64_e8(a, (uint8_t)((0 << 6) | ((idx & 7) << 3) | 7));
    if (mod == 1)
        x64_e8(a, (uint8_t)disp);
    else if (mod == 2)
        x64_e32(a, (uint32_t)disp);
}

static inline void x64_mem_r15_disp(X64Asm* a, int w, int reg) {
    x64_rex(a, w, reg, 0, 15, 0);
}

static inline void x64_modrm_r15_disp(X64Asm* a, int reg, int32_t disp) {
    x64_modrm(a, 2, reg, 7);
    x64_e32(a, (uint32_t)disp);
}

static inline void x64_sse_mem_disp(X64Asm* a, uint8_t pfx, uint8_t opc, int reg, int32_t disp) {
    if (pfx)
        x64_e8(a, pfx);
    x64_mem_r15_disp(a, 0, reg);
    x64_e8(a, 0x0F);
    x64_e8(a, opc);
    x64_modrm_r15_disp(a, reg, disp);
}

static inline void x64_sse_mem(X64Asm* a, uint8_t pfx, int w, uint8_t opc, int reg, int idx, int32_t disp) {
    if (pfx)
        x64_e8(a, pfx);
    x64_mem_r15_idx(a, w, reg, idx);
    x64_e8(a, 0x0F);
    x64_e8(a, opc);
    x64_modrm_r15_bd(a, reg, idx, disp);
}

/* ---- [base + disp] frame/pointer memory ops ------------------------------ */

static inline void x64_modrm_base_disp(X64Asm* a, int reg, int base, int32_t disp) {
    int mod = (disp == 0 && (base & 7) != 5) ? 0 : (disp >= -128 && disp <= 127) ? 1 : 2;
    if ((base & 7) == 4) {
        x64_modrm(a, mod, reg, 4);
        x64_e8(a, 0x24);
    } else {
        x64_modrm(a, mod, reg, base);
    }
    if (mod == 1)
        x64_e8(a, (uint8_t)disp);
    else if (mod == 2)
        x64_e32(a, (uint32_t)disp);
}

/* 32-bit lea dst, [base + idx*(1<<scale) + disp] (wraps mod 2^32, zero-extends to 64). */
static inline void x64_lea32_bisd(X64Asm* a, int dst, int base, int idx, uint8_t scale, int32_t disp) {
    int mod = (disp == 0 && (base & 7) != 5) ? 0 : (disp >= -128 && disp <= 127) ? 1 : 2;
    x64_rex(a, 0, dst, idx, base, 0);
    x64_e8(a, 0x8D);
    x64_modrm(a, mod, dst, 4);
    x64_e8(a, (uint8_t)(((scale & 3u) << 6) | ((idx & 7) << 3) | (base & 7)));
    if (mod == 1)
        x64_e8(a, (uint8_t)disp);
    else if (mod == 2)
        x64_e32(a, (uint32_t)disp);
}

/* 32-bit lea dst, [idx*(1<<scale) + disp] (mod=0, base=5 => disp32 always). */
static inline void x64_lea32_isd(X64Asm* a, int dst, int idx, uint8_t scale, int32_t disp) {
    x64_rex(a, 0, dst, idx, 0, 0);
    x64_e8(a, 0x8D);
    x64_modrm(a, 0, dst, 4);
    x64_e8(a, (uint8_t)(((scale & 3u) << 6) | ((idx & 7) << 3) | 5));
    x64_e32(a, (uint32_t)disp);
}

static inline void x64_gpr_base(X64Asm* a, int w, uint8_t opc, int reg, int base, int32_t disp) {
    x64_rex(a, w, reg, 0, base, 0);
    x64_e8(a, opc);
    x64_modrm_base_disp(a, reg, base, disp);
}

static inline void x64_sse_base(X64Asm* a, uint8_t pfx, int w, uint8_t opc, int reg, int base, int32_t disp) {
    if (pfx)
        x64_e8(a, pfx);
    x64_rex(a, w, reg, 0, base, 0);
    x64_e8(a, 0x0F);
    x64_e8(a, opc);
    x64_modrm_base_disp(a, reg, base, disp);
}

static inline void x64_gpr_rsp(X64Asm* a, int w, uint8_t opc, int reg, int32_t disp) {
    x64_gpr_base(a, w, opc, reg, 4, disp);
}

/* mov r64, qword ptr fs:[disp32] (Linux x86-64 static TLS load). */
static inline void x64_mov_r64_fs_disp32(X64Asm* a, int dst, int32_t disp) {
    x64_e8(a, 0x64);
    x64_rex(a, 1, dst, 0, 0, 0);
    x64_e8(a, 0x8B);
    x64_modrm(a, 0, dst, 4);
    x64_e8(a, 0x25);
    x64_e32(a, (uint32_t)disp);
}

/* cmp dword ptr [base], imm8 (83 /7 ib). */
static inline void x64_cmp_m32_imm8(X64Asm* a, int base, uint8_t imm) {
    x64_rex(a, 0, 0, 0, base, 0);
    x64_e8(a, 0x83);
    x64_modrm_base_disp(a, 7, base, 0);
    x64_e8(a, imm);
}

/* Allocate a stack frame, probing every 4 KiB page when frame_bytes > 4096 so
 * large frames cannot skip an OS stack guard page. Clobbers scratch_g + flags. */
static inline void x64_alloc_frame_probed(X64Asm* a, uint32_t frame_bytes, int scratch_g) {
    if (frame_bytes <= 4096u) {
        x64_adjust_rsp(a, 1, frame_bytes);
        return;
    }
    uint32_t pages = frame_bytes / 4096u;
    uint32_t rem = frame_bytes % 4096u;
    x64_mov_ri(a, 0, scratch_g, pages);
    size_t loop_at = a->len;
    x64_adjust_rsp(a, 1, 4096u);
    x64_gpr_rsp(a, 1, 0x89, scratch_g, 0);
    x64_alu_ri(a, 0, 5, scratch_g, 1u);
    x64_e8(a, 0x75);
    int8_t back = (int8_t)((int64_t)loop_at - (int64_t)(a->len + 1u));
    x64_e8(a, (uint8_t)back);
    if (rem != 0u) {
        x64_adjust_rsp(a, 1, rem);
        x64_gpr_rsp(a, 1, 0x89, scratch_g, 0);
    }
}

static inline void x64_sse_rsp(X64Asm* a, uint8_t pfx, int w, uint8_t opc, int reg, int32_t disp) {
    x64_sse_base(a, pfx, w, opc, reg, 4, disp);
}

/* ---- SSE2 / SSE4.1 register-register & lane ops -------------------------- */

static inline void x64_sse_rr(X64Asm* a, uint8_t pfx, int w, uint8_t opc, int reg, int rm) {
    if (pfx)
        x64_e8(a, pfx);
    x64_rex(a, w, reg, 0, rm, 0);
    x64_e8(a, 0x0F);
    x64_e8(a, opc);
    x64_modrm(a, 3, reg, rm);
}

static inline void x64_sse_rr_imm(X64Asm* a, uint8_t pfx, uint8_t opc, int reg, int rm, uint8_t ib) {
    if (pfx)
        x64_e8(a, pfx);
    x64_rex(a, 0, reg, 0, rm, 0);
    x64_e8(a, 0x0F);
    x64_e8(a, opc);
    x64_modrm(a, 3, reg, rm);
    x64_e8(a, ib);
}

/* 3-byte 66 0F 38 opc /r (e.g., pmulld = 0x40). */
static inline void x64_sse38_rr(X64Asm* a, int w, uint8_t opc, int reg, int rm) {
    x64_e8(a, 0x66);
    x64_rex(a, w, reg, 0, rm, 0);
    x64_e8(a, 0x0F);
    x64_e8(a, 0x38);
    x64_e8(a, opc);
    x64_modrm(a, 3, reg, rm);
}

/* 3-byte 66 0F 3A opc /r ib (round*, insertps, pinsrd/q, pextrd/q). */
static inline void x64_sse3a_rr_imm(X64Asm* a, int w, uint8_t opc, int reg, int rm, uint8_t ib) {
    x64_e8(a, 0x66);
    x64_rex(a, w, reg, 0, rm, 0);
    x64_e8(a, 0x0F);
    x64_e8(a, 0x3A);
    x64_e8(a, opc);
    x64_modrm(a, 3, reg, rm);
    x64_e8(a, ib);
}

static inline void x64_movaps_rr(X64Asm* a, int d, int s) {
    x64_sse_rr(a, 0x00, 0, 0x28, d, s);
}

static inline void x64_movss_merge_rr(X64Asm* a, int d, int s) {
    x64_sse_rr(a, 0xF3, 0, 0x10, d, s);
}

static inline void x64_movsd_merge_rr(X64Asm* a, int d, int s) {
    x64_sse_rr(a, 0xF2, 0, 0x10, d, s);
}

static inline void x64_movq_clear_hi(X64Asm* a, int d, int s) {
    x64_sse_rr(a, 0xF3, 0, 0x7E, d, s);
}

static inline void x64_movlhps_rr(X64Asm* a, int d, int s) {
    x64_sse_rr(a, 0x00, 0, 0x16, d, s);
}

static inline void x64_pxor_rr(X64Asm* a, int d, int s) {
    x64_sse_rr(a, 0x66, 0, 0xEF, d, s);
}

static inline void x64_pcmpeqd_rr(X64Asm* a, int d, int s) {
    x64_sse_rr(a, 0x66, 0, 0x76, d, s);
}

static inline void x64_pcmpgtd_rr(X64Asm* a, int d, int s) {
    x64_sse_rr(a, 0x66, 0, 0x66, d, s);
}

/* Packed integer immediate shifts: 66 0F {72 (dword), 73 (qword)} /ext ib.
 * ext: 2=psrl, 4=psra (dword only), 6=psll. */
static inline void x64_pshift_imm(X64Asm* a, uint8_t opc, int ext, int xmm, uint8_t cnt) {
    x64_e8(a, 0x66);
    x64_rex(a, 0, 0, 0, xmm, 0);
    x64_e8(a, 0x0F);
    x64_e8(a, opc);
    x64_modrm(a, 3, ext, xmm);
    x64_e8(a, cnt);
}

static inline void x64_movd_x_g(X64Asm* a, int xmm, int gpr) {
    x64_sse_rr(a, 0x66, 0, 0x6E, xmm, gpr);
}

static inline void x64_movq_x_g(X64Asm* a, int xmm, int gpr) {
    x64_sse_rr(a, 0x66, 1, 0x6E, xmm, gpr);
}

static inline void x64_movd_g_x(X64Asm* a, int gpr, int xmm) {
    x64_sse_rr(a, 0x66, 0, 0x7E, xmm, gpr);
}

static inline void x64_movq_g_x(X64Asm* a, int gpr, int xmm) {
    x64_sse_rr(a, 0x66, 1, 0x7E, xmm, gpr);
}

/* psrldq xmm, imm8 (66 0F 73 /3 ib) — byte shift right, zeroes upper bytes. */
static inline void x64_psrldq_imm(X64Asm* a, int xmm, uint8_t bytes) {
    x64_e8(a, 0x66);
    x64_rex(a, 0, 0, 0, xmm, 0);
    x64_e8(a, 0x0F);
    x64_e8(a, 0x73);
    x64_modrm(a, 3, 3, xmm);
    x64_e8(a, bytes);
}

/* pshufd dst, src, imm8 (66 0F 70 /r ib). */
static inline void x64_pshufd(X64Asm* a, int dst, int src, uint8_t imm) {
    x64_sse_rr_imm(a, 0x66, 0x70, dst, src, imm);
}

/* shufps dst, src, imm8 (0F C6 /r ib). */
static inline void x64_shufps(X64Asm* a, int dst, int src, uint8_t imm) {
    x64_sse_rr_imm(a, 0x00, 0xC6, dst, src, imm);
}

/* shufpd dst, src, imm8 (66 0F C6 /r ib). */
static inline void x64_shufpd(X64Asm* a, int dst, int src, uint8_t imm) {
    x64_sse_rr_imm(a, 0x66, 0xC6, dst, src, imm);
}

/* SSE4.1 insertps dst, src, imm8 (66 0F 3A 21 /r ib). */
static inline void x64_insertps(X64Asm* a, int dst, int src, uint8_t imm) {
    x64_sse3a_rr_imm(a, 0, 0x21, dst, src, imm);
}

/* SSE4.1 pinsrd/pinsrq dst_xmm, src_gpr, lane (66 [REX.W] 0F 3A 22 /r ib). */
static inline void x64_pinsrd(X64Asm* a, int dst_xmm, int src_gpr, uint8_t lane) {
    x64_sse3a_rr_imm(a, 0, 0x22, dst_xmm, src_gpr, lane);
}

static inline void x64_pinsrq(X64Asm* a, int dst_xmm, int src_gpr, uint8_t lane) {
    x64_sse3a_rr_imm(a, 1, 0x22, dst_xmm, src_gpr, lane);
}

/* SSE4.1 pextrd/pextrq dst_gpr, src_xmm, lane (66 [REX.W] 0F 3A 16 /r ib). */
static inline void x64_pextrd(X64Asm* a, int dst_gpr, int src_xmm, uint8_t lane) {
    x64_sse3a_rr_imm(a, 0, 0x16, src_xmm, dst_gpr, lane);
}

static inline void x64_pextrq(X64Asm* a, int dst_gpr, int src_xmm, uint8_t lane) {
    x64_sse3a_rr_imm(a, 1, 0x16, src_xmm, dst_gpr, lane);
}

/* SSE4.1 roundps(08)/roundpd(09)/roundss(0A)/roundsd(0B). */
static inline void x64_round(X64Asm* a, uint8_t opc, int dst, int src, uint8_t mode) {
    x64_sse3a_rr_imm(a, 0, opc, dst, src, mode);
}

static inline void x64_movups_load_rsp(X64Asm* a, int xmm, int32_t disp) {
    x64_sse_rsp(a, 0x00, 0, 0x10, xmm, disp);
}

static inline void x64_movups_store_rsp(X64Asm* a, int xmm, int32_t disp) {
    x64_sse_rsp(a, 0x00, 0, 0x11, xmm, disp);
}

/* ---- 128-bit VEX (AVX) emitters (L=0, zero vzeroupper penalty) ----------- */

typedef struct {
    uint8_t pfx;
    uint8_t map;
    uint8_t w;
    uint8_t opc;
} X64VexOp;

static inline uint8_t x64_vex_pp(uint8_t pfx) {
    if (pfx == 0x66)
        return 1;
    if (pfx == 0xF3)
        return 2;
    if (pfx == 0xF2)
        return 3;
    return 0;
}

static inline void x64_vex_prefix(X64Asm* a, X64VexOp op, int reg, int nds, int rm) {
    uint8_t pp = x64_vex_pp(op.pfx);
    uint8_t r_inv = (reg < 8) ? 1u : 0u;
    uint8_t b_inv = (rm < 8) ? 1u : 0u;
    uint8_t vvvv = (uint8_t)((~nds) & 0xFu);
    if (op.map == 1 && op.w == 0 && b_inv == 1u) {
        x64_e8(a, 0xC5);
        x64_e8(a, (uint8_t)((r_inv << 7) | (vvvv << 3) | pp));
    } else {
        x64_e8(a, 0xC4);
        x64_e8(a, (uint8_t)((r_inv << 7) | (1u << 6) | (b_inv << 5) | (op.map & 0x1Fu)));
        x64_e8(a, (uint8_t)(((op.w & 1u) << 7) | (vvvv << 3) | pp));
    }
}

static inline void x64_vex_rr(X64Asm* a, X64VexOp op, int reg, int nds, int rm) {
    x64_vex_prefix(a, op, reg, nds, rm);
    x64_e8(a, op.opc);
    x64_modrm(a, 3, reg, rm);
}

static inline void x64_vex_rr_imm(X64Asm* a, X64VexOp op, int reg, int nds, int rm, uint8_t ib) {
    x64_vex_rr(a, op, reg, nds, rm);
    x64_e8(a, ib);
}

static inline void x64_vex_rsp(X64Asm* a, X64VexOp op, int reg, int nds, int32_t disp) {
    x64_vex_prefix(a, op, reg, nds, 4);
    x64_e8(a, op.opc);
    x64_modrm_base_disp(a, reg, 4, disp);
}

/* 128-bit VEX memory op with flat-memory base r15 (optional index + disp). */
static inline void x64_vex_mem_r15(X64Asm* a, X64VexOp op, int reg, int nds, int idx, int32_t disp) {
    uint8_t r_inv = (reg < 8) ? 1u : 0u;
    uint8_t x_inv = (idx >= 8) ? 0u : 1u;
    uint8_t vvvv = (uint8_t)((~nds) & 0xFu);
    x64_e8(a, 0xC4);
    x64_e8(a, (uint8_t)((r_inv << 7) | (x_inv << 6) | (op.map & 0x1Fu)));
    x64_e8(a, (uint8_t)(((op.w & 1u) << 7) | (vvvv << 3) | x64_vex_pp(op.pfx)));
    x64_e8(a, op.opc);
    if (idx >= 0) {
        x64_modrm_r15_bd(a, reg, idx, disp);
    } else {
        x64_modrm_r15_disp(a, reg, disp);
    }
}

/* AVX vblendvps(0x4A)/vblendvpd(0x4B): dst = mask ? src_t : src_f. */
static inline void x64_vex_blendv_rr(X64Asm* a, uint8_t opc, int dst, int src_f, int src_t, int mask) {
    X64VexOp op = { 0x66, 3, 0, opc };
    x64_vex_rr_imm(a, op, dst, src_f, src_t, (uint8_t)((mask & 0xFu) << 4));
}

/* 128-bit VEX FMA3 (map=2 0F 38, pp=66, L=0, W=w):
 * vfmadd231ps/pd (0xB8), vfmadd231ss/sd (0xB9): dst = nds * rm + dst.
 * vfmadd213ps/pd (0xA8), vfmadd213ss/sd (0xA9): dst = nds * dst + rm. */
static inline void x64_vex_fma(X64Asm* a, int w, uint8_t opc, int dst, int nds, int rm) {
    X64VexOp op = { 0x66, 2, (uint8_t)(w & 1), opc };
    x64_vex_rr(a, op, dst, nds, rm);
}
