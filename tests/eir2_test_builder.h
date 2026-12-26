#pragma once

/*
 * eir2_test_builder.h — header-only EIR v2 binary module builder and
 * instruction emitter helpers for JIT / interpreter synthetic tests.
 */

#include "ember_eir2.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint8_t* data;
    size_t len;
    size_t cap;
} Buf;

static inline void buf_free(Buf* b) {
    free(b->data);
    memset(b, 0, sizeof(*b));
}

static inline void buf_reserve(Buf* b, size_t add) {
    if (b->len + add <= b->cap)
        return;
    size_t nc = b->cap ? b->cap * 2u : 64u;
    while (nc < b->len + add)
        nc *= 2u;
    uint8_t* p = (uint8_t*)realloc(b->data, nc);
    if (!p) {
        fprintf(stderr, "OOM in test builder\n");
        exit(2);
    }
    b->data = p;
    b->cap = nc;
}

static inline void buf_u8(Buf* b, uint8_t v) {
    buf_reserve(b, 1);
    b->data[b->len++] = v;
}

static inline void buf_bytes(Buf* b, const void* src, size_t n) {
    if (!n)
        return;
    buf_reserve(b, n);
    memcpy(b->data + b->len, src, n);
    b->len += n;
}

static inline void buf_uleb(Buf* b, uint64_t v) {
    do {
        uint8_t byte = (uint8_t)(v & 0x7fu);
        v >>= 7;
        buf_u8(b, v ? (uint8_t)(byte | 0x80u) : byte);
    } while (v);
}

static inline void buf_sleb(Buf* b, int64_t v) {
    for (;;) {
        uint8_t byte = (uint8_t)(v & 0x7f);
        v >>= 7;
        if ((v == 0 && (byte & 0x40u) == 0) || (v == -1 && (byte & 0x40u) != 0)) {
            buf_u8(b, byte);
            return;
        }
        buf_u8(b, (uint8_t)(byte | 0x80u));
    }
}

static inline void buf_slot(Buf* b, unsigned s) {
    if (s < EIR2_SLOT_ESCAPE) {
        buf_u8(b, (uint8_t)s);
    } else {
        buf_u8(b, EIR2_SLOT_ESCAPE);
        buf_uleb(b, s);
    }
}

typedef struct {
    Buf ops, regs, imms;
    uint32_t sig_idx;
    uint32_t bb_count;
    uint16_t int_slots;
    uint16_t vec_slots;
} FnB;

typedef struct {
    uint8_t flags;
    uint8_t v128_pool[64][16];
    uint32_t v128_count;
    double f64_pool[128];
    uint32_t f64_count;
    float f32_pool[64];
    uint32_t f32_count;
    Eir2SigEntry sigs[32];
    uint32_t sig_count;
    Buf sig_types;
    Eir2IcallTableEntry icall_tables[8];
    uint32_t icall_table_count;
    uint32_t icall_entries[32];
    uint32_t icall_entry_count;
    FnB funcs[32];
    uint32_t func_count;
} ModB;

static inline void mb_init(ModB* mb) {
    memset(mb, 0, sizeof(*mb));
}

static inline void mb_free(ModB* mb) {
    buf_free(&mb->sig_types);
    for (uint32_t i = 0; i < mb->func_count; i++) {
        buf_free(&mb->funcs[i].ops);
        buf_free(&mb->funcs[i].regs);
        buf_free(&mb->funcs[i].imms);
    }
}

static inline uint32_t mb_v128(ModB* mb, const void* b16) {
    uint32_t idx = mb->v128_count++;
    memcpy(mb->v128_pool[idx], b16, 16);
    return idx;
}

static inline uint32_t mb_f64(ModB* mb, double v) {
    uint32_t idx = mb->f64_count++;
    mb->f64_pool[idx] = v;
    return idx;
}

static inline uint32_t mb_f32(ModB* mb, float v) {
    uint32_t idx = mb->f32_count++;
    mb->f32_pool[idx] = v;
    return idx;
}

static inline uint32_t mb_sig(ModB* mb, const Eir2Type* p, uint16_t np, const Eir2Type* r, uint16_t nr) {
    uint32_t idx = mb->sig_count++;
    mb->sigs[idx].types_off = (uint32_t)mb->sig_types.len;
    mb->sigs[idx].param_count = np;
    mb->sigs[idx].ret_count = nr;
    for (uint16_t i = 0; i < np; i++)
        buf_u8(&mb->sig_types, (uint8_t)p[i]);
    for (uint16_t i = 0; i < nr; i++)
        buf_u8(&mb->sig_types, (uint8_t)r[i]);
    return idx;
}

static inline uint32_t mb_icall(ModB* mb, uint32_t sig_idx, const uint32_t* fidxs, uint32_t cnt) {
    uint32_t ti = mb->icall_table_count++;
    mb->icall_tables[ti].sig_idx = sig_idx;
    mb->icall_tables[ti].entries_off = mb->icall_entry_count;
    mb->icall_tables[ti].entry_count = cnt;
    for (uint32_t i = 0; i < cnt; i++)
        mb->icall_entries[mb->icall_entry_count++] = fidxs[i];
    return ti;
}

static inline FnB* mb_fn(ModB* mb, uint32_t sig_idx, uint32_t bbs, uint16_t islots, uint16_t vslots) {
    FnB* f = &mb->funcs[mb->func_count++];
    memset(f, 0, sizeof(*f));
    f->sig_idx = sig_idx;
    f->bb_count = bbs;
    f->int_slots = islots;
    f->vec_slots = vslots;
    return f;
}

static inline Buf mb_finish(const ModB* mb) {
    Buf out = { 0 }, ops = { 0 }, regs = { 0 }, imms = { 0 };
    Eir2FuncEntry ftab[32];
    Eir2SectionHeader h;
    memset(ftab, 0, sizeof(ftab));
    for (uint32_t i = 0; i < mb->func_count; i++) {
        ftab[i].sig_idx = mb->funcs[i].sig_idx;
        ftab[i].ops_off = (uint32_t)ops.len;
        ftab[i].ops_len = (uint32_t)mb->funcs[i].ops.len;
        ftab[i].regs_off = (uint32_t)regs.len;
        ftab[i].regs_len = (uint32_t)mb->funcs[i].regs.len;
        ftab[i].imms_off = (uint32_t)imms.len;
        ftab[i].imms_len = (uint32_t)mb->funcs[i].imms.len;
        ftab[i].bb_count = mb->funcs[i].bb_count;
        ftab[i].int_slots = mb->funcs[i].int_slots;
        ftab[i].vec_slots = mb->funcs[i].vec_slots;
        buf_bytes(&ops, mb->funcs[i].ops.data, mb->funcs[i].ops.len);
        buf_bytes(&regs, mb->funcs[i].regs.data, mb->funcs[i].regs.len);
        buf_bytes(&imms, mb->funcs[i].imms.data, mb->funcs[i].imms.len);
    }
    memset(&h, 0, sizeof(h));
    h.magic[0] = EIR2_MAGIC0;
    h.magic[1] = EIR2_MAGIC1;
    h.magic[2] = EIR2_MAGIC2;
    h.magic[3] = EIR2_MAGIC3;
    h.version = EIR2_VERSION;
    h.flags = mb->flags;
    h.entry_func = 0;
    h.func_count = mb->func_count;
    h.sig_count = mb->sig_count;
    h.icall_table_count = mb->icall_table_count;
    h.icall_entry_count = mb->icall_entry_count;
    h.v128_count = mb->v128_count;
    h.f64_count = mb->f64_count;
    h.f32_count = mb->f32_count;
    h.sig_types_size = (uint32_t)mb->sig_types.len;
    h.ops_size = (uint32_t)ops.len;
    h.regs_size = (uint32_t)regs.len;
    h.imms_size = (uint32_t)imms.len;

    buf_bytes(&out, &h, sizeof(h));
    if (mb->v128_count)
        buf_bytes(&out, mb->v128_pool, mb->v128_count * 16u);
    if (mb->f64_count)
        buf_bytes(&out, mb->f64_pool, mb->f64_count * sizeof(double));
    if (mb->f32_count)
        buf_bytes(&out, mb->f32_pool, mb->f32_count * sizeof(float));
    buf_bytes(&out, mb->sigs, mb->sig_count * sizeof(Eir2SigEntry));
    buf_bytes(&out, mb->sig_types.data, mb->sig_types.len);
    if (mb->icall_table_count)
        buf_bytes(&out, mb->icall_tables, mb->icall_table_count * sizeof(Eir2IcallTableEntry));
    if (mb->icall_entry_count)
        buf_bytes(&out, mb->icall_entries, mb->icall_entry_count * sizeof(uint32_t));
    buf_bytes(&out, ftab, mb->func_count * sizeof(Eir2FuncEntry));
    buf_bytes(&out, ops.data, ops.len);
    buf_bytes(&out, regs.data, regs.len);
    buf_bytes(&out, imms.data, imms.len);
    buf_free(&ops);
    buf_free(&regs);
    buf_free(&imms);
    return out;
}

/* ---- Instruction emitters ------------------------------------------------ */

static inline void em_mov_imm_i(FnB* f, Eir2Type ty, unsigned dst, int64_t val) {
    buf_u8(&f->ops, EIR2_OP_MOV_IMM);
    buf_u8(&f->ops, (uint8_t)(ty | (ty << 4)));
    buf_slot(&f->regs, dst);
    buf_sleb(&f->imms, val);
}

static inline void em_mov_imm_pool(FnB* f, Eir2Type ty, unsigned dst, uint32_t idx) {
    buf_u8(&f->ops, EIR2_OP_MOV_IMM);
    buf_u8(&f->ops, (uint8_t)(ty | (ty << 4)));
    buf_slot(&f->regs, dst);
    buf_uleb(&f->imms, idx);
}

static inline void em_val1(FnB* f, Eir2Op op, Eir2Type rty, Eir2Type aux, unsigned dst, unsigned s0) {
    buf_u8(&f->ops, (uint8_t)op);
    buf_u8(&f->ops, (uint8_t)(rty | (aux << 4)));
    buf_u8(&f->ops, 1);
    buf_slot(&f->regs, dst);
    buf_slot(&f->regs, s0);
}

static inline void em_val2(FnB* f, Eir2Op op, Eir2Type rty, Eir2Type aux, unsigned dst, unsigned s0, unsigned s1) {
    buf_u8(&f->ops, (uint8_t)op);
    buf_u8(&f->ops, (uint8_t)(rty | (aux << 4)));
    buf_u8(&f->ops, 2);
    buf_slot(&f->regs, dst);
    buf_slot(&f->regs, s0);
    buf_slot(&f->regs, s1);
}

static inline void em_val2_ri(FnB* f, Eir2Op op, Eir2Type rty, Eir2Type aux, unsigned dst, unsigned s0, int64_t imm1) {
    buf_u8(&f->ops, (uint8_t)op);
    buf_u8(&f->ops, (uint8_t)(rty | (aux << 4)));
    buf_u8(&f->ops, 2 | EIR2_VAL_HAS_IMM);
    buf_u8(&f->ops, 0x02);
    buf_slot(&f->regs, dst);
    buf_slot(&f->regs, s0);
    buf_sleb(&f->imms, imm1);
}

static inline void em_val3(FnB* f, Eir2Op op, Eir2Type rty, Eir2Type aux, unsigned dst, unsigned s0, unsigned s1,
                           unsigned s2) {
    buf_u8(&f->ops, (uint8_t)op);
    buf_u8(&f->ops, (uint8_t)(rty | (aux << 4)));
    buf_u8(&f->ops, 3);
    buf_slot(&f->regs, dst);
    buf_slot(&f->regs, s0);
    buf_slot(&f->regs, s1);
    buf_slot(&f->regs, s2);
}

static inline void em_extractelt(FnB* f, Eir2Type rty, Eir2Type vty, unsigned dst, unsigned src, uint64_t lane) {
    buf_u8(&f->ops, EIR2_OP_EXTRACTELT);
    buf_u8(&f->ops, (uint8_t)(rty | (vty << 4)));
    buf_slot(&f->regs, dst);
    buf_slot(&f->regs, src);
    buf_uleb(&f->imms, lane);
}

static inline void em_insertelt(FnB* f, Eir2Type vty, Eir2Type ety, uint8_t flags, unsigned dst, unsigned base_or_imm,
                                unsigned val, uint64_t lane) {
    buf_u8(&f->ops, EIR2_OP_INSERTELT);
    buf_u8(&f->ops, (uint8_t)(vty | (ety << 4)));
    buf_u8(&f->ops, flags);
    buf_slot(&f->regs, dst);
    if ((flags & (EIR2_INS_BASE_ZERO | EIR2_INS_BASE_POISON | EIR2_INS_BASE_IMM)) == 0)
        buf_slot(&f->regs, base_or_imm);
    buf_slot(&f->regs, val);
    if (flags & EIR2_INS_BASE_IMM)
        buf_uleb(&f->imms, base_or_imm);
    buf_uleb(&f->imms, lane);
}

static inline void em_shuffle(FnB* f, Eir2Type rty, Eir2Type sty, uint8_t flags, unsigned dst, unsigned s0_or_imm,
                              unsigned s1_or_imm, unsigned nlanes, const uint64_t* sel) {
    int has_src1 = (flags & EIR2_SHUF_HAS_SRC1) != 0;
    int s0_imm = (flags & EIR2_SHUF_SRC0_IMM) != 0;
    int s1_imm = (flags & EIR2_SHUF_SRC1_IMM) != 0;
    buf_u8(&f->ops, EIR2_OP_SHUFFLE);
    buf_u8(&f->ops, (uint8_t)(rty | (sty << 4)));
    buf_u8(&f->ops, flags);
    buf_slot(&f->regs, dst);
    if (!s0_imm)
        buf_slot(&f->regs, s0_or_imm);
    if (has_src1 && !s1_imm)
        buf_slot(&f->regs, s1_or_imm);
    if (s0_imm)
        buf_uleb(&f->imms, s0_or_imm);
    if (has_src1 && s1_imm)
        buf_uleb(&f->imms, s1_or_imm);
    buf_uleb(&f->imms, nlanes);
    for (unsigned i = 0; i < nlanes; i++)
        buf_uleb(&f->imms, sel[i]);
}

static inline void em_cmp(FnB* f, Eir2Op op, Eir2Type rty, Eir2Type oty, Eir2Pred pred, unsigned dst, unsigned lhs,
                          unsigned rhs) {
    buf_u8(&f->ops, (uint8_t)op);
    buf_u8(&f->ops, (uint8_t)(rty | (oty << 4)));
    buf_u8(&f->ops, (uint8_t)pred);
    buf_u8(&f->ops, 0);
    buf_slot(&f->regs, dst);
    buf_slot(&f->regs, lhs);
    buf_slot(&f->regs, rhs);
}

static inline void em_load(FnB* f, Eir2Type ty, unsigned dst, int has_base, unsigned base, int64_t disp) {
    buf_u8(&f->ops, EIR2_OP_LOAD);
    buf_u8(&f->ops, (uint8_t)ty);
    buf_u8(&f->ops, has_base ? EIR2_MEM_HAS_BASE : 0);
    buf_slot(&f->regs, dst);
    if (has_base)
        buf_slot(&f->regs, base);
    buf_sleb(&f->imms, disp);
}

static inline void em_store(FnB* f, Eir2Type ty, unsigned val, int has_base, unsigned base, int64_t disp) {
    buf_u8(&f->ops, EIR2_OP_STORE);
    buf_u8(&f->ops, (uint8_t)ty);
    buf_u8(&f->ops, has_base ? EIR2_MEM_HAS_BASE : 0);
    buf_slot(&f->regs, val);
    if (has_base)
        buf_slot(&f->regs, base);
    buf_sleb(&f->imms, disp);
}

static inline void em_memset(FnB* f, int has_base, unsigned base, int64_t disp, int64_t val, uint64_t len) {
    buf_u8(&f->ops, EIR2_OP_MEMSET);
    buf_u8(&f->ops, has_base ? EIR2_MEM_HAS_BASE : 0);
    if (has_base)
        buf_slot(&f->regs, base);
    buf_sleb(&f->imms, disp);
    buf_sleb(&f->imms, val);
    buf_uleb(&f->imms, len);
}

static inline void em_alloca(FnB* f, unsigned dst, uint64_t size, uint64_t align) {
    buf_u8(&f->ops, EIR2_OP_ALLOCA);
    buf_slot(&f->regs, dst);
    buf_uleb(&f->imms, size);
    buf_uleb(&f->imms, align);
}

static inline void em_trap(FnB* f) {
    buf_u8(&f->ops, EIR2_OP_TRAP);
}

static inline void em_unreachable(FnB* f) {
    buf_u8(&f->ops, EIR2_OP_UNREACHABLE);
}

static inline void em_ret_void(FnB* f) {
    buf_u8(&f->ops, EIR2_OP_RET);
}

static inline void em_ret_regs(FnB* f, const unsigned* slots, unsigned n) {
    buf_u8(&f->ops, EIR2_OP_RET);
    if (n > 0)
        buf_u8(&f->ops, 0);
    for (unsigned i = 0; i < n; i++)
        buf_slot(&f->regs, slots[i]);
}

static inline void em_br(FnB* f, uint32_t tgt) {
    buf_u8(&f->ops, EIR2_OP_BR);
    buf_uleb(&f->imms, tgt);
}

static inline void em_br_cond(FnB* f, unsigned cond, uint32_t t, uint32_t fl) {
    buf_u8(&f->ops, EIR2_OP_BR_COND);
    buf_slot(&f->regs, cond);
    buf_uleb(&f->imms, t);
    buf_uleb(&f->imms, fl);
}

static inline void em_br_cmp_i(FnB* f, Eir2Type oty, Eir2Pred pred, unsigned lhs, int b_imm, unsigned rhs, int64_t imm,
                               uint32_t t, uint32_t fl) {
    buf_u8(&f->ops, EIR2_OP_BR_CMP);
    buf_u8(&f->ops, (uint8_t)oty);
    buf_u8(&f->ops, (uint8_t)pred);
    buf_u8(&f->ops, b_imm ? EIR2_CMP_B_IMM : 0);
    buf_slot(&f->regs, lhs);
    if (b_imm)
        buf_sleb(&f->imms, imm);
    else
        buf_slot(&f->regs, rhs);
    buf_uleb(&f->imms, t);
    buf_uleb(&f->imms, fl);
}

static inline void em_br_cmp_f(FnB* f, Eir2Type oty, Eir2Pred pred, unsigned lhs, unsigned rhs, uint32_t t,
                               uint32_t fl) {
    buf_u8(&f->ops, EIR2_OP_BR_CMP);
    buf_u8(&f->ops, (uint8_t)(oty | EIR2_BRCMP_IS_FCMP));
    buf_u8(&f->ops, (uint8_t)pred);
    buf_u8(&f->ops, 0);
    buf_slot(&f->regs, lhs);
    buf_slot(&f->regs, rhs);
    buf_uleb(&f->imms, t);
    buf_uleb(&f->imms, fl);
}

static inline void em_call_int(FnB* f, uint32_t fidx, uint64_t ilive, uint64_t vlive, const unsigned* dsts,
                               unsigned ndst, const unsigned* args, unsigned narg) {
    (void)ilive;
    (void)vlive;
    buf_u8(&f->ops, EIR2_OP_CALL_INTERNAL);
    buf_u8(&f->ops, 0);
    for (unsigned i = 0; i < ndst; i++)
        buf_slot(&f->regs, dsts[i]);
    for (unsigned i = 0; i < narg; i++)
        buf_slot(&f->regs, args[i]);
    buf_uleb(&f->imms, fidx);
}

static inline void em_tail_call(FnB* f, uint32_t fidx, const unsigned* args, unsigned narg) {
    buf_u8(&f->ops, EIR2_OP_TAIL_CALL);
    buf_u8(&f->ops, 0);
    for (unsigned i = 0; i < narg; i++)
        buf_slot(&f->regs, args[i]);
    buf_uleb(&f->imms, fidx);
}

static inline void em_call_indirect(FnB* f, uint32_t tidx, uint32_t sidx, unsigned idx_slot, uint64_t ilive,
                                    uint64_t vlive, const unsigned* dsts, unsigned ndst, const unsigned* args,
                                    unsigned narg) {
    (void)ilive;
    (void)vlive;
    buf_u8(&f->ops, EIR2_OP_CALL_INDIRECT);
    buf_u8(&f->ops, 0);
    for (unsigned i = 0; i < ndst; i++)
        buf_slot(&f->regs, dsts[i]);
    buf_slot(&f->regs, idx_slot);
    for (unsigned i = 0; i < narg; i++)
        buf_slot(&f->regs, args[i]);
    buf_uleb(&f->imms, tidx);
    buf_uleb(&f->imms, sidx);
}

static inline void em_tail_call_indirect(FnB* f, uint32_t tidx, uint32_t sidx, unsigned idx_slot, const unsigned* args,
                                         unsigned narg) {
    buf_u8(&f->ops, EIR2_OP_TAIL_CALL_INDIRECT);
    buf_u8(&f->ops, 0);
    buf_slot(&f->regs, idx_slot);
    for (unsigned i = 0; i < narg; i++)
        buf_slot(&f->regs, args[i]);
    buf_uleb(&f->imms, tidx);
    buf_uleb(&f->imms, sidx);
}

static inline void em_call_math(FnB* f, Eir2MathCallee callee, Eir2Type rty, uint64_t ilive, uint64_t vlive,
                                unsigned dst, unsigned a0, int has_a1, unsigned a1) {
    (void)ilive;
    (void)vlive;
    buf_u8(&f->ops, EIR2_OP_CALL_MATH);
    buf_u8(&f->ops, (uint8_t)callee);
    buf_u8(&f->ops, (uint8_t)rty);
    buf_u8(&f->ops, has_a1 ? 2 : 1);
    buf_slot(&f->regs, dst);
    buf_slot(&f->regs, a0);
    if (has_a1)
        buf_slot(&f->regs, a1);
}

static inline void em_call_math_ri(FnB* f, Eir2MathCallee callee, Eir2Type rty, uint64_t ilive, uint64_t vlive,
                                   unsigned dst, unsigned a0, uint32_t pool_idx1) {
    (void)ilive;
    (void)vlive;
    buf_u8(&f->ops, EIR2_OP_CALL_MATH);
    buf_u8(&f->ops, (uint8_t)callee);
    buf_u8(&f->ops, (uint8_t)rty);
    buf_u8(&f->ops, 2 | EIR2_VAL_HAS_IMM);
    buf_u8(&f->ops, 0x02);
    buf_slot(&f->regs, dst);
    buf_slot(&f->regs, a0);
    buf_uleb(&f->imms, pool_idx1);
}

static inline void em_call_runtime(FnB* f, uint64_t intrin_id, uint64_t ilive, uint64_t vlive, unsigned dst,
                                   const unsigned* args, unsigned narg) {
    (void)ilive;
    (void)vlive;
    buf_u8(&f->ops, EIR2_OP_CALL_RUNTIME);
    buf_u8(&f->ops, 0);
    buf_slot(&f->regs, dst);
    for (unsigned i = 0; i < narg; i++)
        buf_slot(&f->regs, args[i]);
    buf_uleb(&f->imms, intrin_id);
}
