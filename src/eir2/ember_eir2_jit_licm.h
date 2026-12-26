#pragma once

// ember_eir2_jit_licm.h — internal LICM state and weighted candidate selection
// helpers included by tools/ember_eir2_jit_licm.c.

#include "ember_eir2_a64_asm.h"
#include "ember_eir2_jit_rt.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define LICM_MAX_EDGES 524288u
#define LICM_MAX_PAGES_TRACKED 64u
#define LICM_MAX_INTS_TRACKED 64u
#define LICM_MAX_FPS_TRACKED 64u
#define LICM_MAX_V128_TRACKED 64u

typedef struct {
    uint32_t key;
    uint32_t bb;
    uint8_t gain;
} PageUse;

typedef struct {
    uint64_t val;
    uint32_t bb;
    uint8_t gain;
} IntUse;

typedef struct {
    uint64_t fbits;
    uint32_t bb;
    uint8_t is_f32;
} FpUse;

typedef struct {
    Eir2JitV128 val;
    uint32_t bb;
} V128Use;

typedef struct {
    Eir2JitCfgBlock cfg;
    uint16_t int_calls;
    uint16_t c_calls;
} LicmBb;

typedef struct {
    const Eir2Module* m;
    Eir2JitLicmAbi abi;
    Eir2JitCur co;
    Eir2JitCur cr;
    Eir2JitCur ci;
    Eir2SigEntry cur_sig;
    uint32_t bb_count;
    uint32_t cur_bb;
    LicmBb* bbs;
    uint32_t* edges;
    size_t edge_len;
    size_t edge_cap;
    PageUse* page_uses;
    size_t page_len;
    size_t page_cap;
    IntUse* int_uses;
    size_t int_len;
    size_t int_cap;
    FpUse* fp_uses;
    size_t fp_len;
    size_t fp_cap;
    V128Use* v128_uses;
    size_t v128_len;
    size_t v128_cap;
    uint64_t narrow32_mask;
    int skip_edges;
    int failed;
} LicmCtx;

static inline uint64_t licm_v128_get_lane(Eir2JitV128 v, unsigned ebits, unsigned lane) {
    if (ebits == 64u) {
        return lane ? v.hi : v.lo;
    }
    uint64_t w = (lane < 2u) ? v.lo : v.hi;
    return (w >> (32u * (lane & 1u))) & 0xffffffffull;
}

static inline void licm_v128_put_lane(Eir2JitV128* v, unsigned ebits, unsigned lane, uint64_t bits) {
    if (ebits == 64u) {
        if (lane) {
            v->hi = bits;
        } else {
            v->lo = bits;
        }
        return;
    }
    uint64_t* w = (lane < 2u) ? &v->lo : &v->hi;
    unsigned sh = 32u * (lane & 1u);
    *w = (*w & ~(UINT64_C(0xffffffff) << sh)) | ((bits & UINT64_C(0xffffffff)) << sh);
}

static inline int licm_v128_is_zero(Eir2JitV128 v) {
    return (v.lo | v.hi) == 0u;
}

static inline int licm_overrun(const LicmCtx* c) {
    if (c->failed) {
        return 1;
    }
    return c->co.overrun != EIR2_STREAM_OK || c->cr.overrun != EIR2_STREAM_OK || c->ci.overrun != EIR2_STREAM_OK;
}

static inline void note_int_def(LicmCtx* c, Eir2Type ty, unsigned slot) {
    if (ty == EIR2_T_I64 && slot < 64u) {
        c->narrow32_mask &= ~(UINT64_C(1) << slot);
    }
}

static inline int licm_grow(LicmCtx* c, void** ptr, size_t len, size_t* cap, size_t elem_sz) {
    if (len < *cap) {
        return 0;
    }
    size_t ncap = *cap ? *cap * 2u : 64u;
    void* g = realloc(*ptr, ncap * elem_sz);
    if (!g) {
        c->failed = 1;
        return -1;
    }
    *ptr = g;
    *cap = ncap;
    return 0;
}

static inline void add_edge(LicmCtx* c, uint64_t tgt) {
    if (licm_overrun(c) || tgt >= c->bb_count) {
        c->failed = 1;
        return;
    }
    if (c->skip_edges) {
        return;
    }
    if (c->edge_len >= LICM_MAX_EDGES) {
        c->failed = 1;
        return;
    }
    if (licm_grow(c, (void**)&c->edges, c->edge_len, &c->edge_cap, sizeof(uint32_t)) == 0) {
        c->edges[c->edge_len++] = (uint32_t)tgt;
        c->bbs[c->cur_bb].cfg.edge_count++;
    }
}

static inline unsigned page_access_gain(uint32_t va, Eir2Type ty) {
    unsigned bits = eir2_type_bits(ty);
    unsigned nb = (bits <= 8u) ? 1u : (bits / 8u);
    if ((va % nb) == 0u && (va / nb) <= 0xfffu) {
        return 0u; /* already a single [HB, #uimm] instruction without hoisting */
    }
    unsigned base_cost = ((va >> 16) == 0u || (va & 0xffffu) == 0u) ? 2u : 3u;
    uint32_t off = va & 0xfffu;
    unsigned hoist_cost = ((off % nb) == 0u || off <= 255u) ? 1u : 2u;
    return (base_cost > hoist_cost) ? (base_cost - hoist_cost) : 0u;
}

static inline void record_page_use(LicmCtx* c, uint32_t va, Eir2Type ty) {
    if (!c->abi.hoist_pages || va < 4096u || c->failed) {
        return;
    }
    unsigned gain = page_access_gain(va, ty);
    if (gain == 0u) {
        return;
    }
    if (licm_grow(c, (void**)&c->page_uses, c->page_len, &c->page_cap, sizeof(PageUse)) == 0) {
        c->page_uses[c->page_len++] = (PageUse) { va & ~0xfffu, c->cur_bb, (uint8_t)gain };
    }
}

static inline int read_fp_pool_bits(LicmCtx* c, Eir2Type ty, uint64_t pool_idx, uint64_t* out_bits) {
    int is32 = (ty == EIR2_T_F32);
    if (pool_idx >= (is32 ? c->m->f32_count : c->m->f64_count)) {
        c->failed = 1;
        return -1;
    }
    *out_bits = 0;
    memcpy(out_bits, is32 ? (const void*)&c->m->f32_pool[pool_idx] : (const void*)&c->m->f64_pool[pool_idx],
           is32 ? 4u : 8u);
    return 0;
}

static inline void record_fp_use(LicmCtx* c, Eir2Type ty, uint64_t pool_idx) {
    if (!c->abi.hoist_fps || c->failed) {
        return;
    }
    uint64_t fbits = 0;
    if (read_fp_pool_bits(c, ty, pool_idx, &fbits) < 0 || fbits == 0u) {
        return; /* +0.0 is already a 1-insn register zero (fmov/pxor) */
    }
    if (licm_grow(c, (void**)&c->fp_uses, c->fp_len, &c->fp_cap, sizeof(FpUse)) == 0) {
        c->fp_uses[c->fp_len++] = (FpUse) { fbits, c->cur_bb, (uint8_t)(ty == EIR2_T_F32) };
    }
}

static inline void record_int_use(LicmCtx* c, uint64_t val, unsigned mov_discount) {
    if (!c->abi.hoist_ints || c->failed || val == 0u) {
        return;
    }
    unsigned m = a64_mov_ri_insns(val);
    if (m <= mov_discount) {
        return;
    }
    if (licm_grow(c, (void**)&c->int_uses, c->int_len, &c->int_cap, sizeof(IntUse)) == 0) {
        c->int_uses[c->int_len++] = (IntUse) { val, c->cur_bb, (uint8_t)(m - mov_discount) };
    }
}

static inline void record_int_mov_use(LicmCtx* c, uint64_t val) {
    record_int_use(c, val, 1u);
}

static inline int read_v128_pool_val(LicmCtx* c, Eir2Type ty, uint64_t pool_idx, Eir2JitV128* out) {
    if (pool_idx >= c->m->v128_count) {
        c->failed = 1;
        return -1;
    }
    *out = (Eir2JitV128) { 0, 0 };
    memcpy(&out->lo, c->m->v128_pool + pool_idx * 16u, 8);
    if (ty != EIR2_T_V2F32) {
        memcpy(&out->hi, c->m->v128_pool + pool_idx * 16u + 8u, 8);
    }
    return 0;
}

static inline void record_v128_val(LicmCtx* c, Eir2JitV128 v) {
    if (!c->abi.hoist_v128 || c->failed || licm_v128_is_zero(v)) {
        return; /* zero vector is already a 1-insn movi #0 */
    }
    if (licm_grow(c, (void**)&c->v128_uses, c->v128_len, &c->v128_cap, sizeof(V128Use)) == 0) {
        c->v128_uses[c->v128_len++] = (V128Use) { v, c->cur_bb };
    }
}

static inline void record_v128_use(LicmCtx* c, Eir2Type ty, uint64_t pool_idx) {
    if (!c->abi.hoist_v128 || c->failed) {
        return;
    }
    Eir2JitV128 v;
    if (read_v128_pool_val(c, ty, pool_idx, &v) == 0) {
        record_v128_val(c, v);
    }
}

static inline void record_consumed_int_imm(LicmCtx* c, Eir2Type ty, int64_t raw, int track) {
    if (!track || !c->abi.hoist_ints || licm_overrun(c)) {
        return;
    }
    uint64_t u = (uint64_t)raw & eir2_jit_width_mask(eir2_type_bits(ty));
    record_int_use(c, u, (track == 2) ? 1u : 0u);
}

static inline void record_pool_imm(LicmCtx* c, Eir2Type ty, uint64_t idx, int track) {
    if (!track || licm_overrun(c)) {
        return;
    }
    if (eir2_type_is_vec(ty)) {
        record_v128_use(c, ty, idx);
    } else {
        record_fp_use(c, ty, idx);
    }
}

/* track: 0 = skip tracking, 1 = operand-position use, 2 = move-to-reg (MOV_IMM). */
static inline void consume_imm(LicmCtx* c, Eir2Type ty, int track) {
    if (eir2_type_class(ty) == EIR2_RC_VEC) {
        record_pool_imm(c, ty, eir2_jit_cur_uleb(&c->ci), track);
    } else {
        record_consumed_int_imm(c, ty, eir2_jit_cur_sleb(&c->ci), track);
    }
}

static inline void load_sig(const Eir2Module* m, uint32_t si, Eir2SigEntry* out) {
    memcpy(out, m->sig_table + (size_t)si * sizeof(Eir2SigEntry), sizeof(Eir2SigEntry));
}

/* ---- Weighted candidate aggregation & greedy slot assignment ------------- */

typedef struct {
    uint64_t k0;
    uint64_t k1;
    uint64_t weight;
    uint8_t init_cost;
} LicmCand;

static inline void add_licm_cand(LicmCand* cands, uint32_t* ncand, uint32_t max_c, const LicmCand* item) {
    for (uint32_t k = 0; k < *ncand; k++) {
        if (cands[k].k0 == item->k0 && cands[k].k1 == item->k1) {
            cands[k].weight += item->weight;
            return;
        }
    }
    if (*ncand < max_c) {
        cands[(*ncand)++] = *item;
    }
}

static inline uint32_t pick_best_cand(const LicmCand* cands, uint32_t ncand, uint64_t call_cost, unsigned scale,
                               uint64_t min_w, uint64_t* out_net) {
    uint32_t best = ncand;
    uint64_t best_net = 0;
    for (uint32_t k = 0; k < ncand; k++) {
        uint64_t w = cands[k].weight;
        uint64_t cost = call_cost + cands[k].init_cost;
        if (w >= min_w && w * scale > cost && w * scale - cost > best_net) {
            best_net = w * scale - cost;
            best = k;
        }
    }
    *out_net = best_net;
    return best;
}

static inline uint64_t slot_call_cost(uint64_t c_clob_mask, unsigned slot, uint64_t call_int_w, uint64_t call_c_w) {
    int c_clob = ((UINT64_C(1) << slot) & c_clob_mask) != 0;
    return 2u * (call_int_w + (c_clob ? call_c_w : 0u));
}

static inline unsigned first_zero_bit(uint64_t blocked_mask, unsigned nreg) {
    for (unsigned s = 0; s < nreg; s++) {
        if (!((blocked_mask >> s) & 1u)) {
            return s;
        }
    }
    return nreg;
}

static inline unsigned pick_free_slot(uint64_t used_mask, unsigned nreg, uint64_t c_clob_mask) {
    /* Prefer C-callee-saved free regs first so hoisted values survive C calls. */
    unsigned cs = first_zero_bit(used_mask | c_clob_mask, nreg);
    return (cs < nreg) ? cs : first_zero_bit(used_mask, nreg);
}

static inline void collect_int_cands(const LicmCtx* c, const uint32_t* bb_w, LicmCand* pc, uint32_t* npc, LicmCand* ic,
                              uint32_t* nic) {
    for (size_t i = 0; i < c->page_len; i++) {
        LicmCand it = { c->page_uses[i].key, 0, (uint64_t)bb_w[c->page_uses[i].bb] * c->page_uses[i].gain, 3u };
        add_licm_cand(pc, npc, LICM_MAX_PAGES_TRACKED, &it);
    }
    for (size_t i = 0; i < c->int_len; i++) {
        LicmCand it = { c->int_uses[i].val, 0, (uint64_t)bb_w[c->int_uses[i].bb] * c->int_uses[i].gain, 0u };
        add_licm_cand(ic, nic, LICM_MAX_INTS_TRACKED, &it);
    }
    for (uint32_t k = 0; k < *nic; k++) {
        ic[k].init_cost = (uint8_t)(a64_mov_ri_insns(ic[k].k0) + 1u);
    }
}

static inline void record_hoist_page(Eir2JitFuncLicm* out, uint32_t page_va, unsigned slot) {
    out->pages[out->page_count++] = (Eir2JitHoistPage) { page_va, (uint8_t)slot };
    out->hoist_int_mask |= (UINT64_C(1) << slot);
}

static inline void record_hoist_int(Eir2JitFuncLicm* out, uint64_t val, unsigned slot) {
    out->ints[out->int_count++] = (Eir2JitHoistInt) { val, (uint8_t)slot };
    out->hoist_int_mask |= (UINT64_C(1) << slot);
}

static inline int commit_int_hoist(Eir2JitFuncLicm* out, unsigned slot, LicmCand* pc, uint32_t bp, uint64_t pnet, LicmCand* ic,
                            uint32_t bi, uint64_t inet) {
    if (pnet == 0u && inet == 0u) {
        return 0;
    }
    if (pnet >= inet) {
        record_hoist_page(out, (uint32_t)pc[bp].k0, slot);
        pc[bp].weight = 0;
    } else {
        record_hoist_int(out, ic[bi].k0, slot);
        ic[bi].weight = 0;
    }
    return 1;
}

static inline void select_hoist_ints(const LicmCtx* c, const uint32_t* bb_w, uint64_t used_int_mask, uint64_t call_int_w,
                              uint64_t call_c_w, Eir2JitFuncLicm* out) {
    if (c->page_len == 0 && c->int_len == 0) {
        return;
    }
    LicmCand pc[LICM_MAX_PAGES_TRACKED], ic[LICM_MAX_INTS_TRACKED];
    uint32_t npc = 0, nic = 0;
    collect_int_cands(c, bb_w, pc, &npc, ic, &nic);
    uint64_t used = used_int_mask;
    for (;;) {
        unsigned slot = pick_free_slot(used, c->abi.nint_reg, c->abi.c_call_int_mask);
        if (slot >= c->abi.nint_reg) {
            break;
        }
        uint64_t cc = slot_call_cost(c->abi.c_call_int_mask, slot, call_int_w, call_c_w);
        uint64_t pnet = 0, inet = 0;
        uint32_t bp = (out->page_count < EIR2_JIT_MAX_HOIST_PAGES) ? pick_best_cand(pc, npc, cc, 1u, 1u, &pnet) : npc;
        uint32_t bi = (out->int_count < EIR2_JIT_MAX_HOIST_INT) ? pick_best_cand(ic, nic, cc, 1u, 1u, &inet) : nic;
        if (!commit_int_hoist(out, slot, pc, bp, pnet, ic, bi, inet)) {
            break;
        }
        used |= (UINT64_C(1) << slot);
    }
}

static inline uint64_t licm_vec_c_clob_mask(const Eir2JitLicmAbi* abi) {
    if (abi->c_call_vec_scalar_mask) {
        return abi->c_call_vec_scalar_mask;
    }
    return (abi->nvec_reg >= 64u) ? ~UINT64_C(0) : ((UINT64_C(1) << abi->nvec_reg) - 1u);
}

static inline void collect_vec_cands(const LicmCtx* c, const uint32_t* bb_w, LicmCand* fc, uint32_t* nfc, LicmCand* vc,
                              uint32_t* nvc) {
    for (size_t i = 0; i < c->fp_len; i++) {
        LicmCand it = { c->fp_uses[i].fbits, c->fp_uses[i].is_f32, bb_w[c->fp_uses[i].bb], 2u };
        add_licm_cand(fc, nfc, LICM_MAX_FPS_TRACKED, &it);
    }
    for (size_t i = 0; i < c->v128_len; i++) {
        LicmCand it = { c->v128_uses[i].val.lo, c->v128_uses[i].val.hi, bb_w[c->v128_uses[i].bb], 2u };
        add_licm_cand(vc, nvc, LICM_MAX_V128_TRACKED, &it);
    }
}

static inline void record_hoist_fp(Eir2JitFuncLicm* out, uint64_t fbits, uint8_t is32, unsigned slot) {
    out->fps[out->fp_count++] = (Eir2JitHoistFp) { fbits, is32, (uint8_t)slot };
    out->hoist_vec_mask |= (UINT64_C(1) << slot);
}

static inline void record_hoist_v128(Eir2JitFuncLicm* out, uint64_t lo, uint64_t hi, unsigned slot) {
    out->v128s[out->v128_count++] = (Eir2JitHoistV128) { { lo, hi }, (uint8_t)slot };
    out->hoist_vec_mask |= (UINT64_C(1) << slot);
    out->hoist_v128_mask |= (UINT64_C(1) << slot);
}

static inline unsigned commit_vec_hoist(Eir2JitFuncLicm* out, unsigned fslot, unsigned vslot, LicmCand* fc, uint32_t bf,
                                 uint64_t fnet, LicmCand* vc, uint32_t bv, uint64_t vnet) {
    if (fnet == 0u && vnet == 0u) {
        return UINT32_MAX;
    }
    if (fnet >= vnet) {
        record_hoist_fp(out, fc[bf].k0, (uint8_t)fc[bf].k1, fslot);
        fc[bf].weight = 0;
        return fslot;
    }
    record_hoist_v128(out, vc[bv].k0, vc[bv].k1, vslot);
    vc[bv].weight = 0;
    return vslot;
}

static inline void select_hoist_vecs(const LicmCtx* c, const uint32_t* bb_w, uint64_t used_vec_mask, uint64_t call_int_w,
                              uint64_t call_c_w, Eir2JitFuncLicm* out) {
    if (c->fp_len == 0 && c->v128_len == 0) {
        return;
    }
    LicmCand fc[LICM_MAX_FPS_TRACKED], vc[LICM_MAX_V128_TRACKED];
    uint32_t nfc = 0, nvc = 0;
    collect_vec_cands(c, bb_w, fc, &nfc, vc, &nvc);
    uint64_t c_vec_mask = licm_vec_c_clob_mask(&c->abi);
    uint64_t vcc = 2u * (call_int_w + call_c_w);
    uint64_t used = used_vec_mask;
    for (;;) {
        unsigned fslot = pick_free_slot(used, c->abi.nvec_reg, c_vec_mask);
        if (fslot >= c->abi.nvec_reg) {
            break;
        }
        unsigned vslot = pick_free_slot(used, c->abi.nvec_reg, ~c_vec_mask);
        uint64_t fcc = slot_call_cost(c_vec_mask, fslot, call_int_w, call_c_w);
        uint64_t fnet = 0, vnet = 0;
        uint32_t bf = (out->fp_count < EIR2_JIT_MAX_HOIST_FP) ? pick_best_cand(fc, nfc, fcc, 2u, 4u, &fnet) : nfc;
        uint32_t bv = (out->v128_count < EIR2_JIT_MAX_HOIST_V128) ? pick_best_cand(vc, nvc, vcc, 2u, 4u, &vnet) : nvc;
        unsigned chosen = commit_vec_hoist(out, fslot, vslot, fc, bf, fnet, vc, bv, vnet);
        if (chosen >= c->abi.nvec_reg) {
            break;
        }
        used |= (UINT64_C(1) << chosen);
    }
}
