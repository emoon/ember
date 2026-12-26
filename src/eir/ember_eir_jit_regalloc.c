// ember_eir_jit_regalloc.c — ISA-specific JIT register allocation solver for
// the EIR JIT backends (x86-64 and AArch64).
//
// Runs bottom-up over the module call graph (leaves before callers) and assigns
// each function's virtual INT and VEC slots to physical hardware registers or
// tightly packed stack spill homes using CFG loop weights, per-ISA callee-saved
// ABI masks, bottom-up IPRA physical clobber masks, and scalar-only VEC
// tracking (strictly f32/f64).

#include "ember_eir_jit_regalloc_internal.h"

#include <stdlib.h>
#include <string.h>

typedef struct {
    uint64_t int_clob;
    uint64_t vec_full_clob;
    uint64_t vec_scalar_clob;
    int computed;
} RaClobber;

typedef struct {
    uint32_t slot_count;
    unsigned nreg;
    unsigned nparam;
    uint64_t c_clob_scalar;
    uint64_t c_clob_full;
    const uint64_t* weight;
    const uint64_t* ccall_w;
    const uint64_t* icall_w;
    const uint64_t* reg_pen;
    const uint64_t* aff;
    const uint8_t* is_non_scalar;
} RaClassInput;

typedef struct {
    uint64_t* int_w;
    uint64_t* vec_w;
    uint64_t* int_ccall_w;
    uint64_t* vec_ccall_w;
    uint64_t* int_icall_w;
    uint64_t* vec_icall_w;
    uint64_t* int_reg_pen;
    uint64_t* vec_reg_pen;
    uint64_t* int_aff;
    uint64_t* vec_aff;
} RaFuncCosts;

static inline uint64_t ra_low_mask(unsigned count, unsigned max_regs) {
    unsigned n = count < max_regs ? count : max_regs;
    if (n == 0) {
        return 0u;
    }
    return (n >= 64u) ? ~UINT64_C(0) : ((UINT64_C(1) << n) - 1u);
}

static uint64_t slot_hw_score(const uint64_t* weight, uint32_t v, unsigned nreg) {
    // Respect LLVM-BFI priority ranking for slots < nreg unless a
    // higher slot is at least a full loop nesting level (8x) hotter.
    uint64_t w = weight[v];
    if (v >= nreg) {
        return w;
    }
    return (w <= UINT64_MAX / 8u) ? (w * 8u) : UINT64_MAX;
}

static uint32_t pick_heaviest_unmarked(const uint64_t* weight, const uint8_t* chosen, uint32_t n, unsigned nreg) {
    uint32_t best = n;
    uint64_t best_sc = 0;
    for (uint32_t v = 0; v < n; v++) {
        if (chosen[v]) {
            continue;
        }
        uint64_t sc = slot_hw_score(weight, v, nreg);
        if (best == n || sc > best_sc) {
            best = v;
            best_sc = sc;
        }
    }
    return best;
}

static int is_more_call_sensitive(const RaClassInput* in, uint32_t v, uint32_t best, uint64_t cw, uint64_t best_cw) {
    if (best == in->slot_count || cw > best_cw) {
        return 1;
    }
    return cw == best_cw && in->weight[v] > in->weight[best];
}

static uint32_t pick_most_call_sensitive(const RaClassInput* in, const uint8_t* in_hw, const uint8_t* placed) {
    uint32_t best = in->slot_count;
    uint64_t best_cw = 0;
    for (uint32_t v = 0; v < in->slot_count; v++) {
        if (!in_hw[v] || placed[v]) {
            continue;
        }
        uint64_t cw = in->ccall_w[v] + in->icall_w[v];
        if (is_more_call_sensitive(in, v, best, cw, best_cw)) {
            best = v;
            best_cw = cw;
        }
    }
    return best;
}

static uint64_t eval_reg_cost(const RaClassInput* in, uint32_t v, unsigned p) {
    uint64_t c_mask = (in->is_non_scalar && in->is_non_scalar[v]) ? in->c_clob_full : in->c_clob_scalar;
    uint64_t pen = in->reg_pen ? in->reg_pen[(size_t)v * in->nreg + p] : 0u;
    if ((c_mask >> p) & 1u) {
        return pen + 2u * in->ccall_w[v];
    }
    if (in->ccall_w[v] == 0 && p >= in->nparam) {
        // Keep C-callee-saved regs free in non-C-calling leaves for callers.
        return pen + 1u;
    }
    return pen;
}

static int is_better_hw_reg(uint64_t cost, uint64_t best_cost, uint64_t aff, uint64_t best_aff, unsigned p,
                            unsigned best_p, uint32_t v) {
    if (cost != best_cost) {
        return cost < best_cost;
    }
    if (aff != best_aff) {
        return aff > best_aff;
    }
    return p == v && best_p != v;
}

static unsigned pick_best_hw_reg(const RaClassInput* in, uint32_t v, uint64_t used_mask) {
    unsigned best_p = in->nreg;
    uint64_t best_cost = UINT64_MAX;
    uint64_t best_aff = 0;
    for (unsigned p = 0; p < in->nreg; p++) {
        if ((used_mask >> p) & 1u) {
            continue;
        }
        uint64_t cost = eval_reg_cost(in, v, p);
        uint64_t aff = in->aff ? in->aff[(size_t)v * in->nreg + p] : 0u;
        if (best_p == in->nreg || is_better_hw_reg(cost, best_cost, aff, best_aff, p, best_p, v)) {
            best_p = p;
            best_cost = cost;
            best_aff = aff;
        }
    }
    return best_p;
}

static void select_hw_candidates(const RaClassInput* in, unsigned hw_cnt, uint8_t* in_hw) {
    for (unsigned k = 0; k < hw_cnt; k++) {
        uint32_t v = pick_heaviest_unmarked(in->weight, in_hw, in->slot_count, in->nreg);
        in_hw[v] = 1;
    }
}

static uint64_t assign_hw_regs(const RaClassInput* in, unsigned hw_cnt, const uint8_t* in_hw, uint8_t* placed,
                               uint16_t* out_loc, uint64_t* out_scalar_hw_mask) {
    uint64_t used = 0;
    for (unsigned k = 0; k < hw_cnt; k++) {
        uint32_t v = pick_most_call_sensitive(in, in_hw, placed);
        placed[v] = 1;
        unsigned p = pick_best_hw_reg(in, v, used);
        out_loc[v] = (uint16_t)p;
        used |= (UINT64_C(1) << p);
        if (out_scalar_hw_mask && in->is_non_scalar && !in->is_non_scalar[v]) {
            *out_scalar_hw_mask |= (UINT64_C(1) << p);
        }
    }
    return used;
}

static uint32_t assign_spill_homes(const RaClassInput* in, const uint8_t* in_hw, uint16_t* out_loc,
                                   uint8_t* spill_scalar) {
    uint32_t sp_idx = 0;
    for (uint32_t v = 0; v < in->slot_count; v++) {
        if (in_hw[v]) {
            continue;
        }
        out_loc[v] = (uint16_t)(in->nreg + sp_idx);
        if (spill_scalar && in->is_non_scalar && !in->is_non_scalar[v]) {
            spill_scalar[sp_idx] = 1;
        }
        sp_idx++;
    }
    return sp_idx;
}

typedef struct {
    uint16_t* loc;
    uint32_t* spills;
    uint64_t* used_mask;
    uint64_t* scalar_hw_mask;
    uint8_t** spill_scalar;
} RaClassOut;

static int alloc_class_scratch(const RaArenas* arenas, uint32_t slot_count, uint32_t spills, uint8_t** in_hw,
                               uint8_t** placed, uint8_t** sc_arr) {
    *in_hw = (uint8_t*)ember_arena_calloc(arenas->work, slot_count, 1);
    *placed = (uint8_t*)ember_arena_calloc(arenas->work, slot_count, 1);
    if (sc_arr) {
        *sc_arr = spills ? (uint8_t*)ember_arena_calloc(arenas->out, spills, 1) : NULL;
    }
    int ok_sc = (!sc_arr || spills == 0 || *sc_arr != NULL);
    return (*in_hw != NULL && *placed != NULL && ok_sc) ? 0 : -1;
}

static void reset_class_out(const RaClassOut* out) {
    *out->spills = 0;
    *out->used_mask = 0;
    if (out->scalar_hw_mask) {
        *out->scalar_hw_mask = 0;
    }
}

static int assign_class_locations(const RaArenas* arenas, const RaClassInput* in, const RaClassOut* out) {
    reset_class_out(out);
    if (in->slot_count == 0) {
        return 0;
    }
    uint8_t *in_hw = NULL, *placed = NULL, *sc_arr = NULL;
    uint32_t spills = in->slot_count > in->nreg ? (in->slot_count - in->nreg) : 0u;
    uint8_t** sc_ptr = out->spill_scalar ? &sc_arr : NULL;
    if (alloc_class_scratch(arenas, in->slot_count, spills, &in_hw, &placed, sc_ptr) < 0) {
        return -1;
    }
    unsigned hw_cnt = in->slot_count < in->nreg ? in->slot_count : in->nreg;
    select_hw_candidates(in, hw_cnt, in_hw);
    *out->used_mask = assign_hw_regs(in, hw_cnt, in_hw, placed, out->loc, out->scalar_hw_mask);
    *out->spills = assign_spill_homes(in, in_hw, out->loc, sc_arr);
    if (out->spill_scalar) {
        *out->spill_scalar = sc_arr;
    }
    return 0;
}

// ---- Call clobber lookup & cost accumulation -----------------------------

static RaClobber clobber_all(const EirJitRegallocAbi* abi) {
    uint64_t ai = ra_low_mask(abi->nint_reg, abi->nint_reg);
    uint64_t av = ra_low_mask(abi->nvec_reg, abi->nvec_reg);
    return (RaClobber) { ai, av, av, 1 };
}

static void merge_icall_clobbers(const EirModule* m, const EirJitRegallocAbi* abi, const RaClobber* clobs,
                                 uint32_t tidx, RaClobber* acc) {
    EirIcallTableEntry te;
    memcpy(&te, m->icall_tables + (size_t)tidx * sizeof(te), sizeof(te));
    if ((uint64_t)te.entries_off + te.entry_count > m->icall_entry_count) {
        *acc = clobber_all(abi);
        return;
    }
    for (uint32_t e = 0; e < te.entry_count; e++) {
        uint32_t f = m->icall_entries[te.entries_off + e];
        if (f >= m->func_count || !clobs[f].computed) {
            *acc = clobber_all(abi);
            return;
        }
        acc->int_clob |= clobs[f].int_clob;
        acc->vec_full_clob |= clobs[f].vec_full_clob;
        acc->vec_scalar_clob |= clobs[f].vec_scalar_clob;
    }
}

static RaClobber lookup_call_clobber(const EirModule* m, const EirJitRegallocAbi* abi, const RaClobber* clobs,
                                     const RaCallSite* cs) {
    RaClobber r = { 0 };
    r.int_clob = ra_low_mask(cs->n_int_p, abi->nint_reg) | ra_low_mask(cs->n_int_r, abi->nint_reg);
    uint64_t av = ra_low_mask(cs->n_vec_p, abi->nvec_reg) | ra_low_mask(cs->n_vec_r, abi->nvec_reg);
    r.vec_full_clob = av;
    r.vec_scalar_clob = av;
    if (cs->kind == RA_CALL_INTERNAL && cs->target < m->func_count && clobs[cs->target].computed) {
        r.int_clob |= clobs[cs->target].int_clob;
        r.vec_full_clob |= clobs[cs->target].vec_full_clob;
        r.vec_scalar_clob |= clobs[cs->target].vec_scalar_clob;
    } else if (cs->kind == RA_CALL_INDIRECT && cs->target < m->icall_table_count) {
        merge_icall_clobbers(m, abi, clobs, cs->target, &r);
    } else {
        r = clobber_all(abi);
    }
    return r;
}

static int alloc_u64_pair(EmberArena* a, size_t n, uint64_t** out_a, uint64_t** out_b) {
    *out_a = (uint64_t*)ember_arena_calloc(a, n, sizeof(uint64_t));
    *out_b = (uint64_t*)ember_arena_calloc(a, n, sizeof(uint64_t));
    return (*out_a && *out_b) ? 0 : -1;
}

static int alloc_func_costs(EmberArena* work, RaFuncCosts* fc, uint32_t ni, uint32_t nv, unsigned nint_reg,
                            unsigned nvec_reg) {
    size_t si = ni ? ni : 1u;
    size_t sv = nv ? nv : 1u;
    int rc = alloc_u64_pair(work, si, &fc->int_w, &fc->int_ccall_w);
    rc |= alloc_u64_pair(work, sv, &fc->vec_w, &fc->vec_ccall_w);
    fc->int_icall_w = (uint64_t*)ember_arena_calloc(work, si, sizeof(uint64_t));
    fc->vec_icall_w = (uint64_t*)ember_arena_calloc(work, sv, sizeof(uint64_t));
    if (!fc->int_icall_w || !fc->vec_icall_w) {
        rc = -1;
    }
    rc |= alloc_u64_pair(work, si * nint_reg, &fc->int_reg_pen, &fc->int_aff);
    rc |= alloc_u64_pair(work, sv * nvec_reg, &fc->vec_reg_pen, &fc->vec_aff);
    return rc ? -1 : 0;
}

static void add_slot_reg_pen(uint64_t* row, unsigned nreg, uint64_t clob_mask, uint64_t w) {
    for (unsigned p = 0; p < nreg; p++) {
        if ((clob_mask >> p) & 1u) {
            row[p] += 2u * w;
        }
    }
}

static void add_int_call_penalties(uint64_t live_mask, uint32_t nslots, unsigned nreg, uint64_t clob_mask, uint64_t w,
                                   uint64_t* icall_w, uint64_t* reg_pen) {
    uint32_t lim = nslots < 64u ? nslots : 64u;
    for (uint32_t v = 0; v < lim; v++) {
        if ((live_mask >> v) & 1u) {
            icall_w[v] += w;
            add_slot_reg_pen(reg_pen + (size_t)v * nreg, nreg, clob_mask, w);
        }
    }
}

static void add_vec_call_penalties(uint64_t live_mask, uint32_t nslots, unsigned nreg, const RaClobber* cl,
                                   const uint8_t* non_scalar, uint64_t w, uint64_t* icall_w, uint64_t* reg_pen) {
    uint32_t lim = nslots < 64u ? nslots : 64u;
    for (uint32_t v = 0; v < lim; v++) {
        if ((live_mask >> v) & 1u) {
            icall_w[v] += w;
            uint64_t cm = non_scalar[v] ? cl->vec_full_clob : cl->vec_scalar_clob;
            add_slot_reg_pen(reg_pen + (size_t)v * nreg, nreg, cm, w);
        }
    }
}

static void add_c_call_weights(uint64_t mask, uint32_t nslots, uint64_t w, uint64_t* ccall_w) {
    uint32_t lim = nslots < 64u ? nslots : 64u;
    for (uint32_t v = 0; v < lim; v++) {
        if ((mask >> v) & 1u) {
            ccall_w[v] += w;
        }
    }
}

static void accumulate_call_costs(const RaFuncScan* s, const EirJitFuncLiveness* lv, const uint32_t* bb_w,
                                  const RaClobber* clobs, RaFuncCosts* fc) {
    for (size_t k = 0; k < s->call_len; k++) {
        uint32_t li = s->calls[k].lv_idx;
        if (li >= lv->count) {
            continue;
        }
        uint64_t w = bb_w[s->calls[k].bb];
        uint64_t im = lv->calls[li].int_mask;
        uint64_t vm = lv->calls[li].vec_mask;
        if (s->calls[k].kind == RA_CALL_C_ABI) {
            add_c_call_weights(im, s->fe.int_slots, w, fc->int_ccall_w);
            add_c_call_weights(vm, s->fe.vec_slots, w, fc->vec_ccall_w);
            continue;
        }
        RaClobber cl = lookup_call_clobber(s->m, &s->abi, clobs, &s->calls[k]);
        add_int_call_penalties(im, s->fe.int_slots, s->abi.nint_reg, cl.int_clob, w, fc->int_icall_w, fc->int_reg_pen);
        add_vec_call_penalties(vm, s->fe.vec_slots, s->abi.nvec_reg, &cl, s->vec_non_scalar, w, fc->vec_icall_w,
                               fc->vec_reg_pen);
    }
}

static void accumulate_uses(const RaFuncScan* s, const uint32_t* bb_w, RaFuncCosts* fc) {
    for (size_t i = 0; i < s->use_len; i++) {
        uint32_t sl = s->uses[i].slot;
        uint64_t* dst = s->uses[i].is_vec ? fc->vec_w : fc->int_w;
        uint32_t lim = s->uses[i].is_vec ? s->fe.vec_slots : s->fe.int_slots;
        if (sl < lim) {
            dst[sl] += bb_w[s->uses[i].bb];
        }
    }
}

static void accumulate_affs(const RaFuncScan* s, const uint32_t* bb_w, RaFuncCosts* fc) {
    for (size_t i = 0; i < s->aff_len; i++) {
        uint32_t sl = s->affs[i].slot;
        uint32_t lim = s->affs[i].is_vec ? s->fe.vec_slots : s->fe.int_slots;
        unsigned nr = s->affs[i].is_vec ? s->abi.nvec_reg : s->abi.nint_reg;
        uint64_t* dst = s->affs[i].is_vec ? fc->vec_aff : fc->int_aff;
        if (sl < lim) {
            dst[(size_t)sl * nr + s->affs[i].pref_reg] += bb_w[s->affs[i].bb];
        }
    }
}

static void accumulate_uses_and_affs(const RaFuncScan* s, const uint32_t* bb_w, RaFuncCosts* fc) {
    accumulate_uses(s, bb_w, fc);
    accumulate_affs(s, bb_w, fc);
}

static void summarize_func_clobber(const RaFuncScan* s, const EirJitFuncRegalloc* fra, const RaClobber* clobs,
                                   RaClobber* out) {
    unsigned nr_i = 0, nr_v = 0;
    eir_ra_count_type_list(s->m->sig_types + s->cur_sig.types_off + s->cur_sig.param_count, s->cur_sig.ret_count, &nr_i,
                       &nr_v);
    uint64_t ci = fra->used_hw_int_mask | ra_low_mask(nr_i, s->abi.nint_reg);
    uint64_t cvf = fra->used_hw_vec_mask | ra_low_mask(nr_v, s->abi.nvec_reg);
    uint64_t cvs = cvf;
    if (s->has_c_call) {
        ci |= s->abi.c_call_int_mask;
        cvf |= s->abi.c_call_vec_full_mask;
        cvs |= s->abi.c_call_vec_scalar_mask;
    }
    for (size_t k = 0; k < s->call_len; k++) {
        if (s->calls[k].kind != RA_CALL_C_ABI) {
            RaClobber sub = lookup_call_clobber(s->m, &s->abi, clobs, &s->calls[k]);
            ci |= sub.int_clob;
            cvf |= sub.vec_full_clob;
            cvs |= sub.vec_scalar_clob;
        }
    }
    *out = (RaClobber) { ci, cvf, cvs, 1 };
}

typedef struct {
    const RaArenas* arenas;
    const EirJitRegallocAbi* abi;
    RaClobber* clobs;
} RaSolveCtx;

static int solve_func_regalloc(const RaSolveCtx* rctx, const RaFuncScan* s, const EirJitFuncLiveness* lv,
                               RaFuncCosts* fc, EirJitFuncRegalloc* fra) {
    unsigned np_i = 0, np_v = 0;
    eir_ra_count_type_list(s->m->sig_types + s->cur_sig.types_off, s->cur_sig.param_count, &np_i, &np_v);
    accumulate_uses_and_affs(s, fra->bb_weights, fc);
    if (s->call_len > 0) {
        accumulate_call_costs(s, lv, fra->bb_weights, rctx->clobs, fc);
    }
    RaClassInput in_i = { s->fe.int_slots,
                          s->abi.nint_reg,
                          np_i,
                          s->abi.c_call_int_mask,
                          s->abi.c_call_int_mask,
                          fc->int_w,
                          fc->int_ccall_w,
                          fc->int_icall_w,
                          fc->int_reg_pen,
                          fc->int_aff,
                          NULL };
    RaClassInput in_v = { s->fe.vec_slots,
                          s->abi.nvec_reg,
                          np_v,
                          s->abi.c_call_vec_scalar_mask,
                          s->abi.c_call_vec_full_mask,
                          fc->vec_w,
                          fc->vec_ccall_w,
                          fc->vec_icall_w,
                          fc->vec_reg_pen,
                          fc->vec_aff,
                          s->vec_non_scalar };
    RaClassOut out_i = { fra->int_loc, &fra->int_spill_count, &fra->used_hw_int_mask, NULL, NULL };
    RaClassOut out_v = { fra->vec_loc, &fra->vec_spill_count, &fra->used_hw_vec_mask, &fra->scalar_vec_hw_mask,
                         &fra->vec_spill_is_scalar };
    if (assign_class_locations(rctx->arenas, &in_i, &out_i) < 0) {
        return -1;
    }
    return assign_class_locations(rctx->arenas, &in_v, &out_v);
}

static int alloc_func_outputs(const RaSolveCtx* rctx, const RaFuncScan* s, EirJitFuncRegalloc* fra, RaFuncCosts* fc) {
    EmberArena* oa = rctx->arenas->out;
    fra->int_loc = s->fe.int_slots ? (uint16_t*)ember_arena_calloc(oa, s->fe.int_slots, sizeof(uint16_t)) : NULL;
    fra->vec_loc = s->fe.vec_slots ? (uint16_t*)ember_arena_calloc(oa, s->fe.vec_slots, sizeof(uint16_t)) : NULL;
    fra->bb_weights = (uint32_t*)ember_arena_alloc_array(oa, s->fe.bb_count, sizeof(uint32_t));
    fra->bb_narrow32_in = (uint64_t*)ember_arena_alloc_array(oa, s->fe.bb_count, sizeof(uint64_t));
    int ok_loc = (!s->fe.int_slots || fra->int_loc) && (!s->fe.vec_slots || fra->vec_loc);
    if (!ok_loc || !fra->bb_weights || !fra->bb_narrow32_in) {
        return -1;
    }
    return alloc_func_costs(rctx->arenas->work, fc, s->fe.int_slots, s->fe.vec_slots, rctx->abi->nint_reg,
                            rctx->abi->nvec_reg);
}

typedef struct {
    uint8_t* flags; // bit 0: visited, bit 1: in queue
    uint32_t* queue;
    uint32_t qhead;
    uint32_t qtail;
    uint32_t qcap;
} RaN32Worklist;

static void n32_enqueue(RaN32Worklist* wl, uint32_t b) {
    if (wl->flags[b] & 2u) {
        return;
    }
    wl->flags[b] |= 2u;
    wl->queue[wl->qtail++] = b;
    if (wl->qtail == wl->qcap) {
        wl->qtail = 0;
    }
}

static uint32_t n32_pop(RaN32Worklist* wl) {
    uint32_t b = wl->queue[wl->qhead++];
    if (wl->qhead == wl->qcap) {
        wl->qhead = 0;
    }
    wl->flags[b] &= (uint8_t)~2u;
    return b;
}

static void n32_merge_succ(RaN32Worklist* wl, uint64_t* out_bb_in, uint32_t t, uint64_t out_m) {
    if (!(wl->flags[t] & 1u)) {
        wl->flags[t] |= 1u;
        out_bb_in[t] = out_m;
        n32_enqueue(wl, t);
    } else if ((out_bb_in[t] & ~out_m) != 0u) {
        out_bb_in[t] &= out_m;
        n32_enqueue(wl, t);
    }
}

static void n32_run_worklist(const RaFuncScan* s, RaN32Worklist* wl, uint64_t* out_bb_in) {
    uint32_t nbb = s->fe.bb_count;
    wl->flags[0] = 1u;
    out_bb_in[0] = s->narrow32_entry_in;
    n32_enqueue(wl, 0);
    while (wl->qhead != wl->qtail) {
        uint32_t b = n32_pop(wl);
        uint64_t out_m = eir_jit_narrow32_step(out_bb_in[b], s->bb_n32_set[b], s->bb_n32_clr[b]);
        uint32_t es = s->bbs[b].edge_start;
        uint32_t ec = s->bbs[b].edge_count;
        for (uint32_t e = 0; e < ec; e++) {
            uint32_t t = s->edges[es + e];
            if (t < nbb) {
                n32_merge_succ(wl, out_bb_in, t, out_m);
            }
        }
    }
}

static int solve_narrow32(EmberArena* work, const RaFuncScan* s, uint64_t* out_bb_in) {
    uint32_t nbb = s->fe.bb_count;
    memset(out_bb_in, 0, nbb * sizeof(uint64_t));
    if (s->bbs[0].edge_count == 0) {
        out_bb_in[0] = s->narrow32_entry_in;
        return 0;
    }
    EmberArenaMark mark = ember_arena_mark(work);
    uint8_t stk_flags[64];
    uint32_t stk_queue[65];
    int heap = (nbb > 64u);
    uint8_t* flags = heap ? (uint8_t*)ember_arena_calloc(work, nbb, 1) : (memset(stk_flags, 0, nbb), stk_flags);
    uint32_t* queue = heap ? (uint32_t*)ember_arena_alloc_array(work, (size_t)nbb + 1u, sizeof(uint32_t)) : stk_queue;
    int ok = (flags != NULL) && (queue != NULL);
    if (ok) {
        RaN32Worklist wl = { flags, queue, 0, 0, nbb + 1u };
        n32_run_worklist(s, &wl, out_bb_in);
    }
    ember_arena_reset(work, mark);
    return ok ? 0 : -1;
}

static uint64_t map_def_mask(const uint8_t* defs, const uint16_t* locs, uint32_t slot_count, unsigned nreg) {
    uint64_t mask = 0;
    for (uint32_t s = 0; s < slot_count; s++) {
        if (defs[s] && locs[s] < nreg && locs[s] < 64u) {
            mask |= UINT64_C(1) << locs[s];
        }
    }
    return mask;
}

static uint64_t map_remapped_params(const uint16_t* locs, uint32_t slot_count, unsigned nparam, unsigned nreg) {
    uint64_t mask = 0;
    for (unsigned p = 0; p < nparam && p < slot_count; p++) {
        if (locs[p] != p && locs[p] < nreg && locs[p] < 64u) {
            mask |= UINT64_C(1) << locs[p];
        }
    }
    return mask;
}

static void record_ipra_local_summary(const RaFuncScan* s, EirJitFuncRegalloc* fra) {
    unsigned nip = 0, nvp = 0, nir = 0, nvr = 0;
    const uint8_t* st = s->m->sig_types + s->cur_sig.types_off;
    eir_ra_count_type_list(st, s->cur_sig.param_count, &nip, &nvp);
    eir_ra_count_type_list(st + s->cur_sig.param_count, s->cur_sig.ret_count, &nir, &nvr);
    uint64_t di = ra_low_mask(nir, s->abi.nint_reg) | ra_low_mask(s->max_call_ip, s->abi.nint_reg);
    uint64_t dv = ra_low_mask(nvr, s->abi.nvec_reg) | ra_low_mask(s->max_call_vp, s->abi.nvec_reg);
    di |= map_remapped_params(fra->int_loc, fra->int_slot_count, nip, s->abi.nint_reg);
    dv |= map_remapped_params(fra->vec_loc, fra->vec_slot_count, nvp, s->abi.nvec_reg);
    di |= map_def_mask(s->int_def, fra->int_loc, fra->int_slot_count, s->abi.nint_reg);
    dv |= map_def_mask(s->vec_def, fra->vec_loc, fra->vec_slot_count, s->abi.nvec_reg);
    fra->ipra_int_local = di;
    fra->ipra_vec_local = dv;
    fra->ipra_need_c_call = (uint8_t)(s->has_c_call != 0);
}

static int any_ge64_in_hw(const uint16_t* locs, uint32_t slot_count, unsigned nreg) {
    for (uint32_t v = EIR_LIVE_MASK_BITS; v < slot_count; v++) {
        if (locs[v] < nreg) {
            return 1;
        }
    }
    return 0;
}

static uint64_t remap_live_mask(uint64_t vmask, const uint16_t* locs, uint32_t slot_count, unsigned nreg) {
    uint64_t pmask = 0;
    while (vmask != 0u) {
        unsigned v = (unsigned)__builtin_ctzll(vmask);
        vmask &= vmask - 1u;
        if (v < slot_count && locs[v] < nreg) {
            pmask |= UINT64_C(1) << locs[v];
        }
    }
    return pmask;
}

static int materialize_post_ra_liveness(EmberArena* out_arena, const RaFuncScan* s, const EirJitFuncLiveness* lv,
                                        EirJitFuncRegalloc* fra) {
    fra->call_live_nint = (uint8_t)s->abi.nint_reg;
    fra->call_live_nvec = (uint8_t)s->abi.nvec_reg;
    if (s->lv_call_count == 0) {
        fra->call_live_ready = 1;
        fra->call_live_count = 0;
        return 0;
    }
    if (any_ge64_in_hw(fra->int_loc, fra->int_slot_count, s->abi.nint_reg)
        || any_ge64_in_hw(fra->vec_loc, fra->vec_slot_count, s->abi.nvec_reg)) {
        return 0; // rare >64-slot promotion: caller falls back to full liveness
    }
    EirJitCallLive* dst = (EirJitCallLive*)ember_arena_alloc_array(out_arena, lv->count, sizeof(EirJitCallLive));
    if (!dst) {
        return -1;
    }
    for (size_t k = 0; k < lv->count; k++) {
        dst[k].int_mask = remap_live_mask(lv->calls[k].int_mask, fra->int_loc, fra->int_slot_count, s->abi.nint_reg);
        dst[k].vec_mask = remap_live_mask(lv->calls[k].vec_mask, fra->vec_loc, fra->vec_slot_count, s->abi.nvec_reg);
    }
    fra->call_live = dst;
    fra->call_live_count = (uint32_t)lv->count;
    fra->call_live_ready = 1;
    return 0;
}

static int run_func_pipeline(const RaSolveCtx* rctx, uint32_t fi, RaFuncScan* s, RaFuncCosts* fc,
                             EirJitFuncRegalloc* fra) {
    EmberArena* work = rctx->arenas->work;
    EirJitFuncLiveness lv = { 0 };
    int rc = eir_jit_compute_loop_weights_arena(s->bbs, s->fe.bb_count, s->edges, s->edge_len, fra->bb_weights, work);
    if (rc == 0) {
        fra->narrow32_int_mask = s->narrow32_mask;
        rc = solve_narrow32(work, s, fra->bb_narrow32_in);
    }
    if (rc == 0 && s->lv_call_count > 0) {
        rc = eir_ra_solve_scan_call_liveness(s, work, &lv);
    }
    if (rc == 0) {
        rc = solve_func_regalloc(rctx, s, &lv, fc, fra);
    }
    if (rc == 0) {
        record_ipra_local_summary(s, fra);
        rc = materialize_post_ra_liveness(rctx->arenas->out, s, &lv, fra);
    }
    if (rc == 0) {
        summarize_func_clobber(s, fra, rctx->clobs, &rctx->clobs[fi]);
    }
    return rc;
}

static int allocate_scanned_function(const RaSolveCtx* rctx, uint32_t fi, RaFuncScan* s, EirJitFuncRegalloc* fra) {
    if (s->fe.bb_count == 0) {
        fra->call_live_ready = 1;
        fra->call_live_nint = (uint8_t)rctx->abi->nint_reg;
        fra->call_live_nvec = (uint8_t)rctx->abi->nvec_reg;
        record_ipra_local_summary(s, fra);
        rctx->clobs[fi].computed = 1;
        return 0;
    }
    RaFuncCosts fc = { 0 };
    int rc = alloc_func_outputs(rctx, s, fra, &fc);
    if (rc == 0) {
        fra->int_slot_count = s->fe.int_slots;
        fra->vec_slot_count = s->fe.vec_slots;
        fra->bb_count = s->fe.bb_count;
        rc = run_func_pipeline(rctx, fi, s, &fc, fra);
    }
    return rc;
}

// ---- Public entry points -------------------------------------------------

int eir_jit_resolve_call_liveness(const EirModule* m, uint32_t fi, const EirJitFuncRegalloc* ra, unsigned nint_reg,
                                   unsigned nvec_reg, EirJitFuncLiveness* out) {
    if (!ra || !ra->call_live_ready) {
        return eir_jit_compute_call_liveness(m, fi, ra, nint_reg, nvec_reg, out);
    }
    if (ra->call_live_count == 0) {
        out->count = 0;
        return 0;
    }
    if (ra->call_live_nint != nint_reg || ra->call_live_nvec != nvec_reg) {
        return eir_jit_compute_call_liveness(m, fi, ra, nint_reg, nvec_reg, out);
    }
    if (ra->call_live_count > out->cap) {
        EirJitCallLive* g = (EirJitCallLive*)realloc(out->calls, ra->call_live_count * sizeof(EirJitCallLive));
        if (!g) {
            return -1;
        }
        out->calls = g;
        out->cap = ra->call_live_count;
    }
    memcpy(out->calls, ra->call_live, ra->call_live_count * sizeof(EirJitCallLive));
    out->count = ra->call_live_count;
    return 0;
}

void eir_jit_regalloc_free(EirJitModuleRegalloc* ra) {
    if (!ra) {
        return;
    }
    ember_arena_destroy(&ra->arena);
    memset(ra, 0, sizeof(*ra));
}

static int ra_args_valid(const EirModule* m, const EirJitRegallocAbi* abi, const EirJitModuleRegalloc* out) {
    if (!m || !abi || !out) {
        return 0;
    }
    return abi->nint_reg > 0 && abi->nint_reg <= 64u && abi->nvec_reg > 0 && abi->nvec_reg <= 64u;
}

static int scan_all_module_funcs(const EirModule* m, const EirJitRegallocAbi* abi, EmberArena* scan_arena,
                                 RaFuncScan* scans) {
    for (uint32_t fi = 0; fi < m->func_count; fi++) {
        if (eir_ra_scan_function_init(m, fi, abi, scan_arena, &scans[fi]) < 0) {
            return -1;
        }
        if (scans[fi].fe.bb_count > 0 && eir_ra_scan_function_body(&scans[fi]) < 0) {
            return -1;
        }
    }
    return 0;
}

int eir_jit_compute_regalloc(const EirModule* m, const EirJitRegallocAbi* abi, EirJitModuleRegalloc* out) {
    if (!ra_args_valid(m, abi, out)) {
        return -1;
    }
    memset(out, 0, sizeof(*out));
    if (m->func_count == 0) {
        return 0;
    }
    ember_arena_init(&out->arena, 0);
    EmberArena scan_arena, work_arena;
    ember_arena_init(&scan_arena, 0);
    ember_arena_init(&work_arena, 0);

    out->funcs = (EirJitFuncRegalloc*)ember_arena_calloc(&out->arena, m->func_count, sizeof(EirJitFuncRegalloc));
    out->call_order = (uint32_t*)ember_arena_alloc_array(&out->arena, m->func_count, sizeof(uint32_t));
    out->func_count = m->func_count;
    out->nint_reg = abi->nint_reg;
    out->nvec_reg = abi->nvec_reg;
    out->inline_math_caps = abi->inline_math_caps;
    RaClobber* clobs = (RaClobber*)ember_arena_calloc(&scan_arena, m->func_count, sizeof(RaClobber));
    RaFuncScan* scans = (RaFuncScan*)ember_arena_calloc(&scan_arena, m->func_count, sizeof(RaFuncScan));
    int rc = (!out->funcs || !out->call_order || !clobs || !scans)
                 ? -1
                 : scan_all_module_funcs(m, abi, &scan_arena, scans);
    RaArenas arenas = { &work_arena, &out->arena };
    RaSolveCtx rctx = { &arenas, abi, clobs };
    if (rc == 0) {
        rc = eir_ra_build_cg_from_scans(m, scans, &arenas, out);
    }
    for (uint32_t idx = 0; idx < m->func_count && rc == 0; idx++) {
        uint32_t fi = out->call_order[idx];
        ember_arena_clear(&work_arena);
        rc = allocate_scanned_function(&rctx, fi, &scans[fi], &out->funcs[fi]);
    }
    ember_arena_destroy(&work_arena);
    ember_arena_destroy(&scan_arena);
    if (rc < 0) {
        eir_jit_regalloc_free(out);
    }
    return rc;
}
