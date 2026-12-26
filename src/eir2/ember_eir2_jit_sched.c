// ember_eir2_jit_sched.c — ISA-independent PCOPY topological/cycle scheduler
// and SWITCH jump-table / binary-search planners shared by the x86-64 and
// AArch64 EIR v2 JIT backends.

#include "ember_eir2_jit_rt.h"

#include <stdlib.h>
#include <string.h>

/* ---- PCOPY topological & cycle-peeling scheduler ------------------------- */

typedef struct {
    unsigned max_int;
    unsigned max_vec;
    unsigned rtop;
    uint8_t* done;
    uint32_t* ready;
    uint16_t* use_cnt;
    int32_t* owner;
    uint8_t done_stk[64];
    uint32_t ready_stk[64];
    uint16_t use_stk[128];
    int32_t owner_stk[128];
} PcopySched;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void pcopy_sched_free(PcopySched* ps) {
    if (ps->done != ps->done_stk) {
        free(ps->done);
    }
    if (ps->ready != ps->ready_stk) {
        free(ps->ready);
    }
    if (ps->use_cnt != ps->use_stk) {
        free(ps->use_cnt);
    }
    if (ps->owner != ps->owner_stk) {
        free(ps->owner);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static unsigned pcopy_slot_key(const PcopySched* ps, int is_vec, unsigned slot) {
    return is_vec ? (ps->max_int + slot) : slot;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void pcopy_compute_bounds(const Eir2JitPcopyOp* mv, unsigned n, unsigned min_int, unsigned min_vec,
                                 PcopySched* ps) {
    ps->max_int = min_int;
    ps->max_vec = min_vec;
    for (unsigned k = 0; k < n; k++) {
        unsigned* bound = mv[k].is_vec ? &ps->max_vec : &ps->max_int;
        if (mv[k].dst >= *bound) {
            *bound = mv[k].dst + 1u;
        }
        if (!mv[k].src_is_imm && mv[k].src >= *bound) {
            *bound = mv[k].src + 1u;
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void* pcopy_alloc_or_stack(void* stk, unsigned count, unsigned stk_cap, size_t elem_size) {
    if (count <= stk_cap) {
        return stk;
    }
    return malloc((size_t)count * elem_size);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int pcopy_alloc_buffers(unsigned n, unsigned total, PcopySched* ps) {
    ps->done = (uint8_t*)pcopy_alloc_or_stack(ps->done_stk, n, 64u, sizeof(uint8_t));
    ps->ready = (uint32_t*)pcopy_alloc_or_stack(ps->ready_stk, n, 64u, sizeof(uint32_t));
    ps->use_cnt = (uint16_t*)pcopy_alloc_or_stack(ps->use_stk, total, 128u, sizeof(uint16_t));
    ps->owner = (int32_t*)pcopy_alloc_or_stack(ps->owner_stk, total, 128u, sizeof(int32_t));
    if (!ps->done || !ps->ready) {
        pcopy_sched_free(ps);
        return -1;
    }
    if (!ps->use_cnt || !ps->owner) {
        pcopy_sched_free(ps);
        return -1;
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void pcopy_reset_slots(unsigned n, unsigned total, PcopySched* ps) {
    memset(ps->done, 0, n);
    memset(ps->use_cnt, 0, (size_t)total * sizeof(uint16_t));
    for (unsigned i = 0; i < total; i++) {
        ps->owner[i] = -1;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void pcopy_collect_ready(const Eir2JitPcopyOp* mv, unsigned n, PcopySched* ps) {
    ps->rtop = 0;
    for (unsigned k = 0; k < n; k++) {
        if (ps->use_cnt[pcopy_slot_key(ps, mv[k].is_vec, mv[k].dst)] == 0) {
            ps->ready[ps->rtop++] = k;
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void pcopy_populate_graph(const Eir2JitPcopyOp* mv, unsigned n, unsigned total, PcopySched* ps) {
    pcopy_reset_slots(n, total, ps);
    for (unsigned k = 0; k < n; k++) {
        ps->owner[pcopy_slot_key(ps, mv[k].is_vec, mv[k].dst)] = (int32_t)k;
        if (!mv[k].src_is_imm && mv[k].src != mv[k].dst) {
            ps->use_cnt[pcopy_slot_key(ps, mv[k].is_vec, mv[k].src)]++;
        }
    }
    pcopy_collect_ready(mv, n, ps);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void pcopy_release_src_dep(const Eir2JitPcopyOp* op, PcopySched* ps) {
    if (op->src_is_imm || op->src == op->dst) {
        return;
    }
    unsigned sk = pcopy_slot_key(ps, op->is_vec, op->src);
    if (ps->use_cnt[sk] == 0 || --ps->use_cnt[sk] != 0) {
        return;
    }
    int32_t ow = ps->owner[sk];
    if (ow >= 0 && !ps->done[(unsigned)ow]) {
        ps->ready[ps->rtop++] = (unsigned)ow;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void pcopy_drain_acyclic(const Eir2JitPcopyOp* mv, PcopySched* ps, const Eir2JitPcopyOps* ops, void* ctx) {
    while (ps->rtop > 0) {
        unsigned k = ps->ready[--ps->rtop];
        if (ps->done[k]) {
            continue;
        }
        ps->done[k] = 1;
        ops->emit_move(ctx, &mv[k], 0);
        pcopy_release_src_dep(&mv[k], ps);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void pcopy_peel_cycle(const Eir2JitPcopyOp* mv, PcopySched* ps, unsigned seed, const Eir2JitPcopyOps* ops,
                             void* ctx) {
    int is_vec = mv[seed].is_vec;
    unsigned start_dst = mv[seed].dst;
    ops->save_head(ctx, is_vec, start_dst);

    unsigned cur = seed;
    for (;;) {
        ps->done[cur] = 1;
        if (mv[cur].src == start_dst) {
            ops->store_head(ctx, &mv[cur]);
            return;
        }
        ops->emit_move(ctx, &mv[cur], 1);
        int32_t next = ps->owner[pcopy_slot_key(ps, is_vec, mv[cur].src)];
        if (next < 0 || ps->done[(unsigned)next]) {
            return;
        }
        cur = (unsigned)next;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir2_jit_schedule_pcopy(const Eir2JitPcopyOp* mv, unsigned n, unsigned min_int_slots, unsigned min_vec_slots,
                            const Eir2JitPcopyOps* ops, void* ctx) {
    if (n == 0) {
        return 0;
    }
    PcopySched ps;
    pcopy_compute_bounds(mv, n, min_int_slots, min_vec_slots, &ps);
    unsigned total = ps.max_int + ps.max_vec;
    if (pcopy_alloc_buffers(n, total, &ps) < 0) {
        return -1;
    }
    pcopy_populate_graph(mv, n, total, &ps);
    pcopy_drain_acyclic(mv, &ps, ops, ctx);
    for (unsigned seed = 0; seed < n; seed++) {
        if (!ps.done[seed]) {
            pcopy_peel_cycle(mv, &ps, seed, ops, ctx);
        }
    }
    pcopy_sched_free(&ps);
    return 0;
}

/* ---- Switch jump-table & binary-search planning -------------------------- */

typedef struct {
    uint64_t cval;
    uint32_t tgt;
    uint32_t orig_idx;
} SwitchSorted;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int cmp_switch_case(const void* a, const void* b) {
    const SwitchSorted* sa = (const SwitchSorted*)a;
    const SwitchSorted* sb = (const SwitchSorted*)b;
    if (sa->cval != sb->cval) {
        return (sa->cval < sb->cval) ? -1 : 1;
    }
    return (sa->orig_idx < sb->orig_idx) ? -1 : (sa->orig_idx > sb->orig_idx) ? 1 : 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir2_jit_switch_decode_cases(Eir2JitCur* ci, uint64_t ncases, uint64_t mask, Eir2JitSwitchCase* cases) {
    for (uint64_t k = 0; k < ncases && !ci->overrun; k++) {
        cases[k].cval = (uint64_t)eir2_jit_cur_sleb(ci) & mask;
        cases[k].tgt = (uint32_t)eir2_jit_cur_uleb(ci);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void switch_find_minmax(const Eir2JitSwitchCase* cases, uint64_t ncases, uint64_t* out_min, uint64_t* out_max) {
    uint64_t min_v = cases[0].cval;
    uint64_t max_v = cases[0].cval;
    for (uint64_t k = 1; k < ncases; k++) {
        if (cases[k].cval < min_v) {
            min_v = cases[k].cval;
        }
        if (cases[k].cval > max_v) {
            max_v = cases[k].cval;
        }
    }
    *out_min = min_v;
    *out_max = max_v;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir2_jit_switch_dense_span(const Eir2JitSwitchCase* cases, uint64_t ncases, uint64_t* out_min, uint32_t* out_span) {
    if (ncases < 4 || ncases > EIR2_JIT_JTAB_MAX_CASES) {
        return 0;
    }
    uint64_t min_v = 0;
    uint64_t max_v = 0;
    switch_find_minmax(cases, ncases, &min_v, &max_v);
    uint64_t diff = max_v - min_v;
    if (diff >= EIR2_JIT_JTAB_MAX_CASES || (diff + 1u) > ncases * 2u + 16u) {
        return 0;
    }
    *out_min = min_v;
    *out_span = (uint32_t)(diff + 1u);
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir2_jit_switch_fill_targets(uint32_t* targets, uint32_t span, uint32_t def, const Eir2JitSwitchCase* cases,
                                  uint64_t ncases, uint64_t min_v) {
    for (uint32_t i = 0; i < span; i++) {
        targets[i] = def;
    }
    /* Reverse fill so first matching case wins on duplicates (matches interp). */
    for (int64_t k = (int64_t)ncases - 1; k >= 0; k--) {
        targets[cases[k].cval - min_v] = cases[k].tgt;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint32_t switch_dedup_sorted(const SwitchSorted* scases, uint32_t ncases, Eir2JitSwitchCase* out) {
    uint32_t nuniq = 0;
    for (uint32_t k = 0; k < ncases; k++) {
        if (nuniq == 0 || scases[k].cval != out[nuniq - 1u].cval) {
            out[nuniq].cval = scases[k].cval;
            out[nuniq].tgt = scases[k].tgt;
            nuniq++;
        }
    }
    return nuniq;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

uint32_t eir2_jit_switch_sort_dedup(const Eir2JitSwitchCase* in, uint32_t ncases, Eir2JitSwitchCase* out) {
    SwitchSorted scases[EIR2_JIT_JTAB_MAX_CASES];
    for (uint32_t k = 0; k < ncases; k++) {
        scases[k].cval = in[k].cval;
        scases[k].tgt = in[k].tgt;
        scases[k].orig_idx = k;
    }
    qsort(scases, ncases, sizeof(scases[0]), cmp_switch_case);
    return switch_dedup_sorted(scases, ncases, out);
}
