// ember_eir_jit_cfg.c — ISA-independent CFG dominator and natural loop depth
// analysis for the EIR JIT backends.
//
// Computes iterative RPO, Lengauer-Tarjan immediate dominators, and natural
// loop nesting weights (1 << min(depth * 3, 12)) shared by regalloc and LICM.

#include "ember_eir_jit_rt.h"

#include <stdlib.h>
#include <string.h>

typedef struct {
    uint32_t bb_count;
    uint32_t n_reach;
    uint32_t* rpo_order;
    uint32_t* dfs_num;
    uint32_t* dfs_vertex;
    uint32_t* dfs_parent;
    uint32_t* idom;
    uint32_t* dom_in;
    uint32_t* dom_out;
    uint32_t* pred_start;
    uint32_t* pred_count;
    uint32_t* preds;
    uint32_t* depth;
} LoopCfg;

static int loop_cfg_alloc_dom(LoopCfg* g, uint32_t n, EmberArena* a) {
    g->rpo_order = (uint32_t*)ember_arena_alloc_array(a, n, sizeof(uint32_t));
    g->dfs_num = (uint32_t*)ember_arena_alloc_array(a, n, sizeof(uint32_t));
    g->dfs_vertex = (uint32_t*)ember_arena_alloc_array(a, n, sizeof(uint32_t));
    g->dfs_parent = (uint32_t*)ember_arena_alloc_array(a, n, sizeof(uint32_t));
    g->idom = (uint32_t*)ember_arena_alloc_array(a, n, sizeof(uint32_t));
    g->dom_in = (uint32_t*)ember_arena_calloc(a, n, sizeof(uint32_t));
    g->dom_out = (uint32_t*)ember_arena_calloc(a, n, sizeof(uint32_t));
    return (g->rpo_order && g->dfs_num && g->dfs_vertex && g->dfs_parent && g->idom && g->dom_in && g->dom_out) ? 0
                                                                                                                 : -1;
}

static int loop_cfg_alloc_preds(LoopCfg* g, uint32_t n, size_t edge_len, EmberArena* a) {
    g->pred_start = (uint32_t*)ember_arena_alloc_array(a, n, sizeof(uint32_t));
    g->pred_count = (uint32_t*)ember_arena_calloc(a, n, sizeof(uint32_t));
    g->preds = (uint32_t*)ember_arena_alloc_array(a, edge_len ? edge_len : 1u, sizeof(uint32_t));
    g->depth = (uint32_t*)ember_arena_calloc(a, n, sizeof(uint32_t));
    return (g->pred_start && g->pred_count && g->preds && g->depth) ? 0 : -1;
}

static int loop_cfg_alloc(LoopCfg* g, uint32_t n, size_t edge_len, EmberArena* a) {
    g->bb_count = n;
    if (loop_cfg_alloc_preds(g, n, edge_len, a) < 0) {
        return -1;
    }
    return loop_cfg_alloc_dom(g, n, a);
}

static void reverse_u32(uint32_t* arr, uint32_t n) {
    for (uint32_t i = 0; i < n / 2u; i++) {
        uint32_t tmp = arr[i];
        arr[i] = arr[n - 1u - i];
        arr[n - 1u - i] = tmp;
    }
}

typedef struct {
    const EirJitCfgBlock* nodes;
    uint32_t node_count;
    const uint32_t* edges;
    uint32_t* stk_node;
    uint32_t* stk_ei;
    uint8_t* seen;
    uint32_t* out_order;
    uint32_t post_n;
} PostorderDfs;

static void dfs_postorder_from(PostorderDfs* d, uint32_t root) {
    uint32_t sp = 1;
    d->stk_node[0] = root;
    d->stk_ei[0] = 0;
    d->seen[root] = 1;
    while (sp > 0) {
        uint32_t u = d->stk_node[sp - 1u];
        uint32_t ei = d->stk_ei[sp - 1u];
        if (ei < d->nodes[u].edge_count) {
            d->stk_ei[sp - 1u] = ei + 1u;
            uint32_t v = d->edges[d->nodes[u].edge_start + ei];
            if (v < d->node_count && !d->seen[v]) {
                d->seen[v] = 1;
                d->stk_node[sp] = v;
                d->stk_ei[sp] = 0;
                sp++;
            }
        } else {
            sp--;
            d->out_order[d->post_n++] = u;
        }
    }
}

static void collect_all_postorder(PostorderDfs* d, uint32_t entry_node) {
    if (entry_node < d->node_count) {
        dfs_postorder_from(d, entry_node);
    }
    for (uint32_t u = 0; u < d->node_count; u++) {
        if (!d->seen[u]) {
            dfs_postorder_from(d, u);
        }
    }
}

static int postorder_args_ok(const EirJitCfgBlock* nodes, const uint32_t* out_order, const EmberArena* scratch,
                             uint32_t node_count) {
    if (!nodes || !out_order) {
        return 0;
    }
    return scratch != NULL && node_count != 0u;
}

int eir_jit_compute_postorder_arena(const EirJitCfgBlock* nodes, uint32_t node_count, const uint32_t* edges,
                                     uint32_t entry_node, uint32_t* out_order, EmberArena* scratch) {
    if (!postorder_args_ok(nodes, out_order, scratch, node_count)) {
        return -1;
    }
    EmberArenaMark mark = ember_arena_mark(scratch);
    PostorderDfs d = {
        nodes,
        node_count,
        edges,
        (uint32_t*)ember_arena_alloc_array(scratch, node_count, sizeof(uint32_t)),
        (uint32_t*)ember_arena_alloc_array(scratch, node_count, sizeof(uint32_t)),
        (uint8_t*)ember_arena_calloc(scratch, node_count, 1),
        out_order,
        0,
    };
    int rc = (!d.stk_node || !d.stk_ei || !d.seen) ? -1 : 0;
    if (rc == 0) {
        collect_all_postorder(&d, entry_node);
    }
    ember_arena_reset(scratch, mark);
    return rc;
}

int eir_jit_compute_postorder(const EirJitCfgBlock* nodes, uint32_t node_count, const uint32_t* edges,
                               uint32_t entry_node, uint32_t* out_order) {
    EmberArena scratch;
    ember_arena_init(&scratch, 0);
    int rc = eir_jit_compute_postorder_arena(nodes, node_count, edges, entry_node, out_order, &scratch);
    ember_arena_destroy(&scratch);
    return rc;
}

static void dfs_rpo_and_tree(const EirJitCfgBlock* blocks, const uint32_t* edges, LoopCfg* g, uint32_t* stk_bb,
                             uint32_t* stk_ei, uint8_t* seen) {
    uint32_t sp = 1;
    uint32_t pre_n = 1;
    uint32_t post_n = 0;
    stk_bb[0] = 0;
    stk_ei[0] = 0;
    seen[0] = 1;
    g->dfs_num[0] = 0;
    g->dfs_vertex[0] = 0;
    g->dfs_parent[0] = UINT32_MAX;
    while (sp > 0) {
        uint32_t u = stk_bb[sp - 1u];
        uint32_t ei = stk_ei[sp - 1u];
        if (ei < blocks[u].edge_count) {
            stk_ei[sp - 1u] = ei + 1u;
            uint32_t v = edges[blocks[u].edge_start + ei];
            if (v < g->bb_count && !seen[v]) {
                seen[v] = 1;
                g->dfs_parent[v] = u;
                g->dfs_num[v] = pre_n;
                g->dfs_vertex[pre_n++] = v;
                stk_bb[sp] = v;
                stk_ei[sp] = 0;
                sp++;
            }
        } else {
            sp--;
            g->rpo_order[post_n++] = u;
        }
    }
    reverse_u32(g->rpo_order, post_n);
    g->n_reach = post_n;
}

static int compute_rpo(const EirJitCfgBlock* blocks, const uint32_t* edges, LoopCfg* g, uint32_t* stk_bb,
                       uint32_t* stk_ei, EmberArena* scratch) {
    EmberArenaMark mark = ember_arena_mark(scratch);
    uint8_t* seen = (uint8_t*)ember_arena_calloc(scratch, g->bb_count, 1);
    int rc = seen ? 0 : -1;
    if (rc == 0) {
        dfs_rpo_and_tree(blocks, edges, g, stk_bb, stk_ei, seen);
    }
    ember_arena_reset(scratch, mark);
    return rc;
}

static void count_bb_preds(const EirJitCfgBlock* blocks, const uint32_t* edges, LoopCfg* g) {
    for (uint32_t i = 0; i < g->n_reach; i++) {
        uint32_t u = g->rpo_order[i];
        for (uint32_t e = 0; e < blocks[u].edge_count; e++) {
            g->pred_count[edges[blocks[u].edge_start + e]]++;
        }
    }
}

static void fill_bb_preds(const EirJitCfgBlock* blocks, const uint32_t* edges, LoopCfg* g) {
    for (uint32_t i = 0; i < g->n_reach; i++) {
        uint32_t u = g->rpo_order[i];
        for (uint32_t e = 0; e < blocks[u].edge_count; e++) {
            uint32_t v = edges[blocks[u].edge_start + e];
            g->preds[g->pred_start[v] + g->pred_count[v]++] = u;
        }
    }
}

static void build_preds(const EirJitCfgBlock* blocks, const uint32_t* edges, LoopCfg* g) {
    count_bb_preds(blocks, edges, g);
    uint32_t off = 0;
    for (uint32_t b = 0; b < g->bb_count; b++) {
        g->pred_start[b] = off;
        off += g->pred_count[b];
        g->pred_count[b] = 0;
    }
    fill_bb_preds(blocks, edges, g);
}

typedef struct {
    uint32_t* semi;
    uint32_t* ancestor;
    uint32_t* best;
    uint32_t* bucket_head;
    uint32_t* bucket_next;
    uint32_t* stk;
} LtState;

static uint32_t lt_eval(LtState* lt, uint32_t v) {
    if (lt->ancestor[v] == UINT32_MAX) {
        return v;
    }
    uint32_t sp = 0;
    uint32_t cur = v;
    while (lt->ancestor[lt->ancestor[cur]] != UINT32_MAX) {
        lt->stk[sp++] = cur;
        cur = lt->ancestor[cur];
    }
    while (sp > 0) {
        uint32_t x = lt->stk[--sp];
        uint32_t a = lt->ancestor[x];
        if (lt->semi[lt->best[a]] < lt->semi[lt->best[x]]) {
            lt->best[x] = lt->best[a];
        }
        lt->ancestor[x] = lt->ancestor[a];
    }
    return lt->best[v];
}

static void lt_update_semi(const LoopCfg* g, LtState* lt, uint32_t w) {
    for (uint32_t p = 0; p < g->pred_count[w]; p++) {
        uint32_t u = lt_eval(lt, g->preds[g->pred_start[w] + p]);
        if (lt->semi[u] < lt->semi[w]) {
            lt->semi[w] = lt->semi[u];
        }
    }
}

static void lt_flush_bucket(LoopCfg* g, LtState* lt, uint32_t par) {
    for (uint32_t v = lt->bucket_head[par]; v != UINT32_MAX; v = lt->bucket_next[v]) {
        uint32_t u = lt_eval(lt, v);
        g->idom[v] = (lt->semi[u] < lt->semi[v]) ? u : par;
    }
    lt->bucket_head[par] = UINT32_MAX;
}

static void lt_run_passes(LoopCfg* g, LtState* lt) {
    for (uint32_t i = g->n_reach; i > 1u; i--) {
        uint32_t w = g->dfs_vertex[i - 1u];
        lt_update_semi(g, lt, w);
        uint32_t s = g->dfs_vertex[lt->semi[w]];
        lt->bucket_next[w] = lt->bucket_head[s];
        lt->bucket_head[s] = w;
        uint32_t par = g->dfs_parent[w];
        lt->ancestor[w] = par;
        lt_flush_bucket(g, lt, par);
    }
    for (uint32_t i = 1u; i < g->n_reach; i++) {
        uint32_t w = g->dfs_vertex[i];
        if (g->idom[w] != g->dfs_vertex[lt->semi[w]]) {
            g->idom[w] = g->idom[g->idom[w]];
        }
    }
}

static void lt_init_arrays(LoopCfg* g, LtState* lt, uint32_t n) {
    for (uint32_t b = 0; b < n; b++) {
        g->idom[b] = UINT32_MAX;
        lt->semi[b] = g->dfs_num[b];
        lt->ancestor[b] = UINT32_MAX;
        lt->best[b] = b;
        lt->bucket_head[b] = UINT32_MAX;
    }
    g->idom[0] = 0;
}

static int lt_alloc_state(LtState* lt, uint32_t n, uint32_t* stk, EmberArena* a) {
    lt->semi = (uint32_t*)ember_arena_alloc_array(a, n, sizeof(uint32_t));
    lt->ancestor = (uint32_t*)ember_arena_alloc_array(a, n, sizeof(uint32_t));
    lt->best = (uint32_t*)ember_arena_alloc_array(a, n, sizeof(uint32_t));
    lt->bucket_head = (uint32_t*)ember_arena_alloc_array(a, n, sizeof(uint32_t));
    lt->bucket_next = (uint32_t*)ember_arena_alloc_array(a, n, sizeof(uint32_t));
    lt->stk = stk;
    return (lt->semi && lt->ancestor && lt->best && lt->bucket_head && lt->bucket_next) ? 0 : -1;
}

static int compute_idom(LoopCfg* g, uint32_t* stk, EmberArena* scratch) {
    EmberArenaMark mark = ember_arena_mark(scratch);
    LtState lt = { 0 };
    int rc = lt_alloc_state(&lt, g->bb_count, stk, scratch);
    if (rc == 0) {
        lt_init_arrays(g, &lt, g->bb_count);
        lt_run_passes(g, &lt);
    }
    ember_arena_reset(scratch, mark);
    return rc;
}

static void build_dom_tree_children(const LoopCfg* g, uint32_t* dom_head, uint32_t* dom_next) {
    for (uint32_t b = 0; b < g->bb_count; b++) {
        dom_head[b] = UINT32_MAX;
    }
    for (uint32_t i = 1; i < g->n_reach; i++) {
        uint32_t b = g->rpo_order[i];
        uint32_t p = g->idom[b];
        dom_next[b] = dom_head[p];
        dom_head[p] = b;
    }
}

static int compute_dom_dfs(LoopCfg* g, uint32_t* stk_node, uint32_t* stk_child, EmberArena* scratch) {
    EmberArenaMark mark = ember_arena_mark(scratch);
    uint32_t n = g->bb_count;
    uint32_t* dom_head = (uint32_t*)ember_arena_alloc_array(scratch, n, sizeof(uint32_t));
    uint32_t* dom_next = (uint32_t*)ember_arena_alloc_array(scratch, n, sizeof(uint32_t));
    if (!dom_head || !dom_next) {
        ember_arena_reset(scratch, mark);
        return -1;
    }
    build_dom_tree_children(g, dom_head, dom_next);
    uint32_t timer = 0;
    uint32_t sp = 1;
    stk_node[0] = 0;
    stk_child[0] = dom_head[0];
    g->dom_in[0] = ++timer;
    while (sp > 0) {
        uint32_t u = stk_node[sp - 1u];
        uint32_t ch = stk_child[sp - 1u];
        if (ch != UINT32_MAX) {
            stk_child[sp - 1u] = dom_next[ch];
            g->dom_in[ch] = ++timer;
            stk_node[sp] = ch;
            stk_child[sp] = dom_head[ch];
            sp++;
        } else {
            g->dom_out[u] = timer;
            sp--;
        }
    }
    ember_arena_reset(scratch, mark);
    return 0;
}

static int dominates(const LoopCfg* g, uint32_t h, uint32_t u) {
    return g->dom_in[h] != 0 && g->dom_in[h] <= g->dom_in[u] && g->dom_out[u] <= g->dom_out[h];
}

typedef struct {
    uint32_t* start;
    uint32_t* count;
    uint32_t* tails;
    uint32_t total;
} BackEdgeTable;

static void count_backedges(const EirJitCfgBlock* blocks, const uint32_t* edges, const LoopCfg* g,
                            BackEdgeTable* bt) {
    for (uint32_t i = 0; i < g->n_reach; i++) {
        uint32_t u = g->rpo_order[i];
        for (uint32_t e = 0; e < blocks[u].edge_count; e++) {
            uint32_t h = edges[blocks[u].edge_start + e];
            if (dominates(g, h, u)) {
                bt->count[h]++;
                bt->total++;
            }
        }
    }
}

static void fill_backedges(const EirJitCfgBlock* blocks, const uint32_t* edges, const LoopCfg* g, BackEdgeTable* bt) {
    uint32_t off = 0;
    for (uint32_t b = 0; b < g->bb_count; b++) {
        bt->start[b] = off;
        off += bt->count[b];
        bt->count[b] = 0;
    }
    for (uint32_t i = 0; i < g->n_reach; i++) {
        uint32_t u = g->rpo_order[i];
        for (uint32_t e = 0; e < blocks[u].edge_count; e++) {
            uint32_t h = edges[blocks[u].edge_start + e];
            if (dominates(g, h, u)) {
                bt->tails[bt->start[h] + bt->count[h]++] = u;
            }
        }
    }
}

static uint32_t uf_find(uint32_t* uf, uint32_t x) {
    while (uf[x] != x) {
        uf[x] = uf[uf[x]];
        x = uf[x];
    }
    return x;
}

typedef struct {
    const LoopCfg* g;
    uint32_t* uf;
    uint32_t* loop_parent;
    uint32_t* stamp;
    uint32_t* work;
} LoopCollapseCtx;

static void push_unstamped_preds(LoopCollapseCtx* c, uint32_t v, uint32_t header, uint32_t gen, uint32_t* wp) {
    const LoopCfg* g = c->g;
    for (uint32_t p = 0; p < g->pred_count[v]; p++) {
        uint32_t rep = uf_find(c->uf, g->preds[g->pred_start[v] + p]);
        if (rep != header && c->stamp[rep] != gen) {
            c->stamp[rep] = gen;
            c->work[(*wp)++] = rep;
        }
    }
}

static uint32_t seed_header_tails(LoopCollapseCtx* c, uint32_t header, const BackEdgeTable* bt, uint32_t gen) {
    uint32_t wp = 0;
    const uint32_t* tails = bt->tails + bt->start[header];
    uint32_t tail_count = bt->count[header];
    for (uint32_t t = 0; t < tail_count; t++) {
        uint32_t rep = uf_find(c->uf, tails[t]);
        if (rep != header && c->stamp[rep] != gen) {
            c->stamp[rep] = gen;
            c->work[wp++] = rep;
        }
    }
    return wp;
}

static void collapse_header_loop(LoopCollapseCtx* c, uint32_t header, const BackEdgeTable* bt, uint32_t gen) {
    c->stamp[header] = gen;
    uint32_t wp = seed_header_tails(c, header, bt, gen);
    for (uint32_t rd = 0; rd < wp; rd++) {
        push_unstamped_preds(c, c->work[rd], header, gen, &wp);
    }
    for (uint32_t k = 0; k < wp; k++) {
        uint32_t v = c->work[k];
        c->loop_parent[v] = header;
        c->uf[v] = header;
    }
}

static void assign_loop_depths(LoopCfg* g, const uint32_t* be_count, const uint32_t* loop_parent) {
    for (uint32_t i = 0; i < g->n_reach; i++) {
        uint32_t b = g->rpo_order[i];
        uint32_t p = loop_parent[b];
        uint32_t base = (p == UINT32_MAX) ? 0u : g->depth[p];
        g->depth[b] = base + (be_count[b] > 0 ? 1u : 0u);
    }
}

static void collapse_all_loops(LoopCollapseCtx* c, const BackEdgeTable* bt) {
    for (uint32_t b = 0; b < c->g->bb_count; b++) {
        c->uf[b] = b;
        c->loop_parent[b] = UINT32_MAX;
    }
    uint32_t gen = 0;
    for (uint32_t ri = c->g->n_reach; ri > 0; ri--) {
        uint32_t h = c->g->rpo_order[ri - 1u];
        if (bt->count[h] > 0) {
            collapse_header_loop(c, h, bt, ++gen);
        }
    }
}

static int loop_collapse_alloc(BackEdgeTable* bt, LoopCollapseCtx* cc, uint32_t n, EmberArena* a) {
    bt->tails = (uint32_t*)ember_arena_alloc_array(a, bt->total, sizeof(uint32_t));
    cc->stamp = (uint32_t*)ember_arena_calloc(a, n, sizeof(uint32_t));
    cc->uf = (uint32_t*)ember_arena_alloc_array(a, n, sizeof(uint32_t));
    cc->loop_parent = (uint32_t*)ember_arena_alloc_array(a, n, sizeof(uint32_t));
    return (bt->tails && cc->stamp && cc->uf && cc->loop_parent) ? 0 : -1;
}

static int mark_all_natural_loops(const EirJitCfgBlock* blocks, const uint32_t* edges, LoopCfg* g, uint32_t* work,
                                  uint32_t* start_buf, EmberArena* scratch) {
    EmberArenaMark mark = ember_arena_mark(scratch);
    BackEdgeTable bt = { start_buf, (uint32_t*)ember_arena_calloc(scratch, g->bb_count, sizeof(uint32_t)), NULL, 0 };
    if (!bt.count) {
        ember_arena_reset(scratch, mark);
        return -1;
    }
    count_backedges(blocks, edges, g, &bt);
    LoopCollapseCtx cc = { g, NULL, NULL, NULL, work };
    int rc = (bt.total > 0) ? loop_collapse_alloc(&bt, &cc, g->bb_count, scratch) : 0;
    if (rc == 0 && bt.total > 0) {
        fill_backedges(blocks, edges, g, &bt);
        collapse_all_loops(&cc, &bt);
        assign_loop_depths(g, bt.count, cc.loop_parent);
    }
    ember_arena_reset(scratch, mark);
    return rc;
}

static void write_loop_weights(const LoopCfg* g, uint32_t* out_weights) {
    for (uint32_t b = 0; b < g->bb_count; b++) {
        uint32_t sh = g->depth[b] > 4u ? 12u : g->depth[b] * 3u;
        out_weights[b] = 1u << sh;
    }
}

static int loop_weights_args_ok(const EirJitCfgBlock* blocks, const uint32_t* out_weights, const EmberArena* scratch,
                                uint32_t bb_count) {
    if (!blocks || !out_weights) {
        return 0;
    }
    return scratch != NULL && bb_count != 0u;
}

static int run_loop_weight_passes(const EirJitCfgBlock* blocks, const uint32_t* edges, LoopCfg* g, uint32_t* work,
                                  uint32_t* stk, EmberArena* scratch) {
    if (compute_rpo(blocks, edges, g, work, stk, scratch) < 0) {
        return -1;
    }
    build_preds(blocks, edges, g);
    if (compute_idom(g, stk, scratch) < 0) {
        return -1;
    }
    if (compute_dom_dfs(g, work, stk, scratch) < 0) {
        return -1;
    }
    return mark_all_natural_loops(blocks, edges, g, work, stk, scratch);
}

int eir_jit_compute_loop_weights_arena(const EirJitCfgBlock* blocks, uint32_t bb_count, const uint32_t* edges,
                                        size_t edge_len, uint32_t* out_weights, EmberArena* scratch) {
    if (!loop_weights_args_ok(blocks, out_weights, scratch, bb_count)) {
        return -1;
    }
    EmberArenaMark mark = ember_arena_mark(scratch);
    LoopCfg g = { 0 };
    uint32_t* work = (uint32_t*)ember_arena_alloc_array(scratch, bb_count, sizeof(uint32_t));
    uint32_t* stk = (uint32_t*)ember_arena_alloc_array(scratch, bb_count, sizeof(uint32_t));
    int alloc_ok = (work != NULL) && (stk != NULL) && (loop_cfg_alloc(&g, bb_count, edge_len, scratch) == 0);
    int rc = alloc_ok ? run_loop_weight_passes(blocks, edges, &g, work, stk, scratch) : -1;
    if (rc == 0) {
        write_loop_weights(&g, out_weights);
    }
    ember_arena_reset(scratch, mark);
    return rc;
}

int eir_jit_compute_loop_weights(const EirJitCfgBlock* blocks, uint32_t bb_count, const uint32_t* edges,
                                  size_t edge_len, uint32_t* out_weights) {
    EmberArena scratch;
    ember_arena_init(&scratch, 0);
    int rc = eir_jit_compute_loop_weights_arena(blocks, bb_count, edges, edge_len, out_weights, &scratch);
    ember_arena_destroy(&scratch);
    return rc;
}
