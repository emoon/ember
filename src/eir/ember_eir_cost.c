// ember_eir_cost.c — Deterministic weighted EIR opcode cost table and
// per-basic-block accumulator built via the single authoritative validator
// decoder (EirDisasmSink).

#include "ember_eir_cost.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define EIR_COST_MAX_BLOCK_WEIGHT 0x3fffffffu

static const uint8_t k_math_weights[EIR_MATH_COUNT] = {
    [EIR_MATH_FLOOR] = 2u,     [EIR_MATH_CEIL] = 2u,  [EIR_MATH_TRUNC] = 2u,  [EIR_MATH_ROUND] = 2u,
    [EIR_MATH_NEARBYINT] = 2u, [EIR_MATH_RINT] = 2u,  [EIR_MATH_FABS] = 2u,   [EIR_MATH_SQRT] = 6u,
    [EIR_MATH_SIN] = 18u,      [EIR_MATH_COS] = 18u,  [EIR_MATH_EXP2] = 16u,  [EIR_MATH_LOG2] = 32u,
    [EIR_MATH_POW] = 48u,      [EIR_MATH_FMOD] = 12u, [EIR_MATH_ATAN2] = 32u,
};

static const uint16_t k_intrin_weights[EIR_INTRIN_COUNT] = {
    [EIR_INTRIN_HOST_COMMIT] = 4u,
    [EIR_INTRIN_GSM_DECODE] = 400u,
    [EIR_INTRIN_HOST_PARALLEL_FOR] = 16u,
    [EIR_INTRIN_PULSEJET_DECODE] = 800u,
};

static const uint8_t k_op_weights[EIR_OP_COUNT] = {
    [EIR_OP_FDIV] = 6u,          [EIR_OP_UDIV] = 6u,
    [EIR_OP_SDIV] = 6u,          [EIR_OP_UREM] = 6u,
    [EIR_OP_SREM] = 6u,          [EIR_OP_SQRT] = 6u,
    [EIR_OP_FMA] = 2u,           [EIR_OP_LOAD] = 2u,
    [EIR_OP_STORE] = 2u,         [EIR_OP_ALLOCA] = 4u,
    [EIR_OP_CALL_INTERNAL] = 4u, [EIR_OP_TAIL_CALL] = 4u,
    [EIR_OP_CALL_INDIRECT] = 4u, [EIR_OP_TAIL_CALL_INDIRECT] = 4u,
    [EIR_OP_SHUFFLE] = 2u,
};

static uint32_t cost_math_weight(uint8_t callee) {
    return (callee < EIR_MATH_COUNT) ? (uint32_t)k_math_weights[callee] : 16u;
}

static uint32_t cost_runtime_weight(uint64_t intrin_id) {
    return (intrin_id < EIR_INTRIN_COUNT) ? (uint32_t)k_intrin_weights[intrin_id] : 16u;
}

static uint32_t cost_memset_weight(uint64_t len) {
    uint64_t w = 2u + (len / 32u);
    return (w > 65536u) ? 65536u : (uint32_t)w;
}

static uint32_t cost_pcopy_weight(uint64_t count) {
    if (count <= 1u) {
        return 1u;
    }
    return (count > 4096u) ? 4096u : (uint32_t)count;
}

uint32_t eir_cost_instr_weight(const EirInstr* ins) {
    if (!ins) {
        return 0u;
    }
    if (ins->op == EIR_OP_CALL_MATH) {
        return cost_math_weight(ins->callee);
    }
    if (ins->op == EIR_OP_CALL_RUNTIME) {
        return cost_runtime_weight(ins->intrin_id);
    }
    if (ins->op == EIR_OP_MEMSET) {
        return cost_memset_weight(ins->memset_len);
    }
    if (ins->op == EIR_OP_PCOPY) {
        return cost_pcopy_weight(ins->pcopy_count);
    }
    uint8_t w = (ins->op < EIR_OP_COUNT) ? k_op_weights[ins->op] : 0u;
    return w ? (uint32_t)w : 1u;
}

typedef struct {
    EirCostTable* tbl;
    uint32_t cur_fi;
    uint32_t cur_bb;
    uint32_t seg_cap;
    int oom;
} CostBuildCtx;

static int cost_push_seg(CostBuildCtx* ctx) {
    EirCostTable* tbl = ctx->tbl;
    if (ctx->oom) {
        return -1;
    }
    if (tbl->total_segs >= ctx->seg_cap) {
        uint32_t new_cap = ctx->seg_cap ? ctx->seg_cap * 2u : 64u;
        if (new_cap <= ctx->seg_cap || new_cap > UINT32_MAX / sizeof(uint32_t)) {
            ctx->oom = 1;
            return -1;
        }
        uint32_t* next = (uint32_t*)realloc(tbl->seg_weights, (size_t)new_cap * sizeof(uint32_t));
        if (!next) {
            ctx->oom = 1;
            return -1;
        }
        tbl->seg_weights = next;
        ctx->seg_cap = new_cap;
    }
    tbl->seg_weights[tbl->total_segs++] = 0u;
    return 0;
}

static uint32_t sat_add_weight(uint32_t base, uint32_t add) {
    uint64_t sum = (uint64_t)base + add;
    return (sum > EIR_COST_MAX_BLOCK_WEIGHT) ? EIR_COST_MAX_BLOCK_WEIGHT : (uint32_t)sum;
}

static void cost_sink_func(void* ud, uint32_t fi, const EirFuncEntry* fe, const EirSigEntry* se, const uint8_t* types) {
    (void)fe;
    (void)se;
    (void)types;
    CostBuildCtx* ctx = (CostBuildCtx*)ud;
    ctx->cur_fi = fi;
    ctx->cur_bb = 0u;
}

static void cost_sink_block(void* ud, uint32_t bi) {
    CostBuildCtx* ctx = (CostBuildCtx*)ud;
    EirCostTable* tbl = ctx->tbl;
    ctx->cur_bb = bi;
    if (ctx->cur_fi >= tbl->func_count || bi >= tbl->func_block_cnt[ctx->cur_fi]) {
        return;
    }
    uint32_t idx = tbl->func_block_off[ctx->cur_fi] + bi;
    tbl->block_seg_off[idx] = tbl->total_segs;
    if (cost_push_seg(ctx) == 0) {
        tbl->block_seg_cnt[idx] = 1u;
    }
}

static int instr_is_cost_boundary(const EirInstr* ins) {
    if (ins->op == EIR_OP_CALL_INTERNAL || ins->op == EIR_OP_CALL_INDIRECT) {
        return 1;
    }
    if (ins->op == EIR_OP_CALL_RUNTIME) {
        return eir_cost_is_call_boundary(0, 1, ins->intrin_id);
    }
    return 0;
}

static void cost_sink_instr(void* ud, const EirInstr* ins) {
    CostBuildCtx* ctx = (CostBuildCtx*)ud;
    EirCostTable* tbl = ctx->tbl;
    if (ctx->oom || ctx->cur_fi >= tbl->func_count || ctx->cur_bb >= tbl->func_block_cnt[ctx->cur_fi]) {
        return;
    }
    uint32_t idx = tbl->func_block_off[ctx->cur_fi] + ctx->cur_bb;
    uint32_t w = eir_cost_instr_weight(ins);
    tbl->block_weights[idx] = sat_add_weight(tbl->block_weights[idx], w);
    if (tbl->block_seg_cnt[idx] > 0u) {
        uint32_t seg_idx = tbl->block_seg_off[idx] + tbl->block_seg_cnt[idx] - 1u;
        tbl->seg_weights[seg_idx] = sat_add_weight(tbl->seg_weights[seg_idx], w);
    }
    if (instr_is_cost_boundary(ins) && cost_push_seg(ctx) == 0) {
        tbl->block_seg_cnt[idx]++;
    }
}

static int cost_fail(char* err, size_t errlen, const char* msg) {
    if (err && errlen) {
        snprintf(err, errlen, "%s", msg);
    }
    return -1;
}

static int count_module_blocks(const EirModule* m, EirCostTable* out) {
    uint64_t total_blocks = 0u;
    for (uint32_t fi = 0u; fi < m->func_count; fi++) {
        EirFuncEntry fe;
        memcpy(&fe, m->ftab + (size_t)fi * sizeof(EirFuncEntry), sizeof(fe));
        if (total_blocks > UINT32_MAX - fe.bb_count) {
            return -1;
        }
        out->func_block_off[fi] = (uint32_t)total_blocks;
        out->func_block_cnt[fi] = fe.bb_count;
        total_blocks += fe.bb_count;
    }
    out->func_count = m->func_count;
    out->total_blocks = (uint32_t)total_blocks;
    return 0;
}

static int alloc_cost_table_storage(const EirModule* m, EirCostTable* out) {
    uint32_t nfunc = m->func_count ? m->func_count : 1u;
    out->func_block_off = (uint32_t*)calloc(nfunc, sizeof(uint32_t));
    out->func_block_cnt = (uint32_t*)calloc(nfunc, sizeof(uint32_t));
    if (!out->func_block_off || !out->func_block_cnt || count_module_blocks(m, out) != 0) {
        return -1;
    }
    size_t nblk = out->total_blocks ? (size_t)out->total_blocks : 1u;
    out->block_weights = (uint32_t*)calloc(nblk, sizeof(uint32_t));
    out->block_seg_off = (uint32_t*)calloc(nblk, sizeof(uint32_t));
    out->block_seg_cnt = (uint32_t*)calloc(nblk, sizeof(uint32_t));
    return (out->block_weights && out->block_seg_off && out->block_seg_cnt) ? 0 : -1;
}

int eir_cost_table_build(const EirModule* m, EirCostTable* out, char* err, size_t errlen) {
    if (!m || !out) {
        return cost_fail(err, errlen, "NULL argument to eir_cost_table_build");
    }
    memset(out, 0, sizeof(*out));
    if (alloc_cost_table_storage(m, out) != 0) {
        eir_cost_table_free(out);
        return cost_fail(err, errlen, "out of memory building EIR cost table");
    }

    CostBuildCtx ctx = { .tbl = out, .cur_fi = 0u, .cur_bb = 0u, .seg_cap = 0u, .oom = 0 };
    EirDisasmSink sink;
    memset(&sink, 0, sizeof(sink));
    sink.ud = &ctx;
    sink.func = cost_sink_func;
    sink.block = cost_sink_block;
    sink.instr = cost_sink_instr;

    if (eir_validate_payload(m->pay, m->pay_size, &sink, err, errlen, NULL) != 0) {
        eir_cost_table_free(out);
        return -1;
    }
    if (ctx.oom) {
        eir_cost_table_free(out);
        return cost_fail(err, errlen, "out of memory building EIR cost segments");
    }
    return 0;
}

void eir_cost_table_free(EirCostTable* tbl) {
    if (!tbl) {
        return;
    }
    free(tbl->func_block_off);
    free(tbl->func_block_cnt);
    free(tbl->block_weights);
    free(tbl->block_seg_off);
    free(tbl->block_seg_cnt);
    free(tbl->seg_weights);
    memset(tbl, 0, sizeof(*tbl));
}
