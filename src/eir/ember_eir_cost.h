#pragma once

// ember_eir_cost.h — Deterministic static per-basic-block weighted EIR cost
// model shared by profiled JIT/interpreter execution and ember_bench().

#include "ember_eir_validate.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Per-module table of deterministic weighted EIR work units per basic block
// and per intra-block segment (split immediately after non-tail calls,
// HOST_COMMIT, and HOST_PARALLEL_FOR so commit deltas attribute work to the
// exact chunk that executed it).
typedef struct {
    uint32_t func_count;
    uint32_t total_blocks;
    uint32_t total_segs;
    uint32_t* func_block_off; // [func_count]: start index into block_* arrays
    uint32_t* func_block_cnt; // [func_count]: bb_count for each function
    uint32_t* block_weights;  // [total_blocks]: total weighted work units for (fi, bb)
    uint32_t* block_seg_off;  // [total_blocks]: start index into seg_weights
    uint32_t* block_seg_cnt;  // [total_blocks]: segment count (>= 1) for (fi, bb)
    uint32_t* seg_weights;    // [total_segs]: weighted work units for each segment
} EirCostTable;

// Deterministic weighted EIR cost for a single decoded instruction.
uint32_t eir_cost_instr_weight(const EirInstr* ins);

// Build a per-(func, block) cost table for a parsed, validated EirModule.
// Returns 0 on success, -1 on failure (message in err).
int eir_cost_table_build(const EirModule* m, EirCostTable* out, char* err, size_t errlen);

// Release arrays owned by an EirCostTable. Safe on zeroed structs.
void eir_cost_table_free(EirCostTable* tbl);

// O(1) lookup of a basic block's total static weighted EIR work units.
static inline uint32_t eir_cost_block_weight(const EirCostTable* tbl, uint32_t fi, uint32_t bb) {
    if (!tbl || fi >= tbl->func_count || bb >= tbl->func_block_cnt[fi]) {
        return 0u;
    }
    return tbl->block_weights[tbl->func_block_off[fi] + bb];
}

// O(1) lookup of an intra-block segment's static weighted EIR work units.
// Segment 0 is charged at block entry; segment k >= 1 is charged immediately
// after the k-th non-tail call / HOST_COMMIT / HOST_PARALLEL_FOR in (fi, bb).
static inline uint32_t eir_cost_segment_weight(const EirCostTable* tbl, uint32_t fi, uint32_t bb, uint32_t seg) {
    if (!tbl || fi >= tbl->func_count || bb >= tbl->func_block_cnt[fi]) {
        return 0u;
    }
    uint32_t bi = tbl->func_block_off[fi] + bb;
    if (seg >= tbl->block_seg_cnt[bi]) {
        return 0u;
    }
    return tbl->seg_weights[tbl->block_seg_off[bi] + seg];
}

// True iff an instruction ends a cost segment (next segment is charged
// immediately after this call returns).
static inline int eir_cost_is_call_boundary(int is_tail, int is_runtime, uint64_t target_id) {
    if (is_tail) {
        return 0;
    }
    if (!is_runtime) {
        return 1;
    }
    return target_id == EIR_INTRIN_HOST_COMMIT || target_id == EIR_INTRIN_HOST_PARALLEL_FOR;
}

// Scale a HOST_PARALLEL_FOR work delta by its achievable concurrency up to
// max_workers (e.g. 4): count <= 1 gets 0 credit; 1 < count < max_workers gets
// conservative proportional credit so 2-item jobs never claim 4-worker speedup.
static inline uint64_t eir_cost_scale_parallel_delta(uint64_t delta, uint32_t item_count, uint32_t max_workers) {
    if (item_count <= 1u || max_workers <= 1u) {
        return 0u;
    }
    if (item_count >= max_workers) {
        return delta;
    }
    return (delta * (uint64_t)(item_count - 1u)) / (uint64_t)(max_workers - 1u);
}

#ifdef __cplusplus
}
#endif
