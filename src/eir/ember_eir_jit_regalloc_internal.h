#pragma once

// ember_eir_jit_regalloc_internal.h — private scanner & call-graph types
// shared between ember_eir_jit_regalloc_scan.c and ember_eir_jit_regalloc.c.

#include "ember_eir_jit_rt.h"

#include <stddef.h>
#include <stdint.h>

#define RA_MAX_EDGES 524288u

typedef enum {
    RA_CALL_C_ABI = 0,
    RA_CALL_INTERNAL = 1,
    RA_CALL_INDIRECT = 2,
} RaCallKind;

typedef struct {
    uint32_t slot;
    uint32_t bb;
    uint8_t is_vec;
} RaSlotUse;

typedef struct {
    uint32_t bb;
    uint32_t target; // func idx for INTERNAL, table idx for INDIRECT
    uint32_t lv_idx; // matching index in EirJitFuncLiveness.calls[]
    uint8_t kind;
    uint8_t n_int_p;
    uint8_t n_vec_p;
    uint8_t n_int_r;
    uint8_t n_vec_r;
} RaCallSite;

typedef struct {
    uint32_t slot;
    uint32_t bb;
    uint8_t is_vec;
    uint8_t pref_reg;
} RaAffinity;

typedef struct {
    uint64_t use_i;
    uint64_t use_v;
    uint64_t def_i;
    uint64_t def_v;
    int32_t call_idx;
} RaLiveIns;

typedef struct {
    uint32_t ins_start;
    uint32_t ins_count;
    uint64_t use_i;
    uint64_t use_v;
    uint64_t def_i;
    uint64_t def_v;
    uint64_t live_in_i;
    uint64_t live_in_v;
    uint64_t live_out_i;
    uint64_t live_out_v;
    uint8_t has_call;
} RaBbInfo;

typedef struct {
    uint32_t target;
    uint8_t is_icall;
} RaCgTarget;

typedef struct {
    EmberArena* arena;
    const EirModule* m;
    EirJitRegallocAbi abi;
    EirJitCur co;
    EirJitCur cr;
    EirJitCur ci;
    EirFuncEntry fe;
    EirSigEntry cur_sig;
    uint32_t cur_bb;
    EirJitCfgBlock* bbs;
    RaBbInfo* bb_info;
    uint64_t* bb_n32_set;
    uint64_t* bb_n32_clr;
    uint32_t* edges;
    size_t edge_len;
    size_t edge_cap;
    RaLiveIns* ins;
    size_t ins_len;
    size_t ins_cap;
    RaLiveIns cur_ins;
    uint64_t cur_n32_set;
    uint64_t cur_n32_clr;
    uint64_t narrow32_mask;
    uint64_t narrow32_entry_in;
    RaSlotUse* uses;
    size_t use_len;
    size_t use_cap;
    RaCallSite* calls;
    size_t call_len;
    size_t call_cap;
    uint32_t lv_call_count;
    RaCgTarget* cg_targets;
    size_t cg_len;
    size_t cg_cap;
    RaAffinity* affs;
    size_t aff_len;
    size_t aff_cap;
    uint8_t* vec_non_scalar;
    uint8_t* int_def;
    uint8_t* vec_def;
    uint8_t max_call_ip;
    uint8_t max_call_vp;
    int has_c_call;
    int failed;
} RaFuncScan;

typedef struct {
    EmberArena* work;
    EmberArena* out;
} RaArenas;

void eir_ra_load_sig(const EirModule* m, uint32_t si, EirSigEntry* out);
void eir_ra_count_type_list(const uint8_t* types, unsigned count, unsigned* out_i, unsigned* out_v);
int eir_ra_grow_buf(EmberArena* arena, int* failed, void** ptr, size_t len, size_t* cap, size_t elem_sz);
int eir_ra_scan_function_init(const EirModule* m, uint32_t fi, const EirJitRegallocAbi* abi, EmberArena* arena,
                              RaFuncScan* s);
int eir_ra_scan_function_body(RaFuncScan* s);
int eir_ra_build_cg_from_scans(const EirModule* m, const RaFuncScan* scans, const RaArenas* arenas,
                               EirJitModuleRegalloc* out);
int eir_ra_solve_scan_call_liveness(RaFuncScan* s, EmberArena* arena, EirJitFuncLiveness* out);
