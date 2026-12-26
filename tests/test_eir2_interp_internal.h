#pragma once

#include "ember_eir2.h"
#include "ember_eir2_interp.h"
#include "ember_eir2_validate.h"

#include <stdint.h>
#include <stdio.h>

extern int g_interp_failures;

#define CHECK(cond, ...)                                         \
    do {                                                         \
        if (!(cond)) {                                           \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);                        \
            fprintf(stderr, "\n");                               \
            g_interp_failures++;                                 \
        }                                                        \
    } while (0)

typedef struct {
    uint8_t* data;
    size_t len;
    size_t cap;
} Buf;

typedef struct {
    Buf ops;
    Buf regs;
    Buf imms;
    uint32_t sig_idx;
    uint32_t bb_count;
    uint16_t int_slots;
    uint16_t vec_slots;
} FuncBuild;

typedef struct {
    uint8_t flags;
    uint32_t entry_func;

    uint8_t v128_pool[32][16];
    uint32_t v128_count;
    double f64_pool[32];
    uint32_t f64_count;
    float f32_pool[32];
    uint32_t f32_count;

    Eir2SigEntry sigs[16];
    uint32_t sig_count;
    Buf sig_types;

    Eir2IcallTableEntry icall_tables[8];
    uint32_t icall_table_count;
    uint32_t icall_entries[32];
    uint32_t icall_entry_count;

    FuncBuild funcs[16];
    uint32_t func_count;
} ModBuild;

typedef struct {
    int commit_calls;
    int32_t last_frames;
    int32_t cancel_after;
    int gsm_calls;
} RuntimeTestState;

void buf_free(Buf* b);
void buf_u8(Buf* b, uint8_t v);
void buf_uleb(Buf* b, uint64_t v);
void buf_sleb(Buf* b, int64_t v);
void buf_slot(Buf* b, unsigned slot);

void mod_init(ModBuild* mb);
void mod_free(ModBuild* mb);
uint32_t mod_add_v128(ModBuild* mb, const void* bytes16);
uint32_t mod_add_f64(ModBuild* mb, double v);
uint32_t mod_add_sig(ModBuild* mb, const Eir2Type* params, uint16_t nparam, const Eir2Type* rets, uint16_t nret);
uint32_t mod_add_icall_table(ModBuild* mb, uint32_t sig_idx, const uint32_t* fidxs, uint32_t count);
FuncBuild* mod_add_func(ModBuild* mb, uint32_t sig_idx, uint32_t bb_count, uint16_t int_slots, uint16_t vec_slots);
Buf mod_finish(const ModBuild* mb);

void emit_mov_imm_i(FuncBuild* f, Eir2Type ty, unsigned dst, int64_t val);
void emit_mov_imm_pool(FuncBuild* f, Eir2Type ty, unsigned dst, uint32_t pool_idx);
void emit_bin_rr(FuncBuild* f, Eir2Op op, Eir2Type ty, unsigned dst, unsigned a, unsigned b);
void emit_bin_ri(FuncBuild* f, Eir2Op op, Eir2Type ty, unsigned dst, unsigned a, int64_t imm);
void emit_un_r(FuncBuild* f, Eir2Op op, Eir2Type rty, Eir2Type aux, unsigned dst, unsigned src);
void emit_store_abs(FuncBuild* f, Eir2Type ty, unsigned val_slot, int64_t addr);
void emit_ret_void(FuncBuild* f);
void emit_br(FuncBuild* f, uint32_t target);

int run_mod_guard(const ModBuild* mb, uint64_t usable, Eir2Mem* out_mem, Eir2ExecCtx* ctx_opt, char* err,
                  size_t errlen);
uint32_t read_u32(const uint8_t* mem, uint32_t addr);
double read_f64(const uint8_t* mem, uint32_t addr);
int test_gsm_decode_cb(void* ud, uint8_t* mem, uint64_t mem_size, uint32_t dst_va, uint32_t src_va, int32_t src_bytes,
                       int32_t dst_samples, int32_t* out_decoded);

void run_eir2_interp_ext_tests(void);
