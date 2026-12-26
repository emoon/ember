#pragma once

#include "ember_eir2.h"
#include "ember_eir2_validate.h"
#include "ember_format.h"

#include <stdint.h>
#include <stdio.h>

extern int g_decode_failures;

#define CHECK(cond, ...)                                         \
    do {                                                         \
        if (!(cond)) {                                           \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);                        \
            fprintf(stderr, "\n");                               \
            g_decode_failures++;                                 \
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

    uint8_t v128_pool[8][16];
    uint32_t v128_count;
    double f64_pool[8];
    uint32_t f64_count;
    float f32_pool[8];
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

void buf_free(Buf* b);
void buf_u8(Buf* b, uint8_t v);
void buf_bytes(Buf* b, const void* src, size_t n);
void buf_uleb(Buf* b, uint64_t v);
void buf_sleb(Buf* b, int64_t v);
void buf_slot(Buf* b, unsigned slot);

void mod_init(ModBuild* mb);
void mod_free(ModBuild* mb);
uint32_t mod_add_v128(ModBuild* mb, const uint8_t bytes[16]);
uint32_t mod_add_f64(ModBuild* mb, double v);
uint32_t mod_add_f32(ModBuild* mb, float v);
uint32_t mod_add_sig(ModBuild* mb, const Eir2Type* params, uint16_t nparam, const Eir2Type* rets, uint16_t nret);
uint32_t mod_add_icall_table(ModBuild* mb, uint32_t sig_idx, const uint32_t* fidxs, uint32_t count);
FuncBuild* mod_add_func(ModBuild* mb, uint32_t sig_idx, uint32_t bb_count, uint16_t int_slots, uint16_t vec_slots);
Buf mod_finish(const ModBuild* mb);

void emit_mov_imm(FuncBuild* f, Eir2Type ty, unsigned dst, int64_t val);
void emit_ret_void(FuncBuild* f);
void expect_ok(const char* what, const Buf* pay, const ModBuild* mb, Eir2ValidateSummary* sum_out);
void expect_reject(const char* what, const uint8_t* data, size_t len, const char* expected_substr);

void test_container_hostile_inputs(const Buf* emr_raw, const Buf* emr_zstd);
void run_eir2_decode_ext_tests(void);
