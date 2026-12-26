#pragma once

/*
 * ember_eir_validate.h — authoritative EIR load-time validator, module
 * parser, and disassembly sink interface (pure C).
 *
 * Single implementation of the EIR hostile-input validation gate (ADR 0006
 * + ADR 0008). eir_module_parse() calls eir_validate_payload() unconditionally
 * before exposing an EirModule to any engine, so neither the C reference
 * interpreter nor any JIT backend can ever execute an unvalidated payload.
 *
 * Disassembly text composition lives in a separate translation unit
 * (tools/ember_eir_disasm.c) reached solely via EirDisasmSink so linking
 * the validator/parser in the shipping player never pulls in text printing.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "ember_eir.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Summary returned on successful validation (zeroed on failure). */
typedef struct {
    uint64_t instr_count;
    uint64_t block_count;
    uint32_t func_count;
    uint32_t sig_count;
    uint32_t icall_table_count;
    uint32_t eir_on_disk; /* compressed section size (0 if not from a container) */
} EirValidateSummary;

/* Parsed, validated view of a decompressed EIR payload. Pool arrays and
 * icall_entries are copied out for alignment and owned by EirModule; all
 * remaining pointers borrow from `pay`, which must outlive the module. */
typedef struct {
    const uint8_t* pay;
    size_t pay_size;
    uint8_t* owned_pay; /* non-NULL when unpacked from packed v7 wire format (eir_module_free) */

    uint8_t flags; /* EIR_FLAG_* */
    uint32_t entry_func;
    uint32_t func_count;
    uint32_t sig_count;
    uint32_t icall_table_count;
    uint32_t icall_entry_count;
    uint32_t v128_count;
    uint32_t f64_count;
    uint32_t f32_count;

    const uint8_t* v128_pool; /* v128_count * 16 raw LE bytes */
    double* f64_pool;         /* owned (eir_module_free) */
    float* f32_pool;          /* owned (eir_module_free) */

    const uint8_t* sig_table; /* sig_count * EirSigEntry (packed) */
    const uint8_t* sig_types; /* sig_types_size bytes */
    uint32_t sig_types_size;

    const uint8_t* icall_tables; /* icall_table_count * EirIcallTableEntry (packed) */
    uint32_t* icall_entries;     /* owned aligned copy (eir_module_free) */

    const uint8_t* ftab; /* func_count * EirFuncEntry (packed) */
    const uint8_t* ops;
    const uint8_t* regs;
    const uint8_t* imms;
    uint32_t ops_size;
    uint32_t regs_size;
    uint32_t imms_size;
} EirModule;

/* Decoded EIR instruction passed to an optional EirDisasmSink. */
typedef struct {
    EirOp op;
    EirFmt fmt;
    EirType rty;
    EirType aux;
    uint8_t pred;
    uint8_t callee;
    uint8_t flags;
    int is_fcmp;

    unsigned nret; /* return destinations (CALL_INTERNAL/INDIRECT/RUNTIME) or RET count */
    unsigned nsrc; /* source operands / call arguments */

    /* Bit i set => operand/arg/ret i is an immediate (up to 64 params). */
    uint8_t immmask[8];

    unsigned dsts[EIR_MAX_RETURNS];      /* dst slot(s) */
    EirType ret_types[EIR_MAX_RETURNS]; /* return types for calls / RET */

    unsigned srcs[EIR_MAX_PARAMS];      /* register source/arg slots (in encoding order) */
    EirType src_types[EIR_MAX_PARAMS]; /* per-arg types for calls */
    uint64_t imms[EIR_MAX_PARAMS];      /* immediate operands indexed by operand/arg pos */

    int has_base;
    int has_index;
    uint8_t mem_scale;
    unsigned base_slot;
    unsigned idx_slot;

    int64_t disp;
    int64_t memset_val;
    uint64_t memset_len;
    uint64_t alloca_size;
    uint64_t alloca_align;
    uint64_t lane;
    uint64_t base_v128_idx;
    uint64_t src0_v128_idx;
    uint64_t src1_v128_idx;
    uint64_t fidx;
    uint64_t table_idx;
    uint64_t sig_idx;
    uint64_t intrin_id;
    uint64_t targets[2];
    uint64_t pcopy_count;
} EirInstr;

/* Optional disassembly sink. Variable-length instructions invoke instr(), then
 * zero or more sw_case()/shuf_lane()/pcopy_move() callbacks, then endl(). */
typedef struct {
    void* ud;
    void (*header)(void* ud, const EirSectionHeader* h);
    void (*sig)(void* ud, uint32_t si, const EirSigEntry* se, const uint8_t* types);
    void (*icall_table)(void* ud, uint32_t ti, const EirIcallTableEntry* te, const uint8_t* raw_entries);
    void (*func)(void* ud, uint32_t fi, const EirFuncEntry* fe, const EirSigEntry* se, const uint8_t* types);
    void (*block)(void* ud, uint32_t bi);
    void (*instr)(void* ud, const EirInstr* ins);
    void (*sw_case)(void* ud, int64_t val, uint64_t target);
    void (*shuf_lane)(void* ud, uint64_t sel);
    void (*pcopy_move)(void* ud, EirType ty, unsigned dst, int is_imm, unsigned src, uint64_t imm);
    void (*endl)(void* ud);
} EirDisasmSink;

/* Disassembler sinks (tools/ember_eir_disasm.c). Referencing either symbol
 * links that TU in; callers that pass dis == NULL never pull it in. */
const EirDisasmSink* eir_disasm_stdout(void);
EirDisasmSink eir_disasm_file_sink(FILE* fp);

/* Extract and decompress the EMBER_SECT_EIR section from an .emr file image,
 * stripping Ember_EirHeader. Returns a malloc'd payload buffer or NULL on error. */
uint8_t* eir_extract_payload(const uint8_t* file, size_t n, size_t* payload_size, uint32_t* eir_on_disk, char* err,
                              size_t errlen);

/* Validate a decompressed EIR payload structurally, semantically (types,
 * arity, signatures, indirect-call tables, live-masks, bounds), and across
 * every function's CFG for def-before-use on all INT and VEC slots.
 * Returns 0 on success, -1 on failure (with `err` NUL-terminated). */
int eir_validate_payload(const uint8_t* pay, size_t pay_size, const EirDisasmSink* dis, char* err, size_t errlen,
                          EirValidateSummary* out);

/* Convenience: extract the EIR section from an .emr image and validate it as EIR. */
int eir_validate_file(const uint8_t* file, size_t n, const EirDisasmSink* dis, char* err, size_t errlen,
                       EirValidateSummary* out);

/* Parse a decompressed EIR payload into `m`. Unconditionally runs
 * eir_validate_payload() first; fails with -1 on any validation error. */
int eir_module_parse(const uint8_t* pay, size_t pay_size, EirModule* m, char* err, size_t errlen);

/* Release owned arrays allocated by eir_module_parse(). */
void eir_module_free(EirModule* m);

#ifdef __cplusplus
}
#endif
