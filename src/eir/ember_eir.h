#pragma once

/*
 * ember_eir.h — shared wire-format specification for Ember IR v2 (EIR_VERSION = 6).
 *
 * Single source of truth for the EIR wire format: section header, signature
 * and indirect-call tables, priority-ranked slot encoding, opcode/type/
 * predicate/callee/intrinsic enumerations, validator caps, and mnemonic tables.
 *
 * Intentionally dependency-free (only <stdint.h>) so the C player, C reference
 * interpreter, single-pass x86-64/AArch64 JITs, C++ serializer, validator, and
 * disassembler all include the exact same contract without drift.
 *
 * Companion prose spec: docs/design/eir-format-v2.md
 * Architecture decision: docs/adr/0008-eir-v2-priority-ranked-slots.md
 */

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Container / header identification ----------------------------------- */

#define EIR_MAGIC0 'E'
#define EIR_MAGIC1 'I'
#define EIR_MAGIC2 'R'
#define EIR_MAGIC3 '0'

/* Version-bumped from legacy EIR v5 (EIR_VERSION = 5) so EIR can coexist
 * side-by-side until cutover. Version 7 is the packed v7 wire format
 * (semantic imms split, int/vec regs split + optional MTF, SOA uleb128 ftab,
 * compact ops descriptors, optional per-base disp delta); unpacked to canonical
 * v6 at load time by tools/ember_eir_wire_unpack.c. */
#define EIR_VERSION 6u
#define EIR_VERSION_PACKED 7u

/* Module flags (EirSectionHeader.flags / EirWireHeader.flags). */
#define EIR_FLAG_FTZ 0x01u /* enable FTZ/DAZ (x64 MXCSR, a64 FPCR.FZ) around render */
#define EIR_FLAG_RZ 0x02u  /* enable round-toward-zero (x64 MXCSR.RC=3, a64 FPCR.RMode=3) around render */
#define EIR_FLAGS_KNOWN (EIR_FLAG_FTZ | EIR_FLAG_RZ)

/* Packed wire-format-only flags (EirWireHeader.flags bits 2..3; stripped on unpack). */
#define EIR_WIRE_FLAG_REG_MTF 0x04u    /* per-function MTF on int_regs and vec_regs */
#define EIR_WIRE_FLAG_DISP_DELTA 0x08u /* per-function per-base delta on disp stream */
#define EIR_WIRE_FLAGS_KNOWN (EIR_FLAGS_KNOWN | EIR_WIRE_FLAG_REG_MTF | EIR_WIRE_FLAG_DISP_DELTA)

/* ---- Generous validator caps (ADR 0006 + ADR 0008) ----------------------- */

#define EIR_MAX_SLOTS 4096u                       /* max int_slots or vec_slots per function */
#define EIR_MAX_PARAMS 64u                        /* max parameters per signature / function */
#define EIR_MAX_RETURNS 16u                       /* max return values per signature / function */
#define EIR_MAX_FUNCS 65536u                      /* max functions per module */
#define EIR_MAX_SIGS 65536u                       /* max signatures per module */
#define EIR_MAX_ICALL_TABLES 4096u                /* max indirect-call tables per module */
#define EIR_MAX_ICALL_ENTRIES 65536u              /* max total entries across all icall tables */
#define EIR_MAX_BBS 131072u                       /* max basic blocks per function */
#define EIR_MAX_OP_SRCS 15u                       /* max source operands in FMT_VAL (4-bit nsrc) */
#define EIR_MAX_PCOPY_MOVES 4096u                 /* max parallel moves in one PCOPY bundle */
#define EIR_MAX_MEMSET_LEN ((uint64_t)2 << 30)    /* 2 GiB: any u32 start + len < 6 GiB top guard */
#define EIR_MAX_ALLOCA_SIZE ((uint64_t)1 << 20)   /* 1 MiB per-frame alloca arena */
#define EIR_MAX_ALLOCA_ALIGN 4096u                /* max power-of-two alloca alignment */
#define EIR_MAX_PAYLOAD_SIZE ((uint64_t)64 << 20) /* 64 MiB decompressed payload cap */
#define EIR_MAX_HOST_COMMIT_FRAMES (1u << 20)     /* max frames accepted in one HOST_COMMIT(frames) call */
#define EIR_MAX_PARALLEL_FOR_COUNT (1u << 20)     /* max items accepted in one HOST_PARALLEL_FOR call */

/* regs-stream escape byte: 0..254 encode directly in 1 byte; 0xFF is followed
 * by a canonical uleb128 slot index in [255, EIR_MAX_SLOTS - 1]. */
#define EIR_SLOT_ESCAPE 0xFFu

/* Live-register masks cover slots 0..63 per class; slots >= 64 are guaranteed
 * frame-backed on every target ISA and preserved across calls automatically. */
#define EIR_LIVE_MASK_BITS 64u

/* ---- Value types (4-bit; packed two-per-byte in `types` fields) ---------- */

typedef enum {
    EIR_T_VOID = 0,
    EIR_T_I1 = 1,
    EIR_T_I8 = 2,
    EIR_T_I16 = 3,
    EIR_T_I32 = 4,
    EIR_T_I64 = 5,
    EIR_T_F32 = 6,
    EIR_T_F64 = 7,
    EIR_T_PTR = 8,    /* 32-bit guest virtual address (INT class) */
    EIR_T_V2F64 = 9,  /* 128-bit 2x f64 (VEC class) */
    EIR_T_V4F32 = 10, /* 128-bit 4x f32 (VEC class) */
    EIR_T_V2I64 = 11, /* 128-bit 2x i64 / 2-lane compare mask (VEC class) */
    EIR_T_V4I32 = 12, /* 128-bit 4x i32 / 4-lane compare mask (VEC class) */
    EIR_T_V2F32 = 13, /* 64-bit half-vector 2x f32 staging type (VEC class) */
    EIR_T_COUNT
} EirType;

typedef enum { EIR_RC_NONE = 0, EIR_RC_INT = 1, EIR_RC_VEC = 2 } EirRegClass;

static inline EirRegClass eir_type_class(EirType t) {
    switch (t) {
        case EIR_T_I1:
        case EIR_T_I8:
        case EIR_T_I16:
        case EIR_T_I32:
        case EIR_T_I64:
        case EIR_T_PTR:
            return EIR_RC_INT;
        case EIR_T_F32:
        case EIR_T_F64:
        case EIR_T_V2F64:
        case EIR_T_V4F32:
        case EIR_T_V2I64:
        case EIR_T_V4I32:
        case EIR_T_V2F32:
            return EIR_RC_VEC;
        default:
            return EIR_RC_NONE;
    }
}

static inline int eir_type_is_valid_value(EirType t) {
    return t > EIR_T_VOID && t < EIR_T_COUNT;
}

static inline int eir_type_is_vec(EirType t) {
    return t == EIR_T_V2F64 || t == EIR_T_V4F32 || t == EIR_T_V2I64 || t == EIR_T_V4I32 || t == EIR_T_V2F32;
}

static inline int eir_type_is_fp_scalar(EirType t) {
    return t == EIR_T_F32 || t == EIR_T_F64;
}

static inline int eir_type_is_fp_or_fvec(EirType t) {
    return t == EIR_T_F32 || t == EIR_T_F64 || t == EIR_T_V2F64 || t == EIR_T_V4F32 || t == EIR_T_V2F32;
}

static inline int eir_type_is_int_scalar(EirType t) {
    return t == EIR_T_I1 || t == EIR_T_I8 || t == EIR_T_I16 || t == EIR_T_I32 || t == EIR_T_I64;
}

static inline int eir_type_is_int_or_ivec(EirType t) {
    return eir_type_class(t) == EIR_RC_INT || t == EIR_T_V2I64 || t == EIR_T_V4I32;
}

static inline unsigned eir_vec_lanes(EirType t) {
    switch (t) {
        case EIR_T_V2F64:
        case EIR_T_V2I64:
        case EIR_T_V2F32:
            return 2u;
        case EIR_T_V4F32:
        case EIR_T_V4I32:
            return 4u;
        default:
            return 0u;
    }
}

static inline EirType eir_vec_elem(EirType t) {
    switch (t) {
        case EIR_T_V2F64:
            return EIR_T_F64;
        case EIR_T_V4F32:
        case EIR_T_V2F32:
            return EIR_T_F32;
        case EIR_T_V2I64:
            return EIR_T_I64;
        case EIR_T_V4I32:
            return EIR_T_I32;
        default:
            return EIR_T_VOID;
    }
}

static inline unsigned eir_type_bits(EirType t) {
    switch (t) {
        case EIR_T_I1:
            return 1u;
        case EIR_T_I8:
            return 8u;
        case EIR_T_I16:
            return 16u;
        case EIR_T_I32:
        case EIR_T_F32:
        case EIR_T_PTR:
            return 32u;
        case EIR_T_I64:
        case EIR_T_F64:
        case EIR_T_V2F32:
            return 64u;
        case EIR_T_V2F64:
        case EIR_T_V4F32:
        case EIR_T_V2I64:
        case EIR_T_V4I32:
            return 128u;
        default:
            return 0u;
    }
}

static inline const char* eir_type_name(EirType t) {
    switch (t) {
        case EIR_T_VOID:
            return "void";
        case EIR_T_I1:
            return "i1";
        case EIR_T_I8:
            return "i8";
        case EIR_T_I16:
            return "i16";
        case EIR_T_I32:
            return "i32";
        case EIR_T_I64:
            return "i64";
        case EIR_T_F32:
            return "f32";
        case EIR_T_F64:
            return "f64";
        case EIR_T_PTR:
            return "ptr";
        case EIR_T_V2F64:
            return "v2f64";
        case EIR_T_V4F32:
            return "v4f32";
        case EIR_T_V2I64:
            return "v2i64";
        case EIR_T_V4I32:
            return "v4i32";
        case EIR_T_V2F32:
            return "v2f32";
        default:
            return "?";
    }
}

/* ---- Opcodes (u8) -------------------------------------------------------- */

typedef enum {
    /* Value-producing generic ops (EIR_FMT_VAL). */
    EIR_OP_ADD = 0,
    EIR_OP_SUB,
    EIR_OP_MUL,
    EIR_OP_AND,
    EIR_OP_OR,
    EIR_OP_XOR,
    EIR_OP_SHL,
    EIR_OP_LSHR,
    EIR_OP_ASHR,
    EIR_OP_FADD,
    EIR_OP_FSUB,
    EIR_OP_FMUL,
    EIR_OP_FDIV,
    EIR_OP_FNEG,
    EIR_OP_FMIN,
    EIR_OP_FMAX,
    EIR_OP_SELECT,
    EIR_OP_SEXT,
    EIR_OP_ZEXT,
    EIR_OP_TRUNC,
    EIR_OP_FPEXT,
    EIR_OP_FPTRUNC,
    EIR_OP_SITOFP,
    EIR_OP_UITOFP,
    EIR_OP_FPTOSI,
    EIR_OP_FPTOUI,
    EIR_OP_BITCAST,
    EIR_OP_PTRTOINT,
    EIR_OP_INTTOPTR,
    EIR_OP_GEP,
    EIR_OP_FSHL,
    EIR_OP_FSHR,
    EIR_OP_UDIV,
    EIR_OP_SDIV,
    EIR_OP_UREM,
    EIR_OP_SREM,
    EIR_OP_SQRT,
    EIR_OP_FABS,
    EIR_OP_FLOOR,
    EIR_OP_CEIL,
    EIR_OP_FTRUNC,
    EIR_OP_RINT,
    EIR_OP_NEARBYINT,
    EIR_OP_ROUND,
    EIR_OP_FMA,
    EIR_OP_COPYSIGN,

    /* Memory (EIR_FMT_LOAD / EIR_FMT_STORE / EIR_FMT_MEMSET / EIR_FMT_ALLOCA). */
    EIR_OP_LOAD,
    EIR_OP_STORE,
    EIR_OP_MEMSET,
    EIR_OP_ALLOCA,

    /* Compare producing i1 or vector lane mask (EIR_FMT_CMP). */
    EIR_OP_ICMP,
    EIR_OP_FCMP,

    /* Control-flow terminators. */
    EIR_OP_BR,          /* EIR_FMT_BR */
    EIR_OP_BR_COND,     /* EIR_FMT_BR_COND */
    EIR_OP_BR_CMP,      /* EIR_FMT_BR_CMP */
    EIR_OP_SWITCH,      /* EIR_FMT_SWITCH */
    EIR_OP_RET,         /* EIR_FMT_RET */
    EIR_OP_UNREACHABLE, /* EIR_FMT_NULLARY */
    EIR_OP_TRAP,        /* EIR_FMT_NULLARY */

    /* Moves & atomic spillable PHI parallel copy. */
    EIR_OP_MOV,     /* EIR_FMT_MOV */
    EIR_OP_MOV_IMM, /* EIR_FMT_MOV_IMM */
    EIR_OP_PCOPY,   /* EIR_FMT_PCOPY */

    /* Calls (all non-tail calls carry live-register masks). */
    EIR_OP_CALL_MATH,          /* EIR_FMT_CALL_MATH */
    EIR_OP_CALL_RUNTIME,       /* EIR_FMT_CALL_RUNTIME */
    EIR_OP_CALL_INTERNAL,      /* EIR_FMT_CALL_INTERNAL */
    EIR_OP_TAIL_CALL,          /* EIR_FMT_TAIL_CALL (terminator) */
    EIR_OP_CALL_INDIRECT,      /* EIR_FMT_CALL_INDIRECT */
    EIR_OP_TAIL_CALL_INDIRECT, /* EIR_FMT_TAIL_CALL_INDIRECT (terminator) */

    /* 128-bit SIMD & scalar lane/shuffle primitives. */
    EIR_OP_SHUFFLE,    /* EIR_FMT_SHUFFLE */
    EIR_OP_INSERTELT,  /* EIR_FMT_INSERTELT */
    EIR_OP_EXTRACTELT, /* EIR_FMT_EXTRACTELT */

    EIR_OP_COUNT
} EirOp;

typedef enum {
    EIR_FMT_VAL,
    EIR_FMT_LOAD,
    EIR_FMT_STORE,
    EIR_FMT_MEMSET,
    EIR_FMT_ALLOCA,
    EIR_FMT_CMP,
    EIR_FMT_BR,
    EIR_FMT_BR_COND,
    EIR_FMT_BR_CMP,
    EIR_FMT_SWITCH,
    EIR_FMT_RET,
    EIR_FMT_NULLARY,
    EIR_FMT_MOV,
    EIR_FMT_MOV_IMM,
    EIR_FMT_PCOPY,
    EIR_FMT_CALL_MATH,
    EIR_FMT_CALL_RUNTIME,
    EIR_FMT_CALL_INTERNAL,
    EIR_FMT_TAIL_CALL,
    EIR_FMT_CALL_INDIRECT,
    EIR_FMT_TAIL_CALL_INDIRECT,
    EIR_FMT_SHUFFLE,
    EIR_FMT_INSERTELT,
    EIR_FMT_EXTRACTELT
} EirFmt;

static inline int eir_op_is_terminator(EirOp op) {
    return op == EIR_OP_BR || op == EIR_OP_BR_COND || op == EIR_OP_BR_CMP || op == EIR_OP_SWITCH
           || op == EIR_OP_RET || op == EIR_OP_UNREACHABLE || op == EIR_OP_TRAP || op == EIR_OP_TAIL_CALL
           || op == EIR_OP_TAIL_CALL_INDIRECT;
}

static inline int eir_op_is_unary_fp_math(EirOp op) {
    return op >= EIR_OP_SQRT && op <= EIR_OP_ROUND;
}

static inline int eir_op_is_cast(EirOp op) {
    return op == EIR_OP_SEXT || op == EIR_OP_ZEXT || op == EIR_OP_TRUNC || op == EIR_OP_FPEXT
           || op == EIR_OP_FPTRUNC || op == EIR_OP_SITOFP || op == EIR_OP_UITOFP || op == EIR_OP_FPTOSI
           || op == EIR_OP_FPTOUI || op == EIR_OP_BITCAST || op == EIR_OP_PTRTOINT || op == EIR_OP_INTTOPTR;
}

/* Register class of source operand `src_idx` of an EIR_FMT_VAL instruction.
 * Casts are checked BEFORE `eir_type_is_vec(rty)` so cross-class casts such as
 * `bitcast i64 -> v2f32` classify their source from `aux` (INT), not `rty` (VEC). */
static inline EirRegClass eir_val_src_class(EirOp op, EirType rty, EirType aux, unsigned src_idx) {
    if (eir_op_is_cast(op))
        return eir_type_class(aux);
    if (eir_type_is_vec(rty))
        return EIR_RC_VEC;
    if ((op == EIR_OP_SELECT && src_idx == 0) || op == EIR_OP_GEP)
        return EIR_RC_INT;
    return eir_type_class(rty);
}

static inline EirFmt eir_op_fmt(EirOp op) {
    switch (op) {
        case EIR_OP_LOAD:
            return EIR_FMT_LOAD;
        case EIR_OP_STORE:
            return EIR_FMT_STORE;
        case EIR_OP_MEMSET:
            return EIR_FMT_MEMSET;
        case EIR_OP_ALLOCA:
            return EIR_FMT_ALLOCA;
        case EIR_OP_ICMP:
        case EIR_OP_FCMP:
            return EIR_FMT_CMP;
        case EIR_OP_BR:
            return EIR_FMT_BR;
        case EIR_OP_BR_COND:
            return EIR_FMT_BR_COND;
        case EIR_OP_BR_CMP:
            return EIR_FMT_BR_CMP;
        case EIR_OP_SWITCH:
            return EIR_FMT_SWITCH;
        case EIR_OP_RET:
            return EIR_FMT_RET;
        case EIR_OP_UNREACHABLE:
        case EIR_OP_TRAP:
            return EIR_FMT_NULLARY;
        case EIR_OP_MOV:
            return EIR_FMT_MOV;
        case EIR_OP_MOV_IMM:
            return EIR_FMT_MOV_IMM;
        case EIR_OP_PCOPY:
            return EIR_FMT_PCOPY;
        case EIR_OP_CALL_MATH:
            return EIR_FMT_CALL_MATH;
        case EIR_OP_CALL_RUNTIME:
            return EIR_FMT_CALL_RUNTIME;
        case EIR_OP_CALL_INTERNAL:
            return EIR_FMT_CALL_INTERNAL;
        case EIR_OP_TAIL_CALL:
            return EIR_FMT_TAIL_CALL;
        case EIR_OP_CALL_INDIRECT:
            return EIR_FMT_CALL_INDIRECT;
        case EIR_OP_TAIL_CALL_INDIRECT:
            return EIR_FMT_TAIL_CALL_INDIRECT;
        case EIR_OP_SHUFFLE:
            return EIR_FMT_SHUFFLE;
        case EIR_OP_INSERTELT:
            return EIR_FMT_INSERTELT;
        case EIR_OP_EXTRACTELT:
            return EIR_FMT_EXTRACTELT;
        default:
            return EIR_FMT_VAL;
    }
}

static inline const char* eir_op_name(EirOp op) {
    switch (op) {
        case EIR_OP_ADD:
            return "add";
        case EIR_OP_SUB:
            return "sub";
        case EIR_OP_MUL:
            return "mul";
        case EIR_OP_AND:
            return "and";
        case EIR_OP_OR:
            return "or";
        case EIR_OP_XOR:
            return "xor";
        case EIR_OP_SHL:
            return "shl";
        case EIR_OP_LSHR:
            return "lshr";
        case EIR_OP_ASHR:
            return "ashr";
        case EIR_OP_FADD:
            return "fadd";
        case EIR_OP_FSUB:
            return "fsub";
        case EIR_OP_FMUL:
            return "fmul";
        case EIR_OP_FDIV:
            return "fdiv";
        case EIR_OP_FNEG:
            return "fneg";
        case EIR_OP_FMIN:
            return "fmin";
        case EIR_OP_FMAX:
            return "fmax";
        case EIR_OP_SELECT:
            return "select";
        case EIR_OP_SEXT:
            return "sext";
        case EIR_OP_ZEXT:
            return "zext";
        case EIR_OP_TRUNC:
            return "trunc";
        case EIR_OP_FPEXT:
            return "fpext";
        case EIR_OP_FPTRUNC:
            return "fptrunc";
        case EIR_OP_SITOFP:
            return "sitofp";
        case EIR_OP_UITOFP:
            return "uitofp";
        case EIR_OP_FPTOSI:
            return "fptosi";
        case EIR_OP_FPTOUI:
            return "fptoui";
        case EIR_OP_BITCAST:
            return "bitcast";
        case EIR_OP_PTRTOINT:
            return "ptrtoint";
        case EIR_OP_INTTOPTR:
            return "inttoptr";
        case EIR_OP_GEP:
            return "gep";
        case EIR_OP_FSHL:
            return "fshl";
        case EIR_OP_FSHR:
            return "fshr";
        case EIR_OP_UDIV:
            return "udiv";
        case EIR_OP_SDIV:
            return "sdiv";
        case EIR_OP_UREM:
            return "urem";
        case EIR_OP_SREM:
            return "srem";
        case EIR_OP_SQRT:
            return "sqrt";
        case EIR_OP_FABS:
            return "fabs";
        case EIR_OP_FLOOR:
            return "floor";
        case EIR_OP_CEIL:
            return "ceil";
        case EIR_OP_FTRUNC:
            return "ftrunc";
        case EIR_OP_RINT:
            return "rint";
        case EIR_OP_NEARBYINT:
            return "nearbyint";
        case EIR_OP_ROUND:
            return "round";
        case EIR_OP_FMA:
            return "fma";
        case EIR_OP_COPYSIGN:
            return "copysign";
        case EIR_OP_LOAD:
            return "load";
        case EIR_OP_STORE:
            return "store";
        case EIR_OP_MEMSET:
            return "memset";
        case EIR_OP_ALLOCA:
            return "alloca";
        case EIR_OP_ICMP:
            return "icmp";
        case EIR_OP_FCMP:
            return "fcmp";
        case EIR_OP_BR:
            return "br";
        case EIR_OP_BR_COND:
            return "br_cond";
        case EIR_OP_BR_CMP:
            return "br_cmp";
        case EIR_OP_SWITCH:
            return "switch";
        case EIR_OP_RET:
            return "ret";
        case EIR_OP_UNREACHABLE:
            return "unreachable";
        case EIR_OP_TRAP:
            return "trap";
        case EIR_OP_MOV:
            return "mov";
        case EIR_OP_MOV_IMM:
            return "mov_imm";
        case EIR_OP_PCOPY:
            return "pcopy";
        case EIR_OP_CALL_MATH:
            return "call_math";
        case EIR_OP_CALL_RUNTIME:
            return "call_runtime";
        case EIR_OP_CALL_INTERNAL:
            return "call_internal";
        case EIR_OP_TAIL_CALL:
            return "tail_call";
        case EIR_OP_CALL_INDIRECT:
            return "call_indirect";
        case EIR_OP_TAIL_CALL_INDIRECT:
            return "tail_call_indirect";
        case EIR_OP_SHUFFLE:
            return "shuffle";
        case EIR_OP_INSERTELT:
            return "insertelt";
        case EIR_OP_EXTRACTELT:
            return "extractelt";
        default:
            return "?";
    }
}

/* ---- Compare predicates (u8) --------------------------------------------- */

typedef enum {
    EIR_ICMP_EQ = 0,
    EIR_ICMP_NE,
    EIR_ICMP_UGT,
    EIR_ICMP_UGE,
    EIR_ICMP_ULT,
    EIR_ICMP_ULE,
    EIR_ICMP_SGT,
    EIR_ICMP_SGE,
    EIR_ICMP_SLT,
    EIR_ICMP_SLE,

    EIR_FCMP_FALSE = 32,
    EIR_FCMP_OEQ,
    EIR_FCMP_OGT,
    EIR_FCMP_OGE,
    EIR_FCMP_OLT,
    EIR_FCMP_OLE,
    EIR_FCMP_ONE,
    EIR_FCMP_ORD,
    EIR_FCMP_UNO,
    EIR_FCMP_UEQ,
    EIR_FCMP_UGT,
    EIR_FCMP_UGE,
    EIR_FCMP_ULT,
    EIR_FCMP_ULE,
    EIR_FCMP_UNE,
    EIR_FCMP_TRUE
} EirPred;

static inline int eir_pred_is_icmp(uint8_t p) {
    return p <= EIR_ICMP_SLE;
}

static inline int eir_pred_is_fcmp(uint8_t p) {
    return p >= EIR_FCMP_FALSE && p <= EIR_FCMP_TRUE;
}

static inline const char* eir_pred_name(uint8_t p) {
    switch (p) {
        case EIR_ICMP_EQ:
            return "eq";
        case EIR_ICMP_NE:
            return "ne";
        case EIR_ICMP_UGT:
            return "ugt";
        case EIR_ICMP_UGE:
            return "uge";
        case EIR_ICMP_ULT:
            return "ult";
        case EIR_ICMP_ULE:
            return "ule";
        case EIR_ICMP_SGT:
            return "sgt";
        case EIR_ICMP_SGE:
            return "sge";
        case EIR_ICMP_SLT:
            return "slt";
        case EIR_ICMP_SLE:
            return "sle";
        case EIR_FCMP_FALSE:
            return "false";
        case EIR_FCMP_OEQ:
            return "oeq";
        case EIR_FCMP_OGT:
            return "ogt";
        case EIR_FCMP_OGE:
            return "oge";
        case EIR_FCMP_OLT:
            return "olt";
        case EIR_FCMP_OLE:
            return "ole";
        case EIR_FCMP_ONE:
            return "one";
        case EIR_FCMP_ORD:
            return "ord";
        case EIR_FCMP_UNO:
            return "uno";
        case EIR_FCMP_UEQ:
            return "ueq";
        case EIR_FCMP_UGT:
            return "ugt";
        case EIR_FCMP_UGE:
            return "uge";
        case EIR_FCMP_ULT:
            return "ult";
        case EIR_FCMP_ULE:
            return "ule";
        case EIR_FCMP_UNE:
            return "une";
        case EIR_FCMP_TRUE:
            return "true";
        default:
            return "?pred";
    }
}

/* ---- Transcendental / rounding math callees (EIR_OP_CALL_MATH) ---------- */

typedef enum {
    EIR_MATH_FLOOR = 0,
    EIR_MATH_CEIL,
    EIR_MATH_TRUNC,
    EIR_MATH_ROUND,
    EIR_MATH_NEARBYINT,
    EIR_MATH_RINT,
    EIR_MATH_FABS,
    EIR_MATH_SQRT,
    EIR_MATH_SIN,
    EIR_MATH_COS,
    EIR_MATH_EXP2,
    EIR_MATH_LOG2,
    EIR_MATH_POW,
    EIR_MATH_FMOD,
    EIR_MATH_ATAN2,
    EIR_MATH_COUNT
} EirMathCallee;

static inline unsigned eir_math_callee_arity(uint8_t c) {
    return (c == EIR_MATH_POW || c == EIR_MATH_FMOD || c == EIR_MATH_ATAN2) ? 2u : 1u;
}

static inline const char* eir_math_callee_name(uint8_t c) {
    switch (c) {
        case EIR_MATH_FLOOR:
            return "floor";
        case EIR_MATH_CEIL:
            return "ceil";
        case EIR_MATH_TRUNC:
            return "trunc";
        case EIR_MATH_ROUND:
            return "round";
        case EIR_MATH_NEARBYINT:
            return "nearbyint";
        case EIR_MATH_RINT:
            return "rint";
        case EIR_MATH_FABS:
            return "fabs";
        case EIR_MATH_SQRT:
            return "sqrt";
        case EIR_MATH_SIN:
            return "sin";
        case EIR_MATH_COS:
            return "cos";
        case EIR_MATH_EXP2:
            return "exp2";
        case EIR_MATH_LOG2:
            return "log2";
        case EIR_MATH_POW:
            return "pow";
        case EIR_MATH_FMOD:
            return "fmod";
        case EIR_MATH_ATAN2:
            return "atan2";
        default:
            return "?math";
    }
}

/* ---- Extensible runtime intrinsic callouts (EIR_OP_CALL_RUNTIME) -------- */

typedef enum {
    /* host_commit(i32 frames) -> (i32 cancelled) */
    EIR_INTRIN_HOST_COMMIT = 0,
    /* gsm_decode(ptr dst_va, ptr src_va, i32 src_bytes, i32 dst_samples) -> (i32 decoded_samples) */
    EIR_INTRIN_GSM_DECODE = 1,
    /* host_parallel_for(i32 icall_table_idx, i32 count, i32 ctx_va) -> () */
    EIR_INTRIN_HOST_PARALLEL_FOR = 2,
    EIR_INTRIN_COUNT
} EirIntrinsic;

typedef struct {
    const char* name;
    uint8_t param_count;
    uint8_t ret_count;
    EirType param_types[8];
    EirType ret_types[4];
} EirIntrinsicSig;

static inline const EirIntrinsicSig* eir_intrinsic_sig(uint64_t id) {
    static const EirIntrinsicSig k_sigs[EIR_INTRIN_COUNT] = {
        {
            "host_commit",
            1,
            1,
            { EIR_T_I32 },
            { EIR_T_I32 },
        },
        {
            "gsm_decode",
            4,
            1,
            { EIR_T_PTR, EIR_T_PTR, EIR_T_I32, EIR_T_I32 },
            { EIR_T_I32 },
        },
        {
            "host_parallel_for",
            3,
            0,
            { EIR_T_I32, EIR_T_I32, EIR_T_I32 },
            { EIR_T_VOID },
        },
    };
    if (id >= EIR_INTRIN_COUNT)
        return (const EirIntrinsicSig*)0;
    return &k_sigs[id];
}

/* Fixed worker signature required by HOST_PARALLEL_FOR: (i32 item_idx, i32 ctx_va) -> void. */
static inline int eir_sig_is_parallel_worker(uint16_t param_count, uint16_t ret_count, const uint8_t* ptypes) {
    return param_count == 2u && ret_count == 0u && ptypes[0] == EIR_T_I32 && ptypes[1] == EIR_T_I32;
}

static inline const char* eir_intrinsic_name(uint64_t id) {
    const EirIntrinsicSig* sig = eir_intrinsic_sig(id);
    return sig ? sig->name : "?intrinsic";
}

/* ---- On-disk section structures (packed, little-endian) ------------------ */

#pragma pack(push, 1)
typedef struct {
    uint8_t magic[4];           /* 'E','I','R','0' */
    uint8_t version;            /* EIR_VERSION (6) */
    uint8_t flags;              /* EIR_FLAG_* */
    uint16_t reserved;          /* must be 0 */
    uint32_t entry_func;        /* entry function index (< func_count) */
    uint32_t func_count;        /* 1..EIR_MAX_FUNCS */
    uint32_t sig_count;         /* 1..EIR_MAX_SIGS */
    uint32_t icall_table_count; /* 0..EIR_MAX_ICALL_TABLES */
    uint32_t icall_entry_count; /* 0..EIR_MAX_ICALL_ENTRIES */
    uint32_t v128_count;        /* 128-bit vector constant pool entries */
    uint32_t f64_count;         /* f64 constant pool entries */
    uint32_t f32_count;         /* f32 constant pool entries */
    uint32_t sig_types_size;    /* bytes in sig_types stream */
    uint32_t ops_size;          /* bytes in ops stream */
    uint32_t regs_size;         /* bytes in regs stream */
    uint32_t imms_size;         /* bytes in imms stream */
} EirSectionHeader;

typedef struct {
    uint8_t magic[4];           /* 'E','I','R','0' */
    uint8_t version;            /* EIR_VERSION_PACKED (7) */
    uint8_t flags;              /* EIR_WIRE_FLAGS_KNOWN */
    uint16_t reserved;          /* must be 0 */
    uint32_t entry_func;        /* entry function index (< func_count) */
    uint32_t func_count;        /* 1..EIR_MAX_FUNCS */
    uint32_t sig_count;         /* 1..EIR_MAX_SIGS */
    uint32_t icall_table_count; /* 0..EIR_MAX_ICALL_TABLES */
    uint32_t icall_entry_count; /* 0..EIR_MAX_ICALL_ENTRIES */
    uint32_t v128_count;        /* 128-bit vector constant pool entries */
    uint32_t f64_count;         /* f64 constant pool entries */
    uint32_t f32_count;         /* f32 constant pool entries */
    uint32_t sig_types_size;    /* bytes in sig_types stream */
    uint32_t ftab_size;         /* bytes in SOA uleb128 function table */
    uint32_t ops_size;          /* bytes in compact ops stream */
    uint32_t int_regs_size;     /* bytes in int_regs stream */
    uint32_t vec_regs_size;     /* bytes in vec_regs stream */
    uint32_t disp_size;         /* bytes in disp stream */
    uint32_t int_imm_size;      /* bytes in int_imm stream */
    uint32_t br_delta_size;     /* bytes in br_delta stream */
    uint32_t cidx_size;         /* bytes in cidx stream */
    uint32_t other_imm_size;    /* bytes in other_imm stream */
} EirWireHeader;

typedef struct {
    uint32_t types_off;   /* byte offset into sig_types stream */
    uint16_t param_count; /* 0..EIR_MAX_PARAMS */
    uint16_t ret_count;   /* 0..EIR_MAX_RETURNS */
} EirSigEntry;

typedef struct {
    uint32_t sig_idx;     /* index into module signature table */
    uint32_t entries_off; /* element offset into icall_entries (uint32_t[]) */
    uint32_t entry_count; /* number of function indices (>= 1) */
} EirIcallTableEntry;

typedef struct {
    uint32_t sig_idx; /* index into module signature table */
    uint32_t ops_off;
    uint32_t ops_len;
    uint32_t regs_off;
    uint32_t regs_len;
    uint32_t imms_off;
    uint32_t imms_len;
    uint32_t bb_count;  /* basic block count (1..EIR_MAX_BBS) */
    uint16_t int_slots; /* INT slots declared (0..EIR_MAX_SLOTS) */
    uint16_t vec_slots; /* VEC slots declared (0..EIR_MAX_SLOTS) */
} EirFuncEntry;
#pragma pack(pop)

/* ---- Instruction flag bits shared by encoder, validator, and engines ----- */

#define EIR_VAL_HAS_IMM 0x10u       /* FMT_VAL / FMT_CALL_MATH nsrcf: immmask byte follows */
#define EIR_VAL_NSRC_MASK 0x0Fu     /* source-operand count in nsrcf */
#define EIR_VAL_FLAG_NNAN 0x20u     /* FMT_VAL nsrcf (FMIN/FMAX): retired/inert (accepted for compat, ignored) */
#define EIR_VAL_FLAG_IN_RANGE 0x40u /* FMT_VAL nsrcf (FPTOSI/FPTOUI): LLVM-proven in-range */
#define EIR_VAL_RESERVED_MASK 0x80u

#define EIR_MEM_HAS_BASE 0x01u   /* FMT_LOAD / FMT_STORE / FMT_MEMSET flags */
#define EIR_STORE_VAL_IMM 0x02u  /* FMT_STORE flags: stored value is immediate */
#define EIR_MEM_HAS_INDEX 0x04u  /* FMT_LOAD / FMT_STORE flags: scaled INT index slot follows */
#define EIR_MEM_SCALE_SHIFT 3u   /* FMT_LOAD / FMT_STORE flags: 2-bit shift (0..3 => *1..*8) */
#define EIR_MEM_SCALE_MASK 0x18u /* FMT_LOAD / FMT_STORE flags: scale bits */
#define EIR_MEM_INBOUNDS 0x20u   /* FMT_LOAD / FMT_STORE flags: retired/inert (accepted for compat, ignored) */
#define EIR_LOAD_FLAGS_MASK (EIR_MEM_HAS_BASE | EIR_MEM_HAS_INDEX | EIR_MEM_SCALE_MASK | EIR_MEM_INBOUNDS)
#define EIR_STORE_FLAGS_MASK (EIR_LOAD_FLAGS_MASK | EIR_STORE_VAL_IMM)

#define EIR_CMP_B_IMM 0x01u     /* FMT_CMP / FMT_BR_CMP flags: RHS is immediate */
#define EIR_BRCMP_IS_FCMP 0x10u /* FMT_BR_CMP types byte: fused compare is fcmp */

#define EIR_RET_HAS_IMM 0x01u  /* FMT_RET flags: immmask bytes follow */
#define EIR_PCOPY_IS_IMM 0x10u /* FMT_PCOPY per-move descriptor: source is immediate */
#define EIR_CALL_HAS_IMM 0x01u /* FMT_CALL_{INTERNAL,INDIRECT,RUNTIME} / TAIL_CALL* flags */

/* FMT_SHUFFLE flags: supports single/dual register or v128 constant sources. */
#define EIR_SHUF_HAS_SRC1 0x01u /* second source vector is present */
#define EIR_SHUF_SRC0_IMM 0x02u /* src0 is a v128 constant-pool index */
#define EIR_SHUF_SRC1_IMM 0x04u /* src1 is a v128 constant-pool index (requires HAS_SRC1) */
#define EIR_SHUF_UNDEF 0xFFu    /* per-lane mask sentinel for undef/poison lane */

/* FMT_INSERTELT flags: BASE_IMM, BASE_ZERO, BASE_POISON are mutually exclusive. */
#define EIR_INS_BASE_IMM 0x01u    /* base vector is a v128 constant-pool index */
#define EIR_INS_ELT_IMM 0x02u     /* inserted scalar element is an immediate */
#define EIR_INS_BASE_ZERO 0x04u   /* base vector is all-zeros (register-direct zero base) */
#define EIR_INS_BASE_POISON 0x08u /* base vector is undef/poison (register-direct lane-0) */

#ifdef __cplusplus
}
#endif
