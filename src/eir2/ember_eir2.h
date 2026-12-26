#pragma once

/*
 * ember_eir2.h — shared wire-format specification for Ember IR v2 (EIR2_VERSION = 6).
 *
 * Single source of truth for the EIR v2 wire format: section header, signature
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

#define EIR2_MAGIC0 'E'
#define EIR2_MAGIC1 'I'
#define EIR2_MAGIC2 'R'
#define EIR2_MAGIC3 '0'

/* Version-bumped from legacy EIR v5 (EIR_VERSION = 5) so EIR v2 can coexist
 * side-by-side until cutover. Version 7 is the packed v7 wire format
 * (semantic imms split, int/vec regs split + optional MTF, SOA uleb128 ftab,
 * compact ops descriptors, optional per-base disp delta); unpacked to canonical
 * v6 at load time by tools/ember_eir2_wire_unpack.c. */
#define EIR2_VERSION 6u
#define EIR2_VERSION_PACKED 7u

/* Module flags (Eir2SectionHeader.flags / Eir2WireHeader.flags). */
#define EIR2_FLAG_FTZ 0x01u /* enable FTZ/DAZ (x64 MXCSR, a64 FPCR.FZ) around render */
#define EIR2_FLAG_RZ 0x02u  /* enable round-toward-zero (x64 MXCSR.RC=3, a64 FPCR.RMode=3) around render */
#define EIR2_FLAGS_KNOWN (EIR2_FLAG_FTZ | EIR2_FLAG_RZ)

/* Packed wire-format-only flags (Eir2WireHeader.flags bits 2..3; stripped on unpack). */
#define EIR2_WIRE_FLAG_REG_MTF 0x04u    /* per-function MTF on int_regs and vec_regs */
#define EIR2_WIRE_FLAG_DISP_DELTA 0x08u /* per-function per-base delta on disp stream */
#define EIR2_WIRE_FLAGS_KNOWN (EIR2_FLAGS_KNOWN | EIR2_WIRE_FLAG_REG_MTF | EIR2_WIRE_FLAG_DISP_DELTA)

/* ---- Generous validator caps (ADR 0006 + ADR 0008) ----------------------- */

#define EIR2_MAX_SLOTS 4096u                       /* max int_slots or vec_slots per function */
#define EIR2_MAX_PARAMS 64u                        /* max parameters per signature / function */
#define EIR2_MAX_RETURNS 16u                       /* max return values per signature / function */
#define EIR2_MAX_FUNCS 65536u                      /* max functions per module */
#define EIR2_MAX_SIGS 65536u                       /* max signatures per module */
#define EIR2_MAX_ICALL_TABLES 4096u                /* max indirect-call tables per module */
#define EIR2_MAX_ICALL_ENTRIES 65536u              /* max total entries across all icall tables */
#define EIR2_MAX_BBS 131072u                       /* max basic blocks per function */
#define EIR2_MAX_OP_SRCS 15u                       /* max source operands in FMT_VAL (4-bit nsrc) */
#define EIR2_MAX_PCOPY_MOVES 4096u                 /* max parallel moves in one PCOPY bundle */
#define EIR2_MAX_MEMSET_LEN ((uint64_t)2 << 30)    /* 2 GiB: any u32 start + len < 6 GiB top guard */
#define EIR2_MAX_ALLOCA_SIZE ((uint64_t)1 << 20)   /* 1 MiB per-frame alloca arena */
#define EIR2_MAX_ALLOCA_ALIGN 4096u                /* max power-of-two alloca alignment */
#define EIR2_MAX_PAYLOAD_SIZE ((uint64_t)64 << 20) /* 64 MiB decompressed payload cap */
#define EIR2_MAX_HOST_COMMIT_FRAMES (1u << 20)     /* max frames accepted in one HOST_COMMIT(frames) call */
#define EIR2_MAX_PARALLEL_FOR_COUNT (1u << 20)     /* max items accepted in one HOST_PARALLEL_FOR call */

/* regs-stream escape byte: 0..254 encode directly in 1 byte; 0xFF is followed
 * by a canonical uleb128 slot index in [255, EIR2_MAX_SLOTS - 1]. */
#define EIR2_SLOT_ESCAPE 0xFFu

/* Live-register masks cover slots 0..63 per class; slots >= 64 are guaranteed
 * frame-backed on every target ISA and preserved across calls automatically. */
#define EIR2_LIVE_MASK_BITS 64u

/* ---- Value types (4-bit; packed two-per-byte in `types` fields) ---------- */

typedef enum {
    EIR2_T_VOID = 0,
    EIR2_T_I1 = 1,
    EIR2_T_I8 = 2,
    EIR2_T_I16 = 3,
    EIR2_T_I32 = 4,
    EIR2_T_I64 = 5,
    EIR2_T_F32 = 6,
    EIR2_T_F64 = 7,
    EIR2_T_PTR = 8,    /* 32-bit guest virtual address (INT class) */
    EIR2_T_V2F64 = 9,  /* 128-bit 2x f64 (VEC class) */
    EIR2_T_V4F32 = 10, /* 128-bit 4x f32 (VEC class) */
    EIR2_T_V2I64 = 11, /* 128-bit 2x i64 / 2-lane compare mask (VEC class) */
    EIR2_T_V4I32 = 12, /* 128-bit 4x i32 / 4-lane compare mask (VEC class) */
    EIR2_T_V2F32 = 13, /* 64-bit half-vector 2x f32 staging type (VEC class) */
    EIR2_T_COUNT
} Eir2Type;

typedef enum { EIR2_RC_NONE = 0, EIR2_RC_INT = 1, EIR2_RC_VEC = 2 } Eir2RegClass;

static inline Eir2RegClass eir2_type_class(Eir2Type t) {
    switch (t) {
        case EIR2_T_I1:
        case EIR2_T_I8:
        case EIR2_T_I16:
        case EIR2_T_I32:
        case EIR2_T_I64:
        case EIR2_T_PTR:
            return EIR2_RC_INT;
        case EIR2_T_F32:
        case EIR2_T_F64:
        case EIR2_T_V2F64:
        case EIR2_T_V4F32:
        case EIR2_T_V2I64:
        case EIR2_T_V4I32:
        case EIR2_T_V2F32:
            return EIR2_RC_VEC;
        default:
            return EIR2_RC_NONE;
    }
}

static inline int eir2_type_is_valid_value(Eir2Type t) {
    return t > EIR2_T_VOID && t < EIR2_T_COUNT;
}

static inline int eir2_type_is_vec(Eir2Type t) {
    return t == EIR2_T_V2F64 || t == EIR2_T_V4F32 || t == EIR2_T_V2I64 || t == EIR2_T_V4I32 || t == EIR2_T_V2F32;
}

static inline int eir2_type_is_fp_scalar(Eir2Type t) {
    return t == EIR2_T_F32 || t == EIR2_T_F64;
}

static inline int eir2_type_is_fp_or_fvec(Eir2Type t) {
    return t == EIR2_T_F32 || t == EIR2_T_F64 || t == EIR2_T_V2F64 || t == EIR2_T_V4F32 || t == EIR2_T_V2F32;
}

static inline int eir2_type_is_int_scalar(Eir2Type t) {
    return t == EIR2_T_I1 || t == EIR2_T_I8 || t == EIR2_T_I16 || t == EIR2_T_I32 || t == EIR2_T_I64;
}

static inline int eir2_type_is_int_or_ivec(Eir2Type t) {
    return eir2_type_class(t) == EIR2_RC_INT || t == EIR2_T_V2I64 || t == EIR2_T_V4I32;
}

static inline unsigned eir2_vec_lanes(Eir2Type t) {
    switch (t) {
        case EIR2_T_V2F64:
        case EIR2_T_V2I64:
        case EIR2_T_V2F32:
            return 2u;
        case EIR2_T_V4F32:
        case EIR2_T_V4I32:
            return 4u;
        default:
            return 0u;
    }
}

static inline Eir2Type eir2_vec_elem(Eir2Type t) {
    switch (t) {
        case EIR2_T_V2F64:
            return EIR2_T_F64;
        case EIR2_T_V4F32:
        case EIR2_T_V2F32:
            return EIR2_T_F32;
        case EIR2_T_V2I64:
            return EIR2_T_I64;
        case EIR2_T_V4I32:
            return EIR2_T_I32;
        default:
            return EIR2_T_VOID;
    }
}

static inline unsigned eir2_type_bits(Eir2Type t) {
    switch (t) {
        case EIR2_T_I1:
            return 1u;
        case EIR2_T_I8:
            return 8u;
        case EIR2_T_I16:
            return 16u;
        case EIR2_T_I32:
        case EIR2_T_F32:
        case EIR2_T_PTR:
            return 32u;
        case EIR2_T_I64:
        case EIR2_T_F64:
        case EIR2_T_V2F32:
            return 64u;
        case EIR2_T_V2F64:
        case EIR2_T_V4F32:
        case EIR2_T_V2I64:
        case EIR2_T_V4I32:
            return 128u;
        default:
            return 0u;
    }
}

static inline const char* eir2_type_name(Eir2Type t) {
    switch (t) {
        case EIR2_T_VOID:
            return "void";
        case EIR2_T_I1:
            return "i1";
        case EIR2_T_I8:
            return "i8";
        case EIR2_T_I16:
            return "i16";
        case EIR2_T_I32:
            return "i32";
        case EIR2_T_I64:
            return "i64";
        case EIR2_T_F32:
            return "f32";
        case EIR2_T_F64:
            return "f64";
        case EIR2_T_PTR:
            return "ptr";
        case EIR2_T_V2F64:
            return "v2f64";
        case EIR2_T_V4F32:
            return "v4f32";
        case EIR2_T_V2I64:
            return "v2i64";
        case EIR2_T_V4I32:
            return "v4i32";
        case EIR2_T_V2F32:
            return "v2f32";
        default:
            return "?";
    }
}

/* ---- Opcodes (u8) -------------------------------------------------------- */

typedef enum {
    /* Value-producing generic ops (EIR2_FMT_VAL). */
    EIR2_OP_ADD = 0,
    EIR2_OP_SUB,
    EIR2_OP_MUL,
    EIR2_OP_AND,
    EIR2_OP_OR,
    EIR2_OP_XOR,
    EIR2_OP_SHL,
    EIR2_OP_LSHR,
    EIR2_OP_ASHR,
    EIR2_OP_FADD,
    EIR2_OP_FSUB,
    EIR2_OP_FMUL,
    EIR2_OP_FDIV,
    EIR2_OP_FNEG,
    EIR2_OP_FMIN,
    EIR2_OP_FMAX,
    EIR2_OP_SELECT,
    EIR2_OP_SEXT,
    EIR2_OP_ZEXT,
    EIR2_OP_TRUNC,
    EIR2_OP_FPEXT,
    EIR2_OP_FPTRUNC,
    EIR2_OP_SITOFP,
    EIR2_OP_UITOFP,
    EIR2_OP_FPTOSI,
    EIR2_OP_FPTOUI,
    EIR2_OP_BITCAST,
    EIR2_OP_PTRTOINT,
    EIR2_OP_INTTOPTR,
    EIR2_OP_GEP,
    EIR2_OP_FSHL,
    EIR2_OP_FSHR,
    EIR2_OP_UDIV,
    EIR2_OP_SDIV,
    EIR2_OP_UREM,
    EIR2_OP_SREM,
    EIR2_OP_SQRT,
    EIR2_OP_FABS,
    EIR2_OP_FLOOR,
    EIR2_OP_CEIL,
    EIR2_OP_FTRUNC,
    EIR2_OP_RINT,
    EIR2_OP_NEARBYINT,
    EIR2_OP_ROUND,
    EIR2_OP_FMA,
    EIR2_OP_COPYSIGN,

    /* Memory (EIR2_FMT_LOAD / EIR2_FMT_STORE / EIR2_FMT_MEMSET / EIR2_FMT_ALLOCA). */
    EIR2_OP_LOAD,
    EIR2_OP_STORE,
    EIR2_OP_MEMSET,
    EIR2_OP_ALLOCA,

    /* Compare producing i1 or vector lane mask (EIR2_FMT_CMP). */
    EIR2_OP_ICMP,
    EIR2_OP_FCMP,

    /* Control-flow terminators. */
    EIR2_OP_BR,          /* EIR2_FMT_BR */
    EIR2_OP_BR_COND,     /* EIR2_FMT_BR_COND */
    EIR2_OP_BR_CMP,      /* EIR2_FMT_BR_CMP */
    EIR2_OP_SWITCH,      /* EIR2_FMT_SWITCH */
    EIR2_OP_RET,         /* EIR2_FMT_RET */
    EIR2_OP_UNREACHABLE, /* EIR2_FMT_NULLARY */
    EIR2_OP_TRAP,        /* EIR2_FMT_NULLARY */

    /* Moves & atomic spillable PHI parallel copy. */
    EIR2_OP_MOV,     /* EIR2_FMT_MOV */
    EIR2_OP_MOV_IMM, /* EIR2_FMT_MOV_IMM */
    EIR2_OP_PCOPY,   /* EIR2_FMT_PCOPY */

    /* Calls (all non-tail calls carry live-register masks). */
    EIR2_OP_CALL_MATH,          /* EIR2_FMT_CALL_MATH */
    EIR2_OP_CALL_RUNTIME,       /* EIR2_FMT_CALL_RUNTIME */
    EIR2_OP_CALL_INTERNAL,      /* EIR2_FMT_CALL_INTERNAL */
    EIR2_OP_TAIL_CALL,          /* EIR2_FMT_TAIL_CALL (terminator) */
    EIR2_OP_CALL_INDIRECT,      /* EIR2_FMT_CALL_INDIRECT */
    EIR2_OP_TAIL_CALL_INDIRECT, /* EIR2_FMT_TAIL_CALL_INDIRECT (terminator) */

    /* 128-bit SIMD & scalar lane/shuffle primitives. */
    EIR2_OP_SHUFFLE,    /* EIR2_FMT_SHUFFLE */
    EIR2_OP_INSERTELT,  /* EIR2_FMT_INSERTELT */
    EIR2_OP_EXTRACTELT, /* EIR2_FMT_EXTRACTELT */

    EIR2_OP_COUNT
} Eir2Op;

typedef enum {
    EIR2_FMT_VAL,
    EIR2_FMT_LOAD,
    EIR2_FMT_STORE,
    EIR2_FMT_MEMSET,
    EIR2_FMT_ALLOCA,
    EIR2_FMT_CMP,
    EIR2_FMT_BR,
    EIR2_FMT_BR_COND,
    EIR2_FMT_BR_CMP,
    EIR2_FMT_SWITCH,
    EIR2_FMT_RET,
    EIR2_FMT_NULLARY,
    EIR2_FMT_MOV,
    EIR2_FMT_MOV_IMM,
    EIR2_FMT_PCOPY,
    EIR2_FMT_CALL_MATH,
    EIR2_FMT_CALL_RUNTIME,
    EIR2_FMT_CALL_INTERNAL,
    EIR2_FMT_TAIL_CALL,
    EIR2_FMT_CALL_INDIRECT,
    EIR2_FMT_TAIL_CALL_INDIRECT,
    EIR2_FMT_SHUFFLE,
    EIR2_FMT_INSERTELT,
    EIR2_FMT_EXTRACTELT
} Eir2Fmt;

static inline int eir2_op_is_terminator(Eir2Op op) {
    return op == EIR2_OP_BR || op == EIR2_OP_BR_COND || op == EIR2_OP_BR_CMP || op == EIR2_OP_SWITCH
           || op == EIR2_OP_RET || op == EIR2_OP_UNREACHABLE || op == EIR2_OP_TRAP || op == EIR2_OP_TAIL_CALL
           || op == EIR2_OP_TAIL_CALL_INDIRECT;
}

static inline int eir2_op_is_unary_fp_math(Eir2Op op) {
    return op >= EIR2_OP_SQRT && op <= EIR2_OP_ROUND;
}

static inline int eir2_op_is_cast(Eir2Op op) {
    return op == EIR2_OP_SEXT || op == EIR2_OP_ZEXT || op == EIR2_OP_TRUNC || op == EIR2_OP_FPEXT
           || op == EIR2_OP_FPTRUNC || op == EIR2_OP_SITOFP || op == EIR2_OP_UITOFP || op == EIR2_OP_FPTOSI
           || op == EIR2_OP_FPTOUI || op == EIR2_OP_BITCAST || op == EIR2_OP_PTRTOINT || op == EIR2_OP_INTTOPTR;
}

/* Register class of source operand `src_idx` of an EIR2_FMT_VAL instruction.
 * Casts are checked BEFORE `eir2_type_is_vec(rty)` so cross-class casts such as
 * `bitcast i64 -> v2f32` classify their source from `aux` (INT), not `rty` (VEC). */
static inline Eir2RegClass eir2_val_src_class(Eir2Op op, Eir2Type rty, Eir2Type aux, unsigned src_idx) {
    if (eir2_op_is_cast(op))
        return eir2_type_class(aux);
    if (eir2_type_is_vec(rty))
        return EIR2_RC_VEC;
    if ((op == EIR2_OP_SELECT && src_idx == 0) || op == EIR2_OP_GEP)
        return EIR2_RC_INT;
    return eir2_type_class(rty);
}

static inline Eir2Fmt eir2_op_fmt(Eir2Op op) {
    switch (op) {
        case EIR2_OP_LOAD:
            return EIR2_FMT_LOAD;
        case EIR2_OP_STORE:
            return EIR2_FMT_STORE;
        case EIR2_OP_MEMSET:
            return EIR2_FMT_MEMSET;
        case EIR2_OP_ALLOCA:
            return EIR2_FMT_ALLOCA;
        case EIR2_OP_ICMP:
        case EIR2_OP_FCMP:
            return EIR2_FMT_CMP;
        case EIR2_OP_BR:
            return EIR2_FMT_BR;
        case EIR2_OP_BR_COND:
            return EIR2_FMT_BR_COND;
        case EIR2_OP_BR_CMP:
            return EIR2_FMT_BR_CMP;
        case EIR2_OP_SWITCH:
            return EIR2_FMT_SWITCH;
        case EIR2_OP_RET:
            return EIR2_FMT_RET;
        case EIR2_OP_UNREACHABLE:
        case EIR2_OP_TRAP:
            return EIR2_FMT_NULLARY;
        case EIR2_OP_MOV:
            return EIR2_FMT_MOV;
        case EIR2_OP_MOV_IMM:
            return EIR2_FMT_MOV_IMM;
        case EIR2_OP_PCOPY:
            return EIR2_FMT_PCOPY;
        case EIR2_OP_CALL_MATH:
            return EIR2_FMT_CALL_MATH;
        case EIR2_OP_CALL_RUNTIME:
            return EIR2_FMT_CALL_RUNTIME;
        case EIR2_OP_CALL_INTERNAL:
            return EIR2_FMT_CALL_INTERNAL;
        case EIR2_OP_TAIL_CALL:
            return EIR2_FMT_TAIL_CALL;
        case EIR2_OP_CALL_INDIRECT:
            return EIR2_FMT_CALL_INDIRECT;
        case EIR2_OP_TAIL_CALL_INDIRECT:
            return EIR2_FMT_TAIL_CALL_INDIRECT;
        case EIR2_OP_SHUFFLE:
            return EIR2_FMT_SHUFFLE;
        case EIR2_OP_INSERTELT:
            return EIR2_FMT_INSERTELT;
        case EIR2_OP_EXTRACTELT:
            return EIR2_FMT_EXTRACTELT;
        default:
            return EIR2_FMT_VAL;
    }
}

static inline const char* eir2_op_name(Eir2Op op) {
    switch (op) {
        case EIR2_OP_ADD:
            return "add";
        case EIR2_OP_SUB:
            return "sub";
        case EIR2_OP_MUL:
            return "mul";
        case EIR2_OP_AND:
            return "and";
        case EIR2_OP_OR:
            return "or";
        case EIR2_OP_XOR:
            return "xor";
        case EIR2_OP_SHL:
            return "shl";
        case EIR2_OP_LSHR:
            return "lshr";
        case EIR2_OP_ASHR:
            return "ashr";
        case EIR2_OP_FADD:
            return "fadd";
        case EIR2_OP_FSUB:
            return "fsub";
        case EIR2_OP_FMUL:
            return "fmul";
        case EIR2_OP_FDIV:
            return "fdiv";
        case EIR2_OP_FNEG:
            return "fneg";
        case EIR2_OP_FMIN:
            return "fmin";
        case EIR2_OP_FMAX:
            return "fmax";
        case EIR2_OP_SELECT:
            return "select";
        case EIR2_OP_SEXT:
            return "sext";
        case EIR2_OP_ZEXT:
            return "zext";
        case EIR2_OP_TRUNC:
            return "trunc";
        case EIR2_OP_FPEXT:
            return "fpext";
        case EIR2_OP_FPTRUNC:
            return "fptrunc";
        case EIR2_OP_SITOFP:
            return "sitofp";
        case EIR2_OP_UITOFP:
            return "uitofp";
        case EIR2_OP_FPTOSI:
            return "fptosi";
        case EIR2_OP_FPTOUI:
            return "fptoui";
        case EIR2_OP_BITCAST:
            return "bitcast";
        case EIR2_OP_PTRTOINT:
            return "ptrtoint";
        case EIR2_OP_INTTOPTR:
            return "inttoptr";
        case EIR2_OP_GEP:
            return "gep";
        case EIR2_OP_FSHL:
            return "fshl";
        case EIR2_OP_FSHR:
            return "fshr";
        case EIR2_OP_UDIV:
            return "udiv";
        case EIR2_OP_SDIV:
            return "sdiv";
        case EIR2_OP_UREM:
            return "urem";
        case EIR2_OP_SREM:
            return "srem";
        case EIR2_OP_SQRT:
            return "sqrt";
        case EIR2_OP_FABS:
            return "fabs";
        case EIR2_OP_FLOOR:
            return "floor";
        case EIR2_OP_CEIL:
            return "ceil";
        case EIR2_OP_FTRUNC:
            return "ftrunc";
        case EIR2_OP_RINT:
            return "rint";
        case EIR2_OP_NEARBYINT:
            return "nearbyint";
        case EIR2_OP_ROUND:
            return "round";
        case EIR2_OP_FMA:
            return "fma";
        case EIR2_OP_COPYSIGN:
            return "copysign";
        case EIR2_OP_LOAD:
            return "load";
        case EIR2_OP_STORE:
            return "store";
        case EIR2_OP_MEMSET:
            return "memset";
        case EIR2_OP_ALLOCA:
            return "alloca";
        case EIR2_OP_ICMP:
            return "icmp";
        case EIR2_OP_FCMP:
            return "fcmp";
        case EIR2_OP_BR:
            return "br";
        case EIR2_OP_BR_COND:
            return "br_cond";
        case EIR2_OP_BR_CMP:
            return "br_cmp";
        case EIR2_OP_SWITCH:
            return "switch";
        case EIR2_OP_RET:
            return "ret";
        case EIR2_OP_UNREACHABLE:
            return "unreachable";
        case EIR2_OP_TRAP:
            return "trap";
        case EIR2_OP_MOV:
            return "mov";
        case EIR2_OP_MOV_IMM:
            return "mov_imm";
        case EIR2_OP_PCOPY:
            return "pcopy";
        case EIR2_OP_CALL_MATH:
            return "call_math";
        case EIR2_OP_CALL_RUNTIME:
            return "call_runtime";
        case EIR2_OP_CALL_INTERNAL:
            return "call_internal";
        case EIR2_OP_TAIL_CALL:
            return "tail_call";
        case EIR2_OP_CALL_INDIRECT:
            return "call_indirect";
        case EIR2_OP_TAIL_CALL_INDIRECT:
            return "tail_call_indirect";
        case EIR2_OP_SHUFFLE:
            return "shuffle";
        case EIR2_OP_INSERTELT:
            return "insertelt";
        case EIR2_OP_EXTRACTELT:
            return "extractelt";
        default:
            return "?";
    }
}

/* ---- Compare predicates (u8) --------------------------------------------- */

typedef enum {
    EIR2_ICMP_EQ = 0,
    EIR2_ICMP_NE,
    EIR2_ICMP_UGT,
    EIR2_ICMP_UGE,
    EIR2_ICMP_ULT,
    EIR2_ICMP_ULE,
    EIR2_ICMP_SGT,
    EIR2_ICMP_SGE,
    EIR2_ICMP_SLT,
    EIR2_ICMP_SLE,

    EIR2_FCMP_FALSE = 32,
    EIR2_FCMP_OEQ,
    EIR2_FCMP_OGT,
    EIR2_FCMP_OGE,
    EIR2_FCMP_OLT,
    EIR2_FCMP_OLE,
    EIR2_FCMP_ONE,
    EIR2_FCMP_ORD,
    EIR2_FCMP_UNO,
    EIR2_FCMP_UEQ,
    EIR2_FCMP_UGT,
    EIR2_FCMP_UGE,
    EIR2_FCMP_ULT,
    EIR2_FCMP_ULE,
    EIR2_FCMP_UNE,
    EIR2_FCMP_TRUE
} Eir2Pred;

static inline int eir2_pred_is_icmp(uint8_t p) {
    return p <= EIR2_ICMP_SLE;
}

static inline int eir2_pred_is_fcmp(uint8_t p) {
    return p >= EIR2_FCMP_FALSE && p <= EIR2_FCMP_TRUE;
}

static inline const char* eir2_pred_name(uint8_t p) {
    switch (p) {
        case EIR2_ICMP_EQ:
            return "eq";
        case EIR2_ICMP_NE:
            return "ne";
        case EIR2_ICMP_UGT:
            return "ugt";
        case EIR2_ICMP_UGE:
            return "uge";
        case EIR2_ICMP_ULT:
            return "ult";
        case EIR2_ICMP_ULE:
            return "ule";
        case EIR2_ICMP_SGT:
            return "sgt";
        case EIR2_ICMP_SGE:
            return "sge";
        case EIR2_ICMP_SLT:
            return "slt";
        case EIR2_ICMP_SLE:
            return "sle";
        case EIR2_FCMP_FALSE:
            return "false";
        case EIR2_FCMP_OEQ:
            return "oeq";
        case EIR2_FCMP_OGT:
            return "ogt";
        case EIR2_FCMP_OGE:
            return "oge";
        case EIR2_FCMP_OLT:
            return "olt";
        case EIR2_FCMP_OLE:
            return "ole";
        case EIR2_FCMP_ONE:
            return "one";
        case EIR2_FCMP_ORD:
            return "ord";
        case EIR2_FCMP_UNO:
            return "uno";
        case EIR2_FCMP_UEQ:
            return "ueq";
        case EIR2_FCMP_UGT:
            return "ugt";
        case EIR2_FCMP_UGE:
            return "uge";
        case EIR2_FCMP_ULT:
            return "ult";
        case EIR2_FCMP_ULE:
            return "ule";
        case EIR2_FCMP_UNE:
            return "une";
        case EIR2_FCMP_TRUE:
            return "true";
        default:
            return "?pred";
    }
}

/* ---- Transcendental / rounding math callees (EIR2_OP_CALL_MATH) ---------- */

typedef enum {
    EIR2_MATH_FLOOR = 0,
    EIR2_MATH_CEIL,
    EIR2_MATH_TRUNC,
    EIR2_MATH_ROUND,
    EIR2_MATH_NEARBYINT,
    EIR2_MATH_RINT,
    EIR2_MATH_FABS,
    EIR2_MATH_SQRT,
    EIR2_MATH_SIN,
    EIR2_MATH_COS,
    EIR2_MATH_EXP2,
    EIR2_MATH_LOG2,
    EIR2_MATH_POW,
    EIR2_MATH_FMOD,
    EIR2_MATH_ATAN2,
    EIR2_MATH_COUNT
} Eir2MathCallee;

static inline unsigned eir2_math_callee_arity(uint8_t c) {
    return (c == EIR2_MATH_POW || c == EIR2_MATH_FMOD || c == EIR2_MATH_ATAN2) ? 2u : 1u;
}

static inline const char* eir2_math_callee_name(uint8_t c) {
    switch (c) {
        case EIR2_MATH_FLOOR:
            return "floor";
        case EIR2_MATH_CEIL:
            return "ceil";
        case EIR2_MATH_TRUNC:
            return "trunc";
        case EIR2_MATH_ROUND:
            return "round";
        case EIR2_MATH_NEARBYINT:
            return "nearbyint";
        case EIR2_MATH_RINT:
            return "rint";
        case EIR2_MATH_FABS:
            return "fabs";
        case EIR2_MATH_SQRT:
            return "sqrt";
        case EIR2_MATH_SIN:
            return "sin";
        case EIR2_MATH_COS:
            return "cos";
        case EIR2_MATH_EXP2:
            return "exp2";
        case EIR2_MATH_LOG2:
            return "log2";
        case EIR2_MATH_POW:
            return "pow";
        case EIR2_MATH_FMOD:
            return "fmod";
        case EIR2_MATH_ATAN2:
            return "atan2";
        default:
            return "?math";
    }
}

/* ---- Extensible runtime intrinsic callouts (EIR2_OP_CALL_RUNTIME) -------- */

typedef enum {
    /* host_commit(i32 frames) -> (i32 cancelled) */
    EIR2_INTRIN_HOST_COMMIT = 0,
    /* gsm_decode(ptr dst_va, ptr src_va, i32 src_bytes, i32 dst_samples) -> (i32 decoded_samples) */
    EIR2_INTRIN_GSM_DECODE = 1,
    /* host_parallel_for(i32 icall_table_idx, i32 count, i32 ctx_va) -> () */
    EIR2_INTRIN_HOST_PARALLEL_FOR = 2,
    EIR2_INTRIN_COUNT
} Eir2Intrinsic;

typedef struct {
    const char* name;
    uint8_t param_count;
    uint8_t ret_count;
    Eir2Type param_types[8];
    Eir2Type ret_types[4];
} Eir2IntrinsicSig;

static inline const Eir2IntrinsicSig* eir2_intrinsic_sig(uint64_t id) {
    static const Eir2IntrinsicSig k_sigs[EIR2_INTRIN_COUNT] = {
        {
            "host_commit",
            1,
            1,
            { EIR2_T_I32 },
            { EIR2_T_I32 },
        },
        {
            "gsm_decode",
            4,
            1,
            { EIR2_T_PTR, EIR2_T_PTR, EIR2_T_I32, EIR2_T_I32 },
            { EIR2_T_I32 },
        },
        {
            "host_parallel_for",
            3,
            0,
            { EIR2_T_I32, EIR2_T_I32, EIR2_T_I32 },
            { EIR2_T_VOID },
        },
    };
    if (id >= EIR2_INTRIN_COUNT)
        return (const Eir2IntrinsicSig*)0;
    return &k_sigs[id];
}

/* Fixed worker signature required by HOST_PARALLEL_FOR: (i32 item_idx, i32 ctx_va) -> void. */
static inline int eir2_sig_is_parallel_worker(uint16_t param_count, uint16_t ret_count, const uint8_t* ptypes) {
    return param_count == 2u && ret_count == 0u && ptypes[0] == EIR2_T_I32 && ptypes[1] == EIR2_T_I32;
}

static inline const char* eir2_intrinsic_name(uint64_t id) {
    const Eir2IntrinsicSig* sig = eir2_intrinsic_sig(id);
    return sig ? sig->name : "?intrinsic";
}

/* ---- On-disk section structures (packed, little-endian) ------------------ */

#pragma pack(push, 1)
typedef struct {
    uint8_t magic[4];           /* 'E','I','R','0' */
    uint8_t version;            /* EIR2_VERSION (6) */
    uint8_t flags;              /* EIR2_FLAG_* */
    uint16_t reserved;          /* must be 0 */
    uint32_t entry_func;        /* entry function index (< func_count) */
    uint32_t func_count;        /* 1..EIR2_MAX_FUNCS */
    uint32_t sig_count;         /* 1..EIR2_MAX_SIGS */
    uint32_t icall_table_count; /* 0..EIR2_MAX_ICALL_TABLES */
    uint32_t icall_entry_count; /* 0..EIR2_MAX_ICALL_ENTRIES */
    uint32_t v128_count;        /* 128-bit vector constant pool entries */
    uint32_t f64_count;         /* f64 constant pool entries */
    uint32_t f32_count;         /* f32 constant pool entries */
    uint32_t sig_types_size;    /* bytes in sig_types stream */
    uint32_t ops_size;          /* bytes in ops stream */
    uint32_t regs_size;         /* bytes in regs stream */
    uint32_t imms_size;         /* bytes in imms stream */
} Eir2SectionHeader;

typedef struct {
    uint8_t magic[4];           /* 'E','I','R','0' */
    uint8_t version;            /* EIR2_VERSION_PACKED (7) */
    uint8_t flags;              /* EIR2_WIRE_FLAGS_KNOWN */
    uint16_t reserved;          /* must be 0 */
    uint32_t entry_func;        /* entry function index (< func_count) */
    uint32_t func_count;        /* 1..EIR2_MAX_FUNCS */
    uint32_t sig_count;         /* 1..EIR2_MAX_SIGS */
    uint32_t icall_table_count; /* 0..EIR2_MAX_ICALL_TABLES */
    uint32_t icall_entry_count; /* 0..EIR2_MAX_ICALL_ENTRIES */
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
} Eir2WireHeader;

typedef struct {
    uint32_t types_off;   /* byte offset into sig_types stream */
    uint16_t param_count; /* 0..EIR2_MAX_PARAMS */
    uint16_t ret_count;   /* 0..EIR2_MAX_RETURNS */
} Eir2SigEntry;

typedef struct {
    uint32_t sig_idx;     /* index into module signature table */
    uint32_t entries_off; /* element offset into icall_entries (uint32_t[]) */
    uint32_t entry_count; /* number of function indices (>= 1) */
} Eir2IcallTableEntry;

typedef struct {
    uint32_t sig_idx; /* index into module signature table */
    uint32_t ops_off;
    uint32_t ops_len;
    uint32_t regs_off;
    uint32_t regs_len;
    uint32_t imms_off;
    uint32_t imms_len;
    uint32_t bb_count;  /* basic block count (1..EIR2_MAX_BBS) */
    uint16_t int_slots; /* INT slots declared (0..EIR2_MAX_SLOTS) */
    uint16_t vec_slots; /* VEC slots declared (0..EIR2_MAX_SLOTS) */
} Eir2FuncEntry;
#pragma pack(pop)

/* ---- Instruction flag bits shared by encoder, validator, and engines ----- */

#define EIR2_VAL_HAS_IMM 0x10u       /* FMT_VAL / FMT_CALL_MATH nsrcf: immmask byte follows */
#define EIR2_VAL_NSRC_MASK 0x0Fu     /* source-operand count in nsrcf */
#define EIR2_VAL_FLAG_NNAN 0x20u     /* FMT_VAL nsrcf (FMIN/FMAX): retired/inert (accepted for compat, ignored) */
#define EIR2_VAL_FLAG_IN_RANGE 0x40u /* FMT_VAL nsrcf (FPTOSI/FPTOUI): LLVM-proven in-range */
#define EIR2_VAL_RESERVED_MASK 0x80u

#define EIR2_MEM_HAS_BASE 0x01u   /* FMT_LOAD / FMT_STORE / FMT_MEMSET flags */
#define EIR2_STORE_VAL_IMM 0x02u  /* FMT_STORE flags: stored value is immediate */
#define EIR2_MEM_HAS_INDEX 0x04u  /* FMT_LOAD / FMT_STORE flags: scaled INT index slot follows */
#define EIR2_MEM_SCALE_SHIFT 3u   /* FMT_LOAD / FMT_STORE flags: 2-bit shift (0..3 => *1..*8) */
#define EIR2_MEM_SCALE_MASK 0x18u /* FMT_LOAD / FMT_STORE flags: scale bits */
#define EIR2_MEM_INBOUNDS 0x20u   /* FMT_LOAD / FMT_STORE flags: retired/inert (accepted for compat, ignored) */
#define EIR2_LOAD_FLAGS_MASK (EIR2_MEM_HAS_BASE | EIR2_MEM_HAS_INDEX | EIR2_MEM_SCALE_MASK | EIR2_MEM_INBOUNDS)
#define EIR2_STORE_FLAGS_MASK (EIR2_LOAD_FLAGS_MASK | EIR2_STORE_VAL_IMM)

#define EIR2_CMP_B_IMM 0x01u     /* FMT_CMP / FMT_BR_CMP flags: RHS is immediate */
#define EIR2_BRCMP_IS_FCMP 0x10u /* FMT_BR_CMP types byte: fused compare is fcmp */

#define EIR2_RET_HAS_IMM 0x01u  /* FMT_RET flags: immmask bytes follow */
#define EIR2_PCOPY_IS_IMM 0x10u /* FMT_PCOPY per-move descriptor: source is immediate */
#define EIR2_CALL_HAS_IMM 0x01u /* FMT_CALL_{INTERNAL,INDIRECT,RUNTIME} / TAIL_CALL* flags */

/* FMT_SHUFFLE flags: supports single/dual register or v128 constant sources. */
#define EIR2_SHUF_HAS_SRC1 0x01u /* second source vector is present */
#define EIR2_SHUF_SRC0_IMM 0x02u /* src0 is a v128 constant-pool index */
#define EIR2_SHUF_SRC1_IMM 0x04u /* src1 is a v128 constant-pool index (requires HAS_SRC1) */
#define EIR2_SHUF_UNDEF 0xFFu    /* per-lane mask sentinel for undef/poison lane */

/* FMT_INSERTELT flags: BASE_IMM, BASE_ZERO, BASE_POISON are mutually exclusive. */
#define EIR2_INS_BASE_IMM 0x01u    /* base vector is a v128 constant-pool index */
#define EIR2_INS_ELT_IMM 0x02u     /* inserted scalar element is an immediate */
#define EIR2_INS_BASE_ZERO 0x04u   /* base vector is all-zeros (register-direct zero base) */
#define EIR2_INS_BASE_POISON 0x08u /* base vector is undef/poison (register-direct lane-0) */

#ifdef __cplusplus
}
#endif
