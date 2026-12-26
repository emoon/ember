// ember_eir2_validate_val.c — EIR v2 FMT_VAL, cast-type, FMT_CMP, and
// FMT_BR_CMP instruction validation & decoding (pure C).
// /

#include "ember_eir2_validate_internal.h"

typedef enum {
    VAL_TY_NONE = 0,
    VAL_TY_INT_OR_IVEC,
    VAL_TY_INT_SCALAR,
    VAL_TY_BITWISE,
    VAL_TY_FP_OR_FVEC,
    VAL_TY_SELECT,
    VAL_TY_CAST,
    VAL_TY_GEP,
    VAL_TY_COUNT
} ValTypeRule;

typedef struct {
    uint8_t arity; /* 0 = variadic >= 1 (GEP) */
    uint8_t type_rule;
} ValOpRule;

static const ValOpRule s_val_rules[EIR2_OP_COUNT] = {
    [EIR2_OP_ADD] = { 2, VAL_TY_INT_OR_IVEC },
    [EIR2_OP_SUB] = { 2, VAL_TY_INT_OR_IVEC },
    [EIR2_OP_MUL] = { 2, VAL_TY_INT_OR_IVEC },
    [EIR2_OP_SHL] = { 2, VAL_TY_INT_OR_IVEC },
    [EIR2_OP_LSHR] = { 2, VAL_TY_INT_OR_IVEC },
    [EIR2_OP_ASHR] = { 2, VAL_TY_INT_OR_IVEC },
    [EIR2_OP_AND] = { 2, VAL_TY_BITWISE },
    [EIR2_OP_OR] = { 2, VAL_TY_BITWISE },
    [EIR2_OP_XOR] = { 2, VAL_TY_BITWISE },
    [EIR2_OP_FADD] = { 2, VAL_TY_FP_OR_FVEC },
    [EIR2_OP_FSUB] = { 2, VAL_TY_FP_OR_FVEC },
    [EIR2_OP_FMUL] = { 2, VAL_TY_FP_OR_FVEC },
    [EIR2_OP_FDIV] = { 2, VAL_TY_FP_OR_FVEC },
    [EIR2_OP_FNEG] = { 1, VAL_TY_FP_OR_FVEC },
    [EIR2_OP_FMIN] = { 2, VAL_TY_FP_OR_FVEC },
    [EIR2_OP_FMAX] = { 2, VAL_TY_FP_OR_FVEC },
    [EIR2_OP_SELECT] = { 3, VAL_TY_SELECT },
    [EIR2_OP_SEXT] = { 1, VAL_TY_CAST },
    [EIR2_OP_ZEXT] = { 1, VAL_TY_CAST },
    [EIR2_OP_TRUNC] = { 1, VAL_TY_CAST },
    [EIR2_OP_FPEXT] = { 1, VAL_TY_CAST },
    [EIR2_OP_FPTRUNC] = { 1, VAL_TY_CAST },
    [EIR2_OP_SITOFP] = { 1, VAL_TY_CAST },
    [EIR2_OP_UITOFP] = { 1, VAL_TY_CAST },
    [EIR2_OP_FPTOSI] = { 1, VAL_TY_CAST },
    [EIR2_OP_FPTOUI] = { 1, VAL_TY_CAST },
    [EIR2_OP_BITCAST] = { 1, VAL_TY_CAST },
    [EIR2_OP_PTRTOINT] = { 1, VAL_TY_CAST },
    [EIR2_OP_INTTOPTR] = { 1, VAL_TY_CAST },
    [EIR2_OP_GEP] = { 0, VAL_TY_GEP },
    [EIR2_OP_FSHL] = { 3, VAL_TY_INT_SCALAR },
    [EIR2_OP_FSHR] = { 3, VAL_TY_INT_SCALAR },
    [EIR2_OP_UDIV] = { 2, VAL_TY_INT_SCALAR },
    [EIR2_OP_SDIV] = { 2, VAL_TY_INT_SCALAR },
    [EIR2_OP_UREM] = { 2, VAL_TY_INT_SCALAR },
    [EIR2_OP_SREM] = { 2, VAL_TY_INT_SCALAR },
    [EIR2_OP_SQRT] = { 1, VAL_TY_FP_OR_FVEC },
    [EIR2_OP_FABS] = { 1, VAL_TY_FP_OR_FVEC },
    [EIR2_OP_FLOOR] = { 1, VAL_TY_FP_OR_FVEC },
    [EIR2_OP_CEIL] = { 1, VAL_TY_FP_OR_FVEC },
    [EIR2_OP_FTRUNC] = { 1, VAL_TY_FP_OR_FVEC },
    [EIR2_OP_RINT] = { 1, VAL_TY_FP_OR_FVEC },
    [EIR2_OP_NEARBYINT] = { 1, VAL_TY_FP_OR_FVEC },
    [EIR2_OP_ROUND] = { 1, VAL_TY_FP_OR_FVEC },
    [EIR2_OP_FMA] = { 3, VAL_TY_FP_OR_FVEC },
    [EIR2_OP_COPYSIGN] = { 2, VAL_TY_FP_OR_FVEC },
};

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_fp_width_cast(Eir2Type rty, Eir2Type aux, int is_ext) {
    int rvec = eir2_type_is_vec(rty);
    unsigned rbits;
    unsigned abits;
    if (rvec != eir2_type_is_vec(aux)) {
        return 0;
    }
    if (!eir2_type_is_fp_or_fvec(rty) || !eir2_type_is_fp_or_fvec(aux)) {
        return 0;
    }
    if (rvec && eir2_vec_lanes(rty) != eir2_vec_lanes(aux)) {
        return 0;
    }
    rbits = rvec ? eir2_type_bits(eir2_vec_elem(rty)) : eir2_type_bits(rty);
    abits = rvec ? eir2_type_bits(eir2_vec_elem(aux)) : eir2_type_bits(aux);
    return is_ext ? (rbits > abits) : (rbits < abits);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_int_to_fp_cast(Eir2Type rty, Eir2Type aux) {
    int rvec = eir2_type_is_vec(rty);
    if (rvec != eir2_type_is_vec(aux)) {
        return 0;
    }
    if (!rvec) {
        return eir2_type_is_fp_scalar(rty) && eir2_type_is_int_scalar(aux);
    }
    return eir2_type_is_fp_or_fvec(rty) && eir2_type_is_int_or_ivec(aux) && eir2_vec_lanes(rty) == eir2_vec_lanes(aux);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_fp_to_int_cast(Eir2Type rty, Eir2Type aux) {
    int rvec = eir2_type_is_vec(rty);
    if (rvec != eir2_type_is_vec(aux)) {
        return 0;
    }
    if (!rvec) {
        return eir2_type_is_int_scalar(rty) && eir2_type_is_fp_scalar(aux);
    }
    return eir2_type_is_int_or_ivec(rty) && eir2_type_is_fp_or_fvec(aux) && eir2_vec_lanes(rty) == eir2_vec_lanes(aux);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_int_ext_cast(Eir2Type rty, Eir2Type aux) {
    return eir2_type_is_int_scalar(rty) && eir2_type_is_int_scalar(aux) && eir2_type_bits(rty) > eir2_type_bits(aux);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_int_trunc_cast(Eir2Type rty, Eir2Type aux) {
    return eir2_type_is_int_scalar(rty) && eir2_type_is_int_scalar(aux) && eir2_type_bits(rty) < eir2_type_bits(aux);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_fp_ext_cast(Eir2Type rty, Eir2Type aux) {
    return validate_fp_width_cast(rty, aux, 1);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_fp_trunc_cast(Eir2Type rty, Eir2Type aux) {
    return validate_fp_width_cast(rty, aux, 0);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_bitcast(Eir2Type rty, Eir2Type aux) {
    return eir2_type_bits(rty) != 0 && eir2_type_bits(rty) == eir2_type_bits(aux);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_ptrtoint(Eir2Type rty, Eir2Type aux) {
    return aux == EIR2_T_PTR && eir2_type_is_int_scalar(rty);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_inttoptr(Eir2Type rty, Eir2Type aux) {
    return rty == EIR2_T_PTR && eir2_type_is_int_scalar(aux);
}

typedef int (*CastCheckFn)(Eir2Type rty, Eir2Type aux);

static const CastCheckFn s_cast_checks[EIR2_OP_COUNT] = {
    [EIR2_OP_SEXT] = validate_int_ext_cast,     [EIR2_OP_ZEXT] = validate_int_ext_cast,
    [EIR2_OP_TRUNC] = validate_int_trunc_cast,  [EIR2_OP_FPEXT] = validate_fp_ext_cast,
    [EIR2_OP_FPTRUNC] = validate_fp_trunc_cast, [EIR2_OP_SITOFP] = validate_int_to_fp_cast,
    [EIR2_OP_UITOFP] = validate_int_to_fp_cast, [EIR2_OP_FPTOSI] = validate_fp_to_int_cast,
    [EIR2_OP_FPTOUI] = validate_fp_to_int_cast, [EIR2_OP_BITCAST] = validate_bitcast,
    [EIR2_OP_PTRTOINT] = validate_ptrtoint,     [EIR2_OP_INTTOPTR] = validate_inttoptr,
};

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void check_rule_cast(V2State* v, Eir2Op op, Eir2Type rty, Eir2Type aux) {
    CastCheckFn fn = s_cast_checks[op];
    if (!fn || !fn(rty, aux)) {
        eir2_v2_failf(v, "invalid %s types (%s -> %s)", eir2_op_name(op), eir2_type_name(aux), eir2_type_name(rty));
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void check_rule_fp_or_fvec(V2State* v, Eir2Op op, Eir2Type rty, Eir2Type aux) {
    (void)aux;
    if (!eir2_type_is_fp_or_fvec(rty)) {
        eir2_v2_failf(v, "%s requires floating-point type", eir2_op_name(op));
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void check_rule_int_scalar(V2State* v, Eir2Op op, Eir2Type rty, Eir2Type aux) {
    (void)aux;
    if (!eir2_type_is_int_scalar(rty)) {
        eir2_v2_failf(v, "%s requires scalar integer type", eir2_op_name(op));
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void check_rule_int_or_ivec(V2State* v, Eir2Op op, Eir2Type rty, Eir2Type aux) {
    (void)aux;
    if (!eir2_type_is_int_scalar(rty) && rty != EIR2_T_V2I64 && rty != EIR2_T_V4I32) {
        eir2_v2_failf(v, "%s requires integer or integer-vector type", eir2_op_name(op));
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void check_rule_bitwise(V2State* v, Eir2Op op, Eir2Type rty, Eir2Type aux) {
    (void)aux;
    if (!eir2_type_is_int_scalar(rty) && !eir2_type_is_vec(rty)) {
        eir2_v2_failf(v, "%s requires integer or vector type", eir2_op_name(op));
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static Eir2Type select_cond_type(Eir2Type rty) {
    if (!eir2_type_is_vec(rty)) {
        return EIR2_T_I1;
    }
    return (eir2_vec_lanes(rty) == 2u) ? EIR2_T_V2I64 : EIR2_T_V4I32;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void check_rule_select(V2State* v, Eir2Op op, Eir2Type rty, Eir2Type aux) {
    (void)op;
    if (aux != rty && aux != select_cond_type(rty)) {
        eir2_v2_failf(v, "select auxiliary type %s incompatible with result type %s", eir2_type_name(aux),
                 eir2_type_name(rty));
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void check_rule_gep(V2State* v, Eir2Op op, Eir2Type rty, Eir2Type aux) {
    (void)op;
    (void)aux;
    if (rty != EIR2_T_PTR) {
        eir2_v2_fail(v, "gep result type must be ptr");
    }
}

typedef void (*ValRuleCheckFn)(V2State* v, Eir2Op op, Eir2Type rty, Eir2Type aux);

static const ValRuleCheckFn s_val_rule_checks[VAL_TY_COUNT] = {
    [VAL_TY_INT_OR_IVEC] = check_rule_int_or_ivec,
    [VAL_TY_INT_SCALAR] = check_rule_int_scalar,
    [VAL_TY_BITWISE] = check_rule_bitwise,
    [VAL_TY_FP_OR_FVEC] = check_rule_fp_or_fvec,
    [VAL_TY_SELECT] = check_rule_select,
    [VAL_TY_CAST] = check_rule_cast,
    [VAL_TY_GEP] = check_rule_gep,
};

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void check_val_arity(V2State* v, Eir2Op op, ValOpRule rule, unsigned nsrc) {
    if (v->failed) {
        return;
    }
    if (rule.type_rule == VAL_TY_NONE) {
        eir2_v2_failf(v, "unregistered FMT_VAL opcode %u", (unsigned)op);
    } else if (rule.arity == 0) {
        if (nsrc < 1) {
            eir2_v2_fail(v, "gep requires at least one operand");
        }
    } else if (nsrc != rule.arity) {
        eir2_v2_failf(v, "%s takes %u operand(s), got %u", eir2_op_name(op), rule.arity, nsrc);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void check_val_type_rule(V2State* v, Eir2Op op, ValTypeRule rule, Eir2Type rty, Eir2Type aux) {
    if (v->failed || rule >= VAL_TY_COUNT) {
        return;
    }
    if (s_val_rule_checks[rule]) {
        s_val_rule_checks[rule](v, op, rty, aux);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void check_vec_select_imm(V2State* v, Eir2Type rty, Eir2Type aux, int cond_imm, int val_imm) {
    if (cond_imm && aux != select_cond_type(rty)) {
        eir2_v2_fail(v, "vector select immediate mask type does not match result lane count");
    }
    if (val_imm && aux != rty) {
        eir2_v2_fail(v, "vector select immediate value type must match result type");
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void check_scalar_select_imm(V2State* v, Eir2Type rty, Eir2Type aux, int cond_imm, int val_imm) {
    if (cond_imm && eir2_type_class(aux) != EIR2_RC_INT) {
        eir2_v2_fail(v, "scalar select immediate condition must be INT class");
    }
    if (val_imm && aux != rty) {
        eir2_v2_fail(v, "scalar select immediate value type must match result type");
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void check_select_imm_types(V2State* v, Eir2Type rty, Eir2Type aux, uint8_t immmask_byte) {
    if (immmask_byte == 0) {
        if (aux != rty) {
            eir2_v2_fail(v, "select without immediates requires auxiliary type equal to result type");
        }
        return;
    }
    int cond_imm = (immmask_byte & 1u) != 0;
    int val_imm = (immmask_byte & 6u) != 0;
    if (eir2_type_is_vec(rty)) {
        check_vec_select_imm(v, rty, aux, cond_imm, val_imm);
    } else {
        check_scalar_select_imm(v, rty, aux, cond_imm, val_imm);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void check_val_imm_types(V2State* v, const Eir2Instr* ins, ValOpRule rule, uint8_t immmask_byte) {
    if (v->failed) {
        return;
    }
    if (ins->op == EIR2_OP_SELECT) {
        check_select_imm_types(v, ins->rty, ins->aux, immmask_byte);
        return;
    }
    if (immmask_byte == 0) {
        return;
    }
    if (ins->op == EIR2_OP_GEP) {
        if (eir2_type_class(ins->aux) != EIR2_RC_INT) {
            eir2_v2_fail(v, "gep immediate auxiliary type must be INT class");
        }
        return;
    }
    if (rule.type_rule != VAL_TY_CAST && ins->aux != ins->rty) {
        eir2_v2_failf(v, "%s immediate type %s disagrees with result type %s", eir2_op_name(ins->op),
                 eir2_type_name(ins->aux), eir2_type_name(ins->rty));
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void check_val_flags(V2State* v, Eir2Op op, uint8_t flags) {
    uint8_t allowed = 0;
    if (v->failed || flags == 0) {
        return;
    }
    if (op == EIR2_OP_FMIN || op == EIR2_OP_FMAX) {
        allowed = EIR2_VAL_FLAG_NNAN;
    } else if (op == EIR2_OP_FPTOSI || op == EIR2_OP_FPTOUI) {
        allowed = EIR2_VAL_FLAG_IN_RANGE;
    }
    if ((flags & (uint8_t)~allowed) != 0) {
        eir2_v2_failf(v, "invalid FMT_VAL flag bits 0x%02x for %s", (unsigned)flags, eir2_op_name(op));
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir2_val_decode_fmt_val(V2State* v, Eir2Streams* st, Eir2Instr* ins) {
    Eir2Op op = ins->op;
    const ValOpRule rule = s_val_rules[op];
    uint8_t immmask_byte;
    unsigned i;
    unsigned reg_i = 0;

    eir2_val_decode_types(v, &st->co, &ins->rty, &ins->aux);
    eir2_val_check_value_type(v, ins->rty, "result");
    eir2_val_check_value_type(v, ins->aux, "auxiliary");
    immmask_byte = eir2_val_decode_nsrc_immmask(v, &st->co, ins, "FMT_VAL");

    check_val_flags(v, op, ins->flags);
    check_val_arity(v, op, rule, ins->nsrc);
    check_val_type_rule(v, op, (ValTypeRule)rule.type_rule, ins->rty, ins->aux);
    check_val_imm_types(v, ins, rule, immmask_byte);

    ins->nret = 1;
    ins->dsts[0] = eir2_val_read_slot(v, &st->cr, eir2_type_class(ins->rty));
    for (i = 0; i < ins->nsrc && !v->failed; i++) {
        if (immmask_byte & (1u << i)) {
            ins->imms[i] = eir2_val_decode_imm(v, &st->ci, ins->aux);
        } else {
            Eir2RegClass cls = eir2_val_src_class(op, ins->rty, ins->aux, i);
            ins->srcs[reg_i] = eir2_val_read_slot(v, &st->cr, cls);
            eir2_val_cfg_use(v, cls, ins->srcs[reg_i]);
            reg_i++;
        }
    }
    eir2_val_cfg_def(v, eir2_type_class(ins->rty), ins->dsts[0]);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void check_cmp_pred_and_op(V2State* v, const Eir2Instr* ins) {
    if (ins->op == EIR2_OP_ICMP) {
        if (!eir2_type_is_int_or_ivec(ins->aux) || !eir2_pred_is_icmp(ins->pred)) {
            eir2_v2_fail(v, "invalid icmp operand type or predicate");
        }
        return;
    }
    if (ins->op == EIR2_OP_FCMP && (!eir2_type_is_fp_or_fvec(ins->aux) || !eir2_pred_is_fcmp(ins->pred))) {
        eir2_v2_fail(v, "invalid fcmp operand type or predicate");
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void check_cmp_result_type(V2State* v, const Eir2Instr* ins) {
    if (v->failed) {
        return;
    }
    if (eir2_type_is_vec(ins->aux)) {
        Eir2Type want_mask = (eir2_vec_lanes(ins->aux) == 2u) ? EIR2_T_V2I64 : EIR2_T_V4I32;
        if (ins->rty != want_mask) {
            eir2_v2_fail(v, "vector cmp result mask type does not match operand lane count");
        }
    } else if (ins->rty != EIR2_T_I1) {
        eir2_v2_fail(v, "scalar cmp result type must be i1");
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void decode_cmp_operands(V2State* v, Eir2Streams* st, Eir2Instr* ins) {
    Eir2RegClass cls = eir2_type_class(ins->aux);
    ins->srcs[0] = eir2_val_read_slot(v, &st->cr, cls);
    eir2_val_cfg_use(v, cls, ins->srcs[0]);
    if (ins->flags & EIR2_CMP_B_IMM) {
        ins->imms[0] = eir2_val_decode_imm(v, &st->ci, ins->aux);
    } else {
        ins->srcs[1] = eir2_val_read_slot(v, &st->cr, cls);
        eir2_val_cfg_use(v, cls, ins->srcs[1]);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir2_val_decode_fmt_cmp(V2State* v, Eir2Streams* st, Eir2Instr* ins) {
    eir2_val_decode_types(v, &st->co, &ins->rty, &ins->aux);
    eir2_val_check_value_type(v, ins->rty, "cmp result");
    eir2_val_check_value_type(v, ins->aux, "cmp operand");
    ins->pred = eir2_v2_u8(v, &st->co);
    ins->flags = eir2_val_decode_flags(v, &st->co, EIR2_CMP_B_IMM, "cmp");
    if (!v->failed) {
        check_cmp_pred_and_op(v, ins);
        check_cmp_result_type(v, ins);
    }
    ins->nret = 1;
    ins->dsts[0] = eir2_val_read_slot(v, &st->cr, eir2_type_class(ins->rty));
    decode_cmp_operands(v, st, ins);
    eir2_val_cfg_def(v, eir2_type_class(ins->rty), ins->dsts[0]);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void check_brcmp_types(V2State* v, const Eir2Instr* ins) {
    if (v->failed) {
        return;
    }
    if (ins->is_fcmp) {
        if (!eir2_type_is_fp_scalar(ins->aux) || !eir2_pred_is_fcmp(ins->pred)) {
            eir2_v2_fail(v, "invalid br_fcmp operand type or predicate");
        }
        return;
    }
    if (eir2_type_class(ins->aux) != EIR2_RC_INT || !eir2_pred_is_icmp(ins->pred)) {
        eir2_v2_fail(v, "invalid br_icmp operand type or predicate");
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir2_val_decode_fmt_brcmp(V2State* v, Eir2Streams* st, Eir2Instr* ins) {
    uint8_t tb = eir2_v2_u8(v, &st->co);
    ins->aux = (Eir2Type)(tb & 0x0fu);
    ins->is_fcmp = (tb & EIR2_BRCMP_IS_FCMP) != 0;
    if (!v->failed && (tb & 0xe0u) != 0) {
        eir2_v2_fail(v, "non-zero reserved bits in br_cmp types byte");
    }
    eir2_val_check_value_type(v, ins->aux, "br_cmp operand");
    ins->pred = eir2_v2_u8(v, &st->co);
    ins->flags = eir2_val_decode_flags(v, &st->co, EIR2_CMP_B_IMM, "br_cmp");
    check_brcmp_types(v, ins);
    decode_cmp_operands(v, st, ins);
    ins->targets[0] = eir2_v2_uleb(v, &st->ci);
    ins->targets[1] = eir2_v2_uleb(v, &st->ci);
    eir2_val_cfg_add_edge(v, ins->targets[0]);
    eir2_val_cfg_add_edge(v, ins->targets[1]);
    return 0;
}
