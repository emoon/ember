// ember_eir_interp_ops.c — EIR stream/operand decoders, per-format
// instruction step handlers, and top-level step dispatch (pure C).
// /

#include "ember_eir_interp_internal.h"

#include <stdlib.h>
#include <string.h>

typedef struct {
    uint8_t is_vec;
    uint16_t dst;
    uint64_t lo;
    uint64_t hi;
} PcopyMove;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static V128 imm_v128(const EirModule* m, EirCur* ci, EirType ty) {
    uint64_t idx = cur_uleb(ci);
    V128 r = { 0, 0 };
    if (idx >= m->v128_count) {
        ci->overrun = 1;
        return r;
    }
    memcpy(&r.lo, m->v128_pool + idx * 16u, 8);
    if (ty != EIR_T_V2F32) {
        memcpy(&r.hi, m->v128_pool + idx * 16u + 8u, 8);
    }
    return r;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static V128 imm_vec_val(const EirModule* m, EirCur* ci, EirType ty) {
    uint64_t idx;
    if (eir_type_is_vec(ty)) {
        return imm_v128(m, ci, ty);
    }
    idx = cur_uleb(ci);
    if (ty == EIR_T_F32) {
        if (idx >= m->f32_count) {
            ci->overrun = 1;
            return (V128) { 0, 0 };
        }
        return v128_from_f32(m->f32_pool[idx]);
    }
    if (idx >= m->f64_count) {
        ci->overrun = 1;
        return (V128) { 0, 0 };
    }
    return v128_from_f64(m->f64_pool[idx]);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

EirVal eir_val_read_typed_imm(const EirModule* m, EirCur* ci, EirType ty) {
    EirVal val = { 0, { 0, 0 } };
    if (eir_type_class(ty) == EIR_RC_VEC) {
        val.v = imm_vec_val(m, ci, ty);
    } else {
        val.i = (uint64_t)cur_sleb(ci) & width_mask(eir_type_bits(ty));
    }
    return val;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir_val_check_slot(const EirStepCtx* s, EirRegClass cls, unsigned slot, const char* what) {
    unsigned cap = (cls == EIR_RC_VEC) ? s->F->vec_cnt : s->F->int_cnt;
    if (slot >= cap) {
        return eir_ifailf(s->err, s->errlen, "%s slot out of range", what);
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir_val_read_typed_slot(const EirStepCtx* s, EirType ty, unsigned slot, int mask_int, EirVal* out, const char* what) {
    EirRegClass cls = eir_type_class(ty);
    if (eir_val_check_slot(s, cls, slot, what) != 0) {
        return -1;
    }
    out->i = 0;
    out->v = (V128) { 0, 0 };
    if (cls == EIR_RC_VEC) {
        out->v = s->F->v[slot];
    } else {
        out->i = mask_int ? zext_to(s->F->i[slot], ty) : s->F->i[slot];
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir_val_decode_typed_operand(EirStepCtx* s, EirType ty, int is_imm, int mask_int, EirVal* out, const char* what) {
    unsigned slot;
    if (is_imm) {
        *out = eir_val_read_typed_imm(s->m, &s->ci, ty);
        return 0;
    }
    slot = cur_slot(&s->cr);
    if (!s->exec) {
        out->i = 0;
        out->v = (V128) { 0, 0 };
        return 0;
    }
    return eir_val_read_typed_slot(s, ty, slot, mask_int, out, what);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int finish_decode(const EirStepCtx* s, const char* what) {
    if (step_streams_overrun(s)) {
        return eir_ifailf(s->err, s->errlen, "EIR %s ran past stream end", what);
    }
    return s->exec ? 1 : 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int finish_decode_dst(const EirStepCtx* s, EirRegClass cls, unsigned dst, const char* what) {
    int st = finish_decode(s, what);
    if (st <= 0) {
        return st;
    }
    return eir_val_check_slot(s, cls, dst, what) == 0 ? 1 : -1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_val_operands(EirStepCtx* s, EirValEvalReq* req, uint8_t immmask, EirVal* ops) {
    for (unsigned k = 0; k < req->nsrc; k++) {
        int is_imm = (immmask >> k) & 1u;
        EirType sty
            = is_imm ? req->aux
                     : (eir_val_src_class(req->op, req->rty, req->aux, k) == EIR_RC_VEC ? EIR_T_V2F64 : EIR_T_I64);
        if (eir_val_decode_typed_operand(s, sty, is_imm, 0, &ops[k], "FMT_VAL src") != 0) {
            return -1;
        }
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int step_fmt_val(EirStepCtx* s, EirOp op) {
    uint8_t tb = cur_u8(&s->co);
    uint8_t nsrcf = cur_u8(&s->co);
    uint8_t immmask = (nsrcf & EIR_VAL_HAS_IMM) ? cur_u8(&s->co) : 0;
    EirVal ops[EIR_MAX_OP_SRCS];
    EirValEvalReq req
        = { op, (EirType)(tb & 0x0fu), (EirType)(tb >> 4), nsrcf & EIR_VAL_NSRC_MASK, cur_slot(&s->cr), ops };

    memset(ops, 0, sizeof(ops));
    if (s->exec && eir_val_check_slot(s, eir_type_class(req.rty), req.dst, "FMT_VAL dst") != 0) {
        return -1;
    }
    if (decode_val_operands(s, &req, immmask, ops) != 0) {
        return -1;
    }
    if (step_streams_overrun(s)) {
        return eir_ifail(s->err, s->errlen, "EIR FMT_VAL ran past stream end");
    }
    return s->exec ? eir_interp_exec_val(s, &req) : 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int resolve_mem_addr_ex(const EirStepCtx* s, int has_base, unsigned base_slot, int has_index, unsigned idx_slot,
                               uint8_t scale, int64_t disp, const char* what, uint64_t* out_addr) {
    if (has_base && eir_val_check_slot(s, EIR_RC_INT, base_slot, what) != 0) {
        return -1;
    }
    if (has_index && eir_val_check_slot(s, EIR_RC_INT, idx_slot, what) != 0) {
        return -1;
    }
    uint32_t b = has_base ? (uint32_t)s->F->i[base_slot] : 0u;
    uint32_t idx = has_index ? ((uint32_t)s->F->i[idx_slot] << scale) : 0u;
    *out_addr = (uint32_t)(b + idx + (uint32_t)(uint64_t)disp);
    return 0;
}

static int resolve_mem_addr(const EirStepCtx* s, int has_base, unsigned base_slot, int64_t disp, const char* what,
                            uint64_t* out_addr) {
    return resolve_mem_addr_ex(s, has_base, base_slot, 0, 0, 0, disp, what, out_addr);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void load_vec_from_mem(const uint8_t* mem, uint64_t addr, unsigned nb, V128* out) {
    V128 v = { 0, 0 };
    if (nb == 4u) {
        uint32_t b;
        memcpy(&b, mem + addr, 4);
        v.lo = b;
    } else {
        memcpy(&v.lo, mem + addr, 8);
        if (nb == 16u) {
            memcpy(&v.hi, mem + addr + 8u, 8);
        }
    }
    *out = v;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void read_mem_to_slot(EirStepCtx* s, EirType rty, unsigned dst, uint64_t addr, unsigned nb) {
    if (eir_type_class(rty) == EIR_RC_VEC) {
        load_vec_from_mem(s->ctx->mem, addr, nb, &s->F->v[dst]);
        return;
    }
    uint64_t v = 0;
    memcpy(&v, s->ctx->mem + addr, nb);
    s->F->i[dst] = zext_to(v, rty);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int check_mem_span(const EirStepCtx* s, uint64_t addr, unsigned nb, const char* opname) {
    if (!mem_ok(s->ctx, addr, nb)) {
        return eir_ifailf(s->err, s->errlen, "EIR %s out of bounds (addr=0x%llx nb=%u mem_size=0x%llx)", opname,
                           (unsigned long long)addr, nb, (unsigned long long)s->ctx->mem_size);
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int step_fmt_load(EirStepCtx* s, EirOp op) {
    EirType rty = (EirType)(cur_u8(&s->co) & 0x0fu);
    uint8_t flags = cur_u8(&s->co);
    int has_base = (flags & EIR_MEM_HAS_BASE) != 0;
    int has_index = (flags & EIR_MEM_HAS_INDEX) != 0;
    uint8_t scale = (uint8_t)((flags & EIR_MEM_SCALE_MASK) >> EIR_MEM_SCALE_SHIFT);
    unsigned dst = cur_slot(&s->cr);
    unsigned base_slot = has_base ? cur_slot(&s->cr) : 0;
    unsigned idx_slot = has_index ? cur_slot(&s->cr) : 0;
    int64_t disp = cur_sleb(&s->ci);
    uint64_t addr = 0;
    unsigned nb;
    int st;
    (void)op;

    st = finish_decode_dst(s, eir_type_class(rty), dst, "load dst");
    if (st <= 0) {
        return st;
    }
    if (resolve_mem_addr_ex(s, has_base, base_slot, has_index, idx_slot, scale, disp, "load base", &addr) != 0) {
        return -1;
    }
    nb = type_mem_bytes(rty);
    if (check_mem_span(s, addr, nb, "load") != 0) {
        return -1;
    }
    read_mem_to_slot(s, rty, dst, addr, nb);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void store_vec_to_mem(uint8_t* mem, uint64_t addr, unsigned nb, V128 v) {
    if (nb == 4u) {
        uint32_t b = (uint32_t)v.lo;
        memcpy(mem + addr, &b, 4);
        return;
    }
    memcpy(mem + addr, &v.lo, 8);
    if (nb == 16u) {
        memcpy(mem + addr + 8u, &v.hi, 8);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void write_mem_from_val(uint8_t* mem, EirType vty, uint64_t addr, unsigned nb, EirVal val) {
    if (eir_type_class(vty) == EIR_RC_VEC) {
        store_vec_to_mem(mem, addr, nb, val.v);
        return;
    }
    uint64_t v = zext_to(val.i, vty);
    memcpy(mem + addr, &v, nb);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int resolve_store_value(const EirStepCtx* s, EirType vty, int val_imm, unsigned val_slot, EirVal* val) {
    if (val_imm) {
        return 0;
    }
    return eir_val_read_typed_slot(s, vty, val_slot, 1, val, "store val");
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int step_fmt_store(EirStepCtx* s, EirOp op) {
    EirType vty = (EirType)(cur_u8(&s->co) & 0x0fu);
    uint8_t flags = cur_u8(&s->co);
    int has_base = (flags & EIR_MEM_HAS_BASE) != 0;
    int has_index = (flags & EIR_MEM_HAS_INDEX) != 0;
    uint8_t scale = (uint8_t)((flags & EIR_MEM_SCALE_MASK) >> EIR_MEM_SCALE_SHIFT);
    int val_imm = (flags & EIR_STORE_VAL_IMM) != 0;
    unsigned val_slot = val_imm ? 0 : cur_slot(&s->cr);
    unsigned base_slot = has_base ? cur_slot(&s->cr) : 0;
    unsigned idx_slot = has_index ? cur_slot(&s->cr) : 0;
    int64_t disp = cur_sleb(&s->ci);
    EirVal val = val_imm ? eir_val_read_typed_imm(s->m, &s->ci, vty) : (EirVal) { 0, { 0, 0 } };
    uint64_t addr = 0;
    unsigned nb;
    int st;
    (void)op;

    st = finish_decode(s, "store");
    if (st <= 0) {
        return st;
    }
    if (resolve_store_value(s, vty, val_imm, val_slot, &val) != 0
        || resolve_mem_addr_ex(s, has_base, base_slot, has_index, idx_slot, scale, disp, "store base", &addr) != 0) {
        return -1;
    }
    nb = type_mem_bytes(vty);
    if (check_mem_span(s, addr, nb, "store") != 0) {
        return -1;
    }
    write_mem_from_val(s->ctx->mem, vty, addr, nb, val);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int step_fmt_memset(EirStepCtx* s, EirOp op) {
    int has_base = (cur_u8(&s->co) & EIR_MEM_HAS_BASE) != 0;
    unsigned base_slot = has_base ? cur_slot(&s->cr) : 0;
    int64_t disp = cur_sleb(&s->ci);
    int64_t val = cur_sleb(&s->ci);
    uint64_t len = cur_uleb(&s->ci);
    uint64_t addr = 0;
    int st;
    (void)op;

    st = finish_decode(s, "memset");
    if (st <= 0) {
        return st;
    }
    if (len > EIR_MAX_MEMSET_LEN) {
        return eir_ifail(s->err, s->errlen, "EIR memset length exceeds top-guard bound");
    }
    if (resolve_mem_addr(s, has_base, base_slot, disp, "memset base", &addr) != 0) {
        return -1;
    }
    if (len == 0) {
        return 0;
    }
    if (!mem_ok(s->ctx, addr, len)) {
        return eir_ifail(s->err, s->errlen, "EIR memset out of bounds");
    }
    memset(s->ctx->mem + addr, (int)(val & 0xff), (size_t)len);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int alloc_from_arena(EirStepCtx* s, uint64_t size, uint64_t align, uint32_t* out_sp) {
    uint64_t sp = s->ctx->alloca_sp;
    if (align == 0) {
        align = 1;
    }
    if (sp < size || sp - size < s->ctx->alloca_limit) {
        return eir_ifail(s->err, s->errlen, "EIR alloca arena exhausted");
    }
    sp = (sp - size) & ~(align - 1u);
    if (sp < s->ctx->alloca_limit || !mem_ok(s->ctx, sp, size)) {
        return eir_ifail(s->err, s->errlen, "EIR alloca arena exhausted");
    }
    s->ctx->alloca_sp = (uint32_t)sp;
    *out_sp = (uint32_t)sp;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int step_fmt_alloca(EirStepCtx* s, EirOp op) {
    unsigned dst = cur_slot(&s->cr);
    uint64_t size = cur_uleb(&s->ci);
    uint64_t align = cur_uleb(&s->ci);
    uint32_t sp = 0;
    int st;
    (void)op;

    st = finish_decode_dst(s, EIR_RC_INT, dst, "alloca dst");
    if (st <= 0) {
        return st;
    }
    if (alloc_from_arena(s, size, align, &sp) != 0) {
        return -1;
    }
    s->F->i[dst] = sp;
    return 0;
}

typedef struct {
    EirOp op;
    uint8_t pred;
    EirType rty;
    EirType oty;
    V128 lhs;
    V128 rhs;
    int ftz;
} VecCmpReq;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int eval_vec_cmp_lane(const VecCmpReq* c, EirType selem, unsigned l) {
    unsigned sebits = eir_type_bits(selem);
    if (c->op != EIR_OP_FCMP) {
        return eir_interp_eval_icmp(c->pred, v128_lane(c->lhs, sebits, l), v128_lane(c->rhs, sebits, l), selem);
    }
    if (sebits == 32u) {
        return eir_interp_eval_fcmp_f32(c->pred, v128_lane_f32(c->lhs, l), v128_lane_f32(c->rhs, l), c->ftz);
    }
    return eir_interp_eval_fcmp_f64(c->pred, v128_lane_f64(c->lhs, l), v128_lane_f64(c->rhs, l), c->ftz);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static V128 eval_vec_cmp(const VecCmpReq* c) {
    unsigned lanes = eir_vec_lanes(c->oty);
    EirType selem = eir_vec_elem(c->oty);
    unsigned debits = eir_type_bits(eir_vec_elem(c->rty));
    uint64_t all = (debits >= 64u) ? ~UINT64_C(0) : UINT64_C(0xffffffff);
    V128 res = { 0, 0 };
    for (unsigned l = 0; l < lanes; l++) {
        v128_set_lane(&res, debits, l, eval_vec_cmp_lane(c, selem, l) ? all : 0);
    }
    return res;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int step_fmt_cmp(EirStepCtx* s, EirOp op) {
    uint8_t tb = cur_u8(&s->co);
    EirType rty = (EirType)(tb & 0x0fu);
    EirType oty = (EirType)(tb >> 4);
    uint8_t pred = cur_u8(&s->co);
    int b_imm = (cur_u8(&s->co) & EIR_CMP_B_IMM) != 0;
    unsigned dst = cur_slot(&s->cr);
    EirVal lhs;
    EirVal rhs;
    int st;

    if (eir_val_decode_typed_operand(s, oty, 0, 0, &lhs, "cmp lhs") != 0
        || eir_val_decode_typed_operand(s, oty, b_imm, 0, &rhs, "cmp rhs") != 0) {
        return -1;
    }
    st = finish_decode_dst(s, eir_type_class(rty), dst, "cmp dst");
    if (st <= 0) {
        return st;
    }
    if (eir_type_is_vec(oty)) {
        VecCmpReq req = { op, pred, rty, oty, lhs.v, rhs.v, s->ftz };
        s->F->v[dst] = eval_vec_cmp(&req);
    } else {
        s->F->i[dst] = (uint64_t)(eir_interp_eval_scalar_cmp(op == EIR_OP_FCMP, oty, pred, lhs, rhs, s->ftz) & 1);
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int step_fmt_br(EirStepCtx* s, EirOp op) {
    uint64_t tgt = cur_uleb(&s->ci);
    (void)op;
    if (s->co.overrun || s->ci.overrun) {
        return eir_ifail(s->err, s->errlen, "EIR br ran past stream end");
    }
    if (s->exec) {
        *s->out_next = (int)tgt;
    }
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int step_fmt_br_cond(EirStepCtx* s, EirOp op) {
    unsigned cond = cur_slot(&s->cr);
    uint64_t t_tgt = cur_uleb(&s->ci);
    uint64_t f_tgt = cur_uleb(&s->ci);
    (void)op;
    if (step_streams_overrun(s)) {
        return eir_ifail(s->err, s->errlen, "EIR br_cond ran past stream end");
    }
    if (!s->exec) {
        return 1;
    }
    if (eir_val_check_slot(s, EIR_RC_INT, cond, "br_cond") != 0) {
        return -1;
    }
    *s->out_next = (s->F->i[cond] & 1u) ? (int)t_tgt : (int)f_tgt;
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int step_fmt_br_cmp(EirStepCtx* s, EirOp op) {
    uint8_t tb = cur_u8(&s->co);
    EirType oty = (EirType)(tb & 0x0fu);
    int is_fcmp = (tb & EIR_BRCMP_IS_FCMP) != 0;
    uint8_t pred = cur_u8(&s->co);
    int b_imm = (cur_u8(&s->co) & EIR_CMP_B_IMM) != 0;
    EirVal lhs;
    EirVal rhs;
    uint64_t t_tgt;
    uint64_t f_tgt;
    (void)op;

    if (eir_val_decode_typed_operand(s, oty, 0, 0, &lhs, "br_cmp lhs") != 0
        || eir_val_decode_typed_operand(s, oty, b_imm, 0, &rhs, "br_cmp rhs") != 0) {
        return -1;
    }
    t_tgt = cur_uleb(&s->ci);
    f_tgt = cur_uleb(&s->ci);
    if (step_streams_overrun(s)) {
        return eir_ifail(s->err, s->errlen, "EIR br_cmp ran past stream end");
    }
    if (s->exec) {
        *s->out_next = eir_interp_eval_scalar_cmp(is_fcmp, oty, pred, lhs, rhs, s->ftz) ? (int)t_tgt : (int)f_tgt;
    }
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int scan_switch_cases(EirStepCtx* s, uint64_t ncases, uint64_t mask, uint64_t cond) {
    int chosen = -1;
    for (uint64_t k = 0; k < ncases && !s->ci.overrun; k++) {
        int64_t val = cur_sleb(&s->ci);
        uint64_t tgt = cur_uleb(&s->ci);
        if (s->exec && chosen < 0 && (((uint64_t)val) & mask) == cond) {
            chosen = (int)tgt;
        }
    }
    return chosen;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int step_fmt_switch(EirStepCtx* s, EirOp op) {
    EirType oty = (EirType)(cur_u8(&s->co) & 0x0fu);
    unsigned cond_slot = cur_slot(&s->cr);
    uint64_t ncases = cur_uleb(&s->ci);
    uint64_t def_tgt = cur_uleb(&s->ci);
    uint64_t mask;
    uint64_t cond;
    int chosen;
    (void)op;

    if (s->exec && eir_val_check_slot(s, EIR_RC_INT, cond_slot, "switch cond") != 0) {
        return -1;
    }
    mask = width_mask(eir_type_bits(oty));
    cond = s->exec ? (s->F->i[cond_slot] & mask) : 0;
    chosen = scan_switch_cases(s, ncases, mask, cond);
    if (step_streams_overrun(s)) {
        return eir_ifail(s->err, s->errlen, "EIR switch ran past stream end");
    }
    if (s->exec) {
        *s->out_next = (chosen >= 0) ? chosen : (int)def_tgt;
    }
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void store_ret_val(RetVals* out_rets, unsigned i, EirType rt, EirVal val) {
    if (!out_rets) {
        return;
    }
    if (eir_type_class(rt) == EIR_RC_VEC) {
        out_rets->v[i] = val.v;
    } else {
        out_rets->i[i] = val.i;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_ret_values(EirStepCtx* s, unsigned nret, const uint8_t* rtypes, const uint8_t immmask[8]) {
    for (unsigned i = 0; i < nret; i++) {
        EirType rt = (EirType)rtypes[i];
        EirVal val;
        if (eir_val_decode_typed_operand(s, rt, mask_bit(immmask, i), 1, &val, "ret val") != 0) {
            return -1;
        }
        if (s->exec) {
            store_ret_val(s->out_rets, i, rt, val);
        }
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int step_fmt_ret(EirStepCtx* s, EirOp op) {
    unsigned nret = s->cur_sig->ret_count;
    const uint8_t* rtypes = s->m->sig_types + s->cur_sig->types_off + s->cur_sig->param_count;
    uint8_t immmask[8];
    (void)op;

    memset(immmask, 0, sizeof(immmask));
    if (nret > 0) {
        uint8_t flags = cur_u8(&s->co);
        read_immmask(&s->co, nret, (flags & EIR_RET_HAS_IMM) != 0, immmask);
    }
    if (decode_ret_values(s, nret, rtypes, immmask) != 0) {
        return -1;
    }
    if (step_streams_overrun(s)) {
        return eir_ifail(s->err, s->errlen, "EIR ret ran past stream end");
    }
    if (s->exec) {
        *s->out_next = -1;
    }
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int step_fmt_nullary(EirStepCtx* s, EirOp op) {
    if (s->exec) {
        *s->out_next = (op == EIR_OP_TRAP) ? -3 : -2;
    }
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void write_typed_slot(EirFrame* F, EirType ty, unsigned dst, EirVal val) {
    if (eir_type_class(ty) == EIR_RC_VEC) {
        F->v[dst] = val.v;
    } else {
        F->i[dst] = zext_to(val.i, ty);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int step_fmt_mov(EirStepCtx* s, EirOp op) {
    EirType ty = (EirType)(cur_u8(&s->co) & 0x0fu);
    unsigned dst = cur_slot(&s->cr);
    EirVal val;
    int st;
    (void)op;

    if (eir_val_decode_typed_operand(s, ty, 0, 1, &val, "mov src") != 0) {
        return -1;
    }
    st = finish_decode_dst(s, eir_type_class(ty), dst, "mov dst");
    if (st <= 0) {
        return st;
    }
    write_typed_slot(s->F, ty, dst, val);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int step_fmt_mov_imm(EirStepCtx* s, EirOp op) {
    uint8_t tb = cur_u8(&s->co);
    EirType ty = (EirType)(tb & 0x0fu);
    EirType aux = (EirType)(tb >> 4);
    unsigned dst = cur_slot(&s->cr);
    EirVal val = eir_val_read_typed_imm(s->m, &s->ci, aux);
    int st;
    (void)op;

    st = finish_decode_dst(s, eir_type_class(ty), dst, "mov_imm dst");
    if (st <= 0) {
        return st;
    }
    write_typed_slot(s->F, ty, dst, val);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_pcopy_one_move(EirStepCtx* s, PcopyMove* out) {
    uint8_t desc = cur_u8(&s->co);
    EirType mt = (EirType)(desc & 0x0fu);
    int is_imm = (desc & EIR_PCOPY_IS_IMM) != 0;
    int is_vec = eir_type_class(mt) == EIR_RC_VEC;
    unsigned dst = cur_slot(&s->cr);
    EirVal val;
    if (eir_val_decode_typed_operand(s, mt, is_imm, 1, &val, "pcopy src") != 0) {
        return -1;
    }
    if (!s->exec) {
        return 0;
    }
    if (eir_val_check_slot(s, eir_type_class(mt), dst, "pcopy dst") != 0) {
        return -1;
    }
    *out = (PcopyMove) { (uint8_t)is_vec, (uint16_t)dst, is_vec ? val.v.lo : val.i, is_vec ? val.v.hi : 0 };
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int decode_pcopy_moves(EirStepCtx* s, uint64_t count, PcopyMove* moves) {
    for (uint64_t k = 0; k < count; k++) {
        if (decode_pcopy_one_move(s, moves ? &moves[k] : NULL) != 0) {
            return -1;
        }
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void apply_pcopy_moves(EirFrame* F, uint64_t count, const PcopyMove* moves) {
    for (uint64_t k = 0; k < count; k++) {
        if (moves[k].is_vec) {
            F->v[moves[k].dst].lo = moves[k].lo;
            F->v[moves[k].dst].hi = moves[k].hi;
        } else {
            F->i[moves[k].dst] = moves[k].lo;
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static PcopyMove* alloc_pcopy_moves(EirStepCtx* s, uint64_t count, PcopyMove* stack_buf) {
    if (count <= 64u) {
        return stack_buf;
    }
    PcopyMove* moves = (PcopyMove*)malloc((size_t)count * sizeof(PcopyMove));
    if (!moves) {
        eir_ifail(s->err, s->errlen, "out of memory allocating pcopy buffer");
    }
    return moves;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int step_fmt_pcopy(EirStepCtx* s, EirOp op) {
    uint64_t count = cur_uleb(&s->ci);
    PcopyMove stack_buf[64];
    PcopyMove* moves = NULL;
    int rc;
    (void)op;

    if (count == 0 || count > EIR_MAX_PCOPY_MOVES) {
        return eir_ifail(s->err, s->errlen, "EIR pcopy count out of range");
    }
    if (s->exec && !(moves = alloc_pcopy_moves(s, count, stack_buf))) {
        return -1;
    }
    rc = decode_pcopy_moves(s, count, moves);
    if (rc == 0 && step_streams_overrun(s)) {
        rc = eir_ifail(s->err, s->errlen, "EIR pcopy ran past stream end");
    }
    if (rc == 0 && s->exec) {
        apply_pcopy_moves(s->F, count, moves);
    }
    if (moves && moves != stack_buf) {
        free(moves);
    }
    return rc;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int step_fmt_call_math_wrap(EirStepCtx* s, EirOp op) {
    (void)op;
    return eir_interp_step_call_math(s);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int step_fmt_call_runtime_wrap(EirStepCtx* s, EirOp op) {
    (void)op;
    return eir_interp_step_call_runtime(s);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int step_fmt_call_direct_wrap(EirStepCtx* s, EirOp op) {
    return eir_interp_step_call_sig(s, op == EIR_OP_TAIL_CALL, 0);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int step_fmt_call_indirect_wrap(EirStepCtx* s, EirOp op) {
    return eir_interp_step_call_sig(s, op == EIR_OP_TAIL_CALL_INDIRECT, 1);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void pick_shuffle_lane(V128* res, unsigned ebits, unsigned dst_lane, unsigned src_lanes, const V128 srcs[2],
                              uint64_t sel) {
    V128 src = (sel < src_lanes) ? srcs[0] : srcs[1];
    unsigned slane = (unsigned)(sel < src_lanes ? sel : sel - src_lanes);
    v128_set_lane(res, ebits, dst_lane, v128_lane(src, ebits, slane));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static V128 eval_shuffle_lanes(EirStepCtx* s, EirType rty, EirType sty, const V128 srcs[2], uint64_t nlanes) {
    unsigned ebits = eir_type_bits(eir_vec_elem(rty));
    unsigned src_lanes = eir_vec_lanes(sty);
    V128 res = { 0, 0 };
    for (uint64_t l = 0; l < nlanes && !s->ci.overrun; l++) {
        uint64_t sel = cur_uleb(&s->ci);
        if (s->exec && sel != EIR_SHUF_UNDEF) {
            pick_shuffle_lane(&res, ebits, (unsigned)l, src_lanes, srcs, sel);
        }
    }
    return res;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int step_fmt_shuffle(EirStepCtx* s, EirOp op) {
    uint8_t tb = cur_u8(&s->co);
    EirType rty = (EirType)(tb & 0x0fu);
    EirType sty = (EirType)(tb >> 4);
    uint8_t flags = cur_u8(&s->co);
    unsigned dst = cur_slot(&s->cr);
    EirVal s0 = { 0, { 0, 0 } };
    EirVal s1 = { 0, { 0, 0 } };
    V128 srcs[2];
    uint64_t nlanes;
    V128 res;
    int st;
    (void)op;

    if (eir_val_decode_typed_operand(s, sty, (flags & EIR_SHUF_SRC0_IMM) != 0, 0, &s0, "shuffle src0") != 0) {
        return -1;
    }
    if ((flags & EIR_SHUF_HAS_SRC1)
        && eir_val_decode_typed_operand(s, sty, (flags & EIR_SHUF_SRC1_IMM) != 0, 0, &s1, "shuffle src1") != 0) {
        return -1;
    }
    srcs[0] = s0.v;
    srcs[1] = s1.v;
    nlanes = cur_uleb(&s->ci);
    res = eval_shuffle_lanes(s, rty, sty, srcs, nlanes);
    st = finish_decode_dst(s, EIR_RC_VEC, dst, "shuffle dst");
    if (st <= 0) {
        return st;
    }
    s->F->v[dst] = res;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static V128 insert_vec_lane(EirType rty, EirType ety, V128 base, uint64_t lane, EirVal elt) {
    unsigned ebits = eir_type_bits(ety);
    uint64_t elt_bits = (eir_type_class(ety) == EIR_RC_VEC) ? elt.v.lo : elt.i;
    if (rty == EIR_T_V2F32) {
        base.hi = 0;
    }
    v128_set_lane(&base, ebits, (unsigned)lane, elt_bits & width_mask(ebits));
    return base;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int step_fmt_insertelt(EirStepCtx* s, EirOp op) {
    uint8_t tb = cur_u8(&s->co);
    EirType rty = (EirType)(tb & 0x0fu);
    EirType ety = (EirType)(tb >> 4);
    uint8_t flags = cur_u8(&s->co);
    int base_zero_or_poison = (flags & (EIR_INS_BASE_ZERO | EIR_INS_BASE_POISON)) != 0;
    unsigned dst = cur_slot(&s->cr);
    EirVal base = { 0, { 0, 0 } };
    EirVal elt = { 0, { 0, 0 } };
    uint64_t lane;
    int st;
    (void)op;

    if (!base_zero_or_poison
        && eir_val_decode_typed_operand(s, rty, (flags & EIR_INS_BASE_IMM) != 0, 0, &base, "insertelt base") != 0) {
        return -1;
    }
    lane = cur_uleb(&s->ci);
    if (eir_val_decode_typed_operand(s, ety, (flags & EIR_INS_ELT_IMM) != 0, 1, &elt, "insertelt elt") != 0) {
        return -1;
    }
    st = finish_decode_dst(s, EIR_RC_VEC, dst, "insertelt dst");
    if (st <= 0) {
        return st;
    }
    s->F->v[dst] = insert_vec_lane(rty, ety, base.v, lane, elt);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void write_extractelt_dst(EirFrame* F, EirType ety, unsigned dst, uint64_t bits) {
    if (eir_type_class(ety) == EIR_RC_VEC) {
        F->v[dst].lo = (ety == EIR_T_F32) ? (bits & UINT64_C(0xffffffff)) : bits;
        F->v[dst].hi = 0;
    } else {
        F->i[dst] = zext_to(bits, ety);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int step_fmt_extractelt(EirStepCtx* s, EirOp op) {
    uint8_t tb = cur_u8(&s->co);
    EirType ety = (EirType)(tb & 0x0fu);
    EirType vty = (EirType)(tb >> 4);
    unsigned dst = cur_slot(&s->cr);
    unsigned src = cur_slot(&s->cr);
    uint64_t lane = cur_uleb(&s->ci);
    int st;
    (void)op;

    st = finish_decode_dst(s, eir_type_class(ety), dst, "extractelt dst");
    if (st <= 0) {
        return st;
    }
    if (eir_val_check_slot(s, EIR_RC_VEC, src, "extractelt src") != 0) {
        return -1;
    }
    write_extractelt_dst(s->F, ety, dst, v128_lane(s->F->v[src], eir_type_bits(eir_vec_elem(vty)), (unsigned)lane));
    return 0;
}

typedef int (*EirStepFmtFn)(EirStepCtx* s, EirOp op);

static const EirStepFmtFn s_step_handlers[] = {
    [EIR_FMT_VAL] = step_fmt_val,
    [EIR_FMT_LOAD] = step_fmt_load,
    [EIR_FMT_STORE] = step_fmt_store,
    [EIR_FMT_MEMSET] = step_fmt_memset,
    [EIR_FMT_ALLOCA] = step_fmt_alloca,
    [EIR_FMT_CMP] = step_fmt_cmp,
    [EIR_FMT_BR] = step_fmt_br,
    [EIR_FMT_BR_COND] = step_fmt_br_cond,
    [EIR_FMT_BR_CMP] = step_fmt_br_cmp,
    [EIR_FMT_SWITCH] = step_fmt_switch,
    [EIR_FMT_RET] = step_fmt_ret,
    [EIR_FMT_NULLARY] = step_fmt_nullary,
    [EIR_FMT_MOV] = step_fmt_mov,
    [EIR_FMT_MOV_IMM] = step_fmt_mov_imm,
    [EIR_FMT_PCOPY] = step_fmt_pcopy,
    [EIR_FMT_CALL_MATH] = step_fmt_call_math_wrap,
    [EIR_FMT_CALL_RUNTIME] = step_fmt_call_runtime_wrap,
    [EIR_FMT_CALL_INTERNAL] = step_fmt_call_direct_wrap,
    [EIR_FMT_TAIL_CALL] = step_fmt_call_direct_wrap,
    [EIR_FMT_CALL_INDIRECT] = step_fmt_call_indirect_wrap,
    [EIR_FMT_TAIL_CALL_INDIRECT] = step_fmt_call_indirect_wrap,
    [EIR_FMT_SHUFFLE] = step_fmt_shuffle,
    [EIR_FMT_INSERTELT] = step_fmt_insertelt,
    [EIR_FMT_EXTRACTELT] = step_fmt_extractelt,
};

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir_interp_step(EirStepCtx* s) {
    uint8_t opb = cur_u8(&s->co);
    EirOp op;
    EirFmt fmt;
    if (s->co.overrun) {
        return eir_ifail(s->err, s->errlen, "EIR ops stream overrun");
    }
    if (opb >= EIR_OP_COUNT) {
        return eir_ifailf(s->err, s->errlen, "unknown EIR opcode %u", (unsigned)opb);
    }
    op = (EirOp)opb;
    fmt = eir_op_fmt(op);
    return s_step_handlers[fmt](s, op);
}
