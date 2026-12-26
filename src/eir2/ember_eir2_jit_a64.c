// ember_eir2_jit_a64.c — single-pass AArch64 (NEON) JIT backend driver for
// Ember IR v2 (EIR2_VERSION = 6, ADR 0008, issue #136): compiler context,
// fixup & pool management, block scan, frame layout, per-function compilation,
// host-ABI entry shim, and module W^X finalization.
// /

#include "ember_eir2_jit_a64_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <libkern/OSCacheControl.h>
#include <pthread.h>
#endif

/* ---- Error & dynamic table helpers --------------------------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int a64_jit_fail(A64Ctx* c, const char* msg) {
    if (c->err && c->errlen && !c->failed) {
        snprintf(c->err, c->errlen, "%s", msg);
    }
    c->failed = 1;
    return -1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int ctx_grow(A64Ctx* c, void** buf, size_t* cap, size_t len, size_t elem_sz, const char* what) {
    if (len < *cap) {
        return 0;
    }
    size_t nc = *cap ? *cap * 2u : 64u;
    void* p = realloc(*buf, nc * elem_sz);
    if (!p) {
        return a64_jit_fail(c, what);
    }
    *buf = p;
    *cap = nc;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void add_fixup(A64Ctx* c, int kind, int rt, size_t at, uint32_t blk) {
    if (ctx_grow(c, (void**)&c->fx, &c->capfx, c->nfx, sizeof(A64Fixup), "out of memory (branch fixups)") < 0) {
        return;
    }
    c->fx[c->nfx++] = (A64Fixup) { kind, rt, at, blk };
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void free_jtabs_from(A64Ctx* c, size_t from) {
    for (size_t i = from; i < c->njtabs; i++) {
        free(c->jtabs[i].targets);
        free(c->jtabs[i].target_code);
    }
    c->njtabs = from;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_add_jtab(A64Ctx* c, size_t adrp_at, uint32_t count, uint32_t* targets) {
    if (ctx_grow(c, (void**)&c->jtabs, &c->capjtabs, c->njtabs, sizeof(A64JTab), "out of memory (jump tables)") < 0) {
        free(targets);
        return;
    }
    c->jtabs[c->njtabs++] = (A64JTab) { adrp_at, 0, count, targets, NULL };
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_add_call_fixup(A64Ctx* c, size_t at, uint32_t func, int is_tail) {
    if (ctx_grow(c, (void**)&c->cfx, &c->capcfx, c->ncfx, sizeof(A64CallFixup), "out of memory (call fixups)") < 0) {
        return;
    }
    c->cfx[c->ncfx++] = (A64CallFixup) { at, func, is_tail };
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_add_icall_fixup(A64Ctx* c, size_t adrp_at, uint32_t table_idx) {
    if (ctx_grow(c, (void**)&c->icfx, &c->capicfx, c->nicfx, sizeof(A64IcallFixup), "out of memory (icall fixups)")
        < 0) {
        return;
    }
    c->icfx[c->nicfx++] = (A64IcallFixup) { adrp_at, table_idx };
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_pool_ldr(A64Ctx* c, int opc, int rt, Eir2JitV128 v) {
    uint32_t idx = 0;
    if (eir2_jit_pool_intern(&c->pool, v, &idx) < 0) {
        a64_jit_fail(c, "out of memory (constant pool)");
        return;
    }
    if (ctx_grow(c, (void**)&c->pfx, &c->cappfx, c->npfx, sizeof(A64PoolFixup), "out of memory (pool fixups)") < 0) {
        return;
    }
    int is_lit = (!c->force_adrp_pool && c->m->ops_size < (48u * 1024u)) ? 1 : 0;
    c->pfx[c->npfx++] = (A64PoolFixup) { c->a.len, opc, rt, idx, is_lit };
    a64_e32(&c->a, 0);
    if (!is_lit) {
        a64_e32(&c->a, 0);
        a64_gpr_set_zext(&c->a, A64_S3G, 0u);
    }
}

/* ---- Branch, trap, table & runtime call primitives ----------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int patch_adrp_add(A64Ctx* c, size_t adrp_at, size_t target, const char* what) {
    int64_t pages = ((int64_t)target >> 12) - ((int64_t)adrp_at >> 12);
    if (!a64_fits_signed(pages, 21)) {
        return a64_jit_fail(c, what);
    }
    a64_patch32(&c->a, adrp_at, a64_enc_adrp(A64_S1G, (int32_t)pages));
    uint32_t lo12 = (uint32_t)(target & 0xfffu);
    uint32_t add_w = (1u << 31) | (0x22u << 23) | (lo12 << 10) | ((uint32_t)A64_S1G << 5) | (uint32_t)A64_S1G;
    a64_patch32(&c->a, adrp_at + 4u, add_w);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_emit_branch(A64Ctx* c, int kind, uint32_t blk) {
    size_t at = c->a.len;
    a64_e32(&c->a, 0);
    add_fixup(c, kind, 0, at, blk);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_reg_branch(A64Ctx* c, int kind, int rt, uint32_t blk) {
    size_t at = c->a.len;
    a64_e32(&c->a, 0);
    add_fixup(c, kind, rt, at, blk);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

typedef struct {
    int k_take;
    int k_inv;
    int rt;
} A64BrSpec;

static void emit_reg_branch_pair(A64Ctx* c, const A64BrSpec* sp, uint32_t t, uint32_t fl, uint32_t cur) {
    if (t == cur + 1u) {
        emit_reg_branch(c, sp->k_inv, sp->rt, fl);
        return;
    }
    emit_reg_branch(c, sp->k_take, sp->rt, t);
    if (fl != cur + 1u) {
        a64_jit_emit_branch(c, A64_BR_UNCOND, fl);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_emit_branch_pair(A64Ctx* c, int cc, uint32_t t, uint32_t fl, uint32_t cur) {
    A64BrSpec sp = { cc, cc ^ 1, 0 };
    emit_reg_branch_pair(c, &sp, t, fl, cur);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_emit_tbz_branch_pair(A64Ctx* c, int rt, uint32_t t, uint32_t fl, uint32_t cur) {
    A64BrSpec sp = { A64_BR_TBNZ0, A64_BR_TBZ0, rt };
    emit_reg_branch_pair(c, &sp, t, fl, cur);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_emit_cbz_branch_pair(A64Ctx* c, int cbz_kind, int rt, uint32_t t, uint32_t fl, uint32_t cur) {
    int inv = (cbz_kind == A64_BR_CBZ32)    ? A64_BR_CBNZ32
              : (cbz_kind == A64_BR_CBNZ32) ? A64_BR_CBZ32
              : (cbz_kind == A64_BR_CBZ64)  ? A64_BR_CBNZ64
                                            : A64_BR_CBZ64;
    A64BrSpec sp = { cbz_kind, inv, rt };
    emit_reg_branch_pair(c, &sp, t, fl, cur);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_emit_trap(A64Ctx* c, uint32_t kind) {
    a64_mov_ri(&c->a, 0, kind);
    a64_jit_emit_call_abs(c, (void*)eir2_jit_rt_trap);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_emit_trap_unless(A64Ctx* c, int cc, uint32_t kind) {
    size_t skip = a64_hole(&c->a);
    a64_jit_emit_trap(c, kind);
    a64_patch_bcond(&c->a, skip, cc);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_emit_rel32_table_load(A64Ctx* c, size_t* adrp_at) {
    *adrp_at = c->a.len;
    a64_e32(&c->a, 0); /* adrp x17, table@PAGE */
    a64_e32(&c->a, 0); /* add  x17, x17, table@PAGEOFF */
    a64_gpr_set_zext(&c->a, A64_S1G, 0u);
    a64_ldrsw_reg_lsl2(&c->a, A64_S0G, A64_S1G, A64_S0G);
    a64_addsub_reg(&c->a, 1, 0, 0, A64_S0G, A64_S1G, A64_S0G, 0, 0);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_emit_call_abs(A64Ctx* c, void* fn) {
    a64_mov_ri(&c->a, A64_S0G, (uint64_t)(uintptr_t)fn);
    a64_blr(&c->a, A64_S0G);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void a64_jit_emit_alloca_restore(A64Ctx* c) {
    a64_jit_ldr_sp(&c->a, A64_LDST_X, A64_S1G, c->alloca_ptr_off);
    a64_jit_ldr_sp(&c->a, A64_LDST_X, A64_S0G, c->alloca_save_off);
    a64_ldst_uimm(&c->a, 3, 0, 0, A64_S0G, A64_S1G, 0);
}

/* ---- Block scan & tight per-function frame sizing ------------------------ */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void record_block_start(A64Ctx* c, uint32_t blk, const A64LowerCur* lc) {
    c->bstart[blk][0] = (uint32_t)(lc->co.p - c->m->ops);
    c->bstart[blk][1] = (uint32_t)(lc->cr.p - c->m->regs);
    c->bstart[blk][2] = (uint32_t)(lc->ci.p - c->m->imms);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int advance_block_if_term(A64Ctx* c, A64LowerCur* lc, uint32_t* blk) {
    if (!lc->is_term || lc->co.p >= lc->co.end) {
        return 0;
    }
    if (*blk + 1u >= c->nblk) {
        return a64_jit_fail(c, "more blocks than declared bb_count");
    }
    record_block_start(c, ++(*blk), lc);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int scan_blocks_loop(A64Ctx* c, A64LowerCur* lc) {
    uint32_t blk = 0;
    record_block_start(c, 0, lc);
    while (lc->co.p < lc->co.end) {
        lc->blk = blk;
        if (a64_jit_lower_one(c, lc) < 0) {
            return -1;
        }
        if (a64_cur_overrun(lc)) {
            return a64_jit_fail(c, "EIR v2 stream overrun during block scan");
        }
        if (advance_block_if_term(c, lc, &blk) < 0) {
            return -1;
        }
    }
    if (blk + 1u != c->nblk) {
        return a64_jit_fail(c, "decoded block count != bb_count");
    }
    if (lc->cr.p != lc->cr.end || lc->ci.p != lc->ci.end) {
        return a64_jit_fail(c, "function body not fully consumed");
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int scan_blocks(A64Ctx* c) {
    const Eir2FuncEntry* fe = &c->cur_fe;
    if (fe->bb_count == 0) {
        return a64_jit_fail(c, "function has zero basic blocks");
    }
    c->nblk = fe->bb_count;
    if (eir2_jit_ensure_blk_tables(&c->bstart, &c->blk_code, &c->capblk, c->nblk) < 0) {
        return a64_jit_fail(c, "out of memory (block tables)");
    }
    A64LowerCur lc = { 0 };
    eir2_jit_cur_init(&lc.co, c->m->ops, fe->ops_off, fe->ops_len);
    eir2_jit_cur_init(&lc.cr, c->m->regs, fe->regs_off, fe->regs_len);
    eir2_jit_cur_init(&lc.ci, c->m->imms, fe->imms_off, fe->imms_len);
    return scan_blocks_loop(c, &lc);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int32_t alloc_frame_slot(uint32_t* off, int needed, uint32_t bytes) {
    if (!needed) {
        return -1;
    }
    int32_t res = (int32_t)*off;
    *off += bytes;
    return res;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void alloc_csave_slots(int32_t* offs, unsigned count, uint32_t mask, uint32_t stride, uint32_t* off) {
    for (unsigned s = 0; s < count; s++) {
        offs[s] = alloc_frame_slot(off, (int)((mask >> s) & 1u), stride);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void mark_prologue_csave_masks(A64Ctx* c) {
    if (c->cur_n_int_p > A64_NINT_REG || c->cur_n_vec_p > A64_NVEC_REG) {
        c->need_xfer = 1;
    }
    if (!c->has_alloca && !c->need_xfer) {
        return;
    }
    c->has_any_call = 1;
    unsigned nip = c->cur_n_int_p < A64_NINT_REG ? c->cur_n_int_p : A64_NINT_REG;
    unsigned nvp = c->cur_n_vec_p < A64_NVEC_REG ? c->cur_n_vec_p : A64_NVEC_REG;
    uint32_t ipm = (nip == 0) ? 0u : (((1u << nip) - 1u) & A64_AAPCS_CALLER_INT_MASK);
    uint32_t vpm = (nvp == 0) ? 0u : ((1u << nvp) - 1u);
    /* Incoming vector params in ABI regs 0..nvp-1 may be 128-bit before remap. */
    c->cur_scalar_vec_hw_mask &= ~vpm;
    c->fn_csave_int_mask |= ipm;
    c->fn_csave_vec_mask |= vpm;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void alloc_vec_csave_group(A64Ctx* c, uint32_t mask, uint32_t stride, uint32_t align, uint32_t* off) {
    for (unsigned s = 0; s < A64_NVEC_REG; s++) {
        if ((mask >> s) & 1u) {
            *off = (*off + align - 1u) & ~(align - 1u);
            c->csave_vec_off[s] = (int32_t)*off;
            *off += stride;
        }
    }
}

static void alloc_vec_csave_slots(A64Ctx* c, uint32_t* off) {
    for (unsigned s = 0; s < A64_NVEC_REG; s++) {
        c->csave_vec_off[s] = -1;
    }
    alloc_vec_csave_group(c, c->fn_csave_vec_mask & ~c->cur_scalar_vec_hw_mask, 16u, 16u, off);
    alloc_vec_csave_group(c, c->fn_csave_vec_mask & c->cur_scalar_vec_hw_mask, 8u, 8u, off);
}

static int vec_spill_slot_is_scalar(const A64Ctx* c, uint32_t k) {
    return (c->cur_ra && c->cur_ra->vec_spill_is_scalar) ? (int)c->cur_ra->vec_spill_is_scalar[k] : 0;
}

static void place_vec_spill_group(A64Ctx* c, uint32_t nsp, int want_scalar, uint32_t stride, uint32_t* off) {
    for (uint32_t k = 0; k < nsp; k++) {
        if (vec_spill_slot_is_scalar(c, k) == want_scalar) {
            c->vec_home_offs[k] = (int32_t)*off;
            *off += stride;
        }
    }
}

static int alloc_vec_spill_homes(A64Ctx* c, uint32_t* off) {
    uint32_t nsp = c->cur_ra ? c->cur_ra->vec_spill_count
                             : (c->cur_fe.vec_slots > A64_NVEC_REG ? c->cur_fe.vec_slots - A64_NVEC_REG : 0u);
    if (nsp == 0) {
        c->vec_home_base = (int32_t)*off;
        return 0;
    }
    if (nsp > c->cap_vec_home_offs) {
        int32_t* g = (int32_t*)realloc(c->vec_home_offs, nsp * sizeof(int32_t));
        if (!g) {
            return a64_jit_fail(c, "out of memory (vec spill offsets)");
        }
        c->vec_home_offs = g;
        c->cap_vec_home_offs = nsp;
    }
    *off = (*off + 15u) & ~15u;
    c->vec_home_base = (int32_t)*off;
    place_vec_spill_group(c, nsp, 0, 16u, off);
    place_vec_spill_group(c, nsp, 1, 8u, off);
    return 0;
}

static int compute_frame_layout(A64Ctx* c) {
    mark_prologue_csave_masks(c);
    uint32_t off = 0;
    c->vtmp_off = alloc_frame_slot(&off, c->need_vtmp, 48u);
    alloc_vec_csave_slots(c, &off);
    c->lr_off = alloc_frame_slot(&off, c->has_any_call, 8u);
    c->alloca_save_off = alloc_frame_slot(&off, c->has_alloca, 8u);
    c->alloca_ptr_off = alloc_frame_slot(&off, c->has_alloca, 8u);
    c->xfer_ptr_off = alloc_frame_slot(&off, c->need_xfer, 8u);
    c->icall_tmp_off = alloc_frame_slot(&off, c->has_icall, 8u);
    alloc_csave_slots(c->csave_int_off, A64_NINT_REG, c->fn_csave_int_mask, 8u, &off);

    if (alloc_vec_spill_homes(c, &off) < 0) {
        return -1;
    }
    c->int_home_base = (int32_t)off;
    uint32_t int_sp = c->cur_ra ? c->cur_ra->int_spill_count
                                : (c->cur_fe.int_slots > A64_NINT_REG ? c->cur_fe.int_slots - A64_NINT_REG : 0u);
    off += int_sp * 8u;
    c->frame_bytes = (off + 15u) & ~15u;
    return 0;
}

/* ---- Per-function driver ------------------------------------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_prologue_xfer_drain(A64Ctx* c) {
    if (c->cur_n_int_p <= A64_NINT_REG && c->cur_n_vec_p <= A64_NVEC_REG) {
        return;
    }
    a64_jit_ldr_sp(&c->a, A64_LDST_X, A64_S1G, c->xfer_ptr_off);
    for (unsigned s = A64_NINT_REG; s < c->cur_n_int_p; s++) {
        uint32_t xoff = (uint32_t)offsetof(Eir2JitXfer, i) + (s - A64_NINT_REG) * 8u;
        a64_ldst_uimm(&c->a, 3, 0, 1, A64_S0G, A64_S1G, xoff / 8u);
        a64_jit_store_int_slot(c, s, A64_S0G);
    }
    for (unsigned s = A64_NVEC_REG; s < c->cur_n_vec_p; s++) {
        uint32_t xoff = (uint32_t)offsetof(Eir2JitXfer, v) + (s - A64_NVEC_REG) * 16u;
        a64_ldst_uimm(&c->a, 0, 1, 3, A64_S0X, A64_S1G, xoff / 16u);
        a64_jit_store_vec_slot(c, s, A64_S0X);
    }
}

static void append_param_remap_op(const A64Ctx* c, Eir2Type pt, int is_vec, unsigned idx, A64PcopyOp* mv,
                                  unsigned* nmv) {
    unsigned lim = is_vec ? A64_NVEC_REG : A64_NINT_REG;
    if (idx >= lim) {
        return;
    }
    unsigned dloc = is_vec ? a64_vec_loc(c, idx) : a64_int_loc(c, idx);
    if (dloc != idx) {
        mv[(*nmv)++] = (A64PcopyOp) { is_vec, is_vec ? pt : EIR2_T_I64, dloc, 0, idx, 0, 0 };
    }
}

static int emit_prologue_param_remap(A64Ctx* c) {
    if (!c->cur_ra) {
        return 0;
    }
    A64PcopyOp mv[A64_NINT_REG + A64_NVEC_REG];
    unsigned nmv = 0, ii = 0, vi = 0;
    for (unsigned i = 0; i < c->cur_sig.param_count; i++) {
        Eir2Type pt = (Eir2Type)c->m->sig_types[c->cur_sig.types_off + i];
        int is_vec = (eir2_type_class(pt) == EIR2_RC_VEC);
        append_param_remap_op(c, pt, is_vec, is_vec ? vi++ : ii++, mv, &nmv);
    }
    return nmv ? a64_jit_emit_pcopy_moves(c, mv, nmv) : 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_prologue_runtime_init(A64Ctx* c) {
    if (!c->has_alloca && !c->need_xfer) {
        return;
    }
    unsigned nip = c->cur_n_int_p < A64_NINT_REG ? c->cur_n_int_p : A64_NINT_REG;
    unsigned nvp = c->cur_n_vec_p < A64_NVEC_REG ? c->cur_n_vec_p : A64_NVEC_REG;
    uint64_t ipm = (nip == 0) ? 0u : ((UINT64_C(1) << nip) - 1u);
    uint64_t vpm = (nvp == 0) ? 0u : ((UINT64_C(1) << nvp) - 1u);
    a64_jit_save_live_mask(c, ipm, vpm, 1);

    if (c->need_xfer) {
        a64_jit_emit_call_abs(c, (void*)eir2_jit_xfer_buf);
        a64_jit_str_sp(&c->a, A64_LDST_X, 0, c->xfer_ptr_off);
    }
    if (c->has_alloca) {
        a64_jit_emit_call_abs(c, (void*)eir2_jit_alloca_state);
        a64_jit_str_sp(&c->a, A64_LDST_X, 0, c->alloca_ptr_off);
        a64_ldst_uimm(&c->a, 3, 0, 1, A64_S0G, 0, 0);
        a64_jit_str_sp(&c->a, A64_LDST_X, A64_S0G, c->alloca_save_off);
    }
    a64_jit_restore_live_mask(c, ipm, vpm, 0, 0, 1);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_function_blocks(A64Ctx* c) {
    uint32_t ops_end = c->cur_fe.ops_off + c->cur_fe.ops_len;
    uint32_t regs_end = c->cur_fe.regs_off + c->cur_fe.regs_len;
    uint32_t imms_end = c->cur_fe.imms_off + c->cur_fe.imms_len;

    for (uint32_t b = 0; b < c->nblk; b++) {
        c->blk_code[b] = c->a.len;
        a64_track_reset(&c->a);
        c->flags.valid = 0;
        A64LowerCur lc = { 0 };
        lc.emit = 1;
        lc.blk = b;
        eir2_jit_cur_init(&lc.co, c->m->ops, c->bstart[b][0], ops_end - c->bstart[b][0]);
        eir2_jit_cur_init(&lc.cr, c->m->regs, c->bstart[b][1], regs_end - c->bstart[b][1]);
        eir2_jit_cur_init(&lc.ci, c->m->imms, c->bstart[b][2], imms_end - c->bstart[b][2]);
        while (!lc.is_term) {
            if (a64_jit_lower_one(c, &lc) < 0 || c->failed) {
                return -1;
            }
        }
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int resolve_one_jtab(A64Ctx* c, A64JTab* jt) {
    jt->target_code = (size_t*)malloc(jt->count * sizeof(size_t));
    if (!jt->target_code) {
        return a64_jit_fail(c, "out of memory (jump table targets)");
    }
    for (uint32_t k = 0; k < jt->count; k++) {
        uint32_t blk_t = jt->targets[k];
        if (blk_t >= c->nblk) {
            return a64_jit_fail(c, "jump table target out of range");
        }
        jt->target_code[k] = c->blk_code[blk_t];
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int resolve_function_jtabs(A64Ctx* c, size_t jtab_start) {
    for (size_t ti = jtab_start; ti < c->njtabs; ti++) {
        if (resolve_one_jtab(c, &c->jtabs[ti]) < 0) {
            return -1;
        }
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int patch_tbz_fixup(A64Ctx* c, const A64Fixup* fx, int64_t words) {
    if (!a64_fits_signed(words, 14)) {
        return 1; /* retry function with b.cond fallback (+/-1 MiB range) */
    }
    a64_patch32(&c->a, fx->at, a64_enc_tbz0(fx->kind == A64_BR_TBNZ0, fx->rt, (int32_t)words));
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int patch_cond19_fixup(A64Ctx* c, const A64Fixup* fx, int64_t words) {
    if (!a64_fits_signed(words, 19)) {
        return a64_jit_fail(c, "conditional branch displacement exceeds a64 +/-1 MiB range");
    }
    if (fx->kind >= A64_BR_CBZ32 && fx->kind <= A64_BR_CBNZ64) {
        int sf = (fx->kind >= A64_BR_CBZ64);
        int nz = (fx->kind == A64_BR_CBNZ32 || fx->kind == A64_BR_CBNZ64);
        a64_patch32(&c->a, fx->at, a64_enc_cbz(sf, nz, fx->rt, (int32_t)words));
        return 0;
    }
    a64_patch32(&c->a, fx->at, a64_enc_bcond((int32_t)words, fx->kind));
    return 0;
}

static int patch_one_branch_fixup(A64Ctx* c, const A64Fixup* fx) {
    if (fx->blk != A64_RET_TARGET && fx->blk >= c->nblk) {
        return a64_jit_fail(c, "branch fixup target out of range");
    }
    size_t target = (fx->blk == A64_RET_TARGET) ? c->epilogue_at : c->blk_code[fx->blk];
    int64_t words = ((int64_t)target - (int64_t)fx->at) / 4;
    if (fx->kind == A64_BR_UNCOND) {
        if (!a64_fits_signed(words, 26)) {
            return a64_jit_fail(c, "branch displacement exceeds a64 +/-128 MiB range");
        }
        a64_patch32(&c->a, fx->at, a64_enc_b((int32_t)words));
        return 0;
    }
    if (fx->kind == A64_BR_TBZ0 || fx->kind == A64_BR_TBNZ0) {
        return patch_tbz_fixup(c, fx, words);
    }
    return patch_cond19_fixup(c, fx, words);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void reset_function_state(A64Ctx* c) {
    c->nfx = 0;
    c->no_tbz = 0;
    c->has_alloca = 0;
    c->need_xfer = 0;
    c->need_vtmp = 0;
    c->has_icall = 0;
    c->has_any_call = 0;
    c->hoists_saved = 0;
    c->fn_csave_int_mask = 0;
    c->fn_csave_vec_mask = 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void count_cur_param_classes(A64Ctx* c) {
    c->cur_n_int_p = 0;
    c->cur_n_vec_p = 0;
    for (unsigned i = 0; i < c->cur_sig.param_count; i++) {
        Eir2Type pt = (Eir2Type)c->m->sig_types[c->cur_sig.types_off + i];
        if (eir2_type_class(pt) == EIR2_RC_VEC) {
            c->cur_n_vec_p++;
        } else {
            c->cur_n_int_p++;
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_function_epilogue(A64Ctx* c) {
    c->epilogue_at = c->a.len;
    if (!c->has_alloca && !c->has_any_call && c->frame_bytes == 0) {
        return;
    }
    if (c->has_alloca) {
        a64_jit_emit_alloca_restore(c);
    }
    if (c->has_any_call) {
        a64_jit_ldr_sp(&c->a, A64_LDST_X, 30, c->lr_off);
    }
    a64_adjust_sp(&c->a, 0, c->frame_bytes, A64_S3G);
    a64_ret(&c->a);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int finalize_function_fixups(A64Ctx* c, size_t jtab_start) {
    if (c->a.oom) {
        return a64_jit_fail(c, "code buffer OOM");
    }
    if (c->a.range_err) {
        return a64_jit_fail(c, "local branch displacement out of range");
    }
    if (resolve_function_jtabs(c, jtab_start) < 0) {
        return -1;
    }
    for (size_t i = 0; i < c->nfx; i++) {
        int rc = patch_one_branch_fixup(c, &c->fx[i]);
        if (rc != 0) {
            return rc;
        }
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_stack_alloc_with_probe(A64Asm* a, uint32_t frame_bytes) {
    if (frame_bytes <= 4096u) {
        a64_adjust_sp(a, 1, frame_bytes, A64_S3G);
        return;
    }
    /* Probe every 4 KiB page while growing sp downward so large frames
     * (up to EIR2_JIT_MAX_FRAME_BYTES) cannot skip an OS stack guard page. */
    uint32_t pages = frame_bytes / 4096u;
    uint32_t rem = frame_bytes % 4096u;
    a64_mov_ri(a, A64_S3G, pages);
    size_t loop_at = a->len;
    a64_addsub_imm(a, 1, 1, 0, A64_SP, A64_SP, 1u, 1); /* sub sp, sp, #4096 */
    a64_ldst_uimm(a, 3, 0, 0, A64_ZR, A64_SP, 0);      /* str xzr, [sp] */
    a64_addsub_imm(a, 1, 1, 1, A64_S3G, A64_S3G, 1u, 0);
    int32_t back = (int32_t)(((int64_t)loop_at - (int64_t)a->len) / 4);
    a64_e32(a, a64_enc_bcond(back, A64_CC_NE));
    if (rem != 0u) {
        a64_adjust_sp(a, 1, rem, A64_S3G);
        a64_ldst_uimm(a, 3, 0, 0, A64_ZR, A64_SP, 0);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_function_body_pass(A64Ctx* c, uint32_t fi, size_t jtab_start) {
    c->func_code[fi] = c->a.len;
    c->hoists_saved = 0;
    emit_stack_alloc_with_probe(&c->a, c->frame_bytes);
    if (c->has_any_call) {
        a64_jit_str_sp(&c->a, A64_LDST_X, 30, c->lr_off);
    }
    emit_prologue_runtime_init(c);
    if (emit_prologue_param_remap(c) < 0) {
        return -1;
    }
    if (c->need_xfer) {
        emit_prologue_xfer_drain(c);
    }
    a64_jit_emit_prologue_hoists(c);
    c->call_idx = 0;
    if (emit_function_blocks(c) < 0) {
        return -1;
    }
    emit_function_epilogue(c);
    return finalize_function_fixups(c, jtab_start);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int compile_function(A64Ctx* c, uint32_t fi) {
    a64_load_func(c->m, fi, &c->cur_fe);
    if (c->cur_fe.sig_idx >= c->m->sig_count) {
        return a64_jit_fail(c, "function sig_idx out of range");
    }
    a64_load_sig(c->m, c->cur_fe.sig_idx, &c->cur_sig);
    count_cur_param_classes(c);
    reset_function_state(c);
    c->cur_ra = (c->ra.funcs && fi < c->ra.func_count) ? &c->ra.funcs[fi] : NULL;
    c->cur_licm = c->licm[fi];
    c->cur_scalar_vec_hw_mask
        = (uint32_t)((((c->cur_ra ? c->cur_ra->scalar_vec_hw_mask : 0u) | c->cur_licm.hoist_vec_mask)
                      & ~c->cur_licm.hoist_v128_mask)
                     & A64_ALL_HW_VEC_MASK);
    if (eir2_jit_resolve_call_liveness(c->m, fi, c->cur_ra, A64_NINT_REG, A64_NVEC_REG, &c->liveness) < 0) {
        return a64_jit_fail(c, "out of memory computing call liveness");
    }
    c->call_idx = 0;
    if (scan_blocks(c) < 0) {
        return -1;
    }
    if (compute_frame_layout(c) < 0) {
        return -1;
    }
    if (c->frame_bytes > EIR2_JIT_MAX_FRAME_BYTES) {
        return a64_jit_fail(c, "function stack frame exceeds maximum");
    }

    size_t code_start = c->a.len;
    size_t cfx_start = c->ncfx;
    size_t icfx_start = c->nicfx;
    size_t jtab_start = c->njtabs;
    size_t pfx_start = c->npfx;

    int rc = emit_function_body_pass(c, fi, jtab_start);
    if (rc == 1 && !c->no_tbz) {
        /* Function exceeded TBZ/TBNZ +/-32 KiB displacement; rewind and re-emit using b.cond. */
        c->a.len = code_start;
        c->nfx = 0;
        c->ncfx = cfx_start;
        c->nicfx = icfx_start;
        free_jtabs_from(c, jtab_start);
        c->npfx = pfx_start;
        c->no_tbz = 1;
        rc = emit_function_body_pass(c, fi, jtab_start);
    }
    return rc;
}

/* ---- Module compiler finalization stages & entry point ------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void ctx_free(A64Ctx* c) {
    free(c->a.buf);
    free(c->bstart);
    free(c->blk_code);
    free(c->fx);
    free_jtabs_from(c, 0);
    free(c->jtabs);
    free(c->cfx);
    free(c->icfx);
    eir2_jit_pool_free(&c->pool);
    eir2_jit_func_liveness_free(&c->liveness);
    eir2_jit_regalloc_free(&c->ra);
    eir2_jit_ipra_free(&c->ipra);
    free(c->licm);
    free(c->vec_home_offs);
    free(c->pfx);
    free(c->func_code);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_shim_callee_regs(A64Asm* a, int is_load) {
    for (int i = 0; i < 12; i += 2) {
        a64_ldp_stp64_sp(a, 0, is_load, 19 + i, 20 + i, i * 8);
    }
    for (int i = 0; i < 8; i += 2) {
        a64_ldp_stp64_sp(a, 1, is_load, 8 + i, 9 + i, 96 + i * 8);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint16_t a64_fpcr_mask_hi16(uint8_t flags) {
    /* High 16 bits of bits 31:16 of FPCR: FZ = bit 24 (0x0100), RMode=RZ = bits 23:22 (0x00C0). */
    return (uint16_t)(((flags & EIR2_FLAG_FTZ) ? 0x0100u : 0u) | ((flags & EIR2_FLAG_RZ) ? 0x00C0u : 0u));
}

static void emit_shim_prologue(A64Asm* a, uint16_t fpcr_hi16) {
    const uint32_t shim_frame = fpcr_hi16 ? 176u : 160u;
    a64_adjust_sp(a, 1, shim_frame, A64_S3G);
    emit_shim_callee_regs(a, 0);
    if (fpcr_hi16 != 0u) {
        a64_mrs_fpcr(a, A64_S0G);
        a64_jit_str_sp(a, A64_LDST_X, A64_S0G, 160);
        a64_mov_wide(a, 1, 2, A64_S1G, fpcr_hi16, 1); /* FPCR.FZ (bit 24) | FPCR.RMode=RZ (bits 23:22) */
        a64_logic_reg(a, 1, 1, A64_S0G, A64_S0G, A64_S1G);
        a64_msr_fpcr(a, A64_S0G);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_shim_epilogue(A64Asm* a, uint16_t fpcr_hi16) {
    const uint32_t shim_frame = fpcr_hi16 ? 176u : 160u;
    if (fpcr_hi16 != 0u) {
        a64_jit_ldr_sp(a, A64_LDST_X, A64_S0G, 160);
        a64_msr_fpcr(a, A64_S0G);
    }
    emit_shim_callee_regs(a, 1);
    a64_adjust_sp(a, 0, shim_frame, A64_S3G);
    a64_ret(a);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_entry_shim(A64Ctx* c) {
    A64Asm* a = &c->a;
    const uint16_t fpcr_hi16 = a64_fpcr_mask_hi16(c->m->flags);
    emit_shim_prologue(a, fpcr_hi16);
    a64_mov_rr(a, 1, HB, 0); /* x28 = membase */
    a64_jit_add_call_fixup(c, a->len, c->m->entry_func, 0);
    a64_e32(a, 0); /* bl entry_func */
    emit_shim_epilogue(a, fpcr_hi16);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Host-ABI trampoline for HOST_PARALLEL_FOR workers:
//   void parallel_tramp(x0=membase, x1=fn_addr, w2=item_idx, w3=ctx_va)

static void emit_parallel_tramp(A64Ctx* c) {
    A64Asm* a = &c->a;
    const uint16_t fpcr_hi16 = a64_fpcr_mask_hi16(c->m->flags);
    c->parallel_tramp_off = a->len;
    emit_shim_prologue(a, fpcr_hi16);
    a64_mov_rr(a, 1, HB, 0);              /* x28 = membase */
    a64_mov_rr(a, 1, A64_S0G, 1);         /* x16 = fn_addr */
    a64_mov_rr(a, 0, a64_int_slot[0], 2); /* w19 = item_idx (zext32) */
    a64_mov_rr(a, 0, a64_int_slot[1], 3); /* w20 = ctx_va (zext32) */
    a64_blr(a, A64_S0G);                  /* blr x16 */
    emit_shim_epilogue(a, fpcr_hi16);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int patch_pool_fixup(A64Ctx* c, size_t pool_base, const A64PoolFixup* fx) {
    static const A64LdstKind k_pool_kind[3] = { A64_LDST_S, A64_LDST_D, A64_LDST_Q };
    if (fx->opc < 0 || fx->opc > 2) {
        return a64_jit_fail(c, "invalid constant-pool load width");
    }
    size_t target = pool_base + (size_t)fx->idx * 16u;
    if (fx->is_lit) {
        int64_t words = ((int64_t)target - (int64_t)fx->at) / 4;
        if (!a64_fits_signed(words, 19)) {
            c->lit_overflow = 1;
            return -1;
        }
        a64_patch32(&c->a, fx->at, a64_enc_ldr_lit(fx->opc, 1, fx->rt, (int32_t)words));
        return 0;
    }
    int64_t pages = ((int64_t)target >> 12) - ((int64_t)fx->at >> 12);
    if (!a64_fits_signed(pages, 21)) {
        return a64_jit_fail(c, "constant-pool load exceeds a64 adrp +/-4 GiB range");
    }
    const A64LdstDesc* d = &a64_ldst_desc[k_pool_kind[fx->opc]];
    a64_patch32(&c->a, fx->at, a64_enc_adrp(A64_S3G, (int32_t)pages));
    a64_patch32(&c->a, fx->at + 4u,
                a64_enc_ldst_uimm(d->size, d->V, d->load_opc, fx->rt, A64_S3G, (uint32_t)(target & 0xfffu) / d->nb));
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_const_pool(A64Ctx* c) {
    A64Asm* a = &c->a;
    while (a->len & 15u) {
        a64_e32(a, 0x00000000u);
    }
    size_t pool_base = a->len;
    for (size_t i = 0; i < c->pool.count; i++) {
        a64_e64(a, c->pool.entries[i].lo);
        a64_e64(a, c->pool.entries[i].hi);
    }
    if (a->oom) {
        return a64_jit_fail(c, "code buffer OOM");
    }
    for (size_t i = 0; i < c->npfx; i++) {
        if (patch_pool_fixup(c, pool_base, &c->pfx[i]) < 0) {
            return -1;
        }
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_rel32_table(A64Ctx* c, const size_t* target_code, uint32_t count, size_t* out_tbl_off,
                            const char* range_msg) {
    A64Asm* a = &c->a;
    size_t tbl_base = a->len;
    *out_tbl_off = tbl_base;
    for (uint32_t k = 0; k < count; k++) {
        int64_t diff = (int64_t)target_code[k] - (int64_t)tbl_base;
        if (diff < INT32_MIN || diff > INT32_MAX) {
            return a64_jit_fail(c, range_msg);
        }
        a64_e32(a, (uint32_t)(int32_t)diff);
    }
    return a->oom ? a64_jit_fail(c, "code buffer OOM") : 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int resolve_call_fixup_target(A64Ctx* c, uint32_t func, size_t* out_target) {
    uint32_t sid = 0xffffffffu - func;
    if (sid < A64_STUB_COUNT) {
        *out_target = c->math_stub_off[sid];
        return 0;
    }
    if (func >= c->m->func_count) {
        return a64_jit_fail(c, "internal call fixup target out of range");
    }
    *out_target = c->func_code[func];
    return 0;
}

static int patch_call_fixups(A64Ctx* c) {
    for (size_t i = 0; i < c->ncfx; i++) {
        size_t target = 0;
        if (resolve_call_fixup_target(c, c->cfx[i].func, &target) < 0) {
            return -1;
        }
        int64_t words = ((int64_t)target - (int64_t)c->cfx[i].at) / 4;
        if (!a64_fits_signed(words, 26)) {
            return a64_jit_fail(c, "internal call displacement exceeds a64 +/-128 MiB range");
        }
        uint32_t w = c->cfx[i].is_tail ? a64_enc_b((int32_t)words) : a64_enc_bl((int32_t)words);
        a64_patch32(&c->a, c->cfx[i].at, w);
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_one_icall_table(A64Ctx* c, uint32_t ti, size_t* out_off) {
    const Eir2Module* m = c->m;
    Eir2IcallTableEntry te;
    memcpy(&te, m->icall_tables + (size_t)ti * sizeof(te), sizeof(te));
    size_t* targets = te.entry_count ? (size_t*)malloc((size_t)te.entry_count * sizeof(size_t)) : NULL;
    if (te.entry_count && !targets) {
        return a64_jit_fail(c, "out of memory (icall table targets)");
    }
    for (uint32_t e = 0; e < te.entry_count; e++) {
        uint32_t fidx = m->icall_entries[te.entries_off + e];
        if (fidx >= m->func_count) {
            free(targets);
            return a64_jit_fail(c, "icall table entry function index out of range");
        }
        targets[e] = c->func_code[fidx];
    }
    int rc = emit_rel32_table(c, targets, te.entry_count, out_off, "icall table entry exceeds rel32 range");
    free(targets);
    return rc;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_icall_tables(A64Ctx* c) {
    const Eir2Module* m = c->m;
    if (m->icall_table_count == 0) {
        return 0;
    }
    size_t* tbl_off = (size_t*)calloc(m->icall_table_count, sizeof(size_t));
    if (!tbl_off) {
        return a64_jit_fail(c, "out of memory (module tables)");
    }
    int rc = 0;
    for (uint32_t ti = 0; ti < m->icall_table_count && rc == 0; ti++) {
        rc = emit_one_icall_table(c, ti, &tbl_off[ti]);
    }
    for (size_t i = 0; i < c->nicfx && rc == 0; i++) {
        rc = patch_adrp_add(c, c->icfx[i].adrp_at, tbl_off[c->icfx[i].table_idx],
                            "icall table exceeds a64 adrp +/-4 GiB range");
    }
    free(tbl_off);
    return rc;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_switch_jtabs(A64Ctx* c) {
    for (size_t ti = 0; ti < c->njtabs; ti++) {
        if (emit_rel32_table(c, c->jtabs[ti].target_code, c->jtabs[ti].count, &c->jtabs[ti].tbl_off,
                             "jump table entry exceeds rel32 range")
            < 0) {
            return -1;
        }
        if (patch_adrp_add(c, c->jtabs[ti].adrp_at, c->jtabs[ti].tbl_off, "jump table exceeds a64 adrp +/-4 GiB range")
            < 0) {
            return -1;
        }
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int module_has_parallel_targets(const Eir2Module* m) {
    for (uint32_t ti = 0; ti < m->icall_table_count; ti++) {
        Eir2IcallTableEntry te;
        Eir2SigEntry se;
        memcpy(&te, m->icall_tables + (size_t)ti * sizeof(te), sizeof(te));
        a64_load_sig(m, te.sig_idx, &se);
        if (te.entry_count > 0
            && eir2_sig_is_parallel_worker(se.param_count, se.ret_count, m->sig_types + se.types_off)) {
            return 1;
        }
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int populate_parallel_targets(A64Ctx* c, Eir2JitModule* out) {
    const Eir2Module* m = c->m;
    if (c->parallel_tramp_off == 0) {
        return 0;
    }
    const void** targets = (const void**)calloc(m->icall_table_count, sizeof(const void*));
    if (!targets) {
        return a64_jit_fail(c, "out of memory (parallel targets)");
    }
    for (uint32_t ti = 0; ti < m->icall_table_count; ti++) {
        Eir2IcallTableEntry te;
        Eir2SigEntry se;
        memcpy(&te, m->icall_tables + (size_t)ti * sizeof(te), sizeof(te));
        a64_load_sig(m, te.sig_idx, &se);
        if (te.entry_count > 0
            && eir2_sig_is_parallel_worker(se.param_count, se.ret_count, m->sig_types + se.types_off)) {
            uint32_t fidx = m->icall_entries[te.entries_off];
            targets[ti] = out->code + c->func_code[fidx];
        }
    }
    out->parallel_tramp = (void (*)(uint8_t*, const void*, uint32_t, uint32_t))(out->code + c->parallel_tramp_off);
    out->parallel_targets = targets;
    out->parallel_target_count = m->icall_table_count;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int finalize_wx_mapping(A64Ctx* c, size_t funcs_end, Eir2JitModule* out) {
    A64Asm* a = &c->a;
    long pg = sysconf(_SC_PAGESIZE);
    size_t pgu = (pg > 0) ? (size_t)pg : 4096u;
    size_t cap = (a->len + pgu - 1u) & ~(pgu - 1u);
#if defined(__APPLE__)
    void* code = mmap(NULL, cap, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANON | MAP_JIT, -1, 0);
    if (code == MAP_FAILED) {
        return a64_jit_fail(c, "mmap MAP_JIT code failed");
    }
    pthread_jit_write_protect_np(0);
    memcpy(code, a->buf, a->len);
    pthread_jit_write_protect_np(1);
    sys_icache_invalidate(code, a->len);
#else
    void* code = mmap(NULL, cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (code == MAP_FAILED) {
        return a64_jit_fail(c, "mmap code failed");
    }
    memcpy(code, a->buf, a->len);
    if (mprotect(code, cap, PROT_READ | PROT_EXEC) != 0) {
        munmap(code, cap);
        return a64_jit_fail(c, "mprotect code RX failed");
    }
    __builtin___clear_cache((char*)code, (char*)code + a->len);
#endif
    out->code = (uint8_t*)code;
    out->code_size = a->len;
    out->code_text_size = funcs_end;
    out->code_cap = cap;
    out->flags = c->m->flags;
    out->entry = (void (*)(uint8_t*))code;
    if (populate_parallel_targets(c, out) < 0) {
        munmap(code, cap);
        memset(out, 0, sizeof(*out));
        return -1;
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int compute_module_analyses(A64Ctx* c) {
    enum {
        A64_MATH_CAPS = EIR2_JIT_MATH_INLINE_BASIC | EIR2_JIT_MATH_INLINE_ROUND | EIR2_JIT_MATH_INLINE_ROUND_AWAY
        | EIR2_JIT_MATH_INLINE_FMOD1 | EIR2_JIT_MATH_INLINE_EXP2_F64 | EIR2_JIT_MATH_INLINE_SINCOS_F64
    };
    static const Eir2JitRegallocAbi k_a64_ra_abi = {
        A64_NINT_REG,        A64_NVEC_REG,  A64_AAPCS_CALLER_INT_MASK, A64_AAPCS_CALLER_VEC_SCALAR_MASK,
        A64_ALL_HW_VEC_MASK, A64_MATH_CAPS,
    };
    static const Eir2JitLicmAbi k_a64_licm_abi = {
        A64_NINT_REG, A64_NVEC_REG, A64_AAPCS_CALLER_INT_MASK, A64_AAPCS_CALLER_VEC_SCALAR_MASK,
        1,            1,            A64_MATH_CAPS,             1,
        1,
    };
    static const Eir2JitIpraAbi k_a64_ipra_abi = {
        A64_NINT_REG,  A64_NVEC_REG, A64_AAPCS_CALLER_INT_MASK, A64_ALL_HW_VEC_MASK, A64_AAPCS_CALLER_VEC_SCALAR_MASK,
        A64_MATH_CAPS,
    };
    if (eir2_jit_compute_regalloc(c->m, &k_a64_ra_abi, &c->ra) < 0) {
        return a64_jit_fail(c, "EIR v2 regalloc analysis failed");
    }
    c->licm = (Eir2JitFuncLicm*)calloc(c->m->func_count, sizeof(Eir2JitFuncLicm));
    Eir2JitFuncClobber* extra = (Eir2JitFuncClobber*)calloc(c->m->func_count, sizeof(Eir2JitFuncClobber));
    if (!c->licm || !extra) {
        free(extra);
        return a64_jit_fail(c, "out of memory (LICM/IPRA tables)");
    }
    int rc = 0;
    for (uint32_t fi = 0; fi < c->m->func_count; fi++) {
        if (eir2_jit_compute_licm(c->m, fi, &k_a64_licm_abi, &c->ra.funcs[fi], &c->licm[fi]) < 0) {
            rc = a64_jit_fail(c, "EIR v2 LICM analysis failed");
            break;
        }
        extra[fi].int_clobber = c->licm[fi].hoist_int_mask;
        extra[fi].vec_clobber = c->licm[fi].hoist_vec_mask;
        extra[fi].vec_scalar_clobber = c->licm[fi].hoist_vec_mask;
    }
    if (rc == 0 && eir2_jit_compute_ipra(c->m, &k_a64_ipra_abi, &c->ra, extra, &c->ipra) < 0) {
        rc = a64_jit_fail(c, "EIR v2 IPRA analysis failed");
    }
    free(extra);
    return rc;
}

static int emit_module_helpers(A64Ctx* c) {
    if (module_has_parallel_targets(c->m)) {
        emit_parallel_tramp(c);
    }
    if (c->math_stubs_used & A64_STUB_BIT(A64_STUB_EXP2)) {
        c->math_stub_off[A64_STUB_EXP2] = c->a.len;
        a64_jit_emit_exp2_stub(c);
    }
    if (c->math_stubs_used & (A64_STUB_BIT(A64_STUB_SIN) | A64_STUB_BIT(A64_STUB_COS))) {
        a64_jit_emit_sincos_stub(c);
    }
    if (c->failed) {
        return -1;
    }
    if (c->a.oom) {
        return a64_jit_fail(c, "code buffer OOM");
    }
    if (c->a.range_err) {
        return a64_jit_fail(c, "local branch displacement out of range");
    }
    return 0;
}

static int compile_module_body(A64Ctx* c, Eir2JitModule* out) {
    if (compute_module_analyses(c) < 0) {
        return -1;
    }
    c->func_code = (size_t*)calloc(c->m->func_count, sizeof(size_t));
    if (!c->func_code) {
        return a64_jit_fail(c, "out of memory (module tables)");
    }
    emit_entry_shim(c);
    for (uint32_t fi = 0; fi < c->m->func_count; fi++) {
        if (compile_function(c, fi) < 0) {
            return -1;
        }
    }
    if (emit_module_helpers(c) < 0 || patch_call_fixups(c) < 0) {
        return -1;
    }
    size_t funcs_end = c->a.len;
    if (emit_const_pool(c) < 0 || emit_icall_tables(c) < 0 || emit_switch_jtabs(c) < 0) {
        return -1;
    }
    return finalize_wx_mapping(c, funcs_end, out);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void write_err_msg(char* err, size_t errlen, const char* msg) {
    if (err && errlen) {
        snprintf(err, errlen, "%s", msg);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int validate_compile_args(const Eir2Module* m, Eir2JitModule* out, char* err, size_t errlen) {
    if (!m || !out) {
        write_err_msg(err, errlen, "NULL module or output pointer");
        return -1;
    }
    memset(out, 0, sizeof(*out));
    if (m->func_count == 0 || m->entry_func >= m->func_count) {
        write_err_msg(err, errlen, "invalid EIR v2 entry function");
        return -1;
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir2_jit_compile_module(const Eir2Module* m, Eir2JitModule* out, char* err, size_t errlen) {
    if (validate_compile_args(m, out, err, errlen) < 0) {
        return -1;
    }
    double t0 = eir2_jit_now_ms();
    A64Ctx c = { 0 };
    c.m = m;
    c.err = err;
    c.errlen = errlen;

    int rc = compile_module_body(&c, out);
    if (rc < 0 && c.lit_overflow) {
        ctx_free(&c);
        memset(&c, 0, sizeof(c));
        c.m = m;
        c.err = err;
        c.errlen = errlen;
        c.force_adrp_pool = 1;
        rc = compile_module_body(&c, out);
    }
    if (rc == 0) {
        out->compile_ms = eir2_jit_now_ms() - t0;
    }
    ctx_free(&c);
    if (rc < 0 && !c.failed) {
        if (err && errlen && err[0] == 0) {
            snprintf(err, errlen, "compile failed");
        }
    }
    return rc;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir2_jit_module_free(Eir2JitModule* mod) {
    if (!mod) {
        return;
    }
    if (mod->code) {
        munmap(mod->code, mod->code_cap);
    }
    free((void*)mod->parallel_targets);
    memset(mod, 0, sizeof(*mod));
}
