// ember_eir2_jit_x64.c — single-pass x86-64 (SSE2 + SSE4.1) JIT backend for
// Ember IR v2 (EIR2_VERSION = 6, ADR 0008, issue #135).
//
// Register roles (System V AMD64):
//   r15         : pinned flat-memory base (host pointer to guest VA 0)
//   rsp         : machine stack (16-aligned inside every function with calls/slots)
//   r11 (S0G)   : scratch GPR 0 (never SysV callee-saved)
//   rcx (S1G)   : scratch GPR 1 / variable shift count
//   rax rbx rdx rsi rdi rbp r8 r9 r10 r12 r13 r14 : EIR v2 INT slots 0..11
//   [rsp+home]  : EIR v2 INT slots 12..N (tight per-function frame slots)
//   xmm0..xmm11 : EIR v2 VEC slots 0..11
//   [rsp+home]  : EIR v2 VEC slots 12..N (tight 16-byte per-function frame slots)
//   xmm12..15   : scratch XMMs (S2X=12, S3X=13, S0X=14, S1X=15)
// /

#include "ember_eir2_jit_x64_internal.h"

#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>

const int x64_int_slot[X64_NINT_REG] = { 0, 3, 2, 6, 7, 5, 8, 9, 10, 12, 13, 14 };
const uint8_t x64_fp_binop_opc[7] = { 0x58, 0x5C, 0x59, 0x5E, 0x00, 0x5D, 0x5F };
const int x64_shift_ext[3] = { 4, 5, 7 };

/* ---- Host CPU feature detection & error handling ------------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int x64_jit_host_has_sse41(void) {
    static atomic_int s_cached = -1;
    int cur = atomic_load_explicit(&s_cached, memory_order_relaxed);
    if (cur < 0) {
        cur = __builtin_cpu_supports("sse4.1") ? 1 : 0;
        atomic_store_explicit(&s_cached, cur, memory_order_relaxed);
    }
    return cur;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static atomic_int s_avx_override = -1;

void x64_jit_set_avx_override(int mode) {
    atomic_store_explicit(&s_avx_override, mode, memory_order_relaxed);
}

int x64_jit_host_has_avx(void) {
    int ov = atomic_load_explicit(&s_avx_override, memory_order_relaxed);
    if (ov >= 0) {
        return ov ? 1 : 0;
    }
    static atomic_int s_cached = -1;
    int cur = atomic_load_explicit(&s_cached, memory_order_relaxed);
    if (cur < 0) {
        cur = __builtin_cpu_supports("avx") ? 1 : 0;
        atomic_store_explicit(&s_cached, cur, memory_order_relaxed);
    }
    return cur;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int x64_jit_host_has_fma(void) {
    static atomic_int s_cached = -1;
    int cur = atomic_load_explicit(&s_cached, memory_order_relaxed);
    if (cur < 0) {
        cur = (__builtin_cpu_supports("avx") && __builtin_cpu_supports("fma")) ? 1 : 0;
        atomic_store_explicit(&s_cached, cur, memory_order_relaxed);
    }
    return cur;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int x64_jit_fail(X64Ctx* c, const char* msg) {
    if (c->err && c->errlen && !c->failed) {
        snprintf(c->err, c->errlen, "%s", msg);
    }
    c->failed = 1;
    return -1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int set_err_msg(char* err, size_t errlen, const char* msg) {
    if (err && errlen) {
        snprintf(err, errlen, "%s", msg);
    }
    return -1;
}

/* ---- Fixup & constant-pool helpers --------------------------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int x64_jit_grow(X64Ctx* c, void** buf, size_t* cap, size_t len, size_t elem_sz, const char* what) {
    if (len < *cap) {
        return 0;
    }
    size_t nc = *cap ? *cap * 2u : 64u;
    void* p = realloc(*buf, nc * elem_sz);
    if (!p) {
        return x64_jit_fail(c, what);
    }
    *buf = p;
    *cap = nc;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int x64_jit_patch_rel32(X64Ctx* c, size_t at, size_t target, size_t from, const char* what) {
    if (c->a.oom || at > c->a.len || c->a.len - at < 4u) {
        return x64_jit_fail(c, "code buffer OOM");
    }
    int64_t diff = (int64_t)target - (int64_t)from;
    if (diff < INT32_MIN || diff > INT32_MAX) {
        return x64_jit_fail(c, what);
    }
    int32_t rel = (int32_t)diff;
    memcpy(c->a.buf + at, &rel, 4);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int x64_jit_emit_rel32_entry(X64Ctx* c, size_t target, size_t base, const char* what) {
    int64_t diff = (int64_t)target - (int64_t)base;
    if (diff < INT32_MIN || diff > INT32_MAX) {
        return x64_jit_fail(c, what);
    }
    x64_e32(&c->a, (uint32_t)(int32_t)diff);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_add_fixup(X64Ctx* c, size_t at, uint32_t blk) {
    if (x64_jit_grow(c, (void**)&c->fx, &c->capfx, c->nfx, sizeof(X64Fixup), "out of memory (branch fixups)") < 0) {
        return;
    }
    c->fx[c->nfx].at = at;
    c->fx[c->nfx].blk = blk;
    c->nfx++;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void free_jtabs(X64Ctx* c) {
    for (size_t i = 0; i < c->njtabs; i++) {
        free(c->jtabs[i].targets);
    }
    c->njtabs = 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_add_jtab(X64Ctx* c, size_t lea_at, size_t lea_end, uint32_t count, uint32_t* targets) {
    if (x64_jit_grow(c, (void**)&c->jtabs, &c->capjtabs, c->njtabs, sizeof(X64JTab), "out of memory (jump tables)")
        < 0) {
        free(targets);
        return;
    }
    c->jtabs[c->njtabs].lea_at = lea_at;
    c->jtabs[c->njtabs].lea_end = lea_end;
    c->jtabs[c->njtabs].tbl_off = 0;
    c->jtabs[c->njtabs].count = count;
    c->jtabs[c->njtabs].targets = targets;
    c->njtabs++;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_add_call_fixup(X64Ctx* c, size_t at, uint32_t func) {
    if (x64_jit_grow(c, (void**)&c->cfx, &c->capcfx, c->ncfx, sizeof(X64CallFixup), "out of memory (call fixups)")
        < 0) {
        return;
    }
    c->cfx[c->ncfx].at = at;
    c->cfx[c->ncfx].func = func;
    c->ncfx++;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_add_icall_fixup(X64Ctx* c, size_t lea_at, size_t lea_end, uint32_t table_idx) {
    if (x64_jit_grow(c, (void**)&c->icfx, &c->capicfx, c->nicfx, sizeof(X64IcallFixup), "out of memory (icall fixups)")
        < 0) {
        return;
    }
    c->icfx[c->nicfx].lea_at = lea_at;
    c->icfx[c->nicfx].lea_end = lea_end;
    c->icfx[c->nicfx].table_idx = table_idx;
    c->nicfx++;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint32_t pool_intern(X64Ctx* c, Eir2JitV128 v) {
    uint32_t idx = 0;
    if (eir2_jit_pool_intern(&c->pool, v, &idx) < 0) {
        x64_jit_fail(c, "out of memory (constant pool)");
        return 0;
    }
    return idx;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_pool_rip_disp(X64Ctx* c, int reg, uint32_t idx, int imm) {
    x64_modrm(&c->a, 0, reg, 5);
    if (x64_jit_grow(c, (void**)&c->pfx, &c->cappfx, c->npfx, sizeof(X64PoolFixup), "out of memory (pool fixups)")
        < 0) {
        return;
    }
    size_t fi = c->npfx++;
    c->pfx[fi].at = c->a.len;
    c->pfx[fi].idx = idx;
    x64_e32(&c->a, 0);
    if (imm >= 0) {
        x64_e8(&c->a, (uint8_t)imm);
    }
    c->pfx[fi].end = c->a.len;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_sse_pool(X64Ctx* c, uint8_t pfx, uint8_t opc, int reg, Eir2JitV128 v) {
    uint32_t idx = pool_intern(c, v);
    if (c->failed) {
        return;
    }
    if (pfx) {
        x64_e8(&c->a, pfx);
    }
    x64_rex(&c->a, 0, reg, 0, 0, 0);
    x64_e8(&c->a, 0x0F);
    x64_e8(&c->a, opc);
    emit_pool_rip_disp(c, reg, idx, -1);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_vex_pool_op(X64Ctx* c, X64VexOp op, int reg, int nds, Eir2JitV128 v, int imm) {
    uint32_t idx = pool_intern(c, v);
    if (c->failed) {
        return;
    }
    x64_vex_prefix(&c->a, op, reg, nds, 0);
    x64_e8(&c->a, op.opc);
    emit_pool_rip_disp(c, reg, idx, imm);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_vex_pool(X64Ctx* c, uint8_t pfx, uint8_t opc, int reg, int nds, Eir2JitV128 v) {
    emit_vex_pool_op(c, (X64VexOp) { pfx, 1, 0, opc }, reg, nds, v, -1);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_vex_pool_imm(X64Ctx* c, X64VexOp op, int reg, int nds, Eir2JitV128 v, uint8_t imm) {
    emit_vex_pool_op(c, op, reg, nds, v, (int)imm);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_emit_branch(X64Ctx* c, int kind, uint32_t blk) {
    if (kind == 0) {
        x64_e8(&c->a, 0xE9);
    } else {
        x64_e8(&c->a, 0x0F);
        x64_e8(&c->a, (uint8_t)(0x80 + kind));
    }
    size_t at = c->a.len;
    x64_e32(&c->a, 0);
    x64_jit_add_fixup(c, at, blk);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_emit_branch_pair(X64Ctx* c, int cc, uint32_t t, uint32_t fl, uint32_t cur) {
    if (t == cur + 1u) {
        x64_jit_emit_branch(c, cc ^ 1, fl);
        return;
    }
    x64_jit_emit_branch(c, cc, t);
    if (fl != cur + 1u) {
        x64_jit_emit_branch(c, 0, fl);
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_emit_alloca_restore(X64Ctx* c) {
    x64_gpr_rsp(&c->a, 1, 0x8B, X64_S1G, c->alloca_ptr_off);
    x64_gpr_rsp(&c->a, 1, 0x8B, X64_S0G, c->alloca_save_off);
    x64_gpr_base(&c->a, 1, 0x89, X64_S0G, X64_S1G, 0);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

// Load target = tbl_base + *(int32_t*)(tbl_base + r11*4) into S0G (r11),
// clobbering S1G (rcx) with tbl_base. Records RIP-relative lea patch offsets.
void x64_jit_emit_rel32_table_load(X64Ctx* c, size_t* lea_at, size_t* lea_end) {
    x64_rex(&c->a, 1, X64_S1G, 0, 0, 0);
    x64_e8(&c->a, 0x8D);
    x64_modrm(&c->a, 0, X64_S1G, 5);
    *lea_at = c->a.len;
    x64_e32(&c->a, 0);
    *lea_end = c->a.len;
    x64_rex(&c->a, 1, X64_S0G, X64_S0G, X64_S1G, 0);
    x64_e8(&c->a, 0x63);
    x64_modrm(&c->a, 0, X64_S0G, 4);
    x64_e8(&c->a, (uint8_t)((2 << 6) | ((X64_S0G & 7) << 3) | (X64_S1G & 7)));
    x64_alu_rr(&c->a, 1, 0x01, X64_S0G, X64_S1G);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void x64_jit_emit_call_abs(X64Ctx* c, void* fn) {
    x64_mov_ri(&c->a, 1, X64_S0G, (uint64_t)(uintptr_t)fn);
    x64_rex(&c->a, 0, 0, 0, X64_S0G, 0);
    x64_e8(&c->a, 0xFF);
    x64_modrm(&c->a, 3, 2, X64_S0G); /* call r11 */
}

/* ---- Block scan & tight per-function frame sizing ------------------------ */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int record_next_block(X64Ctx* c, X64LowerCur* lc) {
    if (lc->blk + 1u >= c->nblk) {
        return x64_jit_fail(c, "more blocks than declared bb_count");
    }
    lc->blk++;
    c->bstart[lc->blk][0] = (uint32_t)(lc->co.p - c->m->ops);
    c->bstart[lc->blk][1] = (uint32_t)(lc->cr.p - c->m->regs);
    c->bstart[lc->blk][2] = (uint32_t)(lc->ci.p - c->m->imms);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int scan_blocks_loop(X64Ctx* c, X64LowerCur* lc) {
    while (lc->co.p < lc->co.end) {
        if (x64_jit_lower_one(c, lc) < 0) {
            return -1;
        }
        if (x64_cur_overrun(lc)) {
            return x64_jit_fail(c, "EIR v2 stream overrun during block scan");
        }
        if (lc->is_term && lc->co.p < lc->co.end && record_next_block(c, lc) < 0) {
            return -1;
        }
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int scan_blocks(X64Ctx* c) {
    const Eir2FuncEntry* fe = &c->cur_fe;
    if (fe->bb_count == 0) {
        return x64_jit_fail(c, "function has zero basic blocks");
    }
    c->nblk = fe->bb_count;
    if (eir2_jit_ensure_blk_tables(&c->bstart, &c->blk_code, &c->capblk, c->nblk) < 0) {
        return x64_jit_fail(c, "out of memory (block tables)");
    }

    X64LowerCur lc = { 0 };
    eir2_jit_cur_init(&lc.co, c->m->ops, fe->ops_off, fe->ops_len);
    eir2_jit_cur_init(&lc.cr, c->m->regs, fe->regs_off, fe->regs_len);
    eir2_jit_cur_init(&lc.ci, c->m->imms, fe->imms_off, fe->imms_len);

    c->bstart[0][0] = fe->ops_off;
    c->bstart[0][1] = fe->regs_off;
    c->bstart[0][2] = fe->imms_off;

    if (scan_blocks_loop(c, &lc) < 0) {
        return -1;
    }
    if (lc.blk + 1u != c->nblk) {
        return x64_jit_fail(c, "decoded block count != bb_count");
    }
    if (lc.cr.p != lc.cr.end || lc.ci.p != lc.ci.end) {
        return x64_jit_fail(c, "function body not fully consumed");
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int func_needs_xfer(const X64Ctx* c) {
    if (c->cur_n_int_p > X64_NINT_REG || c->cur_n_vec_p > X64_NVEC_REG) {
        return 1;
    }
    return c->cur_n_int_r > X64_NINT_REG || c->cur_n_vec_r > X64_NVEC_REG;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint32_t alloc_csave_slots(int32_t* offs, unsigned count, uint16_t mask, uint32_t stride, uint32_t off) {
    for (unsigned s = 0; s < count; s++) {
        offs[s] = -1;
        if ((mask >> s) & 1u) {
            offs[s] = (int32_t)off;
            off += stride;
        }
    }
    return off;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint32_t alloc_opt_slot(int active, uint32_t size, int32_t* out_off, uint32_t off) {
    if (!active) {
        *out_off = -1;
        return off;
    }
    *out_off = (int32_t)off;
    return off + size;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void mark_prologue_csave_masks(X64Ctx* c) {
    if (func_needs_xfer(c)) {
        c->need_xfer = 1;
    }
    if (!c->has_alloca && !c->need_xfer) {
        return;
    }
    c->has_any_call = 1;
    unsigned nip = c->cur_n_int_p < X64_NINT_REG ? c->cur_n_int_p : X64_NINT_REG;
    unsigned nvp = c->cur_n_vec_p < X64_NVEC_REG ? c->cur_n_vec_p : X64_NVEC_REG;
    uint16_t ipm = (nip == 0) ? 0u : (uint16_t)(((1u << nip) - 1u) & X64_SYSV_CALLER_INT_MASK);
    uint16_t vpm = (nvp == 0) ? 0u : (uint16_t)((1u << nvp) - 1u);
    c->fn_csave_int_mask |= ipm;
    c->fn_csave_vec_mask |= vpm;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint32_t align_frame_bytes(uint32_t off, int has_any_call) {
    if (off == 0 && !has_any_call) {
        return 0;
    }
    uint32_t rem = off & 15u;
    return (rem <= 8u) ? (off + (8u - rem)) : (off + (24u - rem));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void compute_frame_layout(X64Ctx* c) {
    mark_prologue_csave_masks(c);

    uint32_t off = 0;
    c->vtmp_off = 0;
    if (c->need_vtmp) {
        c->vtmp_off = (int32_t)off;
        off += 64u;
    }
    off = alloc_csave_slots(c->csave_vec_off, X64_NVEC_REG, c->fn_csave_vec_mask, 16u, off);
    c->vec_home_base = (int32_t)off;
    uint32_t vec_sp = c->cur_ra ? c->cur_ra->vec_spill_count
                                : (c->cur_fe.vec_slots > X64_NVEC_REG ? c->cur_fe.vec_slots - X64_NVEC_REG : 0u);
    off += vec_sp * 16u;

    off = alloc_csave_slots(c->csave_int_off, X64_NINT_REG, c->fn_csave_int_mask, 8u, off);
    c->int_home_base = (int32_t)off;
    uint32_t int_sp = c->cur_ra ? c->cur_ra->int_spill_count
                                : (c->cur_fe.int_slots > X64_NINT_REG ? c->cur_fe.int_slots - X64_NINT_REG : 0u);
    off += int_sp * 8u;

    off = alloc_opt_slot(c->has_alloca, 8u, &c->alloca_save_off, off);
    off = alloc_opt_slot(c->has_alloca, 8u, &c->alloca_ptr_off, off);
    off = alloc_opt_slot(c->need_xfer, 8u, &c->xfer_ptr_off, off);
    off = alloc_opt_slot(c->has_icall, 8u, &c->icall_tmp_off, off);
    c->frame_bytes = align_frame_bytes(off, c->has_any_call);
}

/* ---- Per-function driver ------------------------------------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void count_sig_classes(const X64Ctx* c, uint32_t types_off, unsigned count, unsigned* out_int,
                              unsigned* out_vec) {
    unsigned ni = 0, nv = 0;
    for (unsigned i = 0; i < count; i++) {
        Eir2Type ty = (Eir2Type)c->m->sig_types[types_off + i];
        if (eir2_type_class(ty) == EIR2_RC_VEC) {
            nv++;
        } else {
            ni++;
        }
    }
    *out_int = ni;
    *out_vec = nv;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void reset_func_state(X64Ctx* c) {
    c->nfx = 0;
    free_jtabs(c);
    c->has_alloca = 0;
    c->need_xfer = 0;
    c->need_vtmp = 0;
    c->has_icall = 0;
    c->has_any_call = 0;
    c->fn_csave_int_mask = 0;
    c->fn_csave_vec_mask = 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_prologue_xfer_drain(X64Ctx* c) {
    if (c->cur_n_int_p <= X64_NINT_REG && c->cur_n_vec_p <= X64_NVEC_REG) {
        return;
    }
    X64Asm* a = &c->a;
    x64_gpr_rsp(a, 1, 0x8B, X64_S1G, c->xfer_ptr_off);
    for (unsigned s = X64_NINT_REG; s < c->cur_n_int_p; s++) {
        int32_t xoff = (int32_t)offsetof(Eir2JitXfer, i) + (int32_t)((s - X64_NINT_REG) * 8u);
        x64_gpr_base(a, 1, 0x8B, X64_S0G, X64_S1G, xoff);
        x64_jit_store_int_slot(c, s, X64_S0G);
    }
    for (unsigned s = X64_NVEC_REG; s < c->cur_n_vec_p; s++) {
        int32_t xoff = (int32_t)offsetof(Eir2JitXfer, v) + (int32_t)((s - X64_NVEC_REG) * 16u);
        x64_sse_base(a, 0x00, 0, 0x10, X64_S0X, X64_S1G, xoff);
        x64_jit_store_vec_slot(c, s, X64_S0X);
    }
}

static void append_param_remap_op(const X64Ctx* c, Eir2Type pt, int is_vec, unsigned idx, X64PcopyOp* mv,
                                  unsigned* nmv) {
    unsigned lim = is_vec ? X64_NVEC_REG : X64_NINT_REG;
    if (idx >= lim) {
        return;
    }
    unsigned dloc = is_vec ? x64_vec_loc(c, idx) : x64_int_loc(c, idx);
    if (dloc != idx) {
        mv[(*nmv)++] = (X64PcopyOp) { is_vec, is_vec ? pt : EIR2_T_I64, dloc, 0, idx, 0, 0 };
    }
}

static int emit_prologue_param_remap(X64Ctx* c) {
    if (!c->cur_ra) {
        return 0;
    }
    X64PcopyOp mv[X64_NINT_REG + X64_NVEC_REG];
    unsigned nmv = 0, ii = 0, vi = 0;
    for (unsigned i = 0; i < c->cur_sig.param_count; i++) {
        Eir2Type pt = (Eir2Type)c->m->sig_types[c->cur_sig.types_off + i];
        int is_vec = (eir2_type_class(pt) == EIR2_RC_VEC);
        append_param_remap_op(c, pt, is_vec, is_vec ? vi++ : ii++, mv, &nmv);
    }
    return nmv ? x64_jit_emit_pcopy_moves(c, mv, nmv) : 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_func_prologue(X64Ctx* c) {
    X64Asm* a = &c->a;
    x64_alloc_frame_probed(a, c->frame_bytes, X64_S0G);
    if (c->has_alloca || c->need_xfer) {
        unsigned nip = c->cur_n_int_p < X64_NINT_REG ? c->cur_n_int_p : X64_NINT_REG;
        unsigned nvp = c->cur_n_vec_p < X64_NVEC_REG ? c->cur_n_vec_p : X64_NVEC_REG;
        uint64_t ipm = (nip == 0) ? 0u : ((UINT64_C(1) << nip) - 1u);
        uint64_t vpm = (nvp == 0) ? 0u : ((UINT64_C(1) << nvp) - 1u);
        x64_jit_save_live_mask(c, ipm, vpm, 1);

        if (c->need_xfer) {
            x64_jit_emit_call_abs(c, (void*)eir2_jit_xfer_buf);
            x64_gpr_rsp(a, 1, 0x89, 0, c->xfer_ptr_off);
        }
        if (c->has_alloca) {
            x64_jit_emit_call_abs(c, (void*)eir2_jit_alloca_state);
            x64_gpr_rsp(a, 1, 0x89, 0, c->alloca_ptr_off);
            x64_gpr_base(a, 1, 0x8B, X64_S0G, 0, 0);
            x64_gpr_rsp(a, 1, 0x89, X64_S0G, c->alloca_save_off);
        }

        x64_jit_restore_live_mask(c, ipm, vpm, 0, 0, 1);
    }
    if (emit_prologue_param_remap(c) < 0) {
        return -1;
    }
    if (c->need_xfer) {
        emit_prologue_xfer_drain(c);
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

typedef struct {
    size_t code_len;
    size_t nfx;
    size_t npfx;
    size_t ncfx;
    size_t nicfx;
    size_t njtabs;
    uint32_t call_idx;
    uint8_t math_stubs_used;
} X64BlkSnap;

static X64BlkSnap snapshot_blk_state(const X64Ctx* c) {
    return (X64BlkSnap) {
        c->a.len, c->nfx, c->npfx, c->ncfx, c->nicfx, c->njtabs, c->call_idx, c->math_stubs_used,
    };
}

static void restore_blk_state(X64Ctx* c, const X64BlkSnap* s) {
    c->a.len = s->code_len;
    c->nfx = s->nfx;
    c->npfx = s->npfx;
    c->ncfx = s->ncfx;
    c->nicfx = s->nicfx;
    c->call_idx = s->call_idx;
    c->math_stubs_used = s->math_stubs_used;
    while (c->njtabs > s->njtabs) {
        free(c->jtabs[--c->njtabs].targets);
    }
}

static int emit_single_block_pass(X64Ctx* c, uint32_t b, uint32_t ops_end, uint32_t regs_end, uint32_t imms_end) {
    c->blk_code[b] = c->a.len;
    c->lastcmp.valid = 0;
    c->lastcmp_prev.valid = 0;
    c->lastzext.valid = 0;
    c->lastzext_prev.valid = 0;
    c->cur_narrow32 = (c->cur_ra && c->cur_ra->bb_narrow32_in && b < c->cur_ra->bb_count)
                          ? c->cur_ra->bb_narrow32_in[b]
                          : (c->cur_ra ? c->cur_ra->narrow32_int_mask : 0u);

    X64LowerCur lc = { 0 };
    lc.emit = 1;
    lc.blk = b;
    eir2_jit_cur_init(&lc.co, c->m->ops, c->bstart[b][0], ops_end - c->bstart[b][0]);
    eir2_jit_cur_init(&lc.cr, c->m->regs, c->bstart[b][1], regs_end - c->bstart[b][1]);
    eir2_jit_cur_init(&lc.ci, c->m->imms, c->bstart[b][2], imms_end - c->bstart[b][2]);

    for (;;) {
        if (x64_jit_lower_one(c, &lc) < 0 || c->failed) {
            return -1;
        }
        if (lc.is_term) {
            return c->a.oom ? x64_jit_fail(c, "code buffer OOM") : 0;
        }
    }
}

static int emit_single_block(X64Ctx* c, uint32_t b, uint32_t ops_end, uint32_t regs_end, uint32_t imms_end) {
    X64BlkSnap snap = snapshot_blk_state(c);
    x64_jit_cmp_block_begin(c, 0);
    if (emit_single_block_pass(c, b, ops_end, regs_end, imms_end) < 0) {
        return -1;
    }
    if (!x64_jit_cmp_pass0_finish(c)) {
        return 0;
    }
    restore_blk_state(c, &snap);
    x64_jit_cmp_block_begin(c, 1);
    return emit_single_block_pass(c, b, ops_end, regs_end, imms_end);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_single_jtab(X64Ctx* c, X64JTab* jt) {
    X64Asm* a = &c->a;
    while (a->len & 3u) {
        x64_e8(a, 0xCC);
    }
    size_t tbl_off = a->len;
    jt->tbl_off = tbl_off;
    for (uint32_t k = 0; k < jt->count; k++) {
        uint32_t blk_t = jt->targets[k];
        if (blk_t >= c->nblk) {
            return x64_jit_fail(c, "jump table target out of range");
        }
        if (x64_jit_emit_rel32_entry(c, c->blk_code[blk_t], tbl_off, "jump table entry exceeds rel32 range") < 0) {
            return -1;
        }
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_func_jtabs(X64Ctx* c) {
    for (size_t ti = 0; ti < c->njtabs; ti++) {
        if (emit_single_jtab(c, &c->jtabs[ti]) < 0) {
            return -1;
        }
    }
    return c->a.oom ? x64_jit_fail(c, "code buffer OOM") : 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int patch_func_jtabs(X64Ctx* c) {
    for (size_t ti = 0; ti < c->njtabs; ti++) {
        if (x64_jit_patch_rel32(c, c->jtabs[ti].lea_at, c->jtabs[ti].tbl_off, c->jtabs[ti].lea_end,
                                "jump table displacement exceeds rel32 range")
            < 0) {
            return -1;
        }
    }
    free_jtabs(c);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int patch_branch_fixups(X64Ctx* c) {
    for (size_t i = 0; i < c->nfx; i++) {
        if (c->fx[i].blk != X64_RET_TARGET && c->fx[i].blk >= c->nblk) {
            return x64_jit_fail(c, "branch fixup target out of range");
        }
        size_t target = (c->fx[i].blk == X64_RET_TARGET) ? c->epilogue_at : c->blk_code[c->fx[i].blk];
        if (x64_jit_patch_rel32(c, c->fx[i].at, target, c->fx[i].at + 4, "branch displacement exceeds rel32 range")
            < 0) {
            return -1;
        }
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_func_blocks(X64Ctx* c) {
    uint32_t ops_end = c->cur_fe.ops_off + c->cur_fe.ops_len;
    uint32_t regs_end = c->cur_fe.regs_off + c->cur_fe.regs_len;
    uint32_t imms_end = c->cur_fe.imms_off + c->cur_fe.imms_len;
    for (uint32_t b = 0; b < c->nblk; b++) {
        if (emit_single_block(c, b, ops_end, regs_end, imms_end) < 0) {
            return -1;
        }
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_func_epilogue(X64Ctx* c) {
    c->epilogue_at = c->a.len;
    if (!c->has_alloca && c->frame_bytes == 0) {
        return;
    }
    if (c->has_alloca) {
        x64_jit_emit_alloca_restore(c);
    }
    x64_adjust_rsp(&c->a, 0, c->frame_bytes);
    x64_e8(&c->a, 0xC3);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int prepare_func_frame(X64Ctx* c, uint32_t fi) {
    reset_func_state(c);
    c->cur_ra = (c->ra.funcs && fi < c->ra.func_count) ? &c->ra.funcs[fi] : NULL;
    if (eir2_jit_resolve_call_liveness(c->m, fi, c->cur_ra, X64_NINT_REG, X64_NVEC_REG, &c->liveness) < 0) {
        return x64_jit_fail(c, "out of memory computing call liveness");
    }
    c->call_idx = 0;
    if (scan_blocks(c) < 0) {
        return -1;
    }
    compute_frame_layout(c);
    if (c->frame_bytes > EIR2_JIT_MAX_FRAME_BYTES) {
        return x64_jit_fail(c, "function stack frame exceeds maximum");
    }
    return 0;
}

static int compile_function(X64Ctx* c, uint32_t fi) {
    x64_load_func(c->m, fi, &c->cur_fe);
    if (c->cur_fe.sig_idx >= c->m->sig_count) {
        return x64_jit_fail(c, "function sig_idx out of range");
    }
    x64_load_sig(c->m, c->cur_fe.sig_idx, &c->cur_sig);
    count_sig_classes(c, c->cur_sig.types_off, c->cur_sig.param_count, &c->cur_n_int_p, &c->cur_n_vec_p);
    count_sig_classes(c, c->cur_sig.types_off + c->cur_sig.param_count, c->cur_sig.ret_count, &c->cur_n_int_r,
                      &c->cur_n_vec_r);
    if (prepare_func_frame(c, fi) < 0 || x64_jit_cmp_prepare_func(c) < 0) {
        return -1;
    }

    c->func_code[fi] = c->a.len;
    if (emit_func_prologue(c) < 0) {
        return -1;
    }
    c->call_idx = 0;
    if (emit_func_blocks(c) < 0) {
        return -1;
    }
    emit_func_epilogue(c);
    if (emit_func_jtabs(c) < 0 || patch_func_jtabs(c) < 0) {
        return -1;
    }
    return patch_branch_fixups(c);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void ctx_free(X64Ctx* c) {
    free(c->a.buf);
    free(c->bstart);
    free(c->blk_code);
    free(c->fx);
    free_jtabs(c);
    free(c->jtabs);
    free(c->cfx);
    free(c->icfx);
    eir2_jit_pool_free(&c->pool);
    eir2_jit_func_liveness_free(&c->liveness);
    eir2_jit_regalloc_free(&c->ra);
    eir2_jit_ipra_free(&c->ipra);
    free(c->pfx);
    free(c->func_code);
    x64_jit_cmp_free(c);
}

/* ---- Module compiler helpers & entry point ------------------------------- */

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint32_t x64_mxcsr_mask(uint8_t flags) {
    return ((flags & EIR2_FLAG_FTZ) ? 0x8040u : 0u) | ((flags & EIR2_FLAG_RZ) ? 0x6000u : 0u);
}

static void emit_shim_prologue(X64Asm* a, uint32_t mxcsr_mask) {
    const uint32_t shim_scratch = mxcsr_mask ? 24u : 8u;
    /* Preserve SysV callee-saved GPRs: rbx, rbp, r12, r13, r14, r15. */
    x64_e8(a, 0x53);
    x64_e8(a, 0x55);
    x64_e8(a, 0x41);
    x64_e8(a, 0x54);
    x64_e8(a, 0x41);
    x64_e8(a, 0x55);
    x64_e8(a, 0x41);
    x64_e8(a, 0x56);
    x64_e8(a, 0x41);
    x64_e8(a, 0x57);
    x64_adjust_rsp(a, 1, shim_scratch);

    if (mxcsr_mask != 0u) {
        /* stmxcsr [rsp]; mov eax, [rsp]; or eax, mxcsr_mask; mov [rsp+4], eax; ldmxcsr [rsp+4] */
        static const uint8_t k_ftz_pre[7] = { 0x0F, 0xAE, 0x1C, 0x24, 0x8B, 0x04, 0x24 };
        static const uint8_t k_ftz_post[9] = { 0x89, 0x44, 0x24, 0x04, 0x0F, 0xAE, 0x54, 0x24, 0x04 };
        for (size_t i = 0; i < sizeof(k_ftz_pre); i++) {
            x64_e8(a, k_ftz_pre[i]);
        }
        x64_e8(a, 0x0D);
        x64_e32(a, mxcsr_mask);
        for (size_t i = 0; i < sizeof(k_ftz_post); i++) {
            x64_e8(a, k_ftz_post[i]);
        }
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_shim_epilogue(X64Asm* a, uint32_t mxcsr_mask) {
    const uint32_t shim_scratch = mxcsr_mask ? 24u : 8u;
    if (mxcsr_mask != 0u) {
        x64_e8(a, 0x0F);
        x64_e8(a, 0xAE);
        x64_e8(a, 0x14);
        x64_e8(a, 0x24); /* ldmxcsr [rsp] */
    }
    x64_adjust_rsp(a, 0, shim_scratch);
    x64_e8(a, 0x41);
    x64_e8(a, 0x5F);
    x64_e8(a, 0x41);
    x64_e8(a, 0x5E);
    x64_e8(a, 0x41);
    x64_e8(a, 0x5D);
    x64_e8(a, 0x41);
    x64_e8(a, 0x5C);
    x64_e8(a, 0x5D);
    x64_e8(a, 0x5B);
    x64_e8(a, 0xC3);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void emit_entry_shim(X64Ctx* c) {
    X64Asm* a = &c->a;
    const uint32_t mxcsr_mask = x64_mxcsr_mask(c->m->flags);
    emit_shim_prologue(a, mxcsr_mask);
    x64_mov_rr(a, 1, X64_HB, 7); /* mov r15, rdi (membase) */
    x64_e8(a, 0xE8);             /* call entry_func */
    x64_jit_add_call_fixup(c, a->len, c->m->entry_func);
    x64_e32(a, 0);
    emit_shim_epilogue(a, mxcsr_mask);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Host-ABI trampoline for HOST_PARALLEL_FOR workers:
//   void parallel_tramp(rdi=membase, rsi=fn_addr, edx=item_idx, ecx=ctx_va)

static void emit_parallel_tramp(X64Ctx* c) {
    X64Asm* a = &c->a;
    const uint32_t mxcsr_mask = x64_mxcsr_mask(c->m->flags);
    c->parallel_tramp_off = a->len;
    emit_shim_prologue(a, mxcsr_mask);
    x64_mov_rr(a, 1, X64_HB, 7);          /* mov r15, rdi (membase) */
    x64_mov_rr(a, 1, X64_S0G, 6);         /* mov r11, rsi (fn_addr) */
    x64_mov_rr(a, 0, x64_int_slot[0], 2); /* mov eax, edx (item_idx, zext32) */
    x64_mov_rr(a, 0, x64_int_slot[1], 1); /* mov ebx, ecx (ctx_va, zext32) */
    x64_rex(a, 0, 0, 0, X64_S0G, 0);
    x64_e8(a, 0xFF);
    x64_modrm(a, 3, 2, X64_S0G); /* call r11 */
    emit_shim_epilogue(a, mxcsr_mask);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int resolve_call_fixup_target(X64Ctx* c, uint32_t func, size_t* out_target) {
    uint32_t sid = 0xffffffffu - func;
    if (sid < X64_STUB_COUNT) {
        *out_target = c->math_stub_off[sid];
        return 0;
    }
    if (func >= c->m->func_count) {
        return x64_jit_fail(c, "internal call fixup target out of range");
    }
    *out_target = c->func_code[func];
    return 0;
}

static int patch_call_fixups(X64Ctx* c) {
    for (size_t i = 0; i < c->ncfx; i++) {
        size_t target = 0;
        if (resolve_call_fixup_target(c, c->cfx[i].func, &target) < 0) {
            return -1;
        }
        if (x64_jit_patch_rel32(c, c->cfx[i].at, target, c->cfx[i].at + 4,
                                "internal call displacement exceeds rel32 range")
            < 0) {
            return -1;
        }
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_single_icall_table(X64Ctx* c, uint32_t ti, size_t* out_base) {
    X64Asm* a = &c->a;
    Eir2IcallTableEntry te;
    memcpy(&te, c->m->icall_tables + (size_t)ti * sizeof(te), sizeof(te));
    while (a->len & 3u) {
        x64_e8(a, 0xCC);
    }
    size_t tbl_base = a->len;
    *out_base = tbl_base;
    for (uint32_t e = 0; e < te.entry_count; e++) {
        uint32_t fidx = c->m->icall_entries[te.entries_off + e];
        if (fidx >= c->m->func_count) {
            return x64_jit_fail(c, "icall table entry function index out of range");
        }
        if (x64_jit_emit_rel32_entry(c, c->func_code[fidx], tbl_base, "icall table entry exceeds rel32 range") < 0) {
            return -1;
        }
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_icall_tables(X64Ctx* c, size_t* icall_tbl_off) {
    for (uint32_t ti = 0; ti < c->m->icall_table_count; ti++) {
        if (emit_single_icall_table(c, ti, &icall_tbl_off[ti]) < 0) {
            return -1;
        }
    }
    return c->a.oom ? x64_jit_fail(c, "code buffer OOM") : 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int patch_icall_fixups(X64Ctx* c, const size_t* icall_tbl_off) {
    for (size_t i = 0; i < c->nicfx; i++) {
        uint32_t ti = c->icfx[i].table_idx;
        if (x64_jit_patch_rel32(c, c->icfx[i].lea_at, icall_tbl_off[ti], c->icfx[i].lea_end,
                                "icall table displacement exceeds rel32 range")
            < 0) {
            return -1;
        }
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_and_patch_icall_tables(X64Ctx* c, size_t* icall_tbl_off) {
    if (emit_icall_tables(c, icall_tbl_off) < 0) {
        return -1;
    }
    return patch_icall_fixups(c, icall_tbl_off);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int emit_and_patch_const_pool(X64Ctx* c) {
    X64Asm* a = &c->a;
    while (a->len & 15u) {
        x64_e8(a, 0xCC);
    }
    size_t pool_base = a->len;
    for (size_t i = 0; i < c->pool.count; i++) {
        x64_e64(a, c->pool.entries[i].lo);
        x64_e64(a, c->pool.entries[i].hi);
    }
    if (a->oom) {
        return x64_jit_fail(c, "code buffer OOM");
    }
    for (size_t i = 0; i < c->npfx; i++) {
        if (x64_jit_patch_rel32(c, c->pfx[i].at, pool_base + (size_t)c->pfx[i].idx * 16u, c->pfx[i].end,
                                "pool displacement exceeds rel32 range")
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
        x64_load_sig(m, te.sig_idx, &se);
        if (te.entry_count > 0
            && eir2_sig_is_parallel_worker(se.param_count, se.ret_count, m->sig_types + se.types_off)) {
            return 1;
        }
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int populate_parallel_targets(X64Ctx* c, Eir2JitModule* out) {
    const Eir2Module* m = c->m;
    if (c->parallel_tramp_off == 0) {
        return 0;
    }
    const void** targets = (const void**)calloc(m->icall_table_count, sizeof(const void*));
    if (!targets) {
        return x64_jit_fail(c, "out of memory (parallel targets)");
    }
    for (uint32_t ti = 0; ti < m->icall_table_count; ti++) {
        Eir2IcallTableEntry te;
        Eir2SigEntry se;
        memcpy(&te, m->icall_tables + (size_t)ti * sizeof(te), sizeof(te));
        x64_load_sig(m, te.sig_idx, &se);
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

static int map_executable_code(X64Ctx* c, size_t funcs_end, Eir2JitModule* out) {
    long pg = sysconf(_SC_PAGESIZE);
    if (pg <= 0) {
        pg = 4096;
    }
    size_t cap = (c->a.len + (size_t)pg - 1u) & ~((size_t)pg - 1u);
#if defined(__APPLE__)
    void* code = mmap(NULL, cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON | MAP_JIT, -1, 0);
    if (code == MAP_FAILED) {
        code = mmap(NULL, cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    }
#else
    void* code = mmap(NULL, cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
#endif
    if (code == MAP_FAILED) {
        return x64_jit_fail(c, "mmap code failed");
    }
    memcpy(code, c->a.buf, c->a.len);
    if (mprotect(code, cap, PROT_READ | PROT_EXEC) != 0) {
        munmap(code, cap);
        return x64_jit_fail(c, "mprotect code RX failed");
    }
    out->code = (uint8_t*)code;
    out->code_size = c->a.len;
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

static int compute_module_analyses(X64Ctx* c) {
    uint8_t math_caps
        = EIR2_JIT_MATH_INLINE_BASIC
          | (x64_jit_host_has_sse41() ? (EIR2_JIT_MATH_INLINE_ROUND | EIR2_JIT_MATH_INLINE_FMOD1
                                         | EIR2_JIT_MATH_INLINE_EXP2_F64 | EIR2_JIT_MATH_INLINE_SINCOS_F64)
                                      : 0u);
    const Eir2JitRegallocAbi x64_ra_abi = {
        X64_NINT_REG,
        X64_NVEC_REG,
        X64_SYSV_CALLER_INT_MASK,
        (UINT64_C(1) << X64_NVEC_REG) - 1u,
        (UINT64_C(1) << X64_NVEC_REG) - 1u,
        math_caps,
    };
    const Eir2JitIpraAbi x64_ipra_abi = {
        X64_NINT_REG,
        X64_NVEC_REG,
        X64_SYSV_CALLER_INT_MASK,
        (UINT64_C(1) << X64_NVEC_REG) - 1u,
        (UINT64_C(1) << X64_NVEC_REG) - 1u,
        math_caps,
    };
    if (eir2_jit_compute_regalloc(c->m, &x64_ra_abi, &c->ra) < 0) {
        return x64_jit_fail(c, "EIR v2 regalloc analysis failed");
    }
    if (eir2_jit_compute_ipra(c->m, &x64_ipra_abi, &c->ra, NULL, &c->ipra) < 0) {
        return x64_jit_fail(c, "EIR v2 IPRA analysis failed");
    }
    return 0;
}

static int emit_module_helpers(X64Ctx* c) {
    if (module_has_parallel_targets(c->m)) {
        emit_parallel_tramp(c);
    }
    if (c->math_stubs_used & X64_STUB_BIT(X64_STUB_EXP2)) {
        c->math_stub_off[X64_STUB_EXP2] = c->a.len;
        x64_jit_emit_exp2_stub(c);
    }
    if (c->math_stubs_used & (X64_STUB_BIT(X64_STUB_SIN) | X64_STUB_BIT(X64_STUB_COS))) {
        x64_jit_emit_sincos_stub(c);
    }
    if (c->failed) {
        return -1;
    }
    return c->a.oom ? x64_jit_fail(c, "code buffer OOM") : 0;
}

static int compile_module_body(X64Ctx* c, size_t* icall_tbl_off, Eir2JitModule* out) {
    if (compute_module_analyses(c) < 0) {
        return -1;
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
    if (emit_and_patch_icall_tables(c, icall_tbl_off) < 0 || emit_and_patch_const_pool(c) < 0) {
        return -1;
    }
    return map_executable_code(c, funcs_end, out);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int alloc_module_tables(X64Ctx* c, size_t** out_icall_off) {
    c->func_code = (size_t*)calloc(c->m->func_count, sizeof(size_t));
    *out_icall_off = c->m->icall_table_count ? (size_t*)calloc(c->m->icall_table_count, sizeof(size_t)) : NULL;
    if (!c->func_code || (c->m->icall_table_count && !*out_icall_off)) {
        return x64_jit_fail(c, "out of memory (module tables)");
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void ensure_err_message(const X64Ctx* c, int rc, char* err, size_t errlen) {
    if (rc >= 0 || c->failed) {
        return;
    }
    if (err && errlen && err[0] == 0) {
        snprintf(err, errlen, "compile failed");
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir2_jit_compile_module(const Eir2Module* m, Eir2JitModule* out, char* err, size_t errlen) {
    if (!m || !out) {
        return set_err_msg(err, errlen, "NULL module or output pointer");
    }
    memset(out, 0, sizeof(*out));
    if (m->func_count == 0 || m->entry_func >= m->func_count) {
        return set_err_msg(err, errlen, "invalid EIR v2 entry function");
    }

    X64Ctx c = { 0 };
    c.m = m;
    c.err = err;
    c.errlen = errlen;

    double t0 = eir2_jit_now_ms();
    int rc = -1;
    size_t* icall_tbl_off = NULL;
    if (alloc_module_tables(&c, &icall_tbl_off) == 0 && compile_module_body(&c, icall_tbl_off, out) == 0) {
        out->compile_ms = eir2_jit_now_ms() - t0;
        rc = 0;
    }

    ctx_free(&c);
    free(icall_tbl_off);
    ensure_err_message(&c, rc, err, errlen);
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
