/*
 * test_eir2_interp.c — synthetic semantics test suite for the dependency-free
 * EIR v2 C reference interpreter (issue #133, ADR 0008).
 *
 * Exercises:
 *   1. Authoritative C load-time validation gate rejection + 4 GiB OS
 *      guard-banded flat-memory reservation (RW window, PROT_NONE guard bands,
 *      OOB interpreter trap, and 64-bit base narrowing).
 *   2. Arbitrary validated slot counts (>12, >28, and >255 escaped slots,
 *      past legacy 14/12 register and 128-spill-slot caps) simultaneously live.
 *   3. Spilled PHIs via atomic PCOPY: 2-cycles, 3-cycles, mixed INT+VEC cycles,
 *      mixed reg+imm moves, and >64-move large PCOPY bundles (80-slot rotation).
 *   4. Multi-scalar/vector internal calls & returns (positional per-class ABI,
 *      mixed reg+imm args, immediate returns, recursive ALLOCA frame discipline,
 *      call-depth cap).
 *   5. Live-register bitmask metadata across CALL_INTERNAL, CALL_INDIRECT,
 *      CALL_MATH, and CALL_RUNTIME (slots 0..63 masked + slots >= 64 preserved),
 *      plus HOST_COMMIT and bounds-checked GSM_DECODE callbacks.
 *   6. TAIL_CALL and TAIL_CALL_INDIRECT: deep tail recursion (20,000 frames >
 *      256 call-depth limit) with per-iteration ALLOCA reclamation, mutual tail
 *      recursion, multi-return forwarding, and OOB TAIL_CALL_INDIRECT trapping.
 *   7. Valid and out-of-bounds CALL_INDIRECT (valid indices 0..N-1 plus OOB
 *      index == count, huge index, and negative i32 0xFFFFFFFF trapping).
 *   8. All scalar integer/FP ops, casts, control flow (BR, BR_COND, BR_CMP,
 *      SWITCH, TRAP, UNREACHABLE), and all 15 transcendental math callees.
 *   9. 128-bit SIMD (v4f32, v2f64, v4i32, v2i64, v2f32), scalar lane
 *      EXTRACTELT/INSERTELT (reg/IMM/ZERO/POISON bases), constant-source
 *      SHUFFLE (SRC0_IMM/SRC1_IMM/narrowing/widening/UNDEF), and vector casts.
 *  10. Module-level FTZ/DAZ flushing (EIR2_FLAG_FTZ on vs off for f32, f64,
 *      and v4f32 subnormals + host FP environment restoration after return and
 *      after trap).
 */

#include "test_eir2_interp_internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <signal.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

int g_interp_failures = 0;

/* ---- Dynamic byte buffer & EIR v2 synthetic module builder --------------- */

void buf_free(Buf* b) {
    free(b->data);
    memset(b, 0, sizeof(*b));
}

static void buf_reserve(Buf* b, size_t add) {
    if (b->len + add <= b->cap)
        return;
    size_t ncap = b->cap ? b->cap * 2 : 64;
    while (ncap < b->len + add)
        ncap *= 2;
    uint8_t* p = (uint8_t*)realloc(b->data, ncap);
    if (!p) {
        fprintf(stderr, "OOM in test builder\n");
        exit(2);
    }
    b->data = p;
    b->cap = ncap;
}

void buf_u8(Buf* b, uint8_t v) {
    buf_reserve(b, 1);
    b->data[b->len++] = v;
}

static void buf_bytes(Buf* b, const void* src, size_t n) {
    if (!n)
        return;
    buf_reserve(b, n);
    memcpy(b->data + b->len, src, n);
    b->len += n;
}

void buf_uleb(Buf* b, uint64_t v) {
    do {
        uint8_t byte = (uint8_t)(v & 0x7fu);
        v >>= 7;
        buf_u8(b, v ? (uint8_t)(byte | 0x80u) : byte);
    } while (v);
}

void buf_sleb(Buf* b, int64_t v) {
    int more = 1;
    while (more) {
        uint8_t byte = (uint8_t)(v & 0x7f);
        v >>= 7;
        if ((v == 0 && (byte & 0x40u) == 0) || (v == -1 && (byte & 0x40u) != 0))
            more = 0;
        else
            byte |= 0x80u;
        buf_u8(b, byte);
    }
}

void buf_slot(Buf* b, unsigned slot) {
    if (slot < EIR2_SLOT_ESCAPE) {
        buf_u8(b, (uint8_t)slot);
    } else {
        buf_u8(b, EIR2_SLOT_ESCAPE);
        buf_uleb(b, slot);
    }
}

void mod_init(ModBuild* mb) {
    memset(mb, 0, sizeof(*mb));
}

void mod_free(ModBuild* mb) {
    buf_free(&mb->sig_types);
    for (uint32_t i = 0; i < mb->func_count; i++) {
        buf_free(&mb->funcs[i].ops);
        buf_free(&mb->funcs[i].regs);
        buf_free(&mb->funcs[i].imms);
    }
}

uint32_t mod_add_v128(ModBuild* mb, const void* bytes16) {
    uint32_t idx = mb->v128_count++;
    memcpy(mb->v128_pool[idx], bytes16, 16);
    return idx;
}

uint32_t mod_add_f64(ModBuild* mb, double v) {
    uint32_t idx = mb->f64_count++;
    mb->f64_pool[idx] = v;
    return idx;
}

static uint32_t mod_add_f32(ModBuild* mb, float v) {
    uint32_t idx = mb->f32_count++;
    mb->f32_pool[idx] = v;
    return idx;
}

uint32_t mod_add_sig(ModBuild* mb, const Eir2Type* params, uint16_t nparam, const Eir2Type* rets, uint16_t nret) {
    uint32_t idx = mb->sig_count++;
    mb->sigs[idx].types_off = (uint32_t)mb->sig_types.len;
    mb->sigs[idx].param_count = nparam;
    mb->sigs[idx].ret_count = nret;
    for (uint16_t i = 0; i < nparam; i++)
        buf_u8(&mb->sig_types, (uint8_t)params[i]);
    for (uint16_t i = 0; i < nret; i++)
        buf_u8(&mb->sig_types, (uint8_t)rets[i]);
    return idx;
}

uint32_t mod_add_icall_table(ModBuild* mb, uint32_t sig_idx, const uint32_t* fidxs, uint32_t count) {
    uint32_t ti = mb->icall_table_count++;
    mb->icall_tables[ti].sig_idx = sig_idx;
    mb->icall_tables[ti].entries_off = mb->icall_entry_count;
    mb->icall_tables[ti].entry_count = count;
    for (uint32_t i = 0; i < count; i++)
        mb->icall_entries[mb->icall_entry_count++] = fidxs[i];
    return ti;
}

FuncBuild* mod_add_func(ModBuild* mb, uint32_t sig_idx, uint32_t bb_count, uint16_t int_slots, uint16_t vec_slots) {
    FuncBuild* f = &mb->funcs[mb->func_count++];
    memset(f, 0, sizeof(*f));
    f->sig_idx = sig_idx;
    f->bb_count = bb_count;
    f->int_slots = int_slots;
    f->vec_slots = vec_slots;
    return f;
}

Buf mod_finish(const ModBuild* mb) {
    Buf out = { 0 };
    Buf ops = { 0 }, regs = { 0 }, imms = { 0 };
    Eir2FuncEntry ftab[16];
    Eir2SectionHeader h;

    memset(ftab, 0, sizeof(ftab));
    for (uint32_t i = 0; i < mb->func_count; i++) {
        ftab[i].sig_idx = mb->funcs[i].sig_idx;
        ftab[i].ops_off = (uint32_t)ops.len;
        ftab[i].ops_len = (uint32_t)mb->funcs[i].ops.len;
        ftab[i].regs_off = (uint32_t)regs.len;
        ftab[i].regs_len = (uint32_t)mb->funcs[i].regs.len;
        ftab[i].imms_off = (uint32_t)imms.len;
        ftab[i].imms_len = (uint32_t)mb->funcs[i].imms.len;
        ftab[i].bb_count = mb->funcs[i].bb_count;
        ftab[i].int_slots = mb->funcs[i].int_slots;
        ftab[i].vec_slots = mb->funcs[i].vec_slots;
        buf_bytes(&ops, mb->funcs[i].ops.data, mb->funcs[i].ops.len);
        buf_bytes(&regs, mb->funcs[i].regs.data, mb->funcs[i].regs.len);
        buf_bytes(&imms, mb->funcs[i].imms.data, mb->funcs[i].imms.len);
    }

    memset(&h, 0, sizeof(h));
    h.magic[0] = EIR2_MAGIC0;
    h.magic[1] = EIR2_MAGIC1;
    h.magic[2] = EIR2_MAGIC2;
    h.magic[3] = EIR2_MAGIC3;
    h.version = EIR2_VERSION;
    h.flags = mb->flags;
    h.entry_func = mb->entry_func;
    h.func_count = mb->func_count;
    h.sig_count = mb->sig_count;
    h.icall_table_count = mb->icall_table_count;
    h.icall_entry_count = mb->icall_entry_count;
    h.v128_count = mb->v128_count;
    h.f64_count = mb->f64_count;
    h.f32_count = mb->f32_count;
    h.sig_types_size = (uint32_t)mb->sig_types.len;
    h.ops_size = (uint32_t)ops.len;
    h.regs_size = (uint32_t)regs.len;
    h.imms_size = (uint32_t)imms.len;

    buf_bytes(&out, &h, sizeof(h));
    if (mb->v128_count)
        buf_bytes(&out, mb->v128_pool, mb->v128_count * 16u);
    if (mb->f64_count)
        buf_bytes(&out, mb->f64_pool, mb->f64_count * sizeof(double));
    if (mb->f32_count)
        buf_bytes(&out, mb->f32_pool, mb->f32_count * sizeof(float));
    if (mb->sig_count)
        buf_bytes(&out, mb->sigs, mb->sig_count * sizeof(Eir2SigEntry));
    if (mb->sig_types.len)
        buf_bytes(&out, mb->sig_types.data, mb->sig_types.len);
    if (mb->icall_table_count)
        buf_bytes(&out, mb->icall_tables, mb->icall_table_count * sizeof(Eir2IcallTableEntry));
    if (mb->icall_entry_count)
        buf_bytes(&out, mb->icall_entries, mb->icall_entry_count * sizeof(uint32_t));
    if (mb->func_count)
        buf_bytes(&out, ftab, mb->func_count * sizeof(Eir2FuncEntry));
    buf_bytes(&out, ops.data, ops.len);
    buf_bytes(&out, regs.data, regs.len);
    buf_bytes(&out, imms.data, imms.len);

    buf_free(&ops);
    buf_free(&regs);
    buf_free(&imms);
    return out;
}

/* ---- Instruction emitter helpers ----------------------------------------- */

static uint8_t pack_ty(Eir2Type rty, Eir2Type aux) {
    return (uint8_t)(((unsigned)rty & 0xfu) | (((unsigned)aux & 0xfu) << 4));
}

void emit_mov_imm_i(FuncBuild* f, Eir2Type ty, unsigned dst, int64_t val) {
    buf_u8(&f->ops, (uint8_t)EIR2_OP_MOV_IMM);
    buf_u8(&f->ops, pack_ty(ty, ty));
    buf_slot(&f->regs, dst);
    buf_sleb(&f->imms, val);
}

void emit_mov_imm_pool(FuncBuild* f, Eir2Type ty, unsigned dst, uint32_t pool_idx) {
    buf_u8(&f->ops, (uint8_t)EIR2_OP_MOV_IMM);
    buf_u8(&f->ops, pack_ty(ty, ty));
    buf_slot(&f->regs, dst);
    buf_uleb(&f->imms, pool_idx);
}

static void emit_mov(FuncBuild* f, Eir2Type ty, unsigned dst, unsigned src) {
    buf_u8(&f->ops, (uint8_t)EIR2_OP_MOV);
    buf_u8(&f->ops, (uint8_t)ty);
    buf_slot(&f->regs, dst);
    buf_slot(&f->regs, src);
}

void emit_bin_rr(FuncBuild* f, Eir2Op op, Eir2Type ty, unsigned dst, unsigned a, unsigned b) {
    buf_u8(&f->ops, (uint8_t)op);
    buf_u8(&f->ops, pack_ty(ty, ty));
    buf_u8(&f->ops, 2);
    buf_slot(&f->regs, dst);
    buf_slot(&f->regs, a);
    buf_slot(&f->regs, b);
}

void emit_bin_ri(FuncBuild* f, Eir2Op op, Eir2Type ty, unsigned dst, unsigned a, int64_t imm) {
    buf_u8(&f->ops, (uint8_t)op);
    buf_u8(&f->ops, pack_ty(ty, ty));
    buf_u8(&f->ops, (uint8_t)(2u | EIR2_VAL_HAS_IMM));
    buf_u8(&f->ops, 0x02u);
    buf_slot(&f->regs, dst);
    buf_slot(&f->regs, a);
    buf_sleb(&f->imms, imm);
}

void emit_un_r(FuncBuild* f, Eir2Op op, Eir2Type rty, Eir2Type aux, unsigned dst, unsigned src) {
    buf_u8(&f->ops, (uint8_t)op);
    buf_u8(&f->ops, pack_ty(rty, aux));
    buf_u8(&f->ops, 1);
    buf_slot(&f->regs, dst);
    buf_slot(&f->regs, src);
}

static void emit_tri_rrr(FuncBuild* f, Eir2Op op, Eir2Type rty, Eir2Type aux, unsigned dst, unsigned a, unsigned b,
                         unsigned c) {
    buf_u8(&f->ops, (uint8_t)op);
    buf_u8(&f->ops, pack_ty(rty, aux));
    buf_u8(&f->ops, 3);
    buf_slot(&f->regs, dst);
    buf_slot(&f->regs, a);
    buf_slot(&f->regs, b);
    buf_slot(&f->regs, c);
}

void emit_store_abs(FuncBuild* f, Eir2Type ty, unsigned val_slot, int64_t addr) {
    buf_u8(&f->ops, (uint8_t)EIR2_OP_STORE);
    buf_u8(&f->ops, (uint8_t)ty);
    buf_u8(&f->ops, 0);
    buf_slot(&f->regs, val_slot);
    buf_sleb(&f->imms, addr);
}

static void emit_store_base(FuncBuild* f, Eir2Type ty, unsigned val_slot, unsigned base_slot, int64_t disp) {
    buf_u8(&f->ops, (uint8_t)EIR2_OP_STORE);
    buf_u8(&f->ops, (uint8_t)ty);
    buf_u8(&f->ops, EIR2_MEM_HAS_BASE);
    buf_slot(&f->regs, val_slot);
    buf_slot(&f->regs, base_slot);
    buf_sleb(&f->imms, disp);
}

static void emit_load_abs(FuncBuild* f, Eir2Type ty, unsigned dst, int64_t addr) {
    buf_u8(&f->ops, (uint8_t)EIR2_OP_LOAD);
    buf_u8(&f->ops, (uint8_t)ty);
    buf_u8(&f->ops, 0);
    buf_slot(&f->regs, dst);
    buf_sleb(&f->imms, addr);
}

static void emit_load_base(FuncBuild* f, Eir2Type ty, unsigned dst, unsigned base_slot, int64_t disp) {
    buf_u8(&f->ops, (uint8_t)EIR2_OP_LOAD);
    buf_u8(&f->ops, (uint8_t)ty);
    buf_u8(&f->ops, EIR2_MEM_HAS_BASE);
    buf_slot(&f->regs, dst);
    buf_slot(&f->regs, base_slot);
    buf_sleb(&f->imms, disp);
}

void emit_ret_void(FuncBuild* f) {
    buf_u8(&f->ops, (uint8_t)EIR2_OP_RET);
}

void emit_br(FuncBuild* f, uint32_t target) {
    buf_u8(&f->ops, (uint8_t)EIR2_OP_BR);
    buf_uleb(&f->imms, target);
}

static void emit_br_icmp_ri(FuncBuild* f, Eir2Type ty, uint8_t pred, unsigned lhs, int64_t rhs_imm, uint32_t t_tgt,
                            uint32_t f_tgt) {
    buf_u8(&f->ops, (uint8_t)EIR2_OP_BR_CMP);
    buf_u8(&f->ops, (uint8_t)ty);
    buf_u8(&f->ops, pred);
    buf_u8(&f->ops, EIR2_CMP_B_IMM);
    buf_slot(&f->regs, lhs);
    buf_sleb(&f->imms, rhs_imm);
    buf_uleb(&f->imms, t_tgt);
    buf_uleb(&f->imms, f_tgt);
}

static void emit_alloca(FuncBuild* f, unsigned dst, uint64_t size, uint64_t align) {
    buf_u8(&f->ops, (uint8_t)EIR2_OP_ALLOCA);
    buf_slot(&f->regs, dst);
    buf_uleb(&f->imms, size);
    buf_uleb(&f->imms, align);
}

/* ---- Execution helper over a 4 GiB guard-banded reservation -------------- */

int run_mod_guard(const ModBuild* mb, uint64_t usable, Eir2Mem* out_mem, Eir2ExecCtx* ctx_opt, char* err,
                  size_t errlen) {
    Buf pay = mod_finish(mb);
    int rc = -1;

    if (eir2_mem_reserve(out_mem, usable, err, errlen) != 0) {
        buf_free(&pay);
        return -1;
    }

    Eir2ExecCtx local_ctx;
    Eir2ExecCtx* ctx = ctx_opt ? ctx_opt : &local_ctx;
    if (!ctx_opt)
        memset(ctx, 0, sizeof(*ctx));
    ctx->mem = out_mem->base;
    ctx->mem_size = out_mem->usable;
    if (ctx->alloca_sp == 0 && out_mem->usable >= (2u << 20)) {
        ctx->alloca_sp = (uint32_t)out_mem->usable;
        ctx->alloca_limit = (uint32_t)(out_mem->usable - (1u << 20));
    }

    rc = eir2_exec_payload(pay.data, pay.len, ctx, err, errlen);
    buf_free(&pay);
    return rc;
}

uint32_t read_u32(const uint8_t* mem, uint32_t addr) {
    uint32_t v;
    memcpy(&v, mem + addr, 4);
    return v;
}

static uint64_t read_u64(const uint8_t* mem, uint32_t addr) {
    uint64_t v;
    memcpy(&v, mem + addr, 8);
    return v;
}

static float read_f32(const uint8_t* mem, uint32_t addr) {
    float v;
    memcpy(&v, mem + addr, 4);
    return v;
}

double read_f64(const uint8_t* mem, uint32_t addr) {
    double v;
    memcpy(&v, mem + addr, 8);
    return v;
}

/* ---- Test 1: Validation gate, 4 GiB guard-banded reservation & base narrow */

static int addr_is_ours(void* addr) {
#if defined(_WIN32)
    MEMORY_BASIC_INFORMATION mbi;
    if (VirtualQuery(addr, &mbi, sizeof(mbi)) == 0)
        return 0;
    return mbi.State == MEM_RESERVE;
#else
    long pg = sysconf(_SC_PAGESIZE);
    if (pg <= 0)
        pg = 4096;
    uintptr_t page = (uintptr_t)addr & ~(uintptr_t)(pg - 1);
    return mprotect((void*)page, (size_t)pg, PROT_NONE) == 0;
#endif
}

static void test_guard_reservation_and_validation_gate(void) {
    char err[256];
    Eir2Mem mem;
    CHECK(eir2_mem_reserve(&mem, 64u * 1024u, err, sizeof(err)) == 0, "eir2_mem_reserve failed: %s", err);
    CHECK(mem.usable >= 64u * 1024u, "usable window too small");
    CHECK(mem.reserved >= EIR2_MEM_GUARD + EIR2_MEM_RESERVE + EIR2_MEM_GUARD + EIR2_MEM_MAX_ACCESS,
          "reserved size missing guard bands");

    /* Verify RW window works and high VA 0xFFFFFFF0 / bottom guard -4096 are
     * owned by our mapping and unwritable (SIGSEGV in forked child on POSIX). */
    mem.base[0x100] = 0x5Au;
    CHECK(mem.base[0x100] == 0x5Au, "RW window write/read failed");
    CHECK(addr_is_ours(mem.base + 0xFFFFFFF0u), "0xFFFFFFF0 not inside 4 GiB reservation");
    CHECK(addr_is_ours(mem.base - 4096), "bottom guard page not inside reservation");

#if !defined(_WIN32)
    pid_t pid = fork();
    if (pid == 0) {
        volatile uint8_t* p = mem.base + 0xFFFFFFF0u;
        *p = 1;
        _exit(0);
    }
    int status = 0;
    CHECK(pid > 0 && waitpid(pid, &status, 0) == pid, "waitpid failed");
    CHECK(WIFSIGNALED(status) && WTERMSIG(status) == SIGSEGV, "expected SIGSEGV on guard band");
#endif

    /* Validation gate: reject def-before-use violation before execution. */
    ModBuild bad;
    mod_init(&bad);
    uint32_t s_void = mod_add_sig(&bad, NULL, 0, NULL, 0);
    FuncBuild* bf = mod_add_func(&bad, s_void, 1, 2, 0);
    emit_bin_rr(bf, EIR2_OP_ADD, EIR2_T_I32, 0, 1, 1); /* r1 undefined */
    emit_ret_void(bf);
    Buf bad_pay = mod_finish(&bad);
    Eir2ExecCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.mem = mem.base;
    ctx.mem_size = mem.usable;
    err[0] = 0;
    CHECK(eir2_exec_payload(bad_pay.data, bad_pay.len, &ctx, err, sizeof(err)) != 0,
          "validation gate failed to reject undefined slot read");
    CHECK(err[0] != 0, "expected diagnostic error message");
    buf_free(&bad_pay);
    mod_free(&bad);

    /* OOB store must fail cleanly in interpreter. */
    ModBuild oob;
    mod_init(&oob);
    s_void = mod_add_sig(&oob, NULL, 0, NULL, 0);
    FuncBuild* of = mod_add_func(&oob, s_void, 1, 1, 0);
    emit_mov_imm_i(of, EIR2_T_I32, 0, 42);
    emit_store_abs(of, EIR2_T_I32, 0, 0x20000); /* beyond 64 KiB usable */
    emit_ret_void(of);
    Buf oob_pay = mod_finish(&oob);
    CHECK(eir2_exec_payload(oob_pay.data, oob_pay.len, &ctx, err, sizeof(err)) != 0,
          "expected OOB store to return error");
    buf_free(&oob_pay);
    mod_free(&oob);

    /* 64-bit base narrowing: base = 0x3000000C0 lands at VA 0xC0 for store,
     * load, and memset (ADR 0006 §3 row 12). */
    ModBuild bn;
    mod_init(&bn);
    s_void = mod_add_sig(&bn, NULL, 0, NULL, 0);
    FuncBuild* nf = mod_add_func(&bn, s_void, 1, 2, 0);
    emit_mov_imm_i(nf, EIR2_T_I64, 0, (int64_t)UINT64_C(0x3000000C0));
    /* store.i32 [r0+0] = 0x5AFE5A7E (imm) */
    buf_u8(&nf->ops, (uint8_t)EIR2_OP_STORE);
    buf_u8(&nf->ops, (uint8_t)EIR2_T_I32);
    buf_u8(&nf->ops, EIR2_MEM_HAS_BASE | EIR2_STORE_VAL_IMM);
    buf_slot(&nf->regs, 0);
    buf_sleb(&nf->imms, 0);
    buf_sleb(&nf->imms, 0x5AFE5A7E);
    emit_load_base(nf, EIR2_T_I32, 1, 0, 4);
    emit_store_base(nf, EIR2_T_I32, 1, 0, 8);
    /* memset [r0+16], 0xAB, 12 */
    buf_u8(&nf->ops, (uint8_t)EIR2_OP_MEMSET);
    buf_u8(&nf->ops, EIR2_MEM_HAS_BASE);
    buf_slot(&nf->regs, 0);
    buf_sleb(&nf->imms, 16);
    buf_sleb(&nf->imms, 0xAB);
    buf_uleb(&nf->imms, 12);
    emit_ret_void(nf);
    uint32_t seed = 0x0C0FFEE1u;
    memcpy(mem.base + 0xC4, &seed, 4);
    Buf bn_pay = mod_finish(&bn);
    CHECK(eir2_exec_payload(bn_pay.data, bn_pay.len, &ctx, err, sizeof(err)) == 0, "base narrowing failed: %s", err);
    CHECK(read_u32(mem.base, 0xC0) == 0x5AFE5A7Eu, "narrowed store imm mismatch");
    CHECK(read_u32(mem.base, 0xC8) == 0x0C0FFEE1u, "narrowed load/store mismatch");
    for (unsigned i = 0; i < 12; i++)
        CHECK(mem.base[0xC0 + 16 + i] == 0xABu, "narrowed memset byte %u mismatch", i);
    buf_free(&bn_pay);
    mod_free(&bn);
    eir2_mem_free(&mem);
}

/* ---- Test 2: High live-slot pressure (>12, >28, and >255 escaped slots) -- */

static void test_high_slot_pressure_case(unsigned n_slots) {
    ModBuild mb;
    mod_init(&mb);
    uint32_t s_void = mod_add_sig(&mb, NULL, 0, NULL, 0);
    FuncBuild* f = mod_add_func(&mb, s_void, 1, (uint16_t)(n_slots + 1u), (uint16_t)(n_slots + 1u));

    /* Define all n_slots INT slots and n_slots VEC slots simultaneously live. */
    uint64_t expect_i = 0;
    double expect_d = 0.0;
    uint32_t idx_one = mod_add_f64(&mb, 1.0);
    uint32_t idx_step = mod_add_f64(&mb, 0.25);

    emit_mov_imm_pool(f, EIR2_T_F64, 0, idx_one);
    expect_d += 1.0;
    for (unsigned s = 0; s < n_slots; s++) {
        int64_t iv = (int64_t)(s * 3u + 7u);
        emit_mov_imm_i(f, EIR2_T_I64, s, iv);
        expect_i += (uint64_t)iv;
        if (s > 0) {
            /* v[s] = v[s-1] + 0.25 */
            buf_u8(&f->ops, (uint8_t)EIR2_OP_FADD);
            buf_u8(&f->ops, pack_ty(EIR2_T_F64, EIR2_T_F64));
            buf_u8(&f->ops, (uint8_t)(2u | EIR2_VAL_HAS_IMM));
            buf_u8(&f->ops, 0x02u);
            buf_slot(&f->regs, s);
            buf_slot(&f->regs, s - 1u);
            buf_uleb(&f->imms, idx_step);
            expect_d += 1.0 + 0.25 * (double)s;
        }
    }

    /* Reduce all n_slots live values into slot n_slots (forcing all 0..n_slots-1
     * to remain live simultaneously until summed). */
    emit_mov(f, EIR2_T_I64, n_slots, 0);
    emit_mov(f, EIR2_T_F64, n_slots, 0);
    for (unsigned s = 1; s < n_slots; s++) {
        emit_bin_rr(f, EIR2_OP_ADD, EIR2_T_I64, n_slots, n_slots, s);
        emit_bin_rr(f, EIR2_OP_FADD, EIR2_T_F64, n_slots, n_slots, s);
    }
    emit_store_abs(f, EIR2_T_I64, n_slots, 0);
    emit_store_abs(f, EIR2_T_F64, n_slots, 8);
    emit_ret_void(f);

    Eir2Mem mem;
    char err[256];
    CHECK(run_mod_guard(&mb, 64u * 1024u, &mem, NULL, err, sizeof(err)) == 0, "high pressure (%u) failed: %s", n_slots,
          err);
    CHECK(read_u64(mem.base, 0) == expect_i, "high pressure (%u) INT sum got %llu want %llu", n_slots,
          (unsigned long long)read_u64(mem.base, 0), (unsigned long long)expect_i);
    CHECK(read_f64(mem.base, 8) == expect_d, "high pressure (%u) VEC sum got %.17g want %.17g", n_slots,
          read_f64(mem.base, 8), expect_d);
    eir2_mem_free(&mem);
    mod_free(&mb);
}

static void test_high_slot_pressure(void) {
    test_high_slot_pressure_case(20u);  /* > 12 (x86-64 HW reg count) */
    test_high_slot_pressure_case(40u);  /* > 28 (AArch64 HW reg count) */
    test_high_slot_pressure_case(300u); /* > 128 legacy spill cap & > 255 slot escape */
}

/* ---- Test 3: Spilled PHIs and parallel-copy swap cycles (PCOPY) ---------- */

static void test_pcopy_cycles_and_large_bundle(void) {
    /* Part A: loop with spilled PHI slots (low, mid, and >255 escaped) doing
     * simultaneous INT 2-swap, INT 3-cycle, VEC 3-cycle, and imm reset. */
    ModBuild mb;
    mod_init(&mb);
    uint32_t s_void = mod_add_sig(&mb, NULL, 0, NULL, 0);
    uint32_t f_a = mod_add_f64(&mb, 1.5);
    uint32_t f_b = mod_add_f64(&mb, 2.5);
    uint32_t f_c = mod_add_f64(&mb, 3.5);
    uint32_t f_imm = mod_add_f64(&mb, 9.25);

    FuncBuild* f = mod_add_func(&mb, s_void, 3, 270, 275);
    /* bb0: initialize loop counter r0=0 and PHI slots */
    emit_mov_imm_i(f, EIR2_T_I32, 0, 0);
    emit_mov_imm_i(f, EIR2_T_I32, 1, 10);
    emit_mov_imm_i(f, EIR2_T_I32, 260, 20);
    emit_mov_imm_i(f, EIR2_T_I32, 15, 100);
    emit_mov_imm_i(f, EIR2_T_I32, 30, 200);
    emit_mov_imm_i(f, EIR2_T_I32, 265, 300);
    emit_mov_imm_pool(f, EIR2_T_F64, 2, f_a);
    emit_mov_imm_pool(f, EIR2_T_F64, 14, f_b);
    emit_mov_imm_pool(f, EIR2_T_F64, 270, f_c);
    emit_mov_imm_pool(f, EIR2_T_F64, 271, f_a);
    emit_br(f, 1);

    /* bb1: loop 5 times (5 % 2 = 1 swap; 5 % 3 = 2 rotations) */
    emit_bin_ri(f, EIR2_OP_ADD, EIR2_T_I32, 2, 0, 1);
    /* PCOPY: 10 simultaneous moves:
     *   r0 <- r2
     *   2-swap: r1 <-> r260
     *   3-cycle: r15 <- r30, r30 <- r265, r265 <- r15
     *   VEC 3-cycle: v2 <- v14, v14 <- v270, v270 <- v2
     *   VEC imm: v271 <- 9.25 */
    buf_u8(&f->ops, (uint8_t)EIR2_OP_PCOPY);
    buf_uleb(&f->imms, 10);
    const struct {
        Eir2Type ty;
        int is_imm;
        unsigned dst;
        unsigned src;
    } moves[10] = {
        { EIR2_T_I32, 0, 0, 2 },       { EIR2_T_I32, 0, 1, 260 },  { EIR2_T_I32, 0, 260, 1 },
        { EIR2_T_I32, 0, 15, 30 },     { EIR2_T_I32, 0, 30, 265 }, { EIR2_T_I32, 0, 265, 15 },
        { EIR2_T_F64, 0, 2, 14 },      { EIR2_T_F64, 0, 14, 270 }, { EIR2_T_F64, 0, 270, 2 },
        { EIR2_T_F64, 1, 271, f_imm },
    };
    for (unsigned k = 0; k < 10; k++) {
        buf_u8(&f->ops, (uint8_t)((unsigned)moves[k].ty | (moves[k].is_imm ? EIR2_PCOPY_IS_IMM : 0u)));
        buf_slot(&f->regs, moves[k].dst);
        if (moves[k].is_imm)
            buf_uleb(&f->imms, moves[k].src);
        else
            buf_slot(&f->regs, moves[k].src);
    }
    emit_br_icmp_ri(f, EIR2_T_I32, EIR2_ICMP_ULT, 0, 5, 1, 2);

    /* bb2: store results */
    emit_store_abs(f, EIR2_T_I32, 1, 0);
    emit_store_abs(f, EIR2_T_I32, 260, 4);
    emit_store_abs(f, EIR2_T_I32, 15, 8);
    emit_store_abs(f, EIR2_T_I32, 30, 12);
    emit_store_abs(f, EIR2_T_I32, 265, 16);
    emit_store_abs(f, EIR2_T_F64, 2, 24);
    emit_store_abs(f, EIR2_T_F64, 14, 32);
    emit_store_abs(f, EIR2_T_F64, 270, 40);
    emit_store_abs(f, EIR2_T_F64, 271, 48);
    emit_ret_void(f);

    Eir2Mem mem;
    char err[256];
    CHECK(run_mod_guard(&mb, 64u * 1024u, &mem, NULL, err, sizeof(err)) == 0, "pcopy cycles failed: %s", err);
    CHECK(read_u32(mem.base, 0) == 20u && read_u32(mem.base, 4) == 10u, "2-cycle swap wrong");
    /* After 5 left rotations of (100, 200, 300): 5%3=2 => (300, 100, 200). */
    CHECK(read_u32(mem.base, 8) == 300u && read_u32(mem.base, 12) == 100u && read_u32(mem.base, 16) == 200u,
          "INT 3-cycle wrong: got (%u,%u,%u)", read_u32(mem.base, 8), read_u32(mem.base, 12), read_u32(mem.base, 16));
    CHECK(read_f64(mem.base, 24) == 3.5 && read_f64(mem.base, 32) == 1.5 && read_f64(mem.base, 40) == 2.5,
          "VEC 3-cycle wrong");
    CHECK(read_f64(mem.base, 48) == 9.25, "PCOPY imm wrong");
    eir2_mem_free(&mem);
    mod_free(&mb);

    /* Part B: large PCOPY bundle (>64 moves: 80-slot rotation ring). */
    ModBuild mb2;
    mod_init(&mb2);
    s_void = mod_add_sig(&mb2, NULL, 0, NULL, 0);
    const unsigned N = 80u;
    FuncBuild* f2 = mod_add_func(&mb2, s_void, 1, (uint16_t)N, 0);
    for (unsigned i = 0; i < N; i++)
        emit_mov_imm_i(f2, EIR2_T_I32, i, (int64_t)(1000u + i));
    buf_u8(&f2->ops, (uint8_t)EIR2_OP_PCOPY);
    buf_uleb(&f2->imms, N);
    for (unsigned i = 0; i < N; i++) {
        buf_u8(&f2->ops, (uint8_t)EIR2_T_I32);
        buf_slot(&f2->regs, i);
        buf_slot(&f2->regs, (i + 1u) % N);
    }
    for (unsigned i = 0; i < N; i++)
        emit_store_abs(f2, EIR2_T_I32, i, (int64_t)(i * 4u));
    emit_ret_void(f2);
    CHECK(run_mod_guard(&mb2, 64u * 1024u, &mem, NULL, err, sizeof(err)) == 0, "large pcopy failed: %s", err);
    for (unsigned i = 0; i < N; i++)
        CHECK(read_u32(mem.base, i * 4u) == 1000u + ((i + 1u) % N), "large pcopy slot %u mismatch", i);
    eir2_mem_free(&mem);
    mod_free(&mb2);
}

/* ---- Test 4: Multi-scalar/vector calls, returns, live masks & runtime ---- */

static int test_host_commit_cb(void* ud, int32_t frames, int32_t* out_cancelled) {
    RuntimeTestState* st = (RuntimeTestState*)ud;
    st->commit_calls++;
    st->last_frames = frames;
    *out_cancelled = (st->commit_calls >= st->cancel_after) ? 1 : 0;
    return 0;
}

int test_gsm_decode_cb(void* ud, uint8_t* mem, uint64_t mem_size, uint32_t dst_va, uint32_t src_va, int32_t src_bytes,
                       int32_t dst_samples, int32_t* out_decoded) {
    RuntimeTestState* st = (RuntimeTestState*)ud;
    st->gsm_calls++;
    (void)mem_size;
    int32_t n = src_bytes < dst_samples ? src_bytes : dst_samples;
    for (int32_t i = 0; i < n; i++) {
        int16_t s = (int16_t)((int32_t)mem[src_va + (uint32_t)i] * 100);
        memcpy(mem + dst_va + (uint32_t)i * 2u, &s, 2);
    }
    *out_decoded = n;
    return 0;
}

static void test_calls_returns_live_masks_and_runtime(void) {
    ModBuild mb;
    mod_init(&mb);
    uint32_t s_void = mod_add_sig(&mb, NULL, 0, NULL, 0);
    /* Callee sig: (i32, f64, i64, v4f32, i8) -> (i64, f64, v4f32, i32)
     * Positional arrival: INT 0=i32, INT 1=i64, INT 2=i8; VEC 0=f64, VEC 1=v4f32. */
    const Eir2Type ptypes[5] = { EIR2_T_I32, EIR2_T_F64, EIR2_T_I64, EIR2_T_V4F32, EIR2_T_I8 };
    const Eir2Type rtypes[4] = { EIR2_T_I64, EIR2_T_F64, EIR2_T_V4F32, EIR2_T_I32 };
    uint32_t s_multi = mod_add_sig(&mb, ptypes, 5, rtypes, 4);

    float v_in[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    float v_scale[4] = { 10.0f, 20.0f, 30.0f, 40.0f };
    uint32_t v_in_idx = mod_add_v128(&mb, v_in);
    uint32_t v_sc_idx = mod_add_v128(&mb, v_scale);
    uint32_t d_in_idx = mod_add_f64(&mb, 3.5);
    uint32_t d_add_idx = mod_add_f64(&mb, 1.25);
    uint32_t d_keep_idx = mod_add_f64(&mb, 77.5);
    uint32_t d_high_idx = mod_add_f64(&mb, 88.25);

    /* func 0: entry. Uses slots in 0..63 AND >=64 (70, 260) to verify live_mask
     * preservation and >=64 automatic preservation across CALL_INTERNAL,
     * CALL_MATH, and CALL_RUNTIME. */
    FuncBuild* entry = mod_add_func(&mb, s_void, 1, 265, 270);
    emit_mov_imm_i(entry, EIR2_T_I32, 0, 10);             /* live across calls (bit 0) */
    emit_mov_imm_i(entry, EIR2_T_I32, 5, 999);            /* dead across calls (not in mask) */
    emit_mov_imm_i(entry, EIR2_T_I64, 63, 6300);          /* live across calls (bit 63!) */
    emit_mov_imm_i(entry, EIR2_T_I64, 70, 7000);          /* >=64 auto-preserved */
    emit_mov_imm_i(entry, EIR2_T_I64, 260, 26000);        /* escaped >=255 auto-preserved */
    emit_mov_imm_pool(entry, EIR2_T_F64, 3, d_keep_idx);  /* live VEC bit 3 */
    emit_mov_imm_pool(entry, EIR2_T_F64, 75, d_high_idx); /* >=64 VEC auto-preserved */
    emit_mov_imm_i(entry, EIR2_T_I64, 1, 1000);           /* arg2 (i64) */
    emit_mov_imm_pool(entry, EIR2_T_V4F32, 1, v_in_idx);  /* arg3 (v4f32) */

    /* CALL_INTERNAL func 1:
     *   args: (r0 [reg], d_in_idx [imm], r1 [reg], v1 [reg], 5 [imm]) -> immmask = (1<<1)|(1<<4) = 0x12
     *   dsts: r2, v2, v265, r261
     *   live_masks: int = (1<<0)|(1ULL<<63), vec = (1<<3) */
    buf_u8(&entry->ops, (uint8_t)EIR2_OP_CALL_INTERNAL);
    buf_u8(&entry->ops, EIR2_CALL_HAS_IMM);
    buf_u8(&entry->ops, 0x12u);
    buf_uleb(&entry->imms, 1); /* fidx = 1 */
    buf_slot(&entry->regs, 2);
    buf_slot(&entry->regs, 2);
    buf_slot(&entry->regs, 265);
    buf_slot(&entry->regs, 261);
    buf_slot(&entry->regs, 0);
    buf_uleb(&entry->imms, d_in_idx);
    buf_slot(&entry->regs, 1);
    buf_slot(&entry->regs, 1);
    buf_sleb(&entry->imms, 5);

    /* CALL_RUNTIME host_commit(256) -> r10, preserving r0, r2, r63 and v2, v3 */
    buf_u8(&entry->ops, (uint8_t)EIR2_OP_CALL_RUNTIME);
    buf_u8(&entry->ops, EIR2_CALL_HAS_IMM);
    buf_u8(&entry->ops, 0x01u);
    buf_uleb(&entry->imms, EIR2_INTRIN_HOST_COMMIT);
    buf_slot(&entry->regs, 10);
    buf_sleb(&entry->imms, 256);

    /* CALL_RUNTIME gsm_decode(dst=0x400, src=0x300, src_bytes=4, dst_samples=4) -> r11 */
    buf_u8(&entry->ops, (uint8_t)EIR2_OP_CALL_RUNTIME);
    buf_u8(&entry->ops, EIR2_CALL_HAS_IMM);
    buf_u8(&entry->ops, 0x0Fu);
    buf_uleb(&entry->imms, EIR2_INTRIN_GSM_DECODE);
    buf_slot(&entry->regs, 11);
    buf_sleb(&entry->imms, 0x400);
    buf_sleb(&entry->imms, 0x300);
    buf_sleb(&entry->imms, 4);
    buf_sleb(&entry->imms, 4);

    /* Store all returned and preserved values to flat memory. */
    emit_store_abs(entry, EIR2_T_I64, 2, 0);
    emit_store_abs(entry, EIR2_T_F64, 2, 8);
    emit_store_abs(entry, EIR2_T_V4F32, 265, 16);
    emit_store_abs(entry, EIR2_T_I32, 261, 32);
    emit_store_abs(entry, EIR2_T_I32, 0, 36);
    emit_store_abs(entry, EIR2_T_I64, 63, 40);
    emit_store_abs(entry, EIR2_T_I64, 70, 48);
    emit_store_abs(entry, EIR2_T_I64, 260, 56);
    emit_store_abs(entry, EIR2_T_F64, 3, 64);
    emit_store_abs(entry, EIR2_T_F64, 75, 72);
    emit_store_abs(entry, EIR2_T_I32, 10, 80);
    emit_store_abs(entry, EIR2_T_I32, 11, 84);
    emit_ret_void(entry);

    /* func 1: callee */
    FuncBuild* callee = mod_add_func(&mb, s_multi, 1, 6, 4);
    /* r3 = zext i32->i64(r0) + r1 + zext i8->i64(r2) */
    emit_un_r(callee, EIR2_OP_ZEXT, EIR2_T_I64, EIR2_T_I32, 3, 0);
    emit_bin_rr(callee, EIR2_OP_ADD, EIR2_T_I64, 3, 3, 1);
    emit_un_r(callee, EIR2_OP_ZEXT, EIR2_T_I64, EIR2_T_I8, 4, 2);
    emit_bin_rr(callee, EIR2_OP_ADD, EIR2_T_I64, 3, 3, 4);
    /* v2 = v0 + 1.25 */
    buf_u8(&callee->ops, (uint8_t)EIR2_OP_FADD);
    buf_u8(&callee->ops, pack_ty(EIR2_T_F64, EIR2_T_F64));
    buf_u8(&callee->ops, (uint8_t)(2u | EIR2_VAL_HAS_IMM));
    buf_u8(&callee->ops, 0x02u);
    buf_slot(&callee->regs, 2);
    buf_slot(&callee->regs, 0);
    buf_uleb(&callee->imms, d_add_idx);
    /* v3 = v1 + v_scale */
    buf_u8(&callee->ops, (uint8_t)EIR2_OP_FADD);
    buf_u8(&callee->ops, pack_ty(EIR2_T_V4F32, EIR2_T_V4F32));
    buf_u8(&callee->ops, (uint8_t)(2u | EIR2_VAL_HAS_IMM));
    buf_u8(&callee->ops, 0x02u);
    buf_slot(&callee->regs, 3);
    buf_slot(&callee->regs, 1);
    buf_uleb(&callee->imms, v_sc_idx);
    /* RET (r3, v2, v3, imm 0x1234) -> immmask = 0x08 */
    buf_u8(&callee->ops, (uint8_t)EIR2_OP_RET);
    buf_u8(&callee->ops, EIR2_RET_HAS_IMM);
    buf_u8(&callee->ops, 0x08u);
    buf_slot(&callee->regs, 3);
    buf_slot(&callee->regs, 2);
    buf_slot(&callee->regs, 3);
    buf_sleb(&callee->imms, 0x1234);

    Eir2Mem mem;
    char err[256];
    RuntimeTestState rst = { 0, 0, 2, 0 };
    Eir2ExecCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.runtime_ud = &rst;
    ctx.host_commit_cb = test_host_commit_cb;
    ctx.gsm_decode_cb = test_gsm_decode_cb;

    CHECK(eir2_mem_reserve(&mem, 64u * 1024u, err, sizeof(err)) == 0, "reserve failed: %s", err);
    mem.base[0x300] = 1;
    mem.base[0x301] = 2;
    mem.base[0x302] = 3;
    mem.base[0x303] = 4;
    ctx.mem = mem.base;
    ctx.mem_size = mem.usable;

    Buf pay = mod_finish(&mb);
    CHECK(eir2_exec_payload(pay.data, pay.len, &ctx, err, sizeof(err)) == 0, "multi-call failed: %s", err);
    CHECK(read_u64(mem.base, 0) == 1015u, "ret0 got %llu want 1015", (unsigned long long)read_u64(mem.base, 0));
    CHECK(read_f64(mem.base, 8) == 4.75, "ret1 got %.17g want 4.75", read_f64(mem.base, 8));
    CHECK(read_f32(mem.base, 16) == 11.0f && read_f32(mem.base, 20) == 22.0f && read_f32(mem.base, 24) == 33.0f
              && read_f32(mem.base, 28) == 44.0f,
          "ret2 v4f32 mismatch");
    CHECK(read_u32(mem.base, 32) == 0x1234u, "ret3 imm mismatch");
    CHECK(read_u32(mem.base, 36) == 10u, "live INT slot 0 clobbered");
    CHECK(read_u64(mem.base, 40) == 6300u, "live INT slot 63 clobbered");
    CHECK(read_u64(mem.base, 48) == 7000u, "INT slot 70 (>=64) clobbered");
    CHECK(read_u64(mem.base, 56) == 26000u, "INT slot 260 (>=255) clobbered");
    CHECK(read_f64(mem.base, 64) == 77.5, "live VEC slot 3 clobbered");
    CHECK(read_f64(mem.base, 72) == 88.25, "VEC slot 75 (>=64) clobbered");
    CHECK(read_u32(mem.base, 80) == 0u && rst.commit_calls == 1 && rst.last_frames == 256, "host_commit mismatch");
    CHECK(read_u32(mem.base, 84) == 4u && rst.gsm_calls == 1, "gsm_decode ret mismatch");
    int16_t dec[4];
    memcpy(dec, mem.base + 0x400, sizeof(dec));
    CHECK(dec[0] == 100 && dec[1] == 200 && dec[2] == 300 && dec[3] == 400, "gsm_decode output mismatch");
    buf_free(&pay);
    mod_free(&mb);

    /* Verify gsm_decode OOB guest pointer is rejected cleanly. */
    ModBuild bad_gsm;
    mod_init(&bad_gsm);
    s_void = mod_add_sig(&bad_gsm, NULL, 0, NULL, 0);
    FuncBuild* bg = mod_add_func(&bad_gsm, s_void, 1, 1, 0);
    buf_u8(&bg->ops, (uint8_t)EIR2_OP_CALL_RUNTIME);
    buf_u8(&bg->ops, EIR2_CALL_HAS_IMM);
    buf_u8(&bg->ops, 0x0Fu);
    buf_uleb(&bg->imms, EIR2_INTRIN_GSM_DECODE);
    buf_slot(&bg->regs, 0);
    buf_sleb(&bg->imms, 0x100000); /* beyond 64 KiB */
    buf_sleb(&bg->imms, 0x300);
    buf_sleb(&bg->imms, 4);
    buf_sleb(&bg->imms, 4);
    emit_ret_void(bg);
    Buf bg_pay = mod_finish(&bad_gsm);
    CHECK(eir2_exec_payload(bg_pay.data, bg_pay.len, &ctx, err, sizeof(err)) != 0,
          "expected OOB gsm_decode to fail cleanly");
    buf_free(&bg_pay);
    mod_free(&bad_gsm);
    eir2_mem_free(&mem);
}

/* ---- Test 5: TAIL_CALL & TAIL_CALL_INDIRECT (O(1) stack & alloca reuse) -- */

static void test_tail_calls(void) {
    ModBuild mb;
    mod_init(&mb);
    uint32_t s_void = mod_add_sig(&mb, NULL, 0, NULL, 0);
    const Eir2Type p2[2] = { EIR2_T_I64, EIR2_T_I64 };
    const Eir2Type r2[2] = { EIR2_T_I64, EIR2_T_I64 };
    uint32_t s_tail = mod_add_sig(&mb, p2, 2, r2, 2);

    /* Indirect table pointing to func 1 (tail_sum) and func 2 (tail_step). */
    const uint32_t tbl_entries[2] = { 1, 2 };
    uint32_t tbl_idx = mod_add_icall_table(&mb, s_tail, tbl_entries, 2);

    /* func 0: entry calls func 1(20000, 0) -> (sum, final_n) */
    FuncBuild* entry = mod_add_func(&mb, s_void, 1, 2, 0);
    buf_u8(&entry->ops, (uint8_t)EIR2_OP_CALL_INTERNAL);
    buf_u8(&entry->ops, EIR2_CALL_HAS_IMM);
    buf_u8(&entry->ops, 0x03u);
    buf_uleb(&entry->imms, 1);
    buf_slot(&entry->regs, 0);
    buf_slot(&entry->regs, 1);
    buf_sleb(&entry->imms, 20000);
    buf_sleb(&entry->imms, 0);
    emit_store_abs(entry, EIR2_T_I64, 0, 0);
    emit_store_abs(entry, EIR2_T_I64, 1, 8);
    emit_ret_void(entry);

    /* func 1: tail_sum(n=r0, acc=r1) -> (acc, n):
     *   allocates 1024 bytes via ALLOCA every iteration (20000 * 1024 = 20 MiB >
     *   1 MiB arena, proving alloca_sp is reclaimed on TAIL_CALL!).
     *   bb0: if n == 0 -> bb1 else -> bb2
     *   bb1: ret (acc, n)
     *   bb2: tail_call_indirect tbl[1](n, acc) -> func 2 */
    FuncBuild* f1 = mod_add_func(&mb, s_tail, 3, 4, 0);
    emit_alloca(f1, 2, 1024, 16);
    emit_store_base(f1, EIR2_T_I64, 0, 2, 0);
    emit_br_icmp_ri(f1, EIR2_T_I64, EIR2_ICMP_EQ, 0, 0, 1, 2);
    /* bb1 */
    buf_u8(&f1->ops, (uint8_t)EIR2_OP_RET);
    buf_u8(&f1->ops, 0);
    buf_slot(&f1->regs, 1);
    buf_slot(&f1->regs, 0);
    /* bb2: TAIL_CALL_INDIRECT tbl[1](r0, r1) */
    emit_mov_imm_i(f1, EIR2_T_I32, 3, 1);
    buf_u8(&f1->ops, (uint8_t)EIR2_OP_TAIL_CALL_INDIRECT);
    buf_u8(&f1->ops, 0);
    buf_uleb(&f1->imms, tbl_idx);
    buf_uleb(&f1->imms, s_tail);
    buf_slot(&f1->regs, 3);
    buf_slot(&f1->regs, 0);
    buf_slot(&f1->regs, 1);

    /* func 2: tail_step(n=r0, acc=r1) -> TAIL_CALL func 1(n - 1, acc + n) */
    FuncBuild* f2 = mod_add_func(&mb, s_tail, 1, 4, 0);
    emit_bin_ri(f2, EIR2_OP_SUB, EIR2_T_I64, 2, 0, 1);
    emit_bin_rr(f2, EIR2_OP_ADD, EIR2_T_I64, 3, 1, 0);
    buf_u8(&f2->ops, (uint8_t)EIR2_OP_TAIL_CALL);
    buf_u8(&f2->ops, 0);
    buf_uleb(&f2->imms, 1);
    buf_slot(&f2->regs, 2);
    buf_slot(&f2->regs, 3);

    Eir2Mem mem;
    char err[256];
    Eir2ExecCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.max_call_depth = 16; /* tiny recursion limit: 40,000 tail hops MUST NOT hit it */
    CHECK(run_mod_guard(&mb, 2u << 20, &mem, &ctx, err, sizeof(err)) == 0, "deep tail call failed: %s", err);
    uint64_t want_sum = (uint64_t)20000u * 20001u / 2u;
    CHECK(read_u64(mem.base, 0) == want_sum, "tail_sum got %llu want %llu", (unsigned long long)read_u64(mem.base, 0),
          (unsigned long long)want_sum);
    CHECK(read_u64(mem.base, 8) == 0u, "tail_sum final n != 0");
    eir2_mem_free(&mem);
    mod_free(&mb);

    /* Verify OOB TAIL_CALL_INDIRECT traps cleanly. */
    ModBuild mb_oob;
    mod_init(&mb_oob);
    s_void = mod_add_sig(&mb_oob, NULL, 0, NULL, 0);
    const uint32_t t0[1] = { 1 };
    uint32_t ti0 = mod_add_icall_table(&mb_oob, s_void, t0, 1);
    FuncBuild* e0 = mod_add_func(&mb_oob, s_void, 1, 1, 0);
    emit_mov_imm_i(e0, EIR2_T_I32, 0, 1); /* OOB: table has 1 entry */
    buf_u8(&e0->ops, (uint8_t)EIR2_OP_TAIL_CALL_INDIRECT);
    buf_u8(&e0->ops, 0);
    buf_uleb(&e0->imms, ti0);
    buf_uleb(&e0->imms, s_void);
    buf_slot(&e0->regs, 0);
    FuncBuild* target = mod_add_func(&mb_oob, s_void, 1, 0, 0);
    emit_ret_void(target);
    CHECK(run_mod_guard(&mb_oob, 64u * 1024u, &mem, NULL, err, sizeof(err)) != 0,
          "expected OOB TAIL_CALL_INDIRECT to trap");
    eir2_mem_free(&mem);
    mod_free(&mb_oob);
}

/* ---- Test 6: Valid & OOB CALL_INDIRECT ----------------------------------- */

static void test_call_indirect(void) {
    ModBuild mb;
    mod_init(&mb);
    uint32_t s_void = mod_add_sig(&mb, NULL, 0, NULL, 0);
    const Eir2Type p[2] = { EIR2_T_I32, EIR2_T_I32 };
    const Eir2Type r[1] = { EIR2_T_I32 };
    uint32_t s_op = mod_add_sig(&mb, p, 2, r, 1);
    const uint32_t tbl[3] = { 1, 2, 3 };
    uint32_t ti = mod_add_icall_table(&mb, s_op, tbl, 3);

    /* func 0: reads index from mem[0], dispatches tbl[idx](20, 7) with live
     * masks preserving INT slot 2, INT slot 70 (>=64), and VEC slot 1, stores
     * result and preserved slots to memory. */
    uint32_t d_keep = mod_add_f64(&mb, 19.75);
    FuncBuild* f0 = mod_add_func(&mb, s_void, 1, 72, 4);
    emit_load_abs(f0, EIR2_T_I32, 0, 0);
    emit_mov_imm_i(f0, EIR2_T_I32, 2, 0xCAFE);
    emit_mov_imm_i(f0, EIR2_T_I64, 70, 0x1122334455667788ll);
    emit_mov_imm_pool(f0, EIR2_T_F64, 1, d_keep);
    buf_u8(&f0->ops, (uint8_t)EIR2_OP_CALL_INDIRECT);
    buf_u8(&f0->ops, EIR2_CALL_HAS_IMM);
    buf_u8(&f0->ops, 0x03u);
    buf_uleb(&f0->imms, ti);
    buf_uleb(&f0->imms, s_op);
    buf_slot(&f0->regs, 1);
    buf_slot(&f0->regs, 0);
    buf_sleb(&f0->imms, 20);
    buf_sleb(&f0->imms, 7);
    emit_store_abs(f0, EIR2_T_I32, 1, 4);
    emit_store_abs(f0, EIR2_T_I32, 2, 8);
    emit_store_abs(f0, EIR2_T_I64, 70, 16);
    emit_store_abs(f0, EIR2_T_F64, 1, 24);
    emit_ret_void(f0);

    /* func 1: add, func 2: sub, func 3: mul */
    const Eir2Op ops[3] = { EIR2_OP_ADD, EIR2_OP_SUB, EIR2_OP_MUL };
    for (int k = 0; k < 3; k++) {
        FuncBuild* fk = mod_add_func(&mb, s_op, 1, 3, 0);
        emit_bin_rr(fk, ops[k], EIR2_T_I32, 2, 0, 1);
        buf_u8(&fk->ops, (uint8_t)EIR2_OP_RET);
        buf_u8(&fk->ops, 0);
        buf_slot(&fk->regs, 2);
    }

    Buf pay = mod_finish(&mb);
    Eir2Module m;
    Eir2Mem mem;
    char err[256];
    CHECK(eir2_module_parse(pay.data, pay.len, &m, err, sizeof(err)) == 0, "parse failed: %s", err);
    CHECK(eir2_mem_reserve(&mem, 64u * 1024u, err, sizeof(err)) == 0, "reserve failed: %s", err);

    const uint32_t expected[3] = { 27u, 13u, 140u };
    for (uint32_t idx = 0; idx < 3; idx++) {
        Eir2ExecCtx ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.mem = mem.base;
        ctx.mem_size = mem.usable;
        memcpy(mem.base, &idx, 4);
        CHECK(eir2_exec(&m, m.entry_func, &ctx, err, sizeof(err)) == 0, "icall idx=%u failed: %s", idx, err);
        CHECK(read_u32(mem.base, 4) == expected[idx], "icall idx=%u got %u want %u", idx, read_u32(mem.base, 4),
              expected[idx]);
        CHECK(read_u32(mem.base, 8) == 0xCAFEu, "icall live INT slot 2 clobbered");
        CHECK(read_u64(mem.base, 16) == UINT64_C(0x1122334455667788), "icall INT slot 70 (>=64) clobbered");
        CHECK(read_f64(mem.base, 24) == 19.75, "icall live VEC slot 1 clobbered");
    }

    /* OOB indices: 3 (== count), 999, and 0xFFFFFFFF (-1 as i32). */
    const uint32_t bad_idxs[3] = { 3u, 999u, 0xFFFFFFFFu };
    for (int i = 0; i < 3; i++) {
        Eir2ExecCtx ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.mem = mem.base;
        ctx.mem_size = mem.usable;
        memcpy(mem.base, &bad_idxs[i], 4);
        err[0] = 0;
        CHECK(eir2_exec(&m, m.entry_func, &ctx, err, sizeof(err)) != 0, "expected OOB icall idx=0x%x to trap",
              bad_idxs[i]);
        CHECK(err[0] != 0, "expected error message on OOB icall");
    }

    eir2_mem_free(&mem);
    eir2_module_free(&m);
    buf_free(&pay);
    mod_free(&mb);
}

/* ---- Test 7: Scalar INT/FP ops, casts, control flow & all 15 math ops ---- */

static void test_scalar_ops_control_flow_and_math(void) {
    ModBuild mb;
    mod_init(&mb);
    uint32_t s_void = mod_add_sig(&mb, NULL, 0, NULL, 0);

    uint32_t d_round_edge = mod_add_f64(&mb, 0.49999999999999994); /* llvm-x86 round -> 1.0 */
    uint32_t d_neg3_7 = mod_add_f64(&mb, -3.7);
    uint32_t d_2_5 = mod_add_f64(&mb, 2.5);
    uint32_t d_9 = mod_add_f64(&mb, 9.0);
    uint32_t d_1 = mod_add_f64(&mb, 1.0);
    uint32_t d_3 = mod_add_f64(&mb, 3.0);
    uint32_t d_nan = mod_add_f64(&mb, NAN);
    uint32_t d_huge = mod_add_f64(&mb, 1e20);
    uint32_t f_neg2 = mod_add_f32(&mb, -2.5f);
    uint32_t f_4 = mod_add_f32(&mb, 4.0f);

    /* bb0: integer ops + casts + switch -> bb1(case 2) -> bb2(br_fcmp) -> bb3(math & store) */
    FuncBuild* f = mod_add_func(&mb, s_void, 4, 32, 32);

    /* Scalar integer ops: UDIV, SDIV (incl div0 & INT64_MIN/-1), UREM, SREM,
     * SHL, LSHR, ASHR, FSHL, FSHR, GEP, SEXT, ZEXT, TRUNC, PTRTOINT, INTTOPTR, BITCAST. */
    emit_mov_imm_i(f, EIR2_T_I32, 0, -17);
    emit_mov_imm_i(f, EIR2_T_I32, 1, 5);
    emit_bin_rr(f, EIR2_OP_SDIV, EIR2_T_I32, 2, 0, 1); /* -3 */
    emit_bin_rr(f, EIR2_OP_SREM, EIR2_T_I32, 3, 0, 1); /* -2 */
    emit_bin_ri(f, EIR2_OP_UDIV, EIR2_T_I32, 4, 1, 0); /* div0 -> 0 */
    emit_mov_imm_i(f, EIR2_T_I64, 5, INT64_MIN);
    emit_mov_imm_i(f, EIR2_T_I64, 6, -1);
    emit_bin_rr(f, EIR2_OP_SDIV, EIR2_T_I64, 7, 5, 6); /* INT64_MIN */
    emit_bin_rr(f, EIR2_OP_SREM, EIR2_T_I64, 8, 5, 6); /* 0 */
    emit_bin_ri(f, EIR2_OP_ASHR, EIR2_T_I32, 9, 0, 2); /* -17 >> 2 = -5 */
    emit_mov_imm_i(f, EIR2_T_I32, 10, (int64_t)0x12345678);
    emit_mov_imm_i(f, EIR2_T_I32, 11, (int64_t)0x9ABCDEF0u);
    emit_mov_imm_i(f, EIR2_T_I32, 12, 8);
    emit_tri_rrr(f, EIR2_OP_FSHL, EIR2_T_I32, EIR2_T_I32, 13, 10, 11, 12); /* 0x3456789A */
    emit_tri_rrr(f, EIR2_OP_FSHR, EIR2_T_I32, EIR2_T_I32, 14, 10, 11, 12); /* 0x789ABCDE */
    emit_mov_imm_i(f, EIR2_T_I32, 15, 0);
    emit_tri_rrr(f, EIR2_OP_FSHL, EIR2_T_I32, EIR2_T_I32, 16, 10, 11, 15); /* shift 0 -> a */
    emit_tri_rrr(f, EIR2_OP_FSHR, EIR2_T_I32, EIR2_T_I32, 17, 10, 11, 15); /* shift 0 -> b */

    /* FPTOSI saturation on NaN / huge value -> 0x80000000 (i32) / INT64_MIN (i64) */
    emit_mov_imm_pool(f, EIR2_T_F64, 0, d_nan);
    emit_mov_imm_pool(f, EIR2_T_F64, 1, d_huge);
    emit_un_r(f, EIR2_OP_FPTOSI, EIR2_T_I32, EIR2_T_F64, 18, 0);
    emit_un_r(f, EIR2_OP_FPTOSI, EIR2_T_I64, EIR2_T_F64, 19, 1);

    /* FMIN / FMAX with NaN returns RHS (SSE minsd/maxsd semantics) */
    emit_mov_imm_pool(f, EIR2_T_F64, 2, d_2_5);
    emit_bin_rr(f, EIR2_OP_FMIN, EIR2_T_F64, 3, 0, 2); /* min(NaN, 2.5) = 2.5 */
    emit_bin_rr(f, EIR2_OP_FMAX, EIR2_T_F64, 4, 0, 2); /* max(NaN, 2.5) = 2.5 */

    /* BITCAST f32 <-> i32 */
    emit_mov_imm_pool(f, EIR2_T_F32, 5, f_neg2);
    emit_un_r(f, EIR2_OP_BITCAST, EIR2_T_I32, EIR2_T_F32, 20, 5);
    emit_un_r(f, EIR2_OP_FNEG, EIR2_T_F32, EIR2_T_F32, 6, 5); /* +2.5f */

    /* SWITCH on r21 = 2 -> bb1 (default bb3) */
    emit_mov_imm_i(f, EIR2_T_I32, 21, 2);
    buf_u8(&f->ops, (uint8_t)EIR2_OP_SWITCH);
    buf_u8(&f->ops, (uint8_t)EIR2_T_I32);
    buf_slot(&f->regs, 21);
    buf_uleb(&f->imms, 2); /* ncases */
    buf_uleb(&f->imms, 3); /* default */
    buf_sleb(&f->imms, 1);
    buf_uleb(&f->imms, 3);
    buf_sleb(&f->imms, 2);
    buf_uleb(&f->imms, 1);

    /* bb1: BR_CMP (fcmp OLT f32: -2.5f < 4.0f -> bb2 else bb3) */
    emit_mov_imm_pool(f, EIR2_T_F32, 7, f_4);
    buf_u8(&f->ops, (uint8_t)EIR2_OP_BR_CMP);
    buf_u8(&f->ops, (uint8_t)(EIR2_T_F32 | EIR2_BRCMP_IS_FCMP));
    buf_u8(&f->ops, (uint8_t)EIR2_FCMP_OLT);
    buf_u8(&f->ops, 0);
    buf_slot(&f->regs, 5);
    buf_slot(&f->regs, 7);
    buf_uleb(&f->imms, 2);
    buf_uleb(&f->imms, 3);

    /* bb2: exercise all 15 transcendental math callees */
    const struct {
        Eir2MathCallee callee;
        uint32_t a_idx;
        uint32_t b_idx;
        int nsrc;
        unsigned dst;
    } math_cases[15] = {
        { EIR2_MATH_FLOOR, d_neg3_7, 0, 1, 10 },  { EIR2_MATH_CEIL, d_neg3_7, 0, 1, 11 },
        { EIR2_MATH_TRUNC, d_neg3_7, 0, 1, 12 },  { EIR2_MATH_ROUND, d_round_edge, 0, 1, 13 },
        { EIR2_MATH_NEARBYINT, d_2_5, 0, 1, 14 }, { EIR2_MATH_RINT, d_2_5, 0, 1, 15 },
        { EIR2_MATH_FABS, d_neg3_7, 0, 1, 16 },   { EIR2_MATH_SQRT, d_9, 0, 1, 17 },
        { EIR2_MATH_SIN, d_1, 0, 1, 18 },         { EIR2_MATH_COS, d_1, 0, 1, 19 },
        { EIR2_MATH_EXP2, d_3, 0, 1, 20 },        { EIR2_MATH_LOG2, d_9, 0, 1, 21 },
        { EIR2_MATH_POW, d_2_5, d_3, 2, 22 },     { EIR2_MATH_FMOD, d_9, d_2_5, 2, 23 },
        { EIR2_MATH_ATAN2, d_1, d_1, 2, 24 },
    };
    uint64_t int_keep = (UINT64_C(1) << 2) | (UINT64_C(1) << 3) | (UINT64_C(1) << 4) | (UINT64_C(1) << 7)
                        | (UINT64_C(1) << 8) | (UINT64_C(1) << 9) | (UINT64_C(1) << 13) | (UINT64_C(1) << 14)
                        | (UINT64_C(1) << 16) | (UINT64_C(1) << 17) | (UINT64_C(1) << 18) | (UINT64_C(1) << 19)
                        | (UINT64_C(1) << 20);
    uint64_t vec_keep = (UINT64_C(1) << 3) | (UINT64_C(1) << 4) | (UINT64_C(1) << 6);
    for (int k = 0; k < 15; k++) {
        buf_u8(&f->ops, (uint8_t)EIR2_OP_CALL_MATH);
        buf_u8(&f->ops, (uint8_t)math_cases[k].callee);
        buf_u8(&f->ops, (uint8_t)EIR2_T_F64);
        buf_u8(&f->ops, (uint8_t)((unsigned)math_cases[k].nsrc | EIR2_VAL_HAS_IMM));
        buf_u8(&f->ops, (uint8_t)(math_cases[k].nsrc == 2 ? 0x03u : 0x01u));
        buf_slot(&f->regs, math_cases[k].dst);
        buf_uleb(&f->imms, math_cases[k].a_idx);
        if (math_cases[k].nsrc == 2)
            buf_uleb(&f->imms, math_cases[k].b_idx);
        vec_keep |= (UINT64_C(1) << math_cases[k].dst);
    }

    emit_store_abs(f, EIR2_T_I32, 2, 0);
    emit_store_abs(f, EIR2_T_I32, 3, 4);
    emit_store_abs(f, EIR2_T_I32, 4, 8);
    emit_store_abs(f, EIR2_T_I64, 7, 16);
    emit_store_abs(f, EIR2_T_I64, 8, 24);
    emit_store_abs(f, EIR2_T_I32, 9, 32);
    emit_store_abs(f, EIR2_T_I32, 13, 36);
    emit_store_abs(f, EIR2_T_I32, 14, 40);
    emit_store_abs(f, EIR2_T_I32, 16, 44);
    emit_store_abs(f, EIR2_T_I32, 17, 48);
    emit_store_abs(f, EIR2_T_I32, 18, 52);
    emit_store_abs(f, EIR2_T_I64, 19, 56);
    emit_store_abs(f, EIR2_T_I32, 20, 64);
    emit_store_abs(f, EIR2_T_F32, 6, 68);
    emit_store_abs(f, EIR2_T_F64, 3, 72);
    emit_store_abs(f, EIR2_T_F64, 4, 80);
    for (int k = 0; k < 15; k++)
        emit_store_abs(f, EIR2_T_F64, math_cases[k].dst, 96 + k * 8);
    emit_ret_void(f);

    /* bb3: unreachable trap if switch/br_fcmp took wrong edge */
    buf_u8(&f->ops, (uint8_t)EIR2_OP_TRAP);

    Eir2Mem mem;
    char err[256];
    CHECK(run_mod_guard(&mb, 64u * 1024u, &mem, NULL, err, sizeof(err)) == 0, "scalar+math failed: %s", err);
    CHECK((int32_t)read_u32(mem.base, 0) == -3, "sdiv mismatch");
    CHECK((int32_t)read_u32(mem.base, 4) == -2, "srem mismatch");
    CHECK(read_u32(mem.base, 8) == 0u, "udiv by 0 mismatch");
    CHECK(read_u64(mem.base, 16) == (uint64_t)INT64_MIN, "i64 sdiv min/-1 mismatch");
    CHECK(read_u64(mem.base, 24) == 0u, "i64 srem min/-1 mismatch");
    CHECK((int32_t)read_u32(mem.base, 32) == -5, "ashr mismatch");
    CHECK(read_u32(mem.base, 36) == 0x3456789Au, "fshl mismatch");
    CHECK(read_u32(mem.base, 40) == 0x789ABCDEu, "fshr mismatch");
    CHECK(read_u32(mem.base, 44) == 0x12345678u, "fshl(0) mismatch");
    CHECK(read_u32(mem.base, 48) == 0x9ABCDEF0u, "fshr(0) mismatch");
    CHECK(read_u32(mem.base, 52) == 0x80000000u, "fptosi NaN i32 saturation mismatch");
    CHECK(read_u64(mem.base, 56) == UINT64_C(0x8000000000000000), "fptosi huge i64 saturation mismatch");
    CHECK(read_u32(mem.base, 64) == 0xC0200000u, "bitcast f32->i32 mismatch");
    CHECK(read_f32(mem.base, 68) == 2.5f, "fneg f32 mismatch");
    CHECK(read_f64(mem.base, 72) == 2.5 && read_f64(mem.base, 80) == 2.5, "fmin/fmax NaN mismatch");

    CHECK(read_f64(mem.base, 96 + 0 * 8) == -4.0, "floor mismatch");
    CHECK(read_f64(mem.base, 96 + 1 * 8) == -3.0, "ceil mismatch");
    CHECK(read_f64(mem.base, 96 + 2 * 8) == -3.0, "trunc mismatch");
    CHECK(read_f64(mem.base, 96 + 3 * 8) == 1.0, "llvm-x86 round(0.49999999999999994) != 1.0");
    CHECK(read_f64(mem.base, 96 + 4 * 8) == 2.0, "nearbyint(2.5) mismatch");
    CHECK(read_f64(mem.base, 96 + 5 * 8) == 2.0, "rint(2.5) mismatch");
    CHECK(read_f64(mem.base, 96 + 6 * 8) == 3.7, "fabs mismatch");
    CHECK(read_f64(mem.base, 96 + 7 * 8) == 3.0, "sqrt mismatch");
    CHECK(fabs(read_f64(mem.base, 96 + 8 * 8) - sin(1.0)) < 1e-12, "sin mismatch");
    CHECK(fabs(read_f64(mem.base, 96 + 9 * 8) - cos(1.0)) < 1e-12, "cos mismatch");
    CHECK(fabs(read_f64(mem.base, 96 + 10 * 8) - 8.0) < 1e-12, "exp2(3) mismatch");
    CHECK(fabs(read_f64(mem.base, 96 + 11 * 8) - log2(9.0)) < 1e-12, "log2(9) mismatch");
    CHECK(fabs(read_f64(mem.base, 96 + 12 * 8) - 15.625) < 1e-12, "pow(2.5,3) mismatch");
    CHECK(fabs(read_f64(mem.base, 96 + 13 * 8) - 1.5) < 1e-12, "fmod(9,2.5) mismatch");
    CHECK(fabs(read_f64(mem.base, 96 + 14 * 8) - atan2(1.0, 1.0)) < 1e-12, "atan2 mismatch");
    eir2_mem_free(&mem);
    mod_free(&mb);

    /* TRAP and UNREACHABLE both return errors cleanly. */
    const Eir2Op nullary_ops[2] = { EIR2_OP_TRAP, EIR2_OP_UNREACHABLE };
    for (int i = 0; i < 2; i++) {
        ModBuild mt;
        mod_init(&mt);
        s_void = mod_add_sig(&mt, NULL, 0, NULL, 0);
        FuncBuild* ft = mod_add_func(&mt, s_void, 1, 0, 0);
        buf_u8(&ft->ops, (uint8_t)nullary_ops[i]);
        CHECK(run_mod_guard(&mt, 64u * 1024u, &mem, NULL, err, sizeof(err)) != 0, "expected %s to fail",
              eir2_op_name(nullary_ops[i]));
        eir2_mem_free(&mem);
        mod_free(&mt);
    }
}

/* ---- Test 8: 128-bit SIMD, scalar lane ops, and constant-source shuffles - */

static void test_simd_lane_and_shuffle(void) {
    ModBuild mb;
    mod_init(&mb);
    uint32_t s_void = mod_add_sig(&mb, NULL, 0, NULL, 0);

    float vf_a[4] = { 1.0f, 4.0f, 9.0f, 16.0f };
    float vf_b[4] = { 2.0f, 2.0f, 3.0f, 4.0f };
    double vd_a[2] = { 10.5, -20.25 };
    int32_t vi_a[4] = { -8, 16, 32, -64 };
    int32_t vi_b[4] = { 1, 2, 3, 2 };
    int64_t vl_a[2] = { 100, -50 };
    int64_t vl_b[2] = { 25, 75 };
    float shuf_c0[4] = { 10.0f, 20.0f, 30.0f, 40.0f };
    float shuf_c1[4] = { 100.0f, 200.0f, 300.0f, 400.0f };

    uint32_t c_vfa = mod_add_v128(&mb, vf_a);
    uint32_t c_vfb = mod_add_v128(&mb, vf_b);
    uint32_t c_vda = mod_add_v128(&mb, vd_a);
    uint32_t c_via = mod_add_v128(&mb, vi_a);
    uint32_t c_vib = mod_add_v128(&mb, vi_b);
    uint32_t c_vla = mod_add_v128(&mb, vl_a);
    uint32_t c_vlb = mod_add_v128(&mb, vl_b);
    uint32_t c_sh0 = mod_add_v128(&mb, shuf_c0);
    uint32_t c_sh1 = mod_add_v128(&mb, shuf_c1);
    uint32_t f_ins = mod_add_f32(&mb, 42.5f);
    uint32_t d_ins = mod_add_f64(&mb, -7.75);

    FuncBuild* f = mod_add_func(&mb, s_void, 1, 8, 24);
    emit_mov_imm_pool(f, EIR2_T_V4F32, 0, c_vfa);
    emit_mov_imm_pool(f, EIR2_T_V4F32, 1, c_vfb);
    /* v2 = v4f32 fadd(v0, v1) -> (3, 6, 12, 20) */
    emit_bin_rr(f, EIR2_OP_FADD, EIR2_T_V4F32, 2, 0, 1);

    /* v3 = vector CALL_MATH sqrt.v4f32(v0) -> (1, 2, 3, 4) */
    buf_u8(&f->ops, (uint8_t)EIR2_OP_CALL_MATH);
    buf_u8(&f->ops, (uint8_t)EIR2_MATH_SQRT);
    buf_u8(&f->ops, (uint8_t)EIR2_T_V4F32);
    buf_u8(&f->ops, 1);
    buf_slot(&f->regs, 3);
    buf_slot(&f->regs, 0);

    /* INSERTELT BASE_ZERO (v4f32 lane 2 = imm 42.5f) -> (0, 0, 42.5, 0) */
    buf_u8(&f->ops, (uint8_t)EIR2_OP_INSERTELT);
    buf_u8(&f->ops, pack_ty(EIR2_T_V4F32, EIR2_T_F32));
    buf_u8(&f->ops, EIR2_INS_BASE_ZERO | EIR2_INS_ELT_IMM);
    buf_slot(&f->regs, 4);
    buf_uleb(&f->imms, 2);
    buf_uleb(&f->imms, f_ins);

    /* INSERTELT BASE_POISON (v2f64 lane 1 = imm -7.75) + EXTRACTELT lane 1 */
    buf_u8(&f->ops, (uint8_t)EIR2_OP_INSERTELT);
    buf_u8(&f->ops, pack_ty(EIR2_T_V2F64, EIR2_T_F64));
    buf_u8(&f->ops, EIR2_INS_BASE_POISON | EIR2_INS_ELT_IMM);
    buf_slot(&f->regs, 5);
    buf_uleb(&f->imms, 1);
    buf_uleb(&f->imms, d_ins);
    buf_u8(&f->ops, (uint8_t)EIR2_OP_EXTRACTELT);
    buf_u8(&f->ops, pack_ty(EIR2_T_F64, EIR2_T_V2F64));
    buf_slot(&f->regs, 6);
    buf_slot(&f->regs, 5);
    buf_uleb(&f->imms, 1);

    /* SHUFFLE constant-source dual-imm: src0=shuf_c0, src1=shuf_c1, mask=(0,5,EIR2_SHUF_UNDEF,7)
     * -> (10.0f, 200.0f, 0.0f, 400.0f) */
    buf_u8(&f->ops, (uint8_t)EIR2_OP_SHUFFLE);
    buf_u8(&f->ops, pack_ty(EIR2_T_V4F32, EIR2_T_V4F32));
    buf_u8(&f->ops, EIR2_SHUF_HAS_SRC1 | EIR2_SHUF_SRC0_IMM | EIR2_SHUF_SRC1_IMM);
    buf_slot(&f->regs, 7);
    buf_uleb(&f->imms, c_sh0);
    buf_uleb(&f->imms, c_sh1);
    buf_uleb(&f->imms, 4);
    buf_uleb(&f->imms, 0);
    buf_uleb(&f->imms, 5);
    buf_uleb(&f->imms, EIR2_SHUF_UNDEF);
    buf_uleb(&f->imms, 7);

    /* Narrowing SHUFFLE v4f32 -> v2f32: pick lanes (3, 1) from v2=(3,6,12,20) -> (20, 6),
     * FPEXT v2f32 -> v2f64 -> (20.0, 6.0), and FPTRUNC v2f64 -> v2f32 -> (10.5f, -20.25f). */
    buf_u8(&f->ops, (uint8_t)EIR2_OP_SHUFFLE);
    buf_u8(&f->ops, pack_ty(EIR2_T_V2F32, EIR2_T_V4F32));
    buf_u8(&f->ops, 0);
    buf_slot(&f->regs, 8);
    buf_slot(&f->regs, 2);
    buf_uleb(&f->imms, 2);
    buf_uleb(&f->imms, 3);
    buf_uleb(&f->imms, 1);

    emit_un_r(f, EIR2_OP_FPEXT, EIR2_T_V2F64, EIR2_T_V2F32, 9, 8);
    emit_mov_imm_pool(f, EIR2_T_V2F64, 10, c_vda);
    emit_un_r(f, EIR2_OP_FPTRUNC, EIR2_T_V2F32, EIR2_T_V2F64, 11, 10); /* (10.5f, -20.25f) */

    /* Build v13 = (42.5f, 0.0f) via INSERTELT BASE_ZERO, then FCMP OGT v2f32(v8, v13)
     * producing a V2I64 mask (F, T) consumed by SELECT v2f32. */
    buf_u8(&f->ops, (uint8_t)EIR2_OP_INSERTELT);
    buf_u8(&f->ops, pack_ty(EIR2_T_V2F32, EIR2_T_F32));
    buf_u8(&f->ops, EIR2_INS_BASE_ZERO | EIR2_INS_ELT_IMM);
    buf_slot(&f->regs, 13);
    buf_uleb(&f->imms, 0);
    buf_uleb(&f->imms, f_ins);

    buf_u8(&f->ops, (uint8_t)EIR2_OP_FCMP);
    buf_u8(&f->ops, pack_ty(EIR2_T_V2I64, EIR2_T_V2F32));
    buf_u8(&f->ops, (uint8_t)EIR2_FCMP_OGT);
    buf_u8(&f->ops, 0);
    buf_slot(&f->regs, 12);
    buf_slot(&f->regs, 8);
    buf_slot(&f->regs, 13);
    /* select v2f32(mask=v12=(F,T), true=v8=(20,6), false=v11=(10.5,-20.25)) -> (10.5f, 6.0f) */
    emit_tri_rrr(f, EIR2_OP_SELECT, EIR2_T_V2F32, EIR2_T_V2F32, 14, 12, 8, 11);

    /* Cross-class BITCAST v2f32 -> i64 -> v2f32 */
    emit_un_r(f, EIR2_OP_BITCAST, EIR2_T_I64, EIR2_T_V2F32, 0, 14);
    emit_un_r(f, EIR2_OP_BITCAST, EIR2_T_V2F32, EIR2_T_I64, 15, 0);

    /* v4i32 ASHR + SITOFP v4i32->v4f32 + v2i64 ADD */
    emit_mov_imm_pool(f, EIR2_T_V4I32, 16, c_via);
    emit_mov_imm_pool(f, EIR2_T_V4I32, 17, c_vib);
    emit_bin_rr(f, EIR2_OP_ASHR, EIR2_T_V4I32, 18, 16, 17); /* (-4, 4, 4, -16) */
    emit_un_r(f, EIR2_OP_SITOFP, EIR2_T_V4F32, EIR2_T_V4I32, 19, 18);
    emit_mov_imm_pool(f, EIR2_T_V2I64, 20, c_vla);
    emit_mov_imm_pool(f, EIR2_T_V2I64, 21, c_vlb);
    emit_bin_rr(f, EIR2_OP_ADD, EIR2_T_V2I64, 22, 20, 21); /* (125, 25) */
    /* EXTRACTELT i64 lane 1 of v22 -> r1 (25) */
    buf_u8(&f->ops, (uint8_t)EIR2_OP_EXTRACTELT);
    buf_u8(&f->ops, pack_ty(EIR2_T_I64, EIR2_T_V2I64));
    buf_slot(&f->regs, 1);
    buf_slot(&f->regs, 22);
    buf_uleb(&f->imms, 1);

    emit_store_abs(f, EIR2_T_V4F32, 2, 0);
    emit_store_abs(f, EIR2_T_V4F32, 3, 16);
    emit_store_abs(f, EIR2_T_V4F32, 4, 32);
    emit_store_abs(f, EIR2_T_F64, 6, 48);
    emit_store_abs(f, EIR2_T_V4F32, 7, 56);
    emit_store_abs(f, EIR2_T_V2F64, 9, 72);
    emit_store_abs(f, EIR2_T_V2F32, 15, 88);
    emit_store_abs(f, EIR2_T_V4F32, 19, 96);
    emit_store_abs(f, EIR2_T_V2I64, 22, 112);
    emit_store_abs(f, EIR2_T_I64, 1, 128);
    emit_ret_void(f);

    Eir2Mem mem;
    char err[256];
    CHECK(run_mod_guard(&mb, 64u * 1024u, &mem, NULL, err, sizeof(err)) == 0, "SIMD test failed: %s", err);
    CHECK(read_f32(mem.base, 0) == 3.0f && read_f32(mem.base, 4) == 6.0f && read_f32(mem.base, 8) == 12.0f
              && read_f32(mem.base, 12) == 20.0f,
          "v4f32 fadd mismatch");
    CHECK(read_f32(mem.base, 16) == 1.0f && read_f32(mem.base, 20) == 2.0f && read_f32(mem.base, 24) == 3.0f
              && read_f32(mem.base, 28) == 4.0f,
          "v4f32 sqrt mismatch");
    CHECK(read_f32(mem.base, 32) == 0.0f && read_f32(mem.base, 36) == 0.0f && read_f32(mem.base, 40) == 42.5f
              && read_f32(mem.base, 44) == 0.0f,
          "insertelt BASE_ZERO mismatch");
    CHECK(read_f64(mem.base, 48) == -7.75, "insertelt BASE_POISON + extractelt mismatch");
    CHECK(read_f32(mem.base, 56) == 10.0f && read_f32(mem.base, 60) == 200.0f && read_f32(mem.base, 64) == 0.0f
              && read_f32(mem.base, 68) == 400.0f,
          "constant-source shuffle mismatch");
    CHECK(read_f64(mem.base, 72) == 20.0 && read_f64(mem.base, 80) == 6.0, "narrowing shuffle + fpext mismatch");
    CHECK(read_f32(mem.base, 88) == 10.5f && read_f32(mem.base, 92) == 6.0f,
          "v2f32 fcmp+select+bitcast mismatch: got (%.6g, %.6g)", read_f32(mem.base, 88), read_f32(mem.base, 92));
    CHECK(read_f32(mem.base, 96) == -4.0f && read_f32(mem.base, 100) == 4.0f && read_f32(mem.base, 104) == 4.0f
              && read_f32(mem.base, 108) == -16.0f,
          "v4i32 ashr + sitofp mismatch");
    CHECK(read_u64(mem.base, 112) == 125u && read_u64(mem.base, 120) == 25u && read_u64(mem.base, 128) == 25u,
          "v2i64 add + extractelt mismatch");
    eir2_mem_free(&mem);
    mod_free(&mb);
}

/* ---- Test 9: Module-level FTZ/DAZ flushing & FP env restoration ---------- */

static void build_ftz_module(ModBuild* mb, uint8_t flags, int do_trap) {
    mod_init(mb);
    mb->flags = flags;
    uint32_t s_void = mod_add_sig(mb, NULL, 0, NULL, 0);

    float f_sub = 1e-40f; /* f32 subnormal */
    float f_zero = 0.0f;
    float f_small = 1e-20f; /* normal; f_small * f_small = 1e-40f (subnormal) */
    double d_sub = 1e-310;  /* f64 subnormal */
    double d_zero = 0.0;
    double d_s1 = 1e-200;
    double d_s2 = 1e-115; /* normal * normal = 1e-315 (subnormal) */
    float vf_sub[4] = { 1e-40f, -1e-40f, 1e-20f, 1.0f };
    float vf_mul[4] = { 1.0f, 1.0f, 1e-20f, 2.0f };

    uint32_t i_fsub = mod_add_f32(mb, f_sub);
    uint32_t i_fz = mod_add_f32(mb, f_zero);
    uint32_t i_fsm = mod_add_f32(mb, f_small);
    uint32_t i_dsub = mod_add_f64(mb, d_sub);
    uint32_t i_dz = mod_add_f64(mb, d_zero);
    uint32_t i_ds1 = mod_add_f64(mb, d_s1);
    uint32_t i_ds2 = mod_add_f64(mb, d_s2);
    uint32_t i_vfsub = mod_add_v128(mb, vf_sub);
    uint32_t i_vfmul = mod_add_v128(mb, vf_mul);

    FuncBuild* f = mod_add_func(mb, s_void, 1, 0, 12);
    emit_mov_imm_pool(f, EIR2_T_F32, 0, i_fsub);
    emit_mov_imm_pool(f, EIR2_T_F32, 1, i_fz);
    emit_bin_rr(f, EIR2_OP_FADD, EIR2_T_F32, 2, 0, 1); /* DAZ test f32 */

    emit_mov_imm_pool(f, EIR2_T_F32, 3, i_fsm);
    emit_bin_rr(f, EIR2_OP_FMUL, EIR2_T_F32, 4, 3, 3); /* FTZ test f32 */

    emit_mov_imm_pool(f, EIR2_T_F64, 5, i_dsub);
    emit_mov_imm_pool(f, EIR2_T_F64, 6, i_dz);
    emit_bin_rr(f, EIR2_OP_FADD, EIR2_T_F64, 7, 5, 6); /* DAZ test f64 */

    emit_mov_imm_pool(f, EIR2_T_F64, 8, i_ds1);
    emit_mov_imm_pool(f, EIR2_T_F64, 9, i_ds2);
    emit_bin_rr(f, EIR2_OP_FMUL, EIR2_T_F64, 10, 8, 9); /* FTZ test f64 */

    emit_mov_imm_pool(f, EIR2_T_V4F32, 0, i_vfsub);
    emit_mov_imm_pool(f, EIR2_T_V4F32, 1, i_vfmul);
    emit_bin_rr(f, EIR2_OP_FMUL, EIR2_T_V4F32, 11, 0, 1); /* v4f32 DAZ+FTZ */

    emit_store_abs(f, EIR2_T_F32, 2, 0);
    emit_store_abs(f, EIR2_T_F32, 4, 4);
    emit_store_abs(f, EIR2_T_F64, 7, 8);
    emit_store_abs(f, EIR2_T_F64, 10, 16);
    emit_store_abs(f, EIR2_T_V4F32, 11, 24);
    if (do_trap)
        buf_u8(&f->ops, (uint8_t)EIR2_OP_TRAP);
    else
        emit_ret_void(f);
}

static void test_ftz_daz(void) {
    ModBuild mb;
    Eir2Mem mem;
    char err[256];

    /* Without EIR2_FLAG_FTZ: subnormals preserved. */
    build_ftz_module(&mb, 0, 0);
    CHECK(run_mod_guard(&mb, 64u * 1024u, &mem, NULL, err, sizeof(err)) == 0, "no-FTZ run failed: %s", err);
    CHECK(read_f32(mem.base, 0) != 0.0f, "no-FTZ f32 subnormal input was flushed");
    CHECK(read_f32(mem.base, 4) != 0.0f, "no-FTZ f32 subnormal product was flushed");
    CHECK(read_f64(mem.base, 8) != 0.0, "no-FTZ f64 subnormal input was flushed");
    CHECK(read_f64(mem.base, 16) != 0.0, "no-FTZ f64 subnormal product was flushed");
    CHECK(read_f32(mem.base, 24) != 0.0f && read_f32(mem.base, 32) != 0.0f && read_f32(mem.base, 36) == 2.0f,
          "no-FTZ v4f32 mismatch");
    eir2_mem_free(&mem);
    mod_free(&mb);

    /* With EIR2_FLAG_FTZ: subnormal inputs (DAZ) and outputs (FTZ) flush to zero. */
    build_ftz_module(&mb, EIR2_FLAG_FTZ, 0);
    CHECK(run_mod_guard(&mb, 64u * 1024u, &mem, NULL, err, sizeof(err)) == 0, "FTZ run failed: %s", err);
    CHECK(read_f32(mem.base, 0) == 0.0f, "FTZ f32 DAZ input did not flush to 0");
    CHECK(read_f32(mem.base, 4) == 0.0f, "FTZ f32 FTZ product did not flush to 0");
    CHECK(read_f64(mem.base, 8) == 0.0, "FTZ f64 DAZ input did not flush to 0");
    CHECK(read_f64(mem.base, 16) == 0.0, "FTZ f64 FTZ product did not flush to 0");
    CHECK(read_f32(mem.base, 24) == 0.0f && read_f32(mem.base, 28) == 0.0f && read_f32(mem.base, 32) == 0.0f
              && read_f32(mem.base, 36) == 2.0f,
          "FTZ v4f32 mismatch");
    eir2_mem_free(&mem);
    mod_free(&mb);

    /* Verify host FP environment was restored after FTZ normal return AND after FTZ trap. */
    volatile float host_sub = 1e-40f;
    volatile float host_zero = 0.0f;
    CHECK((host_sub + host_zero) != 0.0f, "host FP environment leaked FTZ/DAZ after normal return");

    build_ftz_module(&mb, EIR2_FLAG_FTZ, 1);
    CHECK(run_mod_guard(&mb, 64u * 1024u, &mem, NULL, err, sizeof(err)) != 0, "expected FTZ trap to fail");
    eir2_mem_free(&mem);
    mod_free(&mb);
    CHECK((host_sub + host_zero) != 0.0f, "host FP environment leaked FTZ/DAZ after trap");
}

/* ---- Test 10: Complete scalar opcodes, predicates, types & f32 math ------ */

static void emit_cmp_rr(FuncBuild* f, Eir2Op op, Eir2Type rty, Eir2Type oty, uint8_t pred, unsigned dst, unsigned lhs,
                        unsigned rhs) {
    buf_u8(&f->ops, (uint8_t)op);
    buf_u8(&f->ops, pack_ty(rty, oty));
    buf_u8(&f->ops, pred);
    buf_u8(&f->ops, 0);
    buf_slot(&f->regs, dst);
    buf_slot(&f->regs, lhs);
    buf_slot(&f->regs, rhs);
}

static void emit_br_cond(FuncBuild* f, unsigned cond_slot, uint32_t t_tgt, uint32_t f_tgt) {
    buf_u8(&f->ops, (uint8_t)EIR2_OP_BR_COND);
    buf_slot(&f->regs, cond_slot);
    buf_uleb(&f->imms, t_tgt);
    buf_uleb(&f->imms, f_tgt);
}

static void test_all_scalar_ops_and_f32_math(void) {
    ModBuild mb;
    mod_init(&mb);
    uint32_t s_void = mod_add_sig(&mb, NULL, 0, NULL, 0);

    uint32_t f_a = mod_add_f32(&mb, 9.5f);
    uint32_t f_b = mod_add_f32(&mb, 2.0f);
    uint32_t f_neg3_7 = mod_add_f32(&mb, -3.7f);
    uint32_t f_round_edge = mod_add_f32(&mb, 0.49999997f); /* largest f32 < 0.5 -> 1.0f */
    uint32_t f_2_5 = mod_add_f32(&mb, 2.5f);
    uint32_t f_9 = mod_add_f32(&mb, 9.0f);
    uint32_t f_1 = mod_add_f32(&mb, 1.0f);
    uint32_t f_3 = mod_add_f32(&mb, 3.0f);
    uint32_t f_nan = mod_add_f32(&mb, NAN);
    uint32_t d_neg12_75 = mod_add_f64(&mb, -12.75);
    uint32_t d_42_9 = mod_add_f64(&mb, 42.9);

    /* bb0 -> SWITCH default -> bb1 -> BR_COND (true) -> bb2 -> BR_COND (false) -> bb3 (store & ret); bb4=trap */
    FuncBuild* f = mod_add_func(&mb, s_void, 5, 48, 32);

    /* Bitwise & shifts & unsigned div/rem: AND, OR, XOR, SHL, LSHR, UDIV (non-zero), UREM */
    emit_mov_imm_i(f, EIR2_T_I32, 0, (int64_t)0xF0F000AAu);
    emit_mov_imm_i(f, EIR2_T_I32, 1, (int64_t)0x0FF00055u);
    emit_bin_rr(f, EIR2_OP_AND, EIR2_T_I32, 2, 0, 1);  /* 0x00F00000 */
    emit_bin_rr(f, EIR2_OP_OR, EIR2_T_I32, 3, 0, 1);   /* 0xFFF000FF */
    emit_bin_rr(f, EIR2_OP_XOR, EIR2_T_I32, 4, 0, 1);  /* 0xFF0000FF */
    emit_bin_ri(f, EIR2_OP_SHL, EIR2_T_I32, 5, 1, 4);  /* 0xFF000550 */
    emit_bin_ri(f, EIR2_OP_LSHR, EIR2_T_I32, 6, 0, 8); /* 0x00F0F000 */
    emit_mov_imm_i(f, EIR2_T_I32, 7, (int64_t)0xFFFFFFF0u);
    emit_mov_imm_i(f, EIR2_T_I32, 8, 10);
    emit_bin_rr(f, EIR2_OP_UDIV, EIR2_T_I32, 9, 7, 8);  /* 429496728 */
    emit_bin_rr(f, EIR2_OP_UREM, EIR2_T_I32, 10, 7, 8); /* 0 */

    /* SEXT, TRUNC, GEP (multi-offset), PTRTOINT (ptr->i64), INTTOPTR (narrow i8->ptr regression!),
     * MOV (INT + scalar FP), I1 & I16 types. */
    emit_mov_imm_i(f, EIR2_T_I16, 11, -300);                    /* 0xFED4 */
    emit_un_r(f, EIR2_OP_SEXT, EIR2_T_I32, EIR2_T_I16, 12, 11); /* -300 */
    emit_mov_imm_i(f, EIR2_T_I32, 13, 0x12345678);
    emit_un_r(f, EIR2_OP_TRUNC, EIR2_T_I16, EIR2_T_I32, 14, 13); /* 0x5678 */
    /* Regression for narrow INTTOPTR: r13 holds 0x12345678, inttoptr i8->ptr MUST zero-extend
     * only the low 8 bits (0x78), never leaking bits 8..31! */
    emit_un_r(f, EIR2_OP_INTTOPTR, EIR2_T_PTR, EIR2_T_I8, 15, 13); /* ptr 0x78 */
    /* GEP: ptr(0x78) + 0x100 + 8 = 0x180 */
    buf_u8(&f->ops, (uint8_t)EIR2_OP_GEP);
    buf_u8(&f->ops, pack_ty(EIR2_T_PTR, EIR2_T_I32));
    buf_u8(&f->ops, (uint8_t)(3u | EIR2_VAL_HAS_IMM));
    buf_u8(&f->ops, 0x06u);
    buf_slot(&f->regs, 16);
    buf_slot(&f->regs, 15);
    buf_sleb(&f->imms, 0x100);
    buf_sleb(&f->imms, 8);
    emit_un_r(f, EIR2_OP_PTRTOINT, EIR2_T_I64, EIR2_T_PTR, 17, 16); /* 0x180 */
    emit_mov(f, EIR2_T_I32, 18, 13);                                /* 0x12345678 */

    /* Scalar FP: FSUB, FDIV, FPEXT, FPTRUNC, SITOFP, UITOFP, finite FPTOSI, FPTOUI, MOV(f32) */
    emit_mov_imm_pool(f, EIR2_T_F32, 0, f_a);
    emit_mov_imm_pool(f, EIR2_T_F32, 1, f_b);
    emit_bin_rr(f, EIR2_OP_FSUB, EIR2_T_F32, 2, 0, 1);         /* 7.5f */
    emit_bin_rr(f, EIR2_OP_FDIV, EIR2_T_F32, 3, 0, 1);         /* 4.75f */
    emit_un_r(f, EIR2_OP_FPEXT, EIR2_T_F64, EIR2_T_F32, 4, 3); /* 4.75 */
    emit_mov_imm_pool(f, EIR2_T_F64, 5, d_neg12_75);
    emit_un_r(f, EIR2_OP_FPTRUNC, EIR2_T_F32, EIR2_T_F64, 6, 5); /* -12.75f */
    emit_un_r(f, EIR2_OP_SITOFP, EIR2_T_F64, EIR2_T_I32, 7, 12); /* -300.0 */
    emit_un_r(f, EIR2_OP_UITOFP, EIR2_T_F64, EIR2_T_I32, 8, 7);  /* 4294967280.0 */
    emit_un_r(f, EIR2_OP_FPTOSI, EIR2_T_I32, EIR2_T_F64, 19, 5); /* -12 */
    emit_mov_imm_pool(f, EIR2_T_F64, 9, d_42_9);
    emit_un_r(f, EIR2_OP_FPTOUI, EIR2_T_I32, EIR2_T_F64, 20, 9); /* 42 */
    emit_mov(f, EIR2_T_F32, 10, 2);                              /* 7.5f */

    /* Signed ICMP (SLT, SLE, SGT, SGE) + scalar FCMP (OEQ, ORD, UNO, UEQ, UNE) + scalar SELECT (INT & FP) */
    emit_mov_imm_i(f, EIR2_T_I32, 21, -5);
    emit_mov_imm_i(f, EIR2_T_I32, 22, 3);
    emit_cmp_rr(f, EIR2_OP_ICMP, EIR2_T_I1, EIR2_T_I32, EIR2_ICMP_SLT, 23, 21, 22); /* 1 */
    emit_cmp_rr(f, EIR2_OP_ICMP, EIR2_T_I1, EIR2_T_I32, EIR2_ICMP_SGE, 24, 21, 22); /* 0 */
    emit_cmp_rr(f, EIR2_OP_ICMP, EIR2_T_I1, EIR2_T_I32, EIR2_ICMP_SGT, 25, 22, 21); /* 1 */
    emit_cmp_rr(f, EIR2_OP_ICMP, EIR2_T_I1, EIR2_T_I32, EIR2_ICMP_SLE, 26, 21, 21); /* 1 */

    emit_mov_imm_pool(f, EIR2_T_F32, 11, f_nan);
    emit_cmp_rr(f, EIR2_OP_FCMP, EIR2_T_I1, EIR2_T_F32, EIR2_FCMP_UNO, 27, 11, 0); /* 1 */
    emit_cmp_rr(f, EIR2_OP_FCMP, EIR2_T_I1, EIR2_T_F32, EIR2_FCMP_ORD, 28, 11, 0); /* 0 */
    emit_cmp_rr(f, EIR2_OP_FCMP, EIR2_T_I1, EIR2_T_F32, EIR2_FCMP_UEQ, 29, 11, 0); /* 1 */
    emit_cmp_rr(f, EIR2_OP_FCMP, EIR2_T_I1, EIR2_T_F32, EIR2_FCMP_UNE, 30, 0, 1);  /* 1 */
    emit_cmp_rr(f, EIR2_OP_FCMP, EIR2_T_I1, EIR2_T_F32, EIR2_FCMP_OEQ, 31, 0, 0);  /* 1 */

    /* Scalar SELECT: INT reg/reg + FP reg/imm */
    emit_tri_rrr(f, EIR2_OP_SELECT, EIR2_T_I32, EIR2_T_I32, 32, 23, 21, 22); /* -5 */
    emit_tri_rrr(f, EIR2_OP_SELECT, EIR2_T_F32, EIR2_T_F32, 12, 24, 0, 1);   /* 2.0f */

    /* Store/load I1, I16, PTR round-trip */
    emit_store_abs(f, EIR2_T_I1, 23, 300);
    emit_store_abs(f, EIR2_T_I16, 14, 302);
    emit_store_abs(f, EIR2_T_PTR, 16, 304);
    emit_load_abs(f, EIR2_T_I1, 33, 300);
    emit_load_abs(f, EIR2_T_I16, 34, 302);
    emit_load_abs(f, EIR2_T_PTR, 35, 304);

    /* SWITCH default edge: value 99 does not match case 1 -> takes default bb1 */
    emit_mov_imm_i(f, EIR2_T_I32, 36, 99);
    buf_u8(&f->ops, (uint8_t)EIR2_OP_SWITCH);
    buf_u8(&f->ops, (uint8_t)EIR2_T_I32);
    buf_slot(&f->regs, 36);
    buf_uleb(&f->imms, 1);
    buf_uleb(&f->imms, 1); /* default -> bb1 */
    buf_sleb(&f->imms, 1);
    buf_uleb(&f->imms, 4); /* case 1 -> trap bb4 */

    /* bb1: BR_COND true edge (r23 == 1 -> bb2, else trap bb4) */
    emit_br_cond(f, 23, 2, 4);

    /* bb2: BR_COND false edge (r24 == 0 -> bb3, else trap bb4) */
    emit_br_cond(f, 24, 4, 3);

    /* bb3: exercise all 15 scalar f32 CALL_MATH callees and store all results */
    const struct {
        Eir2MathCallee callee;
        uint32_t a_idx;
        uint32_t b_idx;
        int nsrc;
        unsigned dst;
    } f32_math[15] = {
        { EIR2_MATH_FLOOR, f_neg3_7, 0, 1, 13 },  { EIR2_MATH_CEIL, f_neg3_7, 0, 1, 14 },
        { EIR2_MATH_TRUNC, f_neg3_7, 0, 1, 15 },  { EIR2_MATH_ROUND, f_round_edge, 0, 1, 16 },
        { EIR2_MATH_NEARBYINT, f_2_5, 0, 1, 17 }, { EIR2_MATH_RINT, f_2_5, 0, 1, 18 },
        { EIR2_MATH_FABS, f_neg3_7, 0, 1, 19 },   { EIR2_MATH_SQRT, f_9, 0, 1, 20 },
        { EIR2_MATH_SIN, f_1, 0, 1, 21 },         { EIR2_MATH_COS, f_1, 0, 1, 22 },
        { EIR2_MATH_EXP2, f_3, 0, 1, 23 },        { EIR2_MATH_LOG2, f_9, 0, 1, 24 },
        { EIR2_MATH_POW, f_2_5, f_3, 2, 25 },     { EIR2_MATH_FMOD, f_9, f_2_5, 2, 26 },
        { EIR2_MATH_ATAN2, f_1, f_1, 2, 27 },
    };
    uint64_t int_keep = 0;
    for (unsigned r = 2; r <= 35; r++)
        if (r != 7 && r != 8 && r != 11 && r != 13 && r != 16 && r != 21 && r != 22)
            int_keep |= (UINT64_C(1) << r);
    uint64_t vec_keep = (UINT64_C(1) << 2) | (UINT64_C(1) << 3) | (UINT64_C(1) << 4) | (UINT64_C(1) << 6)
                        | (UINT64_C(1) << 7) | (UINT64_C(1) << 8) | (UINT64_C(1) << 10) | (UINT64_C(1) << 12);
    for (int k = 0; k < 15; k++) {
        buf_u8(&f->ops, (uint8_t)EIR2_OP_CALL_MATH);
        buf_u8(&f->ops, (uint8_t)f32_math[k].callee);
        buf_u8(&f->ops, (uint8_t)EIR2_T_F32);
        buf_u8(&f->ops, (uint8_t)((unsigned)f32_math[k].nsrc | EIR2_VAL_HAS_IMM));
        buf_u8(&f->ops, (uint8_t)(f32_math[k].nsrc == 2 ? 0x03u : 0x01u));
        buf_slot(&f->regs, f32_math[k].dst);
        buf_uleb(&f->imms, f32_math[k].a_idx);
        if (f32_math[k].nsrc == 2)
            buf_uleb(&f->imms, f32_math[k].b_idx);
        vec_keep |= (UINT64_C(1) << f32_math[k].dst);
    }

    emit_store_abs(f, EIR2_T_I32, 2, 0);
    emit_store_abs(f, EIR2_T_I32, 3, 4);
    emit_store_abs(f, EIR2_T_I32, 4, 8);
    emit_store_abs(f, EIR2_T_I32, 5, 12);
    emit_store_abs(f, EIR2_T_I32, 6, 16);
    emit_store_abs(f, EIR2_T_I32, 9, 20);
    emit_store_abs(f, EIR2_T_I32, 10, 24);
    emit_store_abs(f, EIR2_T_I32, 12, 28);
    emit_store_abs(f, EIR2_T_I32, 14, 32);
    emit_store_abs(f, EIR2_T_PTR, 15, 36);
    emit_store_abs(f, EIR2_T_I64, 17, 40);
    emit_store_abs(f, EIR2_T_I32, 18, 48);
    emit_store_abs(f, EIR2_T_I32, 19, 52);
    emit_store_abs(f, EIR2_T_I32, 20, 56);
    emit_store_abs(f, EIR2_T_I32, 32, 60);
    emit_store_abs(f, EIR2_T_F32, 2, 64);
    emit_store_abs(f, EIR2_T_F32, 3, 68);
    emit_store_abs(f, EIR2_T_F64, 4, 72);
    emit_store_abs(f, EIR2_T_F32, 6, 80);
    emit_store_abs(f, EIR2_T_F64, 7, 88);
    emit_store_abs(f, EIR2_T_F64, 8, 96);
    emit_store_abs(f, EIR2_T_F32, 10, 104);
    emit_store_abs(f, EIR2_T_F32, 12, 108);
    /* Pack 9 compare flags into bytes 112..120 */
    for (unsigned k = 0; k < 9; k++)
        emit_store_abs(f, EIR2_T_I1, 23 + k, 112 + (int64_t)k);
    emit_store_abs(f, EIR2_T_I32, 33, 124);
    emit_store_abs(f, EIR2_T_I32, 34, 128);
    emit_store_abs(f, EIR2_T_I32, 35, 132);
    for (int k = 0; k < 15; k++)
        emit_store_abs(f, EIR2_T_F32, f32_math[k].dst, 140 + k * 4);
    emit_ret_void(f);

    /* bb4: trap if switch default / br_cond took wrong branch */
    buf_u8(&f->ops, (uint8_t)EIR2_OP_TRAP);

    Eir2Mem mem;
    char err[256];
    CHECK(run_mod_guard(&mb, 64u * 1024u, &mem, NULL, err, sizeof(err)) == 0, "all-scalar+f32math failed: %s", err);
    CHECK(read_u32(mem.base, 0) == 0x00F00000u, "and mismatch");
    CHECK(read_u32(mem.base, 4) == 0xFFF000FFu, "or mismatch");
    CHECK(read_u32(mem.base, 8) == 0xFF0000FFu, "xor mismatch");
    CHECK(read_u32(mem.base, 12) == 0xFF000550u, "shl mismatch");
    CHECK(read_u32(mem.base, 16) == 0x00F0F000u, "lshr mismatch");
    CHECK(read_u32(mem.base, 20) == 429496728u && read_u32(mem.base, 24) == 0u, "udiv/urem mismatch");
    CHECK((int32_t)read_u32(mem.base, 28) == -300, "sext i16->i32 mismatch");
    CHECK(read_u32(mem.base, 32) == 0x5678u, "trunc i32->i16 mismatch");
    CHECK(read_u32(mem.base, 36) == 0x78u, "narrow inttoptr i8->ptr leaked upper bits: got 0x%x",
          read_u32(mem.base, 36));
    CHECK(read_u64(mem.base, 40) == 0x180u, "gep + ptrtoint mismatch");
    CHECK(read_u32(mem.base, 48) == 0x12345678u, "mov i32 mismatch");
    CHECK((int32_t)read_u32(mem.base, 52) == -12, "finite fptosi mismatch");
    CHECK(read_u32(mem.base, 56) == 42u, "fptoui mismatch");
    CHECK((int32_t)read_u32(mem.base, 60) == -5, "scalar int select mismatch");
    CHECK(read_f32(mem.base, 64) == 7.5f && read_f32(mem.base, 68) == 4.75f, "fsub/fdiv mismatch");
    CHECK(read_f64(mem.base, 72) == 4.75 && read_f32(mem.base, 80) == -12.75f, "fpext/fptrunc mismatch");
    CHECK(read_f64(mem.base, 88) == -300.0 && read_f64(mem.base, 96) == 4294967280.0, "sitofp/uitofp mismatch");
    CHECK(read_f32(mem.base, 104) == 7.5f && read_f32(mem.base, 108) == 2.0f, "mov/select f32 mismatch");
    const uint8_t want_cmp[9] = { 1, 0, 1, 1, 1, 0, 1, 1, 1 };
    for (unsigned k = 0; k < 9; k++)
        CHECK(mem.base[112 + k] == want_cmp[k], "cmp flag %u got %u want %u", k, mem.base[112 + k], want_cmp[k]);
    CHECK(read_u32(mem.base, 124) == 1u && read_u32(mem.base, 128) == 0x5678u && read_u32(mem.base, 132) == 0x180u,
          "i1/i16/ptr load/store mismatch");

    CHECK(read_f32(mem.base, 140 + 0 * 4) == -4.0f, "f32 floor mismatch");
    CHECK(read_f32(mem.base, 140 + 1 * 4) == -3.0f, "f32 ceil mismatch");
    CHECK(read_f32(mem.base, 140 + 2 * 4) == -3.0f, "f32 trunc mismatch");
    CHECK(read_f32(mem.base, 140 + 3 * 4) == 1.0f, "f32 round(0.49999997f) != 1.0f");
    CHECK(read_f32(mem.base, 140 + 4 * 4) == 2.0f && read_f32(mem.base, 140 + 5 * 4) == 2.0f,
          "f32 nearbyint/rint mismatch");
    CHECK(read_f32(mem.base, 140 + 6 * 4) == 3.7f && read_f32(mem.base, 140 + 7 * 4) == 3.0f, "f32 fabs/sqrt mismatch");
    CHECK(fabsf(read_f32(mem.base, 140 + 8 * 4) - sinf(1.0f)) < 1e-6f, "f32 sin mismatch");
    CHECK(fabsf(read_f32(mem.base, 140 + 9 * 4) - cosf(1.0f)) < 1e-6f, "f32 cos mismatch");
    CHECK(fabsf(read_f32(mem.base, 140 + 10 * 4) - 8.0f) < 1e-5f, "f32 exp2 mismatch");
    CHECK(fabsf(read_f32(mem.base, 140 + 11 * 4) - log2f(9.0f)) < 1e-5f, "f32 log2 mismatch");
    CHECK(fabsf(read_f32(mem.base, 140 + 12 * 4) - 15.625f) < 1e-5f, "f32 pow mismatch");
    CHECK(fabsf(read_f32(mem.base, 140 + 13 * 4) - 1.5f) < 1e-5f, "f32 fmod mismatch");
    CHECK(fabsf(read_f32(mem.base, 140 + 14 * 4) - atan2f(1.0f, 1.0f)) < 1e-6f, "f32 atan2 mismatch");
    eir2_mem_free(&mem);
    mod_free(&mb);
}

/* ---- Test 11: Extended SIMD ops, VEC loads, reg INSERTELT, widening SHUF - */

static void test_simd_extended_and_vec_loads(void) {
    ModBuild mb;
    mod_init(&mb);
    uint32_t s_void = mod_add_sig(&mb, NULL, 0, NULL, 0);

    double vd_a[2] = { 16.0, 25.0 };
    double vd_b[2] = { 4.0, 50.0 };
    float vf_a[4] = { 1.5f, -2.5f, 3.25f, 4.75f };
    float vf_b[4] = { 10.0f, 20.0f, 30.0f, 40.0f };
    int32_t vi_a[4] = { 10, 20, 30, 40 };
    int32_t vi_b[4] = { 3, 25, 3, 4 };
    int32_t vi_sh[4] = { 1, 2, 32, 0 }; /* lane 2 tests shift >= width */

    uint32_t c_vda = mod_add_v128(&mb, vd_a);
    uint32_t c_vdb = mod_add_v128(&mb, vd_b);
    uint32_t c_vfa = mod_add_v128(&mb, vf_a);
    uint32_t c_vfb = mod_add_v128(&mb, vf_b);
    uint32_t c_via = mod_add_v128(&mb, vi_a);
    uint32_t c_vib = mod_add_v128(&mb, vi_b);
    uint32_t c_vish = mod_add_v128(&mb, vi_sh);
    uint32_t f_elt = mod_add_f32(&mb, 99.5f);

    FuncBuild* f = mod_add_func(&mb, s_void, 1, 8, 32);

    /* VEC LOAD across all 3 byte sizes: 4B (f32), 8B (f64, v2f32), 16B (v4f32, v2f64, v4i32) */
    emit_load_abs(f, EIR2_T_F32, 0, 512);
    emit_load_abs(f, EIR2_T_F64, 1, 520);
    emit_load_abs(f, EIR2_T_V2F32, 2, 528);
    emit_load_abs(f, EIR2_T_V4F32, 3, 544);
    emit_load_abs(f, EIR2_T_V2F64, 4, 560);

    /* v2f64 arithmetic (FSUB/FMUL/FDIV/FMIN/FMAX/FNEG) + FCMP + 128-bit SELECT + CALL_MATH sqrt.v2f64 */
    emit_mov_imm_pool(f, EIR2_T_V2F64, 5, c_vda);                                      /* (16, 25) */
    emit_mov_imm_pool(f, EIR2_T_V2F64, 6, c_vdb);                                      /* (4, 50) */
    emit_bin_rr(f, EIR2_OP_FDIV, EIR2_T_V2F64, 7, 5, 6);                               /* (4.0, 0.5) */
    emit_bin_rr(f, EIR2_OP_FMIN, EIR2_T_V2F64, 8, 5, 6);                               /* (4.0, 25.0) */
    emit_bin_rr(f, EIR2_OP_FMAX, EIR2_T_V2F64, 9, 5, 6);                               /* (16.0, 50.0) */
    emit_un_r(f, EIR2_OP_FNEG, EIR2_T_V2F64, EIR2_T_V2F64, 10, 7);                     /* (-4.0, -0.5) */
    emit_cmp_rr(f, EIR2_OP_FCMP, EIR2_T_V2I64, EIR2_T_V2F64, EIR2_FCMP_OGT, 11, 5, 6); /* (T, F) */
    emit_tri_rrr(f, EIR2_OP_SELECT, EIR2_T_V2F64, EIR2_T_V2F64, 12, 11, 5, 6);         /* (16.0, 50.0) */
    buf_u8(&f->ops, (uint8_t)EIR2_OP_CALL_MATH);
    buf_u8(&f->ops, (uint8_t)EIR2_MATH_SQRT);
    buf_u8(&f->ops, (uint8_t)EIR2_T_V2F64);
    buf_u8(&f->ops, 1);
    buf_slot(&f->regs, 13);
    buf_slot(&f->regs, 5); /* (4.0, 5.0) */

    /* INSERTELT: (a) register base + register VEC elt; (b) BASE_IMM + register INT elt */
    emit_mov_imm_pool(f, EIR2_T_F32, 14, f_elt);
    buf_u8(&f->ops, (uint8_t)EIR2_OP_INSERTELT);
    buf_u8(&f->ops, pack_ty(EIR2_T_V4F32, EIR2_T_F32));
    buf_u8(&f->ops, 0); /* reg base, reg elt */
    buf_slot(&f->regs, 15);
    buf_slot(&f->regs, 3);
    buf_slot(&f->regs, 14);
    buf_uleb(&f->imms, 1); /* replace lane 1 of loaded v4f32 with 99.5f */

    emit_mov_imm_i(f, EIR2_T_I32, 0, 777);
    buf_u8(&f->ops, (uint8_t)EIR2_OP_INSERTELT);
    buf_u8(&f->ops, pack_ty(EIR2_T_V4I32, EIR2_T_I32));
    buf_u8(&f->ops, EIR2_INS_BASE_IMM); /* imm base, reg INT elt */
    buf_slot(&f->regs, 16);
    buf_slot(&f->regs, 0);
    buf_uleb(&f->imms, c_via);
    buf_uleb(&f->imms, 2); /* (10, 20, 777, 40) */

    /* SHUFFLE: (a) 2-source register shuffle; (b) widening v2f32 -> v4f32 */
    emit_mov_imm_pool(f, EIR2_T_V4F32, 17, c_vfa);
    emit_mov_imm_pool(f, EIR2_T_V4F32, 18, c_vfb);
    buf_u8(&f->ops, (uint8_t)EIR2_OP_SHUFFLE);
    buf_u8(&f->ops, pack_ty(EIR2_T_V4F32, EIR2_T_V4F32));
    buf_u8(&f->ops, EIR2_SHUF_HAS_SRC1);
    buf_slot(&f->regs, 19);
    buf_slot(&f->regs, 17);
    buf_slot(&f->regs, 18);
    buf_uleb(&f->imms, 4);
    buf_uleb(&f->imms, 0);
    buf_uleb(&f->imms, 5);
    buf_uleb(&f->imms, 2);
    buf_uleb(&f->imms, 7); /* (1.5, 20.0, 3.25, 40.0) */

    buf_u8(&f->ops, (uint8_t)EIR2_OP_SHUFFLE);
    buf_u8(&f->ops, pack_ty(EIR2_T_V4F32, EIR2_T_V2F32));
    buf_u8(&f->ops, 0);
    buf_slot(&f->regs, 20);
    buf_slot(&f->regs, 2); /* loaded v2f32 = (7.0f, 8.0f) */
    buf_uleb(&f->imms, 4);
    buf_uleb(&f->imms, 1);
    buf_uleb(&f->imms, 0);
    buf_uleb(&f->imms, 1);
    buf_uleb(&f->imms, 0); /* (8, 7, 8, 7) */

    /* Vector integer ops (SUB, MUL, SHL, LSHR, ICMP, AND/OR/XOR) + vector casts (FPTOSI, FPTOUI, UITOFP) */
    emit_mov_imm_pool(f, EIR2_T_V4I32, 21, c_via);
    emit_mov_imm_pool(f, EIR2_T_V4I32, 22, c_vib);
    emit_mov_imm_pool(f, EIR2_T_V4I32, 23, c_vish);
    emit_bin_rr(f, EIR2_OP_SUB, EIR2_T_V4I32, 24, 21, 22);                               /* (7, -5, 27, 36) */
    emit_bin_rr(f, EIR2_OP_MUL, EIR2_T_V4I32, 25, 21, 22);                               /* (30, 500, 90, 160) */
    emit_bin_rr(f, EIR2_OP_SHL, EIR2_T_V4I32, 26, 21, 23);                               /* (20, 80, 0, 40) */
    emit_bin_rr(f, EIR2_OP_LSHR, EIR2_T_V4I32, 27, 21, 23);                              /* (5, 5, 0, 40) */
    emit_cmp_rr(f, EIR2_OP_ICMP, EIR2_T_V4I32, EIR2_T_V4I32, EIR2_ICMP_SGT, 28, 21, 22); /* (T, F, T, T) */
    emit_bin_rr(f, EIR2_OP_XOR, EIR2_T_V4I32, 29, 21, 22);
    emit_un_r(f, EIR2_OP_FPTOSI, EIR2_T_V4I32, EIR2_T_V4F32, 30, 17); /* (1, -2, 3, 4) */
    emit_un_r(f, EIR2_OP_FPTOUI, EIR2_T_V4I32, EIR2_T_V4F32, 31, 18); /* (10, 20, 30, 40) */
    emit_un_r(f, EIR2_OP_UITOFP, EIR2_T_V4F32, EIR2_T_V4I32, 23, 31); /* (10f, 20f, 30f, 40f) */

    emit_store_abs(f, EIR2_T_F32, 0, 0);
    emit_store_abs(f, EIR2_T_F64, 1, 8);
    emit_store_abs(f, EIR2_T_V2F64, 4, 16);
    emit_store_abs(f, EIR2_T_V2F64, 7, 32);
    emit_store_abs(f, EIR2_T_V2F64, 8, 48);
    emit_store_abs(f, EIR2_T_V2F64, 9, 64);
    emit_store_abs(f, EIR2_T_V2F64, 10, 80);
    emit_store_abs(f, EIR2_T_V2F64, 12, 96);
    emit_store_abs(f, EIR2_T_V2F64, 13, 112);
    emit_store_abs(f, EIR2_T_V4F32, 15, 128);
    emit_store_abs(f, EIR2_T_V4I32, 16, 144);
    emit_store_abs(f, EIR2_T_V4F32, 19, 160);
    emit_store_abs(f, EIR2_T_V4F32, 20, 176);
    emit_store_abs(f, EIR2_T_V4I32, 24, 192);
    emit_store_abs(f, EIR2_T_V4I32, 25, 208);
    emit_store_abs(f, EIR2_T_V4I32, 26, 224);
    emit_store_abs(f, EIR2_T_V4I32, 27, 240);
    emit_store_abs(f, EIR2_T_V4I32, 28, 256);
    emit_store_abs(f, EIR2_T_V4I32, 29, 272);
    emit_store_abs(f, EIR2_T_V4I32, 30, 288);
    emit_store_abs(f, EIR2_T_V4F32, 23, 304);
    emit_ret_void(f);

    Eir2Mem mem;
    char err[256];
    CHECK(eir2_mem_reserve(&mem, 64u * 1024u, err, sizeof(err)) == 0, "reserve failed: %s", err);
    /* Seed memory at 512..575 for VEC LOAD tests */
    float s_f32 = 3.25f;
    double s_f64 = -6.5;
    float s_v2f32[2] = { 7.0f, 8.0f };
    float s_v4f32[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    double s_v2f64[2] = { 11.25, 22.5 };
    memcpy(mem.base + 512, &s_f32, 4);
    memcpy(mem.base + 520, &s_f64, 8);
    memcpy(mem.base + 528, s_v2f32, 8);
    memcpy(mem.base + 544, s_v4f32, 16);
    memcpy(mem.base + 560, s_v2f64, 16);

    Eir2ExecCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.mem = mem.base;
    ctx.mem_size = mem.usable;
    Buf pay = mod_finish(&mb);
    CHECK(eir2_exec_payload(pay.data, pay.len, &ctx, err, sizeof(err)) == 0, "simd extended failed: %s", err);

    CHECK(read_f32(mem.base, 0) == 3.25f && read_f64(mem.base, 8) == -6.5, "scalar VEC load mismatch");
    CHECK(read_f64(mem.base, 16) == 11.25 && read_f64(mem.base, 24) == 22.5, "v2f64 load mismatch");
    CHECK(read_f64(mem.base, 32) == 4.0 && read_f64(mem.base, 40) == 0.5, "v2f64 fdiv mismatch");
    CHECK(read_f64(mem.base, 48) == 4.0 && read_f64(mem.base, 56) == 25.0, "v2f64 fmin mismatch");
    CHECK(read_f64(mem.base, 64) == 16.0 && read_f64(mem.base, 72) == 50.0, "v2f64 fmax mismatch");
    CHECK(read_f64(mem.base, 80) == -4.0 && read_f64(mem.base, 88) == -0.5, "v2f64 fneg mismatch");
    CHECK(read_f64(mem.base, 96) == 16.0 && read_f64(mem.base, 104) == 50.0, "v2f64 128-bit select mismatch");
    CHECK(read_f64(mem.base, 112) == 4.0 && read_f64(mem.base, 120) == 5.0, "v2f64 sqrt mismatch");
    CHECK(read_f32(mem.base, 128) == 1.0f && read_f32(mem.base, 132) == 99.5f && read_f32(mem.base, 136) == 3.0f
              && read_f32(mem.base, 140) == 4.0f,
          "insertelt reg base + reg VEC elt mismatch");
    CHECK(read_u32(mem.base, 144) == 10u && read_u32(mem.base, 148) == 20u && read_u32(mem.base, 152) == 777u
              && read_u32(mem.base, 156) == 40u,
          "insertelt BASE_IMM + reg INT elt mismatch");
    CHECK(read_f32(mem.base, 160) == 1.5f && read_f32(mem.base, 164) == 20.0f && read_f32(mem.base, 168) == 3.25f
              && read_f32(mem.base, 172) == 40.0f,
          "2-src reg shuffle mismatch");
    CHECK(read_f32(mem.base, 176) == 8.0f && read_f32(mem.base, 180) == 7.0f && read_f32(mem.base, 184) == 8.0f
              && read_f32(mem.base, 188) == 7.0f,
          "widening v2f32->v4f32 shuffle mismatch");
    CHECK((int32_t)read_u32(mem.base, 192) == 7 && (int32_t)read_u32(mem.base, 196) == -5
              && (int32_t)read_u32(mem.base, 200) == 27 && (int32_t)read_u32(mem.base, 204) == 36,
          "v4i32 sub mismatch");
    CHECK(read_u32(mem.base, 208) == 30u && read_u32(mem.base, 212) == 500u && read_u32(mem.base, 216) == 90u
              && read_u32(mem.base, 220) == 160u,
          "v4i32 mul mismatch");
    CHECK(read_u32(mem.base, 224) == 20u && read_u32(mem.base, 228) == 80u && read_u32(mem.base, 232) == 0u
              && read_u32(mem.base, 236) == 40u,
          "v4i32 shl mismatch");
    CHECK(read_u32(mem.base, 240) == 5u && read_u32(mem.base, 244) == 5u && read_u32(mem.base, 248) == 0u
              && read_u32(mem.base, 252) == 40u,
          "v4i32 lshr mismatch");
    CHECK(read_u32(mem.base, 256) == 0xFFFFFFFFu && read_u32(mem.base, 260) == 0u
              && read_u32(mem.base, 264) == 0xFFFFFFFFu && read_u32(mem.base, 268) == 0xFFFFFFFFu,
          "v4i32 icmp sgt mismatch");
    CHECK(read_u32(mem.base, 272) == (10u ^ 3u) && read_u32(mem.base, 276) == (20u ^ 25u), "v4i32 xor mismatch");
    CHECK((int32_t)read_u32(mem.base, 288) == 1 && (int32_t)read_u32(mem.base, 292) == -2
              && (int32_t)read_u32(mem.base, 296) == 3 && (int32_t)read_u32(mem.base, 300) == 4,
          "v4f32->v4i32 fptosi mismatch");
    CHECK(read_f32(mem.base, 304) == 10.0f && read_f32(mem.base, 308) == 20.0f && read_f32(mem.base, 312) == 30.0f
              && read_f32(mem.base, 316) == 40.0f,
          "v4f32->v4i32 fptoui + uitofp mismatch");

    buf_free(&pay);
    eir2_mem_free(&mem);
    mod_free(&mb);
}

/* ---- Test 12: Call depth, ALLOCA discipline, limits, cancel & gsm errors - */

static void test_call_safety_and_runtime_limits(void) {
    Eir2Mem mem;
    char err[256];

    /* 1. Non-tail recursion hitting ctx->max_call_depth cleanly. */
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s_void = mod_add_sig(&mb, NULL, 0, NULL, 0);
        const Eir2Type p1[1] = { EIR2_T_I32 };
        uint32_t s_rec = mod_add_sig(&mb, p1, 1, NULL, 0);
        FuncBuild* f0 = mod_add_func(&mb, s_void, 1, 0, 0);
        buf_u8(&f0->ops, (uint8_t)EIR2_OP_CALL_INTERNAL);
        buf_u8(&f0->ops, EIR2_CALL_HAS_IMM);
        buf_u8(&f0->ops, 0x01u);
        buf_uleb(&f0->imms, 1);
        buf_sleb(&f0->imms, 20);
        emit_ret_void(f0);

        FuncBuild* f1 = mod_add_func(&mb, s_rec, 3, 2, 0);
        emit_br_icmp_ri(f1, EIR2_T_I32, EIR2_ICMP_EQ, 0, 0, 1, 2);
        emit_ret_void(f1); /* bb1 */
        emit_bin_ri(f1, EIR2_OP_SUB, EIR2_T_I32, 1, 0, 1);
        buf_u8(&f1->ops, (uint8_t)EIR2_OP_CALL_INTERNAL);
        buf_u8(&f1->ops, 0);
        buf_uleb(&f1->imms, 1);
        buf_slot(&f1->regs, 1);
        emit_ret_void(f1);

        Eir2ExecCtx ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.max_call_depth = 8;
        CHECK(run_mod_guard(&mb, 64u * 1024u, &mem, &ctx, err, sizeof(err)) != 0,
              "expected non-tail recursion to hit max_call_depth");
        eir2_mem_free(&mem);
        mod_free(&mb);
    }

    /* 2. Non-tail ALLOCA restoration across CALL_INTERNAL + ALLOCA exhaustion. */
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s_void = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f0 = mod_add_func(&mb, s_void, 1, 2, 0);
        /* Call f1 three times: f1 allocates 3000 bytes out of a 4096-byte arena,
         * which only succeeds if each non-tail return restores ctx->alloca_sp! */
        for (int k = 0; k < 3; k++) {
            buf_u8(&f0->ops, (uint8_t)EIR2_OP_CALL_INTERNAL);
            buf_u8(&f0->ops, 0);
            buf_uleb(&f0->imms, 1);
        }
        emit_alloca(f0, 0, 3000, 16);
        emit_store_abs(f0, EIR2_T_I32, 0, 0);
        emit_ret_void(f0);

        FuncBuild* f1 = mod_add_func(&mb, s_void, 1, 1, 0);
        emit_alloca(f1, 0, 3000, 16);
        emit_ret_void(f1);

        Eir2ExecCtx ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.alloca_sp = 64u * 1024u;
        ctx.alloca_limit = 64u * 1024u - 4096u;
        CHECK(run_mod_guard(&mb, 64u * 1024u, &mem, &ctx, err, sizeof(err)) == 0, "non-tail alloca restore failed: %s",
              err);
        CHECK(ctx.alloca_sp == 64u * 1024u, "entry alloca_sp not restored on return");
        eir2_mem_free(&mem);

        /* Shrink arena below 3000 bytes -> must exhaust cleanly. */
        memset(&ctx, 0, sizeof(ctx));
        ctx.alloca_sp = 64u * 1024u;
        ctx.alloca_limit = 64u * 1024u - 1024u;
        CHECK(run_mod_guard(&mb, 64u * 1024u, &mem, &ctx, err, sizeof(err)) != 0,
              "expected alloca arena exhaustion to fail");
        eir2_mem_free(&mem);
        mod_free(&mb);
    }

    /* 3. instr_limit, cancel_flag loop abort, and default HOST_COMMIT (NULL cb). */
    {
        ModBuild mb;
        mod_init(&mb);
        uint32_t s_void = mod_add_sig(&mb, NULL, 0, NULL, 0);
        FuncBuild* f0 = mod_add_func(&mb, s_void, 3, 2, 0);
        emit_mov_imm_i(f0, EIR2_T_I32, 0, 0);
        emit_br(f0, 1);
        /* bb1: count up to 10000 */
        emit_bin_ri(f0, EIR2_OP_ADD, EIR2_T_I32, 0, 0, 1);
        emit_br_icmp_ri(f0, EIR2_T_I32, EIR2_ICMP_ULT, 0, 10000, 1, 2);
        emit_ret_void(f0);

        Eir2ExecCtx ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.instr_limit = 100;
        CHECK(run_mod_guard(&mb, 64u * 1024u, &mem, &ctx, err, sizeof(err)) != 0, "expected instr_limit to abort");
        eir2_mem_free(&mem);

        volatile int cancel = 1;
        memset(&ctx, 0, sizeof(ctx));
        ctx.cancel_flag = &cancel;
        CHECK(run_mod_guard(&mb, 64u * 1024u, &mem, &ctx, err, sizeof(err)) != 0, "expected cancel_flag to abort");
        eir2_mem_free(&mem);
        mod_free(&mb);

        /* Default HOST_COMMIT (host_commit_cb == NULL): returns 0 when cancel=0, 1 when cancel=1. */
        ModBuild mhc;
        mod_init(&mhc);
        s_void = mod_add_sig(&mhc, NULL, 0, NULL, 0);
        FuncBuild* fh = mod_add_func(&mhc, s_void, 1, 1, 0);
        buf_u8(&fh->ops, (uint8_t)EIR2_OP_CALL_RUNTIME);
        buf_u8(&fh->ops, EIR2_CALL_HAS_IMM);
        buf_u8(&fh->ops, 0x01u);
        buf_uleb(&fh->imms, EIR2_INTRIN_HOST_COMMIT);
        buf_slot(&fh->regs, 0);
        buf_sleb(&fh->imms, 64);
        emit_store_abs(fh, EIR2_T_I32, 0, 0);
        emit_ret_void(fh);

        cancel = 0;
        memset(&ctx, 0, sizeof(ctx));
        ctx.cancel_flag = &cancel;
        CHECK(run_mod_guard(&mhc, 64u * 1024u, &mem, &ctx, err, sizeof(err)) == 0, "default host_commit(0) failed: %s",
              err);
        CHECK(read_u32(mem.base, 0) == 0u, "default host_commit should return 0 when not cancelled");
        eir2_mem_free(&mem);

        cancel = 1;
        memset(&ctx, 0, sizeof(ctx));
        ctx.cancel_flag = &cancel;
        CHECK(run_mod_guard(&mhc, 64u * 1024u, &mem, &ctx, err, sizeof(err)) == 0, "default host_commit(1) failed: %s",
              err);
        CHECK(read_u32(mem.base, 0) == 1u, "default host_commit should return 1 when cancelled");
        eir2_mem_free(&mem);
        mod_free(&mhc);

        /* Hostile HOST_COMMIT frame counts (< 0 and > EIR2_MAX_HOST_COMMIT_FRAMES) must fail cleanly. */
        const int32_t bad_frames[2] = { -1, (int32_t)(EIR2_MAX_HOST_COMMIT_FRAMES + 1u) };
        for (int bi = 0; bi < 2; bi++) {
            ModBuild mhb;
            mod_init(&mhb);
            uint32_t sv = mod_add_sig(&mhb, NULL, 0, NULL, 0);
            FuncBuild* fb = mod_add_func(&mhb, sv, 1, 1, 0);
            buf_u8(&fb->ops, (uint8_t)EIR2_OP_CALL_RUNTIME);
            buf_u8(&fb->ops, EIR2_CALL_HAS_IMM);
            buf_u8(&fb->ops, 0x01u);
            buf_uleb(&fb->imms, EIR2_INTRIN_HOST_COMMIT);
            buf_slot(&fb->regs, 0);
            buf_sleb(&fb->imms, bad_frames[bi]);
            emit_ret_void(fb);

            RuntimeTestState rst = { 0, 0, 100, 0 };
            memset(&ctx, 0, sizeof(ctx));
            ctx.runtime_ud = &rst;
            ctx.host_commit_cb = test_host_commit_cb;
            CHECK(run_mod_guard(&mhb, 64u * 1024u, &mem, &ctx, err, sizeof(err)) != 0,
                  "expected hostile host_commit(%d) to fail", bad_frames[bi]);
            CHECK(rst.commit_calls == 0, "hostile host_commit(%d) must not invoke host callback", bad_frames[bi]);
            eir2_mem_free(&mem);
            mod_free(&mhb);
        }

        /* Deterministic loop unwind on HOST_COMMIT cancel (no setjmp/longjmp). */
        {
            ModBuild ml;
            mod_init(&ml);
            uint32_t sv = mod_add_sig(&ml, NULL, 0, NULL, 0);
            FuncBuild* fl = mod_add_func(&ml, sv, 3, 4, 0);
            /* B0: r0 = 0; br B1 */
            emit_mov_imm_i(fl, EIR2_T_I32, 0, 0);
            emit_br(fl, 1);
            /* B1: r0 += 1; r1 = host_commit(128); br_cond (r1 != 0) -> B2 else B1 (up to 100) */
            emit_mov_imm_i(fl, EIR2_T_I32, 2, 1);
            emit_bin_rr(fl, EIR2_OP_ADD, EIR2_T_I32, 0, 0, 2);
            buf_u8(&fl->ops, (uint8_t)EIR2_OP_CALL_RUNTIME);
            buf_u8(&fl->ops, EIR2_CALL_HAS_IMM);
            buf_u8(&fl->ops, 0x01u);
            buf_uleb(&fl->imms, EIR2_INTRIN_HOST_COMMIT);
            buf_slot(&fl->regs, 1);
            buf_sleb(&fl->imms, 128);
            emit_mov_imm_i(fl, EIR2_T_I32, 3, 0);
            emit_cmp_rr(fl, EIR2_OP_ICMP, EIR2_T_I1, EIR2_T_I32, EIR2_ICMP_NE, 1, 1, 3);
            emit_br_cond(fl, 1, 2, 1);
            /* B2: mem[0] = r0; ret */
            emit_store_abs(fl, EIR2_T_I32, 0, 0);
            emit_ret_void(fl);

            RuntimeTestState rst = { 0, 0, 3, 0 };
            memset(&ctx, 0, sizeof(ctx));
            ctx.runtime_ud = &rst;
            ctx.host_commit_cb = test_host_commit_cb;
            CHECK(run_mod_guard(&ml, 64u * 1024u, &mem, &ctx, err, sizeof(err)) == 0,
                  "cooperative host_commit loop unwind failed: %s", err);
            CHECK(rst.commit_calls == 3 && read_u32(mem.base, 0) == 3u,
                  "expected 3 commits before cooperative unwind, got calls=%d count=%u", rst.commit_calls,
                  read_u32(mem.base, 0));
            eir2_mem_free(&mem);
            mod_free(&ml);
        }
    }
}

int main(void) {
    test_guard_reservation_and_validation_gate();
    test_high_slot_pressure();
    test_pcopy_cycles_and_large_bundle();
    test_calls_returns_live_masks_and_runtime();
    test_tail_calls();
    test_call_indirect();
    test_scalar_ops_control_flow_and_math();
    test_simd_lane_and_shuffle();
    test_ftz_daz();
    test_all_scalar_ops_and_f32_math();
    test_simd_extended_and_vec_loads();
    test_call_safety_and_runtime_limits();
    run_eir2_interp_ext_tests();

    if (g_interp_failures) {
        printf("test_eir2_interp: %d failure(s)\n", g_interp_failures);
        return 1;
    }
    printf("test_eir2_interp: PASS (all EIR v2 interpreter semantics tests green)\n");
    return 0;
}
