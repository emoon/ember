// test_eir_jit_x64.c — comprehensive synthetic stress, semantics, SIMD, and
// hostile-input parity suite for the single-pass EIR x86-64 JIT backend.
//
// Pure C (no LLVM, no Capstone, no legacy EIR v5). Every functional test
// compiles a validated EIR module, asserts compile time < 50 ms, runs both
// the EIR C reference interpreter (eir_exec) and the x86-64 JIT
// (eir_jit_exec) on identically seeded flat memory, and verifies bit-exact
// agreement.

#include "ember_eir.h"
#include "ember_eir_interp.h"
#include "ember_eir_jit.h"
#include "ember_eir_jit_rt.h"
#include "ember_eir_validate.h"

#include <math.h>
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

static int g_failures = 0;

#define CHECK(cond, ...)                                         \
    do {                                                         \
        if (!(cond)) {                                           \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);                        \
            fprintf(stderr, "\n");                               \
            g_failures++;                                        \
        }                                                        \
    } while (0)

// ---- Minimal EIR binary module builder --------------------------------

typedef struct {
    uint8_t* data;
    size_t len;
    size_t cap;
} Buf;

static void buf_free(Buf* b) {
    free(b->data);
    memset(b, 0, sizeof(*b));
}

static void buf_reserve(Buf* b, size_t add) {
    if (b->len + add <= b->cap)
        return;
    size_t nc = b->cap ? b->cap * 2 : 64;
    while (nc < b->len + add)
        nc *= 2;
    uint8_t* p = (uint8_t*)realloc(b->data, nc);
    if (!p) {
        fprintf(stderr, "OOM in test builder\n");
        exit(2);
    }
    b->data = p;
    b->cap = nc;
}

static void buf_u8(Buf* b, uint8_t v) {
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

static void buf_uleb(Buf* b, uint64_t v) {
    do {
        uint8_t byte = (uint8_t)(v & 0x7fu);
        v >>= 7;
        buf_u8(b, v ? (uint8_t)(byte | 0x80u) : byte);
    } while (v);
}

static void buf_sleb(Buf* b, int64_t v) {
    for (;;) {
        uint8_t byte = (uint8_t)(v & 0x7f);
        v >>= 7;
        if ((v == 0 && (byte & 0x40u) == 0) || (v == -1 && (byte & 0x40u) != 0)) {
            buf_u8(b, byte);
            return;
        }
        buf_u8(b, (uint8_t)(byte | 0x80u));
    }
}

static void buf_slot(Buf* b, unsigned s) {
    if (s < EIR_SLOT_ESCAPE) {
        buf_u8(b, (uint8_t)s);
    } else {
        buf_u8(b, EIR_SLOT_ESCAPE);
        buf_uleb(b, s);
    }
}

typedef struct {
    Buf ops, regs, imms;
    uint32_t sig_idx;
    uint32_t bb_count;
    uint16_t int_slots;
    uint16_t vec_slots;
} FnB;

typedef struct {
    uint8_t flags;
    uint32_t entry_func;
    uint8_t v128_pool[64][16];
    uint32_t v128_count;
    double f64_pool[128];
    uint32_t f64_count;
    float f32_pool[64];
    uint32_t f32_count;
    EirSigEntry sigs[32];
    uint32_t sig_count;
    Buf sig_types;
    EirIcallTableEntry icall_tables[8];
    uint32_t icall_table_count;
    uint32_t icall_entries[32];
    uint32_t icall_entry_count;
    FnB funcs[32];
    uint32_t func_count;
} ModB;

static void mb_init(ModB* mb) {
    memset(mb, 0, sizeof(*mb));
}

static void mb_free(ModB* mb) {
    buf_free(&mb->sig_types);
    for (uint32_t i = 0; i < mb->func_count; i++) {
        buf_free(&mb->funcs[i].ops);
        buf_free(&mb->funcs[i].regs);
        buf_free(&mb->funcs[i].imms);
    }
}

static uint32_t mb_v128(ModB* mb, const void* b16) {
    uint32_t idx = mb->v128_count++;
    memcpy(mb->v128_pool[idx], b16, 16);
    return idx;
}

static uint32_t mb_f64(ModB* mb, double v) {
    uint32_t idx = mb->f64_count++;
    mb->f64_pool[idx] = v;
    return idx;
}

static uint32_t mb_f32(ModB* mb, float v) {
    uint32_t idx = mb->f32_count++;
    mb->f32_pool[idx] = v;
    return idx;
}

static uint32_t mb_sig(ModB* mb, const EirType* p, uint16_t np, const EirType* r, uint16_t nr) {
    uint32_t idx = mb->sig_count++;
    mb->sigs[idx].types_off = (uint32_t)mb->sig_types.len;
    mb->sigs[idx].param_count = np;
    mb->sigs[idx].ret_count = nr;
    for (uint16_t i = 0; i < np; i++)
        buf_u8(&mb->sig_types, (uint8_t)p[i]);
    for (uint16_t i = 0; i < nr; i++)
        buf_u8(&mb->sig_types, (uint8_t)r[i]);
    return idx;
}

static uint32_t mb_icall(ModB* mb, uint32_t sig_idx, const uint32_t* fidxs, uint32_t cnt) {
    uint32_t ti = mb->icall_table_count++;
    mb->icall_tables[ti].sig_idx = sig_idx;
    mb->icall_tables[ti].entries_off = mb->icall_entry_count;
    mb->icall_tables[ti].entry_count = cnt;
    for (uint32_t i = 0; i < cnt; i++)
        mb->icall_entries[mb->icall_entry_count++] = fidxs[i];
    return ti;
}

static FnB* mb_fn(ModB* mb, uint32_t sig_idx, uint32_t bbs, uint16_t islots, uint16_t vslots) {
    FnB* f = &mb->funcs[mb->func_count++];
    memset(f, 0, sizeof(*f));
    f->sig_idx = sig_idx;
    f->bb_count = bbs;
    f->int_slots = islots;
    f->vec_slots = vslots;
    return f;
}

static Buf mb_finish(const ModB* mb) {
    Buf out = { 0 }, ops = { 0 }, regs = { 0 }, imms = { 0 };
    EirFuncEntry ftab[32];
    EirSectionHeader h;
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
    h.magic[0] = EIR_MAGIC0;
    h.magic[1] = EIR_MAGIC1;
    h.magic[2] = EIR_MAGIC2;
    h.magic[3] = EIR_MAGIC3;
    h.version = EIR_VERSION;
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
    buf_bytes(&out, mb->sigs, mb->sig_count * sizeof(EirSigEntry));
    buf_bytes(&out, mb->sig_types.data, mb->sig_types.len);
    if (mb->icall_table_count)
        buf_bytes(&out, mb->icall_tables, mb->icall_table_count * sizeof(EirIcallTableEntry));
    if (mb->icall_entry_count)
        buf_bytes(&out, mb->icall_entries, mb->icall_entry_count * sizeof(uint32_t));
    buf_bytes(&out, ftab, mb->func_count * sizeof(EirFuncEntry));
    buf_bytes(&out, ops.data, ops.len);
    buf_bytes(&out, regs.data, regs.len);
    buf_bytes(&out, imms.data, imms.len);

    buf_free(&ops);
    buf_free(&regs);
    buf_free(&imms);
    return out;
}

// ---- Instruction emitter helpers -----------------------------------------

static void em_mov_imm_i(FnB* f, EirType ty, unsigned dst, int64_t imm) {
    buf_u8(&f->ops, EIR_OP_MOV_IMM);
    buf_u8(&f->ops, (uint8_t)(ty | (ty << 4)));
    buf_slot(&f->regs, dst);
    buf_sleb(&f->imms, imm);
}

static void em_mov_imm_pool(FnB* f, EirType ty, unsigned dst, uint32_t idx) {
    buf_u8(&f->ops, EIR_OP_MOV_IMM);
    buf_u8(&f->ops, (uint8_t)(ty | (ty << 4)));
    buf_slot(&f->regs, dst);
    buf_uleb(&f->imms, idx);
}

static void em_mov(FnB* f, EirType ty, unsigned dst, unsigned src) {
    buf_u8(&f->ops, EIR_OP_MOV);
    buf_u8(&f->ops, (uint8_t)ty);
    buf_slot(&f->regs, dst);
    buf_slot(&f->regs, src);
}

static void em_val1_r(FnB* f, EirOp op, EirType rty, EirType aux, unsigned dst, unsigned s0) {
    buf_u8(&f->ops, (uint8_t)op);
    buf_u8(&f->ops, (uint8_t)(rty | (aux << 4)));
    buf_u8(&f->ops, 1u);
    buf_slot(&f->regs, dst);
    buf_slot(&f->regs, s0);
}

static void em_val2_rr(FnB* f, EirOp op, EirType rty, EirType aux, unsigned dst, unsigned s0, unsigned s1) {
    buf_u8(&f->ops, (uint8_t)op);
    buf_u8(&f->ops, (uint8_t)(rty | (aux << 4)));
    buf_u8(&f->ops, 2u);
    buf_slot(&f->regs, dst);
    buf_slot(&f->regs, s0);
    buf_slot(&f->regs, s1);
}

static void em_val2_ri(FnB* f, EirOp op, EirType rty, unsigned dst, unsigned s0, int64_t imm) {
    buf_u8(&f->ops, (uint8_t)op);
    buf_u8(&f->ops, (uint8_t)(rty | (rty << 4)));
    buf_u8(&f->ops, (uint8_t)(2u | EIR_VAL_HAS_IMM));
    buf_u8(&f->ops, 0x02u);
    buf_slot(&f->regs, dst);
    buf_slot(&f->regs, s0);
    buf_sleb(&f->imms, imm);
}

static void em_val3_rrr(FnB* f, EirOp op, EirType rty, EirType aux, unsigned dst, unsigned s0, unsigned s1,
                        unsigned s2) {
    buf_u8(&f->ops, (uint8_t)op);
    buf_u8(&f->ops, (uint8_t)(rty | (aux << 4)));
    buf_u8(&f->ops, 3u);
    buf_slot(&f->regs, dst);
    buf_slot(&f->regs, s0);
    buf_slot(&f->regs, s1);
    buf_slot(&f->regs, s2);
}

static void em_store_abs(FnB* f, EirType ty, unsigned val_slot, int64_t disp) {
    buf_u8(&f->ops, EIR_OP_STORE);
    buf_u8(&f->ops, (uint8_t)ty);
    buf_u8(&f->ops, 0);
    buf_slot(&f->regs, val_slot);
    buf_sleb(&f->imms, disp);
}

static void em_store_base(FnB* f, EirType ty, unsigned val_slot, unsigned base_slot, int64_t disp) {
    buf_u8(&f->ops, EIR_OP_STORE);
    buf_u8(&f->ops, (uint8_t)ty);
    buf_u8(&f->ops, EIR_MEM_HAS_BASE);
    buf_slot(&f->regs, val_slot);
    buf_slot(&f->regs, base_slot);
    buf_sleb(&f->imms, disp);
}

static void em_load_base(FnB* f, EirType ty, unsigned dst, unsigned base_slot, int64_t disp) {
    buf_u8(&f->ops, EIR_OP_LOAD);
    buf_u8(&f->ops, (uint8_t)ty);
    buf_u8(&f->ops, EIR_MEM_HAS_BASE);
    buf_slot(&f->regs, dst);
    buf_slot(&f->regs, base_slot);
    buf_sleb(&f->imms, disp);
}

static void em_ret_void(FnB* f) {
    buf_u8(&f->ops, EIR_OP_RET);
}

static void em_ret_regs(FnB* f, const unsigned* slots, unsigned nret) {
    buf_u8(&f->ops, EIR_OP_RET);
    if (nret > 0) {
        buf_u8(&f->ops, 0);
        for (unsigned i = 0; i < nret; i++)
            buf_slot(&f->regs, slots[i]);
    }
}

static void em_br(FnB* f, uint32_t tgt) {
    buf_u8(&f->ops, EIR_OP_BR);
    buf_uleb(&f->imms, tgt);
}

static void em_brcmp_i(FnB* f, EirType oty, uint8_t pred, unsigned lhs, int64_t rhs_imm, uint32_t t, uint32_t fl) {
    buf_u8(&f->ops, EIR_OP_BR_CMP);
    buf_u8(&f->ops, (uint8_t)oty);
    buf_u8(&f->ops, pred);
    buf_u8(&f->ops, EIR_CMP_B_IMM);
    buf_slot(&f->regs, lhs);
    buf_sleb(&f->imms, rhs_imm);
    buf_uleb(&f->imms, t);
    buf_uleb(&f->imms, fl);
}

static void em_alloca(FnB* f, unsigned dst, uint64_t size, uint64_t align) {
    buf_u8(&f->ops, EIR_OP_ALLOCA);
    buf_slot(&f->regs, dst);
    buf_uleb(&f->imms, size);
    buf_uleb(&f->imms, align);
}

// ---- Dual-engine parity runner (interp vs x64 JIT) -----------------------

typedef struct {
    void (*seed_mem)(uint8_t* mem, size_t size);
    void* runtime_ud;
    EirHostCommitFn host_commit_cb;
    EirGsmDecodeFn gsm_decode_cb;
    const volatile int* cancel_flag;
    uint32_t alloca_sp;
    uint32_t alloca_limit;
    uint32_t max_call_depth;
} RunOpts;

static int run_parity(const Buf* pay, size_t watch_bytes, uint8_t* out_mem, const RunOpts* opts,
                      double* out_compile_ms) {
    char err[256] = { 0 };
    EirModule m;
    if (eir_module_parse(pay->data, pay->len, &m, err, sizeof(err)) != 0) {
        CHECK(0, "eir_module_parse failed: %s", err);
        return -1;
    }

    EirJitModule jm;
    if (eir_jit_compile_module(&m, &jm, err, sizeof(err)) != 0) {
        CHECK(0, "eir_jit_compile_module failed: %s", err);
        eir_module_free(&m);
        return -1;
    }
    CHECK(jm.compile_ms < 50.0, "compile_ms %.3f ms exceeded 50 ms budget", jm.compile_ms);
    if (out_compile_ms)
        *out_compile_ms = jm.compile_ms;

    const uint64_t usable = 1u << 20;
    EirMem mi, mj;
    if (eir_mem_reserve(&mi, usable, err, sizeof(err)) != 0) {
        CHECK(0, "eir_mem_reserve failed: %s", err);
        eir_jit_module_free(&jm);
        eir_module_free(&m);
        return -1;
    }
    if (eir_jit_mem_reserve(&mj, usable, err, sizeof(err)) != 0) {
        CHECK(0, "eir_jit_mem_reserve failed: %s", err);
        eir_mem_free(&mi);
        eir_jit_module_free(&jm);
        eir_module_free(&m);
        return -1;
    }

    if (opts && opts->seed_mem) {
        opts->seed_mem(mi.base, (size_t)usable);
        opts->seed_mem(mj.base, (size_t)usable);
    }

    EirExecCtx ci, cj;
    memset(&ci, 0, sizeof(ci));
    memset(&cj, 0, sizeof(cj));
    ci.mem = mi.base;
    ci.mem_size = usable;
    cj.mem = mj.base;
    cj.mem_size = usable;
    ci.alloca_sp = (opts && opts->alloca_sp) ? opts->alloca_sp : (uint32_t)usable;
    ci.alloca_limit = (opts && opts->alloca_limit) ? opts->alloca_limit : (uint32_t)(usable - (1u << 16));
    cj.alloca_sp = ci.alloca_sp;
    cj.alloca_limit = ci.alloca_limit;
    if (opts) {
        ci.runtime_ud = opts->runtime_ud;
        ci.host_commit_cb = opts->host_commit_cb;
        ci.gsm_decode_cb = opts->gsm_decode_cb;
        ci.cancel_flag = opts->cancel_flag;
        ci.max_call_depth = opts->max_call_depth;
        cj.runtime_ud = opts->runtime_ud;
        cj.host_commit_cb = opts->host_commit_cb;
        cj.gsm_decode_cb = opts->gsm_decode_cb;
        cj.cancel_flag = opts->cancel_flag;
    }

    err[0] = 0;
    int rci = eir_exec(&m, m.entry_func, &ci, err, sizeof(err));
    CHECK(rci == 0, "interpreter failed: %s", err);

    err[0] = 0;
    int rcj = eir_jit_exec(&jm, &cj, err, sizeof(err));
    CHECK(rcj == 0, "JIT exec failed: %s", err);

    if (rci == 0 && rcj == 0) {
        int eq = (memcmp(mi.base, mj.base, watch_bytes) == 0);
        CHECK(eq, "JIT memory diverged from interpreter within first %zu bytes", watch_bytes);
        if (!eq) {
            for (size_t b = 0; b < watch_bytes; b++) {
                if (mi.base[b] != mj.base[b]) {
                    fprintf(stderr, "  first diff at byte 0x%zx: interp=0x%02x jit=0x%02x\n", b, mi.base[b],
                            mj.base[b]);
                    break;
                }
            }
        }
        if (out_mem)
            memcpy(out_mem, mj.base, watch_bytes);
    }

    eir_jit_mem_free(&mj);
    eir_mem_free(&mi);
    eir_jit_module_free(&jm);
    eir_module_free(&m);
    return (rci == 0 && rcj == 0) ? 0 : -1;
}

static int run_jit_fork_status(const Buf* pay) {
    char err[256] = { 0 };
    EirModule m;
    if (eir_module_parse(pay->data, pay->len, &m, err, sizeof(err)) != 0) {
        fprintf(stderr, "parse failed: %s\n", err);
        return -1;
    }
    EirJitModule jm;
    if (eir_jit_compile_module(&m, &jm, err, sizeof(err)) != 0) {
        fprintf(stderr, "compile failed: %s\n", err);
        eir_module_free(&m);
        return -1;
    }
    EirMem mem;
    if (eir_jit_mem_reserve(&mem, 1u << 20, err, sizeof(err)) != 0) {
        eir_jit_module_free(&jm);
        eir_module_free(&m);
        return -1;
    }
    pid_t pid = fork();
    if (pid == 0) {
        eir_jit_set_alloca(1u << 20, (1u << 20) - 4096u);
        jm.entry(mem.base);
        _exit(0);
    }
    int status = 0;
    if (pid < 0 || waitpid(pid, &status, 0) != pid)
        status = -1;
    eir_jit_mem_free(&mem);
    eir_jit_module_free(&jm);
    eir_module_free(&m);
    return status;
}

// ---- Test 1: High live-slot pressure (>12, >28, and >255 escaped) --------

static void test_high_slot_pressure(void) {
    printf("  high live-slot pressure (>12, >28, >255 escaped) ... ");
    ModB mb;
    mb_init(&mb);
    uint32_t s0 = mb_sig(&mb, NULL, 0, NULL, 0);
    // 300 INT slots and 300 VEC slots: covers 0..11 (hw), 12..35 (frame),
    // and 260..275 (0xFF escaped frame slots).
    FnB* f = mb_fn(&mb, s0, 1, 300, 300);

    for (unsigned i = 0; i < 36; i++)
        em_mov_imm_i(f, EIR_T_I64, i, (int64_t)(1000 + i * 17));
    for (unsigned i = 260; i < 276; i++)
        em_mov_imm_i(f, EIR_T_I64, i, (int64_t)(5000 + (i - 260) * 31));

    for (unsigned i = 0; i < 36; i++) {
        uint32_t fi = mb_f64(&mb, 1.25 * (double)(i + 1));
        em_mov_imm_pool(f, EIR_T_F64, i, fi);
    }
    for (unsigned i = 260; i < 276; i++) {
        uint32_t fi = mb_f64(&mb, -0.5 * (double)(i - 259));
        em_mov_imm_pool(f, EIR_T_F64, i, fi);
    }

    // Fold all simultaneously live INT slots into slot 299.
    em_mov_imm_i(f, EIR_T_I64, 299, 0);
    for (unsigned i = 0; i < 36; i++)
        em_val2_rr(f, EIR_OP_ADD, EIR_T_I64, EIR_T_I64, 299, 299, i);
    for (unsigned i = 260; i < 276; i++)
        em_val2_rr(f, EIR_OP_ADD, EIR_T_I64, EIR_T_I64, 299, 299, i);
    em_store_abs(f, EIR_T_I64, 299, 0);

    // Fold all simultaneously live VEC slots into slot 299.
    uint32_t zf = mb_f64(&mb, 0.0);
    em_mov_imm_pool(f, EIR_T_F64, 299, zf);
    for (unsigned i = 0; i < 36; i++)
        em_val2_rr(f, EIR_OP_FADD, EIR_T_F64, EIR_T_F64, 299, 299, i);
    for (unsigned i = 260; i < 276; i++)
        em_val2_rr(f, EIR_OP_FADD, EIR_T_F64, EIR_T_F64, 299, 299, i);
    em_store_abs(f, EIR_T_F64, 299, 8);
    em_ret_void(f);

    Buf pay = mb_finish(&mb);
    uint8_t mem[64] = { 0 };
    if (run_parity(&pay, 16, mem, NULL, NULL) == 0) {
        int64_t got_i = 0;
        double got_d = 0.0;
        memcpy(&got_i, mem, 8);
        memcpy(&got_d, mem + 8, 8);
        int64_t exp_i = 0;
        double exp_d = 0.0;
        for (unsigned i = 0; i < 36; i++) {
            exp_i += (int64_t)(1000 + i * 17);
            exp_d += 1.25 * (double)(i + 1);
        }
        for (unsigned i = 260; i < 276; i++) {
            exp_i += (int64_t)(5000 + (i - 260) * 31);
            exp_d += -0.5 * (double)(i - 259);
        }
        CHECK(got_i == exp_i, "high-pressure INT sum %lld != %lld", (long long)got_i, (long long)exp_i);
        CHECK(got_d == exp_d, "high-pressure VEC sum %.6f != %.6f", got_d, exp_d);
    }
    buf_free(&pay);
    mb_free(&mb);

    printf("ok\n");
}

// ---- Test 2: Spilled PHIs (PCOPY) & swap cycles (reg/frame/mixed/large) --

static void test_pcopy_cycles(void) {
    printf("  spilled PCOPY swap cycles, 80-move rotation, & 128-bit/v2f32 cycles ... ");
    ModB mb;
    mb_init(&mb);
    uint32_t s0 = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* f = mb_fn(&mb, s0, 1, 40, 48);

    for (unsigned i = 0; i < 40; i++) {
        em_mov_imm_i(f, EIR_T_I64, i, (int64_t)(i + 1));
        uint32_t fi = mb_f64(&mb, (double)(i + 100));
        em_mov_imm_pool(f, EIR_T_F64, i, fi);
    }

    // Emit an 80-move PCOPY:
    //   - 40 INT slots in a single 40-cycle crossing hw (0..11) and frame (12..39)
    //   - 39 VEC slots in a single 39-cycle rotation (0..38) + 1 immediate overwrite (39).
    buf_u8(&f->ops, EIR_OP_PCOPY);
    buf_uleb(&f->imms, 80);
    for (unsigned i = 0; i < 40; i++) {
        buf_u8(&f->ops, (uint8_t)EIR_T_I64);
        buf_slot(&f->regs, i);
        buf_slot(&f->regs, (i + 13u) % 40u);
    }
    for (unsigned i = 0; i < 39; i++) {
        buf_u8(&f->ops, (uint8_t)EIR_T_F64);
        buf_slot(&f->regs, i);
        buf_slot(&f->regs, (i + 1u) % 39u);
    }
    uint32_t imm_f = mb_f64(&mb, 999.5);
    buf_u8(&f->ops, (uint8_t)(EIR_T_F64 | EIR_PCOPY_IS_IMM));
    buf_slot(&f->regs, 39);
    buf_uleb(&f->imms, imm_f);

    for (unsigned i = 0; i < 40; i++)
        em_store_abs(f, EIR_T_I64, i, (int64_t)(i * 8u));
    for (unsigned i = 0; i < 40; i++)
        em_store_abs(f, EIR_T_F64, i, (int64_t)(320u + i * 8u));

    // 128-bit VEC swap cycles (v4f32 and v2i64 across hw & frame slots, with
    // distinct non-zero upper 64 bits) + v2f32 high-64-bit clearing via PCOPY.
    float vf0[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    float vf1[4] = { 5.0f, 6.0f, 7.0f, 8.0f };
    float vf2[4] = { 9.0f, 10.0f, 11.0f, 12.0f };
    int64_t vq0[2] = { INT64_C(0x1111222233334444), INT64_C(0x5555666677778888) };
    int64_t vq1[2] = { INT64_C(0x0102030405060708), INT64_C(0x1112131415161718) };
    float dirty_v2[4] = { 1.25f, -2.5f, 999.0f, -888.0f };
    em_mov_imm_pool(f, EIR_T_V4F32, 0, mb_v128(&mb, vf0));  // hw
    em_mov_imm_pool(f, EIR_T_V4F32, 1, mb_v128(&mb, vf1));  // hw
    em_mov_imm_pool(f, EIR_T_V4F32, 40, mb_v128(&mb, vf2)); // frame
    em_mov_imm_pool(f, EIR_T_V2I64, 2, mb_v128(&mb, vq0));  // hw
    em_mov_imm_pool(f, EIR_T_V2I64, 41, mb_v128(&mb, vq1)); // frame
    em_mov_imm_pool(f, EIR_T_V4F32, 42, mb_v128(&mb, dirty_v2));
    em_mov_imm_pool(f, EIR_T_V4F32, 3, mb_v128(&mb, dirty_v2));

    // 7-move PCOPY: 3-cycle v4f32 (0<-1<-40<-0), 2-cycle v2i64 (2<->41),
    // and v2f32 moves (hw<-frame 4<-42, frame<-hw 43<-3) clearing upper 64 bits.
    buf_u8(&f->ops, EIR_OP_PCOPY);
    buf_uleb(&f->imms, 7);
    buf_u8(&f->ops, (uint8_t)EIR_T_V4F32);
    buf_slot(&f->regs, 0);
    buf_slot(&f->regs, 1);
    buf_u8(&f->ops, (uint8_t)EIR_T_V4F32);
    buf_slot(&f->regs, 1);
    buf_slot(&f->regs, 40);
    buf_u8(&f->ops, (uint8_t)EIR_T_V4F32);
    buf_slot(&f->regs, 40);
    buf_slot(&f->regs, 0);
    buf_u8(&f->ops, (uint8_t)EIR_T_V2I64);
    buf_slot(&f->regs, 2);
    buf_slot(&f->regs, 41);
    buf_u8(&f->ops, (uint8_t)EIR_T_V2I64);
    buf_slot(&f->regs, 41);
    buf_slot(&f->regs, 2);
    buf_u8(&f->ops, (uint8_t)EIR_T_V2F32);
    buf_slot(&f->regs, 4);
    buf_slot(&f->regs, 42);
    buf_u8(&f->ops, (uint8_t)EIR_T_V2F32);
    buf_slot(&f->regs, 43);
    buf_slot(&f->regs, 3);

    unsigned off = 640;
    em_store_abs(f, EIR_T_V4F32, 0, off);
    off += 16;
    em_store_abs(f, EIR_T_V4F32, 1, off);
    off += 16;
    em_store_abs(f, EIR_T_V4F32, 40, off);
    off += 16;
    em_store_abs(f, EIR_T_V2I64, 2, off);
    off += 16;
    em_store_abs(f, EIR_T_V2I64, 41, off);
    off += 16;
    // Store v2f32 destinations as v2f32 (8 bytes each) for interp parity.
    em_store_abs(f, EIR_T_V2F32, 4, off);
    off += 8;
    em_store_abs(f, EIR_T_V2F32, 43, off);
    off += 8;
    em_ret_void(f);

    Buf pay = mb_finish(&mb);
    uint8_t mem[800] = { 0 };
    if (run_parity(&pay, off, mem, NULL, NULL) == 0) {
        for (unsigned i = 0; i < 40; i++) {
            int64_t got = 0;
            memcpy(&got, mem + i * 8u, 8);
            int64_t exp = (int64_t)(((i + 13u) % 40u) + 1u);
            CHECK(got == exp, "pcopy INT[%u] = %lld != %lld", i, (long long)got, (long long)exp);
        }
        double got39 = 0.0;
        memcpy(&got39, mem + 320u + 39u * 8u, 8);
        CHECK(got39 == 999.5, "pcopy VEC[39] = %.2f != 999.5", got39);
        // Verify 128-bit cycle upper lanes preserved bit-exact.
        float got_v0[4] = { 0 };
        memcpy(got_v0, mem + 640u, 16);
        CHECK(got_v0[2] == 7.0f && got_v0[3] == 8.0f, "pcopy 128-bit v4f32 upper lanes clobbered");
    }
    buf_free(&pay);
    mb_free(&mb);

    // Verify JIT PCOPY clears upper 64 bits on v2f32 moves even if source reg had dirty upper lanes.
    {
        ModB dm;
        mb_init(&dm);
        uint32_t dsv = mb_sig(&dm, NULL, 0, NULL, 0);
        FnB* df = mb_fn(&dm, dsv, 1, 0, 16);
        em_mov_imm_pool(df, EIR_T_V4F32, 0, mb_v128(&dm, dirty_v2));  // hw with dirty hi
        em_mov_imm_pool(df, EIR_T_V4F32, 13, mb_v128(&dm, dirty_v2)); // frame with dirty hi
        buf_u8(&df->ops, EIR_OP_PCOPY);
        buf_uleb(&df->imms, 2);
        buf_u8(&df->ops, (uint8_t)EIR_T_V2F32);
        buf_slot(&df->regs, 1);
        buf_slot(&df->regs, 13);
        buf_u8(&df->ops, (uint8_t)EIR_T_V2F32);
        buf_slot(&df->regs, 14);
        buf_slot(&df->regs, 0);
        em_store_abs(df, EIR_T_V4F32, 1, 0);
        em_store_abs(df, EIR_T_V4F32, 14, 16);
        em_ret_void(df);
        Buf dpay = mb_finish(&dm);
        char err[256] = { 0 };
        EirModule mod;
        EirJitModule jm;
        EirMem jmem;
        if (eir_module_parse(dpay.data, dpay.len, &mod, err, sizeof(err)) == 0
            && eir_jit_compile_module(&mod, &jm, err, sizeof(err)) == 0
            && eir_jit_mem_reserve(&jmem, 1u << 20, err, sizeof(err)) == 0) {
            EirExecCtx ctx = { 0 };
            ctx.mem = jmem.base;
            ctx.mem_size = 1u << 20;
            CHECK(eir_jit_exec(&jm, &ctx, err, sizeof(err)) == 0, "v2f32 pcopy hi-clear exec: %s", err);
            uint64_t hi1 = 0, hi14 = 0;
            memcpy(&hi1, jmem.base + 8, 8);
            memcpy(&hi14, jmem.base + 24, 8);
            CHECK(hi1 == 0 && hi14 == 0, "pcopy v2f32 did not clear upper 64 bits");
            eir_jit_mem_free(&jmem);
            eir_jit_module_free(&jm);
            eir_module_free(&mod);
        }
        buf_free(&dpay);
        mb_free(&dm);
    }

    printf("ok\n");
}

// ---- Test 3: Multi-scalar/vector calls & returns (>12 overflow) + live masks

static void test_multi_calls_and_live_masks(void) {
    printf("  multi-scalar/vector calls (>12 args/rets) & live-mask preservation ... ");
    ModB mb;
    mb_init(&mb);

    uint32_t sig_void = mb_sig(&mb, NULL, 0, NULL, 0);
    // Callee signature: 16 i64 + 16 f64 params (32 total, >12 in BOTH classes!),
    // returning 14 i64 + 2 f64 (16 returns, >12 INT!).
    EirType ptypes[32], rtypes[16];
    for (unsigned i = 0; i < 16; i++)
        ptypes[i] = EIR_T_I64;
    for (unsigned i = 0; i < 16; i++)
        ptypes[16 + i] = EIR_T_F64;
    for (unsigned i = 0; i < 14; i++)
        rtypes[i] = EIR_T_I64;
    rtypes[14] = EIR_T_F64;
    rtypes[15] = EIR_T_F64;
    uint32_t sig_big = mb_sig(&mb, ptypes, 32, rtypes, 16);

    // Func 0 (entry): defines 72 INT slots and 20 VEC slots, preserves live
    // subset across CALL_INTERNAL to Func 1 (including slot >= 64!).
    FnB* f0 = mb_fn(&mb, sig_void, 1, 72, 20);
    for (unsigned i = 0; i < 20; i++)
        em_mov_imm_i(f0, EIR_T_I64, i, (int64_t)(10 + i));
    em_mov_imm_i(f0, EIR_T_I64, 70, 777777); // >= 64: auto-preserved
    for (unsigned i = 0; i < 20; i++)
        em_mov_imm_pool(f0, EIR_T_F64, i, mb_f64(&mb, 0.5 * (double)(i + 1)));

    // Keep live: INT {0, 1, 5, 11, 12, 19} and VEC {0, 7, 11, 12, 19} (+ INT 70).
    // Pass INT slots 15..0 (reversed, including dead-after-call slots 2..4!) and
    // VEC slots 15..0, receive 14 INT rets into slots 20..33 and 2 VEC rets into 2..3.
    uint64_t int_live = (1ull << 0) | (1ull << 1) | (1ull << 5) | (1ull << 11) | (1ull << 12) | (1ull << 19);
    uint64_t vec_live = (1ull << 0) | (1ull << 7) | (1ull << 11) | (1ull << 12) | (1ull << 19);

    buf_u8(&f0->ops, EIR_OP_CALL_INTERNAL);
    buf_u8(&f0->ops, 0);    // no imm args
    buf_uleb(&f0->imms, 1); // fidx = 1
    (void)int_live;
    (void)vec_live;
    for (unsigned i = 0; i < 14; i++)
        buf_slot(&f0->regs, 20 + i); // INT ret dsts (frame-backed)
    buf_slot(&f0->regs, 2);          // VEC ret dst 0
    buf_slot(&f0->regs, 3);          // VEC ret dst 1
    for (unsigned i = 0; i < 16; i++)
        buf_slot(&f0->regs, 15 - i); // reversed INT args
    for (unsigned i = 0; i < 16; i++)
        buf_slot(&f0->regs, 15 - i); // reversed VEC args

    // Store all returned values + all preserved live values to memory.
    unsigned off = 0;
    for (unsigned i = 0; i < 14; i++) {
        em_store_abs(f0, EIR_T_I64, 20 + i, off);
        off += 8;
    }
    em_store_abs(f0, EIR_T_F64, 2, off);
    off += 8;
    em_store_abs(f0, EIR_T_F64, 3, off);
    off += 8;
    unsigned live_i[] = { 0, 1, 5, 11, 12, 19, 70 };
    for (unsigned i = 0; i < 7; i++) {
        em_store_abs(f0, EIR_T_I64, live_i[i], off);
        off += 8;
    }
    unsigned live_v[] = { 0, 7, 11, 12, 19 };
    for (unsigned i = 0; i < 5; i++) {
        em_store_abs(f0, EIR_T_F64, live_v[i], off);
        off += 8;
    }
    em_ret_void(f0);

    // Func 1: scrambles regs 0..15, computes 14 INT rets (each p[i] + p[15])
    // and 2 VEC rets (sum of first 8 VECs, sum of last 8 VECs).
    FnB* f1 = mb_fn(&mb, sig_big, 1, 32, 20);
    for (unsigned i = 0; i < 14; i++)
        em_val2_rr(f1, EIR_OP_ADD, EIR_T_I64, EIR_T_I64, 16 + i, i, 15);
    em_mov(f1, EIR_T_F64, 16, 0);
    for (unsigned i = 1; i < 8; i++)
        em_val2_rr(f1, EIR_OP_FADD, EIR_T_F64, EIR_T_F64, 16, 16, i);
    em_mov(f1, EIR_T_F64, 17, 8);
    for (unsigned i = 9; i < 16; i++)
        em_val2_rr(f1, EIR_OP_FADD, EIR_T_F64, EIR_T_F64, 17, 17, i);
    // Clobber hw regs 0..11 in callee to prove caller live-mask save/restore works!
    for (unsigned i = 0; i < 12; i++) {
        em_mov_imm_i(f1, EIR_T_I64, i, (int64_t)0xBAD0000 + i);
        em_mov_imm_pool(f1, EIR_T_F64, i, mb_f64(&mb, -999.0));
    }
    unsigned rslots[16];
    for (unsigned i = 0; i < 14; i++)
        rslots[i] = 16 + i;
    rslots[14] = 16;
    rslots[15] = 17;
    em_ret_regs(f1, rslots, 16);

    Buf pay = mb_finish(&mb);
    uint8_t mem[256] = { 0 };
    if (run_parity(&pay, off, mem, NULL, NULL) == 0) {
        int64_t r0 = 0, s70 = 0;
        memcpy(&r0, mem, 8);
        memcpy(&s70, mem + 16 * 8 + 6 * 8, 8);
        CHECK(r0 == (25 + 10), "big call ret[0]=%lld != 35", (long long)r0);
        CHECK(s70 == 777777, "slot 70 not preserved: %lld", (long long)s70);
    }
    buf_free(&pay);
    mb_free(&mb);

    // Part B: Overflow VEC returns (>12, 15 VEC returns including 128-bit v4f32 &
    // v2f64), EIR_CALL_HAS_IMM immediate args, and hw-register return dsts
    // overlapping live-mask bits (skip_i/skip_v) and forming a return swap cycle!
    mb_init(&mb);
    uint32_t sv2 = mb_sig(&mb, NULL, 0, NULL, 0);
    // Callee: 2 i64 + 1 v4f32 + 1 v2f64 params -> 1 i64 + 14 VEC (f64/v4f32/v2f64) = 15 returns.
    EirType vp[4] = { EIR_T_I64, EIR_T_I64, EIR_T_V4F32, EIR_T_V2F64 };
    EirType vr[16];
    vr[0] = EIR_T_I64;
    vr[1] = EIR_T_I64;
    for (unsigned i = 0; i < 12; i++)
        vr[2 + i] = EIR_T_F64;
    vr[14] = EIR_T_V4F32; // VEC ret #12 (overflow via EirJitXfer!)
    vr[15] = EIR_T_V2F64; // VEC ret #13 (overflow via EirJitXfer!)
    uint32_t sig_vret = mb_sig(&mb, vp, 4, vr, 16);

    float varg_f[4] = { 1.5f, 2.5f, 3.5f, 4.5f };
    double varg_d[2] = { -11.25, 22.75 };
    uint32_t cvf = mb_v128(&mb, varg_f);
    uint32_t cvd = mb_v128(&mb, varg_d);

    FnB* c0 = mb_fn(&mb, sv2, 1, 12, 20);
    // Seed caller live slots: INT {0, 1, 2}, VEC {0, 1, 2}.
    em_mov_imm_i(c0, EIR_T_I64, 0, 111);
    em_mov_imm_i(c0, EIR_T_I64, 1, 222);
    em_mov_imm_i(c0, EIR_T_I64, 2, 333); // stays preserved!
    em_mov_imm_pool(c0, EIR_T_F64, 0, mb_f64(&mb, 10.0));
    em_mov_imm_pool(c0, EIR_T_F64, 1, mb_f64(&mb, 20.0));
    em_mov_imm_pool(c0, EIR_T_F64, 2, mb_f64(&mb, 30.0)); // stays preserved!
    em_mov_imm_pool(c0, EIR_T_V4F32, 3, cvf);

    // Call Func 1 with:
    //   - EIR_CALL_HAS_IMM: arg0 = reg 0, arg1 = imm 500, arg2 = reg 3 (v4f32), arg3 = imm cvd (v2f64)
    //   - live masks include dsts {0,1} AND non-dst {2} -> tests skip_i/skip_v!
    //   - INT return dsts = {1, 0} (swap cycle!)
    //   - VEC return dsts = {1, 0, 4..13, 14, 15} (swap cycle on 0<->1 + overflow VEC rets 12..13 -> 14..15!).
    uint64_t il2 = (1ull << 0) | (1ull << 1) | (1ull << 2);
    uint64_t vl2 = (1ull << 0) | (1ull << 1) | (1ull << 2);
    buf_u8(&c0->ops, EIR_OP_CALL_INTERNAL);
    buf_u8(&c0->ops, EIR_CALL_HAS_IMM);
    buf_u8(&c0->ops, 0x0Au); // immmask: bits 1 and 3 are immediates!
    buf_uleb(&c0->imms, 1);
    (void)il2;
    (void)vl2;
    // 16 return dsts:
    buf_slot(&c0->regs, 1); // INT ret 0 -> slot 1
    buf_slot(&c0->regs, 0); // INT ret 1 -> slot 0
    buf_slot(&c0->regs, 1); // VEC ret 0 -> slot 1
    buf_slot(&c0->regs, 0); // VEC ret 1 -> slot 0
    for (unsigned i = 2; i < 14; i++)
        buf_slot(&c0->regs, 2 + i); // VEC rets 2..13 -> slots 4..15
    // 4 args (regs for 0, 2; imms for 1, 3):
    buf_slot(&c0->regs, 0);
    buf_slot(&c0->regs, 3);
    buf_sleb(&c0->imms, 500);
    buf_uleb(&c0->imms, cvd);

    unsigned off2 = 0;
    for (unsigned s = 0; s < 3; s++) {
        em_store_abs(c0, EIR_T_I64, s, off2);
        off2 += 8;
    }
    for (unsigned s = 0; s < 3; s++) {
        em_store_abs(c0, EIR_T_F64, s, off2);
        off2 += 8;
    }
    for (unsigned s = 4; s < 14; s++) {
        em_store_abs(c0, EIR_T_F64, s, off2);
        off2 += 8;
    }
    em_store_abs(c0, EIR_T_V4F32, 14, off2);
    off2 += 16;
    em_store_abs(c0, EIR_T_V2F64, 15, off2);
    off2 += 16;
    em_ret_void(c0);

    // Func 1: returns (p0+p1, p1-p0, 12 f64s, v4f32+v4f32, v2f64+v2f64) with
    // clobbered live regs 2 so caller preservation is verified.
    FnB* c1 = mb_fn(&mb, sig_vret, 1, 6, 20);
    em_val2_rr(c1, EIR_OP_ADD, EIR_T_I64, EIR_T_I64, 3, 0, 1);
    em_val2_rr(c1, EIR_OP_SUB, EIR_T_I64, EIR_T_I64, 4, 1, 0);
    em_val2_rr(c1, EIR_OP_FADD, EIR_T_V4F32, EIR_T_V4F32, 16, 0, 0);
    em_val2_rr(c1, EIR_OP_FADD, EIR_T_V2F64, EIR_T_V2F64, 17, 1, 1);
    for (unsigned i = 0; i < 12; i++)
        em_mov_imm_pool(c1, EIR_T_F64, 2 + i, mb_f64(&mb, 100.0 + (double)i));
    em_mov_imm_i(c1, EIR_T_I64, 2, 0xBAD);
    unsigned rs2[16];
    rs2[0] = 3;
    rs2[1] = 4;
    for (unsigned i = 0; i < 12; i++)
        rs2[2 + i] = 2 + i;
    rs2[14] = 16;
    rs2[15] = 17;
    em_ret_regs(c1, rs2, 16);

    Buf pay2 = mb_finish(&mb);
    uint8_t mem2[256] = { 0 };
    if (run_parity(&pay2, off2, mem2, NULL, NULL) == 0) {
        int64_t i0 = 0, i1 = 0, i2 = 0;
        memcpy(&i0, mem2, 8);
        memcpy(&i1, mem2 + 8, 8);
        memcpy(&i2, mem2 + 16, 8);
        CHECK(i0 == 389 && i1 == 611 && i2 == 333, "swap-ret/skip_i mismatch: %lld %lld %lld", (long long)i0,
              (long long)i1, (long long)i2);
        double d0 = 0, d1 = 0, d2 = 0;
        memcpy(&d0, mem2 + 24, 8);
        memcpy(&d1, mem2 + 32, 8);
        memcpy(&d2, mem2 + 40, 8);
        CHECK(d0 == 101.0 && d1 == 100.0 && d2 == 30.0, "swap-ret/skip_v mismatch: %.1f %.1f %.1f", d0, d1, d2);
        float out_vf[4] = { 0 };
        double out_vd[2] = { 0 };
        memcpy(out_vf, mem2 + off2 - 32, 16);
        memcpy(out_vd, mem2 + off2 - 16, 16);
        CHECK(out_vf[3] == 9.0f && out_vd[1] == 45.5, "overflow 128-bit VEC returns mismatch");
    }
    buf_free(&pay2);
    mb_free(&mb);
    printf("ok\n");
}

// ---- Test 4: TAIL_CALL (50,000 deep O(1) stack + alloca reclamation) -----

static void test_tail_call_deep(void) {
    printf("  TAIL_CALL 50,000 deep O(1) stack + alloca reclaim + frame mismatch ... ");
    ModB mb;
    mb_init(&mb);

    uint32_t sig_void = mb_sig(&mb, NULL, 0, NULL, 0);
    EirType tp[2] = { EIR_T_I64, EIR_T_I64 };
    EirType tr[1] = { EIR_T_I64 };
    uint32_t sig_rec = mb_sig(&mb, tp, 2, tr, 1);

    // Func 0 (entry): calls Func 1(50000, 0), stores result.
    FnB* f0 = mb_fn(&mb, sig_void, 1, 2, 0);
    em_mov_imm_i(f0, EIR_T_I64, 0, 50000);
    em_mov_imm_i(f0, EIR_T_I64, 1, 0);
    buf_u8(&f0->ops, EIR_OP_CALL_INTERNAL);
    buf_u8(&f0->ops, 0);
    buf_uleb(&f0->imms, 1);
    buf_slot(&f0->regs, 0);
    buf_slot(&f0->regs, 0);
    buf_slot(&f0->regs, 1);
    em_store_abs(f0, EIR_T_I64, 0, 0);
    em_ret_void(f0);

    // Func 1 (large frame: 24 INT slots + 64-byte ALLOCA per call):
    //   if n == 0 return acc;
    //   else tail_call Func 2(n - 1, acc + n).
    FnB* f1 = mb_fn(&mb, sig_rec, 3, 24, 0);
    em_alloca(f1, 20, 64, 16);
    em_store_base(f1, EIR_T_I64, 0, 20, 0); // touch alloca
    em_brcmp_i(f1, EIR_T_I64, EIR_ICMP_EQ, 0, 0, 1, 2);
    // b1: ret acc (slot 1)
    unsigned r1[1] = { 1 };
    em_ret_regs(f1, r1, 1);
    // b2: slot 22 = n - 1, slot 23 = acc + n; tail_call Func 2(slot 22, slot 23)
    em_val2_ri(f1, EIR_OP_SUB, EIR_T_I64, 22, 0, 1);
    em_val2_rr(f1, EIR_OP_ADD, EIR_T_I64, EIR_T_I64, 23, 1, 0);
    buf_u8(&f1->ops, EIR_OP_TAIL_CALL);
    buf_u8(&f1->ops, 0);
    buf_uleb(&f1->imms, 2);
    buf_slot(&f1->regs, 22);
    buf_slot(&f1->regs, 23);

    // Func 2 (tiny frameless leaf: 4 INT slots):
    //   if n == 0 return acc;
    //   else tail_call Func 1(n - 1, acc + n).
    FnB* f2 = mb_fn(&mb, sig_rec, 3, 4, 0);
    em_brcmp_i(f2, EIR_T_I64, EIR_ICMP_EQ, 0, 0, 1, 2);
    em_ret_regs(f2, r1, 1);
    em_val2_ri(f2, EIR_OP_SUB, EIR_T_I64, 2, 0, 1);
    em_val2_rr(f2, EIR_OP_ADD, EIR_T_I64, EIR_T_I64, 3, 1, 0);
    buf_u8(&f2->ops, EIR_OP_TAIL_CALL);
    buf_u8(&f2->ops, 0);
    buf_uleb(&f2->imms, 1);
    buf_slot(&f2->regs, 2);
    buf_slot(&f2->regs, 3);

    Buf pay = mb_finish(&mb);
    // Tight 4 KB alloca arena: 50,000 * 64 = 3.2 MB would blow up immediately
    // if TAIL_CALL didn't reclaim alloca_sp on every iteration!
    RunOpts opts;
    memset(&opts, 0, sizeof(opts));
    opts.alloca_sp = 1u << 20;
    opts.alloca_limit = (1u << 20) - 4096u;
    uint8_t mem[16] = { 0 };
    if (run_parity(&pay, 8, mem, &opts, NULL) == 0) {
        int64_t got = 0;
        memcpy(&got, mem, 8);
        int64_t exp = (int64_t)50000 * 50001 / 2;
        CHECK(got == exp, "tail_call sum %lld != %lld", (long long)got, (long long)exp);
    }
    buf_free(&pay);
    mb_free(&mb);

    printf("ok\n");
}

// ---- Test 5: CALL_INDIRECT / TAIL_CALL_INDIRECT (valid + OOB ud2 trap) ---

static void test_call_indirect(void) {
    printf("  CALL_INDIRECT & TAIL_CALL_INDIRECT (valid + OOB ud2 trap) ... ");
    ModB mb;
    mb_init(&mb);
    uint32_t sig_void = mb_sig(&mb, NULL, 0, NULL, 0);
    EirType tp[1] = { EIR_T_I32 }, tr[1] = { EIR_T_I32 };
    uint32_t sig_u = mb_sig(&mb, tp, 1, tr, 1);
    EirType tp2[2] = { EIR_T_I32, EIR_T_I32 };
    uint32_t sig_disp = mb_sig(&mb, tp2, 2, tr, 1);

    uint32_t tbl_fns[3] = { 1, 2, 3 };
    uint32_t ti = mb_icall(&mb, sig_u, tbl_fns, 3);

    // Func 0: seed ALL hw INT (0..11) and hw VEC (0..11, including 128-bit) live
    // across CALL_INDIRECT (with live masks) while callees clobber all hw regs 0..11;
    // also test TAIL_CALL_INDIRECT via Func 4.
    FnB* f0 = mb_fn(&mb, sig_void, 1, 14, 14);
    for (unsigned s = 0; s < 12; s++) {
        em_mov_imm_i(f0, EIR_T_I64, s, (int64_t)(1000 + s * 13));
        float lv[4] = { (float)(s + 1), (float)(s + 2), (float)(s + 3), (float)(s + 4) };
        em_mov_imm_pool(f0, EIR_T_V4F32, s, mb_v128(&mb, lv));
    }
    for (unsigned idx = 0; idx < 3; idx++) {
        em_mov_imm_i(f0, EIR_T_I32, 12, idx);
        em_mov_imm_i(f0, EIR_T_I32, 13, 10);
        buf_u8(&f0->ops, EIR_OP_CALL_INDIRECT);
        buf_u8(&f0->ops, 0);
        buf_uleb(&f0->imms, ti);
        buf_uleb(&f0->imms, sig_u);
        buf_slot(&f0->regs, 13);
        buf_slot(&f0->regs, 12);
        buf_slot(&f0->regs, 13);
        em_store_abs(f0, EIR_T_I32, 13, (int64_t)(idx * 4u));

        // Tail indirect via Func 4(idx, 20), also preserving live masks.
        em_mov_imm_i(f0, EIR_T_I32, 12, idx);
        em_mov_imm_i(f0, EIR_T_I32, 13, 20);
        buf_u8(&f0->ops, EIR_OP_CALL_INTERNAL);
        buf_u8(&f0->ops, 0);
        buf_uleb(&f0->imms, 4);
        buf_slot(&f0->regs, 13);
        buf_slot(&f0->regs, 12);
        buf_slot(&f0->regs, 13);
        em_store_abs(f0, EIR_T_I32, 13, (int64_t)(12u + idx * 4u));
    }
    unsigned ic_off = 24;
    for (unsigned s = 0; s < 12; s++) {
        em_store_abs(f0, EIR_T_I64, s, ic_off);
        ic_off += 8;
    }
    for (unsigned s = 0; s < 12; s++) {
        em_store_abs(f0, EIR_T_V4F32, s, ic_off);
        ic_off += 16;
    }
    em_ret_void(f0);

    // Func 1: x + 1, Func 2: x * 3, Func 3: x - 7; each clobbers hw INT/VEC 0..11!
    EirOp ic_ops[3] = { EIR_OP_ADD, EIR_OP_MUL, EIR_OP_SUB };
    int64_t ic_imms[3] = { 1, 3, 7 };
    for (int k = 0; k < 3; k++) {
        FnB* fk = mb_fn(&mb, sig_u, 1, 13, 12);
        em_val2_ri(fk, ic_ops[k], EIR_T_I32, 12, 0, ic_imms[k]);
        for (unsigned s = 0; s < 12; s++) {
            em_mov_imm_i(fk, EIR_T_I64, s, (int64_t)(0xBAD000 + k * 32 + s));
            em_mov_imm_pool(fk, EIR_T_F64, s, mb_f64(&mb, -777.0 - (double)s));
        }
        unsigned rk[1] = { 12 };
        em_ret_regs(fk, rk, 1);
    }

    // Func 4(idx, x): TAIL_CALL_INDIRECT tbl[idx](x).
    FnB* f4 = mb_fn(&mb, sig_disp, 1, 2, 0);
    buf_u8(&f4->ops, EIR_OP_TAIL_CALL_INDIRECT);
    buf_u8(&f4->ops, 0);
    buf_uleb(&f4->imms, ti);
    buf_uleb(&f4->imms, sig_u);
    buf_slot(&f4->regs, 0);
    buf_slot(&f4->regs, 1);

    Buf pay = mb_finish(&mb);
    uint8_t mem[512] = { 0 };
    if (run_parity(&pay, ic_off, mem, NULL, NULL) == 0) {
        int32_t exp[6] = { 11, 30, 3, 21, 60, 13 };
        for (int i = 0; i < 6; i++) {
            int32_t got = 0;
            memcpy(&got, mem + i * 4, 4);
            CHECK(got == exp[i], "icall[%d] = %d != %d", i, got, exp[i]);
        }
        for (unsigned s = 0; s < 12; s++) {
            int64_t gi = 0;
            memcpy(&gi, mem + 24u + s * 8u, 8);
            CHECK(gi == (int64_t)(1000 + s * 13), "icall live INT[%u] clobbered: %lld", s, (long long)gi);
            float gv[4] = { 0 };
            memcpy(gv, mem + 24u + 96u + s * 16u, 16);
            CHECK(gv[0] == (float)(s + 1) && gv[3] == (float)(s + 4), "icall live VEC[%u] clobbered", s);
        }
    }
    buf_free(&pay);
    mb_free(&mb);

    // Hostile OOB CALL_INDIRECT & TAIL_CALL_INDIRECT -> SIGILL (ud2).
    int64_t bad_indices[3] = { 3, -1, (int64_t)(1ull << 40) };
    for (int mode = 0; mode < 2; mode++) {
        for (int bi = 0; bi < 3; bi++) {
            ModB om;
            mb_init(&om);
            uint32_t sv = mb_sig(&om, NULL, 0, NULL, 0);
            uint32_t su = mb_sig(&om, tp, 1, tr, 1);
            uint32_t tfs[3] = { 1, 1, 1 };
            uint32_t oti = mb_icall(&om, su, tfs, 3);

            FnB* e = mb_fn(&om, sv, 1, 3, 0);
            if (mode == 0) {
                em_mov_imm_i(e, EIR_T_I64, 0, bad_indices[bi]);
                em_mov_imm_i(e, EIR_T_I32, 1, 42);
                buf_u8(&e->ops, EIR_OP_CALL_INDIRECT);
                buf_u8(&e->ops, 0);
                buf_uleb(&e->imms, oti);
                buf_uleb(&e->imms, su);
                buf_slot(&e->regs, 2);
                buf_slot(&e->regs, 0);
                buf_slot(&e->regs, 1);
                em_ret_void(e);
            } else {
                // Call helper Func 2 that does TAIL_CALL_INDIRECT with OOB idx.
                em_mov_imm_i(e, EIR_T_I64, 0, bad_indices[bi]);
                buf_u8(&e->ops, EIR_OP_CALL_INTERNAL);
                buf_u8(&e->ops, 0);
                buf_uleb(&e->imms, 2);
                buf_slot(&e->regs, 1);
                buf_slot(&e->regs, 0);
                em_ret_void(e);
            }

            FnB* callee = mb_fn(&om, su, 1, 1, 0);
            unsigned r0[1] = { 0 };
            em_ret_regs(callee, r0, 1);

            if (mode == 1) {
                EirType tp64[1] = { EIR_T_I64 };
                uint32_t s64 = mb_sig(&om, tp64, 1, tr, 1);
                FnB* td = mb_fn(&om, s64, 1, 2, 0);
                em_mov_imm_i(td, EIR_T_I32, 1, 7);
                buf_u8(&td->ops, EIR_OP_TAIL_CALL_INDIRECT);
                buf_u8(&td->ops, 0);
                buf_uleb(&td->imms, oti);
                buf_uleb(&td->imms, su);
                buf_slot(&td->regs, 0);
                buf_slot(&td->regs, 1);
            }

            Buf opay = mb_finish(&om);
            int st = run_jit_fork_status(&opay);
            CHECK(st >= 0 && WIFSIGNALED(st) && WTERMSIG(st) == SIGILL,
                  "OOB icall mode=%d idx=%lld did not trap SIGILL (status=%d)", mode, (long long)bad_indices[bi], st);
            buf_free(&opay);
            mb_free(&om);
        }
    }
    printf("ok\n");
}

// ---- Test 6: Register-direct SIMD / lane extract / insert / shuffle ------

static void test_simd_lane_and_shuffle(void) {
    printf("  register-direct SIMD, lane extract/insert (ZERO/POISON), & const shuffles ... ");
    ModB mb;
    mb_init(&mb);
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);

    float vf_a[4] = { 1.5f, -2.25f, 3.75f, 4.5f };
    float vf_b[4] = { 10.0f, 20.0f, 30.0f, 40.0f };
    double vd_a[2] = { 11.25, -22.5 };
    double vd_b[2] = { 33.75, 44.125 };
    int32_t vi_a[4] = { -10, 20, -30, 40 };
    int64_t vq_a[2] = { -100000000000ll, 200000000000ll };
    float v2_a[4] = { 5.5f, -6.5f, 0.0f, 0.0f };

    uint32_t ca = mb_v128(&mb, vf_a);
    uint32_t cb = mb_v128(&mb, vf_b);
    uint32_t cda = mb_v128(&mb, vd_a);
    uint32_t cdb = mb_v128(&mb, vd_b);
    uint32_t cia = mb_v128(&mb, vi_a);
    uint32_t cqa = mb_v128(&mb, vq_a);
    uint32_t c2a = mb_v128(&mb, v2_a);
    uint32_t cf32 = mb_f32(&mb, 99.25f);
    uint32_t cf64 = mb_f64(&mb, -77.5);

    // Func 0: pure hw-register leaf function (<=12 INT/VEC, NO calls, NO vtmp!)
    // so we can ALSO verify zero stack frame / zero stack round-trips!
    FnB* f = mb_fn(&mb, sv, 1, 8, 12);
    em_mov_imm_pool(f, EIR_T_V4F32, 0, ca);
    em_mov_imm_pool(f, EIR_T_V4F32, 1, cb);
    em_mov_imm_pool(f, EIR_T_V2F64, 2, cda);
    em_mov_imm_pool(f, EIR_T_V2F64, 3, cdb);
    em_mov_imm_pool(f, EIR_T_V4I32, 4, cia);
    em_mov_imm_pool(f, EIR_T_V2I64, 5, cqa);
    em_mov_imm_pool(f, EIR_T_V2F32, 6, c2a);
    em_mov_imm_pool(f, EIR_T_F32, 7, cf32);
    em_mov_imm_pool(f, EIR_T_F64, 8, cf64);

    unsigned off = 0;

    // 1. EXTRACTELT on all 4 lanes of v4f32, 2 lanes of v2f64, 4 of v4i32, 2 of v2i64, 2 of v2f32.
    for (unsigned l = 0; l < 4; l++) {
        buf_u8(&f->ops, EIR_OP_EXTRACTELT);
        buf_u8(&f->ops, (uint8_t)(EIR_T_F32 | (EIR_T_V4F32 << 4)));
        buf_slot(&f->regs, 9);
        buf_slot(&f->regs, 0);
        buf_uleb(&f->imms, l);
        em_store_abs(f, EIR_T_F32, 9, off);
        off += 4;
    }
    for (unsigned l = 0; l < 2; l++) {
        buf_u8(&f->ops, EIR_OP_EXTRACTELT);
        buf_u8(&f->ops, (uint8_t)(EIR_T_F64 | (EIR_T_V2F64 << 4)));
        buf_slot(&f->regs, 9);
        buf_slot(&f->regs, 2);
        buf_uleb(&f->imms, l);
        em_store_abs(f, EIR_T_F64, 9, off);
        off += 8;
    }
    for (unsigned l = 0; l < 4; l++) {
        buf_u8(&f->ops, EIR_OP_EXTRACTELT);
        buf_u8(&f->ops, (uint8_t)(EIR_T_I32 | (EIR_T_V4I32 << 4)));
        buf_slot(&f->regs, 0);
        buf_slot(&f->regs, 4);
        buf_uleb(&f->imms, l);
        em_store_abs(f, EIR_T_I32, 0, off);
        off += 4;
    }
    for (unsigned l = 0; l < 2; l++) {
        buf_u8(&f->ops, EIR_OP_EXTRACTELT);
        buf_u8(&f->ops, (uint8_t)(EIR_T_I64 | (EIR_T_V2I64 << 4)));
        buf_slot(&f->regs, 1);
        buf_slot(&f->regs, 5);
        buf_uleb(&f->imms, l);
        em_store_abs(f, EIR_T_I64, 1, off);
        off += 8;
    }
    for (unsigned l = 0; l < 2; l++) {
        buf_u8(&f->ops, EIR_OP_EXTRACTELT);
        buf_u8(&f->ops, (uint8_t)(EIR_T_F32 | (EIR_T_V2F32 << 4)));
        buf_slot(&f->regs, 9);
        buf_slot(&f->regs, 6);
        buf_uleb(&f->imms, l);
        em_store_abs(f, EIR_T_F32, 9, off);
        off += 4;
    }

    // 2. INSERTELT: BASE_ZERO (lane 0 & 2), BASE_POISON (lane 0 & 3), BASE_IMM,
    // reg base (v4f32, v2f64, v4i32, v2i64, v2f32), and ELT_IMM.
    for (unsigned mode = 0; mode < 2; mode++) {
        uint8_t bf = mode ? EIR_INS_BASE_POISON : EIR_INS_BASE_ZERO;
        buf_u8(&f->ops, EIR_OP_INSERTELT);
        buf_u8(&f->ops, (uint8_t)(EIR_T_V4F32 | (EIR_T_F32 << 4)));
        buf_u8(&f->ops, bf);
        buf_slot(&f->regs, 9);
        buf_slot(&f->regs, 7);
        buf_uleb(&f->imms, mode ? 3 : 0);
        em_store_abs(f, EIR_T_V4F32, 9, off);
        off += 16;

        buf_u8(&f->ops, EIR_OP_INSERTELT);
        buf_u8(&f->ops, (uint8_t)(EIR_T_V2F64 | (EIR_T_F64 << 4)));
        buf_u8(&f->ops, bf);
        buf_slot(&f->regs, 10);
        buf_slot(&f->regs, 8);
        buf_uleb(&f->imms, mode ? 1 : 0);
        em_store_abs(f, EIR_T_V2F64, 10, off);
        off += 16;
    }
    // BASE_IMM + reg elt into lane 2 of v4f32.
    buf_u8(&f->ops, EIR_OP_INSERTELT);
    buf_u8(&f->ops, (uint8_t)(EIR_T_V4F32 | (EIR_T_F32 << 4)));
    buf_u8(&f->ops, EIR_INS_BASE_IMM);
    buf_slot(&f->regs, 9);
    buf_slot(&f->regs, 7);
    buf_uleb(&f->imms, ca);
    buf_uleb(&f->imms, 2);
    em_store_abs(f, EIR_T_V4F32, 9, off);
    off += 16;

    // reg base + reg elt on v4i32 (lane 1) & v2i64 (lane 1).
    em_mov_imm_i(f, EIR_T_I32, 2, 123456);
    buf_u8(&f->ops, EIR_OP_INSERTELT);
    buf_u8(&f->ops, (uint8_t)(EIR_T_V4I32 | (EIR_T_I32 << 4)));
    buf_u8(&f->ops, 0);
    buf_slot(&f->regs, 9);
    buf_slot(&f->regs, 4);
    buf_slot(&f->regs, 2);
    buf_uleb(&f->imms, 1);
    em_store_abs(f, EIR_T_V4I32, 9, off);
    off += 16;

    em_mov_imm_i(f, EIR_T_I64, 3, -987654321012ll);
    buf_u8(&f->ops, EIR_OP_INSERTELT);
    buf_u8(&f->ops, (uint8_t)(EIR_T_V2I64 | (EIR_T_I64 << 4)));
    buf_u8(&f->ops, 0);
    buf_slot(&f->regs, 9);
    buf_slot(&f->regs, 5);
    buf_slot(&f->regs, 3);
    buf_uleb(&f->imms, 1);
    em_store_abs(f, EIR_T_V2I64, 9, off);
    off += 16;

    // BASE_ZERO and BASE_POISON on integer vectors (v4i32 & v2i64 lane 0).
    buf_u8(&f->ops, EIR_OP_INSERTELT);
    buf_u8(&f->ops, (uint8_t)(EIR_T_V4I32 | (EIR_T_I32 << 4)));
    buf_u8(&f->ops, EIR_INS_BASE_ZERO);
    buf_slot(&f->regs, 9);
    buf_slot(&f->regs, 2);
    buf_uleb(&f->imms, 0);
    em_store_abs(f, EIR_T_V4I32, 9, off);
    off += 16;

    buf_u8(&f->ops, EIR_OP_INSERTELT);
    buf_u8(&f->ops, (uint8_t)(EIR_T_V2I64 | (EIR_T_I64 << 4)));
    buf_u8(&f->ops, EIR_INS_BASE_POISON);
    buf_slot(&f->regs, 9);
    buf_slot(&f->regs, 3);
    buf_uleb(&f->imms, 0);
    em_store_abs(f, EIR_T_V2I64, 9, off);
    off += 16;

    // INSERTELT with EIR_INS_ELT_IMM: reg-base + imm-elt, and BASE_IMM + imm-elt fold.
    buf_u8(&f->ops, EIR_OP_INSERTELT);
    buf_u8(&f->ops, (uint8_t)(EIR_T_V4F32 | (EIR_T_F32 << 4)));
    buf_u8(&f->ops, EIR_INS_ELT_IMM);
    buf_slot(&f->regs, 9);
    buf_slot(&f->regs, 0);
    buf_uleb(&f->imms, 1);
    buf_uleb(&f->imms, cf32);
    em_store_abs(f, EIR_T_V4F32, 9, off);
    off += 16;

    buf_u8(&f->ops, EIR_OP_INSERTELT);
    buf_u8(&f->ops, (uint8_t)(EIR_T_V4I32 | (EIR_T_I32 << 4)));
    buf_u8(&f->ops, EIR_INS_BASE_IMM | EIR_INS_ELT_IMM);
    buf_slot(&f->regs, 9);
    buf_uleb(&f->imms, cia);
    buf_uleb(&f->imms, 2);
    buf_sleb(&f->imms, -7777);
    em_store_abs(f, EIR_T_V4I32, 9, off);
    off += 16;

    // INSERTELT on v2f32 (lane 0 & lane 1) + dst == elt aliasing on v4f32 & v2f64!
    buf_u8(&f->ops, EIR_OP_INSERTELT);
    buf_u8(&f->ops, (uint8_t)(EIR_T_V2F32 | (EIR_T_F32 << 4)));
    buf_u8(&f->ops, 0);
    buf_slot(&f->regs, 9);
    buf_slot(&f->regs, 6);
    buf_slot(&f->regs, 7);
    buf_uleb(&f->imms, 1);
    em_store_abs(f, EIR_T_V4F32, 9, off); // 16-byte store verifies upper 64 bits == 0
    off += 16;

    em_mov(f, EIR_T_F32, 11, 7);
    buf_u8(&f->ops, EIR_OP_INSERTELT);
    buf_u8(&f->ops, (uint8_t)(EIR_T_V4F32 | (EIR_T_F32 << 4)));
    buf_u8(&f->ops, 0);
    buf_slot(&f->regs, 11); // dst == elt (slot 11)!
    buf_slot(&f->regs, 0);
    buf_slot(&f->regs, 11);
    buf_uleb(&f->imms, 2);
    em_store_abs(f, EIR_T_V4F32, 11, off);
    off += 16;

    em_mov(f, EIR_T_F64, 11, 8);
    buf_u8(&f->ops, EIR_OP_INSERTELT);
    buf_u8(&f->ops, (uint8_t)(EIR_T_V2F64 | (EIR_T_F64 << 4)));
    buf_u8(&f->ops, 0);
    buf_slot(&f->regs, 11); // dst == elt (slot 11)!
    buf_slot(&f->regs, 2);
    buf_slot(&f->regs, 11);
    buf_uleb(&f->imms, 1);
    em_store_abs(f, EIR_T_V2F64, 11, off);
    off += 16;

    // 3. SHUFFLE: constant-source SRC0_IMM, SRC1_IMM, both-imm, UNDEF, v2f64,
    // arbitrary cross-lane v4f32, and widening v2f32 -> v4f32.
    // SRC0_IMM + reg src1: pick {s0[3], s1[1], UNDEF, s0[0]}.
    buf_u8(&f->ops, EIR_OP_SHUFFLE);
    buf_u8(&f->ops, (uint8_t)(EIR_T_V4F32 | (EIR_T_V4F32 << 4)));
    buf_u8(&f->ops, EIR_SHUF_HAS_SRC1 | EIR_SHUF_SRC0_IMM);
    buf_slot(&f->regs, 9);
    buf_slot(&f->regs, 1);
    buf_uleb(&f->imms, ca);
    buf_uleb(&f->imms, 4);
    buf_uleb(&f->imms, 3);
    buf_uleb(&f->imms, 5);
    buf_uleb(&f->imms, EIR_SHUF_UNDEF);
    buf_uleb(&f->imms, 0);
    em_store_abs(f, EIR_T_V4F32, 9, off);
    off += 16;

    // reg src0 + SRC1_IMM on v2f64: {s1[1], s0[0]}.
    buf_u8(&f->ops, EIR_OP_SHUFFLE);
    buf_u8(&f->ops, (uint8_t)(EIR_T_V2F64 | (EIR_T_V2F64 << 4)));
    buf_u8(&f->ops, EIR_SHUF_HAS_SRC1 | EIR_SHUF_SRC1_IMM);
    buf_slot(&f->regs, 10);
    buf_slot(&f->regs, 2);
    buf_uleb(&f->imms, cdb);
    buf_uleb(&f->imms, 2);
    buf_uleb(&f->imms, 3);
    buf_uleb(&f->imms, 0);
    em_store_abs(f, EIR_T_V2F64, 10, off);
    off += 16;

    // Both-imm shuffle (compile-time folded!).
    buf_u8(&f->ops, EIR_OP_SHUFFLE);
    buf_u8(&f->ops, (uint8_t)(EIR_T_V4F32 | (EIR_T_V4F32 << 4)));
    buf_u8(&f->ops, EIR_SHUF_HAS_SRC1 | EIR_SHUF_SRC0_IMM | EIR_SHUF_SRC1_IMM);
    buf_slot(&f->regs, 11);
    buf_uleb(&f->imms, ca);
    buf_uleb(&f->imms, cb);
    buf_uleb(&f->imms, 4);
    buf_uleb(&f->imms, 7);
    buf_uleb(&f->imms, 2);
    buf_uleb(&f->imms, 4);
    buf_uleb(&f->imms, 1);
    em_store_abs(f, EIR_T_V4F32, 11, off);
    off += 16;

    // Widening shuffle: v2f32 + v2f32 -> v4f32 {0, 3, 1, 2}.
    buf_u8(&f->ops, EIR_OP_SHUFFLE);
    buf_u8(&f->ops, (uint8_t)(EIR_T_V4F32 | (EIR_T_V2F32 << 4)));
    buf_u8(&f->ops, EIR_SHUF_HAS_SRC1 | EIR_SHUF_SRC1_IMM);
    buf_slot(&f->regs, 9);
    buf_slot(&f->regs, 6);
    buf_uleb(&f->imms, c2a);
    buf_uleb(&f->imms, 4);
    buf_uleb(&f->imms, 0);
    buf_uleb(&f->imms, 3);
    buf_uleb(&f->imms, 1);
    buf_uleb(&f->imms, 2);
    em_store_abs(f, EIR_T_V4F32, 9, off);
    off += 16;

    em_ret_void(f);

    Buf pay = mb_finish(&mb);
    uint8_t mem[768] = { 0 };
    run_parity(&pay, off, mem, NULL, NULL);

    // Verify register-direct lowering emitted ZERO stack frame AND ZERO prologue
    // register-zeroing (Func 0 starts directly at its first body op: movups xmm0, [rip+...]).
    char err[256] = { 0 };
    EirModule m;
    EirJitModule jm;
    if (eir_module_parse(pay.data, pay.len, &m, err, sizeof(err)) == 0
        && eir_jit_compile_module(&m, &jm, err, sizeof(err)) == 0) {
        size_t f0_start = 0;
        for (size_t p = 0; p + 5 < jm.code_text_size; p++) {
            if (jm.code[p] == 0xE8) {
                int32_t rel = 0;
                memcpy(&rel, jm.code + p + 1, 4);
                f0_start = (size_t)((int64_t)(p + 5) + rel);
                break;
            }
        }
        CHECK(f0_start > 0 && f0_start + 3 <= jm.code_text_size, "failed to locate Func 0 start");
        int has_sub_rsp = (jm.code[f0_start] == 0x48 && (jm.code[f0_start + 1] == 0x83 || jm.code[f0_start + 1] == 0x81)
                           && jm.code[f0_start + 2] == 0xEC);
        CHECK(!has_sub_rsp, "register-direct SIMD/lane leaf unexpectedly allocated a stack frame!");
        // First body instruction is `movups xmm0, [rip + disp32]` -> `0F 10 05` (no xor/pxor zeroing!).
        int starts_with_body
            = (jm.code[f0_start] == 0x0F && jm.code[f0_start + 1] == 0x10 && jm.code[f0_start + 2] == 0x05);
        CHECK(starts_with_body, "frameless leaf prologue emitted unexpected prefix/zeroing bytes: %02x %02x %02x",
              jm.code[f0_start], jm.code[f0_start + 1], jm.code[f0_start + 2]);
        eir_jit_module_free(&jm);
        eir_module_free(&m);
    }

    buf_free(&pay);
    mb_free(&mb);

    // Also verify a framed function (14 INT + 14 VEC slots, no calls) allocates
    // a tight 56-byte frame (2*16 + 2*8 = 48 -> 8 mod 16 = 56) with ZERO prologue
    // register zeroing (immediately followed by `mov eax, 0x42` = B8 42 00 00 00).
    mb_init(&mb);
    uint32_t svf = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* ff = mb_fn(&mb, svf, 1, 14, 14);
    em_mov_imm_i(ff, EIR_T_I32, 0, 0x42);
    em_store_abs(ff, EIR_T_I32, 0, 0);
    em_ret_void(ff);
    Buf fpay = mb_finish(&mb);
    if (eir_module_parse(fpay.data, fpay.len, &m, err, sizeof(err)) == 0
        && eir_jit_compile_module(&m, &jm, err, sizeof(err)) == 0) {
        size_t fs = 0;
        for (size_t p = 0; p + 5 < jm.code_text_size; p++) {
            if (jm.code[p] == 0xE8) {
                int32_t rel = 0;
                memcpy(&rel, jm.code + p + 1, 4);
                fs = (size_t)((int64_t)(p + 5) + rel);
                break;
            }
        }
        CHECK(fs > 0 && fs + 9 <= jm.code_text_size, "failed to locate framed func start");
        int tight_prol
            = (jm.code[fs] == 0x48 && jm.code[fs + 1] == 0x83 && jm.code[fs + 2] == 0xEC && jm.code[fs + 3] == 56u);
        int body_immed = (jm.code[fs + 4] == 0xB8 && jm.code[fs + 5] == 0x42);
        CHECK(tight_prol && body_immed,
              "framed function prologue not tight or emitted register zeroing: %02x %02x %02x %02x %02x", jm.code[fs],
              jm.code[fs + 1], jm.code[fs + 2], jm.code[fs + 3], jm.code[fs + 4]);
        eir_jit_module_free(&jm);
        eir_module_free(&m);
    }
    buf_free(&fpay);
    mb_free(&mb);
    printf("ok\n");
}

// ---- Test 7: Casts (UITOFP/FPTOUI edges), vector ALU/CMP/SELECT, math ----

static void test_ops_casts_and_math(void) {
    printf("  scalar/vector ALU, UITOFP/FPTOUI edges, CMP/SELECT, SWITCH, 15 math callees ... ");
    ModB mb;
    mb_init(&mb);
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* f = mb_fn(&mb, sv, 6, 16, 16);
    unsigned off = 0;

    // Edge UITOFP i64 (MSB set -> f64 and f32) and FPTOUI (neg, NaN, >2^32, >2^63, >2^64).
    em_mov_imm_i(f, EIR_T_I64, 0, (int64_t)UINT64_C(0x8000000000000001));
    em_mov_imm_i(f, EIR_T_I64, 1, (int64_t)UINT64_C(0xFFFFFFFFFFFFFF80));
    em_val1_r(f, EIR_OP_UITOFP, EIR_T_F64, EIR_T_I64, 0, 0);
    em_val1_r(f, EIR_OP_UITOFP, EIR_T_F32, EIR_T_I64, 1, 1);
    em_store_abs(f, EIR_T_F64, 0, off);
    off += 8;
    em_store_abs(f, EIR_T_F32, 1, off);
    off += 4;

    double fptoui_cases[6] = { -5.0, NAN, 12345.9, 5000000000.0, 1.2e19, 1e25 };
    for (int i = 0; i < 6; i++) {
        em_mov_imm_pool(f, EIR_T_F64, 2, mb_f64(&mb, fptoui_cases[i]));
        em_val1_r(f, EIR_OP_FPTOUI, EIR_T_I32, EIR_T_F64, 2, 2);
        em_val1_r(f, EIR_OP_FPTOUI, EIR_T_I64, EIR_T_F64, 3, 2);
        em_store_abs(f, EIR_T_I32, 2, off);
        off += 4;
        em_store_abs(f, EIR_T_I64, 3, off);
        off += 8;
    }

    // SDIV/SREM edge cases: div-by-zero -> 0, INT64_MIN / -1 -> INT64_MIN / 0.
    em_mov_imm_i(f, EIR_T_I64, 4, INT64_MIN);
    em_mov_imm_i(f, EIR_T_I64, 5, -1);
    em_mov_imm_i(f, EIR_T_I64, 6, 0);
    em_val2_rr(f, EIR_OP_SDIV, EIR_T_I64, EIR_T_I64, 7, 4, 5);
    em_val2_rr(f, EIR_OP_SREM, EIR_T_I64, EIR_T_I64, 8, 4, 5);
    em_val2_rr(f, EIR_OP_UDIV, EIR_T_I64, EIR_T_I64, 9, 4, 6);
    em_store_abs(f, EIR_T_I64, 7, off);
    off += 8;
    em_store_abs(f, EIR_T_I64, 8, off);
    off += 8;
    em_store_abs(f, EIR_T_I64, 9, off);
    off += 8;

    // Vector integer ALU + shifts (including shift >= ebits), v2f32 fcmp -> v2i64 -> select.
    int32_t va4[4] = { -16, 32, 100, -100 };
    int32_t vb4[4] = { 2, 35, 1, 64 };
    uint32_t cva = mb_v128(&mb, va4);
    uint32_t cvb = mb_v128(&mb, vb4);
    em_mov_imm_pool(f, EIR_T_V4I32, 3, cva);
    em_mov_imm_pool(f, EIR_T_V4I32, 4, cvb);
    em_val2_rr(f, EIR_OP_MUL, EIR_T_V4I32, EIR_T_V4I32, 5, 3, 4);
    em_val2_rr(f, EIR_OP_ASHR, EIR_T_V4I32, EIR_T_V4I32, 6, 3, 4);
    em_val2_rr(f, EIR_OP_LSHR, EIR_T_V4I32, EIR_T_V4I32, 7, 3, 4);
    em_store_abs(f, EIR_T_V4I32, 5, off);
    off += 16;
    em_store_abs(f, EIR_T_V4I32, 6, off);
    off += 16;
    em_store_abs(f, EIR_T_V4I32, 7, off);
    off += 16;

    float h1[4] = { 1.0f, 5.0f, 0.0f, 0.0f };
    float h2[4] = { 2.0f, 3.0f, 0.0f, 0.0f };
    em_mov_imm_pool(f, EIR_T_V2F32, 8, mb_v128(&mb, h1));
    em_mov_imm_pool(f, EIR_T_V2F32, 9, mb_v128(&mb, h2));
    buf_u8(&f->ops, EIR_OP_FCMP);
    buf_u8(&f->ops, (uint8_t)(EIR_T_V2I64 | (EIR_T_V2F32 << 4)));
    buf_u8(&f->ops, EIR_FCMP_OLT);
    buf_u8(&f->ops, 0);
    buf_slot(&f->regs, 10);
    buf_slot(&f->regs, 8);
    buf_slot(&f->regs, 9);
    em_val3_rrr(f, EIR_OP_SELECT, EIR_T_V2F32, EIR_T_V2F32, 11, 10, 8, 9);
    em_store_abs(f, EIR_T_V2I64, 10, off);
    off += 16;
    em_store_abs(f, EIR_T_V2F32, 11, off);
    off += 8;

    // All 15 math callees on f64 + live hw INT (0..11, both SysV caller-saved and
    // callee-saved) + live hw VEC (0..11, including 128-bit v4f32) preservation!
    for (unsigned s = 0; s < 12; s++)
        em_mov_imm_i(f, EIR_T_I64, s, (int64_t)(2000 + s * 19));
    for (unsigned s = 0; s < 11; s++)
        em_mov_imm_pool(f, EIR_T_F64, s, mb_f64(&mb, 3.25 + (double)s));
    float live_v11[4] = { 11.5f, -12.5f, 13.5f, -14.5f };
    em_mov_imm_pool(f, EIR_T_V4F32, 11, mb_v128(&mb, live_v11));

    em_mov_imm_pool(f, EIR_T_F64, 12, mb_f64(&mb, 1.375)); // frame-backed VEC slot 12!
    em_mov_imm_pool(f, EIR_T_F64, 13, mb_f64(&mb, 0.625));
    for (uint8_t mc = 0; mc < EIR_MATH_COUNT; mc++) {
        unsigned ar = eir_math_callee_arity(mc);
        buf_u8(&f->ops, EIR_OP_CALL_MATH);
        buf_u8(&f->ops, mc);
        buf_u8(&f->ops, EIR_T_F64);
        buf_u8(&f->ops, (uint8_t)ar);
        buf_slot(&f->regs, 14);
        buf_slot(&f->regs, 12);
        if (ar == 2u)
            buf_slot(&f->regs, 13);
        em_store_abs(f, EIR_T_F64, 14, off);
        off += 8;
    }
    // Store all 12 preserved hw INT + 12 preserved hw VEC slots after CALL_MATH.
    unsigned math_live_off = off;
    for (unsigned s = 0; s < 12; s++) {
        em_store_abs(f, EIR_T_I64, s, off);
        off += 8;
    }
    for (unsigned s = 0; s < 11; s++) {
        em_store_abs(f, EIR_T_F64, s, off);
        off += 8;
    }
    em_store_abs(f, EIR_T_V4F32, 11, off);
    off += 16;

    // fmod.f64(x, ±1.0) inlined fast-path: test positive, negative, and -2.0 (-0.0 sign!)
    // targeting BOTH a hw VEC slot (0) AND a frame-backed VEC slot (14 >= 12)!
    double fmod1_xs[3] = { 3.75, -3.75, -2.0 };
    uint32_t c_p1 = mb_f64(&mb, 1.0);
    uint32_t c_m1 = mb_f64(&mb, -1.0);
    unsigned fmod1_off = off;
    for (int xi = 0; xi < 3; xi++) {
        em_mov_imm_pool(f, EIR_T_F64, 12, mb_f64(&mb, fmod1_xs[xi]));
        for (int neg = 0; neg < 2; neg++) {
            uint32_t cm = neg ? c_m1 : c_p1;
            // hw dst (slot 0)
            buf_u8(&f->ops, EIR_OP_CALL_MATH);
            buf_u8(&f->ops, EIR_MATH_FMOD);
            buf_u8(&f->ops, EIR_T_F64);
            buf_u8(&f->ops, (uint8_t)(2u | EIR_VAL_HAS_IMM));
            buf_u8(&f->ops, 0x02u);
            buf_slot(&f->regs, 0);
            buf_slot(&f->regs, 12);
            buf_uleb(&f->imms, cm);
            em_store_abs(f, EIR_T_F64, 0, off);
            off += 8;
            // frame-backed dst (slot 14 >= 12): regression for S0X clobber bug!
            buf_u8(&f->ops, EIR_OP_CALL_MATH);
            buf_u8(&f->ops, EIR_MATH_FMOD);
            buf_u8(&f->ops, EIR_T_F64);
            buf_u8(&f->ops, (uint8_t)(2u | EIR_VAL_HAS_IMM));
            buf_u8(&f->ops, 0x02u);
            buf_slot(&f->regs, 14);
            buf_slot(&f->regs, 12);
            buf_uleb(&f->imms, cm);
            em_store_abs(f, EIR_T_F64, 14, off);
            off += 8;
        }
    }

    // f32 round(0.49999997f): tests float-precision round vs double-widened round.
    em_mov_imm_pool(f, EIR_T_F32, 15, mb_f32(&mb, 0.49999997f));
    buf_u8(&f->ops, EIR_OP_CALL_MATH);
    buf_u8(&f->ops, EIR_MATH_ROUND);
    buf_u8(&f->ops, EIR_T_F32);
    buf_u8(&f->ops, 1u);
    buf_slot(&f->regs, 15);
    buf_slot(&f->regs, 15);
    em_store_abs(f, EIR_T_F32, 15, off);
    off += 4;

    // Dense SWITCH with duplicate key (first-wins -> b2, not b3).
    em_mov_imm_i(f, EIR_T_I32, 10, 2);
    buf_u8(&f->ops, EIR_OP_SWITCH);
    buf_u8(&f->ops, EIR_T_I32);
    buf_slot(&f->regs, 10);
    buf_uleb(&f->imms, 5); // ncases
    buf_uleb(&f->imms, 5); // default -> b5
    int64_t sw_vals[5] = { 0, 1, 2, 2, 3 };
    uint32_t sw_tgts[5] = { 1, 1, 2, 3, 4 };
    for (int k = 0; k < 5; k++) {
        buf_sleb(&f->imms, sw_vals[k]);
        buf_uleb(&f->imms, sw_tgts[k]);
    }
    // b1..b5: store block tag and ret.
    for (uint32_t b = 1; b <= 5; b++) {
        em_mov_imm_i(f, EIR_T_I32, 11, (int64_t)(100 + b));
        em_store_abs(f, EIR_T_I32, 11, off);
        em_ret_void(f);
    }
    off += 4;

    Buf pay = mb_finish(&mb);
    uint8_t mem[1024] = { 0 };
    if (run_parity(&pay, off, mem, NULL, NULL) == 0) {
        int32_t sw_tag = 0;
        memcpy(&sw_tag, mem + off - 4, 4);
        CHECK(sw_tag == 102, "switch duplicate-key first-wins failed: got %d != 102", sw_tag);
        for (unsigned s = 0; s < 12; s++) {
            int64_t gi = 0;
            memcpy(&gi, mem + math_live_off + s * 8u, 8);
            CHECK(gi == (int64_t)(2000 + s * 19), "CALL_MATH live INT[%u] clobbered: %lld", s, (long long)gi);
        }
        float gv11[4] = { 0 };
        memcpy(gv11, mem + math_live_off + 96u + 88u, 16);
        CHECK(gv11[0] == 11.5f && gv11[3] == -14.5f, "CALL_MATH live 128-bit VEC[11] clobbered");
        // Explicit check on frame-backed fmod(3.75, 1.0) == 0.75 and fmod(-3.75, 1.0) == -0.75.
        double fm_pos = 0.0, fm_neg = 0.0;
        memcpy(&fm_pos, mem + fmod1_off + 8u, 8);
        memcpy(&fm_neg, mem + fmod1_off + 40u, 8);
        CHECK(fm_pos == 0.75 && fm_neg == -0.75, "fmod.f64(x, 1.0) frame-backed dst wrong: %.6f %.6f", fm_pos, fm_neg);
    }
    buf_free(&pay);
    mb_free(&mb);

    // Part B: Packed FP ALU, packed int ICMP, vector CALL_MATH, vector casts,
    // BITCAST across int/fp/vec, sparse binary-search SWITCH, small linear SWITCH,
    // and BR_CMP with EIR_BRCMP_IS_FCMP (all 16 predicates on ordered + NaN).
    mb_init(&mb);
    uint32_t sv2 = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* g = mb_fn(&mb, sv2, 1, 16, 16);
    unsigned goff = 0;

    // 1. Packed FP vector ALU: FADD/FSUB/FMUL/FDIV/FNEG/FMIN/FMAX on v4f32 & v2f64.
    float fa[4] = { 1.5f, -4.0f, 9.25f, 0.5f };
    float fb[4] = { 2.0f, 3.0f, -1.25f, 4.0f };
    double da[2] = { 6.5, -3.25 };
    double db[2] = { 2.0, 1.25 };
    em_mov_imm_pool(g, EIR_T_V4F32, 0, mb_v128(&mb, fa));
    em_mov_imm_pool(g, EIR_T_V4F32, 1, mb_v128(&mb, fb));
    em_mov_imm_pool(g, EIR_T_V2F64, 2, mb_v128(&mb, da));
    em_mov_imm_pool(g, EIR_T_V2F64, 3, mb_v128(&mb, db));
    EirOp fp_bin[6] = { EIR_OP_FADD, EIR_OP_FSUB, EIR_OP_FMUL, EIR_OP_FDIV, EIR_OP_FMIN, EIR_OP_FMAX };
    for (int i = 0; i < 6; i++) {
        em_val2_rr(g, fp_bin[i], EIR_T_V4F32, EIR_T_V4F32, 4, 0, 1);
        em_store_abs(g, EIR_T_V4F32, 4, goff);
        goff += 16;
        em_val2_rr(g, fp_bin[i], EIR_T_V2F64, EIR_T_V2F64, 5, 2, 3);
        em_store_abs(g, EIR_T_V2F64, 5, goff);
        goff += 16;
    }
    em_val1_r(g, EIR_OP_FNEG, EIR_T_V4F32, EIR_T_V4F32, 4, 0);
    em_store_abs(g, EIR_T_V4F32, 4, goff);
    goff += 16;
    em_val1_r(g, EIR_OP_FNEG, EIR_T_V2F64, EIR_T_V2F64, 5, 2);
    em_store_abs(g, EIR_T_V2F64, 5, goff);
    goff += 16;

    // 2. Packed integer ICMP on v4i32 and v2i64 (signed + unsigned preds).
    int32_t ia4[4] = { -5, 10, 0, INT32_MIN };
    int32_t ib4[4] = { 5, 10, -1, 1 };
    int64_t ia2[2] = { -100, INT64_C(0x7000000000000000) };
    int64_t ib2[2] = { 100, -1 };
    em_mov_imm_pool(g, EIR_T_V4I32, 6, mb_v128(&mb, ia4));
    em_mov_imm_pool(g, EIR_T_V4I32, 7, mb_v128(&mb, ib4));
    em_mov_imm_pool(g, EIR_T_V2I64, 8, mb_v128(&mb, ia2));
    em_mov_imm_pool(g, EIR_T_V2I64, 9, mb_v128(&mb, ib2));
    uint8_t ipreds[6] = { EIR_ICMP_EQ, EIR_ICMP_NE, EIR_ICMP_SLT, EIR_ICMP_SGT, EIR_ICMP_ULT, EIR_ICMP_UGE };
    for (int i = 0; i < 6; i++) {
        buf_u8(&g->ops, EIR_OP_ICMP);
        buf_u8(&g->ops, (uint8_t)(EIR_T_V4I32 | (EIR_T_V4I32 << 4)));
        buf_u8(&g->ops, ipreds[i]);
        buf_u8(&g->ops, 0);
        buf_slot(&g->regs, 10);
        buf_slot(&g->regs, 6);
        buf_slot(&g->regs, 7);
        em_store_abs(g, EIR_T_V4I32, 10, goff);
        goff += 16;

        buf_u8(&g->ops, EIR_OP_ICMP);
        buf_u8(&g->ops, (uint8_t)(EIR_T_V2I64 | (EIR_T_V2I64 << 4)));
        buf_u8(&g->ops, ipreds[i]);
        buf_u8(&g->ops, 0);
        buf_slot(&g->regs, 11);
        buf_slot(&g->regs, 8);
        buf_slot(&g->regs, 9);
        em_store_abs(g, EIR_T_V2I64, 11, goff);
        goff += 16;
    }

    // 3. Vector CALL_MATH (inlined SQRT/FABS/FLOOR + out-of-line SIN/POW/FMOD).
    float mf4[4] = { 4.0f, 9.25f, 1.5f, 2.25f };
    float mf4b[4] = { 2.0f, 0.5f, 3.0f, 1.5f };
    double md2[2] = { 1.75, 4.5 };
    double md2b[2] = { 1.25, 2.0 };
    em_mov_imm_pool(g, EIR_T_V4F32, 0, mb_v128(&mb, mf4));
    em_mov_imm_pool(g, EIR_T_V4F32, 1, mb_v128(&mb, mf4b));
    em_mov_imm_pool(g, EIR_T_V2F64, 2, mb_v128(&mb, md2));
    em_mov_imm_pool(g, EIR_T_V2F64, 3, mb_v128(&mb, md2b));
    uint8_t vmc[6] = { EIR_MATH_SQRT, EIR_MATH_FABS, EIR_MATH_FLOOR, EIR_MATH_SIN, EIR_MATH_POW, EIR_MATH_FMOD };
    for (int i = 0; i < 6; i++) {
        unsigned ar = eir_math_callee_arity(vmc[i]);
        buf_u8(&g->ops, EIR_OP_CALL_MATH);
        buf_u8(&g->ops, vmc[i]);
        buf_u8(&g->ops, EIR_T_V4F32);
        buf_u8(&g->ops, (uint8_t)ar);
        buf_slot(&g->regs, 4);
        buf_slot(&g->regs, 0);
        if (ar == 2u)
            buf_slot(&g->regs, 1);
        em_store_abs(g, EIR_T_V4F32, 4, goff);
        goff += 16;

        buf_u8(&g->ops, EIR_OP_CALL_MATH);
        buf_u8(&g->ops, vmc[i]);
        buf_u8(&g->ops, EIR_T_V2F64);
        buf_u8(&g->ops, (uint8_t)ar);
        buf_slot(&g->regs, 5);
        buf_slot(&g->regs, 2);
        if (ar == 2u)
            buf_slot(&g->regs, 3);
        em_store_abs(g, EIR_T_V2F64, 5, goff);
        goff += 16;
    }

    // 4. Vector casts: FPEXT, FPTRUNC, SITOFP, UITOFP (incl. i64 MSB set), FPTOSI, FPTOUI.
    float v2f_in[4] = { -3.5f, 7.25f, 0.0f, 0.0f };
    uint64_t uq2[2] = { UINT64_C(0x8000000000000005), UINT64_C(42) };
    double d_ui[2] = { -1.0, 1.1e19 };
    em_mov_imm_pool(g, EIR_T_V2F32, 10, mb_v128(&mb, v2f_in));
    em_val1_r(g, EIR_OP_FPEXT, EIR_T_V2F64, EIR_T_V2F32, 11, 10);
    em_val1_r(g, EIR_OP_FPTRUNC, EIR_T_V2F32, EIR_T_V2F64, 12, 11);
    em_store_abs(g, EIR_T_V2F64, 11, goff);
    goff += 16;
    em_store_abs(g, EIR_T_V2F32, 12, goff);
    goff += 8;

    em_val1_r(g, EIR_OP_SITOFP, EIR_T_V4F32, EIR_T_V4I32, 11, 6);
    em_val1_r(g, EIR_OP_SITOFP, EIR_T_V2F64, EIR_T_V2I64, 12, 8);
    em_store_abs(g, EIR_T_V4F32, 11, goff);
    goff += 16;
    em_store_abs(g, EIR_T_V2F64, 12, goff);
    goff += 16;

    em_mov_imm_pool(g, EIR_T_V2I64, 13, mb_v128(&mb, uq2));
    em_val1_r(g, EIR_OP_UITOFP, EIR_T_V4F32, EIR_T_V4I32, 11, 6);
    em_val1_r(g, EIR_OP_UITOFP, EIR_T_V2F64, EIR_T_V2I64, 12, 13);
    em_store_abs(g, EIR_T_V4F32, 11, goff);
    goff += 16;
    em_store_abs(g, EIR_T_V2F64, 12, goff);
    goff += 16;

    em_val1_r(g, EIR_OP_FPTOSI, EIR_T_V4I32, EIR_T_V4F32, 11, 0);
    em_val1_r(g, EIR_OP_FPTOSI, EIR_T_V2I64, EIR_T_V2F64, 12, 2);
    em_store_abs(g, EIR_T_V4I32, 11, goff);
    goff += 16;
    em_store_abs(g, EIR_T_V2I64, 12, goff);
    goff += 16;

    em_mov_imm_pool(g, EIR_T_V2F64, 14, mb_v128(&mb, d_ui));
    em_val1_r(g, EIR_OP_FPTOUI, EIR_T_V4I32, EIR_T_V4F32, 11, 0);
    em_val1_r(g, EIR_OP_FPTOUI, EIR_T_V2I64, EIR_T_V2F64, 12, 14);
    em_store_abs(g, EIR_T_V4I32, 11, goff);
    goff += 16;
    em_store_abs(g, EIR_T_V2I64, 12, goff);
    goff += 16;

    // 5. BITCAST across int/fp/vec (i32<->f32, i64<->f64, i64<->v2f32, v4i32<->v4f32).
    em_mov_imm_i(g, EIR_T_I32, 0, 0x3FC00000); // 1.5f
    em_val1_r(g, EIR_OP_BITCAST, EIR_T_F32, EIR_T_I32, 15, 0);
    em_val1_r(g, EIR_OP_BITCAST, EIR_T_I32, EIR_T_F32, 1, 15);
    em_store_abs(g, EIR_T_F32, 15, goff);
    goff += 4;
    em_store_abs(g, EIR_T_I32, 1, goff);
    goff += 4;

    em_mov_imm_i(g, EIR_T_I64, 2, INT64_C(0x400921FB54442D18)); // pi
    em_val1_r(g, EIR_OP_BITCAST, EIR_T_F64, EIR_T_I64, 15, 2);
    em_val1_r(g, EIR_OP_BITCAST, EIR_T_I64, EIR_T_F64, 3, 15);
    em_val1_r(g, EIR_OP_BITCAST, EIR_T_V2F32, EIR_T_I64, 14, 2);
    em_val1_r(g, EIR_OP_BITCAST, EIR_T_V4F32, EIR_T_V4I32, 13, 6);
    em_store_abs(g, EIR_T_F64, 15, goff);
    goff += 8;
    em_store_abs(g, EIR_T_I64, 3, goff);
    goff += 8;
    em_store_abs(g, EIR_T_V2F32, 14, goff);
    goff += 8;
    em_store_abs(g, EIR_T_V4F32, 13, goff);
    goff += 16;
    em_ret_void(g);

    Buf pay2 = mb_finish(&mb);
    uint8_t mem2[1024] = { 0 };
    run_parity(&pay2, goff, mem2, NULL, NULL);
    buf_free(&pay2);
    mb_free(&mb);

    // Part C: Sparse SWITCH (binary search, ncases=10 non-dense), small linear SWITCH
    // (ncases=2), and BR_CMP with EIR_BRCMP_IS_FCMP across ALL 16 predicates (ordered + NaN).
    mb_init(&mb);
    uint32_t sv3 = mb_sig(&mb, NULL, 0, NULL, 0);
    EirType tp_i[1] = { EIR_T_I64 }, tr_i[1] = { EIR_T_I32 };
    uint32_t sig_sw = mb_sig(&mb, tp_i, 1, tr_i, 1);
    EirType tp_ff[2] = { EIR_T_F64, EIR_T_F64 };
    uint32_t sig_fc = mb_sig(&mb, tp_ff, 2, tr_i, 1);

    // Func 0: call sparse switch (Func 1), linear switch (Func 2), and all 16 fcmp BR_CMPs (Funcs 3..18).
    FnB* e3 = mb_fn(&mb, sv3, 1, 4, 4);
    unsigned o3 = 0;
    int64_t sparse_queries[4] = { 10, 50000, 9999999, 12345 };
    for (int i = 0; i < 4; i++) {
        em_mov_imm_i(e3, EIR_T_I64, 0, sparse_queries[i]);
        buf_u8(&e3->ops, EIR_OP_CALL_INTERNAL);
        buf_u8(&e3->ops, 0);
        buf_uleb(&e3->imms, 1);
        buf_slot(&e3->regs, 1);
        buf_slot(&e3->regs, 0);
        em_store_abs(e3, EIR_T_I32, 1, o3);
        o3 += 4;
    }
    int64_t lin_queries[3] = { 7, 700, 9 };
    for (int i = 0; i < 3; i++) {
        em_mov_imm_i(e3, EIR_T_I64, 0, lin_queries[i]);
        buf_u8(&e3->ops, EIR_OP_CALL_INTERNAL);
        buf_u8(&e3->ops, 0);
        buf_uleb(&e3->imms, 2);
        buf_slot(&e3->regs, 1);
        buf_slot(&e3->regs, 0);
        em_store_abs(e3, EIR_T_I32, 1, o3);
        o3 += 4;
    }
    // Test all 16 EIR_FCMP_* predicates via BR_CMP on (1.0, 2.0), (2.0, 2.0), (NAN, 1.0).
    double fpairs[3][2] = { { 1.0, 2.0 }, { 2.0, 2.0 }, { NAN, 1.0 } };
    for (int pi = 0; pi < 3; pi++) {
        em_mov_imm_pool(e3, EIR_T_F64, 0, mb_f64(&mb, fpairs[pi][0]));
        em_mov_imm_pool(e3, EIR_T_F64, 1, mb_f64(&mb, fpairs[pi][1]));
        for (unsigned p = 0; p < 16; p++) {
            buf_u8(&e3->ops, EIR_OP_CALL_INTERNAL);
            buf_u8(&e3->ops, 0);
            buf_uleb(&e3->imms, 3u + p);
            buf_slot(&e3->regs, 1);
            buf_slot(&e3->regs, 0);
            buf_slot(&e3->regs, 1);
            em_store_abs(e3, EIR_T_I32, 1, o3);
            o3 += 4;
        }
    }
    em_ret_void(e3);

    // Func 1: sparse 10-case SWITCH (exercises emit_switch_bsearch).
    FnB* fsp = mb_fn(&mb, sig_sw, 12, 2, 0);
    int64_t sp_keys[10] = { 10, 500, 1200, 8000, 50000, 120000, 400000, 1000000, 5000000, 9999999 };
    buf_u8(&fsp->ops, EIR_OP_SWITCH);
    buf_u8(&fsp->ops, EIR_T_I64);
    buf_slot(&fsp->regs, 0);
    buf_uleb(&fsp->imms, 10);
    buf_uleb(&fsp->imms, 11); // default
    for (unsigned k = 0; k < 10; k++) {
        buf_sleb(&fsp->imms, sp_keys[k]);
        buf_uleb(&fsp->imms, k + 1u);
    }
    for (unsigned k = 0; k < 11; k++) {
        em_mov_imm_i(fsp, EIR_T_I32, 1, (int64_t)(k < 10 ? (int)(k + 1) : -1));
        unsigned r1[1] = { 1 };
        em_ret_regs(fsp, r1, 1);
    }

    // Func 2: small linear 2-case SWITCH (ncases < 4).
    FnB* flin = mb_fn(&mb, sig_sw, 4, 2, 0);
    buf_u8(&flin->ops, EIR_OP_SWITCH);
    buf_u8(&flin->ops, EIR_T_I64);
    buf_slot(&flin->regs, 0);
    buf_uleb(&flin->imms, 2);
    buf_uleb(&flin->imms, 3);
    buf_sleb(&flin->imms, 7);
    buf_uleb(&flin->imms, 1);
    buf_sleb(&flin->imms, 700);
    buf_uleb(&flin->imms, 2);
    for (unsigned k = 0; k < 3; k++) {
        em_mov_imm_i(flin, EIR_T_I32, 1, (int64_t)(k < 2 ? (int)(k + 10) : 99));
        unsigned r1[1] = { 1 };
        em_ret_regs(flin, r1, 1);
    }

    // Funcs 3..18: one function per EIR_FCMP_* predicate using BR_CMP + EIR_BRCMP_IS_FCMP.
    for (unsigned p = 0; p < 16; p++) {
        FnB* fc = mb_fn(&mb, sig_fc, 4, 1, 2);
        buf_u8(&fc->ops, EIR_OP_BR_CMP);
        buf_u8(&fc->ops, (uint8_t)(EIR_T_F64 | EIR_BRCMP_IS_FCMP));
        buf_u8(&fc->ops, (uint8_t)(EIR_FCMP_FALSE + p));
        buf_u8(&fc->ops, 0);
        buf_slot(&fc->regs, 0);
        buf_slot(&fc->regs, 1);
        buf_uleb(&fc->imms, 1);
        buf_uleb(&fc->imms, 2);
        // b1 (true): slot0 = 1; br b3
        em_mov_imm_i(fc, EIR_T_I32, 0, 1);
        em_br(fc, 3);
        // b2 (false): slot0 = 0; br b3
        em_mov_imm_i(fc, EIR_T_I32, 0, 0);
        em_br(fc, 3);
        // b3: ret slot0
        unsigned r0[1] = { 0 };
        em_ret_regs(fc, r0, 1);
    }

    Buf pay3 = mb_finish(&mb);
    uint8_t mem3[512] = { 0 };
    if (run_parity(&pay3, o3, mem3, NULL, NULL) == 0) {
        int32_t sp_exp[4] = { 1, 5, 10, -1 };
        for (int i = 0; i < 4; i++) {
            int32_t got = 0;
            memcpy(&got, mem3 + i * 4, 4);
            CHECK(got == sp_exp[i], "sparse switch[%d] = %d != %d", i, got, sp_exp[i]);
        }
        int32_t ln_exp[3] = { 10, 11, 99 };
        for (int i = 0; i < 3; i++) {
            int32_t got = 0;
            memcpy(&got, mem3 + 16 + i * 4, 4);
            CHECK(got == ln_exp[i], "linear switch[%d] = %d != %d", i, got, ln_exp[i]);
        }
    }
    buf_free(&pay3);
    mb_free(&mb);
    printf("ok\n");
}

// ---- Test 8: CALL_RUNTIME (HOST_COMMIT + GSM_DECODE) ---------------------

typedef struct {
    int commits;
    int total_frames;
    int gsm_calls;
} RtTestState;

static int cb_host_commit(void* ud, int32_t frames, int32_t* out_cancelled) {
    RtTestState* st = (RtTestState*)ud;
    st->commits++;
    st->total_frames += frames;
    *out_cancelled = (st->commits >= 2) ? 1 : 0;
    return 0;
}

static int cb_gsm_decode(void* ud, uint8_t* mem, uint64_t mem_size, uint32_t dst_va, uint32_t src_va, int32_t src_bytes,
                         int32_t dst_samples, int32_t* out_decoded) {
    (void)mem_size;
    RtTestState* st = (RtTestState*)ud;
    st->gsm_calls++;
    int32_t n = (src_bytes < dst_samples) ? src_bytes : dst_samples;
    for (int32_t i = 0; i < n; i++) {
        int16_t s = (int16_t)((int32_t)mem[src_va + (uint32_t)i] * 17);
        memcpy(mem + dst_va + (uint32_t)i * 2u, &s, 2);
    }
    *out_decoded = n;
    return 0;
}

static void seed_gsm_input(uint8_t* mem, size_t size) {
    (void)size;
    for (unsigned i = 0; i < 8; i++)
        mem[256 + i] = (uint8_t)(i + 1);
}

static int cb_host_commit_fail(void* ud, int32_t frames, int32_t* out_cancelled) {
    (void)ud;
    (void)frames;
    (void)out_cancelled;
    return -1;
}

static int cb_gsm_decode_fail(void* ud, uint8_t* mem, uint64_t mem_size, uint32_t dst_va, uint32_t src_va,
                              int32_t src_bytes, int32_t dst_samples, int32_t* out_decoded) {
    (void)ud;
    (void)mem;
    (void)mem_size;
    (void)dst_va;
    (void)src_va;
    (void)src_bytes;
    (void)dst_samples;
    (void)out_decoded;
    return -1;
}

static void seed_builtin_gsm_mem(uint8_t* mem, size_t size) {
    (void)size;
    uint32_t s = 0xC0FFEE42u;
    for (uint32_t k = 0; k < 130u; k++) {
        s = s * 1664525u + 1013904223u;
        mem[0x200u + k] = (uint8_t)(s >> 24);
    }
}

static void test_builtin_gsm_decode_x64(void) {
    ModB bm;
    mb_init(&bm);
    uint32_t bsv = mb_sig(&bm, NULL, 0, NULL, 0);
    FnB* bf = mb_fn(&bm, bsv, 1, 6, 0);
    em_mov_imm_i(bf, EIR_T_PTR, 0, 0x400);
    em_mov_imm_i(bf, EIR_T_PTR, 1, 0x200);
    em_mov_imm_i(bf, EIR_T_I32, 2, 130);
    em_mov_imm_i(bf, EIR_T_I32, 3, 640);
    buf_u8(&bf->ops, EIR_OP_CALL_RUNTIME);
    buf_u8(&bf->ops, 0);
    buf_uleb(&bf->imms, EIR_INTRIN_GSM_DECODE);
    buf_slot(&bf->regs, 4);
    buf_slot(&bf->regs, 0);
    buf_slot(&bf->regs, 1);
    buf_slot(&bf->regs, 2);
    buf_slot(&bf->regs, 3);
    em_store_abs(bf, EIR_T_I32, 4, 0x10);
    em_ret_void(bf);
    Buf bpay = mb_finish(&bm);

    uint8_t out_mem[0x400 + 1280] = { 0 };
    RunOpts bo = { 0 };
    bo.seed_mem = seed_builtin_gsm_mem;
    if (run_parity(&bpay, sizeof(out_mem), out_mem, &bo, NULL) == 0) {
        uint32_t dec_cnt = 0;
        memcpy(&dec_cnt, out_mem + 0x10, 4);
        CHECK(dec_cnt == 640u, "built-in gsm_decode x64 ret %u != 640", dec_cnt);
        uint32_t h = 0x811C9DC5u;
        for (uint32_t k = 0; k < 1280u; k++) {
            h ^= (uint32_t)out_mem[0x400u + k];
            h *= 0x01000193u;
        }
        CHECK(h == 0x6a890886u, "built-in gsm_decode x64 PCM hash 0x%08x != 0x6a890886", h);
    }
    buf_free(&bpay);
    mb_free(&bm);
}

static void test_call_runtime(void) {
    printf("  CALL_RUNTIME (HOST_COMMIT + GSM_DECODE + live-mask) ... ");
    ModB mb;
    mb_init(&mb);
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* f = mb_fn(&mb, sv, 1, 14, 2);

    em_mov_imm_i(f, EIR_T_I64, 0, 0x1122334455667788ll);
    em_mov_imm_i(f, EIR_T_I64, 13, 0xCAFEBABEll);
    em_mov_imm_pool(f, EIR_T_F64, 1, mb_f64(&mb, 3.14159));
    em_mov_imm_i(f, EIR_T_I32, 2, 100);

    uint64_t ilive = (1ull << 0) | (1ull << 13);
    uint64_t vlive = (1ull << 1);

    // host_commit(100) -> slot 3
    buf_u8(&f->ops, EIR_OP_CALL_RUNTIME);
    buf_u8(&f->ops, 0);
    buf_uleb(&f->imms, EIR_INTRIN_HOST_COMMIT);
    (void)ilive;
    (void)vlive;
    buf_slot(&f->regs, 3);
    buf_slot(&f->regs, 2);

    // gsm_decode(dst=512, src=256, bytes=8, samples=8) -> slot 4
    em_mov_imm_i(f, EIR_T_PTR, 5, 512);
    em_mov_imm_i(f, EIR_T_PTR, 6, 256);
    em_mov_imm_i(f, EIR_T_I32, 7, 8);
    em_mov_imm_i(f, EIR_T_I32, 8, 8);
    buf_u8(&f->ops, EIR_OP_CALL_RUNTIME);
    buf_u8(&f->ops, 0);
    buf_uleb(&f->imms, EIR_INTRIN_GSM_DECODE);
    buf_slot(&f->regs, 4);
    buf_slot(&f->regs, 5);
    buf_slot(&f->regs, 6);
    buf_slot(&f->regs, 7);
    buf_slot(&f->regs, 8);

    em_store_abs(f, EIR_T_I64, 0, 0);
    em_store_abs(f, EIR_T_I64, 13, 8);
    em_store_abs(f, EIR_T_F64, 1, 16);
    em_store_abs(f, EIR_T_I32, 3, 24);
    em_store_abs(f, EIR_T_I32, 4, 28);
    em_ret_void(f);

    Buf pay = mb_finish(&mb);
    // Run interpreter and JIT with fresh callback state each so commit count
    // starts identically at 0 for both engines!
    char err[256] = { 0 };
    EirModule m;
    EirJitModule jm;
    CHECK(eir_module_parse(pay.data, pay.len, &m, err, sizeof(err)) == 0, "parse: %s", err);
    CHECK(eir_jit_compile_module(&m, &jm, err, sizeof(err)) == 0, "compile: %s", err);

    EirMem mi, mj;
    CHECK(eir_mem_reserve(&mi, 1u << 20, err, sizeof(err)) == 0, "mem i");
    CHECK(eir_jit_mem_reserve(&mj, 1u << 20, err, sizeof(err)) == 0, "mem j");
    seed_gsm_input(mi.base, 1u << 20);
    seed_gsm_input(mj.base, 1u << 20);

    RtTestState si = { 0 }, sj = { 0 };
    EirExecCtx ci = { 0 }, cj = { 0 };
    ci.mem = mi.base;
    ci.mem_size = 1u << 20;
    ci.runtime_ud = &si;
    ci.host_commit_cb = cb_host_commit;
    ci.gsm_decode_cb = cb_gsm_decode;
    cj.mem = mj.base;
    cj.mem_size = 1u << 20;
    cj.runtime_ud = &sj;
    cj.host_commit_cb = cb_host_commit;
    cj.gsm_decode_cb = cb_gsm_decode;

    CHECK(eir_exec(&m, m.entry_func, &ci, err, sizeof(err)) == 0, "interp rt: %s", err);
    CHECK(eir_jit_exec(&jm, &cj, err, sizeof(err)) == 0, "jit rt: %s", err);
    CHECK(memcmp(mi.base, mj.base, 600) == 0, "CALL_RUNTIME memory mismatch");
    CHECK(sj.commits == 1 && sj.total_frames == 100 && sj.gsm_calls == 1, "unexpected callback counts");

    // Error / abort / longjmp unwind paths on the same compiled module:
    //   (a) host_commit callback failure -> returns -1
    //   (b) gsm_decode built-in decoder (gsm_decode_cb == NULL) rejects truncated 8-byte input -> returns -1
    //   (c) gsm_decode callback failure -> returns -1
    //   (d) host_commit without callback + cancel_flag=1 -> returns cancelled=1.
    {
        EirExecCtx cf = { 0 };
        cf.mem = mj.base;
        cf.mem_size = 1u << 20;
        cf.host_commit_cb = cb_host_commit_fail;
        err[0] = 0;
        CHECK(eir_jit_exec(&jm, &cf, err, sizeof(err)) != 0 && err[0] != 0, "host_commit_cb failure did not abort");

        memset(&cf, 0, sizeof(cf));
        cf.mem = mj.base;
        cf.mem_size = 1u << 20;
        cf.runtime_ud = &sj;
        cf.host_commit_cb = cb_host_commit;
        cf.gsm_decode_cb = NULL;
        err[0] = 0;
        CHECK(eir_jit_exec(&jm, &cf, err, sizeof(err)) != 0 && err[0] != 0,
              "truncated built-in gsm_decode did not abort");

        cf.gsm_decode_cb = cb_gsm_decode_fail;
        err[0] = 0;
        CHECK(eir_jit_exec(&jm, &cf, err, sizeof(err)) != 0 && err[0] != 0, "gsm_decode_cb failure did not abort");
    }

    test_builtin_gsm_decode_x64();

    eir_jit_mem_free(&mj);
    eir_mem_free(&mi);
    eir_jit_module_free(&jm);
    eir_module_free(&m);
    buf_free(&pay);
    mb_free(&mb);

    // (e) host_commit with NULL callback + cancel_flag=1 -> returns 1 (no abort),
    // (f) gsm_decode negative lengths & OOB guest spans -> clean longjmp abort (-1),
    // (g) cancel_flag=1 inside CALL_MATH (sin/cos) -> clean longjmp abort (-1).
    {
        // host_commit with no callback checks *cancel_flag.
        ModB cm;
        mb_init(&cm);
        uint32_t csv = mb_sig(&cm, NULL, 0, NULL, 0);
        FnB* cf = mb_fn(&cm, csv, 1, 2, 0);
        em_mov_imm_i(cf, EIR_T_I32, 0, 64);
        buf_u8(&cf->ops, EIR_OP_CALL_RUNTIME);
        buf_u8(&cf->ops, 0);
        buf_uleb(&cf->imms, EIR_INTRIN_HOST_COMMIT);
        buf_slot(&cf->regs, 1);
        buf_slot(&cf->regs, 0);
        em_store_abs(cf, EIR_T_I32, 1, 0);
        em_ret_void(cf);
        Buf cpay = mb_finish(&cm);
        volatile int cancel = 1;
        RunOpts opts = { 0 };
        opts.cancel_flag = &cancel;
        uint8_t cmem[16] = { 0 };
        if (run_parity(&cpay, 4, cmem, &opts, NULL) == 0) {
            int32_t got = 0;
            memcpy(&got, cmem, 4);
            CHECK(got == 1, "host_commit(NULL cb, cancel=1) returned %d != 1", got);
        }
        buf_free(&cpay);
        mb_free(&cm);
    }
    {
        // gsm_decode OOB guest span & negative length checks.
        struct {
            uint32_t dst, src;
            int32_t sb, ds;
        } bad_gsm[4] = {
            { 512, 256, -1, 8 },           // negative src_bytes
            { 512, 256, 8, -4 },           // negative dst_samples
            { (1u << 20) - 4, 256, 8, 8 }, // dst OOB (8*2=16 > 4)
            { 512, (1u << 20) - 2, 8, 8 }, // src OOB (8 > 2)
        };
        for (int bi = 0; bi < 4; bi++) {
            ModB gm;
            mb_init(&gm);
            uint32_t gsv = mb_sig(&gm, NULL, 0, NULL, 0);
            FnB* gf = mb_fn(&gm, gsv, 1, 6, 0);
            em_mov_imm_i(gf, EIR_T_PTR, 0, bad_gsm[bi].dst);
            em_mov_imm_i(gf, EIR_T_PTR, 1, bad_gsm[bi].src);
            em_mov_imm_i(gf, EIR_T_I32, 2, bad_gsm[bi].sb);
            em_mov_imm_i(gf, EIR_T_I32, 3, bad_gsm[bi].ds);
            buf_u8(&gf->ops, EIR_OP_CALL_RUNTIME);
            buf_u8(&gf->ops, 0);
            buf_uleb(&gf->imms, EIR_INTRIN_GSM_DECODE);
            buf_slot(&gf->regs, 4);
            buf_slot(&gf->regs, 0);
            buf_slot(&gf->regs, 1);
            buf_slot(&gf->regs, 2);
            buf_slot(&gf->regs, 3);
            em_ret_void(gf);
            Buf gpay = mb_finish(&gm);
            EirModule gmod;
            EirJitModule gjm;
            EirMem gmem;
            CHECK(eir_module_parse(gpay.data, gpay.len, &gmod, err, sizeof(err)) == 0, "gsm bad parse");
            CHECK(eir_jit_compile_module(&gmod, &gjm, err, sizeof(err)) == 0, "gsm bad compile");
            CHECK(eir_jit_mem_reserve(&gmem, 1u << 20, err, sizeof(err)) == 0, "gsm bad mem");
            RtTestState gs = { 0 };
            EirExecCtx gx = { 0 };
            gx.mem = gmem.base;
            gx.mem_size = 1u << 20;
            gx.runtime_ud = &gs;
            gx.gsm_decode_cb = cb_gsm_decode;
            err[0] = 0;
            CHECK(eir_jit_exec(&gjm, &gx, err, sizeof(err)) != 0 && err[0] != 0,
                  "gsm_decode bad case %d did not abort", bi);
            eir_jit_mem_free(&gmem);
            eir_jit_module_free(&gjm);
            eir_module_free(&gmod);
            buf_free(&gpay);
            mb_free(&gm);
        }
    }

    printf("ok\n");
}

// ---- Test 9: Module FTZ/DAZ flushing & host MXCSR restoration ------------

static uint32_t read_mxcsr(void) {
    uint32_t m = 0;
    __asm__ __volatile__("stmxcsr %0" : "=m"(m));
    return m;
}

static void check_fp_ctrl_cancel_restore(uint8_t callee, uint8_t flags, uint32_t check_mask, const char* label);

static void test_ftz_daz(void) {
    printf("  module FTZ/DAZ flushing & host MXCSR restoration ... ");
    uint32_t mxcsr_before = read_mxcsr();
    // Ensure host starts with FTZ|DAZ cleared for the test.
    uint32_t clean = mxcsr_before & ~0x8040u;
    __asm__ __volatile__("ldmxcsr %0" : : "m"(clean));

    uint32_t out_noftz = 0, out_ftz = 0;
    for (int ftz = 0; ftz < 2; ftz++) {
        ModB mb;
        mb_init(&mb);
        mb.flags = ftz ? EIR_FLAG_FTZ : 0;
        uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
        FnB* f = mb_fn(&mb, sv, 1, 0, 3);
        // Subnormal f32: 1e-40f + 0.0f -> preserved when ftz=0, flushed to 0 when ftz=1.
        em_mov_imm_pool(f, EIR_T_F32, 0, mb_f32(&mb, 1e-40f));
        em_mov_imm_pool(f, EIR_T_F32, 1, mb_f32(&mb, 0.0f));
        em_val2_rr(f, EIR_OP_FADD, EIR_T_F32, EIR_T_F32, 2, 0, 1);
        em_store_abs(f, EIR_T_F32, 2, 0);
        em_ret_void(f);

        Buf pay = mb_finish(&mb);
        uint8_t mem[16] = { 0 };
        run_parity(&pay, 4, mem, NULL, NULL);
        uint32_t bits = 0;
        memcpy(&bits, mem, 4);
        if (ftz)
            out_ftz = bits;
        else
            out_noftz = bits;

        uint32_t mxcsr_after = read_mxcsr();
        CHECK((mxcsr_after & 0x8040u) == 0, "host MXCSR FTZ/DAZ leaked after render (ftz=%d)", ftz);
        buf_free(&pay);
        mb_free(&mb);
    }
    CHECK(out_noftz != 0, "subnormal was unexpectedly flushed with FTZ=0");
    CHECK(out_ftz == 0, "subnormal was NOT flushed with FTZ=1 (bits=0x%08x)", out_ftz);

    // Verify host MXCSR FTZ/DAZ bits are STILL restored after a longjmp abort
    // from inside an EIR_FLAG_FTZ module (cancel_flag=1 inside sin/cos stub)!
    check_fp_ctrl_cancel_restore(EIR_MATH_SIN, EIR_FLAG_FTZ, 0x8040u, "ftz");

    __asm__ __volatile__("ldmxcsr %0" : : "m"(mxcsr_before));
    printf("ok\n");
}

static uint64_t run_rz_f64_add_case(uint8_t flags) {
    ModB mb;
    mb_init(&mb);
    mb.flags = flags;
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* f = mb_fn(&mb, sv, 1, 0, 3);
    em_mov_imm_pool(f, EIR_T_F64, 0, mb_f64(&mb, 1.0));
    em_mov_imm_pool(f, EIR_T_F64, 1, mb_f64(&mb, 1.6653345369377348e-16)); // 1.5 * 2^-53
    em_val2_rr(f, EIR_OP_FADD, EIR_T_F64, EIR_T_F64, 2, 0, 1);
    em_store_abs(f, EIR_T_F64, 2, 0);
    em_ret_void(f);

    Buf pay = mb_finish(&mb);
    uint8_t mem[16] = { 0 };
    run_parity(&pay, 8, mem, NULL, NULL);
    uint64_t bits = 0;
    memcpy(&bits, mem, 8);
    buf_free(&pay);
    mb_free(&mb);
    return bits;
}

static void check_fp_ctrl_cancel_restore(uint8_t callee, uint8_t flags, uint32_t check_mask, const char* label) {
    ModB mb;
    mb_init(&mb);
    mb.flags = flags;
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* f = mb_fn(&mb, sv, 1, 0, 2);
    em_mov_imm_pool(f, EIR_T_F64, 0, mb_f64(&mb, 1.25));
    buf_u8(&f->ops, EIR_OP_CALL_MATH);
    buf_u8(&f->ops, callee);
    buf_u8(&f->ops, EIR_T_F64);
    buf_u8(&f->ops, 1u);
    buf_slot(&f->regs, 1);
    buf_slot(&f->regs, 0);
    em_ret_void(f);

    Buf pay = mb_finish(&mb);
    EirModule m;
    EirJitModule jm;
    EirMem mem;
    char err[256] = { 0 };
    CHECK(eir_module_parse(pay.data, pay.len, &m, err, sizeof(err)) == 0, "%s cancel parse: %s", label, err);
    CHECK(eir_jit_compile_module(&m, &jm, err, sizeof(err)) == 0, "%s cancel compile: %s", label, err);
    CHECK(eir_jit_mem_reserve(&mem, 1u << 20, err, sizeof(err)) == 0, "%s cancel mem", label);

    volatile int cancel = 1;
    EirExecCtx ctx = { 0 };
    ctx.mem = mem.base;
    ctx.mem_size = 1u << 20;
    ctx.cancel_flag = &cancel;
    err[0] = 0;
    CHECK(eir_jit_exec(&jm, &ctx, err, sizeof(err)) != 0 && err[0] != 0,
          "%s cancel_flag=1 inside math callee %u did not unwind via longjmp", label, (unsigned)callee);
    uint32_t mxcsr_after_abort = read_mxcsr();
    CHECK((mxcsr_after_abort & check_mask) == 0, "%s host MXCSR leaked after longjmp abort (mxcsr=0x%08x)", label,
          mxcsr_after_abort);

    eir_jit_mem_free(&mem);
    eir_jit_module_free(&jm);
    eir_module_free(&m);
    buf_free(&pay);
    mb_free(&mb);
}

static void test_rz_rounding(void) {
    printf("  module RZ rounding & host MXCSR restoration ... ");
    uint32_t mxcsr_before = read_mxcsr();
    uint32_t clean = mxcsr_before & ~0xE040u;
    __asm__ __volatile__("ldmxcsr %0" : : "m"(clean));

    uint64_t out_rn = run_rz_f64_add_case(0);
    CHECK((read_mxcsr() & 0xE040u) == 0, "host MXCSR leaked after RN render");
    uint64_t out_rz_only = run_rz_f64_add_case(EIR_FLAG_RZ);
    CHECK((read_mxcsr() & 0xE040u) == 0, "host MXCSR leaked after RZ-only render");
    uint64_t out_rz = run_rz_f64_add_case(EIR_FLAG_FTZ | EIR_FLAG_RZ);
    CHECK((read_mxcsr() & 0xE040u) == 0, "host MXCSR FTZ/RZ leaked after RZ render");
    CHECK(out_rn == 0x3FF0000000000001ull, "RN f64 add expected 1.0+2^-52 (got 0x%016llx)", (unsigned long long)out_rn);
    CHECK(out_rz_only == 0x3FF0000000000000ull, "RZ-only f64 add expected 1.0 (got 0x%016llx)",
          (unsigned long long)out_rz_only);
    CHECK(out_rz == 0x3FF0000000000000ull, "RZ f64 add expected 1.0 (got 0x%016llx)", (unsigned long long)out_rz);
    check_fp_ctrl_cancel_restore(EIR_MATH_SIN, EIR_FLAG_RZ, 0xE040u, "rz");

    __asm__ __volatile__("ldmxcsr %0" : : "m"(mxcsr_before));
    printf("ok\n");
}

// ---- Test 10: Hostile TRAP, UNREACHABLE, ALLOCA OOB, guard bands, base narrowing

static sigjmp_buf g_segv_jmp;
static volatile sig_atomic_t g_segv_hit;

static void segv_handler(int sig) {
    (void)sig;
    g_segv_hit = 1;
    siglongjmp(g_segv_jmp, 1);
}

typedef struct {
    int calls;
    int cancel_after;
} HcUnwindState;

static int hc_unwind_cb(void* ud, int32_t frames, int32_t* out_cancelled) {
    HcUnwindState* st = (HcUnwindState*)ud;
    (void)frames;
    st->calls++;
    *out_cancelled = (st->calls >= st->cancel_after) ? 1 : 0;
    return 0;
}

static void test_hostile_and_security(void) {
    printf("  hostile TRAP/UNREACHABLE/ALLOCA-OOB, guard bands, base narrowing ... ");

    // 1. TRAP & UNREACHABLE -> SIGILL (ud2).
    EirOp term_ops[2] = { EIR_OP_TRAP, EIR_OP_UNREACHABLE };
    for (int i = 0; i < 2; i++) {
        ModB mb;
        mb_init(&mb);
        uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
        FnB* f = mb_fn(&mb, sv, 1, 0, 0);
        buf_u8(&f->ops, (uint8_t)term_ops[i]);
        Buf pay = mb_finish(&mb);
        int st = run_jit_fork_status(&pay);
        CHECK(st >= 0 && WIFSIGNALED(st) && WTERMSIG(st) == SIGILL, "op %s did not trap SIGILL (status=%d)",
              eir_op_name(term_ops[i]), st);
        buf_free(&pay);
        mb_free(&mb);
    }

    // 2. ALLOCA arena exhaustion -> SIGILL (ud2).
    {
        ModB mb;
        mb_init(&mb);
        uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
        FnB* f = mb_fn(&mb, sv, 1, 1, 0);
        em_alloca(f, 0, 8192, 16); // > 4096 arena in run_jit_fork_status
        em_ret_void(f);
        Buf pay = mb_finish(&mb);
        int st = run_jit_fork_status(&pay);
        CHECK(st >= 0 && WIFSIGNALED(st) && WTERMSIG(st) == SIGILL, "alloca exhaustion did not trap SIGILL (%d)", st);
        buf_free(&pay);
        mb_free(&mb);
    }

    // 3. Guard-band reservation fault test (low guard, boundary, high guard, top-edge).
    {
        EirMem mem;
        char err[128] = { 0 };
        CHECK(eir_jit_mem_reserve(&mem, 1u << 20, err, sizeof(err)) == 0, "reserve: %s", err);
        struct sigaction sa, old;
        memset(&sa, 0, sizeof(sa));
        sa.sa_handler = segv_handler;
        sigaction(SIGSEGV, &sa, &old);

        const uint8_t* raw = mem.base - EIR_MEM_GUARD;
        uint8_t* top_last = mem.base + (uint64_t)UINT32_MAX + (uint64_t)INT32_MAX + EIR_MEM_MAX_ACCESS - 1u;
        CHECK(top_last < raw + mem.reserved, "top guard band too small for widest folded access");

        uint8_t* fault_addrs[4] = { mem.base - 4, mem.base + mem.usable, mem.base + EIR_MEM_RESERVE + 4096, top_last };
        for (int i = 0; i < 4; i++) {
            g_segv_hit = 0;
            if (sigsetjmp(g_segv_jmp, 1) == 0) {
                volatile uint8_t* p = fault_addrs[i];
                *p = 0x5A;
            }
            CHECK(g_segv_hit == 1, "guard probe %d did not SIGSEGV", i);
        }
        sigaction(SIGSEGV, &old, NULL);
        eir_jit_mem_free(&mem);
    }

    // 4. Base-register narrowing (WIDE_BASE = 0x3000000C0 -> 0xC0)
    //    on BOTH hw-backed base (slot 0) and frame-backed base (slot 14),
    //    covering LOAD, STORE, STORE_IMM, short MEMSET (<=32), long MEMSET (>32).
    {
        const uint64_t WIDE_BASE = UINT64_C(0x3000000C0);
        const uint32_t WRAPPED = (uint32_t)WIDE_BASE;
        ModB mb;
        mb_init(&mb);
        uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
        FnB* f = mb_fn(&mb, sv, 1, 16, 0);

        em_mov_imm_i(f, EIR_T_I64, 0, (int64_t)WIDE_BASE);  // hw slot
        em_mov_imm_i(f, EIR_T_I64, 14, (int64_t)WIDE_BASE); // frame slot

        // STORE_IMM via hw base at +0.
        buf_u8(&f->ops, EIR_OP_STORE);
        buf_u8(&f->ops, EIR_T_I32);
        buf_u8(&f->ops, EIR_MEM_HAS_BASE | EIR_STORE_VAL_IMM);
        buf_slot(&f->regs, 0);
        buf_sleb(&f->imms, 0);
        buf_sleb(&f->imms, 0x5AFE5A7E);

        // LOAD via frame base at +0 -> slot 15, STORE via frame base at +4.
        em_load_base(f, EIR_T_I32, 15, 14, 0);
        em_store_base(f, EIR_T_I32, 15, 14, 4);

        // Short MEMSET (12 bytes) via hw base at +16.
        buf_u8(&f->ops, EIR_OP_MEMSET);
        buf_u8(&f->ops, EIR_MEM_HAS_BASE);
        buf_slot(&f->regs, 0);
        buf_sleb(&f->imms, 16);
        buf_sleb(&f->imms, 0xAB);
        buf_uleb(&f->imms, 12);

        // Long MEMSET (40 bytes) via frame base at +64.
        buf_u8(&f->ops, EIR_OP_MEMSET);
        buf_u8(&f->ops, EIR_MEM_HAS_BASE);
        buf_slot(&f->regs, 14);
        buf_sleb(&f->imms, 64);
        buf_sleb(&f->imms, 0xCD);
        buf_uleb(&f->imms, 40);

        em_ret_void(f);

        Buf pay = mb_finish(&mb);
        uint8_t mem[512] = { 0 };
        if (run_parity(&pay, 512, mem, NULL, NULL) == 0) {
            uint32_t v0 = 0, v4 = 0;
            memcpy(&v0, mem + WRAPPED, 4);
            memcpy(&v4, mem + WRAPPED + 4, 4);
            CHECK(v0 == 0x5AFE5A7Eu && v4 == 0x5AFE5A7Eu, "base narrowing load/store mismatch");
            CHECK(mem[WRAPPED + 16] == 0xAB && mem[WRAPPED + 27] == 0xAB, "short memset base narrowing failed");
            CHECK(mem[WRAPPED + 64] == 0xCD && mem[WRAPPED + 103] == 0xCD, "long memset base narrowing failed");
        }
        buf_free(&pay);
        mb_free(&mb);
    }

    // 5. Unknown opcode rejected by BOTH validator gate and JIT backend.
    {
        ModB mb;
        mb_init(&mb);
        uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
        FnB* f = mb_fn(&mb, sv, 1, 0, 0);
        em_ret_void(f);
        Buf pay = mb_finish(&mb);
        size_t op_off = pay.len - 1; // last byte is the single RET opcode

        EirModule m;
        char err[256] = { 0 };
        pay.data[op_off] = 0xEE;
        CHECK(eir_module_parse(pay.data, pay.len, &m, err, sizeof(err)) != 0, "gate accepted 0xEE");

        pay.data[op_off] = EIR_OP_RET;
        CHECK(eir_module_parse(pay.data, pay.len, &m, err, sizeof(err)) == 0, "clean parse failed");
        pay.data[op_off] = 0xEE; // mutate aliased ops stream post-gate
        EirJitModule jm;
        err[0] = 0;
        CHECK(eir_jit_compile_module(&m, &jm, err, sizeof(err)) != 0 && err[0] != 0,
              "JIT backend silently accepted unknown opcode 0xEE!");
        eir_module_free(&m);
        buf_free(&pay);
        mb_free(&mb);
    }

    // 6. Hostile HOST_COMMIT frame counts (<0 and >EIR_MAX_HOST_COMMIT_FRAMES)
    //    rejected cleanly by JIT runtime, plus deterministic loop unwind on cancel.
    {
        const int32_t bad_frames[2] = { -1, (int32_t)(EIR_MAX_HOST_COMMIT_FRAMES + 1u) };
        for (int bi = 0; bi < 2; bi++) {
            ModB mb;
            mb_init(&mb);
            uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
            FnB* f = mb_fn(&mb, sv, 1, 2, 0);
            em_mov_imm_i(f, EIR_T_I32, 0, bad_frames[bi]);
            buf_u8(&f->ops, EIR_OP_CALL_RUNTIME);
            buf_u8(&f->ops, 0);
            buf_uleb(&f->imms, EIR_INTRIN_HOST_COMMIT);
            buf_slot(&f->regs, 1);
            buf_slot(&f->regs, 0);
            em_ret_void(f);

            Buf pay = mb_finish(&mb);
            EirModule m;
            EirJitModule jm;
            EirMem mem;
            char err[256] = { 0 };
            CHECK(eir_module_parse(pay.data, pay.len, &m, err, sizeof(err)) == 0, "hc hostile parse: %s", err);
            CHECK(eir_jit_compile_module(&m, &jm, err, sizeof(err)) == 0, "hc hostile compile: %s", err);
            CHECK(eir_jit_mem_reserve(&mem, 65536, err, sizeof(err)) == 0, "hc hostile mem");

            HcUnwindState hst = { 0, 10 };
            EirExecCtx ctx = { 0 };
            ctx.mem = mem.base;
            ctx.mem_size = mem.usable;
            ctx.runtime_ud = &hst;
            ctx.host_commit_cb = hc_unwind_cb;
            err[0] = 0;
            CHECK(eir_jit_exec(&jm, &ctx, err, sizeof(err)) != 0 && err[0] != 0,
                  "JIT accepted hostile host_commit(%d)", bad_frames[bi]);
            CHECK(hst.calls == 0, "hostile host_commit(%d) invoked host callback %d time(s)", bad_frames[bi],
                  hst.calls);
            eir_jit_mem_free(&mem);
            eir_jit_module_free(&jm);
            eir_module_free(&m);
            buf_free(&pay);
            mb_free(&mb);
        }

        // Deterministic loop unwind on HOST_COMMIT cancel (parity with interpreter).
        ModB mb;
        mb_init(&mb);
        uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
        FnB* f = mb_fn(&mb, sv, 3, 5, 0);
        // B0: r0 = 0; br B1
        em_mov_imm_i(f, EIR_T_I32, 0, 0);
        em_br(f, 1);
        // B1: r0 += 1; r1 = host_commit(256); if (r1 != 0) br B2 else br B1
        em_mov_imm_i(f, EIR_T_I32, 2, 1);
        em_val2_rr(f, EIR_OP_ADD, EIR_T_I32, EIR_T_I32, 0, 0, 2);
        em_mov_imm_i(f, EIR_T_I32, 3, 256);
        buf_u8(&f->ops, EIR_OP_CALL_RUNTIME);
        buf_u8(&f->ops, 0);
        buf_uleb(&f->imms, EIR_INTRIN_HOST_COMMIT);
        buf_slot(&f->regs, 1);
        buf_slot(&f->regs, 3);
        em_brcmp_i(f, EIR_T_I32, EIR_ICMP_NE, 1, 0, 2, 1);
        // B2: mem[0] = r0; ret
        em_store_abs(f, EIR_T_I32, 0, 0);
        em_ret_void(f);

        Buf pay = mb_finish(&mb);
        EirModule m;
        EirJitModule jm;
        EirMem mem_i, mem_j;
        char err[256] = { 0 };
        CHECK(eir_module_parse(pay.data, pay.len, &m, err, sizeof(err)) == 0, "hc unwind parse: %s", err);
        CHECK(eir_jit_compile_module(&m, &jm, err, sizeof(err)) == 0, "hc unwind compile: %s", err);
        CHECK(eir_jit_mem_reserve(&mem_i, 65536, err, sizeof(err)) == 0, "hc unwind mem_i");
        CHECK(eir_jit_mem_reserve(&mem_j, 65536, err, sizeof(err)) == 0, "hc unwind mem_j");

        HcUnwindState sti = { 0, 4 }, stj = { 0, 4 };
        EirExecCtx ci = { 0 }, cj = { 0 };
        ci.mem = mem_i.base;
        ci.mem_size = mem_i.usable;
        ci.runtime_ud = &sti;
        ci.host_commit_cb = hc_unwind_cb;
        cj.mem = mem_j.base;
        cj.mem_size = mem_j.usable;
        cj.runtime_ud = &stj;
        cj.host_commit_cb = hc_unwind_cb;
        CHECK(eir_exec(&m, m.entry_func, &ci, err, sizeof(err)) == 0, "hc unwind interp failed: %s", err);
        CHECK(eir_jit_exec(&jm, &cj, err, sizeof(err)) == 0, "hc unwind jit failed: %s", err);
        uint32_t it_i = 0, it_j = 0;
        memcpy(&it_i, mem_i.base, 4);
        memcpy(&it_j, mem_j.base, 4);
        CHECK(it_i == 4u && it_j == 4u && sti.calls == 4 && stj.calls == 4,
              "host_commit unwind mismatch: iters=(%u,%u) calls=(%d,%d)", it_i, it_j, sti.calls, stj.calls);

        eir_jit_mem_free(&mem_i);
        eir_jit_mem_free(&mem_j);
        eir_jit_module_free(&jm);
        eir_module_free(&m);
        buf_free(&pay);
        mb_free(&mb);
    }

    printf("ok\n");
}

static int sleep_commit_cb(void* ud, int32_t frames, int32_t* out_cancel) {
    int* calls = (int*)ud;
    if (calls) {
        (*calls)++;
    }
    (void)frames;
    // Brief sleep lets helper threads finish spinning and park on cv_work.
    usleep(2000);
    if (out_cancel) {
        *out_cancel = 0;
    }
    return 0;
}

static void em_pfor_call(FnB* f, uint64_t live_i, uint64_t live_v, int64_t tbl, int64_t count, int64_t ctx_va) {
    (void)live_i;
    (void)live_v;
    buf_u8(&f->ops, EIR_OP_CALL_RUNTIME);
    buf_u8(&f->ops, EIR_CALL_HAS_IMM);
    buf_u8(&f->ops, 0x07u);
    buf_uleb(&f->imms, EIR_INTRIN_HOST_PARALLEL_FOR);
    buf_sleb(&f->imms, tbl);
    buf_sleb(&f->imms, count);
    buf_sleb(&f->imms, ctx_va);
}

static void emit_parallel_multiwave_worker(FnB* fw, uint32_t d_scale) {
    // Worker: alloca(64,16) + memset + store/load + sin((idx*17+3)*0.25) -> [ctx + idx*8].
    em_alloca(fw, 2, 64, 16);
    buf_u8(&fw->ops, EIR_OP_MEMSET);
    buf_u8(&fw->ops, EIR_MEM_HAS_BASE);
    buf_slot(&fw->regs, 2);
    buf_sleb(&fw->imms, 0);
    buf_sleb(&fw->imms, 0x5A);
    buf_uleb(&fw->imms, 64);

    em_mov_imm_i(fw, EIR_T_I32, 4, 17);
    em_val2_rr(fw, EIR_OP_MUL, EIR_T_I32, EIR_T_I32, 3, 0, 4);
    em_mov_imm_i(fw, EIR_T_I32, 5, 3);
    em_val2_rr(fw, EIR_OP_ADD, EIR_T_I32, EIR_T_I32, 3, 3, 5);
    buf_u8(&fw->ops, EIR_OP_STORE);
    buf_u8(&fw->ops, EIR_T_I32);
    buf_u8(&fw->ops, EIR_MEM_HAS_BASE);
    buf_slot(&fw->regs, 3);
    buf_slot(&fw->regs, 2);
    buf_sleb(&fw->imms, 8);

    buf_u8(&fw->ops, EIR_OP_LOAD);
    buf_u8(&fw->ops, EIR_T_I32);
    buf_u8(&fw->ops, EIR_MEM_HAS_BASE);
    buf_slot(&fw->regs, 6);
    buf_slot(&fw->regs, 2);
    buf_sleb(&fw->imms, 8);

    em_val1_r(fw, EIR_OP_SITOFP, EIR_T_F64, EIR_T_I32, 0, 6);
    em_mov_imm_pool(fw, EIR_T_F64, 1, d_scale);
    em_val2_rr(fw, EIR_OP_FMUL, EIR_T_F64, EIR_T_F64, 0, 0, 1);
    buf_u8(&fw->ops, EIR_OP_CALL_MATH);
    buf_u8(&fw->ops, EIR_MATH_SIN);
    buf_u8(&fw->ops, EIR_T_F64);
    buf_u8(&fw->ops, 1);
    buf_slot(&fw->regs, 2);
    buf_slot(&fw->regs, 0);

    em_mov_imm_i(fw, EIR_T_I32, 7, 3);
    em_val2_rr(fw, EIR_OP_SHL, EIR_T_I32, EIR_T_I32, 3, 0, 7);
    em_val2_rr(fw, EIR_OP_ADD, EIR_T_I32, EIR_T_I32, 3, 3, 1);
    buf_u8(&fw->ops, EIR_OP_STORE);
    buf_u8(&fw->ops, EIR_T_F64);
    buf_u8(&fw->ops, EIR_MEM_HAS_BASE);
    buf_slot(&fw->regs, 2);
    buf_slot(&fw->regs, 3);
    buf_sleb(&fw->imms, 0);
    em_ret_void(fw);
}

static Buf build_parallel_multiwave_payload(void) {
    ModB mb;
    mb_init(&mb);
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    EirType wp[2] = { EIR_T_I32, EIR_T_I32 };
    uint32_t sw = mb_sig(&mb, wp, 2, NULL, 0);
    uint32_t d_scale = mb_f64(&mb, 0.25);

    FnB* f0 = mb_fn(&mb, sv, 1, 13, 12);
    FnB* fw = mb_fn(&mb, sw, 1, 8, 4);
    uint32_t ent[1] = { 1 };
    uint32_t tbl = mb_icall(&mb, sw, ent, 1);
    emit_parallel_multiwave_worker(fw, d_scale);

    // Entry: seed 12 INT + 12 VEC slots; run 6 waves (64, 2, 3, 17, 1, 0) with a
    // host_commit sleep after wave 0 to exercise cv_work wakeup and partial-worker waves.
    for (unsigned s = 0; s < 12; s++) {
        em_mov_imm_i(f0, EIR_T_I64, s, (int64_t)(0x10000 + s * 31));
        em_mov_imm_pool(f0, EIR_T_F64, s, mb_f64(&mb, 10.5 + (double)s));
    }
    const int32_t counts[6] = { 64, 2, 3, 17, 1, 0 };
    const int32_t ctxs[6] = { 0x100, 0x320, 0x340, 0x360, 0x400, 0x480 };
    for (int k = 0; k < 6; k++) {
        em_pfor_call(f0, 0xFFFu, 0xFFFu, (int64_t)tbl, counts[k], ctxs[k]);
        if (k == 0) {
            buf_u8(&f0->ops, EIR_OP_CALL_RUNTIME);
            buf_u8(&f0->ops, EIR_CALL_HAS_IMM);
            buf_u8(&f0->ops, 0x01u);
            buf_uleb(&f0->imms, EIR_INTRIN_HOST_COMMIT);
            buf_slot(&f0->regs, 12);
            buf_sleb(&f0->imms, 100);
        }
    }
    for (unsigned s = 0; s < 12; s++) {
        em_store_abs(f0, EIR_T_I64, s, 0x500 + s * 8u);
        em_store_abs(f0, EIR_T_F64, s, 0x560 + s * 8u);
    }
    em_ret_void(f0);

    Buf pay = mb_finish(&mb);
    mb_free(&mb);
    return pay;
}

static void check_parallel_multiwave_threads(const Buf* pay, const char* thread_env) {
    if (thread_env) {
        setenv("EMBER_PARALLEL_THREADS", thread_env, 1);
    } else {
        unsetenv("EMBER_PARALLEL_THREADS");
    }
    int commit_calls = 0;
    RunOpts opts = { 0 };
    opts.runtime_ud = &commit_calls;
    opts.host_commit_cb = sleep_commit_cb;
    uint8_t mem[0x600] = { 0 };
    run_parity(pay, 0x5C0, mem, &opts, NULL);
    CHECK(commit_calls >= 1, "expected sleep_commit_cb between waves");
    for (unsigned s = 0; s < 12; s++) {
        int64_t gi = 0;
        double gv = 0.0;
        memcpy(&gi, mem + 0x500 + s * 8u, 8);
        memcpy(&gv, mem + 0x560 + s * 8u, 8);
        CHECK(gi == (int64_t)(0x10000 + s * 31), "parallel_for live INT[%u] clobbered (threads=%s)", s,
              thread_env ? thread_env : "default");
        CHECK(gv == 10.5 + (double)s, "parallel_for live VEC[%u] clobbered (threads=%s)", s,
              thread_env ? thread_env : "default");
    }
    double zero_out = 1.0;
    memcpy(&zero_out, mem + 0x480, 8);
    CHECK(zero_out == 0.0, "parallel_for count=0 unexpectedly wrote memory");
    unsetenv("EMBER_PARALLEL_THREADS");
}

static void test_parallel_for_ftz_x64(void) {
    ModB mb;
    mb_init(&mb);
    mb.flags = EIR_FLAG_FTZ;
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    EirType wp[2] = { EIR_T_I32, EIR_T_I32 };
    uint32_t sw = mb_sig(&mb, wp, 2, NULL, 0);
    uint32_t f_sub = mb_f32(&mb, 1e-40f);
    uint32_t f_zero = mb_f32(&mb, 0.0f);

    FnB* f0 = mb_fn(&mb, sv, 1, 0, 0);
    FnB* fw = mb_fn(&mb, sw, 1, 4, 3);
    uint32_t ent[1] = { 1 };
    uint32_t tbl = mb_icall(&mb, sw, ent, 1);

    em_mov_imm_pool(fw, EIR_T_F32, 0, f_sub);
    em_mov_imm_pool(fw, EIR_T_F32, 1, f_zero);
    em_val2_rr(fw, EIR_OP_FADD, EIR_T_F32, EIR_T_F32, 2, 0, 1);
    em_mov_imm_i(fw, EIR_T_I32, 2, 2);
    em_val2_rr(fw, EIR_OP_SHL, EIR_T_I32, EIR_T_I32, 3, 0, 2);
    em_val2_rr(fw, EIR_OP_ADD, EIR_T_I32, EIR_T_I32, 3, 3, 1);
    buf_u8(&fw->ops, EIR_OP_STORE);
    buf_u8(&fw->ops, EIR_T_F32);
    buf_u8(&fw->ops, EIR_MEM_HAS_BASE);
    buf_slot(&fw->regs, 2);
    buf_slot(&fw->regs, 3);
    buf_sleb(&fw->imms, 0);
    em_ret_void(fw);

    em_pfor_call(f0, 0, 0, (int64_t)tbl, 16, 0x100);
    em_ret_void(f0);

    Buf pay = mb_finish(&mb);
    uint8_t mem[0x200] = { 0 };
    run_parity(&pay, 0x140, mem, NULL, NULL);
    for (int i = 0; i < 16; i++) {
        float v = 1.0f;
        memcpy(&v, mem + 0x100 + i * 4, 4);
        CHECK(v == 0.0f, "parallel worker %d did not flush subnormal under EIR_FLAG_FTZ", i);
    }
    volatile float sub = 1e-40f, z = 0.0f;
    CHECK((sub + z) != 0.0f, "host MXCSR leaked FTZ after parallel_for");
    buf_free(&pay);
    mb_free(&mb);
}

static void check_parallel_for_hostile_x64(int mode) {
    static const char* const k_want[5] = {
        "out of bounds", "out of bounds", "nested", "host_commit", "cancelled",
    };
    ModB mb;
    mb_init(&mb);
    mb.flags = EIR_FLAG_FTZ;
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    EirType wp[2] = { EIR_T_I32, EIR_T_I32 };
    uint32_t sw = mb_sig(&mb, wp, 2, NULL, 0);
    uint32_t d_one = mb_f64(&mb, 1.0);
    FnB* f0 = mb_fn(&mb, sv, 1, 0, 0);
    FnB* fw = mb_fn(&mb, sw, 1, 3, 2);
    uint32_t ent[1] = { 1 };
    uint32_t tbl = mb_icall(&mb, sw, ent, 1);

    int64_t cnt = (mode == 0) ? -1 : (mode == 1) ? (int64_t)(EIR_MAX_PARALLEL_FOR_COUNT + 1u) : 8;
    em_pfor_call(f0, 0, 0, (int64_t)tbl, cnt, 0);
    em_ret_void(f0);

    if (mode == 2) {
        em_pfor_call(fw, 0, 0, (int64_t)tbl, 1, 0);
    } else if (mode == 3) {
        buf_u8(&fw->ops, EIR_OP_CALL_RUNTIME);
        buf_u8(&fw->ops, EIR_CALL_HAS_IMM);
        buf_u8(&fw->ops, 0x01u);
        buf_uleb(&fw->imms, EIR_INTRIN_HOST_COMMIT);
        buf_slot(&fw->regs, 2);
        buf_sleb(&fw->imms, 100);
    } else if (mode == 4) {
        em_mov_imm_pool(fw, EIR_T_F64, 0, d_one);
        buf_u8(&fw->ops, EIR_OP_CALL_MATH);
        buf_u8(&fw->ops, EIR_MATH_SIN);
        buf_u8(&fw->ops, EIR_T_F64);
        buf_u8(&fw->ops, 1);
        buf_slot(&fw->regs, 1);
        buf_slot(&fw->regs, 0);
    }
    em_ret_void(fw);

    Buf pay = mb_finish(&mb);
    EirModule m;
    EirJitModule jm;
    EirMem mem;
    char err[256] = { 0 };
    CHECK(eir_module_parse(pay.data, pay.len, &m, err, sizeof(err)) == 0, "par hostile parse: %s", err);
    CHECK(eir_jit_compile_module(&m, &jm, err, sizeof(err)) == 0, "par hostile compile: %s", err);
    CHECK(eir_jit_mem_reserve(&mem, 65536, err, sizeof(err)) == 0, "par hostile mem");
    volatile int cancel = (mode == 4) ? 1 : 0;
    EirExecCtx ctx = { 0 };
    ctx.mem = mem.base;
    ctx.mem_size = mem.usable;
    ctx.alloca_sp = 65536;
    ctx.alloca_limit = 32768;
    ctx.cancel_flag = (mode == 4) ? &cancel : NULL;
    err[0] = 0;
    CHECK(eir_jit_exec(&jm, &ctx, err, sizeof(err)) != 0 && strstr(err, k_want[mode]) != NULL,
          "JIT hostile parallel_for mode=%d want '%s', got '%s'", mode, k_want[mode], err);
    volatile float sub = 1e-40f, z = 0.0f;
    CHECK((sub + z) != 0.0f, "host MXCSR leaked FTZ after parallel_for abort mode=%d", mode);
    eir_jit_mem_free(&mem);
    eir_jit_module_free(&jm);
    eir_module_free(&m);
    buf_free(&pay);
    mb_free(&mb);
}

static void test_host_parallel_for_x64(void) {
    printf("  HOST_PARALLEL_FOR (multi-wave, threads 1/2/4, alloca, FTZ, hostile/cancel) ... ");
    Buf pay = build_parallel_multiwave_payload();
    check_parallel_multiwave_threads(&pay, NULL);
    check_parallel_multiwave_threads(&pay, "1");
    check_parallel_multiwave_threads(&pay, "2");
    buf_free(&pay);

    test_parallel_for_ftz_x64();
    for (int mode = 0; mode < 5; mode++) {
        check_parallel_for_hostile_x64(mode);
    }
    printf("ok\n");
}

static void check_jit_exec_clean_trap(const char* label, const Buf* pay, uint32_t alloca_sp, uint32_t alloca_lim,
                                      const char* want_sub) {
    char err[256] = { 0 };
    EirModule m;
    EirJitModule jm;
    EirMem mem;
    CHECK(eir_module_parse(pay->data, pay->len, &m, err, sizeof(err)) == 0, "%s parse: %s", label, err);
    CHECK(eir_jit_compile_module(&m, &jm, err, sizeof(err)) == 0, "%s compile: %s", label, err);
    CHECK(eir_jit_mem_reserve(&mem, 65536, err, sizeof(err)) == 0, "%s mem: %s", label, err);

    EirExecCtx ctx = { 0 };
    ctx.mem = mem.base;
    ctx.mem_size = mem.usable;
    ctx.alloca_sp = alloca_sp;
    ctx.alloca_limit = alloca_lim;
    err[0] = 0;
    int rc = eir_jit_exec(&jm, &ctx, err, sizeof(err));
    CHECK(rc == -1 && strstr(err, want_sub) != NULL, "%s: expected clean abort containing '%s', got rc=%d err='%s'",
          label, want_sub, rc, err);
    volatile float sub = 1e-40f, z = 0.0f;
    CHECK((sub + z) != 0.0f, "%s: host MXCSR leaked FTZ after clean trap unwind", label);

    eir_jit_mem_free(&mem);
    eir_jit_module_free(&jm);
    eir_module_free(&m);
}

static void test_x64_base_disp_wrap_and_memset0(void) {
    ModB mb;
    mb_init(&mb);
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* f = mb_fn(&mb, sv, 1, 18, 0);
    em_mov_imm_i(f, EIR_T_I64, 0, (int64_t)UINT64_C(0xFFFFFF00));
    em_mov_imm_i(f, EIR_T_I32, 1, 0x11223344);
    em_store_base(f, EIR_T_I32, 1, 0, 0x120);
    em_mov_imm_i(f, EIR_T_I64, 14, 0x10);
    em_mov_imm_i(f, EIR_T_I32, 15, 0x55667788);
    em_store_base(f, EIR_T_I32, 15, 14, -16);
    em_mov_imm_i(f, EIR_T_I64, 2, (int64_t)UINT64_C(0x5FFFFFFFC));
    em_load_base(f, EIR_T_I32, 3, 0, 0x120);
    em_store_base(f, EIR_T_I32, 3, 2, 8);
    em_mov_imm_i(f, EIR_T_I64, 16, (int64_t)UINT64_C(0x80000000));
    em_load_base(f, EIR_T_I32, 17, 14, -16);
    em_store_base(f, EIR_T_I32, 17, 16, -2147483632);
    em_mov_imm_i(f, EIR_T_I64, 4, (int64_t)UINT64_C(0xFFFF0000));
    buf_u8(&f->ops, EIR_OP_MEMSET);
    buf_u8(&f->ops, EIR_MEM_HAS_BASE);
    buf_slot(&f->regs, 4);
    buf_sleb(&f->imms, 0);
    buf_sleb(&f->imms, 0xAA);
    buf_uleb(&f->imms, 0);
    em_ret_void(f);

    Buf pay = mb_finish(&mb);
    uint8_t mem[256] = { 0 };
    if (run_parity(&pay, 64, mem, NULL, NULL) == 0) {
        uint32_t v0 = 0, v4 = 0, v10 = 0, v20 = 0;
        memcpy(&v0, mem + 0x00, 4);
        memcpy(&v4, mem + 0x04, 4);
        memcpy(&v10, mem + 0x10, 4);
        memcpy(&v20, mem + 0x20, 4);
        CHECK(v0 == 0x55667788u && v4 == 0x11223344u && v10 == 0x55667788u && v20 == 0x11223344u,
              "base+disp wrap values wrong: 0x%x 0x%x 0x%x 0x%x", v0, v4, v10, v20);
    }
    buf_free(&pay);
    mb_free(&mb);
}

static void test_x64_large_frame_probe(void) {
    ModB mb;
    mb_init(&mb);
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* f = mb_fn(&mb, sv, 1, 600, 400);
    em_mov_imm_i(f, EIR_T_I64, 599, 0x13572468);
    em_mov_imm_i(f, EIR_T_I64, 500, 0x00001000);
    em_val2_rr(f, EIR_OP_ADD, EIR_T_I64, EIR_T_I64, 598, 599, 500);
    em_store_abs(f, EIR_T_I64, 598, 0);
    em_ret_void(f);

    Buf pay = mb_finish(&mb);
    uint8_t mem[64] = { 0 };
    if (run_parity(&pay, 16, mem, NULL, NULL) == 0) {
        uint64_t got = 0;
        memcpy(&got, mem, 8);
        CHECK(got == UINT64_C(0x13573468), "large-frame probe result wrong: 0x%llx", (unsigned long long)got);
    }
    buf_free(&pay);
    mb_free(&mb);
}

static Buf build_clean_trap_case(int kind) {
    ModB mb;
    mb_init(&mb);
    mb.flags = EIR_FLAG_FTZ;
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    EirType ip[1] = { EIR_T_I32 };
    uint32_t s1 = mb_sig(&mb, ip, 1, NULL, 0);
    uint32_t ent[1] = { 1 };
    uint32_t ti = (kind >= 3) ? mb_icall(&mb, s1, ent, 1) : 0;

    FnB* f = mb_fn(&mb, sv, 1, 2, 0);
    if (kind == 0) {
        buf_u8(&f->ops, EIR_OP_TRAP);
    } else if (kind == 1) {
        buf_u8(&f->ops, EIR_OP_UNREACHABLE);
    } else if (kind == 2) {
        em_alloca(f, 0, 8192, 16);
        em_ret_void(f);
    } else if (kind == 3) {
        em_mov_imm_i(f, EIR_T_I64, 0, 5);
        em_mov_imm_i(f, EIR_T_I32, 1, 7);
        buf_u8(&f->ops, EIR_OP_CALL_INDIRECT);
        buf_u8(&f->ops, 0);
        buf_uleb(&f->imms, ti);
        buf_uleb(&f->imms, s1);
        buf_slot(&f->regs, 0);
        buf_slot(&f->regs, 1);
        em_ret_void(f);
        em_ret_void(mb_fn(&mb, s1, 1, 1, 0));
    } else {
        em_mov_imm_i(f, EIR_T_I64, 0, -1);
        em_mov_imm_i(f, EIR_T_I32, 1, 7);
        buf_u8(&f->ops, EIR_OP_TAIL_CALL_INDIRECT);
        buf_u8(&f->ops, 0);
        buf_uleb(&f->imms, ti);
        buf_uleb(&f->imms, s1);
        buf_slot(&f->regs, 0);
        buf_slot(&f->regs, 1);
        em_ret_void(mb_fn(&mb, s1, 1, 1, 0));
    }
    Buf pay = mb_finish(&mb);
    mb_free(&mb);
    return pay;
}

static void test_x64_clean_traps_and_null_mem(void) {
    static const struct {
        const char* label;
        const char* sub;
    } k_cases[5] = {
        { "clean_trap", "trap" },
        { "clean_unreachable", "unreachable" },
        { "clean_alloca_oob", "alloca" },
        { "clean_icall_oob", "indirect call" },
        { "clean_tail_icall_oob", "indirect call" },
    };
    for (int i = 0; i < 5; i++) {
        Buf pay = build_clean_trap_case(i);
        check_jit_exec_clean_trap(k_cases[i].label, &pay, 65536, 65536 - 4096, k_cases[i].sub);
        buf_free(&pay);
    }

    ModB mb;
    mb_init(&mb);
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    em_ret_void(mb_fn(&mb, sv, 1, 0, 0));
    Buf pay = mb_finish(&mb);
    EirModule m;
    EirJitModule jm;
    char err[256] = { 0 };
    CHECK(eir_module_parse(pay.data, pay.len, &m, err, sizeof(err)) == 0, "null-mem parse: %s", err);
    CHECK(eir_jit_compile_module(&m, &jm, err, sizeof(err)) == 0, "null-mem compile: %s", err);
    EirExecCtx ctx = { 0 };
    ctx.mem = NULL;
    ctx.mem_size = 4096;
    int rc = eir_jit_exec(&jm, &ctx, err, sizeof(err));
    CHECK(rc == -1 && strstr(err, "NULL") != NULL, "expected NULL mem rejection, got rc=%d err='%s'", rc, err);
    eir_jit_module_free(&jm);
    eir_module_free(&m);
    buf_free(&pay);
    mb_free(&mb);
}

static void test_addr_wrap_memset0_probes_and_clean_traps(void) {
    printf("  base+disp wrap parity, MEMSET len=0, >4KiB stack probes, clean trap unwind ... ");
    test_x64_base_disp_wrap_and_memset0();
    test_x64_large_frame_probe();
    test_x64_clean_traps_and_null_mem();
    printf("ok\n");
}

static void em_vec_shift_imm(FnB* f, EirOp op, EirType ty, unsigned dst, unsigned lhs, uint32_t pool_idx) {
    buf_u8(&f->ops, (uint8_t)op);
    buf_u8(&f->ops, (uint8_t)(ty | (ty << 4)));
    buf_u8(&f->ops, (uint8_t)(2u | EIR_VAL_HAS_IMM));
    buf_u8(&f->ops, 0x02u); // rhs is immediate
    buf_slot(&f->regs, dst);
    buf_slot(&f->regs, lhs);
    buf_uleb(&f->imms, pool_idx);
}

static void em_v4i32_icmp_rr(FnB* f, uint8_t pred, unsigned dst, unsigned lhs, unsigned rhs) {
    buf_u8(&f->ops, EIR_OP_ICMP);
    buf_u8(&f->ops, (uint8_t)(EIR_T_V4I32 | (EIR_T_V4I32 << 4)));
    buf_u8(&f->ops, pred);
    buf_u8(&f->ops, 0);
    buf_slot(&f->regs, dst);
    buf_slot(&f->regs, lhs);
    buf_slot(&f->regs, rhs);
}

static void emit_splat_shift_ops(FnB* f, EirType ty, unsigned dst, unsigned lhs, uint32_t idx, uint32_t* off) {
    static const EirOp sops[3] = { EIR_OP_SHL, EIR_OP_LSHR, EIR_OP_ASHR };
    for (int oi = 0; oi < 3; oi++) {
        em_vec_shift_imm(f, sops[oi], ty, dst, lhs, idx);
        em_store_abs(f, ty, dst, *off);
        *off += 16;
    }
}

static void em_fp_select_imm(FnB* f, EirType ty, unsigned dst, unsigned cond_slot, int t_imm, uint32_t t_val,
                             int f_imm, uint32_t f_val) {
    uint8_t imask = (uint8_t)((t_imm ? 0x02u : 0u) | (f_imm ? 0x04u : 0u));
    buf_u8(&f->ops, EIR_OP_SELECT);
    buf_u8(&f->ops, (uint8_t)(ty | (ty << 4)));
    buf_u8(&f->ops, (uint8_t)(3u | (imask ? EIR_VAL_HAS_IMM : 0u)));
    if (imask) {
        buf_u8(&f->ops, imask);
    }
    buf_slot(&f->regs, dst);
    buf_slot(&f->regs, cond_slot);
    if (t_imm) {
        buf_uleb(&f->imms, t_val);
    } else {
        buf_slot(&f->regs, t_val);
    }
    if (f_imm) {
        buf_uleb(&f->imms, f_val);
    } else {
        buf_slot(&f->regs, f_val);
    }
}

static void emit_fp_select_imm_cases(ModB* mb, FnB* f, uint32_t* off) {
    uint32_t d_pos0 = mb_f64(mb, 0.0);
    uint32_t d_neg0 = mb_f64(mb, -0.0);
    uint32_t d_val = mb_f64(mb, 13.25);
    uint32_t f_pos0 = mb_f32(mb, 0.0f);
    uint32_t f_neg0 = mb_f32(mb, -0.0f);
    uint32_t f_val = mb_f32(mb, -7.5f);

    for (int cv = 0; cv < 4; cv++) {
        em_mov_imm_i(f, EIR_T_I32, 0, cv);
        // src[2] == +0.0 fast path (andps-only), src[1] == +0.0 fast path (andnps-only),
        // non-zero FP immediates, and -0.0 immediate (must not trigger +0.0 fast path).
        em_fp_select_imm(f, EIR_T_F64, 12, 0, 0, 6, 1, d_pos0);
        em_fp_select_imm(f, EIR_T_F64, 13, 0, 1, d_pos0, 0, 7);
        em_fp_select_imm(f, EIR_T_F64, 14, 0, 1, d_neg0, 1, d_val);
        em_fp_select_imm(f, EIR_T_F32, 15, 0, 0, 8, 1, f_pos0);
        em_store_abs(f, EIR_T_F64, 12, *off);
        *off += 8;
        em_store_abs(f, EIR_T_F64, 13, *off);
        *off += 8;
        em_store_abs(f, EIR_T_F64, 14, *off);
        *off += 8;
        em_store_abs(f, EIR_T_F32, 15, *off);
        *off += 4;
        em_fp_select_imm(f, EIR_T_F32, 12, 0, 1, f_pos0, 0, 9);
        em_fp_select_imm(f, EIR_T_F32, 13, 0, 1, f_val, 1, f_neg0);
        em_store_abs(f, EIR_T_F32, 12, *off);
        *off += 4;
        em_store_abs(f, EIR_T_F32, 13, *off);
        *off += 4;
    }
}

static void emit_splat_shifts_v4i32(ModB* mb, FnB* f, unsigned dst, unsigned lhs, uint32_t* off) {
    static const uint32_t k32[4] = { 0u, 3u, 31u, 32u };
    for (int ki = 0; ki < 4; ki++) {
        uint32_t sp[4] = { k32[ki], k32[ki], k32[ki], k32[ki] };
        emit_splat_shift_ops(f, EIR_T_V4I32, dst, lhs, mb_v128(mb, sp), off);
    }
    uint32_t nonsplat[4] = { 1u, 3u, 31u, 32u };
    emit_splat_shift_ops(f, EIR_T_V4I32, dst, lhs, mb_v128(mb, nonsplat), off);
}

static void emit_splat_shifts_v2i64(ModB* mb, FnB* f, unsigned dst, unsigned lhs, uint32_t* off) {
    static const uint64_t k64[4] = { 0u, 5u, 63u, 64u };
    for (int ki = 0; ki < 4; ki++) {
        uint64_t sp[2] = { k64[ki], k64[ki] };
        emit_splat_shift_ops(f, EIR_T_V2I64, dst, lhs, mb_v128(mb, sp), off);
    }
    uint64_t nonsplat[2] = { 5u, 64u };
    emit_splat_shift_ops(f, EIR_T_V2I64, dst, lhs, mb_v128(mb, nonsplat), off);
}

static void test_vec_splat_shifts_icmp_and_fp_select(void) {
    printf("  v4i32 ICMP (all 10 preds), splatted vector shifts, branchless scalar FP select ... ");
    ModB mb;
    mb_init(&mb);
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* f = mb_fn(&mb, sv, 1, 4, 16);
    uint32_t off = 0;

    // 1. v4i32 ICMP across all 10 predicates with signed/unsigned boundary lanes.
    uint32_t a4[4] = { 0x00000000u, 0x7fffffffu, 0x80000000u, 0xffffffffu };
    uint32_t b4[4] = { 0x00000000u, 0x80000000u, 0x7fffffffu, 0x00000000u };
    em_mov_imm_pool(f, EIR_T_V4I32, 0, mb_v128(&mb, a4));
    em_mov_imm_pool(f, EIR_T_V4I32, 1, mb_v128(&mb, b4));
    for (uint8_t pred = EIR_ICMP_EQ; pred <= EIR_ICMP_SLE; pred++) {
        em_v4i32_icmp_rr(f, pred, 2, 0, 1);
        em_store_abs(f, EIR_T_V4I32, 2, off);
        off += 16;
    }

    // 2. Splatted-constant immediate shifts on v4i32 and v2i64 + non-splatted fallback.
    emit_splat_shifts_v4i32(&mb, f, 3, 0, &off);
    uint64_t a2[2] = { UINT64_C(0x8000000000000001), UINT64_C(0x7fffffffffffffff) };
    em_mov_imm_pool(f, EIR_T_V2I64, 4, mb_v128(&mb, a2));
    emit_splat_shifts_v2i64(&mb, f, 5, 4, &off);

    // 3. Branchless scalar FP SELECT (register + immediate +0.0/-0.0/NaN across cond 0..3).
    double d_neg0 = -0.0;
    double d_nan = 0.0 / 0.0;
    float f_neg0 = -0.0f;
    float f_val = 42.5f;
    em_mov_imm_pool(f, EIR_T_F64, 6, mb_f64(&mb, d_neg0));
    em_mov_imm_pool(f, EIR_T_F64, 7, mb_f64(&mb, d_nan));
    em_mov_imm_pool(f, EIR_T_F32, 8, mb_f32(&mb, f_neg0));
    em_mov_imm_pool(f, EIR_T_F32, 9, mb_f32(&mb, f_val));
    for (int cv = 0; cv < 4; cv++) {
        em_mov_imm_i(f, EIR_T_I32, 0, cv);
        em_val3_rrr(f, EIR_OP_SELECT, EIR_T_F64, EIR_T_F64, 10, 0, 6, 7);
        em_val3_rrr(f, EIR_OP_SELECT, EIR_T_F32, EIR_T_F32, 11, 0, 8, 9);
        em_store_abs(f, EIR_T_F64, 10, off);
        off += 8;
        em_store_abs(f, EIR_T_F32, 11, off);
        off += 4;
    }
    emit_fp_select_imm_cases(&mb, f, &off);

    em_ret_void(f);
    Buf pay = mb_finish(&mb);
    uint8_t mem[2048];
    CHECK(off <= sizeof(mem), "test_vec_splat_shifts_icmp_and_fp_select buffer overflow");
    run_parity(&pay, off, mem, NULL, NULL);
    buf_free(&pay);
    mb_free(&mb);
    printf("ok\n");
}

static void em_call_math2_rr(FnB* f, uint8_t callee, EirType rty, uint64_t ilive, uint64_t vlive, unsigned dst,
                             unsigned s0, unsigned s1) {
    (void)ilive;
    (void)vlive;
    buf_u8(&f->ops, EIR_OP_CALL_MATH);
    buf_u8(&f->ops, callee);
    buf_u8(&f->ops, (uint8_t)rty);
    buf_u8(&f->ops, 2u);
    buf_slot(&f->regs, dst);
    buf_slot(&f->regs, s0);
    buf_slot(&f->regs, s1);
}

static void test_phase1_vex_math_and_scalar_paths(void) {
    printf("  Phase 1 VEX 3-byte/aliasing, imul imm32/64, scalar FPEXT/TRUNC, CALL_MATH v0 swap ... ");
    ModB mb;
    mb_init(&mb);
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* f = mb_fn(&mb, sv, 1, 14, 15);
    int64_t off = 0;

    // 1. Direct scalar CALL_MATH with arg[1] in xmm0 (slot 0): reg, spilled, imm, and v0==v0.
    em_mov_imm_pool(f, EIR_T_F64, 0, mb_f64(&mb, 3.0));
    em_mov_imm_pool(f, EIR_T_F64, 1, mb_f64(&mb, 2.0));
    em_mov_imm_pool(f, EIR_T_F64, 13, mb_f64(&mb, 5.0));
    em_call_math2_rr(f, EIR_MATH_POW, EIR_T_F64, 0, (1ull << 0) | (1ull << 13), 2, 1, 0); // pow(2, 3) = 8
    em_store_abs(f, EIR_T_F64, 2, off);
    off += 8;
    em_call_math2_rr(f, EIR_MATH_FMOD, EIR_T_F64, 0, (1ull << 0), 3, 13, 0); // fmod(5, 3) = 2
    em_store_abs(f, EIR_T_F64, 3, off);
    off += 8;
    em_call_math2_rr(f, EIR_MATH_POW, EIR_T_F64, 0, (1ull << 0), 4, 0, 0); // pow(3, 3) = 27
    em_store_abs(f, EIR_T_F64, 4, off);
    off += 8;
    // pow(imm 4.0, v0=3.0) = 64
    buf_u8(&f->ops, EIR_OP_CALL_MATH);
    buf_u8(&f->ops, EIR_MATH_POW);
    buf_u8(&f->ops, EIR_T_F64);
    buf_u8(&f->ops, 2u | EIR_VAL_HAS_IMM);
    buf_u8(&f->ops, 1u);
    buf_slot(&f->regs, 5);
    buf_slot(&f->regs, 0);
    buf_uleb(&f->imms, mb_f64(&mb, 4.0));
    em_store_abs(f, EIR_T_F64, 5, off);
    off += 8;

    // 2. x64_imul_rri imm32 (0x69) and 64-bit imm > INT32_MAX fallback.
    em_mov_imm_i(f, EIR_T_I32, 0, 17);
    em_val2_ri(f, EIR_OP_MUL, EIR_T_I32, 1, 0, 100000);
    em_store_abs(f, EIR_T_I32, 1, off);
    off += 4;
    em_mov_imm_i(f, EIR_T_I64, 2, 7);
    em_val2_ri(f, EIR_OP_MUL, EIR_T_I64, 3, 2, (int64_t)UINT64_C(0x100000003));
    em_store_abs(f, EIR_T_I64, 3, off);
    off += 8;

    // 3. Scalar FPEXT (f32->f64) and FPTRUNC (f64->f32) with dst!=src and dst==src.
    em_mov_imm_pool(f, EIR_T_F32, 6, mb_f32(&mb, 1.375f));
    em_val1_r(f, EIR_OP_FPEXT, EIR_T_F64, EIR_T_F32, 7, 6);
    em_val1_r(f, EIR_OP_FPTRUNC, EIR_T_F32, EIR_T_F64, 7, 7);
    em_store_abs(f, EIR_T_F32, 7, off);
    off += 4;

    // 4. VEX 3-byte 0xC4 (slots 8..11), dst==rhs non-commutative FSUB/FDIV w/ spilled lhs, zero-vec pxor.
    float z4[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float a4[4] = { 10.0f, 20.0f, 30.0f, 40.0f };
    float b4[4] = { 2.0f, 4.0f, 5.0f, 8.0f };
    em_mov_imm_pool(f, EIR_T_V4F32, 8, mb_v128(&mb, z4));
    em_mov_imm_pool(f, EIR_T_V4F32, 9, mb_v128(&mb, a4));
    em_mov_imm_pool(f, EIR_T_V4F32, 10, mb_v128(&mb, b4));
    em_mov_imm_pool(f, EIR_T_V4F32, 14, mb_v128(&mb, a4));              // spilled slot 14
    em_val2_rr(f, EIR_OP_FSUB, EIR_T_V4F32, EIR_T_V4F32, 11, 9, 10);  // v11 = v9 - v10
    em_val2_rr(f, EIR_OP_FDIV, EIR_T_V4F32, EIR_T_V4F32, 10, 14, 10); // dst==rhs, spilled lhs
    em_store_abs(f, EIR_T_V4F32, 8, off);
    off += 16;
    em_store_abs(f, EIR_T_V4F32, 11, off);
    off += 16;
    em_store_abs(f, EIR_T_V4F32, 10, off);
    off += 16;

    em_ret_void(f);
    Buf pay = mb_finish(&mb);
    uint8_t mem[512];
    run_parity(&pay, off, mem, NULL, NULL);
    buf_free(&pay);
    mb_free(&mb);
    printf("ok\n");
}

static void test_phase2a_liveness_unit(void) {
    printf("  Phase 2A liveness unit tests (dead/live, loop, diamond, PCOPY, indexed, >64) ... ");
    ModB mb;
    mb_init(&mb);
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    EirType r1[] = { EIR_T_I32 };
    uint32_t sr1 = mb_sig(&mb, NULL, 0, r1, 1);

    // Func 0: 0-call function
    FnB* f0 = mb_fn(&mb, sv, 1, 2, 0);
    em_mov_imm_i(f0, EIR_T_I32, 0, 1);
    em_ret_void(f0);

    // Func 1: callee returning i32
    FnB* f1 = mb_fn(&mb, sr1, 1, 1, 0);
    em_mov_imm_i(f1, EIR_T_I32, 0, 7);
    buf_u8(&f1->ops, EIR_OP_RET);
    buf_u8(&f1->ops, 0);
    buf_slot(&f1->regs, 0);

    // Func 2: diamond + loop + PCOPY + indexed LOAD idx_slot + >64 slots + call dst clobber.
    // bb0: define i0 (dead before call), i1 (live via indexed load idx_slot after call),
    //      i2 (live via bb1->bb3 diamond), i3 (clobbered by call dst -> NOT live across call),
    //      i70 (>64 slot), v0 (dead), v1 (live across call in loop).
    FnB* f2 = mb_fn(&mb, sv, 4, 72, 4);
    em_mov_imm_i(f2, EIR_T_I32, 0, 10);
    em_mov_imm_i(f2, EIR_T_I32, 1, 2);
    em_mov_imm_i(f2, EIR_T_I32, 2, 3);
    em_mov_imm_i(f2, EIR_T_I32, 3, 4);
    em_mov_imm_i(f2, EIR_T_I32, 70, 70);
    em_mov_imm_pool(f2, EIR_T_F64, 0, mb_f64(&mb, 1.0));
    em_mov_imm_pool(f2, EIR_T_F64, 1, mb_f64(&mb, 2.0));
    em_store_abs(f2, EIR_T_I32, 0, 0); // i0 dead after here
    em_store_abs(f2, EIR_T_F64, 0, 8); // v0 dead after here
    // Call 0: dst = i3 (clobbers i3!), live across: i1 (idx_slot), i2 (bb1), v1 (bb2 loop)
    buf_u8(&f2->ops, EIR_OP_CALL_INTERNAL);
    buf_u8(&f2->ops, 0);
    buf_uleb(&f2->imms, 1);
    buf_slot(&f2->regs, 3);
    // Indexed LOAD using i1 as idx_slot, i3 as base
    buf_u8(&f2->ops, EIR_OP_LOAD);
    buf_u8(&f2->ops, EIR_T_I32);
    buf_u8(&f2->ops, EIR_MEM_HAS_BASE | EIR_MEM_HAS_INDEX | (2u << EIR_MEM_SCALE_SHIFT));
    buf_slot(&f2->regs, 4);
    buf_slot(&f2->regs, 3);
    buf_slot(&f2->regs, 1);
    buf_sleb(&f2->imms, 0);
    em_brcmp_i(f2, EIR_T_I32, EIR_ICMP_EQ, 4, 0, 1, 2);
    // bb1: uses i2 via PCOPY into i4, branches to bb3
    buf_u8(&f2->ops, EIR_OP_PCOPY);
    buf_uleb(&f2->imms, 1);
    buf_u8(&f2->ops, (uint8_t)EIR_T_I32);
    buf_slot(&f2->regs, 4);
    buf_slot(&f2->regs, 2);
    em_store_abs(f2, EIR_T_I32, 4, 16);
    em_br(f2, 3);
    // bb2: loop with Call 1 preserving v1 across backedge bb2->bb2
    buf_u8(&f2->ops, EIR_OP_CALL_INTERNAL);
    buf_u8(&f2->ops, 0);
    buf_uleb(&f2->imms, 1);
    buf_slot(&f2->regs, 5);
    em_store_abs(f2, EIR_T_F64, 1, 24);
    em_brcmp_i(f2, EIR_T_I32, EIR_ICMP_NE, 5, 0, 2, 3);
    // bb3: uses i70 (>64), ret
    em_store_abs(f2, EIR_T_I32, 70, 32);
    em_ret_void(f2);

    Buf pay = mb_finish(&mb);
    EirModule m;
    char err[256] = { 0 };
    CHECK(eir_module_parse(pay.data, pay.len, &m, err, sizeof(err)) == 0, "liveness parse: %s", err);
    EirJitFuncLiveness lv = { 0 };
    CHECK(eir_jit_compute_call_liveness(&m, 0, NULL, 0, 0, &lv) == 0 && lv.count == 0,
          "0-call func liveness mismatch");
    CHECK(eir_jit_compute_call_liveness(&m, 2, NULL, 0, 0, &lv) == 0 && lv.count == 2, "func 2 liveness count=%zu",
          lv.count);
    if (lv.count == 2) {
        uint64_t want_i0 = (UINT64_C(1) << 1) | (UINT64_C(1) << 2);
        uint64_t want_v0 = (UINT64_C(1) << 1);
        CHECK(lv.calls[0].int_mask == want_i0, "call0 int_mask=0x%llx want 0x%llx",
              (unsigned long long)lv.calls[0].int_mask, (unsigned long long)want_i0);
        CHECK(lv.calls[0].vec_mask == want_v0, "call0 vec_mask=0x%llx want 0x%llx",
              (unsigned long long)lv.calls[0].vec_mask, (unsigned long long)want_v0);
        CHECK(lv.calls[1].int_mask == 0u, "call1 int_mask=0x%llx want 0", (unsigned long long)lv.calls[1].int_mask);
        CHECK(lv.calls[1].vec_mask == want_v0, "call1 vec_mask=0x%llx want 0x%llx",
              (unsigned long long)lv.calls[1].vec_mask, (unsigned long long)want_v0);
    }
    eir_jit_func_liveness_free(&lv);
    eir_module_free(&m);
    buf_free(&pay);
    mb_free(&mb);
    printf("ok\n");
}

static void test_phase2a_x64_ops_indexed_and_flags(void) {
    printf("  Phase 2A native FP math (10 ops), indexed LOAD/STORE, NNAN & IN_RANGE ... ");
    ModB mb;
    mb_init(&mb);
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* f = mb_fn(&mb, sv, 1, 20, 20);
    unsigned off = 0;

    // 1. All 8 unary FP math ops on scalar f32 & f64 (including halfway, nextafter(0.5,0), odd int in [2^23,2^24))
    static const EirOp kUnary[8] = {
        EIR_OP_SQRT,   EIR_OP_FABS, EIR_OP_FLOOR,     EIR_OP_CEIL,
        EIR_OP_FTRUNC, EIR_OP_RINT, EIR_OP_NEARBYINT, EIR_OP_ROUND,
    };
    const float f32_vals[]
        = { 0.0f,       -0.0f,       0.5f, -0.5f, 1.5f, -2.5f, nextafterf(0.5f, 0.0f), nextafterf(-0.5f, 0.0f),
            8388609.0f, -8388609.0f, 9.0f };
    for (unsigned vi = 0; vi < sizeof(f32_vals) / sizeof(f32_vals[0]); vi++) {
        em_mov_imm_pool(f, EIR_T_F32, 0, mb_f32(&mb, f32_vals[vi]));
        for (unsigned oi = 0; oi < 8; oi++) {
            if (kUnary[oi] == EIR_OP_SQRT && f32_vals[vi] < 0.0f)
                continue;
            buf_u8(&f->ops, (uint8_t)kUnary[oi]);
            buf_u8(&f->ops, (uint8_t)(EIR_T_F32 | (EIR_T_F32 << 4)));
            buf_u8(&f->ops, 1u);
            buf_slot(&f->regs, 1);
            buf_slot(&f->regs, 0);
            em_store_abs(f, EIR_T_F32, 1, off);
            off += 4;
        }
    }
    const double f64_vals[] = { -0.0, 0.5, -1.5, nextafter(0.5, 0.0), 4503599627370497.0, -4503599627370497.0, 16.0 };
    for (unsigned vi = 0; vi < sizeof(f64_vals) / sizeof(f64_vals[0]); vi++) {
        em_mov_imm_pool(f, EIR_T_F64, 0, mb_f64(&mb, f64_vals[vi]));
        for (unsigned oi = 0; oi < 8; oi++) {
            if (kUnary[oi] == EIR_OP_SQRT && f64_vals[vi] < 0.0)
                continue;
            buf_u8(&f->ops, (uint8_t)kUnary[oi]);
            buf_u8(&f->ops, (uint8_t)(EIR_T_F64 | (EIR_T_F64 << 4)));
            buf_u8(&f->ops, 1u);
            buf_slot(&f->regs, 1);
            buf_slot(&f->regs, 0);
            em_store_abs(f, EIR_T_F64, 1, off);
            off += 8;
        }
    }

    // 2. Vector unary FP math (v4f32 & v2f64)
    float v4a[4] = { 0.5f, nextafterf(0.5f, 0.0f), 8388609.0f, 4.0f };
    double v2a[2] = { nextafter(0.5, 0.0), 4503599627370497.0 };
    em_mov_imm_pool(f, EIR_T_V4F32, 2, mb_v128(&mb, v4a));
    em_mov_imm_pool(f, EIR_T_V2F64, 3, mb_v128(&mb, v2a));
    for (unsigned oi = 0; oi < 8; oi++) {
        buf_u8(&f->ops, (uint8_t)kUnary[oi]);
        buf_u8(&f->ops, (uint8_t)(EIR_T_V4F32 | (EIR_T_V4F32 << 4)));
        buf_u8(&f->ops, 1u);
        buf_slot(&f->regs, 4);
        buf_slot(&f->regs, 2);
        em_store_abs(f, EIR_T_V4F32, 4, off);
        off += 16;

        buf_u8(&f->ops, (uint8_t)kUnary[oi]);
        buf_u8(&f->ops, (uint8_t)(EIR_T_V2F64 | (EIR_T_V2F64 << 4)));
        buf_u8(&f->ops, 1u);
        buf_slot(&f->regs, 5);
        buf_slot(&f->regs, 3);
        em_store_abs(f, EIR_T_V2F64, 5, off);
        off += 16;
    }

    // 3. COPYSIGN scalar (-0.0, NaN sign) and vector (v4f32, v2f64)
    em_mov_imm_pool(f, EIR_T_F32, 0, mb_f32(&mb, 3.25f));
    em_mov_imm_pool(f, EIR_T_F32, 1, mb_f32(&mb, -0.0f));
    em_val2_rr(f, EIR_OP_COPYSIGN, EIR_T_F32, EIR_T_F32, 2, 0, 1);
    em_store_abs(f, EIR_T_F32, 2, off);
    off += 4;
    float v4s[4] = { -1.0f, 1.0f, -0.0f, 0.0f };
    double v2s[2] = { -0.0, 2.0 };
    em_mov_imm_pool(f, EIR_T_V4F32, 6, mb_v128(&mb, v4s));
    em_mov_imm_pool(f, EIR_T_V2F64, 7, mb_v128(&mb, v2s));
    em_val2_rr(f, EIR_OP_COPYSIGN, EIR_T_V4F32, EIR_T_V4F32, 8, 2, 6);
    em_store_abs(f, EIR_T_V4F32, 8, off);
    off += 16;
    em_val2_rr(f, EIR_OP_COPYSIGN, EIR_T_V2F64, EIR_T_V2F64, 9, 3, 7);
    em_store_abs(f, EIR_T_V2F64, 9, off);
    off += 16;

    // 4. FMA single-rounding precision + register aliasing (dst==a, dst==b, dst==c, distinct)
    double fma_a = 1.0 + ldexp(1.0, -26);
    double fma_b = 1.0 - ldexp(1.0, -26);
    double fma_c = -1.0;
    em_mov_imm_pool(f, EIR_T_F64, 0, mb_f64(&mb, fma_a));
    em_mov_imm_pool(f, EIR_T_F64, 1, mb_f64(&mb, fma_b));
    em_mov_imm_pool(f, EIR_T_F64, 2, mb_f64(&mb, fma_c));
    em_val3_rrr(f, EIR_OP_FMA, EIR_T_F64, EIR_T_F64, 3, 0, 1, 2); // distinct
    em_val3_rrr(f, EIR_OP_FMA, EIR_T_F64, EIR_T_F64, 0, 0, 1, 2); // dst==a
    em_mov_imm_pool(f, EIR_T_F64, 4, mb_f64(&mb, fma_a));
    em_val3_rrr(f, EIR_OP_FMA, EIR_T_F64, EIR_T_F64, 1, 4, 1, 2); // dst==b
    em_mov_imm_pool(f, EIR_T_F64, 5, mb_f64(&mb, fma_b));
    em_val3_rrr(f, EIR_OP_FMA, EIR_T_F64, EIR_T_F64, 2, 4, 5, 2); // dst==c
    for (unsigned s = 0; s < 4; s++) {
        em_store_abs(f, EIR_T_F64, s, off);
        off += 8;
    }
    em_val3_rrr(f, EIR_OP_FMA, EIR_T_V4F32, EIR_T_V4F32, 10, 2, 6, 8);
    em_store_abs(f, EIR_T_V4F32, 10, off);
    off += 16;
    em_val3_rrr(f, EIR_OP_FMA, EIR_T_V2F64, EIR_T_V2F64, 11, 3, 7, 9);
    em_store_abs(f, EIR_T_V2F64, 11, off);
    off += 16;

    // 5. Indexed LOAD / STORE (all 4 scales 0..3, has_base=0/1, STORE_VAL_IMM, frame-backed slots >=12)
    unsigned idx_base = 2048;
    em_mov_imm_i(f, EIR_T_PTR, 14, idx_base); // frame-backed base slot 14
    em_mov_imm_i(f, EIR_T_I32, 15, 3);        // frame-backed idx slot 15
    for (unsigned sc = 0; sc < 4; sc++) {
        // Indexed STORE_VAL_IMM [base + idx<<sc + 16] = 0x100 + sc
        buf_u8(&f->ops, EIR_OP_STORE);
        buf_u8(&f->ops, EIR_T_I32);
        buf_u8(&f->ops,
               (uint8_t)(EIR_MEM_HAS_BASE | EIR_MEM_HAS_INDEX | EIR_STORE_VAL_IMM | (sc << EIR_MEM_SCALE_SHIFT)));
        buf_slot(&f->regs, 14);
        buf_slot(&f->regs, 15);
        buf_sleb(&f->imms, 16 + (int64_t)(sc * 64u));
        buf_sleb(&f->imms, 0x100 + (int64_t)sc);

        // Indexed LOAD [mem + idx<<sc + idx_base + 16 + sc*64] (has_base=0!)
        buf_u8(&f->ops, EIR_OP_LOAD);
        buf_u8(&f->ops, EIR_T_I32);
        buf_u8(&f->ops, (uint8_t)(EIR_MEM_HAS_INDEX | EIR_MEM_INBOUNDS | (sc << EIR_MEM_SCALE_SHIFT)));
        buf_slot(&f->regs, 2);
        buf_slot(&f->regs, 15);
        buf_sleb(&f->imms, (int64_t)(idx_base + 16u + sc * 64u));
        em_store_abs(f, EIR_T_I32, 2, off);
        off += 4;
    }

    // 6. NNAN FMIN/FMAX and IN_RANGE FPTOSI/FPTOUI (i8, i16, i32)
    em_mov_imm_pool(f, EIR_T_F64, 0, mb_f64(&mb, -12.75));
    em_mov_imm_pool(f, EIR_T_F64, 1, mb_f64(&mb, 42.25));
    buf_u8(&f->ops, EIR_OP_FMIN);
    buf_u8(&f->ops, (uint8_t)(EIR_T_F64 | (EIR_T_F64 << 4)));
    buf_u8(&f->ops, 2u | EIR_VAL_FLAG_NNAN);
    buf_slot(&f->regs, 2);
    buf_slot(&f->regs, 0);
    buf_slot(&f->regs, 1);
    em_store_abs(f, EIR_T_F64, 2, off);
    off += 8;

    buf_u8(&f->ops, EIR_OP_FMAX);
    buf_u8(&f->ops, (uint8_t)(EIR_T_F64 | (EIR_T_F64 << 4)));
    buf_u8(&f->ops, 2u | EIR_VAL_FLAG_NNAN);
    buf_slot(&f->regs, 3);
    buf_slot(&f->regs, 0);
    buf_slot(&f->regs, 1);
    em_store_abs(f, EIR_T_F64, 3, off);
    off += 8;

    static const EirType kIntTys[3] = { EIR_T_I8, EIR_T_I16, EIR_T_I32 };
    for (unsigned ti = 0; ti < 3; ti++) {
        buf_u8(&f->ops, EIR_OP_FPTOSI);
        buf_u8(&f->ops, (uint8_t)(kIntTys[ti] | (EIR_T_F64 << 4)));
        buf_u8(&f->ops, 1u | EIR_VAL_FLAG_IN_RANGE);
        buf_slot(&f->regs, 4);
        buf_slot(&f->regs, 2);
        em_store_abs(f, kIntTys[ti], 4, off);
        off += 4;

        buf_u8(&f->ops, EIR_OP_FPTOUI);
        buf_u8(&f->ops, (uint8_t)(kIntTys[ti] | (EIR_T_F64 << 4)));
        buf_u8(&f->ops, 1u | EIR_VAL_FLAG_IN_RANGE);
        buf_slot(&f->regs, 5);
        buf_slot(&f->regs, 3);
        em_store_abs(f, kIntTys[ti], 5, off);
        off += 4;
    }

    em_ret_void(f);
    Buf pay = mb_finish(&mb);
    uint8_t mem[4096];
    run_parity(&pay, off, mem, NULL, NULL);
    buf_free(&pay);
    mb_free(&mb);
    printf("ok\n");
}

static void em_call_int_simple(FnB* f, uint32_t target, const unsigned* dsts, unsigned ndst, const unsigned* args,
                               unsigned narg) {
    buf_u8(&f->ops, EIR_OP_CALL_INTERNAL);
    buf_u8(&f->ops, 0);
    buf_uleb(&f->imms, target);
    for (unsigned i = 0; i < ndst; i++)
        buf_slot(&f->regs, dsts[i]);
    for (unsigned i = 0; i < narg; i++)
        buf_slot(&f->regs, args[i]);
}

static uint32_t build_ipra_entry(ModB* mb, uint32_t s_v, uint32_t s_i1, uint32_t* out_tidx) {
    FnB* f0 = mb_fn(mb, s_v, 1, 16, 16);
    for (unsigned s = 0; s < 12; s++) {
        em_mov_imm_i(f0, EIR_T_I64, s, (int64_t)(1000 + s * 17));
        em_mov_imm_pool(f0, EIR_T_F64, s, mb_f64(mb, 2.5 + (double)s * 1.25));
    }
    unsigned dst12[1] = { 12 }, arg11[1] = { 11 };
    em_call_int_simple(f0, 1, dst12, 1, arg11, 1);
    em_call_int_simple(f0, 2, NULL, 0, NULL, 0);
    uint32_t tbl_entries[2] = { 1, 4 };
    uint32_t tidx = mb_icall(mb, s_i1, tbl_entries, 2);
    *out_tidx = tidx;
    em_mov_imm_i(f0, EIR_T_I64, 14, 1);
    buf_u8(&f0->ops, EIR_OP_CALL_INDIRECT);
    buf_u8(&f0->ops, 0);
    buf_uleb(&f0->imms, tidx);
    buf_uleb(&f0->imms, s_i1);
    buf_slot(&f0->regs, 13);
    buf_slot(&f0->regs, 14);
    buf_slot(&f0->regs, 11);
    // Call mutual-recursion f5(4) -> slot 15, and void-param leaf f7(i8, i9, v8, v9).
    em_mov_imm_i(f0, EIR_T_I64, 14, 4);
    unsigned dst15[1] = { 15 }, arg14[1] = { 14 };
    em_call_int_simple(f0, 5, dst15, 1, arg14, 1);
    unsigned vp_args[4] = { 8, 9, 8, 9 };
    em_call_int_simple(f0, 7, NULL, 0, vp_args, 4);
    uint32_t off = 0;
    for (unsigned s = 0; s < 12; s++, off += 8)
        em_store_abs(f0, EIR_T_I64, s, off);
    for (unsigned s = 0; s < 12; s++, off += 8)
        em_store_abs(f0, EIR_T_F64, s, off);
    em_store_abs(f0, EIR_T_I64, 12, off);
    em_store_abs(f0, EIR_T_I64, 13, off + 8);
    em_store_abs(f0, EIR_T_I64, 15, off + 16);
    em_ret_void(f0);
    return off + 24;
}

static void build_ipra_callees(ModB* mb, uint32_t s_v, uint32_t s_i1, uint32_t s_vp, uint32_t tidx) {
    // f1: leaf (i64)->i64 writing INT 2, VEC 3
    FnB* f1 = mb_fn(mb, s_i1, 1, 4, 4);
    em_mov_imm_pool(f1, EIR_T_F64, 3, mb_f64(mb, 99.5));
    em_val2_ri(f1, EIR_OP_ADD, EIR_T_I64, 2, 0, 7);
    unsigned r2[1] = { 2 };
    em_ret_regs(f1, r2, 1);

    // f2: calls f3 (alloca)
    FnB* f2 = mb_fn(mb, s_v, 1, 1, 0);
    em_call_int_simple(f2, 3, NULL, 0, NULL, 0);
    em_ret_void(f2);

    // f3: ALLOCA into INT 1
    FnB* f3 = mb_fn(mb, s_v, 1, 2, 0);
    em_alloca(f3, 1, 16, 8);
    em_ret_void(f3);

    // f4: leaf (i64)->i64 writing INT 5, VEC 7
    FnB* f4 = mb_fn(mb, s_i1, 1, 6, 8);
    em_mov_imm_pool(f4, EIR_T_F64, 7, mb_f64(mb, -42.25));
    em_val2_ri(f4, EIR_OP_ADD, EIR_T_I64, 5, 0, 13);
    unsigned r5[1] = { 5 };
    em_ret_regs(f4, r5, 1);

    // f5 <-> f6: mutual recursion (f5 defines INT 4 + VEC 6; f6 defines INT 8 + VEC 9)
    FnB* f5 = mb_fn(mb, s_i1, 3, 5, 7);
    em_brcmp_i(f5, EIR_T_I64, EIR_ICMP_EQ, 0, 0, 1, 2);
    unsigned r0[1] = { 0 };
    em_ret_regs(f5, r0, 1);
    em_mov_imm_pool(f5, EIR_T_F64, 6, mb_f64(mb, 1.5));
    em_val2_ri(f5, EIR_OP_SUB, EIR_T_I64, 4, 0, 1);
    unsigned d4[1] = { 4 };
    em_call_int_simple(f5, 6, d4, 1, d4, 1);
    em_val2_rr(f5, EIR_OP_ADD, EIR_T_I64, EIR_T_I64, 4, 4, 0);
    em_ret_regs(f5, d4, 1);

    FnB* f6 = mb_fn(mb, s_i1, 3, 9, 10);
    em_brcmp_i(f6, EIR_T_I64, EIR_ICMP_EQ, 0, 0, 1, 2);
    em_ret_regs(f6, r0, 1);
    em_mov_imm_pool(f6, EIR_T_F64, 9, mb_f64(mb, 2.5));
    em_val2_ri(f6, EIR_OP_SUB, EIR_T_I64, 8, 0, 1);
    unsigned d8[1] = { 8 };
    em_call_int_simple(f6, 5, d8, 1, d8, 1);
    em_val2_rr(f6, EIR_OP_ADD, EIR_T_I64, EIR_T_I64, 8, 8, 0);
    em_ret_regs(f6, d8, 1);

    // f7: void-returning parameterized leaf (i64,i64,f64,f64)->void; writes NO slots!
    FnB* f7 = mb_fn(mb, s_vp, 1, 2, 2);
    em_store_abs(f7, EIR_T_I64, 0, 3072);
    em_store_abs(f7, EIR_T_F64, 1, 3080);
    em_ret_void(f7);

    // f8: void->void wrapper calling f7 using spilled slots 12/13 (so f8 defines no hw slots)
    FnB* f8 = mb_fn(mb, s_v, 1, 14, 14);
    em_mov_imm_i(f8, EIR_T_I64, 12, 1);
    em_mov_imm_i(f8, EIR_T_I64, 13, 2);
    em_mov_imm_pool(f8, EIR_T_F64, 12, mb_f64(mb, 1.0));
    em_mov_imm_pool(f8, EIR_T_F64, 13, mb_f64(mb, 2.0));
    unsigned a12[4] = { 12, 13, 12, 13 };
    em_call_int_simple(f8, 7, NULL, 0, a12, 4);
    em_ret_void(f8);

    // f9: TAIL_CALL_INDIRECT over icall table {f1, f4}
    FnB* f9 = mb_fn(mb, s_i1, 1, 2, 0);
    buf_u8(&f9->ops, EIR_OP_TAIL_CALL_INDIRECT);
    buf_u8(&f9->ops, 0);
    buf_uleb(&f9->imms, tidx);
    buf_uleb(&f9->imms, s_i1);
    buf_slot(&f9->regs, 0);
    buf_slot(&f9->regs, 0);
}

static void check_clobber_eq(const char* name, uint64_t gi, uint64_t gv, uint64_t ei, uint64_t ev) {
    CHECK(gi == ei && gv == ev, "ipra %s mismatch: got (0x%llx,0x%llx) exp (0x%llx,0x%llx)", name,
          (unsigned long long)gi, (unsigned long long)gv, (unsigned long long)ei, (unsigned long long)ev);
}

static void check_ipra_unit_masks(const Buf* pay, uint32_t tidx) {
    EirModule mod;
    char err[256] = { 0 };
    CHECK(eir_module_parse(pay->data, pay->len, &mod, err, sizeof(err)) == 0, "ipra parse: %s", err);
    EirJitIpraAbi x64_abi = { 12u, 12u, 0x1DDu, 0xFFFu, 0xFFFu, 0 };
    EirJitIpra ipra = { 0 };
    CHECK(eir_jit_compute_ipra(&mod, &x64_abi, NULL, NULL, &ipra) == 0 && ipra.func_count == 10u,
          "ipra compute failed");
    uint64_t f1_i = (UINT64_C(1) << 0) | (UINT64_C(1) << 2);
    uint64_t f3_i = 0x1DDu | (UINT64_C(1) << 1);
    uint64_t cyc_i = (UINT64_C(1) << 0) | (UINT64_C(1) << 4) | (UINT64_C(1) << 8);
    uint64_t cyc_v = (UINT64_C(1) << 6) | (UINT64_C(1) << 9);
    uint64_t ic_i = f1_i | (UINT64_C(1) << 5);
    uint64_t ic_v = (UINT64_C(1) << 3) | (UINT64_C(1) << 7);
    uint64_t ici = 0, icv = 0;
    eir_jit_ipra_icall_clobber(&mod, &ipra, tidx, &ici, &icv, NULL);
    check_clobber_eq("f1", ipra.funcs[1].int_clobber, ipra.funcs[1].vec_clobber, f1_i, UINT64_C(1) << 3);
    check_clobber_eq("f2", ipra.funcs[2].int_clobber, ipra.funcs[2].vec_clobber, f3_i, 0xFFFu);
    check_clobber_eq("f5", ipra.funcs[5].int_clobber, ipra.funcs[5].vec_clobber, cyc_i, cyc_v);
    check_clobber_eq("f6", ipra.funcs[6].int_clobber, ipra.funcs[6].vec_clobber, cyc_i, cyc_v);
    check_clobber_eq("f7", ipra.funcs[7].int_clobber, ipra.funcs[7].vec_clobber, 0u, 0u);
    check_clobber_eq("f8", ipra.funcs[8].int_clobber, ipra.funcs[8].vec_clobber, 0x3u, 0x3u);
    check_clobber_eq("f9", ipra.funcs[9].int_clobber, ipra.funcs[9].vec_clobber, ic_i, ic_v);
    check_clobber_eq("ic", ici, icv, ic_i, ic_v);
    eir_jit_ipra_free(&ipra);

    // Verify extra_clobbers on leaf f7 propagates transitively to caller f8.
    EirJitFuncClobber extra[10] = { { 0 } };
    extra[7].int_clobber = UINT64_C(1) << 10;
    extra[7].vec_clobber = UINT64_C(1) << 11;
    CHECK(eir_jit_compute_ipra(&mod, &x64_abi, NULL, extra, &ipra) == 0, "ipra extra compute failed");
    check_clobber_eq("f7_extra", ipra.funcs[7].int_clobber, ipra.funcs[7].vec_clobber, extra[7].int_clobber,
                     extra[7].vec_clobber);
    check_clobber_eq("f8_extra", ipra.funcs[8].int_clobber, ipra.funcs[8].vec_clobber, 0x3u | extra[7].int_clobber,
                     0x3u | extra[7].vec_clobber);
    eir_jit_ipra_free(&ipra);
    eir_module_free(&mod);
}

static void check_ipra_c_clobber_triggers(void) {
    ModB mb;
    mb_init(&mb);
    uint32_t s_v = mb_sig(&mb, NULL, 0, NULL, 0);
    EirType p13[13];
    for (unsigned i = 0; i < 13; i++)
        p13[i] = EIR_T_I64;
    uint32_t s_ovf = mb_sig(&mb, p13, 13, NULL, 0);
    // f0: CALL_MATH sin
    FnB* f0 = mb_fn(&mb, s_v, 1, 1, 2);
    em_mov_imm_pool(f0, EIR_T_F64, 0, mb_f64(&mb, 0.5));
    buf_u8(&f0->ops, EIR_OP_CALL_MATH);
    buf_u8(&f0->ops, EIR_MATH_SIN);
    buf_u8(&f0->ops, EIR_T_F64);
    buf_u8(&f0->ops, 1);
    buf_slot(&f0->regs, 1);
    buf_slot(&f0->regs, 0);
    em_ret_void(f0);
    // f1: CALL_RUNTIME host_commit
    FnB* f1 = mb_fn(&mb, s_v, 1, 2, 0);
    em_mov_imm_i(f1, EIR_T_I32, 0, 1);
    buf_u8(&f1->ops, EIR_OP_CALL_RUNTIME);
    buf_u8(&f1->ops, 0);
    buf_uleb(&f1->imms, EIR_INTRIN_HOST_COMMIT);
    buf_slot(&f1->regs, 1);
    buf_slot(&f1->regs, 0);
    em_ret_void(f1);
    // f2: own >12 INT params (triggers need_xfer prologue C call)
    FnB* f2 = mb_fn(&mb, s_ovf, 1, 13, 0);
    em_ret_void(f2);
    // f3: calls f2 (caller need_xfer triggers prologue C call)
    FnB* f3 = mb_fn(&mb, s_v, 1, 13, 0);
    em_mov_imm_i(f3, EIR_T_I64, 12, 0);
    unsigned a13[13] = { 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12 };
    em_call_int_simple(f3, 2, NULL, 0, a13, 13);
    em_ret_void(f3);

    Buf pay = mb_finish(&mb);
    EirModule mod;
    char err[256] = { 0 };
    CHECK(eir_module_parse(pay.data, pay.len, &mod, err, sizeof(err)) == 0, "c-clobber parse: %s", err);
    EirJitIpraAbi x64_abi = { 12u, 12u, 0x1DDu, 0xFFFu, 0xFFFu, 0 };
    EirJitIpra ipra = { 0 };
    CHECK(eir_jit_compute_ipra(&mod, &x64_abi, NULL, NULL, &ipra) == 0, "c-clobber ipra failed");
    for (uint32_t fi = 0; fi < 4; fi++) {
        CHECK((ipra.funcs[fi].int_clobber & 0x1DDu) == 0x1DDu && ipra.funcs[fi].vec_clobber == 0xFFFu,
              "c-clobber f%u missed C ABI mask: i=0x%llx v=0x%llx", fi, (unsigned long long)ipra.funcs[fi].int_clobber,
              (unsigned long long)ipra.funcs[fi].vec_clobber);
    }
    eir_jit_ipra_free(&ipra);
    eir_module_free(&mod);
    buf_free(&pay);
    mb_free(&mb);
}

static size_t compile_x64_ipra_witness(int wide_callee) {
    ModB mb;
    mb_init(&mb);
    uint32_t s_v = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* e = mb_fn(&mb, s_v, 1, 12, 12);
    for (unsigned s = 0; s < 12; s++) {
        em_mov_imm_i(e, EIR_T_I64, s, (int64_t)(s + 1));
        em_mov_imm_pool(e, EIR_T_F64, s, mb_f64(&mb, (double)(s + 1)));
    }
    em_call_int_simple(e, 1, NULL, 0, NULL, 0);
    uint32_t off = 0;
    for (unsigned s = 0; s < 12; s++, off += 8)
        em_store_abs(e, EIR_T_I64, s, off);
    for (unsigned s = 0; s < 12; s++, off += 8)
        em_store_abs(e, EIR_T_F64, s, off);
    em_ret_void(e);

    FnB* callee = mb_fn(&mb, s_v, 1, 12, 12);
    for (unsigned s = 0; s < 12u; s++) {
        unsigned dst = wide_callee ? s : 0u;
        em_mov_imm_i(callee, EIR_T_I64, dst, (int64_t)(500 + s));
        em_mov_imm_pool(callee, EIR_T_F64, dst, mb_f64(&mb, 50.0 + (double)s));
    }
    em_ret_void(callee);

    Buf pay = mb_finish(&mb);
    uint8_t mem[4096];
    run_parity(&pay, off, mem, NULL, NULL);
    EirModule mod;
    EirJitModule jm;
    char err[256] = { 0 };
    CHECK(eir_module_parse(pay.data, pay.len, &mod, err, sizeof(err)) == 0, "witness parse: %s", err);
    CHECK(eir_jit_compile_module(&mod, &jm, err, sizeof(err)) == 0, "witness compile: %s", err);
    size_t text_sz = jm.code_text_size;
    eir_jit_module_free(&jm);
    eir_module_free(&mod);
    buf_free(&pay);
    mb_free(&mb);
    return text_sz;
}

static void test_phase3_ipra(void) {
    printf("  Phase 3 whole-module IPRA (unit masks, cycles, C-clobbers, x64 witness, parity) ... ");
    fflush(stdout);
    ModB mb;
    mb_init(&mb);
    uint32_t s_v = mb_sig(&mb, NULL, 0, NULL, 0);
    EirType t_i64[1] = { EIR_T_I64 };
    EirType t_vp[4] = { EIR_T_I64, EIR_T_I64, EIR_T_F64, EIR_T_F64 };
    uint32_t s_i1 = mb_sig(&mb, t_i64, 1, t_i64, 1);
    uint32_t s_vp = mb_sig(&mb, t_vp, 4, NULL, 0);
    uint32_t tidx = 0;
    uint32_t off = build_ipra_entry(&mb, s_v, s_i1, &tidx);
    build_ipra_callees(&mb, s_v, s_i1, s_vp, tidx);
    Buf pay = mb_finish(&mb);
    check_ipra_unit_masks(&pay, tidx);
    uint8_t mem[4096];
    run_parity(&pay, off, mem, NULL, NULL);
    buf_free(&pay);
    mb_free(&mb);
    check_ipra_c_clobber_triggers();
    size_t sz_narrow = compile_x64_ipra_witness(0);
    size_t sz_wide = compile_x64_ipra_witness(1);
    CHECK(sz_narrow + 128u < sz_wide, "x64 IPRA spill witness inert: narrow=%zu wide=%zu", sz_narrow, sz_wide);
    printf("ok\n");
}

static void check_licm_unit_and_loops(void) {
    ModB mb;
    mb_init(&mb);
    uint32_t s_v = mb_sig(&mb, NULL, 0, NULL, 0);
    EirType ptys[2] = { EIR_T_PTR, EIR_T_I64 };
    uint32_t s_p = mb_sig(&mb, ptys, 2, NULL, 0);
    FnB* entry = mb_fn(&mb, s_v, 1, 1, 0);
    em_ret_void(entry);
    // f1: 4 BBs: bb0(entry) -> bb1(loop header) -> bb2(body) -> bb1 / bb3(exit)
    FnB* f = mb_fn(&mb, s_p, 4, 4, 2);
    // bb0: slot2 = i32 0, slot3 = i64 0, br bb1
    em_mov_imm_i(f, EIR_T_I32, 2, 0);
    em_mov_imm_i(f, EIR_T_I64, 3, 0);
    em_br(f, 1);
    // bb1: if slot2 < 4 goto bb2 else bb3
    em_brcmp_i(f, EIR_T_I32, EIR_ICMP_SLT, 2, 4, 2, 3);
    // bb2: 1 use of hot page 0x20000 (weight 8) + 1 use of hot FP const pi (weight 8)
    uint32_t c_pi = mb_f64(&mb, 3.141592653589793);
    uint32_t c_cold = mb_f64(&mb, 2.718281828459045);
    em_mov_imm_pool(f, EIR_T_F64, 0, c_pi);
    em_store_abs(f, EIR_T_F64, 0, 0x20000);
    em_val2_ri(f, EIR_OP_ADD, EIR_T_I32, 2, 2, 1);
    em_br(f, 1);
    // bb3: 4 cold uses of page 0x30000 (weight 4) + 4 cold uses of c_cold (weight 4), ret
    for (unsigned k = 0; k < 4u; k++) {
        em_mov_imm_pool(f, EIR_T_F64, 1, c_cold);
        em_store_abs(f, EIR_T_F64, 1, 0x30000u + k * 8u);
    }
    em_ret_void(f);

    Buf pay = mb_finish(&mb);
    EirModule mod;
    char err[256] = { 0 };
    CHECK(eir_module_parse(pay.data, pay.len, &mod, err, sizeof(err)) == 0, "licm parse: %s", err);
    EirJitLicmAbi a64_abi = { 24u, 28u, ((1u << 24) - 1u) & ~((1u << 10) - 1u), 0u, 1, 1, 0, 0, 0 };
    EirJitFuncLicm fl = { 0 };
    CHECK(eir_jit_compute_licm(&mod, 1, &a64_abi, NULL, &fl) == 0, "licm compute failed");
    uint64_t pi_bits = 0;
    double pi_val = 3.141592653589793;
    memcpy(&pi_bits, &pi_val, 8);
    // Loop-weighted hot page (8) and FP (8) must outrank 4x cold outside-loop candidates (4).
    int narrow_ok = ((fl.narrow32_int_mask & 0xFu) == ((1u << 0) | (1u << 2)));
    int hoist_ok = (fl.page_count == 2u && fl.pages[0].page_va == 0x20000u && fl.pages[0].slot == 4u
                    && fl.pages[1].page_va == 0x30000u && fl.fp_count == 2u && fl.fps[0].fbits == pi_bits
                    && fl.fps[0].slot == 2u);
    CHECK(narrow_ok && hoist_ok, "licm unit mismatch: narrow=0x%llx pg=%u(0x%x) fp=%u",
          (unsigned long long)(fl.narrow32_int_mask & 0xFu), fl.page_count, fl.page_count ? fl.pages[0].page_va : 0u,
          fl.fp_count);
    eir_module_free(&mod);
    buf_free(&pay);
    mb_free(&mb);
}

static void check_licm_int_v128_x64_optout(void) {
    ModB mb;
    mb_init(&mb);
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* f = mb_fn(&mb, sv, 4, 4, 3);
    float v4c[4] = { -1.0f, 1.0f, -2.5f, 3.75f };
    uint32_t cv = mb_v128(&mb, v4c);
    em_mov_imm_i(f, EIR_T_I32, 0, 0);
    em_mov_imm_i(f, EIR_T_I32, 1, 7);
    em_mov_imm_pool(f, EIR_T_V4F32, 0, cv);
    em_br(f, 1);
    em_brcmp_i(f, EIR_T_I32, EIR_ICMP_SLT, 0, 4, 2, 3);
    em_val2_ri(f, EIR_OP_MUL, EIR_T_I32, 2, 0, 48);
    em_val2_ri(f, EIR_OP_ADD, EIR_T_I32, 1, 1, 0x12345678);
    em_val2_rr(f, EIR_OP_ADD, EIR_T_I32, EIR_T_I32, 1, 1, 2);
    em_vec_shift_imm(f, EIR_OP_FMUL, EIR_T_V4F32, 0, 0, cv);
    em_val2_ri(f, EIR_OP_ADD, EIR_T_I32, 0, 0, 1);
    em_br(f, 1);
    em_store_abs(f, EIR_T_I32, 1, 0);
    em_store_abs(f, EIR_T_V4F32, 0, 16);
    em_ret_void(f);

    Buf pay = mb_finish(&mb);
    uint8_t mem[64] = { 0 };
    run_parity(&pay, 32, mem, NULL, NULL);
    EirModule mod;
    char err[256] = { 0 };
    CHECK(eir_module_parse(pay.data, pay.len, &mod, err, sizeof(err)) == 0, "licm int_v128 parse: %s", err);
    EirJitLicmAbi a64_iv = { 24u, 28u, ((1u << 24) - 1u) & ~((1u << 10) - 1u), 0x0FFF00FFu, 1, 1, 0, 1, 1 };
    EirJitLicmAbi x64_iv = { 12u, 12u, 0x1DDu, 0xFFFu, 0, 1, 0, 0, 0 };
    EirJitFuncLicm fl_a64 = { 0 }, fl_x64 = { 0 };
    CHECK(eir_jit_compute_licm(&mod, 0, &a64_iv, NULL, &fl_a64) == 0
              && eir_jit_compute_licm(&mod, 0, &x64_iv, NULL, &fl_x64) == 0,
          "licm int_v128 compute failed");
    CHECK(fl_a64.int_count >= 2u && fl_a64.v128_count == 1u && fl_a64.hoist_v128_mask != 0u
              && fl_x64.int_count == 0u && fl_x64.v128_count == 0u && fl_x64.hoist_v128_mask == 0u,
          "licm int_v128 a64/x64 mismatch: a64(i=%u,v=%u) x64(i=%u,v=%u)", fl_a64.int_count, fl_a64.v128_count,
          fl_x64.int_count, fl_x64.v128_count);
    eir_module_free(&mod);
    buf_free(&pay);
    mb_free(&mb);
}

static size_t compile_x64_narrow32_witness(int use_i64_base) {
    ModB mb;
    mb_init(&mb);
    uint32_t s_v = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* f = mb_fn(&mb, s_v, 1, 4, 0);
    // Same 0x40 immediate in both modes (confound-free); only slot type differs (PTR vs I64).
    em_mov_imm_i(f, use_i64_base ? EIR_T_I64 : EIR_T_PTR, 0, 0x40);
    for (unsigned k = 0; k < 16u; k++) {
        em_mov_imm_i(f, EIR_T_I32, 1, (int64_t)(100 + k));
        em_store_base(f, EIR_T_I32, 1, 0, 0);
    }
    em_ret_void(f);

    Buf pay = mb_finish(&mb);
    uint8_t mem[4096];
    run_parity(&pay, 256, mem, NULL, NULL);
    EirModule mod;
    EirJitModule jm;
    char err[256] = { 0 };
    CHECK(eir_module_parse(pay.data, pay.len, &mod, err, sizeof(err)) == 0, "n32 parse: %s", err);
    CHECK(eir_jit_compile_module(&mod, &jm, err, sizeof(err)) == 0, "n32 compile: %s", err);
    size_t sz = jm.code_text_size;
    eir_jit_module_free(&jm);
    eir_module_free(&mod);
    buf_free(&pay);
    mb_free(&mb);
    return sz;
}

static void check_x64_narrow32_wrap_and_hostile(void) {
    ModB mb;
    mb_init(&mb);
    uint32_t s_v = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* f = mb_fn(&mb, s_v, 1, 4, 0);
    // 1. narrow32 PTR base 0xFFFFFF00 + non-inbounds disp 0x120 -> must wrap mod 2^32 to 0x20!
    em_mov_imm_i(f, EIR_T_PTR, 0, (int64_t)0xFFFFFF00ll);
    em_mov_imm_i(f, EIR_T_I32, 1, 0x12345678);
    buf_u8(&f->ops, EIR_OP_STORE);
    buf_u8(&f->ops, EIR_T_I32);
    buf_u8(&f->ops, EIR_MEM_HAS_BASE); // NOT inbounds!
    buf_slot(&f->regs, 1);
    buf_slot(&f->regs, 0);
    buf_sleb(&f->imms, 0x120);
    // 2. Hostile I64 base 0x3_0000_0040 -> must narrow & wrap to 0x40!
    em_mov_imm_i(f, EIR_T_I64, 2, (int64_t)0x300000040ll);
    buf_u8(&f->ops, EIR_OP_STORE);
    buf_u8(&f->ops, EIR_T_I32);
    buf_u8(&f->ops, (uint8_t)(EIR_MEM_HAS_BASE | EIR_MEM_INBOUNDS));
    buf_slot(&f->regs, 1);
    buf_slot(&f->regs, 2);
    buf_sleb(&f->imms, 0);
    // 3. HAS_INDEX (!has_base, scale=0) with narrow32 hw slot 3: inbounds + non-inbounds wrap!
    em_mov_imm_i(f, EIR_T_I32, 3, 0x50);
    buf_u8(&f->ops, EIR_OP_STORE);
    buf_u8(&f->ops, EIR_T_I32);
    buf_u8(&f->ops, (uint8_t)(EIR_MEM_HAS_INDEX | EIR_MEM_INBOUNDS));
    buf_slot(&f->regs, 1);
    buf_slot(&f->regs, 3);
    buf_sleb(&f->imms, 0x10);
    buf_u8(&f->ops, EIR_OP_STORE);
    buf_u8(&f->ops, EIR_T_I32);
    buf_u8(&f->ops, EIR_MEM_HAS_INDEX);
    buf_slot(&f->regs, 1);
    buf_slot(&f->regs, 0);
    buf_sleb(&f->imms, 0x170);
    em_ret_void(f);

    Buf pay = mb_finish(&mb);
    uint8_t mem[4096];
    run_parity(&pay, 128, mem, NULL, NULL);
    buf_free(&pay);
    mb_free(&mb);
}

static void test_phase3_licm(void) {
    printf("  Phase 3 LICM & x64 narrow32 base-folding (loops, hoisting, wrap, i64 containment) ... ");
    fflush(stdout);
    check_licm_unit_and_loops();
    check_licm_int_v128_x64_optout();
    size_t sz_narrow = compile_x64_narrow32_witness(0);
    size_t sz_wide = compile_x64_narrow32_witness(1);
    CHECK(sz_narrow + 32u < sz_wide, "x64 narrow32 folding inert: narrow=%zu wide=%zu", sz_narrow, sz_wide);
    check_x64_narrow32_wrap_and_hostile();
    printf("ok\n");
}

static void check_regalloc_x64_callee_saved_and_spills(void) {
    ModB mb;
    mb_init(&mb);
    uint32_t s_v = mb_sig(&mb, NULL, 0, NULL, 0);
    // 16 INT slots: 0..3 cold outside loop, 4..8 live across hot CALL_MATH, 9..15 hot loop accumulators
    FnB* f = mb_fn(&mb, s_v, 4, 16, 2);
    for (unsigned s = 0; s < 16u; s++) {
        em_mov_imm_i(f, EIR_T_I64, s, (int64_t)(s + 10u));
    }
    em_mov_imm_pool(f, EIR_T_F64, 0, mb_f64(&mb, 0.25));
    em_mov_imm_pool(f, EIR_T_F64, 1, mb_f64(&mb, 0.0));
    em_br(f, 1);
    // bb1: loop header (slot 15 = trip counter < 4)
    em_brcmp_i(f, EIR_T_I64, EIR_ICMP_SLT, 15, 29, 2, 3);
    // bb2: hot loop body with CALL_MATH sin; slots 4..8 live across sin; slots 12..15 hot
    buf_u8(&f->ops, EIR_OP_CALL_MATH);
    buf_u8(&f->ops, EIR_MATH_SIN);
    buf_u8(&f->ops, EIR_T_F64);
    buf_u8(&f->ops, 1);
    buf_slot(&f->regs, 1);
    buf_slot(&f->regs, 0);
    for (unsigned s = 4u; s <= 7u; s++) {
        em_val2_ri(f, EIR_OP_ADD, EIR_T_I64, s, s, 1);
    }
    for (unsigned s = 8u; s <= 15u; s++) {
        em_val2_ri(f, EIR_OP_ADD, EIR_T_I64, s, s, 1);
    }
    em_br(f, 1);
    // bb3: store all 16 INT slots + sin result
    uint32_t off = 0;
    for (unsigned s = 0; s < 16u; s++, off += 8u) {
        em_store_abs(f, EIR_T_I64, s, off);
    }
    em_store_abs(f, EIR_T_F64, 1, off);
    off += 8u;
    em_ret_void(f);

    Buf pay = mb_finish(&mb);
    EirModule mod;
    char err[256] = { 0 };
    CHECK(eir_module_parse(pay.data, pay.len, &mod, err, sizeof(err)) == 0, "ra x64 parse: %s", err);
    EirJitRegallocAbi x64_abi = { 12u, 12u, 0x1DDu, 0xFFFu, 0xFFFu, 0 };
    EirJitModuleRegalloc ra = { 0 };
    CHECK(eir_jit_compute_regalloc(&mod, &x64_abi, &ra) == 0 && ra.func_count == 1u, "ra x64 compute failed");
    const EirJitFuncRegalloc* fra = &ra.funcs[0];
    // All 5 SysV callee-saved slots must be filled by hot C-call-crossing slots (4..15).
    unsigned cs_hits = 0;
    for (unsigned s = 4u; s <= 15u; s++) {
        unsigned p = fra->int_loc[s];
        CHECK(p < 12u, "ra x64 hot loop slot %u spilled to %u", s, p);
        if (p < 12u && ((0x1DDu >> p) & 1u) == 0u) {
            cs_hits++;
        }
    }
    CHECK(cs_hits == 5u, "ra x64 expected all 5 SysV callee-saved slots used by hot loop, got %u", cs_hits);
    // Cold slots 0..3 must be evicted to spill homes (>= 12).
    for (unsigned s = 0u; s < 4u; s++) {
        CHECK(fra->int_loc[s] >= 12u, "ra x64 cold slot %u kept in hw reg %u", s, fra->int_loc[s]);
    }
    eir_jit_regalloc_free(&ra);
    eir_module_free(&mod);
    uint8_t mem[256] = { 0 };
    run_parity(&pay, off, mem, NULL, NULL);
    buf_free(&pay);
    mb_free(&mb);
}

static uint32_t build_regalloc_a64_scalar_and_ipra_mod(ModB* mb) {
    uint32_t s_v = mb_sig(mb, NULL, 0, NULL, 0);
    // f0: 10 VEC slots (0..7 scalar f64 live across sin, 8 v4f32, 9 v2f32) + calls leaf f1
    FnB* f0 = mb_fn(mb, s_v, 4, 6, 11);
    for (unsigned s = 0; s < 8u; s++) {
        em_mov_imm_pool(f0, EIR_T_F64, s, mb_f64(mb, 1.0 + (double)s));
    }
    static const uint64_t k_v128[2] = { 0x3f8000003f800000ull, 0x4000000040000000ull };
    uint32_t v128 = mb_v128(mb, k_v128);
    em_mov_imm_pool(f0, EIR_T_V4F32, 8, v128);
    em_mov_imm_pool(f0, EIR_T_V2F32, 9, v128);
    for (unsigned s = 0; s < 5u; s++) {
        em_mov_imm_i(f0, EIR_T_I64, s, (int64_t)(s + 1u));
    }
    em_br(f0, 1);
    em_brcmp_i(f0, EIR_T_I64, EIR_ICMP_SLT, 0, 4, 2, 3);
    buf_u8(&f0->ops, EIR_OP_CALL_MATH);
    buf_u8(&f0->ops, EIR_MATH_SIN);
    buf_u8(&f0->ops, EIR_T_F64);
    buf_u8(&f0->ops, 1);
    buf_slot(&f0->regs, 10);
    buf_slot(&f0->regs, 0);
    em_call_int_simple(f0, 1, NULL, 0, NULL, 0);
    em_val2_ri(f0, EIR_OP_ADD, EIR_T_I64, 0, 0, 1);
    em_br(f0, 1);
    uint32_t off = 0;
    for (unsigned s = 0; s < 8u; s++, off += 8u) {
        em_store_abs(f0, EIR_T_F64, s, off);
    }
    em_store_abs(f0, EIR_T_V4F32, 8, off);
    off += 16u;
    em_store_abs(f0, EIR_T_V2F32, 9, off);
    off += 8u;
    for (unsigned s = 1u; s < 5u; s++, off += 8u) {
        em_store_abs(f0, EIR_T_I64, s, off);
    }
    em_ret_void(f0);

    FnB* f1 = mb_fn(mb, s_v, 1, 4, 0);
    for (unsigned s = 0; s < 4u; s++) {
        em_mov_imm_i(f1, EIR_T_I64, s, (int64_t)(100u + s));
    }
    em_ret_void(f1);
    return off;
}

static void check_regalloc_a64_scalar_d8_d15_and_ipra(void) {
    ModB mb;
    mb_init(&mb);
    uint32_t off = build_regalloc_a64_scalar_and_ipra_mod(&mb);
    Buf pay = mb_finish(&mb);
    EirModule mod;
    char err[256] = { 0 };
    CHECK(eir_module_parse(pay.data, pay.len, &mod, err, sizeof(err)) == 0, "ra a64 parse: %s", err);
    uint64_t a64_ci = ((UINT64_C(1) << 24) - 1u) & ~((UINT64_C(1) << 10) - 1u);
    uint64_t a64_vf = (UINT64_C(1) << 28) - 1u;
    uint64_t a64_vs = a64_vf & ~(UINT64_C(0xFF) << 8);
    EirJitRegallocAbi a64_abi = { 24u, 28u, a64_ci, a64_vs, a64_vf, 0 };
    EirJitModuleRegalloc ra = { 0 };
    CHECK(eir_jit_compute_regalloc(&mod, &a64_abi, &ra) == 0 && ra.func_count == 2u, "ra a64 compute failed");
    const EirJitFuncRegalloc* fra0 = &ra.funcs[0];
    const EirJitFuncRegalloc* fra1 = &ra.funcs[1];
    for (unsigned s = 0; s < 8u; s++) {
        unsigned p = fra0->vec_loc[s];
        CHECK(p >= 8u && p <= 15u && ((fra0->scalar_vec_hw_mask >> p) & 1u) != 0u,
              "ra a64 scalar f64 slot %u not in d8..d15 (loc=%u, sc_mask=0x%llx)", s, p,
              (unsigned long long)fra0->scalar_vec_hw_mask);
    }
    CHECK(((fra0->scalar_vec_hw_mask >> fra0->vec_loc[8]) & 1u) == 0u, "v4f32 wrongly marked scalar");
    CHECK(((fra0->scalar_vec_hw_mask >> fra0->vec_loc[9]) & 1u) == 0u, "v2f32 wrongly marked scalar");
    for (unsigned s = 0; s < 5u; s++) {
        unsigned p = fra0->int_loc[s];
        CHECK(((fra1->used_hw_int_mask >> p) & 1u) == 0u, "ra IPRA overlap: f0 slot %u -> reg %u in f1 mask 0x%llx", s,
              p, (unsigned long long)fra1->used_hw_int_mask);
    }
    eir_jit_regalloc_free(&ra);
    eir_module_free(&mod);
    uint8_t mem[256] = { 0 };
    run_parity(&pay, off, mem, NULL, NULL);
    buf_free(&pay);
    mb_free(&mb);
}

static void check_regalloc_overflow_param_promotion(void) {
    ModB mb;
    mb_init(&mb);
    uint32_t s_v = mb_sig(&mb, NULL, 0, NULL, 0);
    EirType p14[14];
    for (unsigned i = 0; i < 14u; i++) {
        p14[i] = EIR_T_I64;
    }
    uint32_t s_p14 = mb_sig(&mb, p14, 14u, p14, 1u);
    FnB* entry = mb_fn(&mb, s_v, 1, 15, 0);
    unsigned args[14];
    for (unsigned i = 0; i < 14u; i++) {
        em_mov_imm_i(entry, EIR_T_I64, i, (int64_t)(100u + i * 7u));
        args[i] = i;
    }
    unsigned ret_dst = 14u;
    em_call_int_simple(entry, 1, &ret_dst, 1, args, 14u);
    em_store_abs(entry, EIR_T_I64, 14u, 0);
    em_ret_void(entry);

    // f1: 14 INT params; overflow params 12..13 are hot inside a loop while 0..11 are cold.
    FnB* f1 = mb_fn(&mb, s_p14, 4, 15, 0);
    em_mov_imm_i(f1, EIR_T_I64, 14, 0);
    em_br(f1, 1);
    em_brcmp_i(f1, EIR_T_I64, EIR_ICMP_SLT, 14, 4, 2, 3);
    for (unsigned rep = 0; rep < 3u; rep++) {
        em_val2_rr(f1, EIR_OP_ADD, EIR_T_I64, EIR_T_I64, 13, 13, 12);
    }
    em_val2_ri(f1, EIR_OP_ADD, EIR_T_I64, 14, 14, 1);
    em_br(f1, 1);
    for (unsigned p = 0; p < 12u; p++) {
        em_val2_rr(f1, EIR_OP_ADD, EIR_T_I64, EIR_T_I64, 13, 13, p);
    }
    unsigned ret_s = 13u;
    em_ret_regs(f1, &ret_s, 1u);

    Buf pay = mb_finish(&mb);
    EirModule mod;
    char err[256] = { 0 };
    CHECK(eir_module_parse(pay.data, pay.len, &mod, err, sizeof(err)) == 0, "ra overflow parse: %s", err);
    EirJitRegallocAbi x64_abi = { 12u, 12u, 0x1DDu, 0xFFFu, 0xFFFu, 0 };
    EirJitModuleRegalloc ra = { 0 };
    CHECK(eir_jit_compute_regalloc(&mod, &x64_abi, &ra) == 0 && ra.func_count == 2u, "ra overflow compute failed");
    const EirJitFuncRegalloc* fra1 = &ra.funcs[1];
    CHECK(fra1->int_loc[12] < 12u && fra1->int_loc[13] < 12u,
          "ra overflow params 12..13 not promoted (loc12=%u loc13=%u)", fra1->int_loc[12], fra1->int_loc[13]);
    unsigned evicted = 0;
    for (unsigned p = 0; p < 12u; p++) {
        if (fra1->int_loc[p] >= 12u) {
            evicted++;
        }
    }
    CHECK(evicted >= 2u, "ra overflow expected >= 2 cold params evicted, got %u", evicted);
    eir_jit_regalloc_free(&ra);
    eir_module_free(&mod);

    uint8_t mem[64] = { 0 };
    run_parity(&pay, 8, mem, NULL, NULL);
    buf_free(&pay);
    mb_free(&mb);
}

static Buf build_regalloc_downstream_payload(void) {
    ModB mb;
    mb_init(&mb);
    uint32_t s_v = mb_sig(&mb, NULL, 0, NULL, 0);
    EirType p1[1] = { EIR_T_I64 };
    uint32_t s_p1 = mb_sig(&mb, p1, 1u, p1, 1u);
    uint32_t c_hoist = mb_f64(&mb, 2.718281828459045);

    FnB* f0 = mb_fn(&mb, s_v, 4, 4, 5);
    for (unsigned s = 0; s < 4u; s++) {
        em_mov_imm_pool(f0, EIR_T_F64, s, mb_f64(&mb, 0.5 + (double)s));
    }
    em_mov_imm_i(f0, EIR_T_I64, 0, 0);
    em_mov_imm_i(f0, EIR_T_I64, 1, 0);
    em_br(f0, 1);
    em_brcmp_i(f0, EIR_T_I64, EIR_ICMP_SLT, 0, 4, 2, 3);
    buf_u8(&f0->ops, EIR_OP_CALL_MATH);
    buf_u8(&f0->ops, EIR_MATH_SIN);
    buf_u8(&f0->ops, EIR_T_F64);
    buf_u8(&f0->ops, 1);
    buf_slot(&f0->regs, 4);
    buf_slot(&f0->regs, 0);
    for (unsigned k = 0; k < 4u; k++) {
        em_mov_imm_pool(f0, EIR_T_F64, 4, c_hoist);
        em_store_abs(f0, EIR_T_F64, 4, 0x80u + k * 8u);
    }
    unsigned a1[1] = { 0 };
    unsigned r1[1] = { 1 };
    em_call_int_simple(f0, 1, r1, 1, a1, 1);
    em_val2_ri(f0, EIR_OP_ADD, EIR_T_I64, 0, 0, 1);
    em_br(f0, 1);
    for (unsigned s = 0; s < 4u; s++) {
        em_store_abs(f0, EIR_T_F64, s, s * 8u);
    }
    em_store_abs(f0, EIR_T_I64, 1, 32u);
    em_ret_void(f0);

    FnB* f1 = mb_fn(&mb, s_p1, 1, 2, 2);
    em_mov_imm_pool(f1, EIR_T_F64, 0, mb_f64(&mb, 1.0));
    buf_u8(&f1->ops, EIR_OP_CALL_MATH);
    buf_u8(&f1->ops, EIR_MATH_SIN);
    buf_u8(&f1->ops, EIR_T_F64);
    buf_u8(&f1->ops, 1);
    buf_slot(&f1->regs, 1);
    buf_slot(&f1->regs, 0);
    em_val2_ri(f1, EIR_OP_ADD, EIR_T_I64, 0, 0, 7);
    unsigned ret0 = 0;
    em_ret_regs(f1, &ret0, 1u);

    Buf pay = mb_finish(&mb);
    mb_free(&mb);
    return pay;
}

static void check_regalloc_downstream_passes(void) {
    Buf pay = build_regalloc_downstream_payload();
    EirModule mod;
    char err[256] = { 0 };
    CHECK(eir_module_parse(pay.data, pay.len, &mod, err, sizeof(err)) == 0, "ra downstream parse: %s", err);

    uint64_t a64_ci = ((UINT64_C(1) << 24) - 1u) & ~((UINT64_C(1) << 10) - 1u);
    uint64_t a64_vf = (UINT64_C(1) << 28) - 1u;
    uint64_t a64_vs = a64_vf & ~(UINT64_C(0xFF) << 8);
    EirJitRegallocAbi a64_abi = { 24u, 28u, a64_ci, a64_vs, a64_vf, 0 };
    EirJitModuleRegalloc ra_a64 = { 0 };
    CHECK(eir_jit_compute_regalloc(&mod, &a64_abi, &ra_a64) == 0, "ra downstream a64 compute");

    EirJitFuncLiveness lv = { 0 };
    CHECK(eir_jit_compute_call_liveness(&mod, 0, &ra_a64.funcs[0], 24u, 28u, &lv) == 0 && lv.count >= 1u,
          "ra downstream liveness");
    uint64_t d8_15_live = lv.calls[0].vec_mask & (UINT64_C(0xFF) << 8);
    CHECK(d8_15_live != 0u && (lv.calls[0].vec_mask & 0xFFu) == 0u,
          "liveness with ra did not remap live scalar vecs to d8..d15 (vec_mask=0x%llx)",
          (unsigned long long)lv.calls[0].vec_mask);
    eir_jit_func_liveness_free(&lv);

    EirJitIpraAbi ipra_a64_abi = { 24u, 28u, a64_ci, a64_vf, a64_vs, 0 };
    EirJitIpra ipra_a64 = { 0 };
    CHECK(eir_jit_compute_ipra(&mod, &ipra_a64_abi, &ra_a64, NULL, &ipra_a64) == 0, "ra downstream a64 ipra");
    CHECK((ipra_a64.funcs[1].vec_clobber & (UINT64_C(0xFF) << 8)) == (UINT64_C(0xFF) << 8),
          "ipra f1 vec_clobber missing d8..d15 (0x%llx)", (unsigned long long)ipra_a64.funcs[1].vec_clobber);
    CHECK((ipra_a64.funcs[1].vec_scalar_clobber & (UINT64_C(0xFF) << 8)) == 0u,
          "ipra f1 vec_scalar_clobber wrongly clobbered d8..d15 (0x%llx)",
          (unsigned long long)ipra_a64.funcs[1].vec_scalar_clobber);

    EirJitLicmAbi licm_a64_abi = { 24u, 28u, a64_ci, a64_vs, 1, 1, 0, 0, 0 };
    EirJitFuncLicm licm0 = { 0 };
    CHECK(eir_jit_compute_licm(&mod, 0, &licm_a64_abi, &ra_a64.funcs[0], &licm0) == 0, "ra downstream a64 licm");
    CHECK(licm0.fp_count >= 1u && licm0.fps[0].slot >= 8u && licm0.fps[0].slot <= 15u,
          "licm with ra did not pick free d8..d15 slot (fp_count=%u slot=%u)", licm0.fp_count,
          licm0.fp_count ? licm0.fps[0].slot : 99u);
    eir_jit_ipra_free(&ipra_a64);
    eir_jit_regalloc_free(&ra_a64);

    EirJitRegallocAbi x64_abi = { 12u, 12u, 0x1DDu, 0xFFFu, 0xFFFu, 0 };
    EirJitModuleRegalloc ra_x64 = { 0 };
    EirJitIpraAbi ipra_x64_abi = { 12u, 12u, 0x1DDu, 0xFFFu, 0xFFFu, 0 };
    EirJitIpra ipra_x64 = { 0 };
    CHECK(eir_jit_compute_regalloc(&mod, &x64_abi, &ra_x64) == 0, "ra downstream x64 compute");
    unsigned p0_loc = ra_x64.funcs[1].int_loc[0];
    CHECK(p0_loc < 12u && ((0x1DDu >> p0_loc) & 1u) == 0u, "x64 f1 param 0 not remapped to callee-saved (loc=%u)",
          p0_loc);
    CHECK(eir_jit_compute_ipra(&mod, &ipra_x64_abi, &ra_x64, NULL, &ipra_x64) == 0, "ra downstream x64 ipra");
    CHECK(((ipra_x64.funcs[1].int_clobber >> p0_loc) & 1u) != 0u,
          "ipra mark_remapped_param_defs missed remapped param reg %u (mask=0x%llx)", p0_loc,
          (unsigned long long)ipra_x64.funcs[1].int_clobber);
    eir_jit_ipra_free(&ipra_x64);
    eir_jit_regalloc_free(&ra_x64);
    eir_module_free(&mod);

    uint8_t mem[256] = { 0 };
    run_parity(&pay, 40, mem, NULL, NULL);
    buf_free(&pay);
}

static void check_regalloc_priority_preserve(void) {
    // 8x priority preservation: slots 12..13 with 3x uses must NOT evict slots 0..11 with 1x use.
    ModB mb;
    mb_init(&mb);
    uint32_t s_v = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* f0 = mb_fn(&mb, s_v, 1, 14, 0);
    for (unsigned s = 0; s < 14u; s++) {
        em_mov_imm_i(f0, EIR_T_I64, s, (int64_t)(s + 1u));
    }
    for (unsigned r = 0; r < 2u; r++) {
        em_val2_rr(f0, EIR_OP_ADD, EIR_T_I64, EIR_T_I64, 12, 12, 13);
    }
    for (unsigned s = 0; s < 14u; s++) {
        em_store_abs(f0, EIR_T_I64, s, s * 8u);
    }
    em_ret_void(f0);

    Buf pay = mb_finish(&mb);
    EirModule mod;
    char err[256] = { 0 };
    CHECK(eir_module_parse(pay.data, pay.len, &mod, err, sizeof(err)) == 0, "ra priority parse: %s", err);
    EirJitRegallocAbi x64_abi = { 12u, 12u, 0x1DDu, 0xFFFu, 0xFFFu, 0 };
    EirJitModuleRegalloc ra = { 0 };
    CHECK(eir_jit_compute_regalloc(&mod, &x64_abi, &ra) == 0, "ra priority compute");
    for (unsigned s = 0; s < 12u; s++) {
        CHECK(ra.funcs[0].int_loc[s] < 12u, "priority violated: slot %u evicted to %u", s, ra.funcs[0].int_loc[s]);
    }
    CHECK(ra.funcs[0].int_loc[12] >= 12u && ra.funcs[0].int_loc[13] >= 12u,
          "priority violated: 3x slot 12..13 promoted (%u, %u)", ra.funcs[0].int_loc[12], ra.funcs[0].int_loc[13]);
    eir_jit_regalloc_free(&ra);
    eir_module_free(&mod);
    buf_free(&pay);
    mb_free(&mb);
}

static void check_regalloc_icall_union(void) {
    // CALL_INDIRECT clobber union (merge_icall_clobbers): caller's live INT slots avoid union(f1, f2).
    ModB mb;
    mb_init(&mb);
    uint32_t s_v = mb_sig(&mb, NULL, 0, NULL, 0);
    FnB* c0 = mb_fn(&mb, s_v, 1, 5, 0);
    FnB* c1 = mb_fn(&mb, s_v, 1, 3, 0);
    FnB* c2 = mb_fn(&mb, s_v, 1, 6, 0);
    uint32_t ents[2] = { 1u, 2u };
    uint32_t tidx = mb_icall(&mb, s_v, ents, 2u);

    for (unsigned s = 0; s < 4u; s++) {
        em_mov_imm_i(c0, EIR_T_I64, s, (int64_t)(10u + s));
    }
    em_mov_imm_i(c0, EIR_T_I32, 4, 0);
    buf_u8(&c0->ops, EIR_OP_CALL_INDIRECT);
    buf_u8(&c0->ops, 0);
    buf_uleb(&c0->imms, tidx);
    buf_uleb(&c0->imms, s_v);
    buf_slot(&c0->regs, 4);
    for (unsigned s = 0; s < 4u; s++) {
        em_store_abs(c0, EIR_T_I64, s, s * 8u);
    }
    em_ret_void(c0);

    for (unsigned s = 0; s < 3u; s++) {
        em_mov_imm_i(c1, EIR_T_I64, s, (int64_t)(100u + s));
    }
    em_ret_void(c1);
    for (unsigned s = 0; s < 6u; s++) {
        em_mov_imm_i(c2, EIR_T_I64, s, (int64_t)(200u + s));
    }
    em_ret_void(c2);

    Buf pay = mb_finish(&mb);
    EirModule mod;
    char err[256] = { 0 };
    EirJitRegallocAbi x64_abi = { 12u, 12u, 0x1DDu, 0xFFFu, 0xFFFu, 0 };
    EirJitModuleRegalloc ra = { 0 };
    CHECK(eir_module_parse(pay.data, pay.len, &mod, err, sizeof(err)) == 0, "ra icall parse: %s", err);
    CHECK(eir_jit_compute_regalloc(&mod, &x64_abi, &ra) == 0 && ra.func_count == 3u, "ra icall compute");
    uint64_t union_clob = ra.funcs[1].used_hw_int_mask | ra.funcs[2].used_hw_int_mask;
    for (unsigned s = 0; s < 4u; s++) {
        unsigned p = ra.funcs[0].int_loc[s];
        CHECK(((union_clob >> p) & 1u) == 0u, "ra icall union ignored: c0 slot %u -> reg %u collides with 0x%llx", s, p,
              (unsigned long long)union_clob);
    }
    eir_jit_regalloc_free(&ra);
    eir_module_free(&mod);
    uint8_t mem[64] = { 0 };
    run_parity(&pay, 32, mem, NULL, NULL);
    buf_free(&pay);
    mb_free(&mb);
}

static void em_call_math_1(FnB* f, uint8_t callee, EirType ty, unsigned dst, unsigned src) {
    buf_u8(&f->ops, EIR_OP_CALL_MATH);
    buf_u8(&f->ops, callee);
    buf_u8(&f->ops, (uint8_t)ty);
    buf_u8(&f->ops, 1u);
    buf_slot(&f->regs, dst);
    buf_slot(&f->regs, src);
}

static void em_call_math_f64_1(FnB* f, uint8_t callee, unsigned dst, unsigned src) {
    em_call_math_1(f, callee, EIR_T_F64, dst, src);
}

static void em_call_math_f64_fmod_imm(FnB* f, unsigned dst, unsigned src, uint32_t pool_idx) {
    buf_u8(&f->ops, EIR_OP_CALL_MATH);
    buf_u8(&f->ops, EIR_MATH_FMOD);
    buf_u8(&f->ops, EIR_T_F64);
    buf_u8(&f->ops, (uint8_t)(2u | EIR_VAL_HAS_IMM));
    buf_u8(&f->ops, 0x02u);
    buf_slot(&f->regs, dst);
    buf_slot(&f->regs, src);
    buf_uleb(&f->imms, pool_idx);
}

static Buf build_inline_math_mod(void) {
    // f0: fmod(v0,-1.0) + sqrt(v1) + round(v0) in loop with hot FP const & 3 live INTs.
    // f1: fmod(v0, 2.0) (must stay a C-ABI call even with all inline caps).
    ModB mb;
    mb_init(&mb);
    uint32_t sv = mb_sig(&mb, NULL, 0, NULL, 0);
    uint32_t c_m1 = mb_f64(&mb, -1.0);
    uint32_t c_two = mb_f64(&mb, 2.0);
    uint32_t c_val = mb_f64(&mb, 3.25);
    uint32_t c_hot = mb_f64(&mb, 7.5);
    FnB* f0 = mb_fn(&mb, sv, 3, 2, 2);
    FnB* f1 = mb_fn(&mb, sv, 1, 0, 2);

    em_mov_imm_i(f0, EIR_T_I64, 0, 0);
    em_mov_imm_i(f0, EIR_T_I64, 1, 10);
    em_mov_imm_pool(f0, EIR_T_F64, 0, c_val);
    em_br(f0, 1);
    em_call_math_f64_fmod_imm(f0, 1, 0, c_m1);
    em_call_math_f64_1(f0, EIR_MATH_SQRT, 0, 1);
    em_call_math_f64_1(f0, EIR_MATH_ROUND, 1, 0);
    em_mov_imm_pool(f0, EIR_T_F64, 0, c_hot);
    em_val2_ri(f0, EIR_OP_ADD, EIR_T_I64, 0, 0, 1);
    em_brcmp_i(f0, EIR_T_I64, EIR_ICMP_SLT, 0, 10, 1, 2);
    em_ret_void(f0);

    em_mov_imm_pool(f1, EIR_T_F64, 0, c_val);
    em_call_math_f64_fmod_imm(f1, 1, 0, c_two);
    em_ret_void(f1);

    Buf pay = mb_finish(&mb);
    mb_free(&mb);
    return pay;
}

static void check_inlined_call_math_zero_clobber(void) {
    Buf pay = build_inline_math_mod();
    EirModule mod;
    char err[256] = { 0 };
    CHECK(eir_module_parse(pay.data, pay.len, &mod, err, sizeof(err)) == 0, "inline math parse: %s", err);

    uint8_t all_caps = EIR_JIT_MATH_INLINE_BASIC | EIR_JIT_MATH_INLINE_ROUND | EIR_JIT_MATH_INLINE_ROUND_AWAY
                       | EIR_JIT_MATH_INLINE_FMOD1;
    uint8_t x64_caps = EIR_JIT_MATH_INLINE_BASIC | EIR_JIT_MATH_INLINE_ROUND | EIR_JIT_MATH_INLINE_FMOD1;
    EirJitIpraAbi ip_on_abi = { 12u, 12u, 0x1DDu, 0xFFFu, 0xFFFu, all_caps };
    EirJitIpraAbi ip_no_rnd = { 12u, 12u, 0x1DDu, 0xFFFu, 0xFFFu, x64_caps };
    EirJitIpra ip_on = { 0 }, ip_nr = { 0 };
    CHECK(eir_jit_compute_ipra(&mod, &ip_on_abi, NULL, NULL, &ip_on) == 0
              && eir_jit_compute_ipra(&mod, &ip_no_rnd, NULL, NULL, &ip_nr) == 0,
          "ipra inline math compute");
    CHECK(ip_on.funcs[0].int_clobber == 0x3u && ip_on.funcs[0].vec_clobber == 0x3u
              && ip_on.funcs[1].int_clobber == 0x1DDu && ip_nr.funcs[0].int_clobber == 0x1DFu,
          "ipra inline math clobbers: on=(0x%llx,0x%llx) f1=0x%llx no_rnd=0x%llx",
          (unsigned long long)ip_on.funcs[0].int_clobber, (unsigned long long)ip_on.funcs[0].vec_clobber,
          (unsigned long long)ip_on.funcs[1].int_clobber, (unsigned long long)ip_nr.funcs[0].int_clobber);

    // LICM: with all_caps, f0 has 0 C calls so caller-saved FP const hoisting succeeds; with caps=0 it does not.
    EirJitLicmAbi l_on = { 12u, 12u, 0x1DDu, 0xFFFu, 0, 1, all_caps, 0, 0 };
    EirJitLicmAbi l_off = { 12u, 12u, 0x1DDu, 0xFFFu, 0, 1, 0, 0, 0 };
    EirJitFuncLicm fl_on = { 0 }, fl_off = { 0 };
    CHECK(eir_jit_compute_licm(&mod, 0, &l_on, NULL, &fl_on) == 0
              && eir_jit_compute_licm(&mod, 0, &l_off, NULL, &fl_off) == 0 && fl_on.fp_count >= 1u
              && fl_off.fp_count == 0u,
          "licm inline math hoisting: on=%u off=%u", fl_on.fp_count, fl_off.fp_count);

    // Regalloc: with all_caps, f0 has no C call so slots stay in wire order 0,1; with caps=0 they move to callee-saved.
    EirJitRegallocAbi ra_on_abi = { 12u, 12u, 0x1DDu, 0xFFFu, 0xFFFu, all_caps };
    EirJitRegallocAbi ra_off_abi = { 12u, 12u, 0x1DDu, 0xFFFu, 0xFFFu, 0 };
    EirJitModuleRegalloc ra_on = { 0 }, ra_off = { 0 };
    CHECK(eir_jit_compute_regalloc(&mod, &ra_on_abi, &ra_on) == 0
              && eir_jit_compute_regalloc(&mod, &ra_off_abi, &ra_off) == 0 && ra_on.funcs[0].int_loc[0] == 0u
              && ((0x1DDu >> ra_off.funcs[0].int_loc[0]) & 1u) == 0u,
          "regalloc inline math: on_loc0=%u off_loc0=%u", ra_on.funcs[0].int_loc[0], ra_off.funcs[0].int_loc[0]);

    eir_jit_regalloc_free(&ra_on);
    eir_jit_regalloc_free(&ra_off);
    eir_jit_ipra_free(&ip_on);
    eir_jit_ipra_free(&ip_nr);
    eir_module_free(&mod);
    buf_free(&pay);
}

static void test_phase3_regalloc(void) {
    printf("  Phase 3 ISA-specific JIT regalloc (x64 SysV, A64 d8..d15, IPRA coloring, overflow promo) ... ");
    fflush(stdout);
    check_regalloc_x64_callee_saved_and_spills();
    check_regalloc_a64_scalar_d8_d15_and_ipra();
    check_regalloc_overflow_param_promotion();
    check_regalloc_downstream_passes();
    check_regalloc_priority_preserve();
    check_regalloc_icall_union();
    check_inlined_call_math_zero_clobber();
    printf("ok\n");
}

#include "eir_x64_exp2_stub_test.h"
#include "eir_x64_narrow32_test.h"
#include "eir_x64_peepholes_test.h"
#include "eir_x64_retired_flags_test.h"
#include "eir_x64_sincos_stub_test.h"

static void em_icall_void(FnB* f, uint32_t tidx, uint32_t sig_idx, unsigned idx_slot) {
    buf_u8(&f->ops, EIR_OP_CALL_INDIRECT);
    buf_u8(&f->ops, 0);
    buf_uleb(&f->imms, tidx);
    buf_uleb(&f->imms, sig_idx);
    buf_slot(&f->regs, idx_slot);
}

static void test_icall_cg_dedup(void) {
    printf("  Call-graph icall edge dedup (regalloc + IPRA fallback) ... ");
    fflush(stdout);
    ModB mb;
    mb_init(&mb);
    uint32_t s_v = mb_sig(&mb, NULL, 0, NULL, 0);

    // 4 funcs: f0 (entry) calls f1 + t0 twice + t1 once; f1 calls t0 once; f2 & f3 are leaves.
    uint32_t t0_entries[16];
    for (unsigned i = 0; i < 16u; i++) {
        t0_entries[i] = (i & 1u) ? 3u : 2u;
    }
    uint32_t t0 = mb_icall(&mb, s_v, t0_entries, 16u);
    uint32_t t1_entries[4] = { 2u, 2u, 2u, 2u };
    uint32_t t1 = mb_icall(&mb, s_v, t1_entries, 4u);

    FnB* f0 = mb_fn(&mb, s_v, 1, 2, 0);
    em_mov_imm_i(f0, EIR_T_I32, 0, 0);
    em_call_int_simple(f0, 1u, NULL, 0, NULL, 0);
    em_icall_void(f0, t0, s_v, 0u);
    em_icall_void(f0, t0, s_v, 0u);
    em_icall_void(f0, t1, s_v, 0u);
    em_ret_void(f0);

    FnB* f1 = mb_fn(&mb, s_v, 1, 2, 0);
    em_mov_imm_i(f1, EIR_T_I32, 0, 0);
    em_icall_void(f1, t0, s_v, 0u);
    em_ret_void(f1);

    FnB* f2 = mb_fn(&mb, s_v, 1, 4, 0);
    em_mov_imm_i(f2, EIR_T_I32, 2, 11);
    em_ret_void(f2);

    FnB* f3 = mb_fn(&mb, s_v, 1, 4, 0);
    em_mov_imm_i(f3, EIR_T_I32, 3, 22);
    em_ret_void(f3);

    Buf pay = mb_finish(&mb);
    EirModule m;
    char err[128] = { 0 };
    CHECK(eir_module_parse(pay.data, pay.len, &m, err, sizeof(err)) == 0, "parse icall dedup mod: %s", err);

    EirJitRegallocAbi rabi = { 12u, 12u, 0x1DDu, 0xFFFu, 0xFFFu, 0 };
    EirJitModuleRegalloc ra = { 0 };
    CHECK(eir_jit_compute_regalloc(&m, &rabi, &ra) == 0, "regalloc icall dedup failed");
    CHECK(ra.cg_nodes != NULL && ra.cg_nodes[0].edge_count == 3u, "f0 expected 3 unique callees, got %u",
          ra.cg_nodes ? ra.cg_nodes[0].edge_count : 0u);
    CHECK(ra.cg_nodes != NULL && ra.cg_nodes[1].edge_count == 2u, "f1 expected 2 unique callees, got %u",
          ra.cg_nodes ? ra.cg_nodes[1].edge_count : 0u);
    eir_jit_regalloc_free(&ra);

    // Fallback IPRA path (ra == NULL) exercises add_icall_edges / add_call_edge dedup too.
    EirJitIpraAbi iabi = { 12u, 12u, 0x1DDu, 0xFFFu, 0xFFFu, 0 };
    EirJitIpra ipra = { 0 };
    CHECK(eir_jit_compute_ipra(&m, &iabi, NULL, NULL, &ipra) == 0, "IPRA fallback icall dedup failed");
    CHECK((ipra.funcs[1].int_clobber & ((UINT64_C(1) << 2) | (UINT64_C(1) << 3)))
              == ((UINT64_C(1) << 2) | (UINT64_C(1) << 3)),
          "f1 IPRA clobber missing f2/f3 via deduped icall");
    CHECK((ipra.funcs[0].int_clobber & ((UINT64_C(1) << 2) | (UINT64_C(1) << 3)))
              == ((UINT64_C(1) << 2) | (UINT64_C(1) << 3)),
          "f0 IPRA clobber missing f2/f3 via deduped icall");
    eir_jit_ipra_free(&ipra);

    eir_module_free(&m);
    buf_free(&pay);
    mb_free(&mb);
    printf("ok\n");
}

int main(void) {
    printf("test_eir_jit_x64:\n");
    test_high_slot_pressure();
    test_pcopy_cycles();
    test_multi_calls_and_live_masks();
    test_tail_call_deep();
    test_call_indirect();
    test_simd_lane_and_shuffle();
    test_ops_casts_and_math();
    test_call_runtime();
    test_ftz_daz();
    test_rz_rounding();
    test_hostile_and_security();
    test_host_parallel_for_x64();
    test_addr_wrap_memset0_probes_and_clean_traps();
    test_vec_splat_shifts_icmp_and_fp_select();
    test_phase1_vex_math_and_scalar_paths();
    test_phase2a_liveness_unit();
    test_phase2a_x64_ops_indexed_and_flags();
    test_phase3_ipra();
    test_phase3_licm();
    test_phase3_regalloc();
    test_icall_cg_dedup();
    test_retired_nnan_and_mem_inbounds_parity();
    test_x64_exp2_stub_parity_and_analyses();
    test_x64_sincos_stub_parity_and_analyses();
    test_x64_peepholes();
    test_x64_per_point_narrow32();

    if (g_failures > 0) {
        fprintf(stderr, "FAILED: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("All EIR x86-64 JIT tests passed.\n");
    return 0;
}
