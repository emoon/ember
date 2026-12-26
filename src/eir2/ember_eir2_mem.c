// ember_eir2_mem.c — guard-reserved 4 GiB flat-memory reservation (ADR 0006)
// shared by the EIR v2 reference interpreter and JIT runtime.

#include "ember_eir2_interp.h"

#include <stdio.h>
#include <string.h>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
/* On Win32, VirtualAlloc(MEM_COMMIT) charges the system commit limit eagerly.
 * Small reservations (unit tests <= 64 MiB) commit upfront; full 3.75 GiB
 * player reservations commit only the song's active spans via eir2_mem_commit(). */
#define EIR2_WIN32_EAGER_COMMIT_CAP ((uint64_t)64 << 20)
#else
#include <sys/mman.h>
#include <unistd.h>
#ifndef MAP_NORESERVE
#define MAP_NORESERVE 0
#endif
#endif

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int mem_fail(char* err, size_t errlen, const char* msg) {
    if (err && errlen) {
        snprintf(err, errlen, "%s", msg);
    }
    return -1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint64_t mem_page_size(void) {
#if defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return si.dwPageSize ? (uint64_t)si.dwPageSize : 4096u;
#else
    long pg = sysconf(_SC_PAGESIZE);
    return pg > 0 ? (uint64_t)pg : 4096u;
#endif
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint64_t mem_align_up(uint64_t val, uint64_t pg) {
    return (val + pg - 1u) & ~(pg - 1u);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint64_t mem_align_down(uint64_t val, uint64_t pg) {
    return val & ~(pg - 1u);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int mem_range_valid(const Eir2Mem* mem, uint64_t offset, uint64_t size) {
    if (!mem || !mem->base) {
        return 0;
    }
    return size <= mem->usable && offset <= mem->usable - size;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void mem_align_span(const Eir2Mem* mem, uint64_t offset, uint64_t size, uint64_t* out_lo, uint64_t* out_hi) {
    uint64_t pg = mem_page_size();
    uint64_t lo = mem_align_down(offset, pg);
    uint64_t hi = mem_align_up(offset + size, pg);
    if (hi > mem->usable) {
        hi = mem->usable;
    }
    *out_lo = lo;
    *out_hi = hi;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint8_t* mem_os_reserve(uint64_t total, uint64_t rw, char* err, size_t errlen) {
#if defined(_WIN32)
    void* raw = VirtualAlloc(NULL, (SIZE_T)total, MEM_RESERVE, PAGE_NOACCESS);
    if (!raw) {
        mem_fail(err, errlen, "VirtualAlloc flat-memory reservation failed");
        return NULL;
    }
    uint8_t* base = (uint8_t*)raw + EIR2_MEM_GUARD;
    if (rw > 0 && rw <= EIR2_WIN32_EAGER_COMMIT_CAP) {
        if (!VirtualAlloc(base, (SIZE_T)rw, MEM_COMMIT, PAGE_READWRITE)) {
            VirtualFree(raw, 0, MEM_RELEASE);
            mem_fail(err, errlen, "VirtualAlloc flat region RW commit failed");
            return NULL;
        }
    }
    return base;
#else
    void* raw = mmap(NULL, (size_t)total, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (raw == MAP_FAILED) {
        mem_fail(err, errlen, "mmap flat-memory reservation failed");
        return NULL;
    }
    uint8_t* base = (uint8_t*)raw + EIR2_MEM_GUARD;
    if (rw > 0 && mprotect(base, (size_t)rw, PROT_READ | PROT_WRITE) != 0) {
        munmap(raw, (size_t)total);
        mem_fail(err, errlen, "mprotect flat region RW failed");
        return NULL;
    }
    return base;
#endif
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir2_mem_reserve(Eir2Mem* mem, uint64_t usable, char* err, size_t errlen) {
    if (!mem) {
        return mem_fail(err, errlen, "NULL Eir2Mem pointer");
    }
    memset(mem, 0, sizeof(*mem));
    if (usable > EIR2_MEM_RESERVE) {
        if (err && errlen) {
            snprintf(err, errlen, "usable memory %llu exceeds 4 GiB reservation", (unsigned long long)usable);
        }
        return -1;
    }

    uint64_t pg = mem_page_size();
    uint64_t rw = mem_align_up(usable, pg);
    if (rw > EIR2_MEM_RESERVE) {
        rw = EIR2_MEM_RESERVE;
    }
    uint64_t guard_hi = mem_align_up(EIR2_MEM_GUARD + EIR2_MEM_MAX_ACCESS, pg);
    uint64_t total = EIR2_MEM_GUARD + EIR2_MEM_RESERVE + guard_hi;
    uint8_t* base = mem_os_reserve(total, rw, err, errlen);
    if (!base) {
        return -1;
    }

    mem->base = base;
    mem->usable = rw;
    mem->reserved = total;
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir2_mem_commit(Eir2Mem* mem, uint64_t offset, uint64_t size, char* err, size_t errlen) {
    if (!mem_range_valid(mem, offset, size)) {
        return mem_fail(err, errlen, "commit range exceeds usable flat memory");
    }
    if (size == 0) {
        return 0;
    }
#if defined(_WIN32)
    uint64_t lo = 0, hi = 0;
    mem_align_span(mem, offset, size, &lo, &hi);
    if (!VirtualAlloc(mem->base + lo, (SIZE_T)(hi - lo), MEM_COMMIT, PAGE_READWRITE)) {
        return mem_fail(err, errlen, "VirtualAlloc range commit failed");
    }
#else
    (void)err;
    (void)errlen;
#endif
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

int eir2_mem_reset(Eir2Mem* mem, uint64_t offset, uint64_t size) {
    if (!mem_range_valid(mem, offset, size)) {
        return -1;
    }
    if (size == 0) {
        return 0;
    }
    uint64_t lo = 0, hi = 0;
    mem_align_span(mem, offset, size, &lo, &hi);
#if defined(_WIN32)
    if (!VirtualFree(mem->base + lo, (SIZE_T)(hi - lo), MEM_DECOMMIT)) {
        return -1;
    }
    if (!VirtualAlloc(mem->base + lo, (SIZE_T)(hi - lo), MEM_COMMIT, PAGE_READWRITE)) {
        return -1;
    }
    return 0;
#else
    void* m = mmap(mem->base + lo, (size_t)(hi - lo), PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0);
    return (m == MAP_FAILED) ? -1 : 0;
#endif
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void eir2_mem_free(Eir2Mem* mem) {
    if (!mem) {
        return;
    }
    if (mem->base) {
#if defined(_WIN32)
        VirtualFree(mem->base - EIR2_MEM_GUARD, 0, MEM_RELEASE);
#else
        munmap(mem->base - EIR2_MEM_GUARD, (size_t)mem->reserved);
#endif
    }
    memset(mem, 0, sizeof(*mem));
}
