#pragma once

// ember_arena.h — lightweight chunked linear allocator (memory arena) with
// mark/reset scratch checkpoints. Pure C11, zero external dependencies.

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define EMBER_ARENA_DEFAULT_CHUNK (64u * 1024u)
#define EMBER_ARENA_ALIGN 16u

typedef struct EmberArenaChunk {
    struct EmberArenaChunk* next;
    size_t cap;
    size_t used;
} EmberArenaChunk;

typedef struct {
    EmberArenaChunk* head;
    EmberArenaChunk* cur;
    size_t default_cap;
} EmberArena;

typedef struct {
    EmberArenaChunk* chunk;
    size_t used;
} EmberArenaMark;

static inline size_t ember_arena_align_up(size_t n, size_t align) {
    return (n + (align - 1u)) & ~(align - 1u);
}

static inline size_t ember_arena_hdr_size(void) {
    return ember_arena_align_up(sizeof(EmberArenaChunk), EMBER_ARENA_ALIGN);
}

static inline uint8_t* ember_arena_chunk_data(EmberArenaChunk* ch) {
    return ((uint8_t*)ch) + ember_arena_hdr_size();
}

static inline void ember_arena_init(EmberArena* a, size_t default_cap) {
    a->head = NULL;
    a->cur = NULL;
    a->default_cap = default_cap ? default_cap : EMBER_ARENA_DEFAULT_CHUNK;
}

static inline void ember_arena_destroy(EmberArena* a) {
    EmberArenaChunk* ch = a->head;
    while (ch) {
        EmberArenaChunk* next = ch->next;
        free(ch);
        ch = next;
    }
    a->head = NULL;
    a->cur = NULL;
}

static inline EmberArenaMark ember_arena_mark(const EmberArena* a) {
    EmberArenaMark m;
    m.chunk = a->cur;
    m.used = a->cur ? a->cur->used : 0u;
    return m;
}

static inline void ember_arena_clear(EmberArena* a) {
    a->cur = a->head;
    if (a->cur) {
        a->cur->used = 0u;
    }
}

static inline void ember_arena_reset(EmberArena* a, EmberArenaMark mark) {
    if (mark.chunk) {
        mark.chunk->used = mark.used;
        a->cur = mark.chunk;
    } else {
        ember_arena_clear(a);
    }
}

static inline void* ember_arena_try_cur(EmberArenaChunk* ch, size_t req) {
    size_t off = ember_arena_align_up(ch->used, EMBER_ARENA_ALIGN);
    if (off > ch->cap || req > ch->cap - off) {
        return NULL;
    }
    ch->used = off + req;
    return ember_arena_chunk_data(ch) + off;
}

static inline void* ember_arena_try_reuse(EmberArena* a, size_t req) {
    if (!a->cur) {
        return NULL;
    }
    void* p = ember_arena_try_cur(a->cur, req);
    if (p) {
        return p;
    }
    while (a->cur->next) {
        a->cur = a->cur->next;
        a->cur->used = 0u;
        if (req <= a->cur->cap) {
            a->cur->used = req;
            return ember_arena_chunk_data(a->cur);
        }
    }
    return NULL;
}

static inline void* ember_arena_push_chunk(EmberArena* a, size_t req) {
    size_t hdr = ember_arena_hdr_size();
    size_t cap = a->default_cap ? a->default_cap : EMBER_ARENA_DEFAULT_CHUNK;
    if (cap < req) {
        cap = req;
    }
    if (cap > SIZE_MAX - hdr) {
        return NULL;
    }
    EmberArenaChunk* ch = (EmberArenaChunk*)malloc(hdr + cap);
    if (!ch) {
        return NULL;
    }
    ch->next = NULL;
    ch->cap = cap;
    ch->used = req;
    if (a->cur) {
        a->cur->next = ch;
    } else {
        a->head = ch;
    }
    a->cur = ch;
    return ember_arena_chunk_data(ch);
}

static inline void* ember_arena_alloc(EmberArena* a, size_t size) {
    size_t req = size ? size : 1u;
    size_t hdr = ember_arena_hdr_size();
    if (req > SIZE_MAX - hdr - EMBER_ARENA_ALIGN) {
        return NULL;
    }
    void* p = ember_arena_try_reuse(a, req);
    return p ? p : ember_arena_push_chunk(a, req);
}

static inline void* ember_arena_alloc_array(EmberArena* a, size_t count, size_t elem_size) {
    if (count != 0u && elem_size > SIZE_MAX / count) {
        return NULL;
    }
    return ember_arena_alloc(a, count * elem_size);
}

static inline void* ember_arena_calloc(EmberArena* a, size_t count, size_t elem_size) {
    if (count != 0u && elem_size > SIZE_MAX / count) {
        return NULL;
    }
    size_t total = count * elem_size;
    void* p = ember_arena_alloc(a, total);
    if (p && total > 0u) {
        memset(p, 0, total);
    }
    return p;
}

static inline void* ember_arena_try_extend_inplace(EmberArena* a, void* old_ptr, size_t old_bytes, size_t new_bytes) {
    if (!a->cur || !old_ptr) {
        return NULL;
    }
    if (old_bytes == 0u || new_bytes < old_bytes) {
        return NULL;
    }
    uint8_t* end = ember_arena_chunk_data(a->cur) + a->cur->used;
    if ((uint8_t*)old_ptr + old_bytes != end) {
        return NULL;
    }
    size_t delta = new_bytes - old_bytes;
    if (delta > a->cur->cap - a->cur->used) {
        return NULL;
    }
    a->cur->used += delta;
    return old_ptr;
}

static inline void* ember_arena_grow_array(EmberArena* a, void* old_ptr, size_t old_count, size_t old_cap,
                                           size_t new_cap, size_t elem_size) {
    if (new_cap != 0u && elem_size > SIZE_MAX / new_cap) {
        return NULL;
    }
    size_t new_bytes = new_cap * elem_size;
    void* inplace = ember_arena_try_extend_inplace(a, old_ptr, old_cap * elem_size, new_bytes);
    if (inplace) {
        return inplace;
    }
    void* p = ember_arena_alloc(a, new_bytes);
    if (p && old_ptr && old_count > 0u) {
        memcpy(p, old_ptr, old_count * elem_size);
    }
    return p;
}
