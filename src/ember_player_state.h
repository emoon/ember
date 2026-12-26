// ember_player_state.h — Private shared state and internal declarations across
// ember_player_eir.c, ember_player_ring.c, and ember_player_seek.c.

#ifndef EMBER_PLAYER_STATE_H
#define EMBER_PLAYER_STATE_H

#include "ember_gmdls.h"
#include "ember_platform.h"
#include "ember_player_backend.h"
#include "ember_song_internal.h"
#include <ember/ember.h>

#include <stdbool.h>
#include <stdint.h>

#define EIR_PLAYER_PROG_TOP EMBER_PROG_TOP
#define EIR_PLAYER_ALLOCA_ARENA (1u << 20)
// Margin kept behind an in-window seek target so trailing scope windows stay resident.
#define EIR_PLAYER_SEEK_SCOPE_MARGIN 4096u
// Initial in-flight chunk estimate covering up to 2048-frame chunked wrappers.
#define EIR_PLAYER_DEFAULT_COMMIT_MARGIN 2048u

struct EmPlayer {
    const EmSong* song;
    EirBackendState backend;

    uint8_t* mem;
    uint64_t mem_size;
    uint64_t commit_low_end; // active guest span [0, commit_low_end) committed on Win32

    // Background render thread & HOST_COMMIT pacing state.
    EmberThread worker;
    bool worker_started;     // guarded by state->mu
    bool caller_running;     // guarded by state->mu; true during synchronous ember_player_run()
    uint64_t caller_run_gen; // guarded by state->mu; incremented on each synchronous run entry
    bool has_run;            // guarded by state->mu; true once any run/start has executed
    bool user_cancelled; // guarded by state->mu; distinguishes external cancel from seek stop
    EmberAtomicBool render_done;
    volatile int cancel_requested;
    int render_rc;

    EmberMutex mu;
    EmberCond cv_pace;   // consumer -> worker: read cursor moved, seek, or cancel
    EmberCond cv_commit; // worker -> consumer: committed frames moved or done
    uint32_t committed_frames;
    EmberAtomicU32 committed_atomic;
    uint32_t playback_read_frame;
    uint32_t seek_target_frame;
    uint32_t lead_frames;
    uint32_t max_commit_frames;
    int worker_active;
    int worker_paused;

    // Cached header layout for cross-thread reads.
    uint32_t output_va;
    uint32_t cursor_va;
    uint32_t master_ring_frames;
    uint32_t scope_ring_frames;
    int uses_host_commit;

    // External gm.dls sample bank status & cached programmatic injection.
    EmberAtomicU32 gmdls_status;
    uint8_t* gmdls_injected;
    uint32_t gmdls_injected_size;
};

static inline uint32_t u32_min(uint32_t a, uint32_t b) {
    return (a < b) ? a : b;
}

static inline uint32_t u32_max(uint32_t a, uint32_t b) {
    return (a > b) ? a : b;
}

static inline bool prog_range_valid(uint64_t base, uint64_t size) {
    return size <= EIR_PLAYER_PROG_TOP && base <= EIR_PLAYER_PROG_TOP - size;
}

static inline bool player_is_cancelled(const EmPlayer* state) {
    return ember_volatile_int_load_acq(&state->cancel_requested) != 0;
}

static inline bool player_is_cancelled_locked(const EmPlayer* state) {
    return state->user_cancelled || player_is_cancelled(state);
}

static inline bool player_has_song(const EmPlayer* state) {
    return state != NULL && state->song != NULL;
}

static inline uint32_t player_min_ring_frames(const EmPlayer* state) {
    uint32_t r = state->master_ring_frames;
    uint32_t s = state->scope_ring_frames;
    if (s == 0)
        return r;
    return (r == 0 || s < r) ? s : r;
}

// Ring readback helper (ember_player_ring.c).
uint32_t ember_player_ring_win_lo_locked(const EmPlayer* state, uint32_t available, uint32_t ring);

// Lifecycle & memory helpers (ember_player_eir.c).
int ember_player_reset_and_seed_memory(EmPlayer* state, int zero_pages);
int32_t ember_player_spawn_worker_locked(EmPlayer* state, uint32_t initial_read_frame, uint32_t seek_target);
void ember_player_join_worker_locked(EmPlayer* state);

#endif // EMBER_PLAYER_STATE_H
