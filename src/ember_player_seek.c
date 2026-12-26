/*
 * ember_player_seek.c — Forward, in-window, and backward-reset seeking for
 * paced ring-buffered and linear EIR v2 songs (ADR 0009).
 */

#include "ember_player_state.h"

/* Wait with `state->mu` held until the active worker reaches `target_frame`,
 * exits, or is cancelled; clears `seek_target_frame` and returns with
 * `state->mu` still held. */
static i32 player_wait_for_seek_locked(EirPlayerState* state, u32 target_frame) {
    while (state->worker_active && state->committed_frames < target_frame && !player_is_cancelled_locked(state)) {
        ember_cond_wait(&state->cv_commit, &state->mu);
    }
    state->seek_target_frame = 0;
    ember_cond_broadcast(&state->cv_pace);
    if (player_is_cancelled_locked(state))
        return EIR_PLAYER_RC_CANCELLED;
    if (state->render_rc != 0)
        return state->render_rc;
    return (state->committed_frames >= target_frame) ? 0 : -1;
}

static void wait_linear_target(EirPlayerState* state, u32 target_frame) {
    while (eir_player_frames_available(state) < target_frame && !eir_player_is_done(state)
           && !player_is_cancelled(state)) {
        ember_sleep_ms(1u);
    }
}

/* Fast path for legacy linear songs (no ring eviction). */
static i32 seek_linear_ensure_started(EirPlayerState* state) {
    ember_mutex_lock(&state->mu);
    i32 rc = 0;
    if (state->user_cancelled) {
        rc = EIR_PLAYER_RC_CANCELLED;
    } else if (!state->worker_started && !ember_atomic_bool_load_acq(&state->render_done)) {
        rc = eir_player_spawn_worker_locked(state, 0, 0);
    }
    ember_mutex_unlock(&state->mu);
    return rc;
}

static i32 seek_linear_finish(EirPlayerState* state, u32 target_frame) {
    ember_mutex_lock(&state->mu);
    bool cancelled = player_is_cancelled_locked(state);
    int rc = state->render_rc;
    if (!cancelled)
        state->playback_read_frame = target_frame;
    ember_mutex_unlock(&state->mu);
    return cancelled ? EIR_PLAYER_RC_CANCELLED : rc;
}

static i32 seek_linear_song(EirPlayerState* state, u32 target_frame) {
    i32 start_rc = seek_linear_ensure_started(state);
    if (start_rc != 0)
        return start_rc;
    wait_linear_target(state, target_frame);
    return seek_linear_finish(state, target_frame);
}

static u32 seek_scope_margin(u32 min_ring) {
    return (min_ring > EIR_PLAYER_SEEK_SCOPE_MARGIN * 2u) ? EIR_PLAYER_SEEK_SCOPE_MARGIN : (min_ring / 4u);
}

static bool seek_has_render_state_locked(const EirPlayerState* state) {
    return state->worker_started || ember_atomic_bool_load_acq(&state->render_done);
}

static bool seek_target_resident_locked(const EirPlayerState* state, u32 target_frame, u32 min_ring) {
    if (!seek_has_render_state_locked(state) || state->render_rc != 0 || target_frame > state->committed_frames)
        return false;
    u32 win_lo = eir_player_ring_win_lo_locked(state, state->committed_frames, min_ring);
    /* Require trailing scope margin when the ring has already wrapped so live
     * playhead scopes at target_frame remain complete after an in-window seek. */
    uint64_t safe_lo = (win_lo > 0) ? ((uint64_t)win_lo + seek_scope_margin(min_ring)) : 0u;
    return (uint64_t)target_frame >= safe_lo;
}

/* Case 1: Target is already resident inside the current ring window.
 * Preserves `state->mu` lock ownership on return. */
static bool seek_in_ring_window_locked(EirPlayerState* state, u32 target_frame, u32 min_ring, i32* out_rc) {
    if (!seek_target_resident_locked(state, target_frame, min_ring))
        return false;
    if (player_is_cancelled_locked(state)) {
        *out_rc = EIR_PLAYER_RC_CANCELLED;
        return true;
    }
    state->playback_read_frame = target_frame;
    state->seek_target_frame = 0;
    ember_cond_broadcast(&state->cv_pace);
    *out_rc = 0;
    return true;
}

/* Case 2: Forward seek ahead of the committed frontier while worker runs.
 * Preserves `state->mu` lock ownership on return. */
static bool seek_forward_active_locked(EirPlayerState* state, u32 target_frame, i32* out_rc) {
    if (!state->worker_started || !state->worker_active || state->render_rc != 0)
        return false;
    if (target_frame <= state->committed_frames)
        return false;
    state->playback_read_frame = target_frame;
    state->seek_target_frame = target_frame;
    ember_cond_broadcast(&state->cv_pace);
    *out_rc = player_wait_for_seek_locked(state, target_frame);
    return true;
}

/* Stop and join any active worker for an internal seek reset without setting
 * `user_cancelled`. Called and returns with `state->mu` held. */
static void player_stop_worker_for_seek_locked(EirPlayerState* state) {
    if (!state->worker_started)
        return;
    ember_volatile_int_store_rel(&state->cancel_requested, 1);
    ember_cond_broadcast(&state->cv_pace);
    ember_cond_broadcast(&state->cv_commit);
    eir_player_join_worker_locked(state);
}

/* Case 3: Target is outside the ring window (backward seek) or worker is
 * not running — stop worker, quiesce committed state, serialize memory
 * reset + PDAT/gm.dls re-seed under `state->mu`, and run HOST_COMMIT unpaced
 * from frame 0 to target_frame. Preserves `state->mu` lock ownership. */
static i32 seek_reset_and_fast_forward_locked(EirPlayerState* state, u32 target_frame) {
    player_stop_worker_for_seek_locked(state);
    if (state->user_cancelled)
        return EIR_PLAYER_RC_CANCELLED;

    state->committed_frames = 0;
    ember_atomic_u32_store_rel(&state->committed_atomic, 0);
    ember_atomic_bool_store_rel(&state->render_done, false);
    if (eir_player_reset_and_seed_memory(state, /*zero_pages=*/1) != 0)
        return -1;
    i32 spawn_rc = eir_player_spawn_worker_locked(state, target_frame, target_frame);
    if (spawn_rc != 0)
        return spawn_rc;
    return player_wait_for_seek_locked(state, target_frame);
}

static i32 seek_dispatch_locked(EirPlayerState* state, u32 target_frame, u32 min_ring) {
    if (state->user_cancelled)
        return EIR_PLAYER_RC_CANCELLED;
    i32 rc = 0;
    if (seek_in_ring_window_locked(state, target_frame, min_ring, &rc))
        return rc;
    if (seek_forward_active_locked(state, target_frame, &rc))
        return rc;
    return seek_reset_and_fast_forward_locked(state, target_frame);
}

i32 eir_player_seek(EirPlayerState* state, u32 target_frame) {
    if (!player_has_song(state) || target_frame > state->song->meta.total_samples)
        return -1;
    uint32_t min_ring = player_min_ring_frames(state);
    if (!state->uses_host_commit && min_ring == 0)
        return seek_linear_song(state, target_frame);

    ember_mutex_lock(&state->mu);
    i32 rc = seek_dispatch_locked(state, target_frame, min_ring);
    ember_mutex_unlock(&state->mu);
    return rc;
}
