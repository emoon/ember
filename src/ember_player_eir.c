/*
 * ember_player_eir.c — Ember player backed by EIR v2 (JIT + C interpreter)
 *
 * Manages guest flat-memory lifecycle, external gm.dls seeding (ADR 0007),
 * HOST_COMMIT(frames) paced streaming and cooperative cancellation (ADR 0009),
 * and full-song draining. Execution glue lives in ember_player_backend.c,
 * modulo ring readback & scopes in ember_player_ring.c, and seeking in
 * ember_player_seek.c.
 */

#include "ember_format.h"
#include "ember_player_state.h"
#include "ember_player_validate.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Ring-pacing & guest-memory helpers ---- */

static uint32_t player_initial_commit_margin(const EirPlayerState* state) {
    uint32_t min_ring = player_min_ring_frames(state);
    if (min_ring == 0)
        return 0;
    uint32_t half = u32_max(min_ring / 2u, 1u);
    return u32_min(half, EIR_PLAYER_DEFAULT_COMMIT_MARGIN);
}

static uint32_t player_clamp_lead_frames(const EirPlayerState* state, uint32_t desired) {
    uint32_t min_ring = player_min_ring_frames(state);
    uint32_t sr = state->song->meta.sample_rate ? state->song->meta.sample_rate : 44100u;
    if (desired == 0)
        desired = sr + (sr / 2u); /* ~1.5 s default target */
    if (min_ring == 0)
        return desired;
    /* Keep at least 25% of the smallest ring (or 50% for tiny test rings <16k)
     * as trailing history behind playback_read_frame for scopes + in-flight chunk. */
    uint32_t cap = (min_ring >= 16384u) ? (min_ring - (min_ring / 4u)) : (min_ring / 2u);
    return u32_min(desired, u32_max(cap, 1u));
}

static uint64_t u64_max(uint64_t a, uint64_t b) {
    return (a > b) ? a : b;
}

static uint64_t player_song_commit_end(const Ember_Song* song) {
    uint64_t end = 0;
    if (song->eir_flat_region_size)
        end = u64_max(end, (uint64_t)song->eir_flat_base_va + song->eir_flat_region_size);
    if (song->player_data && song->player_data_size)
        end = u64_max(end, (uint64_t)song->player_data_base_va + song->player_data_size);
    uint64_t frame_bytes = (uint64_t)song->meta.num_channels * song->meta.output_sample_size;
    uint64_t out_frames
        = song->eir_master_ring_frames ? (uint64_t)song->eir_master_ring_frames : (uint64_t)song->meta.total_samples;
    if (song->eir_output_va)
        end = u64_max(end, (uint64_t)song->eir_output_va + out_frames * frame_bytes);
    if (song->eir_scope_channel_count)
        end = u64_max(end, (uint64_t)song->eir_scope_base_va
                               + (uint64_t)song->eir_scope_channel_count * song->eir_scope_channel_stride);
    if (song->eir_gmdls_va && song->eir_gmdls_size)
        end = u64_max(end, (uint64_t)song->eir_gmdls_va + song->eir_gmdls_size);
    if (song->eir_initial_esp)
        end = u64_max(end, (uint64_t)song->eir_initial_esp + 65536u);
    if (song->eir_cursor_va && (uint64_t)song->eir_cursor_va + 4u <= EIR_PLAYER_PROG_TOP)
        end = u64_max(end, (uint64_t)song->eir_cursor_va + 4u);
    if (song->meta.va_buf_ofs && prog_range_valid(song->meta.va_buf_ofs, 4u))
        end = u64_max(end, (uint64_t)song->meta.va_buf_ofs + 4u);
    return (end > EIR_PLAYER_PROG_TOP) ? EIR_PLAYER_PROG_TOP : end;
}

static int player_commit_song_memory(EirPlayerState* state) {
    char err[256] = { 0 };
    if (eir2_mem_commit(&state->backend.flat_mem, 0, state->commit_low_end, err, sizeof(err)) != 0
        || eir2_mem_commit(&state->backend.flat_mem, EIR_PLAYER_PROG_TOP, EIR_PLAYER_ALLOCA_ARENA, err, sizeof(err))
               != 0) {
        ember_logf(EMBER_LOG_ERROR, "eir_player: flat memory commit failed (%s)", err);
        return -1;
    }
    return 0;
}

static int player_remap_zero_pages(EirPlayerState* state) {
    /* O(1) anonymous reset over active guest memory: releases dirty pages
     * back to the OS as lazy zeros while leaving both guard bands intact
     * (ADR 0006 §4, ADR 0009). */
#if defined(_WIN32)
    int rc = eir2_mem_reset(&state->backend.flat_mem, 0, state->commit_low_end);
    if (rc == 0)
        rc = eir2_mem_reset(&state->backend.flat_mem, EIR_PLAYER_PROG_TOP, EIR_PLAYER_ALLOCA_ARENA);
#else
    int rc = eir2_mem_reset(&state->backend.flat_mem, 0, state->backend.mem_usable);
#endif
    if (rc != 0) {
        ember_logf(EMBER_LOG_ERROR, "eir_player: flat memory reset failed");
        return -1;
    }
    return 0;
}

static int player_seed_gmdls(EirPlayerState* state) {
    Ember_Song* song = state->song;
    int has_cached = (state->gmdls_injected != NULL && song->eir_gmdls_va != 0);
    if (has_cached && state->gmdls_injected_size == song->eir_gmdls_size) {
        memcpy(state->mem + song->eir_gmdls_va, state->gmdls_injected, state->gmdls_injected_size);
        state->gmdls_status = Ember_GmdlsStatus_Loaded;
        return 0;
    }
    if (ember_gmdls_load_for_song(song, NULL, state->mem, EIR_PLAYER_PROG_TOP, "eir_player", &state->gmdls_status)
        != 0) {
        return -1;
    }
    /* Cache file-loaded gm.dls so backward seeks re-seed via memcpy without disk I/O. */
    if (state->gmdls_status == Ember_GmdlsStatus_Loaded && song->eir_gmdls_va != 0 && song->eir_gmdls_size != 0) {
        uint8_t* copy = (uint8_t*)malloc(song->eir_gmdls_size);
        if (copy) {
            memcpy(copy, state->mem + song->eir_gmdls_va, song->eir_gmdls_size);
            free(state->gmdls_injected);
            state->gmdls_injected = copy;
            state->gmdls_injected_size = song->eir_gmdls_size;
        }
    }
    return 0;
}

int eir_player_reset_and_seed_memory(EirPlayerState* state, int zero_pages) {
    Ember_Song* song = state->song;
    if (zero_pages && player_remap_zero_pages(state) != 0)
        return -1;

    /* Seed PDAT and buf_ofs BEFORE injecting gm.dls so PDAT cannot clobber it. */
    if (song->player_data && song->player_data_size)
        memcpy(state->mem + song->player_data_base_va, song->player_data, song->player_data_size);
    if (song->meta.va_buf_ofs && prog_range_valid(song->meta.va_buf_ofs, 4u)) {
        uint32_t buf_va = song->meta.va_buf_ofs + 4u;
        memcpy(state->mem + song->meta.va_buf_ofs, &buf_va, 4);
    }
    return player_seed_gmdls(state);
}

/* ---- HOST_COMMIT runtime callback (ADR 0009) ---- */

static uint32_t player_effective_lead_locked(const EirPlayerState* state) {
    uint32_t lead = state->lead_frames;
    if (lead == 0)
        return 0;
    uint32_t min_ring = player_min_ring_frames(state);
    if (min_ring == 0)
        return lead;
    /* Keep ahead + max_commit_frames <= min_ring so the next in-flight chunk
     * cannot lap and overwrite unread frames at playback_read_frame. */
    uint32_t lap_limit = (state->max_commit_frames < min_ring) ? (min_ring - state->max_commit_frames) : 1u;
    return u32_min(lead, u32_max(lap_limit, 1u));
}

static bool player_should_pace_locked(const EirPlayerState* state, uint32_t total) {
    if (state->committed_frames < state->seek_target_frame)
        return false; /* unpaced fast-forward during seek */
    if (total > 0 && state->committed_frames >= total)
        return false; /* song complete */
    uint32_t eff_lead = player_effective_lead_locked(state);
    if (eff_lead == 0)
        return false;
    uint32_t read_pos = state->playback_read_frame;
    uint32_t ahead = (state->committed_frames > read_pos) ? (state->committed_frames - read_pos) : 0u;
    return ahead >= eff_lead;
}

static bool player_wait_pacing_locked(EirPlayerState* state, uint32_t total) {
    bool cancelled = player_is_cancelled(state);
    while (!cancelled && player_should_pace_locked(state, total)) {
        state->worker_paused = 1;
        ember_cond_wait(&state->cv_pace, &state->mu);
        state->worker_paused = 0;
        cancelled = player_is_cancelled(state);
    }
    return cancelled;
}

static int player_commit_frames_locked(EirPlayerState* state, uint32_t frames, uint32_t total) {
    uint64_t next = (uint64_t)state->committed_frames + frames;
    if (next > UINT32_MAX || (total > 0 && next > (uint64_t)total))
        return -1;
    uint32_t min_ring = player_min_ring_frames(state);
    if (min_ring > 0 && frames > min_ring)
        return -1;
    state->max_commit_frames = u32_max(state->max_commit_frames, frames);
    state->committed_frames = (uint32_t)next;
    ember_atomic_u32_store_rel(&state->committed_atomic, state->committed_frames);
    ember_cond_broadcast(&state->cv_commit);
    return 0;
}

static int player_host_commit_cb(void* ud, int32_t frames, int32_t* out_cancelled) {
    EirPlayerState* state = (EirPlayerState*)ud;
    if (!state || !out_cancelled)
        return -1;
    if (frames < 0 || (uint32_t)frames > EIR2_MAX_HOST_COMMIT_FRAMES)
        return -1;

    uint32_t total = state->song->meta.total_samples;
    ember_mutex_lock(&state->mu);
    if (player_commit_frames_locked(state, (uint32_t)frames, total) != 0) {
        ember_mutex_unlock(&state->mu);
        return -1;
    }
    bool cancelled = player_wait_pacing_locked(state, total);
    ember_mutex_unlock(&state->mu);

    *out_cancelled = cancelled ? 1 : 0;
    return 0;
}

/* ---- Player creation & gm.dls injection ---- */

static void player_init_header_fields(EirPlayerState* state, Ember_Song* song) {
    state->song = song;
    state->output_va = song->eir_output_va;
    state->cursor_va = song->eir_cursor_va;
    state->frame_bytes = song->meta.num_channels * song->meta.output_sample_size;
    state->master_ring_frames = song->eir_master_ring_frames;
    state->scope_ring_frames = song->eir_scope_ring_frames;
    state->uses_host_commit = (song->eir_flags & EMBER_EIR_FLAG_HOST_COMMIT) != 0;
    state->mem_size = (uint64_t)EIR_PLAYER_PROG_TOP + EIR_PLAYER_ALLOCA_ARENA;
    state->commit_low_end = player_song_commit_end(song);
}

static void player_init_sync(EirPlayerState* state) {
    ember_mutex_init(&state->mu);
    ember_cond_init(&state->cv_pace);
    ember_cond_init(&state->cv_commit);
}

static void player_destroy_sync(EirPlayerState* state) {
    ember_cond_destroy(&state->cv_commit);
    ember_cond_destroy(&state->cv_pace);
    ember_mutex_destroy(&state->mu);
}

static bool player_is_paced_mode(const EirPlayerState* state) {
    return state->uses_host_commit || state->master_ring_frames > 0 || state->scope_ring_frames > 0;
}

EirPlayerState* eir_player_create(Ember_Song* song) {
    if (!eir_player_validate_song(song))
        return NULL;

    EirPlayerState* state = (EirPlayerState*)calloc(1, sizeof(EirPlayerState));
    if (!state)
        return NULL;
    player_init_header_fields(state, song);
    player_init_sync(state);

    const char* engine_env = getenv("EMBER_EIR_ENGINE");
    EirBackendInitArgs init_args = {
        .eir_data = song->eir_data,
        .eir_size = song->eir_size,
        .mem_size = state->mem_size,
        .force_interp = (engine_env && strcmp(engine_env, "interp") == 0),
        .master_ring = state->master_ring_frames,
        .scope_ring = state->scope_ring_frames,
        .uses_host_commit = state->uses_host_commit,
    };
    if (eir_backend_init(&state->backend, &init_args) != 0)
        goto fail;
    state->mem = state->backend.mem;

    if (player_commit_song_memory(state) != 0)
        goto fail;

    if (eir_player_reset_and_seed_memory(state, /*zero_pages=*/0) != 0)
        goto fail;

    if (player_is_paced_mode(state)) {
        state->lead_frames = player_clamp_lead_frames(state, 0);
        state->max_commit_frames = player_initial_commit_margin(state);
    }
    return state;

fail:
    eir_backend_cleanup(&state->backend);
    player_destroy_sync(state);
    free(state);
    return NULL;
}

static bool player_can_inject_gmdls_locked(const EirPlayerState* state) {
    return player_has_song(state) && state->mem != NULL && !state->worker_started;
}

static void player_clear_gmdls(EirPlayerState* state) {
    Ember_Song* song = state->song;
    free(state->gmdls_injected);
    state->gmdls_injected = NULL;
    state->gmdls_injected_size = 0;
    memset(state->mem + song->eir_gmdls_va, 0, song->eir_gmdls_size);
    state->gmdls_status = Ember_GmdlsStatus_Invalid;
}

static i32 player_install_gmdls_locked(EirPlayerState* state, const u8* data, u32 size) {
    Ember_Song* song = state->song;
    if (!data || size != song->eir_gmdls_size) {
        player_clear_gmdls(state);
        return -1;
    }
    uint8_t* copy = (uint8_t*)malloc(size);
    if (!copy)
        return -1;
    memcpy(copy, data, size);
    free(state->gmdls_injected);
    state->gmdls_injected = copy;
    state->gmdls_injected_size = size;
    memcpy(state->mem + song->eir_gmdls_va, data, size);
    state->gmdls_status = Ember_GmdlsStatus_Loaded;
    return 0;
}

i32 eir_player_set_gmdls_data(EirPlayerState* state, const u8* data, u32 size) {
    if (!state)
        return -1;
    ember_mutex_lock(&state->mu);
    if (!player_can_inject_gmdls_locked(state)) {
        ember_mutex_unlock(&state->mu);
        return -1;
    }
    Ember_Song* song = state->song;
    i32 rc = 0;
    if (song->eir_gmdls_va != 0 && song->eir_gmdls_size != 0)
        rc = player_install_gmdls_locked(state, data, size);
    ember_mutex_unlock(&state->mu);
    return rc;
}

/* ---- Background render thread & lifecycle ---- */

static EMBER_THREAD_RET eir_render_thread_func(void* arg) {
    EirPlayerState* state = (EirPlayerState*)arg;
    EirBackendExecArgs args = {
        .mem = state->mem,
        .mem_size = state->mem_size,
        .prog_top = EIR_PLAYER_PROG_TOP,
        .cancel_flag = &state->cancel_requested,
        .uses_host_commit = state->uses_host_commit,
        .runtime_ud = state,
        .host_commit_cb = player_host_commit_cb,
    };
    int rc = eir_backend_exec(&state->backend, &args);

    ember_mutex_lock(&state->mu);
    state->render_rc = rc;
    state->worker_paused = 0;
    state->worker_active = 0;
    ember_atomic_bool_store_rel(&state->render_done, true);
    ember_cond_broadcast(&state->cv_commit);
    ember_mutex_unlock(&state->mu);
    EMBER_THREAD_RETURN();
}

/* Spawn the background worker with `state->mu` held. Preserves any external
 * eir_player_cancel() request instead of silently clearing cancel_requested. */
i32 eir_player_spawn_worker_locked(EirPlayerState* state, uint32_t initial_read_frame, uint32_t seek_target) {
    if (state->user_cancelled)
        return EIR_PLAYER_RC_CANCELLED;
    uint32_t cursor_va = state->cursor_va;
    uint32_t output_va = state->output_va;
    if ((uint64_t)cursor_va + 4u > EIR_PLAYER_PROG_TOP && (uint64_t)cursor_va < state->mem_size) {
        ember_logf(EMBER_LOG_ERROR, "eir_player: cursor_va 0x%x overlaps private alloca arena", cursor_va);
        return -1;
    }
    /* VAs >= mem_size land in the PROT_NONE guard band (ADR 0006 §4, test_eir_player_guard). */
    memcpy(state->mem + (uint64_t)cursor_va, &output_va, 4);

    state->committed_frames = 0;
    ember_atomic_u32_store_rel(&state->committed_atomic, 0);
    state->playback_read_frame = initial_read_frame;
    state->seek_target_frame = seek_target;
    state->max_commit_frames = u32_max(state->max_commit_frames, player_initial_commit_margin(state));
    ember_atomic_bool_store_rel(&state->render_done, false);
    ember_volatile_int_store_rel(&state->cancel_requested, 0);
    state->render_rc = 0;
    state->worker_paused = 0;
    state->worker_active = 1;

    if (ember_thread_create(&state->worker, eir_render_thread_func, state) != 0) {
        state->worker_active = 0;
        ember_logf(EMBER_LOG_ERROR, "eir_player: worker thread creation failed");
        return -1;
    }
    state->worker_started = true;
    return 0;
}

i32 eir_player_start(EirPlayerState* state) {
    if (!state)
        return -1;
    ember_mutex_lock(&state->mu);
    if (state->worker_started) {
        ember_mutex_unlock(&state->mu);
        ember_logf(EMBER_LOG_ERROR, "eir_player: worker already started");
        return -1;
    }
    ember_logf(EMBER_LOG_INFO, "eir_player: memory setup done (output=0x%x, cursor=0x%x)", state->output_va,
               state->cursor_va);
    i32 rc = eir_player_spawn_worker_locked(state, 0, 0);
    ember_mutex_unlock(&state->mu);
    return rc;
}

bool eir_player_is_done(EirPlayerState* state) {
    if (!state)
        return false;
    return ember_atomic_bool_load_acq(&state->render_done);
}

void eir_player_join_worker_locked(EirPlayerState* state) {
    if (!state->worker_started)
        return;
    EmberThread worker = state->worker;
    ember_mutex_unlock(&state->mu);

    ember_thread_join(worker);

    ember_mutex_lock(&state->mu);
    state->worker_started = false;
}

void eir_player_join(EirPlayerState* state) {
    if (!state)
        return;
    ember_mutex_lock(&state->mu);
    eir_player_join_worker_locked(state);
    ember_mutex_unlock(&state->mu);
}

/* ---- Full-song draining, pacing getters & teardown ---- */

static i32 render_all_linear(EirPlayerState* state, f32* output, u32 total_frames) {
    i32 start_rc = eir_player_start(state);
    if (start_rc != 0)
        return start_rc;
    eir_player_join(state);
    if (state->render_rc != 0)
        return state->render_rc;
    u32 frames_read = eir_player_read(state, 0, total_frames, output);
    ember_logf(EMBER_LOG_INFO, "eir_player: render complete (%u frames, %s)", frames_read,
               state->song->meta.output_sample_size == 2 ? "int16" : "float32");
    return (frames_read == total_frames) ? 0 : -1;
}

static u32 render_all_chunk_frames(const EirPlayerState* state) {
    u32 chunk = 4096u;
    if (state->master_ring_frames == 0)
        return chunk;
    u32 half = u32_max(state->master_ring_frames / 2u, 1u);
    return u32_min(chunk, half);
}

static bool render_all_wait_avail(EirPlayerState* state, u32 pos, u32* out_avail) {
    ember_mutex_lock(&state->mu);
    while (state->worker_active && state->committed_frames <= pos && !player_is_cancelled(state)) {
        ember_cond_wait(&state->cv_commit, &state->mu);
    }
    *out_avail = state->committed_frames;
    bool cancelled = player_is_cancelled(state);
    ember_mutex_unlock(&state->mu);
    return cancelled;
}

static u32 render_all_drain_ring(EirPlayerState* state, f32* output, u32 total_frames) {
    u32 pos = 0;
    u32 chunk = render_all_chunk_frames(state);
    u32 nch = state->song->meta.num_channels;
    while (pos < total_frames) {
        u32 avail = 0;
        if (render_all_wait_avail(state, pos, &avail) || avail <= pos)
            break;
        u32 want = u32_min(avail - pos, chunk);
        u32 got = eir_player_read(state, pos, want, output + (u64)pos * nch);
        if (got == 0)
            break;
        pos += got;
    }
    return pos;
}

static i32 render_all_ring(EirPlayerState* state, f32* output, u32 total_frames) {
    i32 start_rc = eir_player_start(state);
    if (start_rc != 0)
        return start_rc;

    u32 pos = render_all_drain_ring(state, output, total_frames);
    /* If exiting early (eviction or cancellation), wake and unwind a worker
     * that may be blocked in cv_pace before joining so join never deadlocks. */
    if (pos < total_frames)
        eir_player_cancel(state);
    eir_player_join(state);
    if (state->render_rc != 0)
        return state->render_rc;

    ember_logf(EMBER_LOG_INFO, "eir_player: render complete (%u frames, %s, ring=%u)", pos,
               state->song->meta.output_sample_size == 2 ? "int16" : "float32", state->master_ring_frames);
    return (pos == total_frames) ? 0 : -1;
}

i32 eir_player_render_all(EirPlayerState* state, f32* output) {
    if (!state || !output)
        return -1;
    u32 total_frames = state->song->meta.total_samples;
    if (!state->uses_host_commit && state->master_ring_frames == 0)
        return render_all_linear(state, output, total_frames);
    return render_all_ring(state, output, total_frames);
}

void eir_player_cancel(EirPlayerState* state) {
    if (!state)
        return;
    ember_mutex_lock(&state->mu);
    state->user_cancelled = true;
    ember_volatile_int_store_rel(&state->cancel_requested, 1);
    ember_cond_broadcast(&state->cv_pace);
    ember_cond_broadcast(&state->cv_commit);
    ember_mutex_unlock(&state->mu);
}

void eir_player_set_lead_frames(EirPlayerState* state, u32 lead_frames) {
    if (!state)
        return;
    ember_mutex_lock(&state->mu);
    state->lead_frames = player_clamp_lead_frames(state, lead_frames);
    ember_cond_broadcast(&state->cv_pace);
    ember_mutex_unlock(&state->mu);
}

u32 eir_player_lead_frames(EirPlayerState* state) {
    if (!state)
        return 0;
    ember_mutex_lock(&state->mu);
    u32 v = player_effective_lead_locked(state);
    ember_mutex_unlock(&state->mu);
    return v;
}

u32 eir_player_read_position(EirPlayerState* state) {
    if (!state)
        return 0;
    ember_mutex_lock(&state->mu);
    u32 v = state->playback_read_frame;
    ember_mutex_unlock(&state->mu);
    return v;
}

void eir_player_destroy(EirPlayerState* state) {
    if (!state)
        return;
    eir_player_cancel(state);
    eir_player_join(state);
    eir_backend_cleanup(&state->backend);
    free(state->gmdls_injected);
    player_destroy_sync(state);
    free(state);
}
