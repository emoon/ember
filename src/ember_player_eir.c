// ember_player_eir.c — Ember player backed by EIR (JIT + C interpreter)
//
// Manages guest flat-memory lifecycle, external gm.dls seeding,
// HOST_COMMIT(frames) paced streaming and cooperative cancellation,
// and full-song draining. Execution glue lives in ember_player_backend.c,
// modulo ring readback & scopes in ember_player_ring.c, and seeking in
// ember_player_seek.c.

#include "ember_format.h"
#include "ember_player_state.h"
#include "ember_player_validate.h"
#include "ember_thread.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ---- Ring-pacing & guest-memory helpers ----

static uint32_t player_initial_commit_margin(const EmPlayer* state) {
    uint32_t min_ring = player_min_ring_frames(state);
    if (min_ring == 0)
        return 0;
    uint32_t half = u32_max(min_ring / 2u, 1u);
    return u32_min(half, EIR_PLAYER_DEFAULT_COMMIT_MARGIN);
}

static uint32_t player_clamp_lead_frames(const EmPlayer* state, uint32_t desired) {
    uint32_t min_ring = player_min_ring_frames(state);
    uint32_t sr = state->song->meta.sample_rate ? state->song->meta.sample_rate : 44100u;
    if (desired == 0)
        desired = sr + (sr / 2u); // ~1.5 s default target
    if (min_ring == 0)
        return desired;
    // Keep at least 25% of the smallest ring (or 50% for tiny test rings <16k)
    // as trailing history behind playback_read_frame for scopes + in-flight chunk.
    uint32_t cap = (min_ring >= 16384u) ? (min_ring - (min_ring / 4u)) : (min_ring / 2u);
    return u32_min(desired, u32_max(cap, 1u));
}

static uint64_t u64_max(uint64_t a, uint64_t b) {
    return (a > b) ? a : b;
}

static uint64_t player_song_commit_end(const EmSong* song) {
    uint64_t end = 0;
    if (song->eir_flat_region_size)
        end = u64_max(end, (uint64_t)song->eir_flat_base_va + song->eir_flat_region_size);
    for (uint32_t i = 0; i < song->pdat_chunk_count; i++) {
        const EmPdatChunk* c = &song->pdat_chunks[i];
        if (c->data && c->size)
            end = u64_max(end, (uint64_t)c->va + c->size);
    }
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

static int player_commit_song_memory(EmPlayer* state) {
    char err[256] = { 0 };
    if (eir_mem_commit(&state->backend.flat_mem, 0, state->commit_low_end, err, sizeof(err)) != 0
        || eir_mem_commit(&state->backend.flat_mem, EIR_PLAYER_PROG_TOP, EIR_PLAYER_ALLOCA_ARENA, err, sizeof(err))
               != 0) {
        ember_logf(EMBER_LOG_ERROR, "ember_player: flat memory commit failed (%s)", err);
        return -1;
    }
    return 0;
}

static int player_remap_zero_pages(EmPlayer* state) {
    // O(1) anonymous reset over active guest memory: releases dirty pages
    // back to the OS as lazy zeros while leaving both guard bands intact.
#if defined(_WIN32)
    int rc = eir_mem_reset(&state->backend.flat_mem, 0, state->commit_low_end);
    if (rc == 0)
        rc = eir_mem_reset(&state->backend.flat_mem, EIR_PLAYER_PROG_TOP, EIR_PLAYER_ALLOCA_ARENA);
#else
    int rc = eir_mem_reset(&state->backend.flat_mem, 0, state->backend.mem_usable);
#endif
    if (rc != 0) {
        ember_logf(EMBER_LOG_ERROR, "ember_player: flat memory reset failed");
        return -1;
    }
    return 0;
}

static int player_seed_gmdls(EmPlayer* state) {
    const EmSong* song = state->song;
    int has_cached = (state->gmdls_injected != NULL && song->eir_gmdls_va != 0);
    if (has_cached && state->gmdls_injected_size == song->eir_gmdls_size) {
        memcpy(state->mem + song->eir_gmdls_va, state->gmdls_injected, state->gmdls_injected_size);
        ember_atomic_u32_store_rel(&state->gmdls_status, (uint32_t)EmGmdlsStatus_Loaded);
        return 0;
    }
    EmGmdlsStatus st = EmGmdlsStatus_NotNeeded;
    int rc = ember_gmdls_load_for_song(song, NULL, state->mem, EIR_PLAYER_PROG_TOP, "ember_player", &st);
    ember_atomic_u32_store_rel(&state->gmdls_status, (uint32_t)st);
    if (rc != 0) {
        return -1;
    }
    // Cache file-loaded gm.dls so backward seeks re-seed via memcpy without disk I/O.
    if (st == EmGmdlsStatus_Loaded && song->eir_gmdls_va != 0 && song->eir_gmdls_size != 0) {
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

int ember_player_reset_and_seed_memory(EmPlayer* state, int zero_pages) {
    const EmSong* song = state->song;
    if (zero_pages && player_remap_zero_pages(state) != 0)
        return -1;

    // Seed PDAT/PDTS and buf_ofs BEFORE injecting gm.dls so PDAT cannot clobber it.
    for (uint32_t i = 0; i < song->pdat_chunk_count; i++) {
        const EmPdatChunk* c = &song->pdat_chunks[i];
        if (c->data && c->size)
            memcpy(state->mem + c->va, c->data, c->size);
    }
    if (song->meta.va_buf_ofs && prog_range_valid(song->meta.va_buf_ofs, 4u)) {
        uint32_t buf_va = song->meta.va_buf_ofs + 4u;
        memcpy(state->mem + song->meta.va_buf_ofs, &buf_va, 4);
    }
    return player_seed_gmdls(state);
}

// ---- HOST_COMMIT runtime callback ----

static uint32_t player_effective_lead_locked(const EmPlayer* state) {
    uint32_t lead = state->lead_frames;
    if (lead == 0)
        return 0;
    uint32_t min_ring = player_min_ring_frames(state);
    if (min_ring == 0)
        return lead;
    // Keep ahead + max_commit_frames <= min_ring so the next in-flight chunk
    // cannot lap and overwrite unread frames at playback_read_frame.
    uint32_t lap_limit = (state->max_commit_frames < min_ring) ? (min_ring - state->max_commit_frames) : 1u;
    return u32_min(lead, u32_max(lap_limit, 1u));
}

static bool player_should_pace_locked(const EmPlayer* state, uint32_t total) {
    if (state->committed_frames < state->seek_target_frame)
        return false; // unpaced fast-forward during seek
    if (total > 0 && state->committed_frames >= total)
        return false; // song complete
    uint32_t eff_lead = player_effective_lead_locked(state);
    if (eff_lead == 0)
        return false;
    uint32_t read_pos = state->playback_read_frame;
    uint32_t ahead = (state->committed_frames > read_pos) ? (state->committed_frames - read_pos) : 0u;
    return ahead >= eff_lead;
}

static bool player_wait_pacing_locked(EmPlayer* state, uint32_t total) {
    bool cancelled = player_is_cancelled(state);
    while (!cancelled && player_should_pace_locked(state, total)) {
        state->worker_paused = 1;
        ember_cond_wait(&state->cv_pace, &state->mu);
        state->worker_paused = 0;
        cancelled = player_is_cancelled(state);
    }
    return cancelled;
}

static int player_commit_frames_locked(EmPlayer* state, uint32_t frames, uint32_t total) {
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
    EmPlayer* state = (EmPlayer*)ud;
    if (!state || !out_cancelled)
        return -1;
    if (frames < 0 || (uint32_t)frames > EIR_MAX_HOST_COMMIT_FRAMES)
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

// ---- Player creation & gm.dls injection ----

static void player_init_header_fields(EmPlayer* state, const EmSong* song) {
    state->song = song;
    state->output_va = song->eir_output_va;
    state->cursor_va = song->eir_cursor_va;
    state->master_ring_frames = song->eir_master_ring_frames;
    state->scope_ring_frames = song->eir_scope_ring_frames;
    state->uses_host_commit = (song->eir_flags & EMBER_EIR_FLAG_HOST_COMMIT) != 0;
    state->mem_size = (uint64_t)EIR_PLAYER_PROG_TOP + EIR_PLAYER_ALLOCA_ARENA;
    state->commit_low_end = player_song_commit_end(song);
}

static void player_init_sync(EmPlayer* state) {
    ember_mutex_init(&state->mu);
    ember_cond_init(&state->cv_pace);
    ember_cond_init(&state->cv_commit);
}

static void player_destroy_sync(EmPlayer* state) {
    ember_cond_destroy(&state->cv_commit);
    ember_cond_destroy(&state->cv_pace);
    ember_mutex_destroy(&state->mu);
}

static bool player_is_paced_mode(const EmPlayer* state) {
    return state->uses_host_commit || state->master_ring_frames > 0 || state->scope_ring_frames > 0;
}

EmPlayer* ember_player_create(const EmSong* song) {
    if (!ember_player_validate_song(song))
        return NULL;

    EmPlayer* state = (EmPlayer*)calloc(1, sizeof(EmPlayer));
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

    if (ember_player_reset_and_seed_memory(state, 0) != 0) // zero_pages=0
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

static bool player_can_inject_gmdls_locked(const EmPlayer* state) {
    return player_has_song(state) && state->mem != NULL && !state->worker_started && !state->caller_running;
}

static void player_clear_gmdls(EmPlayer* state) {
    const EmSong* song = state->song;
    free(state->gmdls_injected);
    state->gmdls_injected = NULL;
    state->gmdls_injected_size = 0;
    memset(state->mem + song->eir_gmdls_va, 0, song->eir_gmdls_size);
    ember_atomic_u32_store_rel(&state->gmdls_status, (uint32_t)EmGmdlsStatus_Invalid);
}

static int32_t player_install_gmdls_locked(EmPlayer* state, const uint8_t* data, uint32_t size) {
    const EmSong* song = state->song;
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
    ember_atomic_u32_store_rel(&state->gmdls_status, (uint32_t)EmGmdlsStatus_Loaded);
    return 0;
}

int32_t ember_player_set_gmdls_data(EmPlayer* state, const uint8_t* data, uint32_t size) {
    if (!state)
        return -1;
    ember_mutex_lock(&state->mu);
    if (!player_can_inject_gmdls_locked(state)) {
        ember_mutex_unlock(&state->mu);
        return -1;
    }
    const EmSong* song = state->song;
    int32_t rc = 0;
    if (song->eir_gmdls_va != 0 && song->eir_gmdls_size != 0)
        rc = player_install_gmdls_locked(state, data, size);
    ember_mutex_unlock(&state->mu);
    return rc;
}

// ---- Background render thread & lifecycle ----

static int player_exec_backend(EmPlayer* state) {
    EirBackendExecArgs args = {
        .mem = state->mem,
        .mem_size = state->mem_size,
        .prog_top = EIR_PLAYER_PROG_TOP,
        .cancel_flag = &state->cancel_requested,
        .uses_host_commit = state->uses_host_commit,
        .runtime_ud = state,
        .host_commit_cb = player_host_commit_cb,
    };
    return eir_backend_exec(&state->backend, &args);
}

static void player_publish_finish_locked(EmPlayer* state, int rc, bool clear_caller) {
    state->render_rc = rc;
    state->worker_paused = 0;
    state->worker_active = 0;
    if (clear_caller) {
        state->caller_running = false;
    }
    if (!state->uses_host_commit && rc == 0) {
        state->committed_frames = state->song->meta.total_samples;
        ember_atomic_u32_store_rel(&state->committed_atomic, state->song->meta.total_samples);
    }
    ember_atomic_bool_store_rel(&state->render_done, true);
    ember_cond_broadcast(&state->cv_commit);
}

static EMBER_THREAD_RET eir_render_thread_func(void* arg) {
    EmPlayer* state = (EmPlayer*)arg;
    ember_thread_init_current(EMBER_THREAD_RENDER, 0u);
    int rc = player_exec_backend(state);

    ember_mutex_lock(&state->mu);
    player_publish_finish_locked(state, rc, false);
    ember_mutex_unlock(&state->mu);
    EMBER_THREAD_RETURN();
}

static int32_t player_prepare_run_locked(EmPlayer* state, uint32_t initial_read_frame, uint32_t seek_target) {
    if (state->user_cancelled)
        return EMBER_PLAYER_CANCELLED;
    uint32_t cursor_va = state->cursor_va;
    uint32_t output_va = state->output_va;
    if ((uint64_t)cursor_va + 4u > EIR_PLAYER_PROG_TOP && (uint64_t)cursor_va < state->mem_size) {
        ember_logf(EMBER_LOG_ERROR, "ember_player: cursor_va 0x%x overlaps private alloca arena", cursor_va);
        return -1;
    }
    // VAs >= mem_size land in the PROT_NONE guard band.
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
    state->has_run = true;
    return 0;
}

// Spawn the background worker with `state->mu` held. Preserves any external
// ember_player_cancel() request instead of silently clearing cancel_requested.
int32_t ember_player_spawn_worker_locked(EmPlayer* state, uint32_t initial_read_frame, uint32_t seek_target) {
    int32_t rc = player_prepare_run_locked(state, initial_read_frame, seek_target);
    if (rc != 0)
        return rc;

    if (ember_thread_create(&state->worker, eir_render_thread_func, state) != 0) {
        state->worker_active = 0;
        ember_logf(EMBER_LOG_ERROR, "ember_player: worker thread creation failed");
        return -1;
    }
    state->worker_started = true;
    return 0;
}

static int32_t player_check_idle_and_reset_locked(EmPlayer* state) {
    if (state->worker_started || state->caller_running) {
        ember_logf(EMBER_LOG_ERROR, "ember_player: worker already started");
        return -1;
    }
    if (state->has_run && !state->user_cancelled) {
        state->committed_frames = 0;
        ember_atomic_u32_store_rel(&state->committed_atomic, 0);
        ember_atomic_bool_store_rel(&state->render_done, false);
        if (ember_player_reset_and_seed_memory(state, 1) != 0) {
            state->render_rc = -1;
            ember_atomic_bool_store_rel(&state->render_done, true);
            ember_cond_broadcast(&state->cv_commit);
            return -1;
        }
    }
    return 0;
}

int32_t ember_player_start(EmPlayer* state) {
    if (!state)
        return -1;
    ember_mutex_lock(&state->mu);
    int32_t rc = player_check_idle_and_reset_locked(state);
    if (rc == 0) {
        ember_logf(EMBER_LOG_INFO, "ember_player: memory setup done (output=0x%x, cursor=0x%x)", state->output_va,
                   state->cursor_va);
        rc = ember_player_spawn_worker_locked(state, 0, 0);
    }
    ember_mutex_unlock(&state->mu);
    return rc;
}

int32_t ember_player_run(EmPlayer* state) {
    if (!state)
        return -1;
    ember_mutex_lock(&state->mu);
    int32_t prep_rc = player_check_idle_and_reset_locked(state);
    if (prep_rc == 0) {
        prep_rc = player_prepare_run_locked(state, 0, 0);
    }
    if (prep_rc != 0) {
        ember_mutex_unlock(&state->mu);
        return prep_rc;
    }
    state->caller_running = true;
    state->caller_run_gen++;
    ember_mutex_unlock(&state->mu);

    int rc = player_exec_backend(state);

    ember_mutex_lock(&state->mu);
    player_publish_finish_locked(state, rc, true);
    ember_mutex_unlock(&state->mu);
    return rc;
}

bool ember_player_is_done(const EmPlayer* state) {
    if (!state)
        return false;
    return ember_atomic_bool_load_acq(&state->render_done);
}

void ember_player_join_worker_locked(EmPlayer* state) {
    if (state->worker_started) {
        EmberThread worker = state->worker;
        ember_mutex_unlock(&state->mu);

        ember_thread_join(worker);

        ember_mutex_lock(&state->mu);
        state->worker_started = false;
    }
    if (state->caller_running) {
        uint64_t target_gen = state->caller_run_gen;
        while (state->caller_running && state->caller_run_gen == target_gen) {
            ember_cond_wait(&state->cv_commit, &state->mu);
        }
    }
}

void ember_player_join(EmPlayer* state) {
    if (!state)
        return;
    ember_mutex_lock(&state->mu);
    ember_player_join_worker_locked(state);
    ember_mutex_unlock(&state->mu);
}

// ---- Full-song draining, pacing getters & teardown ----

static int32_t render_all_linear(EmPlayer* state, float* output, uint32_t total_frames) {
    int32_t start_rc = ember_player_start(state);
    if (start_rc != 0)
        return start_rc;
    ember_player_join(state);
    if (state->render_rc != 0)
        return state->render_rc;
    uint32_t frames_read = ember_player_read(state, 0, total_frames, output);
    ember_logf(EMBER_LOG_INFO, "ember_player: render complete (%u frames, %s)", frames_read,
               state->song->meta.output_sample_size == 2 ? "int16" : "float32");
    return (frames_read == total_frames) ? 0 : -1;
}

static uint32_t render_all_chunk_frames(const EmPlayer* state) {
    uint32_t chunk = 4096u;
    if (state->master_ring_frames == 0)
        return chunk;
    uint32_t half = u32_max(state->master_ring_frames / 2u, 1u);
    return u32_min(chunk, half);
}

static bool render_all_wait_avail(EmPlayer* state, uint32_t pos, uint32_t* out_avail) {
    ember_mutex_lock(&state->mu);
    while (state->worker_active && state->committed_frames <= pos && !player_is_cancelled(state)) {
        ember_cond_wait(&state->cv_commit, &state->mu);
    }
    *out_avail = state->committed_frames;
    bool cancelled = player_is_cancelled(state);
    ember_mutex_unlock(&state->mu);
    return cancelled;
}

static uint32_t render_all_drain_ring(EmPlayer* state, float* output, uint32_t total_frames) {
    uint32_t pos = 0;
    uint32_t chunk = render_all_chunk_frames(state);
    while (pos < total_frames) {
        uint32_t avail = 0;
        if (render_all_wait_avail(state, pos, &avail) || avail <= pos)
            break;
        uint32_t want = u32_min(avail - pos, chunk);
        uint32_t got = ember_player_read(state, pos, want, output + (uint64_t)pos * 2u);
        if (got == 0)
            break;
        pos += got;
    }
    return pos;
}

static int32_t render_all_ring(EmPlayer* state, float* output, uint32_t total_frames) {
    int32_t start_rc = ember_player_start(state);
    if (start_rc != 0)
        return start_rc;

    uint32_t pos = render_all_drain_ring(state, output, total_frames);
    // If exiting early (eviction or cancellation), wake and unwind a worker
    // that may be blocked in cv_pace before joining so join never deadlocks.
    if (pos < total_frames)
        ember_player_cancel(state);
    ember_player_join(state);
    if (state->render_rc != 0)
        return state->render_rc;

    ember_logf(EMBER_LOG_INFO, "ember_player: render complete (%u frames, %s, ring=%u)", pos,
               state->song->meta.output_sample_size == 2 ? "int16" : "float32", state->master_ring_frames);
    return (pos == total_frames) ? 0 : -1;
}

int32_t ember_player_render_all(EmPlayer* state, float* output) {
    if (!state || !output)
        return -1;
    uint32_t total_frames = state->song->meta.total_samples;
    if (!state->uses_host_commit && state->master_ring_frames == 0)
        return render_all_linear(state, output, total_frames);
    return render_all_ring(state, output, total_frames);
}

void ember_player_cancel(EmPlayer* state) {
    if (!state)
        return;
    ember_mutex_lock(&state->mu);
    state->user_cancelled = true;
    ember_volatile_int_store_rel(&state->cancel_requested, 1);
    ember_cond_broadcast(&state->cv_pace);
    ember_cond_broadcast(&state->cv_commit);
    ember_mutex_unlock(&state->mu);
}

void ember_player_set_lead_frames(EmPlayer* state, uint32_t lead_frames) {
    if (!state)
        return;
    ember_mutex_lock(&state->mu);
    state->lead_frames = player_clamp_lead_frames(state, lead_frames);
    ember_cond_broadcast(&state->cv_pace);
    ember_mutex_unlock(&state->mu);
}

uint32_t ember_player_lead_frames(EmPlayer* state) {
    if (!state)
        return 0;
    ember_mutex_lock(&state->mu);
    uint32_t v = player_effective_lead_locked(state);
    ember_mutex_unlock(&state->mu);
    return v;
}

uint32_t ember_player_read_position(EmPlayer* state) {
    if (!state)
        return 0;
    ember_mutex_lock(&state->mu);
    uint32_t v = state->playback_read_frame;
    ember_mutex_unlock(&state->mu);
    return v;
}

void ember_player_destroy(EmPlayer* state) {
    if (!state)
        return;
    ember_player_cancel(state);
    ember_player_join(state);
    eir_backend_cleanup(&state->backend);
    free(state->gmdls_injected);
    player_destroy_sync(state);
    free(state);
}
