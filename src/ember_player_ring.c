// ember_player_ring.c — Committed cursor queries, modulo ring/linear audio
// readback, playback capabilities, and master/per-channel scope peeks.

#include "ember_format.h"
#include "ember_player_state.h"

#include <string.h>

typedef struct {
    uint64_t base_va;
    uint64_t region_limit_bytes;
    uint32_t ring;
    uint32_t sample_size;
    uint32_t samples_per_frame;
    int clamp_evicted;
    int advance_cursor;
} PlayerRingRegion;

static inline bool player_scope_args_valid(const EmPlayer* state, uint32_t window, const float* out) {
    return player_has_song(state) && out != NULL && window != 0;
}

// Earliest frame safely readable from a ring of `ring` frames given `available`
// committed frames. Must be called with `state->mu` held. When the worker is
// actively rendering outside `state->mu`, excludes the in-flight chunk slots
// [available, available + max_commit_frames) mod ring from historical reads.
uint32_t ember_player_ring_win_lo_locked(const EmPlayer* state, uint32_t available, uint32_t ring) {
    if (ring == 0)
        return 0;
    uint32_t win_lo = (available > ring) ? (available - ring) : 0u;
    if (!state->worker_active || state->worker_paused)
        return win_lo;

    uint64_t end_inflight = (uint64_t)available + u32_min(state->max_commit_frames, ring);
    if (end_inflight > ring)
        win_lo = u32_max(win_lo, (uint32_t)(end_inflight - ring));
    return u32_min(win_lo, available);
}

static void player_scope_window(uint32_t sample, uint32_t window, uint32_t* out_start, uint64_t* out_end_excl) {
    uint64_t end_excl = (uint64_t)sample + 1u;
    uint32_t start = (end_excl >= window) ? (uint32_t)(end_excl - window) : 0u;
    *out_start = start;
    *out_end_excl = end_excl;
}

static uint32_t load_cursor_va_u32(const uint8_t* p) {
    if (((uintptr_t)p & 3u) == 0u)
        return ember_aligned_u32_load_rlx((const uint32_t*)p);
    const volatile uint8_t* vp = (const volatile uint8_t*)p;
    uint8_t bytes[4] = { vp[0], vp[1], vp[2], vp[3] };
    uint32_t val = 0;
    memcpy(&val, bytes, sizeof(val));
    return val;
}

static uint32_t player_cursor_frames(const EmPlayer* state, uint32_t total) {
    if (state->frame_bytes == 0 || state->cursor_va == 0)
        return 0;
    uint32_t current_va = load_cursor_va_u32(state->mem + state->cursor_va);
    if (current_va < state->output_va)
        return 0;
    uint32_t frames = (current_va - state->output_va) / state->frame_bytes;
    return (frames > total) ? total : frames;
}

uint32_t ember_player_frames_available(const EmPlayer* state) {
    if (!state || !state->mem)
        return 0;
    if (state->uses_host_commit)
        return ember_atomic_u32_load_acq(&state->committed_atomic);
    uint32_t total = state->song->meta.total_samples;
    if (ember_atomic_bool_load_acq(&state->render_done))
        return total;
    return player_cursor_frames(state, total);
}

static bool ring_read_args_valid(const EmPlayer* state, const PlayerRingRegion* r, uint32_t num_frames,
                                 const float* out) {
    if (!state || !out || !state->mem)
        return false;
    if (num_frames == 0 || r->samples_per_frame == 0)
        return false;
    return r->sample_size == 2 || r->sample_size == 4;
}

static bool ring_chunk_in_bounds(const PlayerRingRegion* r, uint64_t rel_off, uint64_t read_bytes) {
    if (r->region_limit_bytes > 0) {
        if (read_bytes > r->region_limit_bytes || rel_off > r->region_limit_bytes - read_bytes)
            return false;
    }
    return prog_range_valid(r->base_va + rel_off, read_bytes);
}

static void convert_i16_staged_to_f32(float* out, const uint8_t* raw_i16, uint32_t nsamp) {
    for (uint32_t i = 0; i < nsamp; i++) {
        int16_t s = 0;
        memcpy(&s, raw_i16 + (size_t)i * sizeof(int16_t), sizeof(s));
        out[i] = (float)s * (1.0f / 32768.0f);
    }
}

static bool ring_apply_eviction_locked(const EmPlayer* state, const PlayerRingRegion* r, uint32_t available,
                                       uint32_t* frame_offset, uint32_t* num_frames) {
    if (r->ring == 0)
        return true;
    uint32_t win_lo = ember_player_ring_win_lo_locked(state, available, r->ring);
    if (*frame_offset >= win_lo)
        return true;
    uint64_t end_excl = (uint64_t)(*frame_offset) + *num_frames;
    if (!r->clamp_evicted || end_excl <= win_lo)
        return false;
    *frame_offset = win_lo;
    *num_frames = (uint32_t)(end_excl - win_lo);
    return true;
}

static uint32_t ring_copy_raw_chunks(const EmPlayer* state, const PlayerRingRegion* r, uint32_t frame_offset,
                                     uint32_t can_read, uint8_t* dst_raw) {
    uint32_t frame_bytes = r->samples_per_frame * r->sample_size;
    uint32_t done = 0;
    while (done < can_read) {
        uint32_t cur_frame = frame_offset + done;
        uint32_t slot = r->ring ? (cur_frame & (r->ring - 1u)) : cur_frame;
        uint32_t chunk = can_read - done;
        if (r->ring && chunk > r->ring - slot)
            chunk = r->ring - slot;

        uint64_t rel_off = (uint64_t)slot * frame_bytes;
        uint64_t read_bytes = (uint64_t)chunk * frame_bytes;
        if (!ring_chunk_in_bounds(r, rel_off, read_bytes))
            break;

        const uint8_t* src_base = state->mem + r->base_va + rel_off;
        memcpy(dst_raw + (uint64_t)done * frame_bytes, src_base, (size_t)read_bytes);
        done += chunk;
    }
    return done;
}

static void ring_advance_cursor_locked(EmPlayer* state, uint32_t new_pos) {
    if (new_pos > state->playback_read_frame) {
        state->playback_read_frame = new_pos;
        if (state->worker_paused)
            ember_cond_broadcast(&state->cv_pace);
    }
}

static uint32_t ring_available_frames(const EmPlayer* state, int lock_for_ring) {
    if (lock_for_ring && state->uses_host_commit)
        return state->committed_frames;
    return ember_player_frames_available(state);
}

typedef struct {
    uint32_t available;
    uint32_t offset;
    uint32_t num_frames;
    float* out;
    uint8_t* staged_i16;
} RingReadReq;

static uint32_t ring_read_raw_locked(EmPlayer* state, const PlayerRingRegion* r, RingReadReq* req) {
    if (!ring_apply_eviction_locked(state, r, req->available, &req->offset, &req->num_frames))
        return 0;
    if (req->offset >= req->available)
        return 0;
    uint32_t can_read = u32_min(req->available - req->offset, req->num_frames);
    if (r->sample_size == 2) {
        // Stage raw int16 bytes in the upper half of `out` while holding state->mu,
        // then convert int16 -> float in-place after releasing the lock.
        uint8_t* raw = (uint8_t*)req->out + (size_t)can_read * r->samples_per_frame * sizeof(int16_t);
        req->staged_i16 = raw;
        return ring_copy_raw_chunks(state, r, req->offset, can_read, raw);
    }
    req->staged_i16 = NULL;
    return ring_copy_raw_chunks(state, r, req->offset, can_read, (uint8_t*)req->out);
}

// Shared modulo ring/linear sample reader used by ember_player_read,
// ember_player_master_scope, and ember_player_channel_scope.
static uint32_t player_read_ring_region(EmPlayer* state, const PlayerRingRegion* r, uint32_t frame_offset,
                                        uint32_t num_frames, float* out) {
    if (!ring_read_args_valid(state, r, num_frames, out))
        return 0;

    int lock_for_ring = (state->uses_host_commit || r->ring > 0);
    if (lock_for_ring)
        ember_mutex_lock(&state->mu);

    RingReadReq req = {
        .available = ring_available_frames(state, lock_for_ring),
        .offset = frame_offset,
        .num_frames = num_frames,
        .out = out,
        .staged_i16 = NULL,
    };
    uint32_t done = ring_read_raw_locked(state, r, &req);
    if (lock_for_ring) {
        if (r->advance_cursor && done > 0)
            ring_advance_cursor_locked(state, req.offset + done);
        ember_mutex_unlock(&state->mu);
    }
    if (req.staged_i16 && done > 0)
        convert_i16_staged_to_f32(out, req.staged_i16, done * r->samples_per_frame);
    return done;
}

static PlayerRingRegion player_master_region(const EmPlayer* state, int clamp_evicted, int advance_cursor) {
    PlayerRingRegion r = {
        .base_va = state->output_va,
        .region_limit_bytes = 0,
        .ring = state->master_ring_frames,
        .sample_size = state->song->meta.output_sample_size,
        .samples_per_frame = state->song->meta.num_channels,
        .clamp_evicted = clamp_evicted,
        .advance_cursor = advance_cursor,
    };
    return r;
}

uint32_t ember_player_read(EmPlayer* state, uint32_t frame_offset, uint32_t num_frames, float* out) {
    if (!player_has_song(state))
        return 0;
    PlayerRingRegion r = player_master_region(state, 0, 1); // clamp_evicted=0, advance_cursor=1
    return player_read_ring_region(state, &r, frame_offset, num_frames, out);
}

EmPlaybackCaps ember_player_caps(const EmPlayer* state) {
    EmPlaybackCaps caps = { 0 };
    if (!player_has_song(state))
        return caps;

    const EmMeta* meta = &state->song->meta;
    caps.is_progressive = ((state->song->eir_flags & (EMBER_EIR_FLAG_PROGRESSIVE | EMBER_EIR_FLAG_HOST_COMMIT)) != 0)
                          || (ember_gen_is_incremental(meta->generator_id) != 0);
    caps.has_tracker = state->song->has_tracker != 0;
    caps.channel_count = state->song->eir_scope_channel_count;
    caps.channel_width = state->song->eir_scope_channel_width;
    caps.needs_gmdls = (state->song->eir_gmdls_va != 0 && state->song->eir_gmdls_size != 0);
    caps.gmdls_loaded = (state->gmdls_status == EmGmdlsStatus_Loaded);
    caps.gmdls_size = caps.needs_gmdls ? state->song->eir_gmdls_size : 0u;
    caps.sample_rate = meta->sample_rate;
    caps.total_samples = meta->total_samples;
    caps.master_ring_frames = state->master_ring_frames;
    caps.scope_ring_frames = state->scope_ring_frames;
    caps.uses_host_commit = state->uses_host_commit != 0;
    return caps;
}

uint32_t ember_player_master_scope(EmPlayer* state, uint32_t sample, uint32_t window, float* out) {
    if (!player_scope_args_valid(state, window, out))
        return 0;
    uint32_t start = 0;
    uint64_t end_excl = 0;
    player_scope_window(sample, window, &start, &end_excl);
    PlayerRingRegion r = player_master_region(state, 1, 0); // clamp_evicted=1, advance_cursor=0
    return player_read_ring_region(state, &r, start, (uint32_t)(end_excl - start), out);
}

static bool channel_scope_valid(const EmSong* song, uint32_t ch) {
    if (song->eir_scope_channel_count == 0 || ch >= song->eir_scope_channel_count)
        return false;
    return song->eir_scope_channel_width == 1 || song->eir_scope_channel_width == 2;
}

uint32_t ember_player_channel_scope(EmPlayer* state, uint32_t ch, uint32_t sample, uint32_t window, float* out) {
    if (!player_scope_args_valid(state, window, out))
        return 0;
    const EmSong* song = state->song;
    if (!channel_scope_valid(song, ch))
        return 0;

    uint32_t start = 0;
    uint64_t end_excl = 0;
    player_scope_window(sample, window, &start, &end_excl);
    PlayerRingRegion r = {
        .base_va = (uint64_t)song->eir_scope_base_va + (uint64_t)ch * song->eir_scope_channel_stride,
        .region_limit_bytes = song->eir_scope_channel_stride,
        .ring = state->scope_ring_frames,
        .sample_size = sizeof(int16_t),
        .samples_per_frame = song->eir_scope_channel_width,
        .clamp_evicted = 1,
        .advance_cursor = 0,
    };
    return player_read_ring_region(state, &r, start, (uint32_t)(end_excl - start), out);
}

float ember_player_render_progress(const EmPlayer* state) {
    if (!player_has_song(state))
        return 0.0f;
    uint32_t total = state->song->meta.total_samples;
    if (total == 0)
        return 0.0f;
    uint32_t done = ember_player_frames_available(state);
    return (done >= total) ? 1.0f : ((float)done / (float)total);
}
