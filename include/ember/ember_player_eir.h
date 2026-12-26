/*
 * ember_player_eir.h — Ember player backed by EIR v2 (JIT + C interpreter)
 *
 * Loads the custom register-IR payload from the Ember EIR section (ADR 0008)
 * and executes it with the dependency-free EIR v2 engine (single-pass x64 /
 * AArch64 JIT on Unix, portable C reference interpreter everywhere). Links
 * only the C runtime, vendored zstd_decompress, and libm/threads.
 */

#ifndef EMBER_PLAYER_EIR_H
#define EMBER_PLAYER_EIR_H

#include "ember_reader.h"
#include "ember_types.h"
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct EirPlayerState EirPlayerState;

/* Playback capabilities — what live-visualization data this song exposes.
 * Contract documented in docs/design/playback-metadata-scopes.md. */
typedef struct {
    bool has_tracker;    /* tracker/pattern model available (TRAK section) */
    u32 channel_count;   /* per-channel scopes available; 0 = master only */
    u32 channel_width;   /* samples per channel frame: 2 = stereo, 1 = mono; 0 if no channels */
    bool is_progressive; /* true = play-while-render; false = must finish rendering first */
    bool needs_gmdls;    /* true = song reads samples from external gm.dls */
    bool gmdls_loaded;   /* true = gm.dls sample bank was loaded into flat memory */
    u32 sample_rate;
    u32 total_samples;
    u32 master_ring_frames; /* power-of-two master ring capacity in frames; 0 = linear full-song */
    u32 scope_ring_frames;  /* power-of-two scope ring capacity in frames; 0 = linear full-song */
    bool uses_host_commit;  /* true = paced streaming & cooperative cancel via HOST_COMMIT(frames) */
} Ember_EirPlaybackCaps;

/* Report the song's playback capabilities. Safe to call any time after
 * create() (does not require the worker to have started). */
Ember_EirPlaybackCaps eir_player_caps(EirPlayerState* state);

/* Master output scope: up to `window` already-rendered mixed frames in a
 * trailing window ending at frame `sample` (inclusive) — i.e. frames
 * [sample-window+1 .. sample], so out's LAST frame corresponds to `sample`.
 * The window clamps at the start of the song (a partial window near sample 0).
 *
 * Written as interleaved f32 (L,R for stereo), mirroring the int16->f32
 * conversion in eir_player_read(). `out` must hold window * num_channels
 * floats. Only frames actually rendered are returned. Returns frames written. */
u32 eir_player_master_scope(EirPlayerState* state, u32 sample, u32 window, f32* out);

/* Per-channel scope: up to `window` already-rendered frames of channel
 * `ch`'s pre-mix contribution in a trailing window ending at frame `sample`
 * (inclusive) — same windowing/clamping as eir_player_master_scope. ch must
 * be in [0, caps.channel_count); out of range or a song with no per-channel
 * scopes returns 0.
 *
 * Written as interleaved f32 (caps.channel_width floats per frame; L,R for
 * stereo), int16 source converted to float in [-1, 1] like
 * eir_player_read. `out` must hold window * caps.channel_width floats. Only
 * frames actually rendered are returned. Returns frames written. */
u32 eir_player_channel_scope(EirPlayerState* state, u32 ch, u32 sample, u32 window, f32* out);

/* Render progress in [0.0, 1.0]. Advances incrementally for progressive /
 * HOST_COMMIT songs; transitions 0.0 -> 1.0 on completion for legacy
 * monolithic songs. Reaches 1.0 once rendering completes. */
f32 eir_player_render_progress(EirPlayerState* state);

/* Initialize the EIR player with a loaded song (must have an EIR section —
 * every ripped .emr has one). Parses + validates the EIR module and reserves the flat
 * memory region. If the song declares an external gm.dls binding, attempts to
 * auto-load gm.dls via EMBER_GMDLS / XDG data dir / ./gm.dls (failing soft if
 * unavailable; check eir_player_caps().needs_gmdls / gmdls_loaded).
 * Returns NULL on failure.
 *
 * Reads EMBER_EIR_ENGINE from the environment: `interp` pins the reference
 * interpreter, skipping the JIT on an ISA that has a backend. Anything else
 * (or unset) selects the default engine. */
EirPlayerState* eir_player_create(Ember_Song* song);

/* Inject raw gm.dls bytes directly into flat memory before eir_player_start()
 * (useful for embedding or synthetic tests). Size must match
 * song->eir_gmdls_size. Returns 0 on success, -1 on error. */
i32 eir_player_set_gmdls_data(EirPlayerState* state, const u8* data, u32 size);

/* Start rendering on a background thread. Returns 0 on success,
 * EIR_PLAYER_RC_CANCELLED if already cancelled, or -1 on error.
 *
 * For HOST_COMMIT paced songs (caps.uses_host_commit == true), concurrent
 * reads and scope peeks are synchronized with the worker via release/acquire
 * commits and ring-buffer pacing (ADR 0009). For legacy non-HOST_COMMIT songs,
 * wait until eir_player_is_done() (or call eir_player_join()) for guaranteed
 * memory visibility. */
i32 eir_player_start(EirPlayerState* state);

/* Number of audio frames the worker has committed to flat memory so far.
 * Monotonically non-decreasing (reset on backward seek). */
u32 eir_player_frames_available(EirPlayerState* state);

/* Read up to `num_frames` audio frames starting at `frame_offset` into `out`
 * as interleaved float32 (L,R,L,R...). Int16 synth output is converted to
 * float32 in [-1.0, 1.0] on the fly. Does NOT block: returns the number of
 * frames actually read. */
u32 eir_player_read(EirPlayerState* state, u32 frame_offset, u32 num_frames, f32* out);

/* True if the background worker has finished (entry returned). */
bool eir_player_is_done(EirPlayerState* state);

/* Block until the background worker has finished.
 * No-op if no worker has been started. */
void eir_player_join(EirPlayerState* state);

/* Return code when background rendering is stopped via eir_player_cancel(). */
#define EIR_PLAYER_RC_CANCELLED (-2)

/* Convenience: start, join, read the full song into output.
 * Output buffer must hold total_samples * num_channels floats.
 * Returns 0 on success, EIR_PLAYER_RC_CANCELLED if cancelled, -1 on error. */
i32 eir_player_render_all(EirPlayerState* state, f32* output);

/* Request cooperative cancellation of an active background render so
 * eir_player_join() / eir_player_destroy() returns promptly instead of waiting
 * for the whole song to finish rendering. Safe to call from any thread.
 * On HOST_COMMIT songs, wakes any paced wait and returns non-zero from
 * HOST_COMMIT so lifted render loops unwind cleanly without setjmp/longjmp. */
void eir_player_cancel(EirPlayerState* state);

/* Seek playback to `target_frame` (in [0, caps.total_samples]).
 *
 * - If `target_frame` is inside the currently resident ring window, updates
 *   the consumer read position and resumes render-ahead pacing without
 *   resetting the synth.
 * - If `target_frame` lies ahead of the current committed frontier while the
 *   worker is active, runs HOST_COMMIT() unpaced until reaching `target_frame`
 *   and then resumes normal render-ahead pacing.
 * - If `target_frame` lies outside the current ring window (backward seek) or
 *   the worker is stopped, cancels/joins any running worker, cleanly resets
 *   flat guest memory (zeroing BSS/heap/rings, re-seeding PDAT and external
 *   gm.dls per ADR 0007), restarts the worker unpaced until `target_frame`,
 *   and resumes normal render-ahead pacing.
 *
 * Returns 0 on success, EIR_PLAYER_RC_CANCELLED if cancelled mid-seek, -1 on error. */
i32 eir_player_seek(EirPlayerState* state, u32 target_frame);

/* Configure the render-ahead lead window (in frames) used by HOST_COMMIT()
 * backpressure. Clamped to a safe fraction of the smallest active ring so
 * in-flight producer writes never overwrite the playhead or trailing scope
 * window. Passing 0 restores the default (~1.0–1.5 s). Safe while running. */
void eir_player_set_lead_frames(EirPlayerState* state, u32 lead_frames);

/* Current effective render-ahead lead window in frames (0 if unpaced/linear). */
u32 eir_player_lead_frames(EirPlayerState* state);

/* Current consumer playback read cursor in frames (updated by eir_player_read
 * and eir_player_seek; not modified by scope peeks). */
u32 eir_player_read_position(EirPlayerState* state);

/* Free player state (cancels and joins worker if still running). */
void eir_player_destroy(EirPlayerState* state);

#ifdef __cplusplus
}
#endif

#endif /* EMBER_PLAYER_EIR_H */
