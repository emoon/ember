#pragma once

// ember.h — Public API for the Ember player library.
//
// Portable, dependency-free C11 library for loading and playing `.emr`
// demoscene softsynth music files, with live waveform scopes and tracker
// pattern data.

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- Opaque handles ----

typedef struct EmSong EmSong;
typedef struct EmPlayer EmPlayer;

// ---- Song loading & metadata ----

// Outcome of ember_load() / ember_load_memory():
//   EMBER_LOAD_OK         — container and header-validated synth payload loaded
//                           cleanly; full bytecode and runtime validation still
//                           runs in ember_player_create(), which may return NULL
//                           (e.g. corrupt bytecode or missing/ignored metadata).
//                           Call ember_free(res.song) when done.
//   EMBER_LOAD_UNRUNNABLE — metadata and optional tracker data loaded cleanly,
//                           but the synth payload is absent, unsupported, or
//                           invalid (cannot be passed to ember_player_create).
//                           res.song is non-NULL; call ember_free(res.song).
//   EMBER_LOAD_ERROR      — unreadable file, corrupt container, or unsupported
//                           file version. res.song is NULL.
typedef enum {
    EMBER_LOAD_OK = 0,
    EMBER_LOAD_UNRUNNABLE,
    EMBER_LOAD_ERROR,
} EmLoadStatus;

typedef struct {
    EmLoadStatus status;
    EmSong* song;
} EmLoadResult;

// Synth generator IDs (EmSongInfo.generator_id).
#define EMBER_GEN_GENERIC 0u
#define EMBER_GEN_4KLANG 1u
#define EMBER_GEN_OIDOS 2u
#define EMBER_GEN_JINGLER 3u
#define EMBER_GEN_MENTOR_SYNTH 4u
#define EMBER_GEN_CLINKSTER 5u
#define EMBER_GEN_KKLANGZEUG 6u
#define EMBER_GEN_SOINTU 7u
#define EMBER_GEN_V2 8u
#define EMBER_GEN_WAVESABRE 9u
#define EMBER_GEN_64KLANG 10u
#define EMBER_GEN_QUIVER 11u
#define EMBER_GEN_MVX 12u

typedef struct {
    const char* title;     // NUL-terminated; "" if absent
    const char* author;    // NUL-terminated; "" if absent
    const char* comment;   // NUL-terminated; "" if absent
    uint32_t generator_id; // EMBER_GEN_*
    uint32_t sample_rate;
    uint32_t total_samples;
    uint32_t num_channels;
    uint32_t file_size; // source .emr image size in bytes
    bool has_tracker;
} EmSongInfo;

// Load a `.emr` file from disk (`path` is UTF-8; converted to UTF-16 on
// Windows). Always safe to pass res.song to ember_free().
EmLoadResult ember_load(const char* path);

// Load a `.emr` image from an in-memory buffer (no alignment requirement). The
// caller may free `data` immediately after ember_load_memory() returns.
EmLoadResult ember_load_memory(const void* data, uint64_t size);

// Free a loaded song. No-op when `song` is NULL.
void ember_free(EmSong* song);

// Query read-only metadata for a loaded song. Returned string pointers stay
// valid until ember_free(song). Returns zeroed fields (with "" strings) if NULL.
EmSongInfo ember_song_info(const EmSong* song);

// ---- Playback ----

// Return code when rendering or seeking is stopped via ember_player_cancel().
#define EMBER_PLAYER_CANCELLED (-2)

// Playback capabilities — what live-visualization and streaming features this
// song exposes.
typedef struct {
    bool has_tracker;       // tracker/pattern model available
    uint32_t channel_count; // per-channel scopes available; 0 = master only
    uint32_t channel_width; // samples per channel frame: 2 = stereo, 1 = mono; 0 if none
    bool is_progressive;    // true = play-while-render; false = renders whole song first
    bool needs_gmdls;       // true = song reads samples from external gm.dls
    bool gmdls_loaded;      // true = gm.dls sample bank was loaded
    uint32_t gmdls_size;    // expected gm.dls byte size for ember_player_set_gmdls_data(); 0 if !needs_gmdls
    uint32_t sample_rate;
    uint32_t total_samples;
    uint32_t master_ring_frames; // power-of-two master ring capacity in frames; 0 = full-song buffer
    uint32_t scope_ring_frames;  // power-of-two scope ring capacity in frames; 0 = full-song buffer
    bool uses_host_commit;       // true = paced streaming & cooperative cancel supported
} EmPlaybackCaps;

// Create a player for a loaded song (`song` must remain valid until
// ember_player_destroy()). Returns NULL on failure.
//
// If the song requires an external gm.dls sample bank, attempts to auto-load it
// via ember_set_gmdls_path() / EMBER_GMDLS / XDG data dir / ./gm.dls (failing
// soft if unavailable; check ember_player_caps().needs_gmdls / gmdls_loaded).
// Setting EMBER_EIR_ENGINE=interp in the environment forces the portable C
// interpreter instead of the native JIT.
EmPlayer* ember_player_create(const EmSong* song);

// Free player state (cancels and joins the background render worker if running).
// No-op when `player` is NULL.
void ember_player_destroy(EmPlayer* player);

// Start rendering on a background thread.
// Returns 0 on success, EMBER_PLAYER_CANCELLED if already cancelled, or -1 on error.
//
// For paced songs (caps.uses_host_commit == true), concurrent reads and scope
// peeks are synchronized via release/acquire commits and ring backpressure.
// For legacy non-HOST_COMMIT songs (caps.uses_host_commit == false), wait until
// ember_player_is_done() (or call ember_player_join()) for guaranteed memory
// visibility before relying on audio or scope samples.
int32_t ember_player_start(EmPlayer* player);

// Read up to `num_frames` audio frames starting at `frame_offset` into `out`
// as interleaved float32 (`out` must hold `num_frames * EmSongInfo.num_channels`
// floats). Int16 synth output is converted to float32 in [-1.0, 1.0] on the fly.
// Does not block; returns the number of frames actually read (0 if unavailable
// or evicted from the ring).
uint32_t ember_player_read(EmPlayer* player, uint32_t frame_offset, uint32_t num_frames, float* out);

// Seek playback to `target_frame` (in [0, caps.total_samples]).
//   - Inside the resident ring window: moves the read cursor without resetting.
//   - Ahead of the committed frontier while running: renders unpaced to target.
//   - Behind the ring window or stopped: cancels/joins the worker, resets guest
//     memory (re-seeding song data and gm.dls), and renders unpaced to target.
// Returns 0 on success, EMBER_PLAYER_CANCELLED if cancelled, or -1 on error.
int32_t ember_player_seek(EmPlayer* player, uint32_t target_frame);

// Request cooperative cancellation of an active background render so
// ember_player_join() / ember_player_destroy() returns promptly. Thread-safe.
void ember_player_cancel(EmPlayer* player);

// Block until the background render worker has finished. No-op if not started.
// Note: on paced songs (caps.uses_host_commit == true), the worker pauses once
// render-ahead reaches ember_player_lead_frames(); drain via ember_player_read()
// or call ember_player_cancel() before joining to avoid blocking indefinitely.
void ember_player_join(EmPlayer* player);

// True once the background render worker has finished.
bool ember_player_is_done(const EmPlayer* player);

// Convenience: start, render, and read the full song into `out`
// (`total_samples * EmSongInfo.num_channels` floats).
// Returns 0 on success, EMBER_PLAYER_CANCELLED if cancelled, or -1 on error.
int32_t ember_player_render_all(EmPlayer* player, float* out);

// Query playback capabilities. Safe to call any time after ember_player_create().
EmPlaybackCaps ember_player_caps(const EmPlayer* player);

// Number of audio frames committed so far (monotonically non-decreasing;
// resets on backward seek).
uint32_t ember_player_frames_available(const EmPlayer* player);

// Render progress in [0.0, 1.0].
float ember_player_render_progress(const EmPlayer* player);

// Current consumer playback read cursor in frames (updated by ember_player_read
// and ember_player_seek; unaffected by scope reads).
uint32_t ember_player_read_position(EmPlayer* player);

// Configure the render-ahead lead window in frames for paced streaming
// (0 restores the default ~1.5 s). Safe while running.
void ember_player_set_lead_frames(EmPlayer* player, uint32_t lead_frames);

// Current effective render-ahead lead window in frames (0 if unpaced).
uint32_t ember_player_lead_frames(EmPlayer* player);

// ---- Live waveform scopes ----

// Master output scope: up to `window` already-rendered mixed frames in a
// trailing window ending at `sample` (inclusive), clamped at frame 0 (partial
// window near song start). Written as interleaved float32 (`out` must hold
// `window * EmSongInfo.num_channels` floats). Returns frames written.
uint32_t ember_player_master_scope(EmPlayer* player, uint32_t sample, uint32_t window, float* out);

// Per-channel scope: up to `window` already-rendered frames for channel `ch`
// (`0 <= ch < caps.channel_count`) in a trailing window ending at `sample`
// (inclusive), clamped at frame 0. Written as interleaved float32 (`out` must
// hold `window * caps.channel_width` floats). Returns frames written.
uint32_t ember_player_channel_scope(EmPlayer* player, uint32_t ch, uint32_t sample, uint32_t window, float* out);

// ---- Tracker pattern data ----

// Note cell kind (EmTrakRow.kind).
#define EMBER_TRAK_EMPTY 0u // no event on this row
#define EMBER_TRAK_NOTE 1u  // note trigger (`note` holds semitone number)
#define EMBER_TRAK_HOLD 2u  // sustain current note
#define EMBER_TRAK_OFF 3u   // explicit note-off

typedef struct {
    uint8_t note; // semitone number when kind == EMBER_TRAK_NOTE
    uint8_t kind; // EMBER_TRAK_*
} EmTrakRow;

// Extended tracker planes present in EmTracker.present_planes.
#define EMBER_TRKX_PLANE_VOL (1u << 0)
#define EMBER_TRKX_PLANE_INST (1u << 1)
#define EMBER_TRKX_PLANE_FX (1u << 2)

// Per-channel display/capability bitmask (EmTracker.track_flags[track]).
#define EMBER_TRAK_CH_NOTE (1u << 0)
#define EMBER_TRAK_CH_VOL (1u << 1)
#define EMBER_TRAK_CH_INST (1u << 2)
#define EMBER_TRAK_CH_FX (1u << 3)
#define EMBER_TRAK_CH_DRUM (1u << 4)
#define EMBER_TRAK_CH_HEX (1u << 5)

// Volume/velocity cell encoding (EmTracker.vol[row]):
// 0x00 = none; 0x80..0xFF = velocity in [0..127] (byte & EMBER_TRAK_VOL_MASK).
#define EMBER_TRAK_VOL_NONE 0x00u
#define EMBER_TRAK_VOL_PRESENT 0x80u
#define EMBER_TRAK_VOL_MASK 0x7Fu

// Normalized effect opcodes (EmTrakFx.cmd; 0 = none).
#define EMBER_TRAK_FX_NONE 0u
#define EMBER_TRAK_FX_ARP 1u
#define EMBER_TRAK_FX_PITCH 2u
#define EMBER_TRAK_FX_CC 3u
#define EMBER_TRAK_FX_PAN 4u
#define EMBER_TRAK_FX_TEMPO 5u
#define EMBER_TRAK_FX_AUTO 6u

typedef struct {
    uint8_t cmd;   // EMBER_TRAK_FX_*
    uint8_t param; // 8-bit parameter
} EmTrakFx;

// Decoded tracker pattern model owned by an EmSong (valid until ember_free()).
typedef struct {
    uint32_t track_count;        // tracks (track index == scope channel)
    uint32_t order_len;          // song length in patterns
    uint32_t pattern_size;       // rows per pattern
    uint32_t pattern_count;      // distinct patterns
    uint32_t samples_per_tick;   // audio samples per row/tick
    uint32_t sample_rate;        // output sample rate (Hz)
    const uint8_t* order_list;   // track_count * order_len; [track * order_len + pos]
    const EmTrakRow* rows;       // pattern_count * pattern_size; [pat * pattern_size + row]
    uint32_t present_planes;     // EMBER_TRKX_PLANE_* bitmask
    const uint32_t* track_flags; // track_count entries (EMBER_TRAK_CH_*); NULL => all CH_NOTE
    const uint8_t* vol;          // NULL unless (present_planes & EMBER_TRKX_PLANE_VOL)
    const uint8_t* inst;         // NULL unless (present_planes & EMBER_TRKX_PLANE_INST)
    const EmTrakFx* fx;          // NULL unless (present_planes & EMBER_TRKX_PLANE_FX)
} EmTracker;

typedef struct {
    uint32_t order_pos;
    uint32_t row;
} EmTrackerPos;

// Return the song's tracker model, or NULL if the song has no tracker data.
const EmTracker* ember_song_tracker(const EmSong* song);

// Compute the global tracker (order_pos, row) cursor at `sample`:
//   tick = sample / samples_per_tick;
//   order_pos = tick / pattern_size; row = tick % pattern_size.
// Returns {0, 0} if the song has no tracker data. Past the song's pattern span,
// `order_pos` keeps advancing (may be >= trk->order_len); callers MUST clamp
// `order_pos` against `trk->order_len` before indexing `trk->order_list`.
EmTrackerPos ember_tracker_position(const EmSong* song, uint32_t sample);

// Per-channel display/capability bitmask for `track`, defaulting to
// EMBER_TRAK_CH_NOTE when extended flags are absent.
static inline uint32_t ember_tracker_track_flags(const EmTracker* trk, uint32_t track) {
    if (!trk || track >= trk->track_count) {
        return 0u;
    }
    return trk->track_flags ? trk->track_flags[track] : EMBER_TRAK_CH_NOTE;
}

// ---- External gm.dls sample bank ----

// Set a process-wide default UTF-8 path to Windows' `gm.dls` sample bank
// (converted to UTF-16 on Windows).
// Lookup order: this default path -> EMBER_GMDLS env var ->
// $XDG_DATA_HOME/ember/gm.dls (or ~/.local/share/ember/gm.dls) -> ./gm.dls ->
// %WINDIR%\System32\drivers\gm.dls (Windows).
// Passing NULL restores default lookup; passing "" or "none" disables
// auto-discovery. Paths exceeding 4095 UTF-8 bytes are treated as an invalid
// override (no fallback to auto-discovery). Configure before starting
// concurrent players (not thread-safe with concurrent ember_player_create()).
void ember_set_gmdls_path(const char* path);

// Inject raw `gm.dls` bytes into a player before ember_player_start().
// When caps.needs_gmdls is true, `size` must equal caps.gmdls_size (canonical
// Windows gm.dls is 3,440,660 bytes); passing NULL or a mismatched size clears
// any previously auto-loaded bank and returns -1. Returns 0 on success.
int32_t ember_player_set_gmdls_data(EmPlayer* player, const uint8_t* data, uint32_t size);

// ---- Diagnostic logging ----

typedef enum {
    EMBER_LOG_NONE = 0,
    EMBER_LOG_ERROR = 1,
    EMBER_LOG_WARN = 2,
    EMBER_LOG_INFO = 3,
} EmLogLevel;

typedef void (*EmLogCallback)(EmLogLevel level, const char* msg, void* user_data);

// Install a process-wide log callback (pass NULL to restore default stderr).
// Not synchronized with active workers: install before starting players, and
// cancel/join all players before changing the callback or freeing `user_data`.
// The callback may be invoked from background render threads; `msg` is only
// valid for the duration of the callback invocation.
void ember_set_log_callback(EmLogCallback cb, void* user_data);

// Set the maximum diagnostic log level emitted (default: EMBER_LOG_WARN).
void ember_set_log_level(EmLogLevel level);

// Query the current maximum diagnostic log level.
EmLogLevel ember_get_log_level(void);

#ifdef __cplusplus
}
#endif
