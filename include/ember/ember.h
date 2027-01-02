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

// Musical key identifiers (EmSongInfo.key).
// 0 = unknown; 1..12 = major keys (C..B); 13..24 = minor keys (Cm..Bm).
#define EMBER_KEY_UNKNOWN 0u
#define EMBER_KEY_C_MAJOR 1u
#define EMBER_KEY_CS_MAJOR 2u
#define EMBER_KEY_D_MAJOR 3u
#define EMBER_KEY_EB_MAJOR 4u
#define EMBER_KEY_E_MAJOR 5u
#define EMBER_KEY_F_MAJOR 6u
#define EMBER_KEY_FS_MAJOR 7u
#define EMBER_KEY_G_MAJOR 8u
#define EMBER_KEY_AB_MAJOR 9u
#define EMBER_KEY_A_MAJOR 10u
#define EMBER_KEY_BB_MAJOR 11u
#define EMBER_KEY_B_MAJOR 12u
#define EMBER_KEY_C_MINOR 13u
#define EMBER_KEY_CS_MINOR 14u
#define EMBER_KEY_D_MINOR 15u
#define EMBER_KEY_EB_MINOR 16u
#define EMBER_KEY_E_MINOR 17u
#define EMBER_KEY_F_MINOR 18u
#define EMBER_KEY_FS_MINOR 19u
#define EMBER_KEY_G_MINOR 20u
#define EMBER_KEY_AB_MINOR 21u
#define EMBER_KEY_A_MINOR 22u
#define EMBER_KEY_BB_MINOR 23u
#define EMBER_KEY_B_MINOR 24u
#define EMBER_KEY_MAX 24u

// Musical metadata flags (EmSongInfo.musical_flags).
#define EMBER_MUSIC_BPM_VARIES (1u << 0)     // tempo varies significantly across the song
#define EMBER_MUSIC_KEY_VARIES (1u << 1)     // song modulates between keys
#define EMBER_MUSIC_HAS_REPLAYGAIN (1u << 2) // replaygain_db and replaygain_peak are populated

typedef struct {
    const char* title;     // NUL-terminated; "" if absent
    const char* author;    // NUL-terminated; "" if absent
    const char* comment;   // NUL-terminated; "" if absent
    uint32_t generator_id; // EMBER_GEN_*
    uint32_t sample_rate;
    uint32_t total_samples;
    uint32_t num_channels; // native synth channels (1 = mono, 2 = stereo); playback always outputs stereo
    uint32_t file_size;    // source .emr image size in bytes
    bool has_tracker;
    uint16_t bpm;          // dominant integer BPM; 0 if unknown or beatless
    uint8_t key;           // EMBER_KEY_*; EMBER_KEY_UNKNOWN (0) if unknown
    uint8_t musical_flags; // EMBER_MUSIC_* bitmask
    float replaygain_db;   // ReplayGain 2.0 track gain in dB (-18 LUFS ref); 0.0f if absent
    float replaygain_peak; // linear full-scale sample peak (1.0f = 0 dBFS); 0.0f if absent
} EmSongInfo;

// Advisory deterministic EIR work-cost hints stored in `.emr` (0 = unprofiled).
// Units: kilo-work-units per second of audio (compare against ember_bench()).
// Note: linear (non-HOST_COMMIT) songs have no per-second commit timeline, so
// `cost_peak_kwork_per_sec` equals `cost_avg_kwork_per_sec` for them.
typedef struct {
    uint32_t cost_avg_kwork_per_sec;  // whole-song average work rate
    uint32_t cost_peak_kwork_per_sec; // peak ~1 s sliding-window work rate (== avg for linear songs)
    uint32_t cost_par_pct;            // [0..100] fraction of work inside HOST_PARALLEL_FOR
} EmSongCost;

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

// Return the standard short name for a musical key (e.g. "C", "F#m", "Bb"),
// or "" if `key` is EMBER_KEY_UNKNOWN or out of range.
static inline const char* ember_key_name(uint8_t key) {
    static const char* const k_names[EMBER_KEY_MAX + 1u] = {
        "",   "C",   "C#", "D",   "Eb", "E",  "F",   "F#", "G",   "Ab", "A",   "Bb", "B",
        "Cm", "C#m", "Dm", "Ebm", "Em", "Fm", "F#m", "Gm", "Abm", "Am", "Bbm", "Bm",
    };
    return (key <= EMBER_KEY_MAX) ? k_names[key] : "";
}

// Return the Camelot wheel code for a musical key (e.g. "8B", "11A"),
// or "" if `key` is EMBER_KEY_UNKNOWN or out of range.
static inline const char* ember_key_camelot(uint8_t key) {
    static const char* const k_camelot[EMBER_KEY_MAX + 1u] = {
        "",   "8B",  "3B", "10B", "5B", "12B", "7B",  "2B", "9B", "4B", "11B", "6B",  "1B",
        "5A", "12A", "7A", "2A",  "9A", "4A",  "11A", "6A", "1A", "8A", "3A",  "10A",
    };
    return (key <= EMBER_KEY_MAX) ? k_camelot[key] : "";
}

// Query advisory embedded EIR cost hints for a loaded song. Returns a zeroed
// struct if `song` is NULL or the `.emr` file carries no cost hints.
EmSongCost ember_song_cost(const EmSong* song);

// ---- Playback ----

// Return code when rendering or seeking is stopped via ember_player_cancel().
#define EMBER_PLAYER_CANCELLED (-2)

// Playback capabilities — what live-visualization and streaming features this
// song exposes.
typedef struct {
    bool has_tracker;       // tracker/pattern model available
    uint32_t channel_count; // per-channel scopes available; 0 = master only
    uint32_t channel_width; // samples per channel frame: 2 = stereo, 1 = mono; 0 if none
    bool is_progressive;    // true = paced play-while-render streaming; false = renders whole song first
    bool needs_gmdls;       // true = song reads samples from external gm.dls
    bool gmdls_loaded;      // true = gm.dls sample bank was loaded
    uint32_t gmdls_size;    // expected gm.dls byte size for ember_player_set_gmdls_data(); 0 if !needs_gmdls
    uint32_t sample_rate;
    uint32_t total_samples;
    uint32_t master_ring_frames; // power-of-two master ring capacity in frames; 0 = full-song buffer
    uint32_t scope_ring_frames;  // power-of-two scope ring capacity in frames; 0 = full-song buffer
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

// Free player state (cancels and waits for any active background worker or
// already-entered concurrent ember_player_run() thread to exit before freeing
// resources). Callers MUST quiesce all other API calls on `player` (including
// ember_player_join(), ember_player_read(), ember_player_seek(), and any thread
// that has not yet entered ember_player_run()) before calling
// ember_player_destroy(). No-op when `player` is NULL.
void ember_player_destroy(EmPlayer* player);

// Start rendering on a background thread. Calling again after
// ember_player_join() resets guest memory and replays from frame 0; calling
// while a worker or ember_player_run() is still active (or before joining a
// finished background worker) returns -1.
// Returns 0 on success, EMBER_PLAYER_CANCELLED if already cancelled, or -1 on error.
//
// Concurrent ember_player_read() and scope queries are always synchronized:
// progressive songs (caps.is_progressive == true) publish frames incrementally
// with ring backpressure; whole-song renders (caps.is_progressive == false)
// expose all frames once rendering completes.
int32_t ember_player_start(EmPlayer* player);

// Run rendering synchronously on the caller's current thread instead of
// spawning a background thread (alternative to ember_player_start() +
// ember_player_join() for hosts that manage and pin their own decoder thread;
// give the host decoder thread at least 1-2 MiB of stack space for JIT frames).
// Note: on progressive songs (caps.is_progressive == true), ember_player_run()
// blocks once render-ahead reaches ember_player_lead_frames(); another thread
// must drain frames via ember_player_read() or call ember_player_cancel() to
// avoid hanging. Concurrent ember_player_read(), scope queries, and
// ember_player_cancel() from other threads work identically; concurrent
// ember_player_join() / ember_player_destroy() wait for exit once this
// invocation has entered (on a fresh player, observing
// ember_player_frames_available() > 0 proves entry; when reusing a player after
// a completed run, the prior count stays positive until the new run acquires
// the player lock, so callers must join the host thread or use a per-run host
// handshake before destroying). ember_player_seek() and
// ember_player_set_gmdls_data() are unsupported while ember_player_run() is
// active and return -1.
// Returns 0 on success, EMBER_PLAYER_CANCELLED if cancelled, or -1 on error.
int32_t ember_player_run(EmPlayer* player);

// Read up to `num_frames` audio frames starting at `frame_offset` into `out`
// as interleaved stereo float32 (L, R; `out` must hold `num_frames * 2`
// floats). Mono synths are upmixed to stereo and int16 output is converted to
// float32 in [-1.0, 1.0] on the fly. Does not block; returns the number of
// frames actually read (0 if unavailable or evicted from the ring).
uint32_t ember_player_read(EmPlayer* player, uint32_t frame_offset, uint32_t num_frames, float* out);

// Seek playback to `target_frame` (in [0, caps.total_samples]).
//   - Inside the resident ring window: moves the read cursor without resetting.
//   - Ahead of the committed frontier while running: renders unpaced to target.
//   - Behind the ring window or stopped: cancels/joins the worker, resets guest
//     memory (re-seeding song data and gm.dls), and renders unpaced to target.
// Unsupported while ember_player_run() is active (returns -1).
// Returns 0 on success, EMBER_PLAYER_CANCELLED if cancelled, or -1 on error.
int32_t ember_player_seek(EmPlayer* player, uint32_t target_frame);

// Request cooperative cancellation of an active background render so
// ember_player_join() / ember_player_destroy() returns promptly. Thread-safe.
void ember_player_cancel(EmPlayer* player);

// Block until the active render worker (background ember_player_start() or
// synchronous ember_player_run() on another thread) has finished. No-op if not
// running.
// Note: on progressive songs (caps.is_progressive == true), the worker pauses
// once render-ahead reaches ember_player_lead_frames(); drain via
// ember_player_read() or call ember_player_cancel() before joining to avoid
// blocking indefinitely.
void ember_player_join(EmPlayer* player);

// True once the background render worker has finished.
bool ember_player_is_done(const EmPlayer* player);

// Convenience: start, render, and read the full song into `out` as interleaved
// stereo float32 (`total_samples * 2` floats).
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
// window near song start). Written as interleaved stereo float32 (`out` must
// hold `window * 2` floats). Returns frames written.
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

// Inject raw `gm.dls` bytes into a player before ember_player_start() or
// ember_player_run().
// When caps.needs_gmdls is true, `size` must equal caps.gmdls_size (canonical
// Windows gm.dls is 3,440,660 bytes); passing NULL or a mismatched size clears
// any previously auto-loaded bank and returns -1. Returns 0 on success.
int32_t ember_player_set_gmdls_data(EmPlayer* player, const uint8_t* data, uint32_t size);

// ---- Worker thread placement & host hooks ----

typedef enum {
    EMBER_THREAD_RENDER = 0,          // primary background decode worker
    EMBER_THREAD_PARALLEL_HELPER = 1, // HOST_PARALLEL_FOR helper worker
    EMBER_THREAD_BENCH = 2,           // ember_bench() calibration worker
} EmThreadRole;

typedef enum {
    EMBER_THREAD_POLICY_PREFER_BIG = 0, // default: keep workers on high-capacity / P-cores on hybrid CPUs; on Linux,
                                        // HOST_PARALLEL_FOR helpers reset affinity to the allowed/big CPU set
    EMBER_THREAD_POLICY_OS_DEFAULT = 1, // leave thread placement & scheduling entirely to the OS
} EmThreadPolicy;

// Optional callback invoked inside each Ember-spawned worker thread before
// executing EIR code (after the built-in thread policy has been applied).
// `worker_index` is 0 for RENDER/BENCH and 1..N for PARALLEL_HELPER.
// Runs on the worker thread itself so callers may configure CPU affinity,
// priority, uclamp, or QoS directly on the current thread.
//
// Reentrancy: hooks must return promptly and must NOT call Ember operations
// that wait on or destroy their own worker (for example ember_player_join(),
// ember_player_destroy(), or a recursive ember_bench() call).
typedef void (*EmThreadInitCallback)(EmThreadRole role, uint32_t worker_index, void* user_data);

// Configure the process-wide built-in thread placement policy (default:
// EMBER_THREAD_POLICY_PREFER_BIG). Install before starting players.
void ember_set_thread_policy(EmThreadPolicy policy);

// Query the current process-wide thread placement policy.
EmThreadPolicy ember_get_thread_policy(void);

// Install a process-wide thread-init callback (pass NULL to clear).
// The callback is invoked only on Ember-spawned worker threads (RENDER,
// PARALLEL_HELPER, BENCH), not on the caller thread in ember_player_run().
// Registration is synchronized internally so workers never observe a torn
// (cb, user_data) pair, but callers MUST ensure no players (including
// ember_player_run(), which may spawn PARALLEL_HELPER workers) and no
// ember_bench() calls are active before freeing `user_data`.
void ember_set_thread_init_callback(EmThreadInitCallback cb, void* user_data);

// ---- Host performance benchmark & real-time feasibility hint ----

// Host EIR execution throughput calibrated by ember_bench() on the active
// backend (native JIT or C interpreter) under the active thread policy.
typedef struct {
    double single_kwork_per_sec; // calibrated single-thread throughput (kilo-work-units/sec)
    uint32_t parallel_workers;   // effective HOST_PARALLEL_FOR worker count (1 for interpreter)
    bool is_jit;                 // true if measured on native JIT; false for C interpreter
    double bench_ms;             // wall-clock calibration time in milliseconds
} EmBenchResult;

// Real-time decode estimate comparing an EmBenchResult against an EmSong's
// embedded `.emr` cost hints (produced offline by ember_ripper).
// `rt_ratio_peak` conservatively uses single-thread throughput because `.emr`
// records whole-song rather than per-window parallelism; `rt_ratio_avg` and
// `estimated_render_sec` apply the song's `cost_par_pct` parallel speedup.
// Note: the estimate assumes playback runs on the same backend measured by
// `bench` (`assumes_jit == bench->is_jit`); if JIT compilation fails for a
// specific song in ember_player_create() and falls back to the C interpreter,
// a JIT-based estimate does not apply to that fallback.
typedef struct {
    bool has_hint;               // true when the song carries embedded cost hints and bench succeeded
    bool assumes_jit;            // true when computed from a JIT benchmark (false for interpreter)
    bool can_realtime;           // true when rt_ratio_peak >= 1.25 (recommended headroom margin)
    double rt_ratio_peak;        // conservative serial throughput / peak 1 s work rate (>1.0 = faster than RT)
    double rt_ratio_avg;         // estimated effective throughput / whole-song average work rate
    double estimated_render_sec; // estimated wall-clock seconds to render the full song
} EmPerfEstimate;

// Calibrate host EIR throughput by compiling and executing a small built-in
// DSP kernel on a worker thread configured with EMBER_THREAD_BENCH (applying
// the active EmThreadPolicy and EmThreadInitCallback). Takes ~15-30 ms.
// Respects EMBER_EIR_ENGINE=interp.
EmBenchResult ember_bench(void);

// Compare a benchmark result against a song's embedded `.emr` cost hints to
// estimate whether this host can decode the song in real time. Returns a
// zeroed struct (has_hint == false) if either pointer is NULL, bench is empty,
// or the song has no embedded cost hints.
EmPerfEstimate ember_estimate_perf(const EmBenchResult* bench, const EmSong* song);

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
