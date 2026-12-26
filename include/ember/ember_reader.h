#pragma once

// Ember Reader — loads a .emr file into runtime structures for playback

#include "ember_format.h"
#include "ember_types.h"

#ifdef __cplusplus
extern "C" {
#endif

// Decoded tracker model (4klang), loaded from the optional TRAK section. The
// order_list/rows pointers reference into an owned buffer (trak_section, freed by
// ember_free); they are stable for the song's lifetime. All zero / NULL when the
// song has no TRAK section (see Ember_Song.has_tracker).
typedef struct {
    u32 track_count;           // tracks (4klang: instruments); track index == scope channel
    u32 order_len;             // song length in patterns (order positions per track)
    u32 pattern_size;          // rows per pattern (1 << pattern_size_shift)
    u32 pattern_count;         // distinct patterns
    u32 samples_per_tick;      // audio samples advanced per row/tick
    u32 sample_rate;           // output sample rate (Hz)
    const u8* order_list;      // track_count*order_len bytes; [track*order_len + pos]
    const Ember_TrakRow* rows; // pattern_count*pattern_size rows; [pat*pattern_size + row]
    // Optional extended metadata & planar streams (loaded from TRKX when present;
    // all zero/NULL when absent). Every non-NULL plane has pattern_count *
    // pattern_size entries indexed [pat*pattern_size + row].
    u32 present_planes;     // EMBER_TRKX_PLANE_* bitmask of loaded planes
    const u32* track_flags; // track_count entries (EMBER_TRAK_CH_*); NULL => all CH_NOTE
    const u8* vol;          // NULL unless (present_planes & EMBER_TRKX_PLANE_VOL)
    const u8* inst;         // NULL unless (present_planes & EMBER_TRKX_PLANE_INST)
    const Ember_TrakFx* fx; // NULL unless (present_planes & EMBER_TRKX_PLANE_FX)
} Ember_Tracker;

// Per-channel display/capability bitmask for `track`, defaulting to
// EMBER_TRAK_CH_NOTE when no TRKX section is present.
static inline u32 ember_tracker_track_flags(const Ember_Tracker* trk, u32 track) {
    if (!trk || track >= trk->track_count) {
        return 0u;
    }
    return trk->track_flags ? trk->track_flags[track] : EMBER_TRAK_CH_NOTE;
}

// Global tracker cursor at a playback sample: one (order_pos, row) highlights the
// current row across every track (all tracks share the tick clock). At order_pos,
// track t plays pattern order_list[t*order_len + order_pos].
typedef struct {
    u32 order_pos;
    u32 row;
} Ember_TrackerPos;

// Loaded song data (section pointers reference owned decompressed section buffers)
typedef struct {
    // Info (optional)
    char title[64];
    char author[64];
    char comment[128];

    // Metadata
    Ember_Meta meta;

    // Player data (writable view into owned pdat_section; freed by ember_free)
    u8* pdat_section;
    u8* player_data;
    u32 player_data_size;
    u32 player_data_base_va;

    // EIR — custom register-IR code payload (EIR0 section; ADR 0005). The sole
    // code section. eir_section is the owned decompressed buffer (freed by
    // ember_free) and is NULL if the section is absent; eir_data/eir_size point
    // at the serializer wire format inside it (past Ember_EirHeader), which
    // eir_module_parse consumes.
    u8* eir_section;
    const u8* eir_data;
    u32 eir_size;
    // Flat-memory layout from Ember_EirHeader. Zero when there is no EIR section.
    u32 eir_flat_base_va;
    u32 eir_flat_region_size;
    u32 eir_output_va;
    u32 eir_initial_esp;
    u32 eir_cursor_va; // live output write cursor (see Ember_EirHeader.cursor_va)
    u32 eir_flags;     // EMBER_EIR_FLAG_* (0 on pre-v3 headers)
    // External gm.dls sample bank binding (0 when the song does not read gm.dls
    // or on pre-v4 EIR headers).
    u32 eir_gmdls_va;
    u32 eir_gmdls_size;
    // Per-channel scope layout (ADR 0002 / ADR 0009), copied from the EIR header.
    // All zero when the song exposes no per-channel scopes (master scope only).
    u32 eir_scope_channel_count;  // number of per-channel buffers (0 = none)
    u32 eir_scope_channel_width;  // samples per channel frame (int16): 2 = stereo, 1 = mono
    u32 eir_scope_base_va;        // channel c buffer at eir_scope_base_va + c*eir_scope_channel_stride
    u32 eir_scope_channel_stride; // bytes per channel buffer
    // Bounded power-of-two ring capacities (ADR 0009; 0 = legacy linear storage
    // or pre-v5 EIR header).
    u32 eir_master_ring_frames; // power-of-two frames in master output ring
    u32 eir_scope_ring_frames;  // power-of-two frames per channel in scope ring

    // Tracker model (optional TRAK section; emitted by the generators that have a
    // tracker — 4klang, mentor_synth, kklangzeug, clinkster). has_tracker is
    // 0 when the section is absent, leaving `tracker` zeroed. trak_section is the
    // owned decompressed TRAK buffer the tracker pointers reference (freed by
    // ember_free).
    int has_tracker;
    Ember_Tracker tracker;
    u8* trak_section;
    u8* trkx_section;

    // Temporary raw file buffer used during ember_load (always freed before ember_load returns)
    u8* file_data;
    i32 file_size;
} Ember_Song;

// Absolute decompression/materialization caps (ADR 0006 hostile-input hardening).
#define EMBER_MAX_SECTION_UNCOMP_BYTES (64u * 1024u * 1024u)
#define EMBER_MAX_TOTAL_UNCOMP_BYTES (128u * 1024u * 1024u)

// EIR v2 wire prefix (first 5 bytes of the EIR payload past Ember_EirHeader;
// mirrors EIR2_MAGIC0..3 / EIR2_VERSION / EIR2_VERSION_PACKED in tools/ember_eir2.h).
#define EMBER_EIR_WIRE_MAGIC0 'E'
#define EMBER_EIR_WIRE_MAGIC1 'I'
#define EMBER_EIR_WIRE_MAGIC2 'R'
#define EMBER_EIR_WIRE_MAGIC3 '0'
#define EMBER_EIR_WIRE_VERSION_V6 6u
#define EMBER_EIR_WIRE_VERSION_V7 7u
#define EMBER_EIR_WIRE_PREFIX_SIZE 5u

// Outcome of ember_load() (ADR 0006 §7):
//   EMBER_LOAD_OK         — container and runnable EIR payload loaded cleanly
//                           (full bytecode and runtime validation remains in
//                           eir_module_parse() / eir_player_create()).
//   EMBER_LOAD_UNRUNNABLE — container (INFO/META/TRAK/TRKX, plus PDAT if present)
//                           loaded cleanly, but the EIR0 section is absent,
//                           cannot be materialized (corrupt/unknown compression,
//                           size caps), has an unsupported EIR header/wire
//                           version, or fails EIR header/layout validation
//                           (bounds, header size, empty payload, flat-memory/
//                           output/scope/ring/gm.dls checks). song->eir_section
//                           is NULL and song->eir_size is 0.
//   EMBER_LOAD_ERROR      — unreadable file, corrupt container header/section table,
//                           unsupported file version, or corrupt PDAT. song is
//                           already freed and zeroed.
typedef enum {
    EMBER_LOAD_OK = 0,
    EMBER_LOAD_UNRUNNABLE,
    EMBER_LOAD_ERROR,
} Ember_LoadResult;

// Load a .emr file from disk. Call ember_free(song) on both EMBER_LOAD_OK and
// EMBER_LOAD_UNRUNNABLE to release owned buffers (on EMBER_LOAD_ERROR, song is
// already freed and zeroed).
Ember_LoadResult ember_load(Ember_Song* song, const char* path);

// Load a .emr image directly from an in-memory buffer. The caller may free
// `data` immediately after ember_load_memory() returns (owned decompressed
// sections are allocated separately and freed by ember_free()).
Ember_LoadResult ember_load_memory(Ember_Song* song, const void* data, u64 size);

// Free loaded song data
void ember_free(Ember_Song* song);

// Global tracker cursor at a playback sample, using the synth's tick clock:
//   tick = sample / samples_per_tick; order_pos = tick / pattern_size; row = tick % pattern_size
// Returns {0, 0} for a song with no tracker. Past the song's end the (order_pos,
// row) keep advancing per the formula — the caller clamps against order_len if it
// only wants in-song positions.
Ember_TrackerPos ember_tracker_position(const Ember_Song* song, u32 sample);

#ifdef __cplusplus
}
#endif
