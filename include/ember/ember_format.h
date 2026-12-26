#pragma once

#include "ember_types.h"

#ifdef __cplusplus
extern "C" {
#endif

// Ember file magic and version
#define EMBER_MAGIC 0x52424D45 // "EMBR" little-endian
// v4: the WASM section is gone; EIR is the sole code section and carries the
// runtime layout header that used to live in the WASM one (ADR 0005, issue #64).
// v5: engine_id is reserved-must-be-zero (ADR 0006 §8).
#define EMBER_VERSION 5

// The container is forward-compatible: a reader accepts any version up to its
// own and skips section types it does not know (ADR 0006 §7). Only a *newer*
// file is rejected.
//
// engine_id was written as the generator id through v4 and read by nobody, so
// the must-be-zero rule can only bite on files that were written after it
// existed — hence the separate floor rather than a bare `!= 0` check.
#define EMBER_VERSION_ENGINE_ID_RESERVED 5

// Per-section compression algorithms (Ember_SectionEntry.compression).
#define EMBER_COMP_NONE 0 // stored uncompressed
#define EMBER_COMP_ZSTD 1 // zstd frame (decompressed_size known up front)
// 2/3 reserved for zlib/xz should we ever need them.

// Generator IDs (Ember_Meta.generator_id) — which synth driver produced the song.
// Mirrors the GenDriver.generator_id values in tools/gen_*.c.
#define EMBER_GEN_GENERIC 0
#define EMBER_GEN_4KLANG 1
#define EMBER_GEN_OIDOS 2
#define EMBER_GEN_JINGLER 3
#define EMBER_GEN_MENTOR_SYNTH 4 // Mentor's custom x87 synth (Elevated & later TBC intros)
#define EMBER_GEN_CLINKSTER 5    // Clinkster — Blueberry's pre-Jingler precalc synth (Loonies et al.)
#define EMBER_GEN_KKLANGZEUG 6   // .kklangzeug — Gargaj/tsw (Ümlaüt) hand-written x86 asm softsynth
#define EMBER_GEN_SOINTU 7       // Sointu — vsariola's 386/amd64/wasm bytecode-VM fork of 4klang
#define EMBER_GEN_V2 8           // Farbrausch V2 softsynth (detect-only; handled by v2redux)
#define EMBER_GEN_WAVESABRE 9    // WaveSabre — Logicoma's C++ softsynth (SongRenderer + WaveSabreCore)
#define EMBER_GEN_64KLANG 10     // 64klang2/3 — Gopher/Alcatraz modular C++ softsynth
#define EMBER_GEN_QUIVER 11      // Quiver — Revival/Fnuque semi-modular C++ softsynth
#define EMBER_GEN_MVX 12         // MVX — Gargaj / Conspiracy Buzz-based modular C++ softsynth

// Does this synth natively fill the output buffer as it renders (without a
// ripper-generated chunked wrapper), so a player can consume audio before the
// render finishes?
//
// For v1/v2 EIR files, generator_id alone decides this: 4klang, Jingler, and
// Sointu stream natively, while Oidos, Clinkster, .kklangzeug, and mentor_synth
// render monolithically by default. Starting with v3 EIR headers, the ripper
// can also set EMBER_EIR_FLAG_PROGRESSIVE in Ember_EirHeader.flags when it
// wraps a causal monolithic synth in a chunked progressive scheduler; the
// player reports `is_progressive = ember_gen_is_incremental(gen) ||
// ((eir_flags & EMBER_EIR_FLAG_PROGRESSIVE) != 0)`.
//
// Unknown generators default to non-incremental: that costs a wait, whereas the
// wrong guess the other way plays unrendered silence.
// See docs/history/2026-07-28-oidos-render-shape.md.
static inline int ember_gen_is_incremental(u32 generator_id) {
    return generator_id == EMBER_GEN_4KLANG || generator_id == EMBER_GEN_JINGLER || generator_id == EMBER_GEN_SOINTU;
}

// Section type FourCCs (stored as u32 little-endian)
#define EMBER_SECT_INFO 0x4F464E49 // "INFO"
#define EMBER_SECT_META 0x4154454D // "META"
#define EMBER_SECT_PDAT 0x54414450 // "PDAT"
#define EMBER_SECT_TRAK 0x4B415254 // "TRAK" — decoded tracker model (optional; see decode_tracker drivers)
#define EMBER_SECT_TRKX 0x584B5254 // "TRKX" — optional extended tracker metadata & planar streams
#define EMBER_SECT_EIR 0x30524945  // "EIR0" — custom register IR code payload (ADR 0005)

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// File header

typedef struct {
    u32 magic;    // EMBER_MAGIC = 0x52424D45 ("EMBR")
    u8 version;   // EMBER_VERSION
    u8 engine_id; // reserved, must be 0 from EMBER_VERSION_ENGINE_ID_RESERVED on
    u16 section_count;
} Ember_FileHeader;

typedef struct {
    u32 type;              // FourCC
    u32 offset;            // from file start, to the (possibly compressed) payload
    u32 size;              // on-disk payload size in bytes (compressed size if compression != NONE)
    u32 compression;       // EMBER_COMP_* — algorithm used for the on-disk payload
    u32 uncompressed_size; // logical size after decompression (== size when compression == NONE)
} Ember_SectionEntry;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// INFO section (optional metadata)

typedef struct {
    char title[64];
    char author[64];
    char comment[128];
} Ember_Info;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// META section

typedef struct {
    u32 generator_id; // which driver produced this (0 = generic)
    u32 sample_rate;
    u32 total_samples;      // total output sample count
    u32 num_channels;       // output channels (typically 2)
    u32 output_sample_size; // bytes per output sample per channel (4=float32, 2=int16)
    u32 workspace_size;
    u32 buffer_size;
    // Tick-based fields (0 if not applicable)
    u32 samples_per_tick;
    u32 max_ticks;
    // Generator-specific fields (0 if not applicable)
    u32 max_instruments;
    u32 max_patterns;
    u32 pattern_size_shift;
    // VA offsets for flat memory layout (needed by player)
    u32 va_base_ptr; // workspace start VA
    u32 va_buf_ofs;  // buf_ofs VA (buffer = va_buf_ofs + 4)
} Ember_Meta;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// PDAT section — generic player data blob

typedef struct {
    u32 data_size;    // total blob size in bytes
    u32 data_base_va; // original VA base (for debugging/reference)
} Ember_PdatHeader;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// TRAK section — decoded tracker model (optional; tracker generators emit it)
//
// A self-contained, generator-agnostic decode of the synth's pattern/order data
// (see docs/design/playback-metadata-scopes.md). The host needs zero knowledge
// of 4klang's byte layout: it reads the order list and pattern rows directly.
// Adding TRAK is purely additive — older readers skip the unknown section, and a
// newer reader loading a TRAK-less file (Oidos/Jingler, or any pre-TRAK 4klang)
// simply finds no section. No META change / version bump.
//
// On-disk layout: Ember_TrakHeader, then
//   u8          order_list[track_count * order_len]   // [track*order_len + pos]
//   Ember_TrakRow rows[pattern_count * pattern_size]    // [pat*pattern_size + row]

// Row-cell kind classification (mirrors tools/trak_model.h TrakKind; the numeric
// values are pinned here as the on-disk encoding). EMPTY is 0 so a zeroed row
// reads as "no event".
#define EMBER_TRAK_EMPTY 0 // no event this row (the synth's gate/release advances)
#define EMBER_TRAK_NOTE 1  // note trigger; `note` holds the semitone number
#define EMBER_TRAK_HOLD 2  // sustain the currently-playing note unchanged
#define EMBER_TRAK_OFF 3   // explicit note-off (4klang never emits this; EMPTY doubles as off)

typedef struct {
    u8 note; // semitone number — only meaningful when kind == EMBER_TRAK_NOTE
    u8 kind; // EMBER_TRAK_*
} Ember_TrakRow;

typedef struct {
    u32 track_count;      // tracks (4klang: instruments); track index == scope channel
    u32 order_len;        // song length in patterns (order positions per track)
    u32 pattern_size;     // rows per pattern (1 << pattern_size_shift)
    u32 pattern_count;    // distinct patterns (max referenced order index + 1)
    u32 samples_per_tick; // audio samples advanced per row/tick
    u32 sample_rate;      // output sample rate (Hz)
} Ember_TrakHeader;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// TRKX section — optional extended tracker metadata & planar streams
//
// Complements TRAK with per-channel display/capability bitmasks and separate
// planar per-row streams (volume/velocity, instrument/patch/drum, effects).
// Separate byte planes compress better under zstd, let note-only synths
// (4klang, Sointu, mentor_synth) omit TRKX completely, and remain 100%
// backwards-compatible with older readers (which skip unknown sections).
//
// On-disk layout: Ember_TrkxHeader (header_size bytes, 4-byte aligned), then
//   u32 track_flags[track_count]                              // EMBER_TRAK_CH_* bitmask per track
//   followed by each plane enabled in present_planes, in ascending bit order,
//   each with row_count = pattern_count * pattern_size entries indexed
//   [pat*pattern_size + row]:
//     bit 0 (VOL):  u8 vol[row_count]           (0x00 = none; 0x80|(0..127) = MIDI velocity/volume)
//     bit 1 (INST): u8 inst[row_count]          (0x00 = none; 1..255 = 1-based instrument/patch/drum ID)
//     bit 2 (FX):   Ember_TrakFx fx[row_count]  (cmd == 0 = none)

#define EMBER_TRKX_HEADER_SIZE_V1 16u

// Planes physically present in TRKX (Ember_TrkxHeader.present_planes).
#define EMBER_TRKX_PLANE_VOL (1u << 0)  // u8 vol[pattern_count * pattern_size]
#define EMBER_TRKX_PLANE_INST (1u << 1) // u8 inst[pattern_count * pattern_size]
#define EMBER_TRKX_PLANE_FX (1u << 2)   // Ember_TrakFx fx[pattern_count * pattern_size]
#define EMBER_TRKX_PLANES_KNOWN (EMBER_TRKX_PLANE_VOL | EMBER_TRKX_PLANE_INST | EMBER_TRKX_PLANE_FX)

// Per-channel capability/display bitmask (track_flags[track_count]).
#define EMBER_TRAK_CH_NOTE (1u << 0) // pitched note column (C-4 / --- / ===)
#define EMBER_TRAK_CH_VOL (1u << 1)  // velocity / volume column
#define EMBER_TRAK_CH_INST (1u << 2) // per-row instrument / patch / drum ID column
#define EMBER_TRAK_CH_FX (1u << 3)   // effect / automation column
#define EMBER_TRAK_CH_DRUM (1u << 4) // unpitched trigger/drum channel (not a musical pitch)
#define EMBER_TRAK_CH_HEX (1u << 5)  // raw control/modulation track (render values as hex)

// Volume/velocity cell encoding (u8):
//   0x00       = no volume event on this row
//   0x80..0xFF = explicit volume/velocity in [0..127] (value = byte & 0x7F)
#define EMBER_TRAK_VOL_NONE 0x00u
#define EMBER_TRAK_VOL_PRESENT 0x80u
#define EMBER_TRAK_VOL_MASK 0x7Fu

static inline u8 ember_trak_vol_encode(u8 midi_vel) {
    return (u8)(EMBER_TRAK_VOL_PRESENT | (midi_vel & EMBER_TRAK_VOL_MASK));
}

// Normalized effect opcodes (Ember_TrakFx.cmd; 0 = none).
#define EMBER_TRAK_FX_NONE 0u
#define EMBER_TRAK_FX_ARP 1u   // arpeggio
#define EMBER_TRAK_FX_PITCH 2u // pitch bend / slide
#define EMBER_TRAK_FX_CC 3u    // MIDI CC / modulation
#define EMBER_TRAK_FX_PAN 4u   // stereo pan
#define EMBER_TRAK_FX_TEMPO 5u // tempo change
#define EMBER_TRAK_FX_AUTO 6u  // parameter automation event

typedef struct {
    u8 cmd;   // EMBER_TRAK_FX_* (0 = none)
    u8 param; // 8-bit parameter
} Ember_TrakFx;

typedef struct {
    u32 header_size;    // >= EMBER_TRKX_HEADER_SIZE_V1, 4-byte aligned; payload starts at header_size
    u32 track_count;    // must match Ember_TrakHeader.track_count
    u32 present_planes; // bitmask of EMBER_TRKX_PLANE_*
    u32 flags;          // reserved, must be 0
} Ember_TrkxHeader;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// EIR section — custom register IR code payload (ADR 0005)
//
// The sole code section. Layout on disk is Ember_EirHeader followed by the
// serializer's wire format (what eir_module_parse consumes). The header carries
// the flat-memory layout a player needs to set up before entering the code —
// this used to live in the WASM section's header, which is gone along with the
// wasm path (issue #64).

typedef struct {
    u32 header_size;      // bytes of this header; the IR payload starts at header_size
    u32 flat_base_va;     // flat memory base VA (for memory layout setup)
    u32 flat_region_size; // total bytes needed for the flat memory region
    u32 output_va;        // VA where audio output is written (offset into flat memory)
    u32 initial_esp;      // initial ESP value (stack pointer in flat memory)
    // Per-channel scope layout (ADR 0002). The lifted code writes each channel's
    // contribution into a full-length int16 buffer in flat memory during render;
    // these fields let the player read channel c's samples back as scope[c][frame].
    // 4klang taps every instrument's post-pan stereo slot; Oidos taps every track
    // (per-track f64 accumulator shadow, converted to global-peak-scaled stereo
    // int16 by an epilogue). All zero when the song has no per-channel tap (Jingler,
    // or 4klang/Oidos where the tap anchors were not located) — master scope only.
    u32 scope_channel_count;  // number of per-channel buffers (0 = none)
    u32 scope_channel_width;  // samples per channel frame (int16): 2 = stereo, 1 = mono
    u32 scope_base_va;        // channel c buffer at scope_base_va + c*scope_channel_stride
    u32 scope_channel_stride; // bytes per channel buffer (= total_samples * channel_width * 2)
    // VA of the guest's live output write cursor: the stack slot the synth
    // re-writes with its advanced output pointer after each committed frame.
    // The player seeds it with output_va and derives frames_available from it.
    // Which slot that is depends on the synth's entry prologue — 4klang reads
    // and writes back [esp+4], sointu's entry pushes ebp and then the output
    // pointer, so its live slot is 8 bytes BELOW the entry ESP. Files written
    // before this field existed have header_size == EMBER_EIR_HEADER_SIZE_V1;
    // readers must fall back to initial_esp + 4 for those.
    u32 cursor_va;
    // Per-file EIR capability flags (appended after v2; 0 when header_size <
    // EMBER_EIR_HEADER_SIZE_V3).
    u32 flags;
    // External gm.dls sample bank binding (appended after v3; both 0 when
    // absent or header_size < EMBER_EIR_HEADER_SIZE_V4). When non-zero, the
    // player loads a user-supplied gm.dls into flat memory at
    // [gmdls_va, gmdls_va + gmdls_size) before rendering, failing soft (leaving
    // the range zeroed) if gm.dls is unavailable.
    u32 gmdls_va;
    u32 gmdls_size;
    // Bounded power-of-two ring buffer capacities in frames (appended after v4;
    // both 0 when linear full-song storage is used or header_size <
    // EMBER_EIR_HEADER_SIZE_V5). See ADR 0009.
    //   master_ring_frames: power-of-two frames in master output ring at output_va
    //   scope_ring_frames:  power-of-two frames per channel in scope rings at scope_base_va
    u32 master_ring_frames;
    u32 scope_ring_frames;
} Ember_EirHeader;

// Per-file EIR header flags (Ember_EirHeader.flags).
#define EMBER_EIR_FLAG_PROGRESSIVE (1u << 0) // entry commits frames incrementally via cursor_va or HOST_COMMIT
#define EMBER_EIR_FLAG_HOST_COMMIT (1u << 1) // entry yields/publishes frames via EIR v2 HOST_COMMIT(frames)

// Bounded ring-buffer capacity limits (ADR 0006 + ADR 0009).
// Non-zero ring capacities must be powers of two within [MIN, MAX].
#define EMBER_RING_MIN_FRAMES 64u
#define EMBER_RING_MAX_FRAMES (1u << 20)
// Default power-of-two ring capacities emitted by the ripper for progressive
// EIR v2 streaming (~1.49s @ 44.1 kHz; <= 16 MiB total scopes even for 37-51ch).
#define EMBER_DEFAULT_MASTER_RING_FRAMES (1u << 16)
#define EMBER_DEFAULT_SCOPE_RING_MAX_BYTES (16u * 1024u * 1024u)

static inline int ember_is_valid_ring_frames(u32 frames) {
    return frames >= EMBER_RING_MIN_FRAMES && frames <= EMBER_RING_MAX_FRAMES && (frames & (frames - 1u)) == 0u;
}

// Upper bound of guest flat program memory below the private alloca arena.
#define EMBER_PROG_TOP 0xF0000000u

// Canonical Windows Roland/Microsoft General MIDI DLS bank size (3,440,660 B).
// 4klang, Sointu, and Jingler read `drivers/gm.dls` verbatim into flat memory
// and index raw PCM samples by hardcoded byte/sample offsets. Never embedded
// in .emr; the EIR header records only (gmdls_va, gmdls_size) so the player
// can inject a user-supplied gm.dls at runtime.
#define EMBER_GMDLS_SIZE 0x348014u
// Upper bound accepted by readers and players for a header-declared external
// gm.dls bank (ADR 0006 hostile-input hardening).
#define EMBER_GMDLS_MAX_SIZE (16u * 1024u * 1024u)

// Sizes of earlier Ember_EirHeader layouts:
//   V1 (36 B): before cursor_va was appended
//   V2 (40 B): before flags was appended
//   V3 (44 B): before gmdls_va / gmdls_size were appended
//   V4 (52 B): before master_ring_frames / scope_ring_frames were appended
//   V5 (60 B): current layout (ADR 0009)
// Readers accept headers down to V1 and default absent trailing fields.
#define EMBER_EIR_HEADER_SIZE_V1 36
#define EMBER_EIR_HEADER_SIZE_V2 40
#define EMBER_EIR_HEADER_SIZE_V3 44
#define EMBER_EIR_HEADER_SIZE_V4 52
#define EMBER_EIR_HEADER_SIZE_V5 60

#ifdef __cplusplus
}
#endif
