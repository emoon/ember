#pragma once

// ember_format.h — Internal `.emr` binary container format definitions.

#include <ember/ember.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Ember file magic and version
#define EMBER_MAGIC 0x52424D45u // "EMBR" little-endian
// v4: EIR is the sole code section and carries the runtime layout header.
// v5: engine_id is reserved-must-be-zero.
// v6: adds optional PDTS (sparse player data chunks) and variable-length INFO.
#define EMBER_VERSION 6u

// The container is forward-compatible: a reader accepts any version up to its
// own and skips section types it does not know. Only a newer file is rejected.
#define EMBER_VERSION_ENGINE_ID_RESERVED 5u
#define EMBER_VERSION_PDTS 6u

// Per-section compression algorithms (EmSectionEntry.compression).
#define EMBER_COMP_NONE 0u // stored uncompressed
#define EMBER_COMP_ZSTD 1u // zstd frame (decompressed_size known up front)

// Maximum native output channel count accepted by the reader/player (1 = mono,
// 2 = stereo). Master playback always outputs interleaved stereo float32.
#define EMBER_MAX_OUTPUT_CHANNELS 2u

// Does this synth natively fill the output buffer incrementally (without a
// chunked wrapper), so the ripper can insert paced HOST_COMMIT hooks?
// Runtime streaming capability (EmPlaybackCaps.is_progressive) is determined
// solely by EMBER_EIR_FLAG_HOST_COMMIT in EmEirHeader.flags.
static inline int ember_gen_is_incremental(uint32_t generator_id) {
    return generator_id == EMBER_GEN_4KLANG || generator_id == EMBER_GEN_JINGLER || generator_id == EMBER_GEN_SOINTU;
}

// Section type FourCCs (stored as uint32_t little-endian)
#define EMBER_SECT_INFO 0x4F464E49u // "INFO"
#define EMBER_SECT_META 0x4154454Du // "META"
#define EMBER_SECT_MUSC 0x4353554Du // "MUSC" — optional musical metadata (BPM, key)
#define EMBER_SECT_PDAT 0x54414450u // "PDAT" — contiguous player data blob
#define EMBER_SECT_PDTS 0x53544450u // "PDTS" — sparse player data chunks
#define EMBER_SECT_TRAK 0x4B415254u // "TRAK" — decoded tracker model (optional)
#define EMBER_SECT_TRKX 0x584B5254u // "TRKX" — optional extended tracker metadata & planar streams
#define EMBER_SECT_EIR 0x30524945u  // "EIR0" — custom register IR code payload

// File header

typedef struct {
    uint32_t magic;    // EMBER_MAGIC = 0x52424D45 ("EMBR")
    uint8_t version;   // EMBER_VERSION
    uint8_t engine_id; // reserved, must be 0 from EMBER_VERSION_ENGINE_ID_RESERVED on
    uint16_t section_count;
} EmFileHeader;

typedef struct {
    uint32_t type;              // FourCC
    uint32_t offset;            // from file start, to the (possibly compressed) payload
    uint32_t size;              // on-disk payload size in bytes (compressed size if compression != NONE)
    uint32_t compression;       // EMBER_COMP_* — algorithm used for the on-disk payload
    uint32_t uncompressed_size; // logical size after decompression (== size when compression == NONE)
} EmSectionEntry;

// INFO section (optional variable-length UTF-8 metadata)
//
// On-disk layout: EmInfoHeader, immediately followed by `title_len` bytes of
// UTF-8 title, `author_len` bytes of UTF-8 author, and `comment_len` bytes of
// UTF-8 comment (no NUL terminators on disk). Total uncompressed size must
// equal sizeof(EmInfoHeader) + title_len + author_len + comment_len and be
// <= EMBER_MAX_INFO_BYTES.
#define EMBER_MAX_INFO_BYTES 65536u

typedef struct {
    uint16_t title_len;
    uint16_t author_len;
    uint16_t comment_len;
} EmInfoHeader;

// Legacy v5 fixed-size INFO layout (kept for reading v0.1.0 files).
typedef struct {
    char title[64];
    char author[64];
    char comment[128];
} EmInfoV5;

// META section

typedef struct {
    uint32_t generator_id; // which driver produced this (0 = generic)
    uint32_t sample_rate;
    uint32_t total_samples;      // total output sample count
    uint32_t num_channels;       // output channels (typically 2)
    uint32_t output_sample_size; // bytes per output sample per channel (4=float32, 2=int16)
    uint32_t workspace_size;
    uint32_t buffer_size;
    // Tick-based fields (0 if not applicable)
    uint32_t samples_per_tick;
    uint32_t max_ticks;
    // Generator-specific fields (0 if not applicable)
    uint32_t max_instruments;
    uint32_t max_patterns;
    uint32_t pattern_size_shift;
    // VA offsets for flat memory layout (needed by player)
    uint32_t va_base_ptr; // workspace start VA
    uint32_t va_buf_ofs;  // buf_ofs VA (buffer = va_buf_ofs + 4)
} EmMeta;

// MUSC section — optional musical metadata (BPM, key, ReplayGain 2.0)
//
// On-disk layout: EmMuscHeader (header_size bytes, 4-byte aligned).
// Readers accept header_size >= EMBER_MUSC_HEADER_SIZE_V1 and ignore any
// trailing fields from newer writers; unknown section types are skipped by
// older readers, so emitting MUSC does not require bumping EMBER_VERSION.
#define EMBER_MUSC_HEADER_SIZE_V1 16u
#define EMBER_MUSC_MAX_BYTES 4096u
#define EMBER_MUSC_MAX_BPM 999u
#define EMBER_MUSC_MAX_RG_DB_X100 6000 // +/-60.00 dB
#define EMBER_MUSIC_FLAGS_KNOWN (EMBER_MUSIC_BPM_VARIES | EMBER_MUSIC_KEY_VARIES | EMBER_MUSIC_HAS_REPLAYGAIN)

typedef struct {
    uint32_t header_size;              // >= EMBER_MUSC_HEADER_SIZE_V1, 4-byte aligned
    uint16_t bpm;                      // dominant integer BPM (0 = unknown/beatless)
    uint8_t key;                       // EMBER_KEY_* (0 = unknown, 1..24)
    uint8_t flags;                     // EMBER_MUSIC_* bitmask
    int16_t replaygain_db_x100;        // ReplayGain 2.0 track gain in 0.01 dB (-18 LUFS ref)
    uint16_t reserved;                 // reserved, must be 0
    uint32_t replaygain_peak_x1000000; // sample peak * 1e6 (1000000 == 1.0 full scale; 0 = unknown)
} EmMuscHeader;

// PDAT section — contiguous player data blob

typedef struct {
    uint32_t data_size;    // total blob size in bytes
    uint32_t data_base_va; // original VA base (for debugging/reference)
} EmPdatHeader;

// PDTS section — sparse player data chunks
//
// On-disk layout: EmPdtsHeader, followed by `chunk_count` back-to-back
// (EmPdtsChunkHeader, uint8_t data[size]) records. Avoids materializing large
// interior zero gaps from PE32 images.
#define EMBER_MAX_PDTS_CHUNKS 65536u

typedef struct {
    uint32_t chunk_count;
    uint32_t reserved; // must be 0
} EmPdtsHeader;

typedef struct {
    uint32_t va;   // virtual address of chunk start
    uint32_t size; // byte length of chunk payload immediately following
} EmPdtsChunkHeader;

// TRAK section — decoded tracker model (optional)
//
// On-disk layout: EmTrakHeader, then
//   uint8_t   order_list[track_count * order_len]      // [track*order_len + pos]
//   EmTrakRow rows[pattern_count * pattern_size]       // [pat*pattern_size + row]

typedef struct {
    uint32_t track_count;      // tracks (track index == scope channel)
    uint32_t order_len;        // song length in patterns (order positions per track)
    uint32_t pattern_size;     // rows per pattern (1 << pattern_size_shift)
    uint32_t pattern_count;    // distinct patterns (max referenced order index + 1)
    uint32_t samples_per_tick; // audio samples advanced per row/tick
    uint32_t sample_rate;      // output sample rate (Hz)
} EmTrakHeader;

// TRKX section — optional extended tracker metadata & planar streams
//
// On-disk layout: EmTrkxHeader (header_size bytes, 4-byte aligned), then
//   uint32_t track_flags[track_count]                  // EMBER_TRAK_CH_* bitmask per track
//   followed by each plane enabled in present_planes, in ascending bit order,
//   each with row_count = pattern_count * pattern_size entries indexed
//   [pat*pattern_size + row]:
//     bit 0 (VOL):  uint8_t vol[row_count]
//     bit 1 (INST): uint8_t inst[row_count]
//     bit 2 (FX):   EmTrakFx fx[row_count]

#define EMBER_TRKX_HEADER_SIZE_V1 16u
#define EMBER_TRKX_PLANES_KNOWN (EMBER_TRKX_PLANE_VOL | EMBER_TRKX_PLANE_INST | EMBER_TRKX_PLANE_FX)

static inline uint8_t ember_trak_vol_encode(uint8_t midi_vel) {
    return (uint8_t)(EMBER_TRAK_VOL_PRESENT | (midi_vel & EMBER_TRAK_VOL_MASK));
}

typedef struct {
    uint32_t header_size;    // >= EMBER_TRKX_HEADER_SIZE_V1, 4-byte aligned; payload starts at header_size
    uint32_t track_count;    // must match EmTrakHeader.track_count
    uint32_t present_planes; // bitmask of EMBER_TRKX_PLANE_*
    uint32_t flags;          // reserved, must be 0
} EmTrkxHeader;

// EIR section — custom register IR code payload
//
// The sole code section. Layout on disk is EmEirHeader followed by the
// serializer wire format (consumed by eir_module_parse).

typedef struct {
    uint32_t header_size;      // bytes of this header; the IR payload starts at header_size
    uint32_t flat_base_va;     // flat memory base VA (for memory layout setup)
    uint32_t flat_region_size; // total bytes needed for the flat memory region
    uint32_t output_va;        // VA where audio output is written (offset into flat memory)
    uint32_t initial_esp;      // initial ESP value (stack pointer in flat memory)
    // Per-channel scope layout. All zero when the song has no per-channel tap.
    uint32_t scope_channel_count;  // number of per-channel buffers (0 = none)
    uint32_t scope_channel_width;  // samples per channel frame (int16): 2 = stereo, 1 = mono
    uint32_t scope_base_va;        // channel c buffer at scope_base_va + c*scope_channel_stride
    uint32_t scope_channel_stride; // bytes per channel buffer
    // VA of the guest's live output write cursor (appended in V2).
    uint32_t cursor_va;
    // Per-file EIR capability flags (appended in V3).
    uint32_t flags;
    // External gm.dls sample bank binding (appended in V4).
    uint32_t gmdls_va;
    uint32_t gmdls_size;
    // Bounded power-of-two ring buffer capacities in frames (appended in V5).
    uint32_t master_ring_frames;
    uint32_t scope_ring_frames;
    // Deterministic EIR work-cost hints (appended in V6; 0 = unprofiled).
    // Units: kilo-work-units per second of audio (weighted EIR ops / 1000 / sec).
    uint32_t cost_avg_kwork_per_sec;  // whole-song average work rate
    uint32_t cost_peak_kwork_per_sec; // peak ~1 s sliding-window work rate
    uint32_t cost_par_pct;            // [0..100] percentage of work inside HOST_PARALLEL_FOR
} EmEirHeader;

// Per-file EIR header flags (EmEirHeader.flags).
#define EMBER_EIR_FLAG_PROGRESSIVE \
    (1u << 0) // ripper hint: synth renders chronologically (streaming requires HOST_COMMIT)
#define EMBER_EIR_FLAG_HOST_COMMIT (1u << 1) // entry yields/publishes frames via EIR HOST_COMMIT(frames)

// Bounded ring-buffer capacity limits.
#define EMBER_RING_MIN_FRAMES 64u
#define EMBER_RING_MAX_FRAMES (1u << 20)
#define EMBER_DEFAULT_MASTER_RING_FRAMES (1u << 16)
#define EMBER_DEFAULT_SCOPE_RING_MAX_BYTES (16u * 1024u * 1024u)

static inline int ember_is_valid_ring_frames(uint32_t frames) {
    return frames >= EMBER_RING_MIN_FRAMES && frames <= EMBER_RING_MAX_FRAMES && (frames & (frames - 1u)) == 0u;
}

// Upper bound of guest flat program memory below the private alloca arena.
#define EMBER_PROG_TOP 0xF0000000u

// Canonical Windows Roland/Microsoft General MIDI DLS bank size (3,440,660 B).
#define EMBER_GMDLS_SIZE 0x348014u
// Upper bound accepted by readers and players for a header-declared external gm.dls bank.
#define EMBER_GMDLS_MAX_SIZE (16u * 1024u * 1024u)

// Historical EmEirHeader sizes (readers accept V1..V6 and default absent fields).
#define EMBER_EIR_HEADER_SIZE_V1 36u
#define EMBER_EIR_HEADER_SIZE_V2 40u
#define EMBER_EIR_HEADER_SIZE_V3 44u
#define EMBER_EIR_HEADER_SIZE_V4 52u
#define EMBER_EIR_HEADER_SIZE_V5 60u
#define EMBER_EIR_HEADER_SIZE_V6 72u

#ifdef __cplusplus
}
#endif
