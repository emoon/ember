#pragma once

// ember_song_internal.h — Internal definition of struct EmSong and reader caps.

#include "ember_format.h"
#include <ember/ember.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Absolute decompression/materialization caps (hostile-input hardening).
#define EMBER_MAX_SECTION_UNCOMP_BYTES (64u * 1024u * 1024u)
#define EMBER_MAX_TOTAL_UNCOMP_BYTES (128u * 1024u * 1024u)

// EIR wire prefix (first 5 bytes of the EIR payload past EmEirHeader).
#define EMBER_EIR_WIRE_MAGIC0 'E'
#define EMBER_EIR_WIRE_MAGIC1 'I'
#define EMBER_EIR_WIRE_MAGIC2 'R'
#define EMBER_EIR_WIRE_MAGIC3 '0'
#define EMBER_EIR_WIRE_VERSION_V6 6u
#define EMBER_EIR_WIRE_VERSION_V7 7u
#define EMBER_EIR_WIRE_PREFIX_SIZE 5u

typedef struct {
    const uint8_t* data;
    uint32_t va;
    uint32_t size;
} EmPdatChunk;

struct EmSong {
    // Info (optional; owned info_buf holds NUL-terminated UTF-8 strings)
    char* info_buf;
    const char* title;
    const char* author;
    const char* comment;

    // Metadata
    EmMeta meta;

    // Musical metadata (optional MUSC section)
    uint16_t music_bpm;
    uint8_t music_key;
    uint8_t music_flags;
    int16_t music_rg_db_x100;
    uint32_t music_rg_peak_x1000000;

    // Player data (owned pdat_section; pdat_chunks covers both PDAT and PDTS)
    uint8_t* pdat_section;
    uint8_t* player_data;
    uint32_t player_data_size;
    uint32_t player_data_base_va;
    EmPdatChunk* pdat_chunks;
    uint32_t pdat_chunk_count;

    // EIR — custom register-IR code payload (EIR0 section).
    uint8_t* eir_section;
    const uint8_t* eir_data;
    uint32_t eir_size;
    uint32_t eir_flat_base_va;
    uint32_t eir_flat_region_size;
    uint32_t eir_output_va;
    uint32_t eir_initial_esp;
    uint32_t eir_cursor_va;
    uint32_t eir_flags;
    uint32_t eir_gmdls_va;
    uint32_t eir_gmdls_size;
    uint32_t eir_scope_channel_count;
    uint32_t eir_scope_channel_width;
    uint32_t eir_scope_base_va;
    uint32_t eir_scope_channel_stride;
    uint32_t eir_master_ring_frames;
    uint32_t eir_scope_ring_frames;
    uint32_t eir_cost_avg_kwork_per_sec;
    uint32_t eir_cost_peak_kwork_per_sec;
    uint32_t eir_cost_par_pct;

    // Tracker model (optional TRAK / TRKX sections).
    int has_tracker;
    EmTracker tracker;
    uint8_t* trak_section;
    uint8_t* trkx_section;

    // Temporary raw file buffer used during ember_load (always freed before returning)
    uint8_t* file_data;
    int32_t file_size;
};

#ifdef __cplusplus
}
#endif
