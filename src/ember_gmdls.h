#pragma once

// ember_gmdls.h — Internal external gm.dls sample bank discovery & loading.

#include "ember_song_internal.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    EmGmdlsStatus_NotNeeded = 0, // song does not reference gm.dls
    EmGmdlsStatus_Loaded = 1,    // gm.dls validated and copied into flat memory
    EmGmdlsStatus_Missing = 2,   // song needs gm.dls, no file found (fail-soft)
    EmGmdlsStatus_Invalid = 3,   // file found but unreadable / wrong size / bad header
} EmGmdlsStatus;

// Discover and load gm.dls directly into `dst[0 .. expected_size)`.
EmGmdlsStatus ember_gmdls_load_into(const char* explicit_path, uint8_t* dst, uint32_t expected_size, char* loaded_path,
                                    size_t loaded_path_cap);

// Validate `song`'s gm.dls window against `mem_limit`, load gm.dls into
// `mem + song->eir_gmdls_va` if needed, and log status under `log_prefix`.
// Returns 0 on success (including fail-soft Missing/Invalid), or -1 if invalid.
int32_t ember_gmdls_load_for_song(const EmSong* song, const char* explicit_path, uint8_t* mem, uint64_t mem_limit,
                                  const char* log_prefix, EmGmdlsStatus* out_status);

// Human-readable one-line status string.
const char* ember_gmdls_status_str(EmGmdlsStatus status);

#ifdef __cplusplus
}
#endif
