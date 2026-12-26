#pragma once

// ember_gmdls.h — optional external gm.dls sample bank discovery & loading
//
// 4klang, Sointu, and Jingler intros that use sampled oscillators read
// Windows' `drivers/gm.dls` (3,440,660 bytes / 0x348014) verbatim into flat
// memory and index PCM samples by hardcoded byte/sample offsets. Because
// gm.dls is copyrighted Roland/Microsoft system data, Ember never embeds it
// in .emr files; instead the EIR header records (gmdls_va, gmdls_size) and
// players load a user-supplied copy at runtime, failing soft (leaving the
// region zeroed) when unavailable.

#include "ember_format.h"
#include "ember_reader.h"
#include "ember_types.h"
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    Ember_GmdlsStatus_NotNeeded = 0, // song does not reference gm.dls
    Ember_GmdlsStatus_Loaded = 1,    // gm.dls validated and copied into flat memory
    Ember_GmdlsStatus_Missing = 2,   // song needs gm.dls, no file found (fail-soft)
    Ember_GmdlsStatus_Invalid = 3,   // file found but unreadable / wrong size / bad header
} Ember_GmdlsStatus;

// Set a process-wide default gm.dls path (used by CLI tools for `--gmdls`).
// Passing NULL clears the default so lookup resumes at EMBER_GMDLS / XDG.
// Passing "" or "none" disables auto-discovery without mutating the process
// environment.
void ember_gmdls_set_default_path(const char* path);

// Discover and load gm.dls directly into `dst[0 .. expected_size)`.
//
// Lookup order:
//   1. `explicit_path` (if non-NULL):
//      - "" or "none" disables auto-discovery (returns Missing).
//      - any other path is used exclusively (no fallback).
//   2. Default path configured via `ember_gmdls_set_default_path()` (same rules).
//   3. `EMBER_GMDLS` environment variable (same rules).
//   4. `$XDG_DATA_HOME/ember/gm.dls` (or `$HOME/.local/share/ember/gm.dls`).
//   5. `./gm.dls`.
//   6. Windows only: `%WINDIR%\System32\drivers\gm.dls`.
//
// On Missing or Invalid, `dst[0 .. expected_size)` is zeroed (fail-soft).
// If `loaded_path` is non-NULL and `loaded_path_cap > 0`, receives the path
// that was loaded (or attempted on Invalid), or "" on Missing.
Ember_GmdlsStatus ember_gmdls_load_into(const char* explicit_path, u8* dst, u32 expected_size, char* loaded_path,
                                        size_t loaded_path_cap);

// Shared consumer helper: validate `song`'s gm.dls window against `mem_limit`,
// load gm.dls into `mem + song->eir_gmdls_va` if needed, and log status under
// `log_prefix`. Returns 0 on success (including fail-soft Missing/Invalid), or
// -1 if the song's header-declared gm.dls window is invalid/out-of-bounds.
i32 ember_gmdls_load_for_song(const Ember_Song* song, const char* explicit_path, u8* mem, u64 mem_limit,
                              const char* log_prefix, Ember_GmdlsStatus* out_status);

// Human-readable one-line status string.
const char* ember_gmdls_status_str(Ember_GmdlsStatus status);

#ifdef __cplusplus
}
#endif
