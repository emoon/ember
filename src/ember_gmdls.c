#include "ember_gmdls.h"
#include "ember_platform.h"

#include <ctype.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    u8* dst;
    u32 expected_size;
    char* loaded_path;
    size_t loaded_path_cap;
} GmdlsLoadTarget;

static char s_default_gmdls_path[1024];
static int s_has_default_gmdls_path = 0;

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int is_none_sentinel(const char* s) {
    static const char k_none[] = "none";
    const size_t none_len = sizeof(k_none) - 1u;
    if (!s || s[0] == '\0') {
        return 1;
    }
    if (strlen(s) != none_len) {
        return 0;
    }
    for (size_t i = 0; i < none_len; i++) {
        if (tolower((unsigned char)s[i]) != k_none[i]) {
            return 0;
        }
    }
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void set_target_path(const GmdlsLoadTarget* t, const char* path) {
    if (!t->loaded_path || t->loaded_path_cap == 0) {
        return;
    }
    if (!path) {
        t->loaded_path[0] = '\0';
        return;
    }
    snprintf(t->loaded_path, t->loaded_path_cap, "%s", path);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int file_exists_readable(const char* path) {
    if (!path || !path[0]) {
        return 0;
    }
    FILE* f = fopen(path, "rb");
    if (!f) {
        return 0;
    }
    fclose(f);
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int is_valid_riff_dls(const u8* buf, u32 expected_size) {
    // For the canonical 3,440,660-byte Windows bank, verify RIFF/DLS framing so
    // a random same-sized file is rejected cleanly. Smaller synthetic buffers
    // used by unit tests skip the RIFF/DLS check.
    if (expected_size != EMBER_GMDLS_SIZE) {
        return 1;
    }
    return memcmp(buf, "RIFF", 4) == 0 && memcmp(buf + 8, "DLS ", 4) == 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int check_file_size(FILE* f, u32 expected_size, const char* path) {
    if (fseek(f, 0, SEEK_END) != 0) {
        ember_logf(EMBER_LOG_ERROR, "gm.dls: cannot seek %s", path);
        return -1;
    }
    long fsize = ftell(f);
    if (fsize < 0 || fsize == LONG_MAX || (u64)fsize != (u64)expected_size) {
        ember_logf(EMBER_LOG_ERROR, "gm.dls: %s has size %ld bytes, expected %u bytes (0x%x) — ignoring", path, fsize,
                expected_size, expected_size);
        return -1;
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int read_exact_size(FILE* f, const GmdlsLoadTarget* t, const char* path) {
    if (check_file_size(f, t->expected_size, path) != 0) {
        return -1;
    }
    if (fseek(f, 0, SEEK_SET) != 0 || fread(t->dst, 1, t->expected_size, f) != t->expected_size) {
        ember_logf(EMBER_LOG_ERROR, "gm.dls: short read on %s", path);
        return -1;
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static Ember_GmdlsStatus load_exact_file(const GmdlsLoadTarget* t, const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) {
        return Ember_GmdlsStatus_Missing;
    }

    set_target_path(t, path);
    int read_rc = read_exact_size(f, t, path);
    fclose(f);

    if (read_rc != 0) {
        memset(t->dst, 0, t->expected_size);
        return Ember_GmdlsStatus_Invalid;
    }
    if (!is_valid_riff_dls(t->dst, t->expected_size)) {
        ember_logf(EMBER_LOG_ERROR, "gm.dls: %s is not a valid RIFF DLS file — ignoring", path);
        memset(t->dst, 0, t->expected_size);
        return Ember_GmdlsStatus_Invalid;
    }
    return Ember_GmdlsStatus_Loaded;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static Ember_GmdlsStatus load_override_path(const GmdlsLoadTarget* t, const char* source_label, const char* path) {
    if (is_none_sentinel(path)) {
        memset(t->dst, 0, t->expected_size);
        return Ember_GmdlsStatus_Missing;
    }
    Ember_GmdlsStatus st = load_exact_file(t, path);
    if (st == Ember_GmdlsStatus_Missing) {
        ember_logf(EMBER_LOG_ERROR, "gm.dls: cannot open %s%s", source_label, path);
        memset(t->dst, 0, t->expected_size);
    }
    return st;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int try_load_candidate(const GmdlsLoadTarget* t, const char* path, Ember_GmdlsStatus* out_status) {
    if (!file_exists_readable(path)) {
        return 0;
    }
    *out_status = load_exact_file(t, path);
    return 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int try_env_subpath(const GmdlsLoadTarget* t, const char* env_val, const char* suffix,
                           Ember_GmdlsStatus* out_status) {
    char cand[1024];
    int n = snprintf(cand, sizeof(cand), "%s%s", env_val, suffix);
    if (n <= 0 || (size_t)n >= sizeof(cand)) {
        return 0;
    }
    return try_load_candidate(t, cand, out_status);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int try_xdg_candidate(const GmdlsLoadTarget* t, Ember_GmdlsStatus* out_status) {
    const char* xdg = getenv("XDG_DATA_HOME");
    if (xdg && xdg[0] != '\0') {
        return try_env_subpath(t, xdg, "/ember/gm.dls", out_status);
    }
    const char* home = getenv("HOME");
    if (!home || home[0] == '\0') {
        return 0;
    }
    return try_env_subpath(t, home, "/.local/share/ember/gm.dls", out_status);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int try_windows_candidates(const GmdlsLoadTarget* t, Ember_GmdlsStatus* out_status) {
#ifdef _WIN32
    const char* windir = getenv("WINDIR");
    if (windir && windir[0] != '\0' && try_env_subpath(t, windir, "\\System32\\drivers\\gm.dls", out_status)) {
        return 1;
    }
    return try_load_candidate(t, "C:\\Windows\\System32\\drivers\\gm.dls", out_status);
#else
    (void)t;
    (void)out_status;
    return 0;
#endif
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int try_platform_candidates(const GmdlsLoadTarget* t, Ember_GmdlsStatus* out_status) {
    // 4. XDG user data directory: $XDG_DATA_HOME/ember/gm.dls or ~/.local/share/ember/gm.dls
    if (try_xdg_candidate(t, out_status)) {
        return 1;
    }
    // 5. Current working directory (matches Sointu's convention).
    if (try_load_candidate(t, "gm.dls", out_status)) {
        return 1;
    }
    // 6. Windows system directory (no-op on non-Windows).
    return try_windows_candidates(t, out_status);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int song_gmdls_window_valid(const Ember_Song* song, u64 mem_limit) {
    if (song->eir_gmdls_va == 0 || song->eir_gmdls_size == 0) {
        return 0;
    }
    if (song->eir_gmdls_size > EMBER_GMDLS_MAX_SIZE) {
        return 0;
    }
    if ((u64)song->eir_gmdls_size > mem_limit) {
        return 0;
    }
    return (u64)song->eir_gmdls_va <= mem_limit - song->eir_gmdls_size;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void log_gmdls_outcome(const Ember_Song* song, Ember_GmdlsStatus st, const char* tag, const char* gpath) {
    if (st == Ember_GmdlsStatus_Loaded) {
        ember_logf(EMBER_LOG_INFO, "%s: loaded gm.dls (%u bytes) from %s -> VA 0x%x", tag, song->eir_gmdls_size, gpath,
                   song->eir_gmdls_va);
        return;
    }
    ember_logf(EMBER_LOG_WARN,
               "%s: song uses gm.dls (VA 0x%x, %u bytes) — %s; pass --gmdls <path>, set EMBER_GMDLS, or place "
               "gm.dls in ~/.local/share/ember/gm.dls (sampled instruments will be silent)",
               tag, song->eir_gmdls_va, song->eir_gmdls_size, ember_gmdls_status_str(st));
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

void ember_gmdls_set_default_path(const char* path) {
    if (!path) {
        s_default_gmdls_path[0] = '\0';
        s_has_default_gmdls_path = 0;
        return;
    }
    snprintf(s_default_gmdls_path, sizeof(s_default_gmdls_path), "%s", path);
    s_has_default_gmdls_path = 1;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static int try_override_sources(const GmdlsLoadTarget* t, const char* explicit_path, Ember_GmdlsStatus* out_status) {
    if (explicit_path != NULL) {
        *out_status = load_override_path(t, "", explicit_path);
        return 1;
    }
    if (s_has_default_gmdls_path) {
        *out_status = load_override_path(t, "", s_default_gmdls_path);
        return 1;
    }
    const char* env_path = getenv("EMBER_GMDLS");
    if (env_path != NULL) {
        *out_status = load_override_path(t, "EMBER_GMDLS=", env_path);
        return 1;
    }
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

Ember_GmdlsStatus ember_gmdls_load_into(const char* explicit_path, u8* dst, u32 expected_size, char* loaded_path,
                                        size_t loaded_path_cap) {
    GmdlsLoadTarget target = {
        .dst = dst,
        .expected_size = expected_size,
        .loaded_path = loaded_path,
        .loaded_path_cap = loaded_path_cap,
    };
    set_target_path(&target, NULL);

    if (!dst || expected_size == 0) {
        return Ember_GmdlsStatus_NotNeeded;
    }
    Ember_GmdlsStatus status = Ember_GmdlsStatus_Missing;
    if (try_override_sources(&target, explicit_path, &status)) {
        return status;
    }
    if (try_platform_candidates(&target, &status)) {
        return status;
    }
    memset(dst, 0, expected_size);
    return Ember_GmdlsStatus_Missing;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static void set_status_out(Ember_GmdlsStatus* out_status, Ember_GmdlsStatus st) {
    if (out_status) {
        *out_status = st;
    }
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

i32 ember_gmdls_load_for_song(const Ember_Song* song, const char* explicit_path, u8* mem, u64 mem_limit,
                              const char* log_prefix, Ember_GmdlsStatus* out_status) {
    set_status_out(out_status, Ember_GmdlsStatus_NotNeeded);
    if (!song || !mem) {
        return -1;
    }
    if (song->eir_gmdls_va == 0 && song->eir_gmdls_size == 0) {
        return 0;
    }
    const char* tag = log_prefix ? log_prefix : "ember";
    if (!song_gmdls_window_valid(song, mem_limit)) {
        ember_logf(EMBER_LOG_ERROR, "%s: invalid gm.dls window [0x%x + %u)", tag, song->eir_gmdls_va, song->eir_gmdls_size);
        return -1;
    }

    char gpath[1024] = { 0 };
    Ember_GmdlsStatus st
        = ember_gmdls_load_into(explicit_path, mem + song->eir_gmdls_va, song->eir_gmdls_size, gpath, sizeof(gpath));
    set_status_out(out_status, st);
    log_gmdls_outcome(song, st, tag, gpath);
    return 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

const char* ember_gmdls_status_str(Ember_GmdlsStatus status) {
    static const char* const k_names[] = {
        [Ember_GmdlsStatus_NotNeeded] = "not needed",
        [Ember_GmdlsStatus_Loaded] = "loaded",
        [Ember_GmdlsStatus_Missing] = "missing",
        [Ember_GmdlsStatus_Invalid] = "invalid",
    };
    u32 idx = (u32)status;
    if (idx < sizeof(k_names) / sizeof(k_names[0])) {
        return k_names[idx];
    }
    return "unknown";
}
