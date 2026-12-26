#include "ember_player_validate.h"
#include "ember_format.h"
#include "ember_platform.h"

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static bool prog_range_valid(uint64_t base, uint64_t size) {
    return size <= EMBER_PROG_TOP && base <= EMBER_PROG_TOP - size;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static bool song_has_eir(const Ember_Song* song) {
    return song != NULL && song->eir_section != NULL && song->eir_size != 0;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static bool validate_song_header(const Ember_Song* song) {
    if (!song_has_eir(song)) {
        ember_logf(EMBER_LOG_ERROR, "eir_player: no EIR section in Ember file (rip with --eir?)");
        return false;
    }
    if (song->eir_cursor_va == 0 || song->eir_output_va == 0) {
        ember_logf(EMBER_LOG_ERROR, "eir_player: missing EIR-header layout (cursor=0x%x out=0x%x)", song->eir_cursor_va,
                song->eir_output_va);
        return false;
    }
    return true;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static bool validate_ring_capacity(const Ember_Song* song, uint32_t frames, const char* kind) {
    if (frames == 0)
        return true;
    if ((song->eir_flags & EMBER_EIR_FLAG_HOST_COMMIT) == 0) {
        ember_logf(EMBER_LOG_ERROR, "eir_player: %s_ring_frames %u requires EMBER_EIR_FLAG_HOST_COMMIT", kind, frames);
        return false;
    }
    if (!ember_is_valid_ring_frames(frames)) {
        ember_logf(EMBER_LOG_ERROR, "eir_player: invalid %s_ring_frames %u", kind, frames);
        return false;
    }
    return true;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static bool validate_master_ring(const Ember_Song* song) {
    return validate_ring_capacity(song, song->eir_master_ring_frames, "master");
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static bool validate_scope_ring(const Ember_Song* song) {
    if (!validate_ring_capacity(song, song->eir_scope_ring_frames, "scope"))
        return false;
    if (song->eir_scope_ring_frames != 0 && song->eir_scope_channel_count == 0) {
        ember_logf(EMBER_LOG_ERROR, "eir_player: invalid scope_ring_frames %u (ch=0)", song->eir_scope_ring_frames);
        return false;
    }
    return true;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static bool output_format_supported(const Ember_Meta* meta) {
    if (meta->num_channels == 0 || meta->num_channels > 8)
        return false;
    return meta->output_sample_size == 2 || meta->output_sample_size == 4;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint64_t song_output_bytes(const Ember_Song* song) {
    uint64_t frame_bytes = (uint64_t)song->meta.num_channels * song->meta.output_sample_size;
    uint64_t out_frames
        = song->eir_master_ring_frames ? (uint64_t)song->eir_master_ring_frames : (uint64_t)song->meta.total_samples;
    return out_frames * frame_bytes;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static bool validate_song_output_window(const Ember_Song* song) {
    if (!output_format_supported(&song->meta)) {
        ember_logf(EMBER_LOG_ERROR, "eir_player: unsupported output format (%u ch, %u bytes/sample)", song->meta.num_channels,
                song->meta.output_sample_size);
        return false;
    }
    uint64_t out_bytes = song_output_bytes(song);
    if (song->eir_output_va >= EMBER_PROG_TOP || !prog_range_valid(song->eir_output_va, out_bytes)) {
        ember_logf(EMBER_LOG_ERROR, "eir_player: output window [0x%x + %llu) exceeds program memory", song->eir_output_va,
                (unsigned long long)out_bytes);
        return false;
    }
    return true;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static uint64_t song_scope_need_stride(const Ember_Song* song) {
    uint64_t sc_frames
        = song->eir_scope_ring_frames ? (uint64_t)song->eir_scope_ring_frames : (uint64_t)song->meta.total_samples;
    return sc_frames * song->eir_scope_channel_width * sizeof(int16_t);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static bool scope_geometry_valid(const Ember_Song* song) {
    if (song->eir_scope_channel_count > 256 || song->eir_scope_base_va == 0)
        return false;
    if (song->eir_scope_channel_width != 1 && song->eir_scope_channel_width != 2)
        return false;
    return song_scope_need_stride(song) <= song->eir_scope_channel_stride;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static bool validate_song_scope_window(const Ember_Song* song) {
    if (song->eir_scope_channel_count == 0)
        return true;
    if (!scope_geometry_valid(song)) {
        ember_logf(EMBER_LOG_ERROR, "eir_player: invalid scope geometry (ch=%u width=%u stride=0x%x ring=%u)",
                song->eir_scope_channel_count, song->eir_scope_channel_width, song->eir_scope_channel_stride,
                song->eir_scope_ring_frames);
        return false;
    }
    uint64_t sc_bytes = (uint64_t)song->eir_scope_channel_count * song->eir_scope_channel_stride;
    if (song->eir_scope_base_va >= EMBER_PROG_TOP || !prog_range_valid(song->eir_scope_base_va, sc_bytes)) {
        ember_logf(EMBER_LOG_ERROR, "eir_player: scope window [0x%x + %llu) exceeds program memory", song->eir_scope_base_va,
                (unsigned long long)sc_bytes);
        return false;
    }
    return true;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static bool validate_song_pdat_window(const Ember_Song* song) {
    if (!song->player_data || song->player_data_size == 0)
        return true;
    if (!prog_range_valid(song->player_data_base_va, song->player_data_size)) {
        ember_logf(EMBER_LOG_ERROR, "eir_player: PDAT window exceeds program memory");
        return false;
    }
    return true;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static bool gmdls_window_valid(const Ember_Song* song) {
    if (song->eir_gmdls_va == 0 || song->eir_gmdls_size == 0)
        return false;
    if (song->eir_gmdls_size > EMBER_GMDLS_MAX_SIZE)
        return false;
    return prog_range_valid(song->eir_gmdls_va, song->eir_gmdls_size);
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

static bool validate_song_gmdls_window(const Ember_Song* song) {
    if (song->eir_gmdls_va == 0 && song->eir_gmdls_size == 0)
        return true;
    if (!gmdls_window_valid(song)) {
        ember_logf(EMBER_LOG_ERROR, "eir_player: invalid gm.dls window [0x%x + %u)", song->eir_gmdls_va, song->eir_gmdls_size);
        return false;
    }
    return true;
}

///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

bool eir_player_validate_song(const Ember_Song* song) {
    static bool (*const k_checks[])(const Ember_Song*) = {
        validate_song_header,       validate_master_ring,      validate_scope_ring,        validate_song_output_window,
        validate_song_scope_window, validate_song_pdat_window, validate_song_gmdls_window,
    };
    for (size_t i = 0; i < sizeof(k_checks) / sizeof(k_checks[0]); i++) {
        if (!k_checks[i](song))
            return false;
    }
    return true;
}
