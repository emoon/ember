// test_cpp_headers.cpp — verify the public Ember header compiles cleanly as C++
// with extern "C" linkage and no C++-incompatible constructs.

#include <ember/ember.h>

static bool check_music_api(const EmSongInfo& info) {
    if (info.bpm != 0u || info.key != EMBER_KEY_UNKNOWN || info.musical_flags != 0u) {
        return false;
    }
    if (info.replaygain_db != 0.0f || info.replaygain_peak != 0.0f) {
        return false;
    }
    if (ember_key_name(EMBER_KEY_UNKNOWN)[0] != '\0') {
        return false;
    }
    return ember_key_name(EMBER_KEY_D_MINOR)[0] == 'D' && ember_key_camelot(EMBER_KEY_A_MINOR)[0] == '8';
}

int main(void) {
    EmLoadResult res = ember_load_memory(nullptr, 0);
    if (res.status != EMBER_LOAD_ERROR || res.song != nullptr) {
        ember_free(res.song);
        return 1;
    }
    EmSongInfo info = ember_song_info(nullptr);
    EmSongCost cost = ember_song_cost(nullptr);
    if (info.title[0] != '\0' || info.has_tracker || cost.cost_avg_kwork_per_sec != 0u) {
        return 1;
    }
    if (!check_music_api(info)) {
        return 1;
    }
    if (ember_get_thread_policy() != EMBER_THREAD_POLICY_PREFER_BIG) {
        return 1;
    }
    ember_set_thread_policy(EMBER_THREAD_POLICY_PREFER_BIG);
    ember_set_thread_init_callback(nullptr, nullptr);
    EmPerfEstimate est = ember_estimate_perf(nullptr, nullptr);
    if (est.has_hint) {
        return 1;
    }
    return 0;
}
