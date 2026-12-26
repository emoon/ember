// test_cpp_headers.cpp — verify the public Ember header compiles cleanly as C++
// with extern "C" linkage and no C++-incompatible constructs.

#include <ember/ember.h>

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
