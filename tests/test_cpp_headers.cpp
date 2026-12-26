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
    if (info.title[0] != '\0' || info.has_tracker) {
        return 1;
    }
    return 0;
}
