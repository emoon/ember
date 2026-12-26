// test_cpp_headers.cpp — verify all public Ember headers compile cleanly as C++
// with extern "C" linkage and no C++-incompatible constructs.

#include <ember/ember.h>

int main(void) {
    Ember_Song song;
    Ember_LoadResult rc = ember_load_memory(&song, nullptr, 0);
    if (rc != EMBER_LOAD_ERROR) {
        ember_free(&song);
        return 1;
    }
    return 0;
}
