# Ember

Portable, dependency-free C11 player library for **Ember (`.emr`)** demoscene softsynth music files.

Ember replays software synthesizers extracted from PC 4k/8k/64k intros bit-for-bit without needing the original executable, Windows, or an x86 CPU. Alongside audio playback, it exposes live **tracker pattern data** (`TRAK` / `TRKX`) and **master + per-channel waveform scopes** synchronized to the host's playback position.

## Features

- **Zero external dependencies** — pure C11 with a vendored minimal `zstd` decompressor (`external/zstd`). No LLVM, no Capstone, no Wasm runtime, no C++ runtime.
- **Fast native JIT + portable C interpreter** — single-pass W^X JIT backends for x86-64 (System V) and AArch64 (AAPCS64, including Apple Silicon `MAP_JIT`), plus a bit-exact C reference interpreter used on Windows and other architectures.
- **Hostile-input hardened** — `.emr` files are treated as untrusted input: container bounds, decompression-bomb caps, and a single authoritative C load-time validator gate every payload before execution over an OS guard-banded 4 GiB flat-memory reservation.
- **Paced ring-buffered streaming & seeking** — background render thread with render-ahead pacing (`HOST_COMMIT`), forward/backward seeking (`ember_player_seek`), cooperative cancellation (`ember_player_cancel`), and external `gm.dls` sample bank injection.
- **Single public header, C and C++ friendly** — `#include <ember/ember.h>` with `extern "C"` guards, standard `<stdint.h>` types, optional log callback (`ember_set_log_callback`), and both file (`ember_load`) and memory (`ember_load_memory`) loaders.

## Supported Platforms

| Platform | Execution Engine |
|---|---|
| Linux x86-64 / AArch64 | Native EIR JIT + C reference interpreter |
| macOS Apple Silicon / x86-64 | Native EIR JIT (`MAP_JIT`) + C reference interpreter |
| Windows x86-64 / ARM64 (MSVC / MinGW) | Portable C reference interpreter |
| Other POSIX architectures | Portable C reference interpreter |

Set `EMBER_EIR_ENGINE=interp` at runtime or pass `-DEMBER_DISABLE_EIR_JIT=ON` at configure time to force the C interpreter.

## Building

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### Embedding with CMake

```cmake
add_subdirectory(ember)
target_link_libraries(my_app PRIVATE ember::ember)
```

### CMake Options

| Option | Default | Description |
|---|---|---|
| `EMBER_BUILD_TESTS` | `ON` (top-level) / `OFF` (subproject) | Build and register unit tests |
| `EMBER_DISABLE_EIR_JIT` | `OFF` (`ON` on Windows) | Build with portable C interpreter only |
| `EMBER_ASAN` | `OFF` | Instrument library and tests with AddressSanitizer (GCC/Clang) |

## Quick Usage

```c
#include <ember/ember.h>
#include <time.h> // nanosleep (use Sleep on Windows)

EmLoadResult loaded = ember_load_memory(file_bytes, file_size);
if (loaded.status != EMBER_LOAD_OK) {
    // EMBER_LOAD_UNRUNNABLE still populates metadata/tracker info;
    // ember_free(NULL) is a safe no-op.
    ember_free(loaded.song);
    return -1;
}

EmSongInfo info = ember_song_info(loaded.song);
EmPlayer* player = ember_player_create(loaded.song);
if (!player || info.num_channels == 0 || info.num_channels > 8) {
    ember_player_destroy(player);
    ember_free(loaded.song);
    return -1;
}

EmPlaybackCaps caps = ember_player_caps(player);
if (ember_player_start(player) == 0) {
    // Legacy non-HOST_COMMIT songs require waiting for completion before reading.
    if (!caps.uses_host_commit) {
        ember_player_join(player);
    }

    float pcm[1024 * 8]; // up to 8 channels; each read writes got * info.num_channels floats
    uint32_t pos = 0;
    while (pos < info.total_samples) {
        uint32_t want = info.total_samples - pos;
        if (want > 1024) {
            want = 1024;
        }
        uint32_t got = ember_player_read(player, pos, want, pcm);
        if (got == 0) {
            if (ember_player_is_done(player)) {
                // Retry once in case the worker committed its final chunk and exited
                // between ember_player_read() and ember_player_is_done().
                got = ember_player_read(player, pos, want, pcm);
                if (got == 0) {
                    break; // incomplete render / error or evicted frames
                }
            } else {
                struct timespec pause = { 0, 1000000 }; // 1 ms
                nanosleep(&pause, NULL);
                continue;
            }
        }
        // send `got` interleaved float32 frames (info.num_channels each) to audio output
        pos += got;
    }
}

ember_player_destroy(player);
ember_free(loaded.song);
```

## License

MIT License — see [LICENSE](LICENSE). The vendored minimal Zstandard decompressor in `external/zstd/` is licensed under BSD-3-Clause (see `external/zstd/LICENSE`).
