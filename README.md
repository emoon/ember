# Ember

Portable, dependency-free C11 player library for **Ember (`.emr`)** demoscene softsynth music files.

Ember replays software synthesizers extracted from PC 4k/8k/64k intros bit-for-bit without needing the original executable, Windows, or an x86 CPU. Alongside audio playback, it exposes live **tracker pattern data** (`TRAK` / `TRKX`) and **master + per-channel waveform scopes** synchronized to the host's playback position.

## Features

- **Zero external dependencies** — pure C11 with a vendored minimal `zstd` decompressor (`external/zstd`). No LLVM, no Capstone, no Wasm runtime, no C++ runtime.
- **Fast native JIT + portable C interpreter** — single-pass W^X JIT backends for x86-64 (System V) and AArch64 (AAPCS64, including Apple Silicon `MAP_JIT`), plus a bit-exact C reference interpreter used on Windows and other architectures.
- **Hostile-input hardened** — `.emr` files are treated as untrusted input: container bounds, decompression-bomb caps, and a single authoritative C load-time validator gate every payload before execution over an OS guard-banded 4 GiB flat-memory reservation.
- **Paced ring-buffered streaming & seeking** — background render thread with render-ahead pacing (`HOST_COMMIT`), forward/backward seeking (`eir_player_seek`), cooperative cancellation (`eir_player_cancel`), and external `gm.dls` sample bank injection.
- **C and C++ friendly** — `extern "C"` guards on all public headers, optional log callback (`ember_set_log_callback`), and both file (`ember_load`) and memory (`ember_load_memory`) loaders.

## Supported Platforms

| Platform | Execution Engine |
|---|---|
| Linux x86-64 / AArch64 | Native EIR v2 JIT + C reference interpreter |
| macOS Apple Silicon / x86-64 | Native EIR v2 JIT (`MAP_JIT`) + C reference interpreter |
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

Ember_Song song;
Ember_LoadResult rc = ember_load_memory(&song, file_bytes, file_size);
if (rc != EMBER_LOAD_OK) {
    // EMBER_LOAD_UNRUNNABLE still populates title/author/META/tracker metadata;
    // call ember_free(&song) on both EMBER_LOAD_OK and EMBER_LOAD_UNRUNNABLE.
    if (rc == EMBER_LOAD_UNRUNNABLE) {
        ember_free(&song);
    }
    return -1;
}

EirPlayerState* player = eir_player_create(&song);
if (player && eir_player_start(player) == 0) {
    float pcm[1024 * 2];
    u32 pos = 0;
    while (pos < song.meta.total_samples) {
        u32 got = eir_player_read(player, pos, 1024, pcm);
        if (got > 0) {
            // send `got` interleaved f32 frames to audio output
            pos += got;
        }
    }
}

eir_player_destroy(player);
ember_free(&song);
```

## License

MIT License — see [LICENSE](LICENSE). The vendored minimal Zstandard decompressor in `external/zstd/` is licensed under BSD-3-Clause (see `external/zstd/LICENSE`).
