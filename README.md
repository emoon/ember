# Ember

Portable, dependency-free C11 player library for **Ember (`.emr`)** demoscene softsynth music files.

Ember replays software synthesizers extracted from PC 4k/8k/64k intros bit-for-bit without needing the original executable, Windows, or an x86 CPU. Alongside audio playback, it exposes live **tracker pattern data** (`TRAK` / `TRKX`) and **master + per-channel waveform scopes** synchronized to the host's playback position.

> [!WARNING]
> Unlike traditional music players that only parse song data, **Ember executes code embedded in `.emr` files — and by default JIT-compiles that code to native machine instructions in-process** on Linux and macOS (x86-64 and AArch64). Although payloads are validated at load time and run over an OS guard-banded memory reservation, a JIT compiler carries a larger attack surface than a purely data-driven player. Only play `.emr` files from sources you trust, or disable the JIT (`-DEMBER_JIT_ENABLE=OFF` / `EMBER_EIR_ENGINE=interp`) and isolate playback in a sandboxed process when handling untrusted files.

## Features

- **Zero external dependencies** — pure C11 with a vendored minimal `zstd` decompressor (`external/zstd`). No LLVM, no Capstone, no Wasm runtime, no C++ runtime.
- **Fast native JIT + portable C interpreter** — single-pass W^X JIT backends for x86-64 (System V) and AArch64 (AAPCS64, including Apple Silicon `MAP_JIT`), plus a bit-exact C reference interpreter used on Windows and other architectures.
- **Paced ring-buffered streaming & seeking** — background render thread (`ember_player_start`) or host-managed synchronous decode thread (`ember_player_run`), render-ahead pacing, forward/backward seeking (`ember_player_seek`), cooperative cancellation (`ember_player_cancel`), and external `gm.dls` sample bank injection.
- **Host performance calibration & thread placement** — lightweight DSP throughput calibration (`ember_bench`) paired with advisory `.emr` work-cost hints (`ember_song_cost`, `ember_estimate_perf`) to predict real-time decode headroom, plus configurable big-core thread placement (`ember_set_thread_policy`) and worker thread-init hooks (`ember_set_thread_init_callback`).
- **Single public header, C and C++ friendly** — `#include <ember/ember.h>` with `extern "C"` guards, standard `<stdint.h>` types, optional log callback (`ember_set_log_callback`), and both file (`ember_load`) and memory (`ember_load_memory`) loaders.

## Supported Platforms

| Platform | Execution Engine |
|---|---|
| Linux x86-64 / AArch64 | Native EIR JIT + C reference interpreter |
| macOS Apple Silicon / x86-64 | Native EIR JIT (`MAP_JIT`) + C reference interpreter |
| Windows x86-64 / ARM64 (MSVC / MinGW) | Portable C reference interpreter |
| Other POSIX architectures | Portable C reference interpreter |

Set `EMBER_EIR_ENGINE=interp` at runtime or pass `-DEMBER_JIT_ENABLE=OFF` at configure time to force the C interpreter.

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
| `EMBER_JIT_ENABLE` | `ON` (`OFF` on Windows) | Enable native EIR JIT on supported platforms (`OFF` uses the portable C interpreter) |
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
if (!player) {
    ember_free(loaded.song);
    return -1;
}

if (ember_player_start(player) == 0) {
    float pcm[1024 * 2]; // interleaved stereo float32 (L, R)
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
        // send `got` interleaved stereo float32 frames to audio output
        pos += got;
    }
}

ember_player_destroy(player);
ember_free(loaded.song);
```

## License

MIT License — see [LICENSE](LICENSE). Third-party notices (vendored minimal Zstandard decompressor in `external/zstd/`, BSD-3-Clause) are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
