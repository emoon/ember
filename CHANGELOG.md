# Changelog

All notable changes to Ember will be documented in this file.

## [0.1.0] - Unreleased

### Added
- Standalone, zero-dependency C11 player library for `.emr` demoscene softsynth music files (`#include <ember/ember.h>`, CMake target `ember::ember`).
- Vendored minimal Zstandard decompressor (`external/zstd/`).
- Single-pass W^X native EIR JIT backends for Linux/macOS x86-64 (System V) and AArch64 (AAPCS64, including Apple Silicon `MAP_JIT`), plus a bit-exact portable C reference interpreter (used on Windows and other platforms, or when `-DEMBER_JIT_ENABLE=OFF` / `EMBER_EIR_ENGINE=interp`).
- Authoritative C load-time EIR validator and OS guard-banded 4 GiB flat-memory reservation for hostile-input safety.
- Paced ring-buffered streaming (`ember_player_start`), host-managed synchronous decoding (`ember_player_run`), forward/backward seeking (`ember_player_seek`), cooperative cancellation (`ember_player_cancel`), and always-stereo float32 output (`ember_player_read`).
- Live master and per-channel waveform scopes (`ember_player_master_scope`, `ember_player_channel_scope`) and decoded tracker pattern access (`ember_song_tracker`, `ember_tracker_position`).
- External `gm.dls` sample bank discovery and in-memory injection (`ember_set_gmdls_path`, `ember_player_set_gmdls_data`).
- EIR V6 advisory cost hints (`ember_song_cost`), host throughput calibration (`ember_bench`), real-time headroom estimation (`ember_estimate_perf`), and worker thread placement policy / hooks (`ember_set_thread_policy`, `ember_set_thread_init_callback`).
- UTF-8 file paths and environment variables on Windows.
- Self-contained C and C++17 header unit test suite, including seeded EIR fuzzing and opt-in AddressSanitizer (`-DEMBER_ASAN=ON`).
