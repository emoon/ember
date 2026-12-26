#pragma once

// ember_thread.h — Internal worker thread placement (big.LITTLE / P-core
// preference), thread naming, monotonic timing, and host thread-init hook
// dispatch.

#include <ember/ember.h>

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define EMBER_PARALLEL_MAX_WORKERS 4u

// Classify CPUs from positive capacity/frequency scores (0 = unavailable/not
// allowed). On heterogeneous CPUs (min_score < 85% of max_score), excludes
// only the lowest-capacity little cluster (within 15% of min_score and below
// 85% of max_score), keeping both prime and mid/performance clusters on 3-tier
// SoCs. Sets out_selected[i] = 1 for preferred CPUs, writes their count to
// *out_big_count, and returns 1 if heterogeneous, or 0 if homogeneous/unknown.
int ember_thread_select_big_cpus(const uint32_t* scores, uint32_t count, uint8_t* out_selected,
                                 uint32_t* out_big_count);

// Apply the active built-in thread placement policy (name + P-core/big-core
// affinity or QoS) and then invoke any host EmThreadInitCallback. Call once at
// entry of every Ember-spawned worker thread.
void ember_thread_init_current(EmThreadRole role, uint32_t worker_index);

// Recommended hardware worker count (in [1, max_workers]) for HOST_PARALLEL_FOR,
// respecting the active thread policy: under EMBER_THREAD_POLICY_PREFER_BIG on
// Linux this uses the process baseline affinity union (and big-core subset on
// hybrid CPUs); under EMBER_THREAD_POLICY_OS_DEFAULT it counts the calling
// thread's own allowed CPUs.
uint32_t ember_thread_preferred_worker_count(uint32_t max_workers);

// Effective HOST_PARALLEL_FOR worker count (in [1, max_workers]), honoring
// EMBER_PARALLEL_THREADS when set and falling back to
// ember_thread_preferred_worker_count(max_workers).
uint32_t ember_thread_parallel_worker_count(uint32_t max_workers);

// Monotonic wall-clock timestamp in milliseconds.
double ember_now_ms(void);

#ifdef __cplusplus
}
#endif
