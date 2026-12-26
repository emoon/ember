// ember_thread.c — Cross-platform worker thread placement (Linux big.LITTLE
// affinity, macOS P-core QoS, Windows EcoQoS opt-out), monotonic timing, and
// host init hooks.

#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#elif !defined(_WIN32) && !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "ember_thread.h"
#include "ember_platform.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <time.h>
#include <unistd.h>
#elif defined(__APPLE__)
#include <pthread.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>
#elif !defined(_WIN32)
#include <pthread.h>
#include <time.h>
#include <unistd.h>
#endif

#define EMBER_MAX_TRACKED_CPUS 256u
#define EMBER_BIG_CORE_THRESHOLD_PCT 85u
#define EMBER_LITTLE_CLUSTER_SLACK_PCT 115u

static EmberAtomicInt s_thread_policy = (int)EMBER_THREAD_POLICY_PREFER_BIG;
static EmThreadInitCallback s_thread_init_cb = NULL;
static void* s_thread_init_ud = NULL;

#if defined(_WIN32)
static SRWLOCK s_thread_init_lock = SRWLOCK_INIT;

static void lock_thread_init_cb(void) {
    AcquireSRWLockExclusive(&s_thread_init_lock);
}

static void unlock_thread_init_cb(void) {
    ReleaseSRWLockExclusive(&s_thread_init_lock);
}
#else
static pthread_mutex_t s_thread_init_lock = PTHREAD_MUTEX_INITIALIZER;

static void lock_thread_init_cb(void) {
    pthread_mutex_lock(&s_thread_init_lock);
}

static void unlock_thread_init_cb(void) {
    pthread_mutex_unlock(&s_thread_init_lock);
}
#endif

void ember_set_thread_policy(EmThreadPolicy policy) {
    int v = (policy == EMBER_THREAD_POLICY_OS_DEFAULT) ? (int)EMBER_THREAD_POLICY_OS_DEFAULT
                                                       : (int)EMBER_THREAD_POLICY_PREFER_BIG;
    ember_atomic_int_store_rel(&s_thread_policy, v);
}

EmThreadPolicy ember_get_thread_policy(void) {
    return (EmThreadPolicy)ember_atomic_int_load_acq(&s_thread_policy);
}

void ember_set_thread_init_callback(EmThreadInitCallback cb, void* user_data) {
    lock_thread_init_cb();
    s_thread_init_cb = cb;
    s_thread_init_ud = user_data;
    unlock_thread_init_cb();
}

static void snapshot_thread_init_callback(EmThreadInitCallback* out_cb, void** out_ud) {
    lock_thread_init_cb();
    *out_cb = s_thread_init_cb;
    *out_ud = s_thread_init_ud;
    unlock_thread_init_cb();
}

static void find_score_bounds(const uint32_t* scores, uint32_t count, uint8_t* out_selected, uint32_t* out_min,
                              uint32_t* out_max) {
    uint32_t max_score = 0u;
    uint32_t min_score = UINT32_MAX;
    for (uint32_t i = 0u; i < count; i++) {
        out_selected[i] = 0u;
        uint32_t s = scores[i];
        if (s == 0u) {
            continue;
        }
        if (s > max_score) {
            max_score = s;
        }
        if (s < min_score) {
            min_score = s;
        }
    }
    *out_min = min_score;
    *out_max = max_score;
}

static int score_is_little_cluster(uint32_t score, uint32_t min_score, uint32_t max_score) {
    uint64_t scaled = (uint64_t)score * 100u;
    uint64_t little_hi = (uint64_t)min_score * EMBER_LITTLE_CLUSTER_SLACK_PCT;
    uint64_t big_lo = (uint64_t)max_score * EMBER_BIG_CORE_THRESHOLD_PCT;
    return scaled <= little_hi && scaled < big_lo;
}

static uint32_t mark_selected_cpus(const uint32_t* scores, uint32_t count, uint32_t min_score, uint32_t max_score,
                                   int is_hetero, uint8_t* out_selected) {
    uint32_t big_count = 0u;
    for (uint32_t i = 0u; i < count; i++) {
        uint32_t s = scores[i];
        if (s > 0u && (!is_hetero || !score_is_little_cluster(s, min_score, max_score))) {
            out_selected[i] = 1u;
            big_count++;
        }
    }
    return big_count;
}

int ember_thread_select_big_cpus(const uint32_t* scores, uint32_t count, uint8_t* out_selected,
                                 uint32_t* out_big_count) {
    if (out_big_count) {
        *out_big_count = 0u;
    }
    if (!scores || !out_selected || count == 0u) {
        return 0;
    }

    uint32_t min_score = 0u;
    uint32_t max_score = 0u;
    find_score_bounds(scores, count, out_selected, &min_score, &max_score);
    if (max_score == 0u) {
        return 0;
    }

    int is_hetero = ((uint64_t)min_score * 100u < (uint64_t)max_score * EMBER_BIG_CORE_THRESHOLD_PCT);
    uint32_t big_count = mark_selected_cpus(scores, count, min_score, max_score, is_hetero, out_selected);
    if (out_big_count) {
        *out_big_count = big_count;
    }
    return is_hetero;
}

static const char* role_thread_name(EmThreadRole role) {
    switch (role) {
        case EMBER_THREAD_RENDER:
            return "ember-render";
        case EMBER_THREAD_PARALLEL_HELPER:
            return "ember-par";
        case EMBER_THREAD_BENCH:
            return "ember-bench";
        default:
            return "ember-worker";
    }
}

static void set_current_thread_name(EmThreadRole role) {
    const char* name = role_thread_name(role);
#if defined(__linux__)
    (void)pthread_setname_np(pthread_self(), name);
#elif defined(__APPLE__)
    (void)pthread_setname_np(name);
#else
    (void)name;
#endif
}

#if defined(__linux__)

static uint32_t s_linux_cpu_scores[EMBER_MAX_TRACKED_CPUS];
static pthread_once_t s_linux_topo_once = PTHREAD_ONCE_INIT;

static uint32_t read_sysfs_u32(const char* path) {
    FILE* f = fopen(path, "r");
    if (!f) {
        return 0u;
    }
    unsigned long val = 0;
    int ok = (fscanf(f, "%lu", &val) == 1);
    fclose(f);
    if (!ok || val == 0 || val > UINT32_MAX) {
        return 0u;
    }
    return (uint32_t)val;
}

static uint32_t probe_linux_cpu_score(uint32_t cpu) {
    char path[128];
    snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u/cpu_capacity", cpu);
    uint32_t cap = read_sysfs_u32(path);
    if (cap != 0u) {
        return cap;
    }
    snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u/cpufreq/cpuinfo_max_freq", cpu);
    return read_sysfs_u32(path);
}

static void init_linux_topology(void) {
    long nconf = sysconf(_SC_NPROCESSORS_CONF);
    uint32_t limit = (nconf > 0 && (uint64_t)nconf < EMBER_MAX_TRACKED_CPUS) ? (uint32_t)nconf : EMBER_MAX_TRACKED_CPUS;
    for (uint32_t cpu = 0u; cpu < limit; cpu++) {
        s_linux_cpu_scores[cpu] = probe_linux_cpu_score(cpu);
    }
}

static int get_linux_baseline_mask(cpu_set_t* out_mask) {
    pthread_once(&s_linux_topo_once, init_linux_topology);
    // Dynamically union the main thread's affinity (getpid()) and the calling
    // thread's affinity (0) for PREFER_BIG, which resets helper affinity:
    // - pinning only a separate render/caller thread (or pinning the main
    //   thread while playback runs on an unpinned thread) does not collapse
    //   HOST_PARALLEL_FOR worker counts or helper placement;
    // - narrowing affinity for all threads (or spawning from a pinned main
    //   thread whose worker inherits the 1-CPU mask) is reflected immediately.
    cpu_set_t main_mask, self_mask;
    CPU_ZERO(&main_mask);
    CPU_ZERO(&self_mask);
    int has_main = (sched_getaffinity(getpid(), sizeof(main_mask), &main_mask) == 0 && CPU_COUNT(&main_mask) > 0);
    int has_self = (sched_getaffinity(0, sizeof(self_mask), &self_mask) == 0 && CPU_COUNT(&self_mask) > 0);
    CPU_ZERO(out_mask);
    if (has_main && has_self) {
        CPU_OR(out_mask, &main_mask, &self_mask);
        return 1;
    }
    if (has_main) {
        *out_mask = main_mask;
        return 1;
    }
    if (has_self) {
        *out_mask = self_mask;
        return 1;
    }
    return 0;
}

static uint32_t collect_allowed_scores(const cpu_set_t* allowed, uint32_t limit, uint32_t* out_scores) {
    memset(out_scores, 0, (size_t)limit * sizeof(uint32_t));
    uint32_t tracked = 0u;
    for (uint32_t cpu = 0u; cpu < limit; cpu++) {
        if (CPU_ISSET((int)cpu, allowed)) {
            out_scores[cpu] = s_linux_cpu_scores[cpu];
            tracked++;
        }
    }
    return tracked;
}

static void populate_cpu_set_from_mask(const uint8_t* selected, uint32_t limit, cpu_set_t* out_set) {
    CPU_ZERO(out_set);
    for (uint32_t cpu = 0u; cpu < limit; cpu++) {
        if (selected[cpu]) {
            CPU_SET((int)cpu, out_set);
        }
    }
}

static int get_linux_self_mask(cpu_set_t* out_mask) {
    pthread_once(&s_linux_topo_once, init_linux_topology);
    CPU_ZERO(out_mask);
    return (sched_getaffinity(0, sizeof(*out_mask), out_mask) == 0 && CPU_COUNT(out_mask) > 0) ? 1 : 0;
}

static int query_linux_big_set_for_mask(const cpu_set_t* allowed, cpu_set_t* out_big_set, uint32_t* out_big_count,
                                        uint32_t* out_allowed_count) {
    uint32_t allowed_count = (uint32_t)CPU_COUNT(allowed);
    *out_allowed_count = allowed_count;

    uint32_t limit = (CPU_SETSIZE < EMBER_MAX_TRACKED_CPUS) ? (uint32_t)CPU_SETSIZE : EMBER_MAX_TRACKED_CPUS;
    uint32_t masked_scores[EMBER_MAX_TRACKED_CPUS];
    uint8_t selected[EMBER_MAX_TRACKED_CPUS];
    uint32_t tracked_allowed = collect_allowed_scores(allowed, limit, masked_scores);
    if (tracked_allowed < allowed_count) {
        // Mask contains CPUs beyond EMBER_MAX_TRACKED_CPUS; keep full mask intact.
        *out_big_set = *allowed;
        *out_big_count = allowed_count;
        return 0;
    }

    uint32_t big_count = 0u;
    int is_hetero = ember_thread_select_big_cpus(masked_scores, limit, selected, &big_count);
    if (is_hetero && big_count > 0u) {
        populate_cpu_set_from_mask(selected, limit, out_big_set);
        *out_big_count = big_count;
        return 1;
    }
    *out_big_set = *allowed;
    *out_big_count = allowed_count;
    return 0;
}

static int query_linux_big_set(int use_baseline_union, cpu_set_t* out_big_set, uint32_t* out_big_count,
                               uint32_t* out_allowed_count) {
    cpu_set_t allowed;
    int ok = use_baseline_union ? get_linux_baseline_mask(&allowed) : get_linux_self_mask(&allowed);
    if (!ok) {
        CPU_ZERO(out_big_set);
        *out_big_count = 0u;
        *out_allowed_count = 0u;
        return 0;
    }
    return query_linux_big_set_for_mask(&allowed, out_big_set, out_big_count, out_allowed_count);
}

static void apply_platform_prefer_big(EmThreadRole role) {
    cpu_set_t target_set;
    uint32_t big_count = 0u;
    uint32_t allowed_count = 0u;
    // Only PARALLEL_HELPER resets affinity to the process baseline union;
    // RENDER and BENCH workers stay strictly within their inherited mask.
    int use_baseline = (role == EMBER_THREAD_PARALLEL_HELPER);
    int is_hetero = query_linux_big_set(use_baseline, &target_set, &big_count, &allowed_count);
    if ((is_hetero || use_baseline) && big_count > 0u) {
        (void)sched_setaffinity(0, sizeof(target_set), &target_set);
    }
}

static uint32_t platform_online_cpus(void) {
    // Under OS_DEFAULT, helper threads inherit the calling thread's affinity
    // mask unchanged, so count only the calling thread's allowed CPUs.
    cpu_set_t self_mask;
    CPU_ZERO(&self_mask);
    if (sched_getaffinity(0, sizeof(self_mask), &self_mask) == 0) {
        int n = CPU_COUNT(&self_mask);
        if (n > 0) {
            return (uint32_t)n;
        }
    }
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    return (ncpu > 0) ? (uint32_t)ncpu : 1u;
}

static uint32_t platform_big_cpus(void) {
    cpu_set_t big_set;
    uint32_t big_count = 0u;
    uint32_t allowed_count = 0u;
    (void)query_linux_big_set(1, &big_set, &big_count, &allowed_count);
    if (big_count > 0u) {
        return big_count;
    }
    return platform_online_cpus();
}

#elif defined(__APPLE__)

static void apply_platform_prefer_big(EmThreadRole role) {
    (void)role;
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
}

static uint32_t platform_online_cpus(void) {
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    return (ncpu > 0) ? (uint32_t)ncpu : 1u;
}

static uint32_t platform_big_cpus(void) {
    int32_t pcores = 0;
    size_t sz = sizeof(pcores);
    if (sysctlbyname("hw.perflevel0.logicalcpu", &pcores, &sz, NULL, 0) == 0 && pcores > 0) {
        return (uint32_t)pcores;
    }
    return platform_online_cpus();
}

#elif defined(_WIN32)

static void apply_platform_prefer_big(EmThreadRole role) {
    (void)role;
#if defined(THREAD_POWER_THROTTLING_EXECUTION_SPEED)
    THREAD_POWER_THROTTLING_STATE throttling;
    memset(&throttling, 0, sizeof(throttling));
    throttling.Version = THREAD_POWER_THROTTLING_CURRENT_VERSION;
    throttling.ControlMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED;
    throttling.StateMask = 0;
    (void)SetThreadInformation(GetCurrentThread(), ThreadPowerThrottling, &throttling, sizeof(throttling));
#endif
}

static uint32_t platform_online_cpus(void) {
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return (si.dwNumberOfProcessors > 0u) ? (uint32_t)si.dwNumberOfProcessors : 1u;
}

static uint32_t platform_big_cpus(void) {
    return platform_online_cpus();
}

#else

static void apply_platform_prefer_big(EmThreadRole role) {
    (void)role;
}

static uint32_t platform_online_cpus(void) {
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    return (ncpu > 0) ? (uint32_t)ncpu : 1u;
}

static uint32_t platform_big_cpus(void) {
    return platform_online_cpus();
}

#endif

void ember_thread_init_current(EmThreadRole role, uint32_t worker_index) {
    set_current_thread_name(role);
    if (ember_get_thread_policy() == EMBER_THREAD_POLICY_PREFER_BIG) {
        apply_platform_prefer_big(role);
    }
    EmThreadInitCallback cb = NULL;
    void* ud = NULL;
    snapshot_thread_init_callback(&cb, &ud);
    if (cb) {
        cb(role, worker_index, ud);
    }
}

uint32_t ember_thread_preferred_worker_count(uint32_t max_workers) {
    if (max_workers <= 1u) {
        return 1u;
    }
    uint32_t n
        = (ember_get_thread_policy() == EMBER_THREAD_POLICY_PREFER_BIG) ? platform_big_cpus() : platform_online_cpus();
    if (n <= 1u) {
        return 1u;
    }
    return (n > max_workers) ? max_workers : n;
}

uint32_t ember_thread_parallel_worker_count(uint32_t max_workers) {
    if (max_workers <= 1u) {
        return 1u;
    }
    char env_buf[32] = { 0 };
    if (ember_getenv_utf8("EMBER_PARALLEL_THREADS", env_buf, sizeof(env_buf)) == 1 && env_buf[0] != '\0') {
        char* end = NULL;
        long v = strtol(env_buf, &end, 10);
        if (end != env_buf) {
            if (v <= 1) {
                return 1u;
            }
            return (v >= (long)max_workers) ? max_workers : (uint32_t)v;
        }
    }
    return ember_thread_preferred_worker_count(max_workers);
}

double ember_now_ms(void) {
#if defined(_WIN32)
    LARGE_INTEGER freq, now;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&now);
    return (freq.QuadPart > 0) ? ((double)now.QuadPart * 1000.0 / (double)freq.QuadPart) : 0.0;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#endif
}
