/*
 * ember_log.c — Process-wide optional logging dispatch for Ember.
 */

#include "ember_log.h"
#include "ember_platform.h"

#include <stdarg.h>
#include <stdio.h>

static Ember_LogCallback s_log_cb = NULL;
static void* s_log_ud = NULL;
static EmberAtomicInt s_log_level = EMBER_LOG_WARN;

void ember_set_log_callback(Ember_LogCallback cb, void* user_data) {
    s_log_cb = cb;
    s_log_ud = user_data;
}

void ember_set_log_level(Ember_LogLevel level) {
    ember_atomic_int_store_rel(&s_log_level, (int)level);
}

Ember_LogLevel ember_get_log_level(void) {
    return (Ember_LogLevel)ember_atomic_int_load_acq(&s_log_level);
}

void ember_logf(Ember_LogLevel level, const char* fmt, ...) {
    int max_level = ember_atomic_int_load_acq(&s_log_level);
    if ((int)level > max_level || level == EMBER_LOG_NONE) {
        return;
    }

    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);

    Ember_LogCallback cb = s_log_cb;
    if (cb) {
        cb(level, buf, s_log_ud);
        return;
    }
    fprintf(stderr, "%s\n", buf);
}
