#pragma once

/*
 * ember_log.h — Optional diagnostic logging hook for the Ember library.
 *
 * By default, Ember logs warnings and errors to stderr and suppresses
 * informational messages. Host applications can install a callback to route
 * diagnostics into their own logger, or set the log level to EMBER_LOG_NONE
 * to silence stderr completely.
 */

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    EMBER_LOG_NONE = 0,
    EMBER_LOG_ERROR = 1,
    EMBER_LOG_WARN = 2,
    EMBER_LOG_INFO = 3,
} Ember_LogLevel;

typedef void (*Ember_LogCallback)(Ember_LogLevel level, const char* msg, void* user_data);

/* Install a process-wide log callback (pass NULL to restore default stderr
 * output for levels <= current log level). */
void ember_set_log_callback(Ember_LogCallback cb, void* user_data);

/* Set the maximum log level emitted (default: EMBER_LOG_WARN). */
void ember_set_log_level(Ember_LogLevel level);

/* Query the current maximum log level. */
Ember_LogLevel ember_get_log_level(void);

#ifdef __cplusplus
}
#endif
