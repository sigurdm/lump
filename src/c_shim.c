/* SPDX-License-Identifier: MIT OR Apache-2.0
 * Clean-room C99 helper shims for stdio hooks and variadic NULL-terminated
 * lifecycle functions (`mp{z,q,f}_{inits,clears}`).
 *
 * Separated from Zig sources because Zig's C variadic ABI support and `<stdio.h>`
 * global `stdin`/`stdout` macros vary across libc targets (glibc, musl, MSVCRT/UCRT).
 */

#include <stdarg.h>
#include <stdio.h>
#include "gmp.h"

/* Resolve C `<stdio.h>` `stdin`/`stdout` macros cleanly across libc targets. */
FILE *lump_internal_stdin(void) {
    return stdin;
}

FILE *lump_internal_stdout(void) {
    return stdout;
}

/* Define `<prefix>_inits` / `__g<prefix>_inits` / `<prefix>_clears` / `__g<prefix>_clears`.
 * Contract (public GNU MP manual): argument list must end with a NULL pointer sentinel
 * (`NULL`, not integer literal `0` in LP64/LLP64 C varargs).
 */
#define DEFINE_INITS_CLEARS(PREFIX, PTR_TYPE, INIT_FN, CLEAR_FN) \
    __GMP_DECLSPEC void PREFIX##_inits(PTR_TYPE x, ...) {        \
        va_list ap;                                              \
        va_start(ap, x);                                         \
        while (x != NULL) {                                      \
            INIT_FN(x);                                          \
            x = va_arg(ap, PTR_TYPE);                            \
        }                                                        \
        va_end(ap);                                              \
    }                                                            \
    __GMP_DECLSPEC void __g##PREFIX##_inits(PTR_TYPE x, ...) {   \
        va_list ap;                                              \
        va_start(ap, x);                                         \
        while (x != NULL) {                                      \
            INIT_FN(x);                                          \
            x = va_arg(ap, PTR_TYPE);                            \
        }                                                        \
        va_end(ap);                                              \
    }                                                            \
    __GMP_DECLSPEC void PREFIX##_clears(PTR_TYPE x, ...) {       \
        va_list ap;                                              \
        va_start(ap, x);                                         \
        while (x != NULL) {                                      \
            CLEAR_FN(x);                                         \
            x = va_arg(ap, PTR_TYPE);                            \
        }                                                        \
        va_end(ap);                                              \
    }                                                            \
    __GMP_DECLSPEC void __g##PREFIX##_clears(PTR_TYPE x, ...) {  \
        va_list ap;                                              \
        va_start(ap, x);                                         \
        while (x != NULL) {                                      \
            CLEAR_FN(x);                                         \
            x = va_arg(ap, PTR_TYPE);                            \
        }                                                        \
        va_end(ap);                                              \
    }

DEFINE_INITS_CLEARS(mpz, mpz_ptr, mpz_init, mpz_clear)
DEFINE_INITS_CLEARS(mpq, mpq_ptr, mpq_init, mpq_clear)
DEFINE_INITS_CLEARS(mpf, mpf_ptr, mpf_init, mpf_clear)
