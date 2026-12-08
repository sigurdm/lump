/* SPDX-License-Identifier: MIT OR Apache-2.0
 * Minimal C static compatibility archive (`libgmpxx.a`) for header-only `<gmpxx.h>`.
 * All C++ wrapper classes, expression templates, and stream operators live inline
 * in `<gmpxx.h>` so consumers can link against either `libstdc++` or `libc++` without
 * C++ stdlib ABI mismatch. No `libgmpxx.so.4` / `.dylib` ABI stub is shipped.
 */

#include "gmp.h"

/* Version marker included in the static `libgmpxx.a` compatibility archive. */
const char * const lump_cxx_version = "6.3.0";
