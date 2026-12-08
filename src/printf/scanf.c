/* SPDX-License-Identifier: MIT OR Apache-2.0
 * Clean-room formatted input implementation (`gmp_scanf`, `gmp_fscanf`, `gmp_sscanf`,
 * and `va_list` / `__gmp_*` variants).
 *
 * Standards & documentation references:
 * - ISO/IEC 9899:1999 (C99) §7.19.6.2 (`fscanf` / `sscanf` whitespace matching, field
 *   widths, `*` assignment suppression, `%n` byte counting, scansets, `EOF` vs match-failure).
 * - IEEE 754-2008 / 2019 hexadecimal floating-point literals (`0xH.HHHHp±E`) and special
 *   floating tokens (`inf`, `infinity`, `nan`, `nan(n-char-seq)` for standard C float/double).
 * - POSIX.1-2008 Issue 7 positional argument specifiers (`%n$`) and dynamic allocation
 *   modifier (`%ms`, `%mc`, `%m[...]`, returning `malloc`'d buffers owned by the caller).
 * - Public GNU MP 6.3.0 Formatted Input specification: `%Z` (`mpz_t`), `%Q` (`mpq_t`, stored
 *   uncanonicalized directly into `mpq_numref`/`mpq_denref`), `%F` (`mpf_t`), and base-prefix
 *   handling (`%Zi`/`%Qi` auto-detect `0x`/`0`, whereas `%Zx`/`%Qx` reject `0x` prefixes).
 */

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gmp.h"

/* Unified character stream wrapping either `FILE *` or a NUL-terminated string, tracking
 * exact byte consumption `nread` for `%n` conversions.
 */
typedef struct {
    FILE *fp;
    const char *str;
    size_t pos;
    size_t nread;
} InSrc;

/* Consume and return the next input byte (or `EOF`), advancing `in->nread` when non-`EOF`. */
static int in_getc(InSrc *in) {
    int c;
    if (in->fp != NULL) {
        c = fgetc(in->fp);
    } else {
        c = (unsigned char)in->str[in->pos];
        if (c == 0) return EOF;
        in->pos++;
    }
    if (c != EOF) in->nread++;
    return c;
}

/* Single-character pushback matching ISO C99 `ungetc` guarantees; rolls back `in->nread`. */
static void in_ungetc(InSrc *in, int c) {
    if (c == EOF) return;
    if (in->fp != NULL) {
        ungetc(c, in->fp);
    } else if (in->pos > 0) {
        in->pos--;
    }
    if (in->nread > 0) in->nread--;
}

/* Advance past zero or more ASCII whitespace bytes (`isspace`), leaving the next non-space byte unread. */
static int in_skip_ws(InSrc *in) {
    int c;
    while ((c = in_getc(in)) != EOF && isspace((unsigned char)c)) {}
    if (c != EOF) in_ungetc(in, c);
    return c == EOF ? EOF : 0;
}

/* Growable NUL-terminated token buffer backed by a 256-byte caller stack buffer,
 * falling back to geometrically doubling `malloc` when a scanned token exceeds `stack_cap`.
 */
typedef struct {
    char *data;
    size_t len;
    size_t cap;
} DynBuf;

/* Bind `b` to caller-owned `stack[0..stack_cap]` without heap allocation. */
static void db_init(DynBuf *b, char *stack, size_t stack_cap) {
    b->data = stack;
    b->len = 0;
    b->cap = stack_cap;
}

/* Allocate/free scratch storage through GMP's active memory hooks (note: POSIX %m* uses libc malloc/free). */
static void *scanf_mp_alloc(size_t sz) {
    void *(*af)(size_t) = NULL;
    mp_get_memory_functions(&af, NULL, NULL);
    void *p = af ? af(sz ? sz : 1) : NULL;
    if (!p) abort();
    return p;
}

static void scanf_mp_free(void *p, size_t sz) {
    void (*ff)(void *, size_t) = NULL;
    mp_get_memory_functions(NULL, NULL, &ff);
    if (ff) ff(p, sz);
}

/* Return nonzero iff `conv` is a valid integer conversion specifier for `%Z`/`%Q`. */
static int is_int_conv(char conv) {
    return conv == 'd' || conv == 'i' || conv == 'u' ||
           conv == 'o' || conv == 'x' || conv == 'X';
}

/* Append `ch` and NUL-terminate, spilling `b` from `stack` to a doubling `scanf_mp_alloc` buffer on overflow. */
static void db_push(DynBuf *b, char ch, char *stack) {
    if (b->len + 1 >= b->cap) {
        if (b->cap > SIZE_MAX / 2) abort();
        size_t new_cap = b->cap * 2;
        char *nb = (char *)scanf_mp_alloc(new_cap);
        memcpy(nb, b->data, b->len);
        if (b->data != stack) scanf_mp_free(b->data, b->cap);
        b->data = nb;
        b->cap = new_cap;
    }
    b->data[b->len++] = ch;
    b->data[b->len] = 0;
}

/* Free `b->data` if it was promoted out of `stack`. */
static void db_free(DynBuf *b, char *stack) {
    if (b->data != stack) scanf_mp_free(b->data, b->cap);
}

/* Return nonzero iff character `c` is a valid digit in radix `base` (`2`, `8`, `10`, or `16`). */
static int is_digit_in_base(int c, int base) {
    if (c == EOF) return 0;
    if (base == 8) return c >= '0' && c <= '7';
    if (base == 10) return c >= '0' && c <= '9';
    if (base == 16) return isxdigit((unsigned char)c);
    if (base == 2) return c == '0' || c == '1';
    return 0;
}

/* Scan an integer token (optional sign, optional `0`/`0x` prefix, base digits) into `b`.
 * - `base == 0` auto-detects `16` (`0x`/`0X`), `8` (leading `0`), or `10`.
 * - `allow_hex_prefix == 0` for GMP `%Zx`/`%Qx` (GNU MP rejects `0x` unless `%Zi`/`%Qi`),
 *   and `1` for C99 `%x`/`%X`/`%p`.
 * - Respects non-zero field width cap `max_w`; returns `1` iff at least one digit was read.
 */
static int read_int_token(InSrc *in, DynBuf *b, char *stack, int base, size_t max_w, int *out_base, int allow_hex_prefix) {
    size_t rem = max_w ? max_w : (size_t)-1;
    int c = in_getc(in);
    if (c == EOF) return 0;
    rem--;

    int saw_sign = 0;
    if (c == '+' || c == '-') {
        saw_sign = 1;
        if (c == '-') db_push(b, '-', stack);
        if (rem == 0) return 0;
        c = in_getc(in);
        if (c == EOF) return 0;
        rem--;
    }

    int eff_base = base;
    int saw_digit = 0;
    if (c == '0' && (eff_base == 0 || (allow_hex_prefix && eff_base == 16))) {
        if (rem > 0) {
            int c2 = in_getc(in);
            if (c2 == 'x' || c2 == 'X') {
                eff_base = 16;
                rem--;
                c = (rem > 0) ? in_getc(in) : EOF;
                if (c != EOF) rem--;
                if (!is_digit_in_base(c, 16)) {
                    if (c != EOF) in_ungetc(in, c);
                    return 0;
                }
            } else {
                if (c2 != EOF) in_ungetc(in, c2);
                if (eff_base == 0) eff_base = 8;
                db_push(b, '0', stack);
                saw_digit = 1;
                c = (rem > 0) ? in_getc(in) : EOF;
                if (c != EOF) rem--;
            }
        } else {
            if (eff_base == 0) eff_base = 8;
            db_push(b, '0', stack);
            saw_digit = 1;
            c = EOF;
        }
    } else if (eff_base == 0) {
        eff_base = 10;
    }

    while (c != EOF && is_digit_in_base(c, eff_base)) {
        db_push(b, (char)c, stack);
        saw_digit = 1;
        if (rem == 0) {
            c = EOF;
            break;
        }
        c = in_getc(in);
        if (c != EOF) rem--;
    }
    if (c != EOF) in_ungetc(in, c);
    (void)saw_sign;
    *out_base = eff_base;
    return saw_digit;
}

/* Classification of a scanned floating-point token returned by `read_float_token`. */
typedef enum {
    FK_FAIL = 0,
    FK_DEC = 1,
    FK_HEX = 2
} FloatKind;

/* Scan a finite decimal or hexadecimal floating-point literal into `b` within `max_w`
 * (used for `%F*` since `mpf_t` is finite-only; standard C float specifiers delegate to host libc).
 * - On `FK_HEX`, `*out_p_offset` records the index of `'p'`/`'P'` (or `b->len` if exponent omitted).
 */
static FloatKind read_float_token(
    InSrc *in,
    DynBuf *b,
    char *stack,
    size_t max_w,
    size_t *out_p_offset
) {
    *out_p_offset = 0;
    size_t rem = max_w ? max_w : (size_t)-1;
    int c = in_getc(in);
    if (c == EOF) return FK_FAIL;
    rem--;

    if (c == '+' || c == '-') {
        if (c == '-') db_push(b, '-', stack);
        if (rem == 0) return FK_FAIL;
        c = in_getc(in);
        if (c == EOF) return FK_FAIL;
        rem--;
    }

    if (c == '0' && rem > 0) {
        int c2 = in_getc(in);
        if (c2 == 'x' || c2 == 'X') {
            rem--;
            db_push(b, '0', stack);
            db_push(b, (char)c2, stack);

            int saw_hex = 0;
            int saw_dot = 0;
            c = (rem > 0) ? in_getc(in) : EOF;
            if (c != EOF) rem--;
            while (c != EOF) {
                if (isxdigit((unsigned char)c)) {
                    db_push(b, (char)c, stack);
                    saw_hex = 1;
                } else if (c == '.' && !saw_dot) {
                    db_push(b, '.', stack);
                    saw_dot = 1;
                } else {
                    break;
                }
                if (rem == 0) { c = EOF; break; }
                c = in_getc(in);
                if (c != EOF) rem--;
            }

            if (!saw_hex) {
                if (c != EOF) in_ungetc(in, c);
                return FK_FAIL;
            }

            if (c == 'p' || c == 'P') {
                if (rem == 0) return FK_FAIL;
                int p_char = c;
                int next = in_getc(in);
                size_t r2 = rem - 1;
                int sign_ch = 0;
                int d1 = next;
                if (next == '+' || next == '-') {
                    sign_ch = next;
                    if (r2 == 0) return FK_FAIL;
                    d1 = in_getc(in);
                    r2--;
                }
                if (d1 != EOF && isdigit((unsigned char)d1)) {
                    *out_p_offset = b->len;
                    db_push(b, (char)p_char, stack);
                    if (sign_ch) db_push(b, (char)sign_ch, stack);
                    c = d1;
                    rem = r2;
                    while (c != EOF && isdigit((unsigned char)c)) {
                        db_push(b, (char)c, stack);
                        if (rem == 0) { c = EOF; break; }
                        c = in_getc(in);
                        if (c != EOF) rem--;
                    }
                    if (c != EOF) in_ungetc(in, c);
                    return FK_HEX;
                }
                if (d1 != EOF) in_ungetc(in, d1);
                return FK_FAIL;
            }

            *out_p_offset = b->len;
            if (c != EOF) in_ungetc(in, c);
            return FK_HEX;
        }
        if (c2 != EOF) in_ungetc(in, c2);
    }

    int saw_digit = 0;
    int saw_dot = 0;
    while (c != EOF) {
        if (isdigit((unsigned char)c)) {
            db_push(b, (char)c, stack);
            saw_digit = 1;
        } else if (c == '.' && !saw_dot) {
            db_push(b, '.', stack);
            saw_dot = 1;
        } else {
            break;
        }
        if (rem == 0) { c = EOF; break; }
        c = in_getc(in);
        if (c != EOF) rem--;
    }

    if (!saw_digit) {
        if (c != EOF) in_ungetc(in, c);
        return FK_FAIL;
    }

    if (c == 'e' || c == 'E') {
        if (rem == 0) return FK_FAIL;
        int e_char = c;
        int next = in_getc(in);
        size_t r2 = rem - 1;
        int sign_ch = 0;
        int d1 = next;
        if (next == '+' || next == '-') {
            sign_ch = next;
            if (r2 == 0) return FK_FAIL;
            d1 = in_getc(in);
            r2--;
        }
        if (d1 != EOF && isdigit((unsigned char)d1)) {
            db_push(b, (char)e_char, stack);
            if (sign_ch) db_push(b, (char)sign_ch, stack);
            c = d1;
            rem = r2;
            while (c != EOF && isdigit((unsigned char)c)) {
                db_push(b, (char)c, stack);
                if (rem == 0) { c = EOF; break; }
                c = in_getc(in);
                if (c != EOF) rem--;
            }
            if (c != EOF) in_ungetc(in, c);
            return FK_DEC;
        }
        if (d1 != EOF) in_ungetc(in, d1);
        return FK_FAIL;
    }

    if (c != EOF) in_ungetc(in, c);
    return FK_DEC;
}

/* C99 scanf length modifier tag (GMP type modifiers `Z`/`Q`/`F` are handled separately). */
typedef enum {
    SLEN_NONE, SLEN_HH, SLEN_H, SLEN_L, SLEN_LL, SLEN_J, SLEN_Z, SLEN_T, SLEN_CAP_L
} ScanLen;

/* Upper bound on POSIX `%n$` destination slot index (`1..SCAN_MAX_POS_ARGS`). */
#define SCAN_MAX_POS_ARGS 4096

/* Parse optional `n$` positional index prefix (advances `*pp` iff terminated by `$`). */
/* Returns: >0 positional index (1..SCAN_MAX_POS_ARGS), 0 if not positional, -1 if invalid ($ with 0 or >limit). */
static int parse_scanf_pos_index(const char **pp) {
    const char *q = *pp;
    if (!isdigit((unsigned char)*q)) return 0;
    int leading_zero = (*q == '0');
    unsigned long idx = 0;
    while (isdigit((unsigned char)*q)) {
        unsigned long d = (unsigned long)(*q - '0');
        if (idx <= SCAN_MAX_POS_ARGS) idx = idx * 10 + d;
        q++;
    }
    if (*q != '$') return 0;
    *pp = q + 1;
    if (leading_zero || idx == 0 || idx > SCAN_MAX_POS_ARGS) return -1;
    return (int)idx;
}

/* Advance `*pp` past a `[...]` scanset pattern (respecting leading `^` and literal `]`). */
static void skip_scanset_pattern(const char **pp) {
    const char *p = *pp;
    if (*p == '^') p++;
    if (*p == ']') p++;
    while (*p != 0 && *p != ']') p++;
    if (*p == ']') p++;
    *pp = p;
}

/* Pre-validate `fmt` positional structure before consuming any input bytes.
 * Rejects mixing positional and sequential arguments, suppressed `%*n$`, gaps in `1..max_arg`,
 * and indices `0` or `> SCAN_MAX_POS_ARGS` (stack tracking up to 64 slots, `malloc` above).
 */
static int validate_scanf_positional(const char *fmt, int *out_has_pos, int *out_max_arg) {
    *out_has_pos = 0;
    *out_max_arg = 0;

    int seen_pos = 0;
    int seen_seq = 0;
    int max_arg = 0;

    unsigned char stack_seen[65];
    unsigned char *seen = stack_seen;
    int cap = 65;
    memset(seen, 0, (size_t)cap);

    const char *p = fmt;
    int ok = 1;
    while (*p != 0) {
        if (isspace((unsigned char)*p)) { p++; continue; }
        if (*p != '%') { p++; continue; }
        p++;
        if (*p == '%') { p++; continue; }

        int pos = parse_scanf_pos_index(&p);
        if (pos < 0) { ok = 0; break; }

        int sup = 0;
        if (*p == '*') { sup = 1; p++; }
        while (isdigit((unsigned char)*p)) p++;
        if (*p == 'm') p++;
        if (*p == 'Z' || *p == 'Q' || *p == 'F') p++;
        else if (*p == 'h') { p++; if (*p == 'h') p++; }
        else if (*p == 'l') { p++; if (*p == 'l') p++; }
        else if (*p == 'j' || *p == 'z' || *p == 't' || *p == 'L') p++;

        char conv = *p;
        if (conv == 0) break;
        p++;
        if (conv == '[') skip_scanset_pattern(&p);

        if (sup) {
            if (pos != 0) { ok = 0; break; }
            continue;
        }
        if (pos > 0) {
            seen_pos = 1;
            if (seen_seq) { ok = 0; break; }
            if (pos > max_arg) max_arg = pos;
            if (pos >= cap) {
                int new_cap = cap;
                while (new_cap <= pos) new_cap *= 2;
                if (new_cap > SCAN_MAX_POS_ARGS + 1) new_cap = SCAN_MAX_POS_ARGS + 1;
                unsigned char *ns = (unsigned char *)scanf_mp_alloc((size_t)new_cap);
                memcpy(ns, seen, (size_t)cap);
                memset(ns + cap, 0, (size_t)(new_cap - cap));
                if (seen != stack_seen) scanf_mp_free(seen, (size_t)cap);
                seen = ns;
                cap = new_cap;
            }
            seen[pos] = 1;
        } else {
            seen_seq = 1;
            if (seen_pos) { ok = 0; break; }
        }
    }

    if (ok && seen_pos) {
        for (int i = 1; i <= max_arg; i++) {
            if (!seen[i]) { ok = 0; break; }
        }
    }

    if (seen != stack_seen) scanf_mp_free(seen, (size_t)cap);
    if (!ok) return 0;
    *out_has_pos = seen_pos;
    *out_max_arg = seen_pos ? max_arg : 0;
    return 1;
}

/* Retrieve the output pointer for a conversion from either pre-captured `ptrs[pos_idx]` or `ap`. */
static void *scanf_next_ptr(int suppress, int pos_idx, void *const *ptrs, va_list *ap) {
    if (suppress) return NULL;
    if (ptrs != NULL) return ptrs[pos_idx];
    return va_arg(*ap, void *);
}

/* Convert a scanned `FK_HEX` token (`[+-]0xH[.H][p±D]`) into `mpf_t`.
 * - Parses base-10 binary exponent via `strtoll` clamped to `±(LONG_MAX / 4)` with `ERANGE`
 *   checking so huge exponents cannot overflow or trigger signed negation UB.
 * - Strips `"0x"`/`"0X"` in place while preserving any leading `'-'`, parses exact base-16
 *   mantissa via `mpf_set_str(..., 16)`, and scales by `2^exp2` (`mpf_mul_2exp` / `mpf_div_2exp`,
 *   computing negative bit count as `(mp_bitcnt_t)(-(exp2 + 1)) + 1UL`).
 */
static void assign_mpf_hex(mpf_ptr f, DynBuf *b, size_t p_off) {
    long long exp2 = 0;
    if (p_off < b->len) {
        errno = 0;
        exp2 = strtoll(b->data + p_off + 1, NULL, 10);
        const long long max_exp2 = (long long)(LONG_MAX / 4);
        if (exp2 > max_exp2 || (errno == ERANGE && exp2 == LLONG_MAX)) exp2 = max_exp2;
        else if (exp2 < -max_exp2 || (errno == ERANGE && exp2 == LLONG_MIN)) exp2 = -max_exp2;
        b->data[p_off] = 0;
    }

    char *mant = b->data;
    if (mant[0] == '-') {
        /* b->data starts with "-0x" or "-0X" */
        mant += 2;
        mant[0] = '-';
    } else {
        /* b->data starts with "0x" or "0X" */
        mant += 2;
    }

    mpf_set_str(f, mant, 16);
    if (mpf_sgn(f) != 0 && exp2 != 0) {
        if (exp2 > 0) {
            mpf_mul_2exp(f, f, (mp_bitcnt_t)exp2);
        } else {
            mp_bitcnt_t shift = (mp_bitcnt_t)(-(exp2 + 1)) + 1UL;
            mpf_div_2exp(f, f, shift);
        }
    }
}

/* Core scanf engine shared by all `gmp_*scanf` input sources.
 * - Validates positional arguments up front (`validate_scanf_positional`) and snapshots pointer
 *   slots `1..max_arg` before matching.
 * - `%Q` splits any field width across `num`, `'/'`, and `den`, defaulting absent denominator to `1`
 *   and intentionally leaving `q` uncanonicalized per GNU MP 6.3.0.
 * - POSIX `%m` (`%ms`, `%mc`, `%m[...]`) rejects GMP/length modifiers and owns a temporary `malloc`
 *   buffer that is freed on EOF, match failure, or OOM without clobbering the caller's pointer.
 * - `%n` writes `in->nread` without skipping leading whitespace or incrementing `assigned`.
 * - Returns `EOF` on input failure before the first assignment (`assigned == 0 && any_eof`).
 */
static int mp_doscanf(InSrc *in, const char *fmt, va_list ap_in) {
    int has_pos = 0;
    int max_arg = 0;
    if (!validate_scanf_positional(fmt, &has_pos, &max_arg)) {
        return 0;
    }

    va_list ap;
    va_copy(ap, ap_in);

    void *stack_ptrs[65];
    void **ptrs = NULL;
    size_t ptrs_bytes = 0;
    if (has_pos) {
        if (max_arg < 65) {
            ptrs = stack_ptrs;
        } else {
            ptrs_bytes = (size_t)(max_arg + 1) * sizeof(void *);
            ptrs = (void **)scanf_mp_alloc(ptrs_bytes);
        }
        ptrs[0] = NULL;
        for (int i = 1; i <= max_arg; i++) {
            ptrs[i] = va_arg(ap, void *);
        }
    }

    int assigned = 0;
    int any_eof = 0;
    const char *p = fmt;

    while (*p != 0) {
        if (isspace((unsigned char)*p)) {
            while (isspace((unsigned char)*p)) p++;
            in_skip_ws(in);
            continue;
        }
        if (*p != '%') {
            int c = in_getc(in);
            if (c == EOF) { any_eof = 1; break; }
            if (c != (unsigned char)*p) {
                in_ungetc(in, c);
                break;
            }
            p++;
            continue;
        }
        p++;
        if (*p == '%') {
            if (in_skip_ws(in) == EOF) {
                if (assigned == 0) any_eof = 1;
                break;
            }
            int c = in_getc(in);
            if (c == EOF) {
                if (assigned == 0) any_eof = 1;
                break;
            }
            if (c != '%') { in_ungetc(in, c); break; }
            p++;
            continue;
        }

        int pos_idx = parse_scanf_pos_index(&p);
        if (pos_idx < 0) break;

        int suppress = 0;
        if (*p == '*') { suppress = 1; p++; }

        size_t width = 0;
        while (isdigit((unsigned char)*p)) {
            size_t d = (size_t)(*p - '0');
            if (width <= (SIZE_MAX - d) / 10) width = width * 10 + d;
            p++;
        }

        int alloc_m = 0;
        if (*p == 'm') {
            alloc_m = 1;
            p++;
        }

        char mp_mod = 0;
        ScanLen slen = SLEN_NONE;
        if (*p == 'Z' || *p == 'Q' || *p == 'F') {
            mp_mod = *p++;
        } else if (*p == 'h') {
            p++;
            if (*p == 'h') { slen = SLEN_HH; p++; } else slen = SLEN_H;
        } else if (*p == 'l') {
            p++;
            if (*p == 'l') { slen = SLEN_LL; p++; } else slen = SLEN_L;
        } else if (*p == 'j') { slen = SLEN_J; p++; }
        else if (*p == 'z') { slen = SLEN_Z; p++; }
        else if (*p == 't') { slen = SLEN_T; p++; }
        else if (*p == 'L') { slen = SLEN_CAP_L; p++; }

        char conv = *p;
        if (conv == 0) break;
        p++;

        if (alloc_m && (mp_mod != 0 || slen != SLEN_NONE ||
                        (conv != 's' && conv != 'c' && conv != '['))) {
            break;
        }

        if (conv == 'n') {
            void *ptr = scanf_next_ptr(suppress, pos_idx, ptrs, &ap);
            if (ptr != NULL) {
                switch (slen) {
                    case SLEN_HH: *(signed char *)ptr = (signed char)in->nread; break;
                    case SLEN_H: *(short *)ptr = (short)in->nread; break;
                    case SLEN_L: *(long *)ptr = (long)in->nread; break;
                    case SLEN_LL: *(long long *)ptr = (long long)in->nread; break;
                    case SLEN_J: *(intmax_t *)ptr = (intmax_t)in->nread; break;
                    case SLEN_Z: *(size_t *)ptr = in->nread; break;
                    case SLEN_T: *(ptrdiff_t *)ptr = (ptrdiff_t)in->nread; break;
                    default: *(int *)ptr = (int)in->nread; break;
                }
            }
            continue;
        }

        if (conv != 'c' && conv != '[') {
            if (in_skip_ws(in) == EOF) {
                if (assigned == 0) any_eof = 1;
                break;
            }
        }

        if (mp_mod == 'Z') {
            if (!is_int_conv(conv)) break;
            int base = (conv == 'i') ? 0 : (conv == 'o' ? 8 : ((conv == 'x' || conv == 'X') ? 16 : 10));
            char stack[256];
            DynBuf b;
            db_init(&b, stack, sizeof(stack));
            int out_base = base;
            int ok = read_int_token(in, &b, stack, base, width, &out_base, 0);
            if (!ok) {
                db_free(&b, stack);
                break;
            }
            if (!suppress) {
                mpz_ptr z = (mpz_ptr)scanf_next_ptr(suppress, pos_idx, ptrs, &ap);
                mpz_set_str(z, b.data, out_base);
                assigned++;
            }
            db_free(&b, stack);
        } else if (mp_mod == 'Q') {
            if (!is_int_conv(conv)) break;
            int base = (conv == 'i') ? 0 : (conv == 'o' ? 8 : ((conv == 'x' || conv == 'X') ? 16 : 10));
            char stack1[256];
            DynBuf bn;
            db_init(&bn, stack1, sizeof(stack1));
            int bn_base = base;
            size_t start_nread = in->nread;
            if (!read_int_token(in, &bn, stack1, base, width, &bn_base, 0)) {
                db_free(&bn, stack1);
                break;
            }
            size_t used_w = in->nread - start_nread;
            int has_den = 0;
            char stack2[256];
            DynBuf bd;
            db_init(&bd, stack2, sizeof(stack2));
            int bd_base = base;

            if (width == 0 || used_w < width) {
                int sl = in_getc(in);
                if (sl == '/') {
                    size_t rem_w = width ? (width - used_w - 1) : 0;
                    if (width == 0 || rem_w > 0) {
                        if (read_int_token(in, &bd, stack2, base, rem_w, &bd_base, 0)) {
                            has_den = 1;
                        } else {
                            db_free(&bn, stack1);
                            db_free(&bd, stack2);
                            break;
                        }
                    } else {
                        in_ungetc(in, sl);
                    }
                } else if (sl != EOF) {
                    in_ungetc(in, sl);
                }
            }

            if (!suppress) {
                mpq_ptr q = (mpq_ptr)scanf_next_ptr(suppress, pos_idx, ptrs, &ap);
                mpz_set_str(mpq_numref(q), bn.data, bn_base);
                if (has_den) mpz_set_str(mpq_denref(q), bd.data, bd_base);
                else mpz_set_ui(mpq_denref(q), 1);
                assigned++;
            }
            db_free(&bn, stack1);
            db_free(&bd, stack2);
        } else if (mp_mod == 'F') {
            if (conv != 'f' && conv != 'e' && conv != 'E' &&
                conv != 'g' && conv != 'G' && conv != 'a' && conv != 'A') {
                break;
            }
            char stack[256];
            DynBuf b;
            db_init(&b, stack, sizeof(stack));
            size_t p_off = 0;
            FloatKind fk = read_float_token(in, &b, stack, width, &p_off);
            if (fk == FK_FAIL) {
                db_free(&b, stack);
                break;
            }
            if (!suppress) {
                mpf_ptr f = (mpf_ptr)scanf_next_ptr(suppress, pos_idx, ptrs, &ap);
                if (fk == FK_HEX) assign_mpf_hex(f, &b, p_off);
                else mpf_set_str(f, b.data, 10);
                assigned++;
            }
            db_free(&b, stack);
        } else if (conv == 'c') {
            size_t cnt = width ? width : 1;
            void *dst_ptr = scanf_next_ptr(suppress, pos_idx, ptrs, &ap);
            char *dst = (!suppress && !alloc_m) ? (char *)dst_ptr : NULL;
            char *dyn_buf = NULL;
            if (!suppress && alloc_m) {
                dyn_buf = (char *)malloc(cnt);
                if (!dyn_buf) break;
                dst = dyn_buf;
            }
            size_t i = 0;
            for (; i < cnt; i++) {
                int c = in_getc(in);
                if (c == EOF) break;
                if (dst) dst[i] = (char)c;
            }
            if (i < cnt) {
                free(dyn_buf);
                if (assigned == 0 && i == 0) any_eof = 1;
                break;
            }
            if (!suppress) {
                if (alloc_m) *(char **)dst_ptr = dyn_buf;
                assigned++;
            }
        } else if (conv == 's') {
            size_t rem = width ? width : (size_t)-1;
            void *dst_ptr = scanf_next_ptr(suppress, pos_idx, ptrs, &ap);
            char *dst = (!suppress && !alloc_m) ? (char *)dst_ptr : NULL;
            char *dyn_buf = NULL;
            size_t dyn_cap = 0;
            if (!suppress && alloc_m) {
                dyn_cap = (width && width < 31) ? (width + 1) : 32;
                dyn_buf = (char *)malloc(dyn_cap);
                if (!dyn_buf) break;
                dst = dyn_buf;
            }
            size_t i = 0;
            int c;
            int oom = 0;
            while (rem > 0 && (c = in_getc(in)) != EOF) {
                if (isspace((unsigned char)c)) {
                    in_ungetc(in, c);
                    break;
                }
                if (alloc_m && !suppress && i + 1 >= dyn_cap) {
                    size_t new_cap = dyn_cap * 2;
                    char *nb = (char *)realloc(dyn_buf, new_cap);
                    if (!nb) { oom = 1; break; }
                    dyn_buf = nb;
                    dst = dyn_buf;
                    dyn_cap = new_cap;
                }
                if (dst) dst[i] = (char)c;
                i++;
                rem--;
            }
            if (oom || i == 0) {
                free(dyn_buf);
                break;
            }
            if (dst) dst[i] = 0;
            if (!suppress) {
                if (alloc_m) *(char **)dst_ptr = dyn_buf;
                assigned++;
            }
        } else if (conv == '[') {
            int invert = 0;
            if (*p == '^') { invert = 1; p++; }
            unsigned char map[256];
            memset(map, 0, sizeof(map));
            if (*p == ']') { map[(unsigned char)']'] = 1; p++; }
            while (*p != 0 && *p != ']') {
                unsigned char c1 = (unsigned char)*p++;
                if (*p == '-' && p[1] != 0 && p[1] != ']') {
                    p++;
                    unsigned char c2 = (unsigned char)*p++;
                    unsigned char lo = c1 < c2 ? c1 : c2;
                    unsigned char hi = c1 < c2 ? c2 : c1;
                    for (int k = lo; k <= hi; k++) map[k] = 1;
                } else {
                    map[c1] = 1;
                }
            }
            if (*p == ']') p++;

            size_t rem = width ? width : (size_t)-1;
            void *dst_ptr = scanf_next_ptr(suppress, pos_idx, ptrs, &ap);
            char *dst = (!suppress && !alloc_m) ? (char *)dst_ptr : NULL;
            char *dyn_buf = NULL;
            size_t dyn_cap = 0;
            if (!suppress && alloc_m) {
                dyn_cap = (width && width < 31) ? (width + 1) : 32;
                dyn_buf = (char *)malloc(dyn_cap);
                if (!dyn_buf) break;
                dst = dyn_buf;
            }
            size_t i = 0;
            int c = EOF;
            int oom = 0;
            while (rem > 0 && (c = in_getc(in)) != EOF) {
                int in_set = map[(unsigned char)c];
                if (invert ? in_set : !in_set) {
                    in_ungetc(in, c);
                    break;
                }
                if (alloc_m && !suppress && i + 1 >= dyn_cap) {
                    size_t new_cap = dyn_cap * 2;
                    char *nb = (char *)realloc(dyn_buf, new_cap);
                    if (!nb) { oom = 1; break; }
                    dyn_buf = nb;
                    dst = dyn_buf;
                    dyn_cap = new_cap;
                }
                if (dst) dst[i] = (char)c;
                i++;
                rem--;
            }
            if (oom || i == 0) {
                free(dyn_buf);
                if (!oom && assigned == 0 && c == EOF) any_eof = 1;
                break;
            }
            if (dst) dst[i] = 0;
            if (!suppress) {
                if (alloc_m) *(char **)dst_ptr = dyn_buf;
                assigned++;
            }
        } else if (conv == 'd' || conv == 'i' || conv == 'u' || conv == 'o' || conv == 'x' || conv == 'X' || conv == 'p') {
            if (conv == 'p') {
                int peek = in_getc(in);
                if (peek == '(') {
                    static const char nil_tail[4] = { 'n', 'i', 'l', ')' };
                    size_t rem_nil = width ? width : 5;
                    int ok_nil = (rem_nil >= 5);
                    if (ok_nil) {
                        for (size_t ni = 0; ni < 4; ni++) {
                            int ch = in_getc(in);
                            if (ch == EOF || tolower((unsigned char)ch) != (unsigned char)nil_tail[ni]) {
                                if (ch != EOF) in_ungetc(in, ch);
                                ok_nil = 0;
                                break;
                            }
                        }
                    }
                    if (!ok_nil) break;
                    if (!suppress) {
                        void *ptr = scanf_next_ptr(suppress, pos_idx, ptrs, &ap);
                        *(void **)ptr = NULL;
                        assigned++;
                    }
                    continue;
                }
                if (peek != EOF) in_ungetc(in, peek);
            }
            int base = (conv == 'i') ? 0 : (conv == 'o' ? 8 : ((conv == 'x' || conv == 'X' || conv == 'p') ? 16 : 10));
            char stack[256];
            DynBuf b;
            db_init(&b, stack, sizeof(stack));
            int out_base = base;
            if (!read_int_token(in, &b, stack, base, width, &out_base, 1)) {
                db_free(&b, stack);
                break;
            }
            if (!suppress) {
                void *ptr = scanf_next_ptr(suppress, pos_idx, ptrs, &ap);
                if (conv == 'd' || conv == 'i') {
                    long long v = strtoll(b.data, NULL, out_base);
                    switch (slen) {
                        case SLEN_HH: *(signed char *)ptr = (signed char)v; break;
                        case SLEN_H: *(short *)ptr = (short)v; break;
                        case SLEN_L: *(long *)ptr = (long)v; break;
                        case SLEN_LL: *(long long *)ptr = v; break;
                        case SLEN_J: *(intmax_t *)ptr = (intmax_t)v; break;
                        case SLEN_Z: *(ptrdiff_t *)ptr = (ptrdiff_t)v; break;
                        case SLEN_T: *(ptrdiff_t *)ptr = (ptrdiff_t)v; break;
                        default: *(int *)ptr = (int)v; break;
                    }
                } else if (conv == 'p') {
                    unsigned long long v = strtoull(b.data, NULL, 16);
                    *(void **)ptr = (void *)(uintptr_t)v;
                } else {
                    unsigned long long v = strtoull(b.data, NULL, out_base);
                    switch (slen) {
                        case SLEN_HH: *(unsigned char *)ptr = (unsigned char)v; break;
                        case SLEN_H: *(unsigned short *)ptr = (unsigned short)v; break;
                        case SLEN_L: *(unsigned long *)ptr = (unsigned long)v; break;
                        case SLEN_LL: *(unsigned long long *)ptr = v; break;
                        case SLEN_J: *(uintmax_t *)ptr = (uintmax_t)v; break;
                        case SLEN_Z: *(size_t *)ptr = (size_t)v; break;
                        case SLEN_T: *(ptrdiff_t *)ptr = (ptrdiff_t)v; break;
                        default: *(unsigned int *)ptr = (unsigned int)v; break;
                    }
                }
                assigned++;
            }
            db_free(&b, stack);
        } else if (conv == 'f' || conv == 'F' || conv == 'e' || conv == 'E' ||
                   conv == 'g' || conv == 'G' || conv == 'a' || conv == 'A') {
            /* Delegate standard C float conversions to host libc `sscanf`/`fscanf` so edge
             * behavior (e.g. incomplete hex-float exponents and `nan(n-char-seq)`) matches
             * the host C library and reference GMP across glibc/Apple/Windows versions.
             */
            char cfmt[64];
            size_t fl = 0;
            cfmt[fl++] = '%';
            if (suppress) cfmt[fl++] = '*';
            if (width > 0) {
                unsigned long w_cap = (width > (size_t)INT_MAX) ? (unsigned long)INT_MAX : (unsigned long)width;
                int wn = snprintf(cfmt + fl, sizeof(cfmt) - fl, "%lu", w_cap);
                if (wn < 0 || (size_t)wn >= sizeof(cfmt) - fl) break;
                fl += (size_t)wn;
            }
            if (slen == SLEN_CAP_L) cfmt[fl++] = 'L';
            else if (slen == SLEN_L) cfmt[fl++] = 'l';
            cfmt[fl++] = conv;
            cfmt[fl++] = '%';
            cfmt[fl++] = 'n';
            cfmt[fl] = '\0';

            int nconv = -1;
            int rc = 0;
            if (suppress) {
                rc = (in->fp != NULL)
                    ? fscanf(in->fp, cfmt, &nconv)
                    : sscanf(in->str + in->pos, cfmt, &nconv);
            } else {
                void *ptr = scanf_next_ptr(suppress, pos_idx, ptrs, &ap);
                if (slen == SLEN_CAP_L) {
                    rc = (in->fp != NULL)
                        ? fscanf(in->fp, cfmt, (long double *)ptr, &nconv)
                        : sscanf(in->str + in->pos, cfmt, (long double *)ptr, &nconv);
                } else if (slen == SLEN_L) {
                    rc = (in->fp != NULL)
                        ? fscanf(in->fp, cfmt, (double *)ptr, &nconv)
                        : sscanf(in->str + in->pos, cfmt, (double *)ptr, &nconv);
                } else {
                    rc = (in->fp != NULL)
                        ? fscanf(in->fp, cfmt, (float *)ptr, &nconv)
                        : sscanf(in->str + in->pos, cfmt, (float *)ptr, &nconv);
                }
            }
            if (nconv < 0 || (!suppress && rc != 1)) {
                if (rc == EOF && assigned == 0) any_eof = 1;
                break;
            }
            if (in->fp == NULL) in->pos += (size_t)nconv;
            in->nread += (size_t)nconv;
            if (!suppress) assigned++;
        } else {
            break;
        }
    }

    if (ptrs && ptrs != stack_ptrs) scanf_mp_free(ptrs, ptrs_bytes);
    va_end(ap);
    return (assigned == 0 && any_eof) ? EOF : assigned;
}

/* Scan formatted input from NUL-terminated string `s` (`gmp_vsscanf`). */
__GMP_DECLSPEC int gmp_vsscanf(const char *s, const char *fmt, va_list ap) {
    InSrc in = { .fp = NULL, .str = s, .pos = 0, .nread = 0 };
    return mp_doscanf(&in, fmt, ap);
}

/* Variadic string scanning (`gmp_sscanf`). */
__GMP_DECLSPEC int gmp_sscanf(const char *s, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int r = gmp_vsscanf(s, fmt, ap);
    va_end(ap);
    return r;
}

/* Scan formatted input from `FILE *fp` (`gmp_vfscanf`). */
__GMP_DECLSPEC int gmp_vfscanf(FILE *fp, const char *fmt, va_list ap) {
    InSrc in = { .fp = fp, .str = NULL, .pos = 0, .nread = 0 };
    return mp_doscanf(&in, fmt, ap);
}

/* Variadic stream scanning (`gmp_fscanf`). */
__GMP_DECLSPEC int gmp_fscanf(FILE *fp, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int r = gmp_vfscanf(fp, fmt, ap);
    va_end(ap);
    return r;
}

/* Scan formatted input from `stdin` (`gmp_vscanf`). */
__GMP_DECLSPEC int gmp_vscanf(const char *fmt, va_list ap) {
    return gmp_vfscanf(stdin, fmt, ap);
}

/* Variadic scanning from `stdin` (`gmp_scanf`). */
__GMP_DECLSPEC int gmp_scanf(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int r = gmp_vscanf(fmt, ap);
    va_end(ap);
    return r;
}

/* Dual __gmp_* aliases */
__GMP_DECLSPEC int __gmp_vsscanf(const char *s, const char *fmt, va_list ap) { return gmp_vsscanf(s, fmt, ap); }
__GMP_DECLSPEC int __gmp_vfscanf(FILE *fp, const char *fmt, va_list ap) { return gmp_vfscanf(fp, fmt, ap); }
__GMP_DECLSPEC int __gmp_vscanf(const char *fmt, va_list ap) { return gmp_vscanf(fmt, ap); }

__GMP_DECLSPEC int __gmp_sscanf(const char *s, const char *fmt, ...) {
    va_list ap; va_start(ap, fmt); int r = gmp_vsscanf(s, fmt, ap); va_end(ap); return r;
}
__GMP_DECLSPEC int __gmp_fscanf(FILE *fp, const char *fmt, ...) {
    va_list ap; va_start(ap, fmt); int r = gmp_vfscanf(fp, fmt, ap); va_end(ap); return r;
}
__GMP_DECLSPEC int __gmp_scanf(const char *fmt, ...) {
    va_list ap; va_start(ap, fmt); int r = gmp_vscanf(fmt, ap); va_end(ap); return r;
}
