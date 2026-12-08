/* SPDX-License-Identifier: MIT OR Apache-2.0
 * Clean-room formatted output implementation (`gmp_printf`, `gmp_fprintf`,
 * `gmp_sprintf`, `gmp_snprintf`, `gmp_asprintf`, and `va_list` / `__gmp_*` variants).
 *
 * Standards & documentation references:
 * - ISO/IEC 9899:1999 (C99) §7.19.6.1 (`fprintf` / `snprintf` return counts, flags,
 *   `'0'` suppression with `'-'` or integer precision, width/precision resolution).
 * - IEEE 754-2008 / 2019 hexadecimal floating-point syntax (`0xH.HHHHp±E`).
 * - POSIX.1-2008 Issue 7 positional parameters (`%n$`, `*m$`, `.*k$`) and thousands
 *   grouping flag (`'`).
 * - Public GNU MP 6.3.0 Formatted Output specification: GMP type modifiers `%Z` (`mpz_t`),
 *   `%Q` (`mpq_t`), `%F` (`mpf_t`), `%N` (`mp_srcptr, mp_size_t` limb array), `%M` (`mp_limb_t`),
 *   bare-dot precision (`%.Ff`, `%.Fe`, `%.Fg`, `%.Fa`, `%.Zd`), half-away-from-zero decimal/hex
 *   rounding, and active GMP memory allocator hooks via `mp_get_memory_functions`.
 */

#include <ctype.h>
#include <inttypes.h>
#include <limits.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>
#include "gmp.h"

/* Output destination discriminant for `OutSink`. */
typedef enum {
    SINK_FILE,
    SINK_BUF,
    SINK_ALLOC
} SinkKind;

/* Unified output sink tracking untruncated byte count `total` (C99 `snprintf` semantics).
 * - `SINK_FILE`: streams directly to `fp`; sets `err = 1` on short `fwrite`.
 * - `SINK_BUF`: writes at most `cap - 1` payload bytes into `buf` (NUL-terminated by caller).
 * - `SINK_ALLOC`: geometrically doubling buffer (`mp_alloc`/`mp_realloc`), later trimmed
 *   to `total + 1` in `gmp_vasprintf` so callers passing `strlen(p) + 1` to `free` match.
 */
typedef struct {
    SinkKind kind;
    FILE *fp;
    char *buf;
    size_t cap;
    size_t total;
    int err;
} OutSink;

/* Allocate `sz` bytes through the active GMP allocation hook (`mp_get_memory_functions`). */
static void *mp_alloc(size_t sz) {
    void *(*af)(size_t) = NULL;
    mp_get_memory_functions(&af, NULL, NULL);
    void *p = af ? af(sz ? sz : 1) : NULL;
    if (!p) abort();
    return p;
}

/* Resize `p` from `old_sz` to `new_sz` via the active GMP reallocation hook. */
static void *mp_realloc(void *p, size_t old_sz, size_t new_sz) {
    void *(*rf)(void *, size_t, size_t) = NULL;
    mp_get_memory_functions(NULL, &rf, NULL);
    void *np = rf ? rf(p, old_sz, new_sz ? new_sz : 1) : NULL;
    if (!np) abort();
    return np;
}

/* Release `p` (explicit byte size `sz`) via the active GMP free hook. */
static void mp_free(void *p, size_t sz) {
    void (*ff)(void *, size_t) = NULL;
    mp_get_memory_functions(NULL, NULL, &ff);
    ff(p, sz);
}

/* Append `len` bytes to `s`, always advancing `s->total` even when truncated by `SINK_BUF`. */
static void sink_write(OutSink *s, const char *data, size_t len) {
    if (s->err || len == 0) return;
    switch (s->kind) {
        case SINK_FILE:
            if (fwrite(data, 1, len, s->fp) != len) s->err = 1;
            break;
        case SINK_BUF:
            if (s->buf != NULL && s->total < s->cap) {
                size_t avail = (s->cap > 0) ? (s->cap - 1 - s->total) : 0;
                size_t copy_n = len < avail ? len : avail;
                if (copy_n > 0) memcpy(s->buf + s->total, data, copy_n);
            }
            break;
        case SINK_ALLOC: {
            if (len > SIZE_MAX - 1 || s->total > SIZE_MAX - 1 - len) abort();
            size_t need = s->total + len + 1;
            if (need > s->cap) {
                size_t new_cap = s->cap ? s->cap : 128;
                while (new_cap < need) {
                    if (new_cap > SIZE_MAX / 2) {
                        new_cap = need;
                        break;
                    }
                    new_cap *= 2;
                }
                s->buf = (char *)(s->buf ? mp_realloc(s->buf, s->cap, new_cap) : mp_alloc(new_cap));
                s->cap = new_cap;
            }
            memcpy(s->buf + s->total, data, len);
            break;
        }
    }
    if (len > SIZE_MAX - s->total) s->total = SIZE_MAX;
    else s->total += len;
}

/* Emit a single byte to `s`. */
static void sink_putc(OutSink *s, char ch) {
    sink_write(s, &ch, 1);
}

/* Emit `count` copies of `ch` using a 64-byte stack chunk buffer (O(1) tail count beyond SINK_BUF cap). */
static void sink_pad(OutSink *s, char ch, size_t count) {
    char tmp[64];
    if (s->err || count == 0) return;
    if (s->kind == SINK_BUF) {
        if (s->buf != NULL && s->total < s->cap) {
            size_t avail = (s->cap > 0) ? (s->cap - 1 - s->total) : 0;
            size_t copy_n = count < avail ? count : avail;
            if (copy_n > 0) memset(s->buf + s->total, ch, copy_n);
        }
        if (count > SIZE_MAX - s->total) s->total = SIZE_MAX;
        else s->total += count;
        return;
    }
    memset(tmp, ch, count < sizeof(tmp) ? count : sizeof(tmp));
    while (count > 0) {
        size_t chunk = count < sizeof(tmp) ? count : sizeof(tmp);
        sink_write(s, tmp, chunk);
        count -= chunk;
    }
}

/* Normalized conversion flags, width, and precision (with `empty_prec` distinguishing `%.` from `%.0`). */
typedef struct {
    int left;
    int plus;
    int space;
    int alt;
    int zero;
    int group;
    int has_width;
    size_t width;
    int has_prec;
    int empty_prec;
    size_t prec;
} FmtSpec;

/* Emit integer/fixed numeric parts in C99 §7.19.6.1 order:
 * `[space-pad][sign][prefix][zero-pad][prec-zeros][digits][right-pad]`.
 * Zero-padding (`0`) is suppressed whenever `-` or an explicit integer precision is given.
 */
static void emit_padded_num(
    OutSink *s,
    const FmtSpec *sp,
    const char *sign_str,
    size_t sign_len,
    const char *prefix_str,
    size_t prefix_len,
    const char *digits,
    size_t dlen,
    size_t prec_zeros
) {
    size_t content_len = sign_len + prefix_len;
    if (SIZE_MAX - content_len < prec_zeros) content_len = SIZE_MAX;
    else content_len += prec_zeros;
    if (SIZE_MAX - content_len < dlen) content_len = SIZE_MAX;
    else content_len += dlen;
    size_t pad = (sp->has_width && sp->width > content_len) ? (sp->width - content_len) : 0;
    int use_zero_pad = sp->zero && !sp->left && !sp->has_prec;

    if (!sp->left && !use_zero_pad) sink_pad(s, ' ', pad);
    sink_write(s, sign_str, sign_len);
    sink_write(s, prefix_str, prefix_len);
    if (use_zero_pad) sink_pad(s, '0', pad);
    sink_pad(s, '0', prec_zeros);
    sink_write(s, digits, dlen);
    if (sp->left) sink_pad(s, ' ', pad);
}

/* Format `mpz_t` (`%Z`), `%N`, or `%M` integer value.
 * - `sign_all_bases`: nonzero for signed GMP types (`%Z`, `%N`) where `+`/` ` apply across all
 *   bases; `0` for unsigned `%M` where signs apply only to `d`/`i`.
 * - Bare-dot `%.Zd` (`empty_prec`) prints `"0"`, whereas explicit `%.0Zd` suppresses zero output.
 * - `#o` prepends `'0'` only if nonzero without precision zeros or if zero was suppressed by `.0`.
 */
static void format_mpz(OutSink *s, const FmtSpec *sp, char conv, mpz_srcptr z, int sign_all_bases) {
    int base = 10;
    if (conv == 'o') base = 8;
    else if (conv == 'x') base = 16;
    else if (conv == 'X') base = -16;

    char *raw = mpz_get_str(NULL, base, z);
    size_t raw_len = strlen(raw);
    const char *digits = raw;
    size_t dlen = raw_len;
    int is_neg = 0;
    if (digits[0] == '-') {
        is_neg = 1;
        digits++;
        dlen--;
    }

    int is_zero = (mpz_sgn(z) == 0);
    if (sp->has_prec && !sp->empty_prec && sp->prec == 0 && is_zero) {
        dlen = 0;
    }

    char sign_buf[2];
    size_t sign_len = 0;
    if (is_neg) sign_buf[sign_len++] = '-';
    else if (sign_all_bases || conv == 'd' || conv == 'i') {
        if (sp->plus) sign_buf[sign_len++] = '+';
        else if (sp->space) sign_buf[sign_len++] = ' ';
    }

    char prefix_buf[3];
    size_t prefix_len = 0;
    size_t prec_zeros = (sp->has_prec && sp->prec > dlen) ? (sp->prec - dlen) : 0;
    if (sp->alt) {
        if (conv == 'o') {
            if ((dlen == 0 && sp->has_prec && sp->prec == 0) || (!is_zero && prec_zeros == 0)) {
                prefix_buf[prefix_len++] = '0';
            }
        } else if (conv == 'x' && !is_zero) {
            prefix_buf[0] = '0';
            prefix_buf[1] = 'x';
            prefix_len = 2;
        } else if (conv == 'X' && !is_zero) {
            prefix_buf[0] = '0';
            prefix_buf[1] = 'X';
            prefix_len = 2;
        }
    }

    emit_padded_num(s, sp, sign_buf, sign_len, prefix_buf, prefix_len, digits, dlen, prec_zeros);
    mp_free(raw, raw_len + 1);
}

/* Format canonical or raw `mpq_t` (`%Q`).
 * Delegates denominator-1 rationals directly to `format_mpz` (omitting `/1` per GNU MP 6.3.0);
 * otherwise emits `[sign][prefix]num/[prefix]den` (omitting numerator base prefix when `num == 0`).
 */
static void format_mpq(OutSink *s, const FmtSpec *sp, char conv, mpq_srcptr q) {
    if (mpz_cmp_ui(mpq_denref(q), 1) == 0) {
        format_mpz(s, sp, conv, mpq_numref(q), 1);
        return;
    }

    int base = 10;
    if (conv == 'o') base = 8;
    else if (conv == 'x') base = 16;
    else if (conv == 'X') base = -16;

    char *raw_n = mpz_get_str(NULL, base, mpq_numref(q));
    char *raw_d = mpz_get_str(NULL, base, mpq_denref(q));
    size_t len_n = strlen(raw_n);
    size_t len_d = strlen(raw_d);

    const char *dn = raw_n;
    size_t dnl = len_n;
    int is_neg = 0;
    if (dn[0] == '-') {
        is_neg = 1;
        dn++;
        dnl--;
    }

    int num_nz = (mpz_sgn(mpq_numref(q)) != 0);
    if (!num_nz && sp->has_prec && !sp->empty_prec && sp->prec == 0) {
        dnl = 0;
    }

    char sign_buf[2];
    size_t sign_len = 0;
    if (is_neg) sign_buf[sign_len++] = '-';
    else if (sp->plus) sign_buf[sign_len++] = '+';
    else if (sp->space) sign_buf[sign_len++] = ' ';

    const char *pfx = "";
    size_t pfx_len = 0;
    if (sp->alt) {
        if (conv == 'o') { pfx = "0"; pfx_len = 1; }
        else if (conv == 'x') { pfx = "0x"; pfx_len = 2; }
        else if (conv == 'X') { pfx = "0X"; pfx_len = 2; }
    }

    /* Omit numerator prefix for zero value unless `.0` suppressed the `'0'` digit (matching GMP). */
    size_t num_pfx_len = (!num_nz && dnl > 0) ? 0 : pfx_len;
    size_t den_pfx_len = pfx_len;
    size_t raw_body_len = dnl + 1 + len_d;
    size_t prec_zeros = (sp->has_prec && !sp->empty_prec && sp->prec > raw_body_len)
        ? (sp->prec - raw_body_len) : 0;
    size_t content_len = sign_len + num_pfx_len + prec_zeros + raw_body_len + den_pfx_len;
    size_t pad = (sp->has_width && sp->width > content_len) ? (sp->width - content_len) : 0;
    int use_zero_pad = sp->zero && !sp->left && !sp->has_prec;

    if (!sp->left && !use_zero_pad) sink_pad(s, ' ', pad);
    sink_write(s, sign_buf, sign_len);
    sink_write(s, pfx, num_pfx_len);
    if (use_zero_pad) sink_pad(s, '0', pad);
    sink_pad(s, '0', prec_zeros);
    sink_write(s, dn, dnl);
    sink_putc(s, '/');
    sink_write(s, pfx, den_pfx_len);
    sink_write(s, raw_d, len_d);
    if (sp->left) sink_pad(s, ' ', pad);

    mp_free(raw_n, len_n + 1);
    mp_free(raw_d, len_d + 1);
}

/* Round base-10 digit string `buf[0..raw_len]` half-away-from-zero (`>= '5'`) to `keep_n` digits.
 * Shifts right and sets `buf[0] = '1'` (`*exp10 += 1`) on MSB carry-out.
 * Precondition: `buf` has capacity at least `keep_n + 2` (callers allocate `src_len + prec + 8`).
 */
static size_t round_dec_digits(char *buf, size_t raw_len, size_t keep_n, mp_exp_t *exp10) {
    if (keep_n >= raw_len) {
        return raw_len;
    }
    int round_up = (buf[keep_n] >= '5');
    if (keep_n == 0) {
        if (round_up) {
            buf[0] = '1';
            buf[1] = 0;
            if (*exp10 < LONG_MAX) (*exp10)++;
            return 1;
        }
        buf[0] = 0;
        return 0;
    }
    if (round_up) {
        size_t i = keep_n;
        int carry = 1;
        while (i > 0 && carry) {
            i--;
            if (buf[i] < '9') {
                buf[i]++;
                carry = 0;
            } else {
                buf[i] = '0';
            }
        }
        if (carry) {
            memmove(buf + 1, buf, keep_n);
            buf[0] = '1';
            if (*exp10 < LONG_MAX) (*exp10)++;
            buf[keep_n] = 0;
            return keep_n;
        }
    }
    buf[keep_n] = 0;
    return keep_n;
}

/* Decode ASCII hexadecimal nibble into `[0, 15]`. */
static int hex_digit_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return 0;
}

/* Round base-16 digit string `buf[0..raw_len]` half-away-from-zero (`>= 8`) to `keep_n` nibbles.
 * Shifts right and sets `buf[0] = '1'` (`*exp16 += 1`) on MSB carry-out.
 */
static size_t round_hex_digits(char *buf, size_t raw_len, size_t keep_n, mp_exp_t *exp16, int upper) {
    if (keep_n >= raw_len) {
        return raw_len;
    }
    const char *digits_tbl = upper ? "0123456789ABCDEF" : "0123456789abcdef";
    int round_up = (hex_digit_val(buf[keep_n]) >= 8);
    if (round_up) {
        size_t i = keep_n;
        int carry = 1;
        while (i > 0 && carry) {
            i--;
            int v = hex_digit_val(buf[i]) + 1;
            if (v < 16) {
                buf[i] = digits_tbl[v];
                carry = 0;
            } else {
                buf[i] = '0';
            }
        }
        if (carry) {
            memmove(buf + 1, buf, keep_n);
            buf[0] = '1';
            if (*exp16 < LONG_MAX) (*exp16)++;
            buf[keep_n] = 0;
            return keep_n;
        }
    }
    buf[keep_n] = 0;
    return keep_n;
}

/* Format `mpf_t` in hexadecimal float notation (`%Fa` / `%FA`).
 * - Obtains 1-based base-16 mantissa digits and nibble exponent `exp16` via `mpf_get_str`.
 * - Without explicit precision (or bare-dot `%.Fa`), strips trailing zero nibbles; with explicit
 *   `prec`, rounds half-away-from-zero to `1 + prec` nibbles and right-pads zeros.
 * - Converts `exp16` to binary exponent `4 * (exp16 - 1)` using unsigned arithmetic
 *   `((unsigned long long)(-(exp16 + 1)) + 2ULL) * 4ULL` when `exp16 < 1` to avoid signed negation UB.
 * - Floating `'0'` padding inserts zeros between `0x`/`0X` and the leading nibble even with precision.
 */
/* Emit `pchar ('+'|'-') (4 * n)` without overflowing 64-bit unsigned arithmetic for large `exp16`. */
static void sink_write_exp4(OutSink *s, char pchar, int exp_neg, mp_exp_t exp16) {
    unsigned long long n = exp_neg
        ? ((unsigned long long)(-(exp16 + 1)) + 2ULL)
        : (unsigned long long)(exp16 - 1);
    sink_putc(s, pchar);
    sink_putc(s, exp_neg ? '-' : '+');
    if (n <= ULLONG_MAX / 4ULL) {
        char buf[32];
        int elen = snprintf(buf, sizeof(buf), "%llu", n * 4ULL);
        if (elen > 0) sink_write(s, buf, (size_t)elen);
        return;
    }
    uint64_t hi = (uint64_t)(n >> 62);
    uint64_t lo = (uint64_t)(n << 2);
    char rev[32];
    size_t len = 0;
    while (hi != 0 || lo != 0) {
        uint64_t r1 = hi % 10ULL;
        hi /= 10ULL;
        uint64_t hi32 = (r1 << 32) | (lo >> 32);
        uint64_t qh = hi32 / 10ULL;
        uint64_t rh = hi32 % 10ULL;
        uint64_t lo32 = (rh << 32) | (lo & 0xffffffffULL);
        uint64_t ql = lo32 / 10ULL;
        uint64_t rl = lo32 % 10ULL;
        lo = (qh << 32) | ql;
        rev[len++] = (char)('0' + rl);
    }
    while (len > 0) sink_putc(s, rev[--len]);
}

static void format_mpf_hex(OutSink *s, const FmtSpec *sp, char conv, mpf_srcptr f) {
    int upper = (conv == 'A');
    int is_neg = (mpf_sgn(f) < 0);
    int is_zero = (mpf_sgn(f) == 0);
    int explicit_prec = (sp->has_prec && !sp->empty_prec);
    size_t prec = explicit_prec ? sp->prec : 0;

    char sign_buf[2];
    size_t sign_len = 0;
    if (is_neg) sign_buf[sign_len++] = '-';
    else if (sp->plus) sign_buf[sign_len++] = '+';
    else if (sp->space) sign_buf[sign_len++] = ' ';

    const char *prefix_str = upper ? "0X" : "0x";
    size_t prefix_len = 2;

    OutSink body = { .kind = SINK_ALLOC, .fp = NULL, .buf = NULL, .cap = 0, .total = 0, .err = 0 };

    if (is_zero) {
        sink_putc(&body, '0');
        if (explicit_prec && prec > 0) {
            sink_putc(&body, '.');
            sink_pad(&body, '0', prec);
        }
        sink_write(&body, upper ? "P+0" : "p+0", 3);
    } else {
        mp_exp_t exp16 = 0;
        char *raw = mpf_get_str(NULL, &exp16, upper ? -16 : 16, 0, f);
        size_t raw_alloc = strlen(raw) + 1;
        const char *src = raw;
        if (src[0] == '-') src++;
        size_t src_len = strlen(src);

        if (!explicit_prec) {
            size_t dlen = src_len;
            while (dlen > 1 && src[dlen - 1] == '0') dlen--;
            sink_putc(&body, dlen > 0 ? src[0] : '0');
            if (dlen > 1) {
                sink_putc(&body, '.');
                sink_write(&body, src + 1, dlen - 1);
            }
        } else {
            if (src_len > SIZE_MAX - 8) abort();
            size_t work_cap = src_len + 8;
            char *digs = (char *)mp_alloc(work_cap);
            memcpy(digs, src, src_len + 1);
            size_t keep_hex = (prec > SIZE_MAX - 1) ? SIZE_MAX : (1 + prec);
            size_t dlen = round_hex_digits(digs, src_len, keep_hex, &exp16, upper);
            sink_putc(&body, dlen > 0 ? digs[0] : '0');
            if (prec > 0) {
                size_t frac_avail = (dlen > 1) ? (dlen - 1) : 0;
                size_t frac_emit = frac_avail < prec ? frac_avail : prec;
                sink_putc(&body, '.');
                sink_write(&body, digs + 1, frac_emit);
                sink_pad(&body, '0', prec - frac_emit);
            }
            mp_free(digs, work_cap);
        }

        int exp_neg = (exp16 < 1);
        sink_write_exp4(&body, upper ? 'P' : 'p', exp_neg, exp16);

        mp_free(raw, raw_alloc);
    }

    size_t blen = body.total;
    size_t content_len = sign_len + prefix_len + blen;
    size_t pad = (sp->has_width && sp->width > content_len) ? (sp->width - content_len) : 0;
    int use_zero_pad = sp->zero && !sp->left;

    if (!sp->left && !use_zero_pad) sink_pad(s, ' ', pad);
    sink_write(s, sign_buf, sign_len);
    sink_write(s, prefix_str, prefix_len);
    if (use_zero_pad) sink_pad(s, '0', pad);
    if (body.buf) {
        sink_write(s, body.buf, blen);
        mp_free(body.buf, body.cap);
    }
    if (sp->left) sink_pad(s, ' ', pad);
}

/* Format `mpf_t` (`%Fa`/`%FA`, `%Fe`/`%FE`, `%Ff`/`%FF`, `%Fg`/`%FG`).
 * - Delegates `a`/`A` to `format_mpf_hex`.
 * - Bare-dot `%.Ff`/`%.Fe`/`%.Fg` (`empty_prec`) prints all generated base-10 digits unrounded,
 *   computing `sig_max = mpf_get_prec(f) * 302 / 1000 + 2` (upper bound on `prec * log10(2) + 2`)
 *   to choose between fixed and scientific form for `%.Fg`.
 * - Standard `%Fg`/`%FG` uses `e`/`E` when `c_exp < -4 || c_exp >= sig` and strips trailing zeros
 *   unless `#` (`alt`) is active.
 */
static void format_mpf(OutSink *s, const FmtSpec *sp, char conv, mpf_srcptr f) {
    if (conv == 'a' || conv == 'A') {
        format_mpf_hex(s, sp, conv, f);
        return;
    }

    int empty_prec = (sp->has_prec && sp->empty_prec);
    size_t prec = sp->has_prec ? sp->prec : 6;
    int is_neg = (mpf_sgn(f) < 0);
    int is_zero = (mpf_sgn(f) == 0);

    char sign_buf[2];
    size_t sign_len = 0;
    if (is_neg) sign_buf[sign_len++] = '-';
    else if (sp->plus) sign_buf[sign_len++] = '+';
    else if (sp->space) sign_buf[sign_len++] = ' ';

    OutSink body = { .kind = SINK_ALLOC, .fp = NULL, .buf = NULL, .cap = 0, .total = 0, .err = 0 };

    if (is_zero) {
        if (conv == 'e' || conv == 'E') {
            sink_putc(&body, '0');
            if ((!empty_prec && prec > 0) || sp->alt) {
                sink_putc(&body, '.');
                if (!empty_prec) sink_pad(&body, '0', prec);
            }
            sink_putc(&body, conv);
            sink_write(&body, "+00", 3);
        } else if (conv == 'g' || conv == 'G') {
            sink_putc(&body, '0');
            if (sp->alt) {
                size_t p = (prec == 0) ? 1 : prec;
                if (p > 1) {
                    sink_putc(&body, '.');
                    sink_pad(&body, '0', p - 1);
                } else {
                    sink_putc(&body, '.');
                }
            }
        } else {
            sink_putc(&body, '0');
            if ((!empty_prec && prec > 0) || sp->alt) {
                sink_putc(&body, '.');
                if (!empty_prec) sink_pad(&body, '0', prec);
            }
        }
    } else {
        mp_exp_t exp10 = 0;
        char raw_stack[320];
        char *raw = NULL;
        size_t raw_alloc = 0;
        if (mpf_get_prec(f) <= 512) {
            raw = mpf_get_str(raw_stack, &exp10, 10, 0, f);
        } else {
            raw = mpf_get_str(NULL, &exp10, 10, 0, f);
            raw_alloc = strlen(raw) + 1;
        }
        char *src = raw;
        if (src[0] == '-') src++;
        size_t src_len = strlen(src);

        char *digs = NULL;
        size_t work_cap = 0;
        if (raw_alloc == 0 && src_len + 8 <= sizeof(raw_stack) - (size_t)(src - raw_stack)) {
            digs = src;
        } else {
            if (src_len > SIZE_MAX - 8) abort();
            work_cap = src_len + 8;
            digs = (char *)mp_alloc(work_cap);
            memcpy(digs, src, src_len + 1);
        }
        size_t dlen = src_len;

        char eff_conv = conv;
        size_t g_prec = prec;
        int full_prec = 0;
        if (empty_prec) {
            full_prec = 1;
            if (conv == 'g' || conv == 'G') {
                long long c_exp_ll = (long long)exp10 - 1LL;
                mp_bitcnt_t fprec = mpf_get_prec(f);
                mp_bitcnt_t sig_max_u = (fprec / 1000U) * 302U + ((fprec % 1000U) * 302U) / 1000U + 2U;
                int over_sig = (sig_max_u <= (mp_bitcnt_t)LONG_MAX) && (exp10 > (mp_exp_t)sig_max_u);
                if (c_exp_ll < -4LL || over_sig) {
                    eff_conv = (conv == 'G') ? 'E' : 'e';
                } else {
                    eff_conv = 'f';
                }
            }
        } else if (conv == 'g' || conv == 'G') {
            size_t sig = (prec == 0) ? 1 : prec;
            dlen = round_dec_digits(digs, dlen, sig, &exp10);
            long long c_exp_ll = (long long)exp10 - 1LL;
            if (c_exp_ll < -4LL || (sig <= (size_t)LLONG_MAX && c_exp_ll >= (long long)sig)) {
                eff_conv = (conv == 'G') ? 'E' : 'e';
                g_prec = sig - 1;
            } else {
                eff_conv = 'f';
                if (c_exp_ll < 0) {
                    size_t add_z = (size_t)(-(c_exp_ll + 1LL));
                    g_prec = (sig <= SIZE_MAX - add_z) ? (sig + add_z) : SIZE_MAX;
                } else {
                    size_t int_d = (size_t)c_exp_ll + 1U;
                    g_prec = (sig > int_d) ? (sig - int_d) : 0;
                }
            }
        } else if (eff_conv == 'e' || eff_conv == 'E') {
            size_t keep_e = (prec > SIZE_MAX - 1) ? SIZE_MAX : (1 + prec);
            dlen = round_dec_digits(digs, dlen, keep_e, &exp10);
        } else {
            if (exp10 < 0) {
                size_t neg_e = (size_t)(-(exp10 + 1)) + 1U;
                if (prec < neg_e) {
                    dlen = 0;
                    digs[0] = 0;
                } else if (prec == neg_e) {
                    dlen = round_dec_digits(digs, dlen, 0, &exp10);
                } else {
                    size_t keep_f = prec - neg_e;
                    if (keep_f < dlen) {
                        dlen = round_dec_digits(digs, dlen, keep_f, &exp10);
                    }
                }
            } else {
                size_t e_u = (size_t)exp10;
                if (e_u <= dlen && prec <= dlen - e_u) {
                    dlen = round_dec_digits(digs, dlen, e_u + prec, &exp10);
                }
            }
        }

        if (eff_conv == 'e' || eff_conv == 'E') {
            long long c_exp_ll = (long long)exp10 - 1LL;
            sink_putc(&body, dlen > 0 ? digs[0] : '0');
            if (full_prec) {
                if (dlen > 1) {
                    sink_putc(&body, '.');
                    sink_write(&body, digs + 1, dlen - 1);
                } else if (sp->alt) {
                    sink_putc(&body, '.');
                }
            } else {
                size_t e_prec = (conv == 'g' || conv == 'G') ? g_prec : prec;
                size_t frac_avail = (dlen > 1) ? (dlen - 1) : 0;
                size_t frac_emit = frac_avail < e_prec ? frac_avail : e_prec;
                if ((conv == 'g' || conv == 'G') && !sp->alt) {
                    while (frac_emit > 0 && digs[1 + frac_emit - 1] == '0') frac_emit--;
                    if (frac_emit > 0) {
                        sink_putc(&body, '.');
                        sink_write(&body, digs + 1, frac_emit);
                    }
                } else {
                    if (e_prec > 0 || sp->alt) {
                        sink_putc(&body, '.');
                        sink_write(&body, digs + 1, frac_emit);
                        sink_pad(&body, '0', e_prec - frac_emit);
                    }
                }
            }
            char exp_buf[32];
            unsigned long long abs_e = (c_exp_ll < 0)
                ? ((unsigned long long)(-(c_exp_ll + 1LL)) + 1ULL)
                : (unsigned long long)c_exp_ll;
            int elen = snprintf(exp_buf, sizeof(exp_buf), "%c%c%02llu",
                                eff_conv, c_exp_ll < 0 ? '-' : '+', abs_e);
            if (elen > 0) sink_write(&body, exp_buf, (size_t)elen);
        } else if (full_prec) {
            if (exp10 <= 0) {
                sink_write(&body, "0.", 2);
                sink_pad(&body, '0', (size_t)(-(exp10 + 1)) + 1U);
                sink_write(&body, digs, dlen);
            } else if ((size_t)exp10 >= dlen) {
                sink_write(&body, digs, dlen);
                sink_pad(&body, '0', (size_t)exp10 - dlen);
                if (sp->alt) sink_putc(&body, '.');
            } else {
                sink_write(&body, digs, (size_t)exp10);
                sink_putc(&body, '.');
                sink_write(&body, digs + (size_t)exp10, dlen - (size_t)exp10);
            }
        } else {
            size_t f_prec = (conv == 'g' || conv == 'G') ? g_prec : prec;
            int strip_g = (conv == 'g' || conv == 'G') && !sp->alt;
            if (exp10 <= 0) {
                sink_putc(&body, '0');
                size_t lead_z = (exp10 == 0) ? 0U : ((size_t)(-(exp10 + 1)) + 1U);
                if (lead_z > f_prec) lead_z = f_prec;
                size_t rem_p = f_prec - lead_z;
                size_t d_emit = dlen < rem_p ? dlen : rem_p;
                if (strip_g) {
                    while (d_emit > 0 && digs[d_emit - 1] == '0') d_emit--;
                    if (d_emit > 0) {
                        sink_putc(&body, '.');
                        sink_pad(&body, '0', lead_z);
                        sink_write(&body, digs, d_emit);
                    }
                } else if (f_prec > 0 || sp->alt) {
                    sink_putc(&body, '.');
                    sink_pad(&body, '0', lead_z);
                    sink_write(&body, digs, d_emit);
                    sink_pad(&body, '0', rem_p - d_emit);
                }
            } else {
                size_t int_digits = (size_t)exp10;
                size_t int_from_str = int_digits < dlen ? int_digits : dlen;
                sink_write(&body, digs, int_from_str);
                sink_pad(&body, '0', int_digits - int_from_str);

                const char *frac_ptr = (dlen > int_digits) ? (digs + int_digits) : "";
                size_t frac_avail = (dlen > int_digits) ? (dlen - int_digits) : 0;
                size_t d_emit = frac_avail < f_prec ? frac_avail : f_prec;
                if (strip_g) {
                    while (d_emit > 0 && frac_ptr[d_emit - 1] == '0') d_emit--;
                    if (d_emit > 0) {
                        sink_putc(&body, '.');
                        sink_write(&body, frac_ptr, d_emit);
                    }
                } else if (f_prec > 0 || sp->alt) {
                    sink_putc(&body, '.');
                    sink_write(&body, frac_ptr, d_emit);
                    sink_pad(&body, '0', f_prec - d_emit);
                }
            }
        }

        if (work_cap > 0) mp_free(digs, work_cap);
        if (raw_alloc > 0) mp_free(raw, raw_alloc);
    }

    size_t blen = body.total;
    size_t content_len = sign_len + blen;
    size_t pad = (sp->has_width && sp->width > content_len) ? (sp->width - content_len) : 0;
    int use_zero_pad = sp->zero && !sp->left;

    if (!sp->left && !use_zero_pad) sink_pad(s, ' ', pad);
    sink_write(s, sign_buf, sign_len);
    if (use_zero_pad) sink_pad(s, '0', pad);
    if (body.buf) {
        sink_write(s, body.buf, blen);
        mp_free(body.buf, body.cap);
    }
    if (sp->left) sink_pad(s, ' ', pad);
}

/* C99 printf length modifier tag (GMP type modifiers `Z`/`Q`/`F`/`N`/`M` are stored separately). */
typedef enum {
    LEN_NONE,
    LEN_HH,
    LEN_H,
    LEN_L,
    LEN_LL,
    LEN_J,
    LEN_Z,
    LEN_T,
    LEN_CAP_L
} LenMod;

/* Reconstruct a normalized C99 format string (with resolved `*` width/precision) and delegate
 * standard C conversions to libc `vsnprintf` via a 256-byte stack fast path + `mp_alloc` fallback.
 */
static void forward_std_printf(OutSink *s, const FmtSpec *sp, LenMod len, int conv, ...) {
    char fmt_buf[64];
    size_t idx = 0;
    fmt_buf[idx++] = '%';
    if (sp->left) fmt_buf[idx++] = '-';
    if (sp->plus) fmt_buf[idx++] = '+';
    if (sp->space) fmt_buf[idx++] = ' ';
    if (sp->alt) fmt_buf[idx++] = '#';
    if (sp->zero) fmt_buf[idx++] = '0';
    if (sp->group) fmt_buf[idx++] = '\'';
    if (sp->has_width) idx += (size_t)snprintf(fmt_buf + idx, sizeof(fmt_buf) - idx, "%zu", sp->width);
    if (sp->has_prec) idx += (size_t)snprintf(fmt_buf + idx, sizeof(fmt_buf) - idx, ".%zu", sp->prec);
    switch (len) {
        case LEN_HH: fmt_buf[idx++] = 'h'; fmt_buf[idx++] = 'h'; break;
        case LEN_H: fmt_buf[idx++] = 'h'; break;
        case LEN_L: fmt_buf[idx++] = 'l'; break;
        case LEN_LL: fmt_buf[idx++] = 'l'; fmt_buf[idx++] = 'l'; break;
        case LEN_J: fmt_buf[idx++] = 'j'; break;
        case LEN_Z: fmt_buf[idx++] = 'z'; break;
        case LEN_T: fmt_buf[idx++] = 't'; break;
        case LEN_CAP_L: fmt_buf[idx++] = 'L'; break;
        case LEN_NONE: break;
    }
    fmt_buf[idx++] = (char)conv;
    fmt_buf[idx] = 0;

    char stack_out[256];
    va_list ap;
    va_start(ap, conv);
    int n = vsnprintf(stack_out, sizeof(stack_out), fmt_buf, ap);
    va_end(ap);

    if (n < 0) return;
    if ((size_t)n < sizeof(stack_out)) {
        sink_write(s, stack_out, (size_t)n);
        return;
    }
    char *heap = (char *)mp_alloc((size_t)n + 1);
    va_start(ap, conv);
    vsnprintf(heap, (size_t)n + 1, fmt_buf, ap);
    va_end(ap);
    sink_write(s, heap, (size_t)n);
    mp_free(heap, (size_t)n + 1);
}

/* Upper bound on POSIX `%n$` positional slot index (`1..MAX_POS_ARGS`). */
#define MAX_POS_ARGS 4096

/* Extracted `va_arg` type discriminant for positional slot validation and capture. */
typedef enum {
    AK_NONE = 0,
    AK_INT,
    AK_UINT,
    AK_LONG,
    AK_ULONG,
    AK_LLONG,
    AK_ULLONG,
    AK_INTMAX,
    AK_UINTMAX,
    AK_SIZE,
    AK_PTRDIFF,
    AK_MP_SIZE,
    AK_LIMB,
    AK_DOUBLE,
    AK_LDOUBLE,
    AK_WINT,
    AK_PTR
} ArgKind;

/* Type-tagged captured variadic argument for Pass 2/3 of positional `mp_doprintf`. */
typedef struct {
    ArgKind kind;
    union {
        int i;
        unsigned int u;
        long l;
        unsigned long ul;
        long long ll;
        unsigned long long ull;
        intmax_t im;
        uintmax_t uim;
        size_t sz;
        ptrdiff_t pd;
        mp_size_t msz;
        mp_limb_t limb;
        double d;
        long double ld;
        wint_t wi;
        const void *p;
    } v;
} ArgVal;

/* Parse optional `n$` positional argument prefix (advancing `*pp` only on `$`). */
/* Returns: >0 positional index (1..MAX_POS_ARGS), 0 if not positional, -1 if invalid ($ with 0 or >MAX_POS_ARGS). */
static int parse_pos_index(const char **pp) {
    const char *q = *pp;
    if (!isdigit((unsigned char)*q)) return 0;
    int leading_zero = (*q == '0');
    unsigned long idx = 0;
    while (isdigit((unsigned char)*q)) {
        unsigned long d = (unsigned long)(*q - '0');
        if (idx <= MAX_POS_ARGS) idx = idx * 10 + d;
        q++;
    }
    if (*q != '$') return 0;
    *pp = q + 1;
    if (leading_zero || idx == 0 || idx > MAX_POS_ARGS) return -1;
    return (int)idx;
}

/* Complete parsed conversion specifier (after `%`) supporting sequential and `%n$` modes. */
typedef struct {
    FmtSpec sp;
    int pos_val;
    int dyn_width;
    int pos_width;
    int dyn_prec;
    int pos_prec;
    char mp_mod;
    LenMod len;
    char conv;
} ParsedFmtSpec;

/* Parse flags, width/`*`, precision/`.*`, GMP/C length modifier, and conversion character.
 * Advances `*pp` past the conversion character and returns `0` only on premature NUL.
 */
static int parse_fmt_spec(const char **pp, ParsedFmtSpec *ps) {
    const char *p = *pp;
    memset(ps, 0, sizeof(*ps));

    ps->pos_val = parse_pos_index(&p);

    while (*p == '-' || *p == '+' || *p == ' ' || *p == '#' || *p == '0' || *p == '\'') {
        if (*p == '-') ps->sp.left = 1;
        else if (*p == '+') ps->sp.plus = 1;
        else if (*p == ' ') ps->sp.space = 1;
        else if (*p == '#') ps->sp.alt = 1;
        else if (*p == '0') ps->sp.zero = 1;
        else if (*p == '\'') ps->sp.group = 1;
        p++;
    }

    if (*p == '*') {
        p++;
        ps->dyn_width = 1;
        ps->pos_width = parse_pos_index(&p);
        ps->sp.has_width = 1;
    } else if (isdigit((unsigned char)*p)) {
        size_t w = 0;
        while (isdigit((unsigned char)*p)) {
            size_t d = (size_t)(*p - '0');
            w = (w > (SIZE_MAX - d) / 10U) ? SIZE_MAX : (w * 10U + d);
            p++;
        }
        ps->sp.width = w;
        ps->sp.has_width = 1;
    }

    if (*p == '.') {
        p++;
        ps->sp.has_prec = 1;
        if (*p == '*') {
            p++;
            ps->dyn_prec = 1;
            ps->pos_prec = parse_pos_index(&p);
        } else if (isdigit((unsigned char)*p)) {
            size_t pr = 0;
            while (isdigit((unsigned char)*p)) {
                size_t d = (size_t)(*p - '0');
                pr = (pr > (SIZE_MAX - d) / 10U) ? SIZE_MAX : (pr * 10U + d);
                p++;
            }
            ps->sp.prec = pr;
        } else {
            ps->sp.empty_prec = 1;
        }
    }

    if (*p == 'Z' || *p == 'Q' || *p == 'F' || *p == 'N' || *p == 'M') {
        ps->mp_mod = *p++;
    } else if (*p == 'h') {
        p++;
        if (*p == 'h') { ps->len = LEN_HH; p++; }
        else ps->len = LEN_H;
    } else if (*p == 'l') {
        p++;
        if (*p == 'l') { ps->len = LEN_LL; p++; }
        else ps->len = LEN_L;
    } else if (*p == 'j') { ps->len = LEN_J; p++; }
    else if (*p == 'z') { ps->len = LEN_Z; p++; }
    else if (*p == 't') { ps->len = LEN_T; p++; }
    else if (*p == 'L') { ps->len = LEN_CAP_L; p++; }

    ps->conv = *p;
    if (ps->conv == 0) {
        *pp = p;
        return 0;
    }
    p++;
    *pp = p;
    return 1;
}

/* Determine the `va_arg` promotion/storage kind consumed by `ps`'s primary conversion value. */
static ArgKind value_arg_kind(const ParsedFmtSpec *ps) {
    if (ps->mp_mod == 'Z' || ps->mp_mod == 'Q' || ps->mp_mod == 'F' || ps->mp_mod == 'N') {
        return AK_PTR;
    }
    if (ps->mp_mod == 'M') return AK_LIMB;
    if (ps->conv == 'n') return AK_PTR;
    if (ps->conv == 'd' || ps->conv == 'i') {
        switch (ps->len) {
            case LEN_L: return AK_LONG;
            case LEN_LL: return AK_LLONG;
            case LEN_J: return AK_INTMAX;
            case LEN_Z: return AK_PTRDIFF;
            case LEN_T: return AK_PTRDIFF;
            default: return AK_INT;
        }
    }
    if (ps->conv == 'u' || ps->conv == 'o' || ps->conv == 'x' || ps->conv == 'X') {
        switch (ps->len) {
            case LEN_L: return AK_ULONG;
            case LEN_LL: return AK_ULLONG;
            case LEN_J: return AK_UINTMAX;
            case LEN_Z: return AK_SIZE;
            case LEN_T: return AK_PTRDIFF;
            default: return AK_UINT;
        }
    }
    if (ps->conv == 'f' || ps->conv == 'F' || ps->conv == 'e' || ps->conv == 'E' ||
        ps->conv == 'g' || ps->conv == 'G' || ps->conv == 'a' || ps->conv == 'A') {
        return (ps->len == LEN_CAP_L) ? AK_LDOUBLE : AK_DOUBLE;
    }
    if (ps->conv == 'c') return (ps->len == LEN_L) ? AK_WINT : AK_INT;
    if (ps->conv == 's' || ps->conv == 'p') return AK_PTR;
    return AK_NONE;
}

/* Record and type-check slot `idx` in `kinds`, permitting signed/unsigned slot reuse within the same C integer rank. */
static int record_pos_slot(ArgKind *kinds, int *max_arg, int idx, ArgKind k) {
    if (idx <= 0 || idx > MAX_POS_ARGS) return 0;
    if (idx > *max_arg) *max_arg = idx;
    if (kinds[idx] == AK_NONE) {
        kinds[idx] = k;
        return 1;
    }
    if (kinds[idx] == k) return 1;
    if ((kinds[idx] == AK_INT && k == AK_UINT) || (kinds[idx] == AK_UINT && k == AK_INT)) return 1;
    if ((kinds[idx] == AK_LONG && k == AK_ULONG) || (kinds[idx] == AK_ULONG && k == AK_LONG)) return 1;
    if ((kinds[idx] == AK_LLONG && k == AK_ULLONG) || (kinds[idx] == AK_ULLONG && k == AK_LLONG)) return 1;
    if ((kinds[idx] == AK_INTMAX && k == AK_UINTMAX) || (kinds[idx] == AK_UINTMAX && k == AK_INTMAX)) return 1;
    if ((kinds[idx] == AK_SIZE && k == AK_PTRDIFF) || (kinds[idx] == AK_PTRDIFF && k == AK_SIZE)) return 1;
    return 0;
}

/* Resolve dynamic `*` width/precision and format one parsed conversion specifier.
 * - Negative `*` width sets left-alignment (`-(long)w` avoids `INT_MIN` UB); negative `*` precision clears `has_prec`.
 * - Sequential mode (`args == NULL`) pulls directly from `ap`; positional mode reads captured `args[]`
 *   (with `%N` reading consecutive slots `[pos_val]` = `mp_srcptr` and `[pos_val + 1]` = `mp_size_t`,
 *   wrapped in zero-copy `MPZ_ROINIT_N`).
 */
static void emit_parsed_spec(OutSink *s, const ParsedFmtSpec *ps, const ArgVal *args, va_list *ap) {
    FmtSpec sp = ps->sp;
    if (ps->dyn_width) {
        int w = args ? args[ps->pos_width].v.i : va_arg(*ap, int);
        if (w < 0) {
            sp.left = 1;
            sp.width = (size_t)(-(w + 1)) + 1U;
        } else {
            sp.width = (size_t)w;
        }
        sp.has_width = 1;
    }
    if (ps->dyn_prec) {
        int pr = args ? args[ps->pos_prec].v.i : va_arg(*ap, int);
        if (pr < 0) sp.has_prec = 0;
        else {
            sp.prec = (size_t)pr;
            sp.empty_prec = 0;
        }
    }

    char conv = ps->conv;
    LenMod len = ps->len;
    const ArgVal *av = args ? &args[ps->pos_val] : NULL;

    if (ps->mp_mod == 'Z') {
        mpz_srcptr z = av ? (mpz_srcptr)av->v.p : va_arg(*ap, mpz_srcptr);
        format_mpz(s, &sp, conv, z, 1);
    } else if (ps->mp_mod == 'Q') {
        mpq_srcptr q = av ? (mpq_srcptr)av->v.p : va_arg(*ap, mpq_srcptr);
        format_mpq(s, &sp, conv, q);
    } else if (ps->mp_mod == 'F') {
        mpf_srcptr f = av ? (mpf_srcptr)av->v.p : va_arg(*ap, mpf_srcptr);
        format_mpf(s, &sp, conv, f);
    } else if (ps->mp_mod == 'N') {
        mp_srcptr xp = av ? (mp_srcptr)av->v.p : va_arg(*ap, mp_srcptr);
        mp_size_t xn = args ? args[ps->pos_val + 1].v.msz : va_arg(*ap, mp_size_t);
        int is_neg = (xn < 0);
        size_t abs_n = is_neg ? ((size_t)(-(xn + 1)) + 1U) : (size_t)xn;
        while (abs_n > 0 && xp[abs_n - 1] == 0) abs_n--;
        if (abs_n > (size_t)INT_MAX) abort();
        int ro_sz = (abs_n == 0) ? 0 : (is_neg ? -(int)abs_n : (int)abs_n);
        mpz_t tmp = MPZ_ROINIT_N((mp_ptr)xp, ro_sz);
        format_mpz(s, &sp, conv, tmp, 1);
    } else if (ps->mp_mod == 'M') {
        mp_limb_t m = av ? av->v.limb : va_arg(*ap, mp_limb_t);
        mpz_t tmp = MPZ_ROINIT_N(&m, m ? 1 : 0);
        format_mpz(s, &sp, conv, tmp, 0);
    } else if (conv == 'n') {
        void *ptr = av ? (void *)(uintptr_t)av->v.p : va_arg(*ap, void *);
        switch (len) {
            case LEN_HH: *(signed char *)ptr = (signed char)s->total; break;
            case LEN_H: *(short *)ptr = (short)s->total; break;
            case LEN_L: *(long *)ptr = (long)s->total; break;
            case LEN_LL: *(long long *)ptr = (long long)s->total; break;
            case LEN_J: *(intmax_t *)ptr = (intmax_t)s->total; break;
            case LEN_Z: *(size_t *)ptr = s->total; break;
            case LEN_T: *(ptrdiff_t *)ptr = (ptrdiff_t)s->total; break;
            default: *(int *)ptr = (int)s->total; break;
        }
    } else if (conv == 'd' || conv == 'i') {
        switch (len) {
            case LEN_L: forward_std_printf(s, &sp, len, conv, av ? (av->kind == AK_ULONG ? (long)av->v.ul : av->v.l) : va_arg(*ap, long)); break;
            case LEN_LL: forward_std_printf(s, &sp, len, conv, av ? (av->kind == AK_ULLONG ? (long long)av->v.ull : av->v.ll) : va_arg(*ap, long long)); break;
            case LEN_J: forward_std_printf(s, &sp, len, conv, av ? (av->kind == AK_UINTMAX ? (intmax_t)av->v.uim : av->v.im) : va_arg(*ap, intmax_t)); break;
            case LEN_Z: forward_std_printf(s, &sp, len, conv, av ? (av->kind == AK_SIZE ? (ptrdiff_t)av->v.sz : av->v.pd) : va_arg(*ap, ptrdiff_t)); break;
            case LEN_T: forward_std_printf(s, &sp, len, conv, av ? (av->kind == AK_SIZE ? (ptrdiff_t)av->v.sz : av->v.pd) : va_arg(*ap, ptrdiff_t)); break;
            default: forward_std_printf(s, &sp, len, conv, av ? (av->kind == AK_UINT ? (int)av->v.u : av->v.i) : va_arg(*ap, int)); break;
        }
    } else if (conv == 'u' || conv == 'o' || conv == 'x' || conv == 'X') {
        switch (len) {
            case LEN_L: forward_std_printf(s, &sp, len, conv, av ? (av->kind == AK_LONG ? (unsigned long)av->v.l : av->v.ul) : va_arg(*ap, unsigned long)); break;
            case LEN_LL: forward_std_printf(s, &sp, len, conv, av ? (av->kind == AK_LLONG ? (unsigned long long)av->v.ll : av->v.ull) : va_arg(*ap, unsigned long long)); break;
            case LEN_J: forward_std_printf(s, &sp, len, conv, av ? (av->kind == AK_INTMAX ? (uintmax_t)av->v.im : av->v.uim) : va_arg(*ap, uintmax_t)); break;
            case LEN_Z: forward_std_printf(s, &sp, len, conv, av ? (av->kind == AK_PTRDIFF ? (size_t)av->v.pd : av->v.sz) : va_arg(*ap, size_t)); break;
            case LEN_T: forward_std_printf(s, &sp, len, conv, av ? (av->kind == AK_SIZE ? (ptrdiff_t)av->v.sz : av->v.pd) : va_arg(*ap, ptrdiff_t)); break;
            default: forward_std_printf(s, &sp, len, conv, av ? (av->kind == AK_INT ? (unsigned int)av->v.i : av->v.u) : va_arg(*ap, unsigned int)); break;
        }
    } else if (conv == 'f' || conv == 'F' || conv == 'e' || conv == 'E' ||
               conv == 'g' || conv == 'G' || conv == 'a' || conv == 'A') {
        if (len == LEN_CAP_L) forward_std_printf(s, &sp, len, conv, av ? av->v.ld : va_arg(*ap, long double));
        else forward_std_printf(s, &sp, len, conv, av ? av->v.d : va_arg(*ap, double));
    } else if (conv == 'c') {
        if (len == LEN_L) forward_std_printf(s, &sp, len, conv, av ? av->v.wi : va_arg(*ap, wint_t));
        else forward_std_printf(s, &sp, len, conv, av ? (av->kind == AK_UINT ? (int)av->v.u : av->v.i) : va_arg(*ap, int));
    } else if (conv == 's' || conv == 'p') {
        forward_std_printf(s, &sp, len, conv, av ? av->v.p : va_arg(*ap, const void *));
    } else {
        sink_putc(s, conv);
    }
}

/* Scan `fmt` to detect any `%n$`, `*m$`, or `.*k$` positional syntax (selecting sequential fast path vs 3-pass). */
static int fmt_has_positional(const char *fmt) {
    const char *p = fmt;
    while (*p != 0) {
        if (*p != '%') { p++; continue; }
        p++;
        if (*p == '%') { p++; continue; }
        ParsedFmtSpec ps;
        if (!parse_fmt_spec(&p, &ps)) break;
        if (ps.pos_val != 0 || ps.pos_width != 0 || ps.pos_prec != 0) return 1;
    }
    return 0;
}

/* Core printf engine shared by all `gmp_*printf` sinks.
 * - Sequential fast path (`!fmt_has_positional`): single-pass zero-allocation `va_arg` dispatch.
 * - Positional 3-pass engine:
 *   1. Parse and validate all positional slots `1..max_arg` (reject gaps, mixed positional/sequential,
 *      out-of-range indices, or incompatible type reuse; stack buffer up to 64 slots, `mp_alloc` above).
 *   2. Extract `vals[1..max_arg]` sequentially from `va_list`.
 *   3. Replay `fmt` emitting conversions from `vals[]`.
 * Returns untruncated byte count on success, or `-1` on write/format error (`s->err`).
 */
static int mp_doprintf(OutSink *s, const char *fmt, va_list ap_in) {
    va_list ap;
    va_copy(ap, ap_in);

    if (!fmt_has_positional(fmt)) {
        const char *p = fmt;
        while (*p != 0 && !s->err) {
            if (*p != '%') {
                const char *start = p;
                while (*p != 0 && *p != '%') p++;
                sink_write(s, start, (size_t)(p - start));
                continue;
            }
            p++;
            if (*p == '%') {
                sink_putc(s, '%');
                p++;
                continue;
            }
            ParsedFmtSpec ps;
            if (!parse_fmt_spec(&p, &ps)) break;
            emit_parsed_spec(s, &ps, NULL, &ap);
        }
        va_end(ap);
        return (s->err || s->total > (size_t)INT_MAX) ? -1 : (int)s->total;
    }

    ArgKind stack_kinds[65];
    ArgKind *kinds = stack_kinds;
    int cap_slots = 65;
    memset(kinds, 0, (size_t)cap_slots * sizeof(ArgKind));
    int max_arg = 0;

    const char *scan = fmt;
    while (*scan != 0) {
        if (*scan != '%') { scan++; continue; }
        scan++;
        if (*scan == '%') { scan++; continue; }
        ParsedFmtSpec ps;
        if (!parse_fmt_spec(&scan, &ps)) { s->err = 1; break; }
        if (ps.pos_val < 0 || ps.pos_width < 0 || ps.pos_prec < 0) { s->err = 1; break; }
        if (ps.dyn_width && ps.pos_width <= 0) { s->err = 1; break; }
        if (ps.dyn_prec && ps.pos_prec <= 0) { s->err = 1; break; }
        ArgKind vk = value_arg_kind(&ps);
        if (vk != AK_NONE && ps.pos_val <= 0) { s->err = 1; break; }

        int needed = ps.pos_val;
        if (ps.mp_mod == 'N' && needed + 1 > needed) needed++;
        if (ps.pos_width > needed) needed = ps.pos_width;
        if (ps.pos_prec > needed) needed = ps.pos_prec;
        if (needed >= cap_slots) {
            if (needed > MAX_POS_ARGS) { s->err = 1; break; }
            int new_cap = cap_slots;
            while (new_cap <= needed) new_cap *= 2;
            if (new_cap > MAX_POS_ARGS + 1) new_cap = MAX_POS_ARGS + 1;
            ArgKind *nk = (ArgKind *)mp_alloc((size_t)new_cap * sizeof(ArgKind));
            memcpy(nk, kinds, (size_t)cap_slots * sizeof(ArgKind));
            memset(nk + cap_slots, 0, (size_t)(new_cap - cap_slots) * sizeof(ArgKind));
            if (kinds != stack_kinds) mp_free(kinds, (size_t)cap_slots * sizeof(ArgKind));
            kinds = nk;
            cap_slots = new_cap;
        }

        if (ps.dyn_width && !record_pos_slot(kinds, &max_arg, ps.pos_width, AK_INT)) { s->err = 1; break; }
        if (ps.dyn_prec && !record_pos_slot(kinds, &max_arg, ps.pos_prec, AK_INT)) { s->err = 1; break; }
        if (vk != AK_NONE) {
            if (!record_pos_slot(kinds, &max_arg, ps.pos_val, vk)) { s->err = 1; break; }
            if (ps.mp_mod == 'N' && !record_pos_slot(kinds, &max_arg, ps.pos_val + 1, AK_MP_SIZE)) {
                s->err = 1;
                break;
            }
        }
    }

    if (!s->err) {
        for (int i = 1; i <= max_arg; i++) {
            if (kinds[i] == AK_NONE) { s->err = 1; break; }
        }
    }

    ArgVal stack_vals[65];
    ArgVal *vals = stack_vals;
    size_t vals_cap = 65;
    if (!s->err) {
        if ((size_t)(max_arg + 1) > vals_cap) {
            vals_cap = (size_t)(max_arg + 1);
            vals = (ArgVal *)mp_alloc(vals_cap * sizeof(ArgVal));
        }
        for (int i = 1; i <= max_arg; i++) {
            vals[i].kind = kinds[i];
            switch (kinds[i]) {
                case AK_INT: vals[i].v.i = va_arg(ap, int); break;
                case AK_UINT: vals[i].v.u = va_arg(ap, unsigned int); break;
                case AK_LONG: vals[i].v.l = va_arg(ap, long); break;
                case AK_ULONG: vals[i].v.ul = va_arg(ap, unsigned long); break;
                case AK_LLONG: vals[i].v.ll = va_arg(ap, long long); break;
                case AK_ULLONG: vals[i].v.ull = va_arg(ap, unsigned long long); break;
                case AK_INTMAX: vals[i].v.im = va_arg(ap, intmax_t); break;
                case AK_UINTMAX: vals[i].v.uim = va_arg(ap, uintmax_t); break;
                case AK_SIZE: vals[i].v.sz = va_arg(ap, size_t); break;
                case AK_PTRDIFF: vals[i].v.pd = va_arg(ap, ptrdiff_t); break;
                case AK_MP_SIZE: vals[i].v.msz = va_arg(ap, mp_size_t); break;
                case AK_LIMB: vals[i].v.limb = va_arg(ap, mp_limb_t); break;
                case AK_DOUBLE: vals[i].v.d = va_arg(ap, double); break;
                case AK_LDOUBLE: vals[i].v.ld = va_arg(ap, long double); break;
                case AK_WINT: vals[i].v.wi = va_arg(ap, wint_t); break;
                case AK_PTR: vals[i].v.p = va_arg(ap, const void *); break;
                case AK_NONE: break;
            }
        }

        const char *p = fmt;
        while (*p != 0 && !s->err) {
            if (*p != '%') {
                const char *start = p;
                while (*p != 0 && *p != '%') p++;
                sink_write(s, start, (size_t)(p - start));
                continue;
            }
            p++;
            if (*p == '%') {
                sink_putc(s, '%');
                p++;
                continue;
            }
            ParsedFmtSpec ps;
            if (!parse_fmt_spec(&p, &ps)) break;
            emit_parsed_spec(s, &ps, vals, NULL);
        }
    }

    if (vals != stack_vals) mp_free(vals, vals_cap * sizeof(ArgVal));
    if (kinds != stack_kinds) mp_free(kinds, (size_t)cap_slots * sizeof(ArgKind));
    va_end(ap);
    return (s->err || s->total > (size_t)INT_MAX) ? -1 : (int)s->total;
}

/* Format into bounded buffer `buf[0..size]` (`gmp_vsnprintf`); always NUL-terminates when `buf && size > 0`. */
__GMP_DECLSPEC int gmp_vsnprintf(char *buf, size_t size, const char *fmt, va_list ap) {
    OutSink s = { .kind = SINK_BUF, .fp = NULL, .buf = buf, .cap = size, .total = 0, .err = 0 };
    int ret = mp_doprintf(&s, fmt, ap);
    if (buf != NULL && size > 0) {
        size_t term = s.total < size ? s.total : (size - 1);
        buf[term] = 0;
    }
    return ret;
}

/* Variadic bounded buffer formatting (`gmp_snprintf`). */
__GMP_DECLSPEC int gmp_snprintf(char *buf, size_t size, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int ret = gmp_vsnprintf(buf, size, fmt, ap);
    va_end(ap);
    return ret;
}

/* Unbounded buffer formatting (`gmp_vsprintf`). */
__GMP_DECLSPEC int gmp_vsprintf(char *buf, const char *fmt, va_list ap) {
    return gmp_vsnprintf(buf, (size_t)-1, fmt, ap);
}

/* Variadic unbounded buffer formatting (`gmp_sprintf`). */
__GMP_DECLSPEC int gmp_sprintf(char *buf, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int ret = gmp_vsprintf(buf, fmt, ap);
    va_end(ap);
    return ret;
}

/* Allocate exact-sized `total + 1` buffer via active GMP hooks and write formatted string into `*pp`.
 * Reallocates down to exact `s.total + 1` so callers freeing via `free_func(p, strlen(p) + 1)` match.
 * On format/write error, frees any scratch allocation, sets `*pp = NULL`, and returns `-1`.
 */
__GMP_DECLSPEC int gmp_vasprintf(char **pp, const char *fmt, va_list ap) {
    OutSink s = { .kind = SINK_ALLOC, .fp = NULL, .buf = NULL, .cap = 0, .total = 0, .err = 0 };
    int ret = mp_doprintf(&s, fmt, ap);
    if (ret < 0) {
        if (s.buf) mp_free(s.buf, s.cap);
        *pp = NULL;
        return -1;
    }
    if (s.buf == NULL) {
        s.buf = (char *)mp_alloc(1);
        s.buf[0] = 0;
    } else {
        s.buf[s.total] = 0;
        if (s.cap != s.total + 1) {
            s.buf = (char *)mp_realloc(s.buf, s.cap, s.total + 1);
        }
    }
    *pp = s.buf;
    return ret;
}

/* Variadic allocating formatting (`gmp_asprintf`). */
__GMP_DECLSPEC int gmp_asprintf(char **pp, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int ret = gmp_vasprintf(pp, fmt, ap);
    va_end(ap);
    return ret;
}

/* Format directly to `FILE *fp` (`gmp_vfprintf`). */
__GMP_DECLSPEC int gmp_vfprintf(FILE *fp, const char *fmt, va_list ap) {
    OutSink s = { .kind = SINK_FILE, .fp = fp, .buf = NULL, .cap = 0, .total = 0, .err = 0 };
    return mp_doprintf(&s, fmt, ap);
}

/* Variadic stream formatting (`gmp_fprintf`). */
__GMP_DECLSPEC int gmp_fprintf(FILE *fp, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int ret = gmp_vfprintf(fp, fmt, ap);
    va_end(ap);
    return ret;
}

/* Format directly to `stdout` (`gmp_vprintf`). */
__GMP_DECLSPEC int gmp_vprintf(const char *fmt, va_list ap) {
    return gmp_vfprintf(stdout, fmt, ap);
}

/* Variadic formatting to `stdout` (`gmp_printf`). */
__GMP_DECLSPEC int gmp_printf(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int ret = gmp_vprintf(fmt, ap);
    va_end(ap);
    return ret;
}

/* Dual __gmp_* aliases */
__GMP_DECLSPEC int __gmp_vsnprintf(char *buf, size_t size, const char *fmt, va_list ap) { return gmp_vsnprintf(buf, size, fmt, ap); }
__GMP_DECLSPEC int __gmp_vsprintf(char *buf, const char *fmt, va_list ap) { return gmp_vsprintf(buf, fmt, ap); }
__GMP_DECLSPEC int __gmp_vasprintf(char **pp, const char *fmt, va_list ap) { return gmp_vasprintf(pp, fmt, ap); }
__GMP_DECLSPEC int __gmp_vfprintf(FILE *fp, const char *fmt, va_list ap) { return gmp_vfprintf(fp, fmt, ap); }
__GMP_DECLSPEC int __gmp_vprintf(const char *fmt, va_list ap) { return gmp_vprintf(fmt, ap); }

__GMP_DECLSPEC int __gmp_snprintf(char *buf, size_t size, const char *fmt, ...) {
    va_list ap; va_start(ap, fmt); int r = gmp_vsnprintf(buf, size, fmt, ap); va_end(ap); return r;
}
__GMP_DECLSPEC int __gmp_sprintf(char *buf, const char *fmt, ...) {
    va_list ap; va_start(ap, fmt); int r = gmp_vsprintf(buf, fmt, ap); va_end(ap); return r;
}
__GMP_DECLSPEC int __gmp_asprintf(char **pp, const char *fmt, ...) {
    va_list ap; va_start(ap, fmt); int r = gmp_vasprintf(pp, fmt, ap); va_end(ap); return r;
}
__GMP_DECLSPEC int __gmp_fprintf(FILE *fp, const char *fmt, ...) {
    va_list ap; va_start(ap, fmt); int r = gmp_vfprintf(fp, fmt, ap); va_end(ap); return r;
}
__GMP_DECLSPEC int __gmp_printf(const char *fmt, ...) {
    va_list ap; va_start(ap, fmt); int r = gmp_vprintf(fmt, ap); va_end(ap); return r;
}
