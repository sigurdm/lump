/* SPDX-License-Identifier: MIT OR Apache-2.0
 * Clean-room C++ expression-template interface for lump (gmpxx.h).
 *
 * Architecture & literature:
 * - Lazy C++ expression templates: Todd L. Veldhuizen, "Expression Templates",
 *   C++ Report 7(5), 1995, pp. 26–31.
 * - Value semantics, promotion lattice (`mpz < mpq < mpf`), `mpf_class` precision
 *   inheritance, C++11 `_mpz`/`_mpq`/`_mpf` literals, and `std::numeric_limits` follow
 *   the public GNU MP 6.3.0 C++ Class Interface documentation.
 *
 * CRITICAL PITFALL — `auto` AND EXPRESSION TEMPLATES:
 * Binary/unary operators return temporary `__gmp_expr<Tag, Node>` objects holding
 * `const&` references (`expr_store`) to operand `mpz_class`/`mpq_class`/`mpf_class`
 * values. NEVER capture an unevaluated expression with `auto x = a + b;` across
 * temporary lifetimes or mutations of `a`/`b`; bind to a concrete value type
 * (`mpz_class x = a + b;`, `mpq_class`, or `mpf_class`) to materialize immediately.
 *
 * ALIASING & PRECISION CONTRACTS:
 * - Every assignment checks `touches(dst, sizeof(*dst))` before evaluating in place into
 *   `dst`, falling back to RAII temporaries (`temp_mpz`, `temp_mpq`, `temp_mpf`) on alias.
 * - `mpf_class` assigns evaluate at `max(dst.get_prec(), expr.raw_prec())`; copy-ctors
 *   inherit source precision unless explicit `(expr, prec)` is passed; move-assignment swaps
 *   precisions as well as values (`mpf_swap`).
 * - Scalar promotion covers standard integer types through `unsigned long` (`long long` /
 *   `unsigned long long` are intentionally excluded per the public GMP C++ interface)
 *   and floating types `float`, `double`, `long double`.
 */

#ifndef LUMP_CXX_H
#define LUMP_CXX_H

#include <gmp.h>

#ifndef __GMP_PLUSPLUS__
#  define __GMP_PLUSPLUS__ 1
#endif

#include <algorithm>
#include <cctype>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstring>
#include <functional>
#include <ios>
#include <istream>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#if !defined(__cplusplus) || __cplusplus < 201103L
#error "lump <gmpxx.h> requires C++11 or later"
#endif
#define __MP_NOEXCEPT noexcept

#if defined(__GNUC__) || defined(__clang__)
#define __MP_MAY_ALIAS __attribute__((__may_alias__))
#else
#define __MP_MAY_ALIAS
#endif

template <class T, class U>
class __gmp_expr;

typedef __gmp_expr<mpz_t, mpz_t> mpz_class;
typedef __gmp_expr<mpq_t, mpq_t> mpq_class;
typedef __gmp_expr<mpf_t, mpf_t> mpf_class;

namespace __mp_cxx_detail {

/* Release strings allocated by `mp*_get_str(nullptr, ...)` via the active GMP free hook. */
inline void free_c_str(char *p) {
    if (!p) return;
    void (*freefunc)(void *, size_t) = nullptr;
    mp_get_memory_functions(nullptr, nullptr, &freefunc);
    freefunc(p, std::strlen(p) + 1);
}

/* RAII guard releasing GMP-allocated C strings even if std::string/ostream throws. */
struct c_str_guard {
    char *ptr;
    explicit c_str_guard(char *p = nullptr) : ptr(p) {}
    ~c_str_guard() { if (ptr) free_c_str(ptr); }
    c_str_guard(const c_str_guard &) = delete;
    c_str_guard &operator=(const c_str_guard &) = delete;
};

/* Half-open byte-range overlap check using total pointer order (`std::less`). */
inline bool ptr_overlaps(const void *a, size_t sa, const void *b, size_t sb) {
    if (sa == 0 || sb == 0 || a == nullptr || b == nullptr) return false;
    const unsigned char *pa = static_cast<const unsigned char *>(a);
    const unsigned char *pb = static_cast<const unsigned char *>(b);
    std::less<const unsigned char *> lt;
    return lt(pa, pb + sb) && lt(pb, pa + sa);
}

/* Type traits for scalars (`bool`..`unsigned long`; `long long` excluded per GMP C++ rules)
 * and tag promotion lattice (`mpz_t` rank 1 < `mpq_t` rank 2 < `mpf_t` rank 3).
 */
template <class T> struct is_int_scalar : std::false_type {};
template <> struct is_int_scalar<bool> : std::true_type {};
template <> struct is_int_scalar<char> : std::true_type {};
template <> struct is_int_scalar<signed char> : std::true_type {};
template <> struct is_int_scalar<unsigned char> : std::true_type {};
template <> struct is_int_scalar<short> : std::true_type {};
template <> struct is_int_scalar<unsigned short> : std::true_type {};
template <> struct is_int_scalar<int> : std::true_type {};
template <> struct is_int_scalar<unsigned int> : std::true_type {};
template <> struct is_int_scalar<long> : std::true_type {};
template <> struct is_int_scalar<unsigned long> : std::true_type {};

template <class T> struct is_float_scalar : std::false_type {};
template <> struct is_float_scalar<float> : std::true_type {};
template <> struct is_float_scalar<double> : std::true_type {};
template <> struct is_float_scalar<long double> : std::true_type {};

template <class T>
struct is_scalar : std::integral_constant<bool,
    is_int_scalar<typename std::decay<T>::type>::value ||
    is_float_scalar<typename std::decay<T>::type>::value> {};

template <class T> struct is_mp_expr : std::false_type {};
template <class T, class U> struct is_mp_expr<__gmp_expr<T, U>> : std::true_type {};

template <class T> struct is_mpz_tag : std::false_type {};
template <> struct is_mpz_tag<mpz_t> : std::true_type {};

template <class T> struct is_mpz_or_int : std::false_type {};
template <class U> struct is_mpz_or_int<__gmp_expr<mpz_t, U>> : std::true_type {};

template <class T>
struct type_rank;
template <> struct type_rank<mpz_t> { static constexpr int value = 1; };
template <> struct type_rank<mpq_t> { static constexpr int value = 2; };
template <> struct type_rank<mpf_t> { static constexpr int value = 3; };

template <int R> struct tag_by_rank;
template <> struct tag_by_rank<1> { typedef mpz_t type; };
template <> struct tag_by_rank<2> { typedef mpq_t type; };
template <> struct tag_by_rank<3> { typedef mpf_t type; };

template <class T1, class T2>
struct promote_tags {
    typedef typename tag_by_rank<(type_rank<T1>::value > type_rank<T2>::value
        ? type_rank<T1>::value : type_rank<T2>::value)>::type type;
};

/* Scalar conversion helpers without signed UB on `LONG_MIN` (`-(v + 1) + 1`). */
inline unsigned long abs_slong(long v) {
    if (v >= 0) return static_cast<unsigned long>(v);
    return static_cast<unsigned long>(-(v + 1)) + 1UL;
}

template <class S, bool IsFloat = is_float_scalar<S>::value, bool IsSigned = std::is_signed<S>::value>
struct scalar_conv;

template <class S, bool IsSigned>
struct scalar_conv<S, true, IsSigned> {
    static void assign_mpz(mpz_ptr z, S v) { mpz_set_d(z, static_cast<double>(v)); }
    static void assign_mpq(mpq_ptr q, S v) { mpq_set_d(q, static_cast<double>(v)); }
    static void assign_mpf(mpf_ptr f, S v) { mpf_set_d(f, static_cast<double>(v)); }
    static int cmp_mpz(mpz_srcptr z, S v) { return mpz_cmp_d(z, static_cast<double>(v)); }
    static int cmp_mpf(mpf_srcptr f, S v) { return mpf_cmp_d(f, static_cast<double>(v)); }
};

/* Exact `long double` conversion preserving extended/quad precision bits and full exponent range. */
inline void ld_to_mpf(mpf_ptr dst, long double v) {
    if (!std::isfinite(v) || v == 0.0L) {
        mpf_set_ui(dst, 0UL);
        return;
    }
    bool neg = (v < 0.0L);
    int e2 = 0;
    long double frac = std::frexp(std::fabs(v), &e2);
    mp_bitcnt_t work_prec = std::max<mp_bitcnt_t>(mpf_get_prec(dst), 256);
    mpf_t tmp;
    mpf_init2(tmp, work_prec);
    mpf_set_ui(tmp, 0UL);
    int pulled_bits = 0;
    while (frac != 0.0L && pulled_bits < LDBL_MANT_DIG + 32) {
        frac *= 1073741824.0L; /* 2^30 */
        unsigned long chunk = static_cast<unsigned long>(frac);
        frac -= static_cast<long double>(chunk);
        mpf_mul_2exp(tmp, tmp, 30UL);
        mpf_add_ui(tmp, tmp, chunk);
        pulled_bits += 30;
    }
    long net_exp = static_cast<long>(e2) - static_cast<long>(pulled_bits);
    if (net_exp > 0) {
        mpf_mul_2exp(tmp, tmp, static_cast<mp_bitcnt_t>(net_exp));
    } else if (net_exp < 0) {
        mp_bitcnt_t neg_shift = static_cast<mp_bitcnt_t>(-(net_exp + 1L)) + 1UL;
        mpf_div_2exp(tmp, tmp, neg_shift);
    }
    if (neg) mpf_neg(tmp, tmp);
    mpf_set(dst, tmp);
    mpf_clear(tmp);
}

template <>
struct scalar_conv<long double, true, true> {
    static void assign_mpz(mpz_ptr z, long double v) {
        if (!std::isfinite(v) || v == 0.0L) { mpz_set_ui(z, 0UL); return; }
        mpf_t f;
        mpf_init2(f, 256);
        ld_to_mpf(f, v);
        mpz_set_f(z, f);
        mpf_clear(f);
    }
    static void assign_mpq(mpq_ptr q, long double v) {
        if (!std::isfinite(v) || v == 0.0L) { mpq_set_ui(q, 0UL, 1UL); return; }
        mpf_t f;
        mpf_init2(f, 256);
        ld_to_mpf(f, v);
        mpq_set_f(q, f);
        mpf_clear(f);
    }
    static void assign_mpf(mpf_ptr f, long double v) {
        ld_to_mpf(f, v);
    }
    static int cmp_mpz(mpz_srcptr z, long double v) {
        if (std::isinf(v)) return (v > 0.0L) ? -1 : 1;
        if (std::isnan(v)) return 0;
        mpq_t qz, qv;
        mpq_init(qz);
        mpq_init(qv);
        mpq_set_z(qz, z);
        assign_mpq(qv, v);
        int r = mpq_cmp(qz, qv);
        mpq_clear(qz);
        mpq_clear(qv);
        return r;
    }
    static int cmp_mpf(mpf_srcptr f, long double v) {
        if (std::isinf(v)) return (v > 0.0L) ? -1 : 1;
        if (std::isnan(v)) return 0;
        mpf_t vf;
        mpf_init2(vf, std::max<mp_bitcnt_t>(mpf_get_prec(f), 256));
        ld_to_mpf(vf, v);
        int r = mpf_cmp(f, vf);
        mpf_clear(vf);
        return r;
    }
};

template <class S>
struct scalar_conv<S, false, true> {
    static void assign_mpz(mpz_ptr z, S v) { mpz_set_si(z, static_cast<long>(v)); }
    static void assign_mpq(mpq_ptr q, S v) { mpq_set_si(q, static_cast<long>(v), 1UL); }
    static void assign_mpf(mpf_ptr f, S v) { mpf_set_si(f, static_cast<long>(v)); }
    static int cmp_mpz(mpz_srcptr z, S v) { return mpz_cmp_si(z, static_cast<long>(v)); }
    static int cmp_mpf(mpf_srcptr f, S v) { return mpf_cmp_si(f, static_cast<long>(v)); }
};

template <class S>
struct scalar_conv<S, false, false> {
    static void assign_mpz(mpz_ptr z, S v) { mpz_set_ui(z, static_cast<unsigned long>(v)); }
    static void assign_mpq(mpq_ptr q, S v) { mpq_set_ui(q, static_cast<unsigned long>(v), 1UL); }
    static void assign_mpf(mpf_ptr f, S v) { mpf_set_ui(f, static_cast<unsigned long>(v)); }
    static int cmp_mpz(mpz_srcptr z, S v) { return mpz_cmp_ui(z, static_cast<unsigned long>(v)); }
    static int cmp_mpf(mpf_srcptr f, S v) { return mpf_cmp_ui(f, static_cast<unsigned long>(v)); }
};

/* RAII temporary guards wrapping C init/clear for exception safety during evaluation. */
struct temp_mpz {
    mpz_t v;
    temp_mpz() { mpz_init(v); }
    ~temp_mpz() { mpz_clear(v); }
};

struct temp_mpq {
    mpq_t v;
    temp_mpq() { mpq_init(v); }
    ~temp_mpq() { mpq_clear(v); }
};

struct temp_mpf {
    mpf_t v;
    explicit temp_mpf(mp_bitcnt_t prec) { mpf_init2(v, prec ? prec : mpf_get_default_prec()); }
    ~temp_mpf() { mpf_clear(v); }
};

/* Expression storage policy: lvalue `mp*_class` leaves are captured by `const&`
 * (source of the `auto` dangling-reference pitfall); compound expressions/scalars by value.
 */
template <class T> struct expr_store { typedef T type; };
template <> struct expr_store<__gmp_expr<mpz_t, mpz_t>> { typedef const __gmp_expr<mpz_t, mpz_t> &type; };
template <> struct expr_store<__gmp_expr<mpq_t, mpq_t>> { typedef const __gmp_expr<mpq_t, mpq_t> &type; };
template <> struct expr_store<__gmp_expr<mpf_t, mpf_t>> { typedef const __gmp_expr<mpf_t, mpf_t> &type; };

/* Forward declarations for node wrappers */
template <class E, class Op> struct unary_node;
template <class L, class R, class Op> struct binary_node;

/* Leaf / scalar / expr uniform helpers */
template <class S>
struct scalar_wrap {
    S val;
    typedef S scalar_type;
    explicit scalar_wrap(S v) : val(v) {}
    mp_bitcnt_t raw_prec() const { return 0; }
    bool touches(const void *, size_t) const { return false; }
    void eval_z(mpz_ptr dst) const { scalar_conv<S>::assign_mpz(dst, val); }
    void eval_q(mpq_ptr dst) const { scalar_conv<S>::assign_mpq(dst, val); }
    void eval_f(mpf_ptr dst, mp_bitcnt_t) const { scalar_conv<S>::assign_mpf(dst, val); }
};

template <class X, bool IsScalar = is_scalar<typename std::decay<X>::type>::value>
struct arg_wrap_t {
    typedef typename std::decay<X>::type type;
    static const X &make(const X &x) { return x; }
};
template <class X>
struct arg_wrap_t<X, true> {
    typedef scalar_wrap<typename std::decay<X>::type> type;
    static type make(const X &x) { return type(x); }
};

/* Operation tags */
struct op_plus {};
struct op_minus {};
struct op_mul {};
struct op_div {};
struct op_mod {};
struct op_and {};
struct op_ior {};
struct op_xor {};
struct op_lshift {};
struct op_rshift {};
struct op_neg {};
struct op_com {};
struct op_abs {};
struct op_sqrt {};
struct op_trunc {};
struct op_floor {};
struct op_ceil {};
struct op_gcd {};
struct op_lcm {};
struct op_hypot {};
struct op_fac {};
struct op_primorial {};
struct op_fib {};

/* Evaluation helpers for unary/binary nodes (declared after __gmp_expr or templated cleanly) */
template <class Dst, class Src>
inline mp_bitcnt_t node_raw_prec(const Src &x);

inline int cmp_raw_mpf_mpq(mpf_srcptr f, mpq_srcptr q) {
    temp_mpq tq;
    mpq_set_f(tq.v, f);
    return mpq_cmp(tq.v, q);
}

/* Stream formatting (`<<`) & parsing (`>>`) helpers honoring `ios_base` base/uppercase/showbase/width. */
inline void write_padded(std::ostream &os, const char *sign, size_t slen,
                         const char *pfx, size_t plen,
                         const char *body, size_t blen) {
    std::streamsize total = static_cast<std::streamsize>(slen + plen + blen);
    std::streamsize width = os.width();
    std::streamsize pad = (width > total) ? (width - total) : 0;
    std::ios::fmtflags adj = os.flags() & std::ios::adjustfield;
    char fillch = os.fill();

    auto put_fill = [&](std::streamsize n) {
        for (std::streamsize i = 0; i < n; ++i) os.put(fillch);
    };

    if (adj != std::ios::left && adj != std::ios::internal) put_fill(pad);
    if (slen) os.write(sign, static_cast<std::streamsize>(slen));
    if (plen) os.write(pfx, static_cast<std::streamsize>(plen));
    if (adj == std::ios::internal) put_fill(pad);
    if (blen) os.write(body, static_cast<std::streamsize>(blen));
    if (adj == std::ios::left) put_fill(pad);
    os.width(0);
}

inline int stream_base_out(std::ios::fmtflags fl) {
    std::ios::fmtflags bf = fl & std::ios::basefield;
    if (bf == std::ios::hex) return (fl & std::ios::uppercase) ? -16 : 16;
    if (bf == std::ios::oct) return 8;
    return 10;
}

inline int stream_base_in(std::ios::fmtflags fl) {
    std::ios::fmtflags bf = fl & std::ios::basefield;
    if (bf == std::ios::hex) return 16;
    if (bf == std::ios::oct) return 8;
    if (bf == std::ios::dec) return 10;
    return 0;
}

inline std::ostream &format_mpz_stream(std::ostream &os, mpz_srcptr z) {
    std::ostream::sentry ok(os);
    if (!ok) return os;
    std::ios::fmtflags fl = os.flags();
    int base = stream_base_out(fl);
    c_str_guard raw_g(mpz_get_str(nullptr, base, z));
    const char *digits = raw_g.ptr;
    char sign_buf[2];
    size_t slen = 0;
    if (digits[0] == '-') {
        sign_buf[slen++] = '-';
        digits++;
    } else if ((fl & std::ios::showpos) && base == 10) {
        sign_buf[slen++] = '+';
    }
    const char *pfx = "";
    size_t plen = 0;
    if (fl & std::ios::showbase) {
        if ((fl & std::ios::basefield) == std::ios::hex) {
            pfx = (fl & std::ios::uppercase) ? "0X" : "0x";
            plen = 2;
        } else if ((fl & std::ios::basefield) == std::ios::oct && mpz_sgn(z) != 0) {
            pfx = "0";
            plen = 1;
        }
    }
    write_padded(os, sign_buf, slen, pfx, plen, digits, std::strlen(digits));
    return os;
}

inline std::ostream &format_mpq_stream(std::ostream &os, mpq_srcptr q) {
    std::ostream::sentry ok(os);
    if (!ok) return os;
    if (mpz_cmp_ui(mpq_denref(q), 1) == 0) {
        return format_mpz_stream(os, mpq_numref(q));
    }
    std::ios::fmtflags fl = os.flags();
    int base = stream_base_out(fl);
    c_str_guard raw_n_g(mpz_get_str(nullptr, base, mpq_numref(q)));
    c_str_guard raw_d_g(mpz_get_str(nullptr, base, mpq_denref(q)));
    const char *dn = raw_n_g.ptr;
    char sign_buf[2];
    size_t slen = 0;
    if (dn[0] == '-') {
        sign_buf[slen++] = '-';
        dn++;
    } else if ((fl & std::ios::showpos) && base == 10) {
        sign_buf[slen++] = '+';
    }
    const char *pfx = "";
    size_t plen = 0;
    bool is_hex = ((fl & std::ios::basefield) == std::ios::hex);
    if (fl & std::ios::showbase) {
        if (is_hex) {
            pfx = (fl & std::ios::uppercase) ? "0X" : "0x";
            plen = 2;
        } else if ((fl & std::ios::basefield) == std::ios::oct) {
            pfx = "0";
            plen = 1;
        }
    }
    std::string body;
    bool num_pfx = is_hex || (mpz_sgn(mpq_numref(q)) != 0);
    bool den_pfx = is_hex || (mpz_sgn(mpq_denref(q)) != 0);
    body.append(dn);
    body.push_back('/');
    if (den_pfx && plen) body.append(pfx, plen);
    body.append(raw_d_g.ptr);
    write_padded(os, sign_buf, slen, num_pfx ? pfx : "", num_pfx ? plen : 0,
                 body.data(), body.size());
    return os;
}

inline int digit_val_ascii(char ch) {
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'a' && ch <= 'z') return 10 + (ch - 'a');
    if (ch >= 'A' && ch <= 'Z') return 10 + (ch - 'A');
    return 0;
}

inline void round_mpf_digits(std::string &digs, size_t keep_n, mp_exp_t &exp,
                             int abs_base, bool upper) {
    if (keep_n >= digs.size()) return;
    const char *tbl = upper ? "0123456789ABCDEF" : "0123456789abcdef";
    bool round_up = (digit_val_ascii(digs[keep_n]) * 2 >= abs_base);
    if (keep_n == 0) {
        if (round_up) {
            digs.assign(1, '1');
            exp++;
        } else {
            digs.clear();
        }
        return;
    }
    digs.resize(keep_n);
    if (round_up) {
        size_t i = keep_n;
        bool carry = true;
        while (i > 0 && carry) {
            i--;
            int v = digit_val_ascii(digs[i]) + 1;
            if (v < abs_base) {
                digs[i] = tbl[v];
                carry = false;
            } else {
                digs[i] = '0';
            }
        }
        if (carry) {
            digs.insert(digs.begin(), '1');
            digs.resize(keep_n);
            exp++;
        }
    }
}

inline void append_mpf_exp(std::string &out, char exp_ch, mp_exp_t c_exp) {
    out.push_back(exp_ch);
    bool neg = (c_exp < 0);
    out.push_back(neg ? '-' : '+');
    unsigned long long mag = neg
        ? (0ULL - static_cast<unsigned long long>(c_exp))
        : static_cast<unsigned long long>(c_exp);
    char rev[32];
    size_t n = 0;
    do {
        rev[n++] = static_cast<char>('0' + (mag % 10ULL));
        mag /= 10ULL;
    } while (mag > 0);
    if (n < 2) out.push_back('0');
    while (n > 0) out.push_back(rev[--n]);
}

inline std::ostream &format_mpf_nondec(std::ostream &os, mpf_srcptr f,
                                        std::ios::fmtflags fl, int abs_base,
                                        int prec_i) {
    bool is_hex = (abs_base == 16);
    bool upper = (fl & std::ios::uppercase) != 0;
    int str_base = is_hex ? (upper ? -16 : 16) : 8;
    std::ios::fmtflags ff = fl & std::ios::floatfield;
    bool is_fixed = (ff == std::ios::fixed);
    bool is_sci = (ff == std::ios::scientific);
    bool is_gen = (!is_fixed && !is_sci);
    size_t prec = static_cast<size_t>(prec_i);
    bool showpoint = (fl & std::ios::showpoint) != 0;
    char exp_ch = is_hex ? '@' : (upper ? 'E' : 'e');
    int sgn = mpf_sgn(f);

    char sign_buf[2];
    size_t slen = 0;
    if (sgn < 0) sign_buf[slen++] = '-';
    else if (fl & std::ios::showpos) sign_buf[slen++] = '+';

    std::string body;
    if (sgn == 0) {
        body.push_back('0');
        if (is_sci) {
            if (prec > 0 || showpoint) {
                body.push_back('.');
                body.append(prec, '0');
            }
            append_mpf_exp(body, exp_ch, 0);
        } else if (is_gen) {
            if (showpoint) {
                body.push_back('.');
                if (prec > 1) body.append(prec - 1, '0');
            }
        } else {
            if (prec > 0 || showpoint) {
                body.push_back('.');
                body.append(prec, '0');
            }
        }
    } else {
        mp_exp_t exp = 0;
        c_str_guard raw(mpf_get_str(nullptr, &exp, str_base, 0, f));
        if (!raw.ptr) {
            os.setstate(std::ios::badbit);
            return os;
        }
        const char *src = raw.ptr;
        if (src[0] == '-') src++;
        std::string digs(src);

        bool eff_sci = is_sci;
        size_t frac_prec = prec;
        bool strip_trailing = false;

        if (is_gen) {
            size_t sig = (prec == 0) ? 1 : prec;
            round_mpf_digits(digs, sig, exp, abs_base, upper);
            mp_exp_t c_exp = exp - 1;
            if (c_exp < -4 || c_exp >= static_cast<mp_exp_t>(sig)) {
                eff_sci = true;
                frac_prec = sig - 1;
            } else {
                eff_sci = false;
                frac_prec = (sig > static_cast<size_t>(c_exp + 1)) ? (sig - static_cast<size_t>(c_exp + 1)) : 0;
            }
            strip_trailing = !showpoint;
        } else if (is_sci) {
            round_mpf_digits(digs, 1 + prec, exp, abs_base, upper);
        } else if (exp <= static_cast<mp_exp_t>(digs.size())) {
            if (exp >= 0) {
                size_t keep_n = static_cast<size_t>(exp) + prec;
                round_mpf_digits(digs, keep_n, exp, abs_base, upper);
            } else {
                unsigned long long neg_e = 0ULL - static_cast<unsigned long long>(exp);
                if (neg_e > prec) {
                    digs.clear();
                } else {
                    round_mpf_digits(digs, prec - static_cast<size_t>(neg_e), exp, abs_base, upper);
                }
            }
        }

        if (eff_sci) {
            mp_exp_t c_exp = exp - 1;
            body.push_back(digs.empty() ? '0' : digs[0]);
            size_t avail = digs.size() > 1 ? digs.size() - 1 : 0;
            size_t emit = avail < frac_prec ? avail : frac_prec;
            if (strip_trailing) {
                while (emit > 0 && digs[1 + emit - 1] == '0') emit--;
                if (emit > 0) {
                    body.push_back('.');
                    body.append(digs, 1, emit);
                } else if (showpoint) {
                    body.push_back('.');
                }
            } else if (frac_prec > 0 || showpoint) {
                body.push_back('.');
                body.append(digs, 1, emit);
                body.append(frac_prec - emit, '0');
            }
            append_mpf_exp(body, exp_ch, c_exp);
        } else if (exp <= 0) {
            body.push_back('0');
            unsigned long long neg_e = 0ULL - static_cast<unsigned long long>(exp);
            size_t lead_z = (neg_e > frac_prec) ? frac_prec : static_cast<size_t>(neg_e);
            size_t rem_p = frac_prec - lead_z;
            size_t d_emit = digs.size() < rem_p ? digs.size() : rem_p;
            if (strip_trailing) {
                while (d_emit > 0 && digs[d_emit - 1] == '0') d_emit--;
                if (d_emit > 0) {
                    body.push_back('.');
                    body.append(lead_z, '0');
                    body.append(digs, 0, d_emit);
                }
            } else if (frac_prec > 0 || showpoint) {
                body.push_back('.');
                body.append(lead_z, '0');
                body.append(digs, 0, d_emit);
                body.append(rem_p - d_emit, '0');
            }
        } else {
            size_t int_d = static_cast<size_t>(exp);
            if (int_d >= digs.size()) {
                body.append(digs);
                body.append(int_d - digs.size(), '0');
                if (strip_trailing) {
                    if (showpoint) body.push_back('.');
                } else if (frac_prec > 0 || showpoint) {
                    body.push_back('.');
                    body.append(frac_prec, '0');
                }
            } else {
                body.append(digs, 0, int_d);
                size_t avail = digs.size() - int_d;
                size_t d_emit = avail < frac_prec ? avail : frac_prec;
                if (strip_trailing) {
                    while (d_emit > 0 && digs[int_d + d_emit - 1] == '0') d_emit--;
                    if (d_emit > 0) {
                        body.push_back('.');
                        body.append(digs, int_d, d_emit);
                    } else if (showpoint) {
                        body.push_back('.');
                    }
                } else if (frac_prec > 0 || showpoint) {
                    body.push_back('.');
                    body.append(digs, int_d, d_emit);
                    body.append(frac_prec - d_emit, '0');
                }
            }
        }
    }

    const char *pfx = "";
    size_t plen = 0;
    if (fl & std::ios::showbase) {
        if (is_hex) {
            pfx = upper ? "0X" : "0x";
            plen = 2;
        } else if (sgn != 0) {
            pfx = "0";
            plen = 1;
        }
    }
    write_padded(os, sign_buf, slen, pfx, plen, body.data(), body.size());
    return os;
}

inline std::ostream &format_mpf_stream(std::ostream &os, mpf_srcptr f) {
    std::ostream::sentry ok(os);
    if (!ok) return os;
    std::ios::fmtflags fl = os.flags();
    std::ios::fmtflags bf = fl & std::ios::basefield;
    std::streamsize sprec = os.precision();
    int prec = (sprec < 0) ? 6 : (sprec > INT_MAX ? INT_MAX : static_cast<int>(sprec));
    if (bf == std::ios::hex) return format_mpf_nondec(os, f, fl, 16, prec);
    if (bf == std::ios::oct) return format_mpf_nondec(os, f, fl, 8, prec);

    std::ios::fmtflags ff = fl & std::ios::floatfield;
    char fmt[16];
    int idx = 0;
    fmt[idx++] = '%';
    if (fl & std::ios::showpos) fmt[idx++] = '+';
    if (fl & std::ios::showpoint) fmt[idx++] = '#';
    fmt[idx++] = '.';
    fmt[idx++] = '*';
    fmt[idx++] = 'F';
    if (ff == (std::ios::fixed | std::ios::scientific)) {
        fmt[idx++] = (fl & std::ios::uppercase) ? 'A' : 'a';
    } else if (ff == std::ios::fixed) {
        fmt[idx++] = 'f';
    } else if (ff == std::ios::scientific) {
        fmt[idx++] = (fl & std::ios::uppercase) ? 'E' : 'e';
    } else {
        fmt[idx++] = (fl & std::ios::uppercase) ? 'G' : 'g';
    }
    fmt[idx] = '\0';

    char *raw = nullptr;
    if (gmp_asprintf(&raw, fmt, prec, f) < 0 || !raw) {
        os.setstate(std::ios::badbit);
        return os;
    }
    c_str_guard raw_g(raw);
    const char *body = raw_g.ptr;
    char sign_buf[2];
    size_t slen = 0;
    if (body[0] == '-' || body[0] == '+') {
        sign_buf[slen++] = body[0];
        body++;
    }
    write_padded(os, sign_buf, slen, "", 0, body, std::strlen(body));
    return os;
}

inline bool is_digit_in_base(int ch, int base) {
    if (ch == std::char_traits<char>::eof()) return false;
    unsigned char uc = static_cast<unsigned char>(ch);
    int val = -1;
    if (uc >= '0' && uc <= '9') val = uc - '0';
    else if (uc >= 'a' && uc <= 'z') val = 10 + (uc - 'a');
    else if (uc >= 'A' && uc <= 'Z') val = 10 + (uc - 'A');
    return val >= 0 && val < base;
}

inline bool read_unsigned_int_token(std::streambuf *sb, int base_in, std::string &out, int &eff_base) {
    typedef std::char_traits<char> traits;
    eff_base = base_in;
    int ch = sb->sgetc();
    size_t start_len = out.size();
    if (base_in == 0 || base_in == 16) {
        if (ch == '0') {
            sb->sbumpc();
            int next = sb->sgetc();
            if (next == 'x' || next == 'X') {
                sb->sbumpc();
                if (is_digit_in_base(sb->sgetc(), 16)) {
                    eff_base = 16;
                } else {
                    sb->sungetc();
                    out.push_back('0');
                    eff_base = base_in ? base_in : 8;
                    return true;
                }
            } else if (base_in == 0 && (next == 'b' || next == 'B')) {
                sb->sbumpc();
                if (is_digit_in_base(sb->sgetc(), 2)) {
                    eff_base = 2;
                } else {
                    sb->sungetc();
                    out.push_back('0');
                    eff_base = 8;
                    return true;
                }
            } else {
                out.push_back('0');
                eff_base = (base_in == 0) ? 8 : 16;
            }
        } else if (base_in == 0) {
            eff_base = 10;
        }
    }
    while (true) {
        int c = sb->sgetc();
        if (c == traits::eof() || !is_digit_in_base(c, eff_base)) break;
        out.push_back(static_cast<char>(sb->sbumpc()));
    }
    return out.size() > start_len;
}

inline bool read_mpz_token(std::istream &is, std::string &out, int &eff_base) {
    out.clear();
    std::streambuf *sb = is.rdbuf();
    int ch = sb->sgetc();
    if (ch == '+' || ch == '-') {
        if (ch == '-') out.push_back('-');
        sb->sbumpc();
    }
    int base = stream_base_in(is.flags());
    return read_unsigned_int_token(sb, base, out, eff_base);
}

inline std::istream &parse_mpz_stream(std::istream &is, mpz_ptr z) {
    std::istream::sentry ok(is);
    if (!ok) return is;
    std::string tok;
    int eff_base = 10;
    if (!read_mpz_token(is, tok, eff_base) || mpz_set_str(z, tok.c_str(), eff_base) != 0) {
        is.setstate(std::ios::failbit);
    }
    if (is.rdbuf()->sgetc() == std::char_traits<char>::eof()) {
        is.setstate(std::ios::eofbit);
    }
    return is;
}

inline std::istream &parse_mpq_stream(std::istream &is, mpq_ptr q) {
    std::istream::sentry ok(is);
    if (!ok) return is;
    std::streambuf *sb = is.rdbuf();
    std::string num_tok;
    int eff_base = 10;
    if (!read_mpz_token(is, num_tok, eff_base)) {
        is.setstate(std::ios::failbit);
        if (sb->sgetc() == std::char_traits<char>::eof()) is.setstate(std::ios::eofbit);
        return is;
    }
    if (sb->sgetc() == '/') {
        sb->sbumpc();
        std::string den_tok;
        int d_eff = 10;
        if (!read_unsigned_int_token(sb, stream_base_in(is.flags()), den_tok, d_eff) ||
            mpz_set_str(mpq_denref(q), den_tok.c_str(), d_eff) != 0 ||
            mpz_set_str(mpq_numref(q), num_tok.c_str(), eff_base) != 0) {
            is.setstate(std::ios::failbit);
        }
    } else if (mpz_set_str(mpq_numref(q), num_tok.c_str(), eff_base) == 0) {
        mpz_set_ui(mpq_denref(q), 1UL);
    } else {
        is.setstate(std::ios::failbit);
    }
    if (sb->sgetc() == std::char_traits<char>::eof()) {
        is.setstate(std::ios::eofbit);
    }
    return is;
}

inline std::istream &parse_mpf_stream(std::istream &is, mpf_ptr f) {
    std::istream::sentry ok(is);
    if (!ok) return is;
    std::streambuf *sb = is.rdbuf();
    typedef std::char_traits<char> traits;
    std::string tok;
    int ch = sb->sgetc();
    if (ch == '+' || ch == '-') {
        if (ch == '-') tok.push_back('-');
        sb->sbumpc();
    }
    int base = stream_base_in(is.flags());
    if (base == 0) base = 10;
    size_t digits = 0;
    bool saw_dot = false;
    while (true) {
        ch = sb->sgetc();
        if (ch == traits::eof()) break;
        if (is_digit_in_base(ch, base)) {
            tok.push_back(static_cast<char>(sb->sbumpc()));
            digits++;
        } else if (ch == '.' && !saw_dot) {
            saw_dot = true;
            tok.push_back(static_cast<char>(sb->sbumpc()));
        } else {
            break;
        }
    }
    if (digits == 0) {
        is.setstate(std::ios::failbit);
        if (sb->sgetc() == traits::eof()) is.setstate(std::ios::eofbit);
        return is;
    }
    ch = sb->sgetc();
    if (ch != traits::eof() && ((base <= 10 && (ch == 'e' || ch == 'E')) || ch == '@')) {
        char ech = static_cast<char>(sb->sbumpc());
        tok.push_back(ech);
        int sign_or_d = sb->sgetc();
        if (sign_or_d == '+' || sign_or_d == '-') {
            tok.push_back(static_cast<char>(sb->sbumpc()));
        }
        size_t edigs = 0;
        while (is_digit_in_base(sb->sgetc(), 10)) {
            tok.push_back(static_cast<char>(sb->sbumpc()));
            edigs++;
        }
        if (edigs == 0) {
            is.setstate(std::ios::failbit);
            if (sb->sgetc() == traits::eof()) is.setstate(std::ios::eofbit);
            return is;
        }
    }
    if (mpf_set_str(f, tok.c_str(), base) != 0) {
        is.setstate(std::ios::failbit);
    }
    if (sb->sgetc() == traits::eof()) {
        is.setstate(std::ios::eofbit);
    }
    return is;
}

} /* namespace __mp_cxx_detail */

/* ============================================================================
 * Specialization 1: mpz_class (__gmp_expr<mpz_t, mpz_t>)
 * ============================================================================ */
template <>
class __MP_MAY_ALIAS __gmp_expr<mpz_t, mpz_t> {
    mpz_t mp;

public:
    typedef mpz_t value_type;
    mp_bitcnt_t get_prec() const { return mpf_get_default_prec(); }
    mp_bitcnt_t raw_prec() const { return 0; }
    bool touches(const void *p, size_t sz) const {
        return __mp_cxx_detail::ptr_overlaps(mp, sizeof(mp), p, sz);
    }

    __gmp_expr() { mpz_init(mp); }
    __gmp_expr(const __gmp_expr &z) { mpz_init_set(mp, z.mp); }
    __gmp_expr(__gmp_expr &&z) __MP_NOEXCEPT { mpz_init(mp); mpz_swap(mp, z.mp); }

    template <class T, class U>
    __gmp_expr(const __gmp_expr<T, U> &expr,
               typename std::enable_if<std::is_same<T, mpz_t>::value && !std::is_same<U, mpz_t>::value, int>::type = 0) {
        mpz_init(mp);
        expr.eval_z(mp);
    }

    template <class T, class U>
    explicit __gmp_expr(const __gmp_expr<T, U> &expr,
                        typename std::enable_if<!std::is_same<T, mpz_t>::value, int>::type = 0) {
        mpz_init(mp);
        expr.eval_z(mp);
    }

    template <class S, typename = typename std::enable_if<__mp_cxx_detail::is_scalar<S>::value>::type>
    __gmp_expr(S val) {
        mpz_init(mp);
        __mp_cxx_detail::scalar_conv<typename std::decay<S>::type>::assign_mpz(mp, val);
    }

    explicit __gmp_expr(const char *s, int base = 0) {
        mpz_init(mp);
        if (!s || mpz_set_str(mp, s, base) != 0) {
            mpz_clear(mp);
            throw std::invalid_argument("mpz_class");
        }
    }

    explicit __gmp_expr(const std::string &s, int base = 0) {
        mpz_init(mp);
        if (mpz_set_str(mp, s.c_str(), base) != 0) {
            mpz_clear(mp);
            throw std::invalid_argument("mpz_class");
        }
    }

    explicit __gmp_expr(mpz_srcptr z) { mpz_init_set(mp, z); }

    ~__gmp_expr() { mpz_clear(mp); }

    __gmp_expr &operator=(const __gmp_expr &z) {
        mpz_set(mp, z.mp);
        return *this;
    }

    __gmp_expr &operator=(__gmp_expr &&z) __MP_NOEXCEPT {
        mpz_swap(mp, z.mp);
        return *this;
    }

    template <class T, class U>
    __gmp_expr &operator=(const __gmp_expr<T, U> &expr) {
        if (!std::is_same<T, mpz_t>::value && expr.touches(mp, sizeof(mp))) {
            __mp_cxx_detail::temp_mpz tmp;
            expr.eval_z(tmp.v);
            mpz_set(mp, tmp.v);
        } else {
            expr.eval_z(mp);
        }
        return *this;
    }

    template <class S, typename = typename std::enable_if<__mp_cxx_detail::is_scalar<S>::value>::type>
    __gmp_expr &operator=(S val) {
        __mp_cxx_detail::scalar_conv<typename std::decay<S>::type>::assign_mpz(mp, val);
        return *this;
    }

    __gmp_expr &operator=(const char *s) {
        if (!s || mpz_set_str(mp, s, 0) != 0) throw std::invalid_argument("mpz_class");
        return *this;
    }

    __gmp_expr &operator=(const std::string &s) {
        if (mpz_set_str(mp, s.c_str(), 0) != 0) throw std::invalid_argument("mpz_class");
        return *this;
    }

    int set_str(const char *s, int base) { return mpz_set_str(mp, s, base); }
    int set_str(const std::string &s, int base) { return mpz_set_str(mp, s.c_str(), base); }

    void swap(__gmp_expr &z) __MP_NOEXCEPT { mpz_swap(mp, z.mp); }

    mpz_ptr get_mpz_t() { return mp; }
    mpz_srcptr get_mpz_t() const { return mp; }

    double get_d() const { return mpz_get_d(mp); }
    signed long int get_si() const { return mpz_get_si(mp); }
    unsigned long int get_ui() const { return mpz_get_ui(mp); }

    std::string get_str(int base = 10) const {
        __mp_cxx_detail::c_str_guard g(mpz_get_str(nullptr, base, mp));
        return std::string(g.ptr);
    }

    bool fits_sint_p() const { return mpz_fits_sint_p(mp) != 0; }
    bool fits_uint_p() const { return mpz_fits_uint_p(mp) != 0; }
    bool fits_slong_p() const { return mpz_fits_slong_p(mp) != 0; }
    bool fits_ulong_p() const { return mpz_fits_ulong_p(mp) != 0; }
    bool fits_sshort_p() const { return mpz_fits_sshort_p(mp) != 0; }
    bool fits_ushort_p() const { return mpz_fits_ushort_p(mp) != 0; }

    void eval_z(mpz_ptr dst) const { mpz_set(dst, mp); }
    void eval_q(mpq_ptr dst) const { mpq_set_z(dst, mp); }
    void eval_f(mpf_ptr dst, mp_bitcnt_t) const { mpf_set_z(dst, mp); }

    __gmp_expr &operator++() { mpz_add_ui(mp, mp, 1UL); return *this; }
    __gmp_expr operator++(int) { __gmp_expr tmp(*this); mpz_add_ui(mp, mp, 1UL); return tmp; }
    __gmp_expr &operator--() { mpz_sub_ui(mp, mp, 1UL); return *this; }
    __gmp_expr operator--(int) { __gmp_expr tmp(*this); mpz_sub_ui(mp, mp, 1UL); return tmp; }

    /* FMA specialization hooks for += a*b and -= a*b */
    template <class L, class R>
    __gmp_expr &operator+=(const __gmp_expr<mpz_t, __mp_cxx_detail::binary_node<L, R, __mp_cxx_detail::op_mul>> &prod);
    template <class L, class R>
    __gmp_expr &operator-=(const __gmp_expr<mpz_t, __mp_cxx_detail::binary_node<L, R, __mp_cxx_detail::op_mul>> &prod);

    template <class T, class U> __gmp_expr &operator+=(const __gmp_expr<T, U> &e);
    template <class T, class U> __gmp_expr &operator-=(const __gmp_expr<T, U> &e);
    template <class T, class U> __gmp_expr &operator*=(const __gmp_expr<T, U> &e);
    template <class T, class U> __gmp_expr &operator/=(const __gmp_expr<T, U> &e);
    template <class U> __gmp_expr &operator%=(const __gmp_expr<mpz_t, U> &e);
    template <class U> __gmp_expr &operator&=(const __gmp_expr<mpz_t, U> &e);
    template <class U> __gmp_expr &operator|=(const __gmp_expr<mpz_t, U> &e);
    template <class U> __gmp_expr &operator^=(const __gmp_expr<mpz_t, U> &e);

    template <class S, typename = typename std::enable_if<__mp_cxx_detail::is_scalar<S>::value>::type>
    __gmp_expr &operator+=(S s);
    template <class S, typename = typename std::enable_if<__mp_cxx_detail::is_scalar<S>::value>::type>
    __gmp_expr &operator-=(S s);
    template <class S, typename = typename std::enable_if<__mp_cxx_detail::is_scalar<S>::value>::type>
    __gmp_expr &operator*=(S s);
    template <class S, typename = typename std::enable_if<__mp_cxx_detail::is_scalar<S>::value>::type>
    __gmp_expr &operator/=(S s);
    template <class S, typename = typename std::enable_if<__mp_cxx_detail::is_scalar<S>::value>::type>
    __gmp_expr &operator%=(S s);
    template <class S, typename = typename std::enable_if<__mp_cxx_detail::is_scalar<S>::value>::type>
    __gmp_expr &operator&=(S s);
    template <class S, typename = typename std::enable_if<__mp_cxx_detail::is_scalar<S>::value>::type>
    __gmp_expr &operator|=(S s);
    template <class S, typename = typename std::enable_if<__mp_cxx_detail::is_scalar<S>::value>::type>
    __gmp_expr &operator^=(S s);

    __gmp_expr &operator<<=(mp_bitcnt_t c) { mpz_mul_2exp(mp, mp, c); return *this; }
    __gmp_expr &operator>>=(mp_bitcnt_t c) { mpz_fdiv_q_2exp(mp, mp, c); return *this; }

    template <class E, typename = typename std::enable_if<__mp_cxx_detail::is_mpz_or_int<E>::value || __mp_cxx_detail::is_int_scalar<E>::value>::type>
    static inline __gmp_expr<mpz_t, __mp_cxx_detail::unary_node<typename __mp_cxx_detail::arg_wrap_t<E>::type, __mp_cxx_detail::op_fac>>
    factorial(const E &x);
    template <class E, typename = typename std::enable_if<__mp_cxx_detail::is_mpz_or_int<E>::value || __mp_cxx_detail::is_int_scalar<E>::value>::type>
    static inline __gmp_expr<mpz_t, __mp_cxx_detail::unary_node<typename __mp_cxx_detail::arg_wrap_t<E>::type, __mp_cxx_detail::op_primorial>>
    primorial(const E &x);
    template <class E, typename = typename std::enable_if<__mp_cxx_detail::is_mpz_or_int<E>::value || __mp_cxx_detail::is_int_scalar<E>::value>::type>
    static inline __gmp_expr<mpz_t, __mp_cxx_detail::unary_node<typename __mp_cxx_detail::arg_wrap_t<E>::type, __mp_cxx_detail::op_fib>>
    fibonacci(const E &x);
};

/* ============================================================================
 * Specialization 2: mpq_class (__gmp_expr<mpq_t, mpq_t>)
 * Note: two-argument constructors `mpq_class(num, den)` and string constructors leave
 * the rational uncanonicalized per the public GNU MP C++ spec; call `.canonicalize()`.
 * ============================================================================ */
template <>
class __gmp_expr<mpq_t, mpq_t> {
    mpq_t mp;

    static const mp_limb_t *ro_one_limb() __MP_NOEXCEPT {
        static const mp_limb_t one = 1;
        return &one;
    }

public:
    typedef mpq_t value_type;
    mp_bitcnt_t get_prec() const { return mpf_get_default_prec(); }
    mp_bitcnt_t raw_prec() const { return 0; }
    bool touches(const void *p, size_t sz) const {
        return __mp_cxx_detail::ptr_overlaps(mp, sizeof(mp), p, sz);
    }

    __gmp_expr() { mpq_init(mp); }
    __gmp_expr(const __gmp_expr &q) { mpq_init(mp); mpq_set(mp, q.mp); }
    __gmp_expr(__gmp_expr &&q) __MP_NOEXCEPT {
        /* Zero-allocation noexcept move leaves moved-from state as non-owning canonical 0/1. */
        mp[0]._mp_num._mp_alloc = 0;
        mp[0]._mp_num._mp_size = 0;
        mp[0]._mp_num._mp_d = nullptr;
        mp[0]._mp_den._mp_alloc = 0;
        mp[0]._mp_den._mp_size = 1;
        mp[0]._mp_den._mp_d = const_cast<mp_limb_t *>(ro_one_limb());
        mpq_swap(mp, q.mp);
    }

    template <class T, class U>
    __gmp_expr(const __gmp_expr<T, U> &expr,
               typename std::enable_if<__mp_cxx_detail::type_rank<T>::value <= 2 &&
                                       !(std::is_same<T, mpq_t>::value && std::is_same<U, mpq_t>::value), int>::type = 0) {
        mpq_init(mp);
        expr.eval_q(mp);
    }

    template <class T, class U>
    explicit __gmp_expr(const __gmp_expr<T, U> &expr,
                        typename std::enable_if<std::is_same<T, mpf_t>::value, int>::type = 0) {
        mpq_init(mp);
        expr.eval_q(mp);
    }

    template <class S, typename = typename std::enable_if<__mp_cxx_detail::is_scalar<S>::value>::type>
    __gmp_expr(S val) {
        mpq_init(mp);
        __mp_cxx_detail::scalar_conv<typename std::decay<S>::type>::assign_mpq(mp, val);
    }

    template <class N, class D,
              typename = typename std::enable_if<
                  (__mp_cxx_detail::is_mpz_or_int<N>::value || __mp_cxx_detail::is_int_scalar<N>::value) &&
                  (__mp_cxx_detail::is_mpz_or_int<D>::value || __mp_cxx_detail::is_int_scalar<D>::value)>::type>
    __gmp_expr(const N &num, const D &den);

    explicit __gmp_expr(const char *s, int base = 0) {
        mpq_init(mp);
        if (!s || mpq_set_str(mp, s, base) != 0) {
            mpq_clear(mp);
            throw std::invalid_argument("mpq_class");
        }
    }

    explicit __gmp_expr(const std::string &s, int base = 0) {
        mpq_init(mp);
        if (mpq_set_str(mp, s.c_str(), base) != 0) {
            mpq_clear(mp);
            throw std::invalid_argument("mpq_class");
        }
    }

    explicit __gmp_expr(mpq_srcptr q) { mpq_init(mp); mpq_set(mp, q); }

    ~__gmp_expr() { mpq_clear(mp); }

    __gmp_expr &operator=(const __gmp_expr &q) {
        mpq_set(mp, q.mp);
        return *this;
    }

    __gmp_expr &operator=(__gmp_expr &&q) __MP_NOEXCEPT {
        mpq_swap(mp, q.mp);
        return *this;
    }

    template <class T, class U>
    __gmp_expr &operator=(const __gmp_expr<T, U> &expr) {
        if (!std::is_same<T, mpq_t>::value && expr.touches(mp, sizeof(mp))) {
            __mp_cxx_detail::temp_mpq tmp;
            expr.eval_q(tmp.v);
            mpq_set(mp, tmp.v);
        } else {
            expr.eval_q(mp);
        }
        return *this;
    }

    template <class S, typename = typename std::enable_if<__mp_cxx_detail::is_scalar<S>::value>::type>
    __gmp_expr &operator=(S val) {
        __mp_cxx_detail::scalar_conv<typename std::decay<S>::type>::assign_mpq(mp, val);
        return *this;
    }

    __gmp_expr &operator=(const char *s) {
        if (!s || mpq_set_str(mp, s, 0) != 0) throw std::invalid_argument("mpq_class");
        return *this;
    }

    __gmp_expr &operator=(const std::string &s) {
        if (mpq_set_str(mp, s.c_str(), 0) != 0) throw std::invalid_argument("mpq_class");
        return *this;
    }

    void canonicalize() { mpq_canonicalize(mp); }
    int set_str(const char *s, int base) { return mpq_set_str(mp, s, base); }
    int set_str(const std::string &s, int base) { return mpq_set_str(mp, s.c_str(), base); }

    void swap(__gmp_expr &q) __MP_NOEXCEPT { mpq_swap(mp, q.mp); }

    mpq_ptr get_mpq_t() { return mp; }
    mpq_srcptr get_mpq_t() const { return mp; }

    mpz_ptr get_num_mpz_t() { return mpq_numref(mp); }
    mpz_srcptr get_num_mpz_t() const { return mpq_numref(mp); }
    mpz_ptr get_den_mpz_t() { return mpq_denref(mp); }
    mpz_srcptr get_den_mpz_t() const { return mpq_denref(mp); }

    mpz_class &get_num() {
#if defined(__cplusplus) && __cplusplus >= 201103L
        static_assert(sizeof(mpz_class) == sizeof(mp[0]._mp_num) &&
                      alignof(mpz_class) == alignof(__mpz_struct) &&
                      std::is_standard_layout<mpz_class>::value,
                      "mpz_class must match __mpz_struct layout");
#endif
        return *reinterpret_cast<mpz_class *>(mpq_numref(mp));
    }
    const mpz_class &get_num() const { return *reinterpret_cast<const mpz_class *>(mpq_numref(mp)); }
    mpz_class &get_den() {
#if defined(__cplusplus) && __cplusplus >= 201103L
        static_assert(sizeof(mpz_class) == sizeof(mp[0]._mp_den) &&
                      alignof(mpz_class) == alignof(__mpz_struct) &&
                      std::is_standard_layout<mpz_class>::value,
                      "mpz_class must match __mpz_struct layout");
#endif
        return *reinterpret_cast<mpz_class *>(mpq_denref(mp));
    }
    const mpz_class &get_den() const { return *reinterpret_cast<const mpz_class *>(mpq_denref(mp)); }

    double get_d() const { return mpq_get_d(mp); }

    std::string get_str(int base = 10) const {
        __mp_cxx_detail::c_str_guard g(mpq_get_str(nullptr, base, mp));
        return std::string(g.ptr);
    }

    void eval_z(mpz_ptr dst) const { mpz_set_q(dst, mp); }
    void eval_q(mpq_ptr dst) const { mpq_set(dst, mp); }
    void eval_f(mpf_ptr dst, mp_bitcnt_t) const { mpf_set_q(dst, mp); }

    __gmp_expr &operator++() {
        mpz_add(mpq_numref(mp), mpq_numref(mp), mpq_denref(mp));
        return *this;
    }
    __gmp_expr operator++(int) { __gmp_expr tmp(*this); ++(*this); return tmp; }
    __gmp_expr &operator--() {
        mpz_sub(mpq_numref(mp), mpq_numref(mp), mpq_denref(mp));
        return *this;
    }
    __gmp_expr operator--(int) { __gmp_expr tmp(*this); --(*this); return tmp; }

    template <class T, class U> __gmp_expr &operator+=(const __gmp_expr<T, U> &e);
    template <class T, class U> __gmp_expr &operator-=(const __gmp_expr<T, U> &e);
    template <class T, class U> __gmp_expr &operator*=(const __gmp_expr<T, U> &e);
    template <class T, class U> __gmp_expr &operator/=(const __gmp_expr<T, U> &e);

    template <class S, typename = typename std::enable_if<__mp_cxx_detail::is_scalar<S>::value>::type>
    __gmp_expr &operator+=(S s);
    template <class S, typename = typename std::enable_if<__mp_cxx_detail::is_scalar<S>::value>::type>
    __gmp_expr &operator-=(S s);
    template <class S, typename = typename std::enable_if<__mp_cxx_detail::is_scalar<S>::value>::type>
    __gmp_expr &operator*=(S s);
    template <class S, typename = typename std::enable_if<__mp_cxx_detail::is_scalar<S>::value>::type>
    __gmp_expr &operator/=(S s);

    __gmp_expr &operator<<=(mp_bitcnt_t c) { mpq_mul_2exp(mp, mp, c); return *this; }
    __gmp_expr &operator>>=(mp_bitcnt_t c) { mpq_div_2exp(mp, mp, c); return *this; }
};

/* ============================================================================
 * Specialization 3: mpf_class (__gmp_expr<mpf_t, mpf_t>)
 * Precision rules: copy ctor inherits `f.get_prec()`; expr ctor uses `expr.get_prec()` (or
 * explicit `(expr, prec)`); copy-assign preserves target precision; move-assign swaps precision.
 * ============================================================================ */
template <>
class __gmp_expr<mpf_t, mpf_t> {
    mpf_t mp;

    void ensure_init() {
        if (!mp[0]._mp_d) {
            mp_bitcnt_t p = (mp[0]._mp_prec > 1)
                ? static_cast<mp_bitcnt_t>(mp[0]._mp_prec - 1) * 64UL
                : mpf_get_default_prec();
            mpf_init2(mp, p);
        }
    }

public:
    typedef mpf_t value_type;
    mp_bitcnt_t get_prec() const { return mpf_get_prec(mp); }
    mp_bitcnt_t raw_prec() const { return mpf_get_prec(mp); }
    void set_prec(mp_bitcnt_t prec) { ensure_init(); mpf_set_prec(mp, prec); }
    void set_prec_raw(mp_bitcnt_t prec) { ensure_init(); mpf_set_prec_raw(mp, prec); }
    bool touches(const void *p, size_t sz) const {
        return __mp_cxx_detail::ptr_overlaps(mp, sizeof(mp), p, sz);
    }

    __gmp_expr() { mpf_init(mp); }
    __gmp_expr(const __gmp_expr &f) {
        mpf_init2(mp, f.get_prec());
        mpf_set(mp, f.mp);
    }
    __gmp_expr(const __gmp_expr &f, mp_bitcnt_t prec) {
        mpf_init2(mp, prec);
        mpf_set(mp, f.mp);
    }
    __gmp_expr(__gmp_expr &&f) __MP_NOEXCEPT {
        /* Zero-allocation noexcept move preserves saved _mp_prec in moved-from state. */
        mp[0] = f.mp[0];
        f.mp[0]._mp_size = 0;
        f.mp[0]._mp_exp = 0;
        f.mp[0]._mp_d = nullptr;
    }

    template <class T, class U>
    __gmp_expr(const __gmp_expr<T, U> &expr,
               typename std::enable_if<!(std::is_same<T, mpf_t>::value && std::is_same<U, mpf_t>::value), int>::type = 0) {
        mp_bitcnt_t p = expr.get_prec();
        mpf_init2(mp, p);
        expr.eval_f(mp, p);
    }

    template <class T, class U>
    __gmp_expr(const __gmp_expr<T, U> &expr, mp_bitcnt_t prec,
               typename std::enable_if<!(std::is_same<T, mpf_t>::value && std::is_same<U, mpf_t>::value), int>::type = 0) {
        mpf_init2(mp, prec);
        expr.eval_f(mp, std::max(prec, expr.get_prec()));
    }

    template <class S, typename = typename std::enable_if<__mp_cxx_detail::is_scalar<S>::value>::type>
    __gmp_expr(S val) {
        mpf_init(mp);
        __mp_cxx_detail::scalar_conv<typename std::decay<S>::type>::assign_mpf(mp, val);
    }

    template <class S, typename = typename std::enable_if<__mp_cxx_detail::is_scalar<S>::value>::type>
    __gmp_expr(S val, mp_bitcnt_t prec) {
        mpf_init2(mp, prec);
        __mp_cxx_detail::scalar_conv<typename std::decay<S>::type>::assign_mpf(mp, val);
    }

    explicit __gmp_expr(const char *s, mp_bitcnt_t prec = mpf_get_default_prec(), int base = 0) {
        mpf_init2(mp, prec);
        if (!s || mpf_set_str(mp, s, base) != 0) {
            mpf_clear(mp);
            throw std::invalid_argument("mpf_class");
        }
    }

    explicit __gmp_expr(const std::string &s, mp_bitcnt_t prec = mpf_get_default_prec(), int base = 0) {
        mpf_init2(mp, prec);
        if (mpf_set_str(mp, s.c_str(), base) != 0) {
            mpf_clear(mp);
            throw std::invalid_argument("mpf_class");
        }
    }

    explicit __gmp_expr(mpf_srcptr f) { mpf_init2(mp, mpf_get_prec(f)); mpf_set(mp, f); }
    explicit __gmp_expr(mpf_srcptr f, mp_bitcnt_t prec) { mpf_init2(mp, prec); mpf_set(mp, f); }

    ~__gmp_expr() { mpf_clear(mp); }

    __gmp_expr &operator=(const __gmp_expr &f) {
        ensure_init();
        mpf_set(mp, f.mp);
        return *this;
    }

    __gmp_expr &operator=(__gmp_expr &&f) __MP_NOEXCEPT {
        mpf_swap(mp, f.mp);
        return *this;
    }

    template <class T, class U>
    __gmp_expr &operator=(const __gmp_expr<T, U> &expr) {
        ensure_init();
        mp_bitcnt_t p = std::max(get_prec(), expr.raw_prec());
        if (!std::is_same<T, mpf_t>::value && expr.touches(mp, sizeof(mp))) {
            __mp_cxx_detail::temp_mpf tmp(p);
            expr.eval_f(tmp.v, p);
            mpf_set(mp, tmp.v);
        } else {
            expr.eval_f(mp, p);
        }
        return *this;
    }

    template <class S, typename = typename std::enable_if<__mp_cxx_detail::is_scalar<S>::value>::type>
    __gmp_expr &operator=(S val) {
        ensure_init();
        __mp_cxx_detail::scalar_conv<typename std::decay<S>::type>::assign_mpf(mp, val);
        return *this;
    }

    __gmp_expr &operator=(const char *s) {
        ensure_init();
        if (!s || mpf_set_str(mp, s, 0) != 0) throw std::invalid_argument("mpf_class");
        return *this;
    }

    __gmp_expr &operator=(const std::string &s) {
        ensure_init();
        if (mpf_set_str(mp, s.c_str(), 0) != 0) throw std::invalid_argument("mpf_class");
        return *this;
    }

    int set_str(const char *s, int base) { ensure_init(); return mpf_set_str(mp, s, base); }
    int set_str(const std::string &s, int base) { ensure_init(); return mpf_set_str(mp, s.c_str(), base); }

    void swap(__gmp_expr &f) __MP_NOEXCEPT { mpf_swap(mp, f.mp); }

    mpf_ptr get_mpf_t() { ensure_init(); return mp; }
    mpf_srcptr get_mpf_t() const { return mp; }

    double get_d() const { return mpf_get_d(mp); }
    signed long int get_si() const { return mpf_get_si(mp); }
    unsigned long int get_ui() const { return mpf_get_ui(mp); }

    std::string get_str(mp_exp_t &exp, int base = 10, size_t n_digits = 0) const {
        __mp_cxx_detail::c_str_guard g(mpf_get_str(nullptr, &exp, base, n_digits, mp));
        return std::string(g.ptr);
    }

    bool fits_sint_p() const { return mpf_fits_sint_p(mp) != 0; }
    bool fits_uint_p() const { return mpf_fits_uint_p(mp) != 0; }
    bool fits_slong_p() const { return mpf_fits_slong_p(mp) != 0; }
    bool fits_ulong_p() const { return mpf_fits_ulong_p(mp) != 0; }
    bool fits_sshort_p() const { return mpf_fits_sshort_p(mp) != 0; }
    bool fits_ushort_p() const { return mpf_fits_ushort_p(mp) != 0; }

    void eval_z(mpz_ptr dst) const { mpz_set_f(dst, mp); }
    void eval_q(mpq_ptr dst) const { mpq_set_f(dst, mp); }
    void eval_f(mpf_ptr dst, mp_bitcnt_t) const { mpf_set(dst, mp); }

    __gmp_expr &operator++() { ensure_init(); mpf_add_ui(mp, mp, 1UL); return *this; }
    __gmp_expr operator++(int) { __gmp_expr tmp(*this); ensure_init(); mpf_add_ui(mp, mp, 1UL); return tmp; }
    __gmp_expr &operator--() { ensure_init(); mpf_sub_ui(mp, mp, 1UL); return *this; }
    __gmp_expr operator--(int) { __gmp_expr tmp(*this); ensure_init(); mpf_sub_ui(mp, mp, 1UL); return tmp; }

    template <class T, class U> __gmp_expr &operator+=(const __gmp_expr<T, U> &e);
    template <class T, class U> __gmp_expr &operator-=(const __gmp_expr<T, U> &e);
    template <class T, class U> __gmp_expr &operator*=(const __gmp_expr<T, U> &e);
    template <class T, class U> __gmp_expr &operator/=(const __gmp_expr<T, U> &e);

    template <class S, typename = typename std::enable_if<__mp_cxx_detail::is_scalar<S>::value>::type>
    __gmp_expr &operator+=(S s);
    template <class S, typename = typename std::enable_if<__mp_cxx_detail::is_scalar<S>::value>::type>
    __gmp_expr &operator-=(S s);
    template <class S, typename = typename std::enable_if<__mp_cxx_detail::is_scalar<S>::value>::type>
    __gmp_expr &operator*=(S s);
    template <class S, typename = typename std::enable_if<__mp_cxx_detail::is_scalar<S>::value>::type>
    __gmp_expr &operator/=(S s);

    __gmp_expr &operator<<=(mp_bitcnt_t c) { ensure_init(); mpf_mul_2exp(mp, mp, c); return *this; }
    __gmp_expr &operator>>=(mp_bitcnt_t c) { ensure_init(); mpf_div_2exp(mp, mp, c); return *this; }
};

/* ============================================================================
 * Expression Node Descriptors & Primary __gmp_expr<T, U> Template
 * ============================================================================ */
namespace __mp_cxx_detail {

template <class E, class Op>
struct unary_node {
    typename expr_store<E>::type arg;
    explicit unary_node(const E &a) : arg(a) {}
    mp_bitcnt_t raw_prec() const { return arg.raw_prec(); }
    bool touches(const void *p, size_t sz) const { return arg.touches(p, sz); }
};

template <class L, class R, class Op>
struct binary_node {
    typename expr_store<L>::type lhs;
    typename expr_store<R>::type rhs;
    binary_node(const L &l, const R &r) : lhs(l), rhs(r) {}
    mp_bitcnt_t raw_prec() const {
        mp_bitcnt_t lp = lhs.raw_prec();
        mp_bitcnt_t rp = rhs.raw_prec();
        return lp > rp ? lp : rp;
    }
    bool touches(const void *p, size_t sz) const {
        return lhs.touches(p, sz) || rhs.touches(p, sz);
    }
};

/* Helpers to obtain mpz/mpq/mpf pointers without unnecessary alloc when already leaf */
template <class T> struct is_leaf : std::false_type {};
template <> struct is_leaf<mpz_class> : std::true_type {};
template <> struct is_leaf<mpq_class> : std::true_type {};
template <> struct is_leaf<mpf_class> : std::true_type {};

/* Materialize any operand as mpz_t */
template <class E>
struct as_mpz_arg {
    temp_mpz tmp;
    explicit as_mpz_arg(const E &e) { e.eval_z(tmp.v); }
    mpz_srcptr ptr() const { return tmp.v; }
};
template <>
struct as_mpz_arg<mpz_class> {
    mpz_srcptr p;
    explicit as_mpz_arg(const mpz_class &z) : p(z.get_mpz_t()) {}
    mpz_srcptr ptr() const { return p; }
};

/* Materialize any operand as mpq_t */
template <class E>
struct as_mpq_arg {
    temp_mpq tmp;
    explicit as_mpq_arg(const E &e) { e.eval_q(tmp.v); }
    mpq_srcptr ptr() const { return tmp.v; }
};
template <>
struct as_mpq_arg<mpq_class> {
    mpq_srcptr p;
    explicit as_mpq_arg(const mpq_class &q) : p(q.get_mpq_t()) {}
    mpq_srcptr ptr() const { return p; }
};

/* Materialize any operand as mpf_t */
template <class E>
struct as_mpf_arg {
    temp_mpf tmp;
    as_mpf_arg(const E &e, mp_bitcnt_t prec) : tmp(prec) { e.eval_f(tmp.v, prec); }
    mpf_srcptr ptr() const { return tmp.v; }
};
template <>
struct as_mpf_arg<mpf_class> {
    mpf_srcptr p;
    as_mpf_arg(const mpf_class &f, mp_bitcnt_t) : p(f.get_mpf_t()) {}
    mpf_srcptr ptr() const { return p; }
};

/* Apply unary op on same GMP tag */
template <class Op> inline void apply_unary_z(mpz_ptr dst, mpz_srcptr src);
template <> inline void apply_unary_z<op_neg>(mpz_ptr dst, mpz_srcptr src) { mpz_neg(dst, src); }
template <> inline void apply_unary_z<op_com>(mpz_ptr dst, mpz_srcptr src) { mpz_com(dst, src); }
template <> inline void apply_unary_z<op_abs>(mpz_ptr dst, mpz_srcptr src) { mpz_abs(dst, src); }
template <> inline void apply_unary_z<op_sqrt>(mpz_ptr dst, mpz_srcptr src) { mpz_sqrt(dst, src); }
template <> inline void apply_unary_z<op_fac>(mpz_ptr dst, mpz_srcptr src) { mpz_fac_ui(dst, mpz_get_ui(src)); }
template <> inline void apply_unary_z<op_primorial>(mpz_ptr dst, mpz_srcptr src) { mpz_primorial_ui(dst, mpz_get_ui(src)); }
template <> inline void apply_unary_z<op_fib>(mpz_ptr dst, mpz_srcptr src) { mpz_fib_ui(dst, mpz_get_ui(src)); }

template <class Op> inline void apply_unary_q(mpq_ptr dst, mpq_srcptr src);
template <> inline void apply_unary_q<op_neg>(mpq_ptr dst, mpq_srcptr src) { mpq_neg(dst, src); }
template <> inline void apply_unary_q<op_abs>(mpq_ptr dst, mpq_srcptr src) { mpq_abs(dst, src); }

template <class Op> inline void apply_unary_f(mpf_ptr dst, mpf_srcptr src);
template <> inline void apply_unary_f<op_neg>(mpf_ptr dst, mpf_srcptr src) { mpf_neg(dst, src); }
template <> inline void apply_unary_f<op_abs>(mpf_ptr dst, mpf_srcptr src) { mpf_abs(dst, src); }
template <> inline void apply_unary_f<op_sqrt>(mpf_ptr dst, mpf_srcptr src) { mpf_sqrt(dst, src); }
template <> inline void apply_unary_f<op_trunc>(mpf_ptr dst, mpf_srcptr src) { mpf_trunc(dst, src); }
template <> inline void apply_unary_f<op_floor>(mpf_ptr dst, mpf_srcptr src) { mpf_floor(dst, src); }
template <> inline void apply_unary_f<op_ceil>(mpf_ptr dst, mpf_srcptr src) { mpf_ceil(dst, src); }

/* Apply binary op on same GMP tag */
template <class Op> inline void apply_binary_z(mpz_ptr dst, mpz_srcptr a, mpz_srcptr b);
template <> inline void apply_binary_z<op_plus>(mpz_ptr d, mpz_srcptr a, mpz_srcptr b) { mpz_add(d, a, b); }
template <> inline void apply_binary_z<op_minus>(mpz_ptr d, mpz_srcptr a, mpz_srcptr b) { mpz_sub(d, a, b); }
template <> inline void apply_binary_z<op_mul>(mpz_ptr d, mpz_srcptr a, mpz_srcptr b) { mpz_mul(d, a, b); }
template <> inline void apply_binary_z<op_div>(mpz_ptr d, mpz_srcptr a, mpz_srcptr b) { mpz_tdiv_q(d, a, b); }
template <> inline void apply_binary_z<op_mod>(mpz_ptr d, mpz_srcptr a, mpz_srcptr b) { mpz_tdiv_r(d, a, b); }
template <> inline void apply_binary_z<op_and>(mpz_ptr d, mpz_srcptr a, mpz_srcptr b) { mpz_and(d, a, b); }
template <> inline void apply_binary_z<op_ior>(mpz_ptr d, mpz_srcptr a, mpz_srcptr b) { mpz_ior(d, a, b); }
template <> inline void apply_binary_z<op_xor>(mpz_ptr d, mpz_srcptr a, mpz_srcptr b) { mpz_xor(d, a, b); }
template <> inline void apply_binary_z<op_gcd>(mpz_ptr d, mpz_srcptr a, mpz_srcptr b) { mpz_gcd(d, a, b); }
template <> inline void apply_binary_z<op_lcm>(mpz_ptr d, mpz_srcptr a, mpz_srcptr b) { mpz_lcm(d, a, b); }
template <> inline void apply_binary_z<op_lshift>(mpz_ptr d, mpz_srcptr a, mpz_srcptr b) { mpz_mul_2exp(d, a, mpz_get_ui(b)); }
template <> inline void apply_binary_z<op_rshift>(mpz_ptr d, mpz_srcptr a, mpz_srcptr b) { mpz_fdiv_q_2exp(d, a, mpz_get_ui(b)); }

template <class Op> inline void apply_binary_q(mpq_ptr dst, mpq_srcptr a, mpq_srcptr b);
template <> inline void apply_binary_q<op_plus>(mpq_ptr d, mpq_srcptr a, mpq_srcptr b) { mpq_add(d, a, b); }
template <> inline void apply_binary_q<op_minus>(mpq_ptr d, mpq_srcptr a, mpq_srcptr b) { mpq_sub(d, a, b); }
template <> inline void apply_binary_q<op_mul>(mpq_ptr d, mpq_srcptr a, mpq_srcptr b) { mpq_mul(d, a, b); }
template <> inline void apply_binary_q<op_div>(mpq_ptr d, mpq_srcptr a, mpq_srcptr b) { mpq_div(d, a, b); }

template <class Op> inline void apply_binary_f(mpf_ptr dst, mpf_srcptr a, mpf_srcptr b);
template <> inline void apply_binary_f<op_plus>(mpf_ptr d, mpf_srcptr a, mpf_srcptr b) { mpf_add(d, a, b); }
template <> inline void apply_binary_f<op_minus>(mpf_ptr d, mpf_srcptr a, mpf_srcptr b) { mpf_sub(d, a, b); }
template <> inline void apply_binary_f<op_mul>(mpf_ptr d, mpf_srcptr a, mpf_srcptr b) { mpf_mul(d, a, b); }
template <> inline void apply_binary_f<op_div>(mpf_ptr d, mpf_srcptr a, mpf_srcptr b) { mpf_div(d, a, b); }
template <> inline void apply_binary_f<op_hypot>(mpf_ptr d, mpf_srcptr a, mpf_srcptr b) {
    /* Scale via exact limb-exponent shift (-hi_e) so squares stay around 1 without division rounding. */
    if (mpf_sgn(a) == 0) { mpf_abs(d, b); return; }
    if (mpf_sgn(b) == 0) { mpf_abs(d, a); return; }

    mp_bitcnt_t p = mpf_get_prec(d);
    mp_bitcnt_t pa = std::max(p, mpf_get_prec(a));
    mp_bitcnt_t pb = std::max(p, mpf_get_prec(b));
    temp_mpf ma(pa), mb(pb);
    mpf_abs(ma.v, a);
    mpf_abs(mb.v, b);

    mpf_srcptr hi = (mpf_cmp(ma.v, mb.v) >= 0) ? ma.v : mb.v;
    mp_exp_t hi_e = hi[0]._mp_exp;
    mp_exp_t lo_e = ((hi == ma.v) ? mb.v : ma.v)[0]._mp_exp;
    unsigned long diff_e = static_cast<unsigned long>(hi_e) - static_cast<unsigned long>(lo_e);
    if (diff_e > (p / 64UL) + 4UL) {
        mpf_set(d, hi);
        return;
    }

    /* Shift both exponents down by hi_e (exact power of 2^64) before squaring. */
    ma.v[0]._mp_exp -= hi_e;
    mb.v[0]._mp_exp -= hi_e;

    mp_bitcnt_t work_p = std::max(p, std::max(pa, pb)) + 64U;
    temp_mpf t1(work_p), t2(work_p);
    mpf_mul(t1.v, ma.v, ma.v);
    mpf_mul(t2.v, mb.v, mb.v);
    mpf_add(t1.v, t1.v, t2.v);
    mpf_sqrt(d, t1.v);
    if (mpf_sgn(d) != 0) {
        d[0]._mp_exp = static_cast<mp_exp_t>(static_cast<unsigned long>(d[0]._mp_exp) + static_cast<unsigned long>(hi_e));
    }
}

/* Alias-safe direct-into-destination evaluators: write `lhs` directly into `dst` only when
 * `rhs` does not alias `dst` (`!n.rhs.touches(dst, sizeof(*dst))`) and `lhs` is directly evaluable.
 */
template <class X> struct direct_z_lhs : std::false_type {};
template <class U> struct direct_z_lhs<__gmp_expr<mpz_t, U>> : std::true_type {};
template <class S> struct direct_z_lhs<scalar_wrap<S>> : std::true_type {};

template <class X> struct direct_q_lhs : std::false_type {};
template <class U> struct direct_q_lhs<__gmp_expr<mpq_t, U>> : std::true_type {};
template <class S> struct direct_q_lhs<scalar_wrap<S>> : std::true_type {};

template <class Node, bool Direct>
struct eval_lhs_z_helper {
    static bool try_direct(mpz_ptr, const Node &) { return false; }
};
template <class Node>
struct eval_lhs_z_helper<Node, true> {
    static bool try_direct(mpz_ptr dst, const Node &lhs) {
        lhs.eval_z(dst);
        return true;
    }
};

template <class Node, bool Direct>
struct eval_lhs_q_helper {
    static bool try_direct(mpq_ptr, const Node &) { return false; }
};
template <class Node>
struct eval_lhs_q_helper<Node, true> {
    static bool try_direct(mpq_ptr dst, const Node &lhs) {
        lhs.eval_q(dst);
        return true;
    }
};

template <class T, class E, class Op>
struct node_eval_unary;

template <class E, class Op>
struct node_eval_unary<mpz_t, E, Op> {
    static void run(mpz_ptr dst, const unary_node<E, Op> &n) {
        if (!n.arg.touches(dst, sizeof(*dst)) && !is_leaf<E>::value && direct_z_lhs<E>::value) {
            n.arg.eval_z(dst);
            apply_unary_z<Op>(dst, dst);
        } else {
            as_mpz_arg<E> a(n.arg);
            apply_unary_z<Op>(dst, a.ptr());
        }
    }
};

template <class E, class Op>
struct node_eval_unary<mpq_t, E, Op> {
    static void run(mpq_ptr dst, const unary_node<E, Op> &n) {
        as_mpq_arg<E> a(n.arg);
        apply_unary_q<Op>(dst, a.ptr());
    }
};

template <class E, class Op>
struct node_eval_unary<mpf_t, E, Op> {
    static void run(mpf_ptr dst, const unary_node<E, Op> &n, mp_bitcnt_t prec) {
        if (!n.arg.touches(dst, sizeof(*dst)) && is_leaf<E>::value) {
            as_mpf_arg<E> a(n.arg, prec);
            apply_unary_f<Op>(dst, a.ptr());
        } else {
            temp_mpf t(prec);
            n.arg.eval_f(t.v, prec);
            apply_unary_f<Op>(dst, t.v);
        }
    }
};

template <class T, class L, class R, class Op>
struct node_eval_binary;

template <class L, class R, class Op>
struct node_eval_binary<mpz_t, L, R, Op> {
    static void run(mpz_ptr dst, const binary_node<L, R, Op> &n) {
        if (!is_leaf<L>::value && !n.rhs.touches(dst, sizeof(*dst)) && direct_z_lhs<L>::value) {
            eval_lhs_z_helper<L, direct_z_lhs<L>::value>::try_direct(dst, n.lhs);
            as_mpz_arg<R> rb(n.rhs);
            apply_binary_z<Op>(dst, dst, rb.ptr());
        } else {
            as_mpz_arg<L> la(n.lhs);
            as_mpz_arg<R> rb(n.rhs);
            apply_binary_z<Op>(dst, la.ptr(), rb.ptr());
        }
    }
};

/* Shift specialization using raw shift count without temp_mpz */
template <class L, class S>
struct node_eval_binary<mpz_t, L, scalar_wrap<S>, op_lshift> {
    static void run(mpz_ptr dst, const binary_node<L, scalar_wrap<S>, op_lshift> &n) {
        as_mpz_arg<L> la(n.lhs);
        mpz_mul_2exp(dst, la.ptr(), static_cast<mp_bitcnt_t>(n.rhs.val));
    }
};
template <class L, class S>
struct node_eval_binary<mpz_t, L, scalar_wrap<S>, op_rshift> {
    static void run(mpz_ptr dst, const binary_node<L, scalar_wrap<S>, op_rshift> &n) {
        as_mpz_arg<L> la(n.lhs);
        mpz_fdiv_q_2exp(dst, la.ptr(), static_cast<mp_bitcnt_t>(n.rhs.val));
    }
};

template <class L, class R, class Op>
struct node_eval_binary<mpq_t, L, R, Op> {
    static void run(mpq_ptr dst, const binary_node<L, R, Op> &n) {
        if (!is_leaf<L>::value && !n.rhs.touches(dst, sizeof(*dst)) && direct_q_lhs<L>::value) {
            eval_lhs_q_helper<L, direct_q_lhs<L>::value>::try_direct(dst, n.lhs);
            as_mpq_arg<R> rb(n.rhs);
            apply_binary_q<Op>(dst, dst, rb.ptr());
        } else {
            as_mpq_arg<L> la(n.lhs);
            as_mpq_arg<R> rb(n.rhs);
            apply_binary_q<Op>(dst, la.ptr(), rb.ptr());
        }
    }
};
template <class L, class S>
struct node_eval_binary<mpq_t, L, scalar_wrap<S>, op_lshift> {
    static void run(mpq_ptr dst, const binary_node<L, scalar_wrap<S>, op_lshift> &n) {
        as_mpq_arg<L> la(n.lhs);
        mpq_mul_2exp(dst, la.ptr(), static_cast<mp_bitcnt_t>(n.rhs.val));
    }
};
template <class L, class S>
struct node_eval_binary<mpq_t, L, scalar_wrap<S>, op_rshift> {
    static void run(mpq_ptr dst, const binary_node<L, scalar_wrap<S>, op_rshift> &n) {
        as_mpq_arg<L> la(n.lhs);
        mpq_div_2exp(dst, la.ptr(), static_cast<mp_bitcnt_t>(n.rhs.val));
    }
};

template <class L, class R, class Op>
struct node_eval_binary<mpf_t, L, R, Op> {
    static void run(mpf_ptr dst, const binary_node<L, R, Op> &n, mp_bitcnt_t prec) {
        mp_bitcnt_t eff = std::max(prec, std::max(mpf_get_prec(dst), n.raw_prec()));
        as_mpf_arg<L> la(n.lhs, eff);
        as_mpf_arg<R> rb(n.rhs, eff);
        apply_binary_f<Op>(dst, la.ptr(), rb.ptr());
    }
};
template <class L, class S>
struct node_eval_binary<mpf_t, L, scalar_wrap<S>, op_lshift> {
    static void run(mpf_ptr dst, const binary_node<L, scalar_wrap<S>, op_lshift> &n, mp_bitcnt_t prec) {
        as_mpf_arg<L> la(n.lhs, prec);
        mpf_mul_2exp(dst, la.ptr(), static_cast<mp_bitcnt_t>(n.rhs.val));
    }
};
template <class L, class S>
struct node_eval_binary<mpf_t, L, scalar_wrap<S>, op_rshift> {
    static void run(mpf_ptr dst, const binary_node<L, scalar_wrap<S>, op_rshift> &n, mp_bitcnt_t prec) {
        as_mpf_arg<L> la(n.lhs, prec);
        mpf_div_2exp(dst, la.ptr(), static_cast<mp_bitcnt_t>(n.rhs.val));
    }
};

template <class Node> struct node_eval_z;
template <class E, class Op> struct node_eval_z<unary_node<E, Op>> {
    static void run(mpz_ptr dst, const unary_node<E, Op> &n) { node_eval_unary<mpz_t, E, Op>::run(dst, n); }
};
template <class L, class R, class Op> struct node_eval_z<binary_node<L, R, Op>> {
    static void run(mpz_ptr dst, const binary_node<L, R, Op> &n) { node_eval_binary<mpz_t, L, R, Op>::run(dst, n); }
};

template <class Node> struct node_eval_q;
template <class E, class Op> struct node_eval_q<unary_node<E, Op>> {
    static void run(mpq_ptr dst, const unary_node<E, Op> &n) { node_eval_unary<mpq_t, E, Op>::run(dst, n); }
};
template <class L, class R, class Op> struct node_eval_q<binary_node<L, R, Op>> {
    static void run(mpq_ptr dst, const binary_node<L, R, Op> &n) { node_eval_binary<mpq_t, L, R, Op>::run(dst, n); }
};

template <class Node> struct node_eval_f;
template <class E, class Op> struct node_eval_f<unary_node<E, Op>> {
    static void run(mpf_ptr dst, const unary_node<E, Op> &n, mp_bitcnt_t prec) { node_eval_unary<mpf_t, E, Op>::run(dst, n, prec); }
};
template <class L, class R, class Op> struct node_eval_f<binary_node<L, R, Op>> {
    static void run(mpf_ptr dst, const binary_node<L, R, Op> &n, mp_bitcnt_t prec) { node_eval_binary<mpf_t, L, R, Op>::run(dst, n, prec); }
};

/* Cross-tag eval adapters: C++03/C++11 tag dispatch avoids instantiating invalid cross-type branches. */
template <class Tag, class U>
struct eval_dispatch;

template <class U>
struct eval_dispatch<mpz_t, U> {
    static void to_z(mpz_ptr dst, const U &u) { node_eval_z<U>::run(dst, u); }
    static void to_q(mpq_ptr dst, const U &u) { temp_mpz t; node_eval_z<U>::run(t.v, u); mpq_set_z(dst, t.v); }
    static void to_f(mpf_ptr dst, const U &u, mp_bitcnt_t) { temp_mpz t; node_eval_z<U>::run(t.v, u); mpf_set_z(dst, t.v); }
    static double to_d(const U &u, mp_bitcnt_t) { temp_mpz t; node_eval_z<U>::run(t.v, u); return mpz_get_d(t.v); }
    static long to_si(const U &u, mp_bitcnt_t) { temp_mpz t; node_eval_z<U>::run(t.v, u); return mpz_get_si(t.v); }
    static unsigned long to_ui(const U &u, mp_bitcnt_t) { temp_mpz t; node_eval_z<U>::run(t.v, u); return mpz_get_ui(t.v); }
};

template <class U>
struct eval_dispatch<mpq_t, U> {
    static void to_z(mpz_ptr dst, const U &u) { temp_mpq t; node_eval_q<U>::run(t.v, u); mpz_set_q(dst, t.v); }
    static void to_q(mpq_ptr dst, const U &u) { node_eval_q<U>::run(dst, u); }
    static void to_f(mpf_ptr dst, const U &u, mp_bitcnt_t) { temp_mpq t; node_eval_q<U>::run(t.v, u); mpf_set_q(dst, t.v); }
    static double to_d(const U &u, mp_bitcnt_t) { temp_mpq t; node_eval_q<U>::run(t.v, u); return mpq_get_d(t.v); }
    static long to_si(const U &u, mp_bitcnt_t) { temp_mpz tz; to_z(tz.v, u); return mpz_get_si(tz.v); }
    static unsigned long to_ui(const U &u, mp_bitcnt_t) { temp_mpz tz; to_z(tz.v, u); return mpz_get_ui(tz.v); }
};

template <class U>
struct eval_dispatch<mpf_t, U> {
    static void to_z(mpz_ptr dst, const U &u) {
        mp_bitcnt_t p = u.raw_prec() ? u.raw_prec() : mpf_get_default_prec();
        temp_mpf t(p);
        node_eval_f<U>::run(t.v, u, p);
        mpz_set_f(dst, t.v);
    }
    static void to_q(mpq_ptr dst, const U &u) {
        mp_bitcnt_t p = u.raw_prec() ? u.raw_prec() : mpf_get_default_prec();
        temp_mpf t(p);
        node_eval_f<U>::run(t.v, u, p);
        mpq_set_f(dst, t.v);
    }
    static void to_f(mpf_ptr dst, const U &u, mp_bitcnt_t prec) { node_eval_f<U>::run(dst, u, prec); }
    static double to_d(const U &u, mp_bitcnt_t prec) { temp_mpf t(prec); node_eval_f<U>::run(t.v, u, prec); return mpf_get_d(t.v); }
    static long to_si(const U &u, mp_bitcnt_t prec) { temp_mpf t(prec); node_eval_f<U>::run(t.v, u, prec); return mpf_get_si(t.v); }
    static unsigned long to_ui(const U &u, mp_bitcnt_t prec) { temp_mpf t(prec); node_eval_f<U>::run(t.v, u, prec); return mpf_get_ui(t.v); }
};

} /* namespace __mp_cxx_detail */

/* Primary template: expression object __gmp_expr<T, U> */
template <class T, class U>
class __gmp_expr {
    U expr;

public:
    typedef T value_type;
    explicit __gmp_expr(const U &u) : expr(u) {}

    const U &get_expr() const { return expr; }

    mp_bitcnt_t raw_prec() const { return expr.raw_prec(); }
    mp_bitcnt_t get_prec() const {
        mp_bitcnt_t p = expr.raw_prec();
        return p ? p : mpf_get_default_prec();
    }
    bool touches(const void *p, size_t sz) const { return expr.touches(p, sz); }

    void eval_z(mpz_ptr dst) const { __mp_cxx_detail::eval_dispatch<T, U>::to_z(dst, expr); }
    void eval_q(mpq_ptr dst) const { __mp_cxx_detail::eval_dispatch<T, U>::to_q(dst, expr); }
    void eval_f(mpf_ptr dst, mp_bitcnt_t prec) const { __mp_cxx_detail::eval_dispatch<T, U>::to_f(dst, expr, prec); }

    double get_d() const { return __mp_cxx_detail::eval_dispatch<T, U>::to_d(expr, get_prec()); }
    signed long int get_si() const { return __mp_cxx_detail::eval_dispatch<T, U>::to_si(expr, get_prec()); }
    unsigned long int get_ui() const { return __mp_cxx_detail::eval_dispatch<T, U>::to_ui(expr, get_prec()); }

    template <class X = T, typename std::enable_if<std::is_same<X, mpz_t>::value, int>::type = 0>
    std::string get_str(int base = 10) const {
        __mp_cxx_detail::temp_mpz t;
        eval_z(t.v);
        __mp_cxx_detail::c_str_guard g(mpz_get_str(nullptr, base, t.v));
        return std::string(g.ptr);
    }

    template <class X = T, typename std::enable_if<std::is_same<X, mpq_t>::value, int>::type = 0>
    std::string get_str(int base = 10) const {
        __mp_cxx_detail::temp_mpq t;
        eval_q(t.v);
        __mp_cxx_detail::c_str_guard g(mpq_get_str(nullptr, base, t.v));
        return std::string(g.ptr);
    }

    template <class X = T, typename std::enable_if<std::is_same<X, mpf_t>::value, int>::type = 0>
    std::string get_str(mp_exp_t &exp, int base = 10, size_t n_digits = 0) const {
        __mp_cxx_detail::temp_mpf t(get_prec());
        eval_f(t.v, get_prec());
        __mp_cxx_detail::c_str_guard g(mpf_get_str(nullptr, &exp, base, n_digits, t.v));
        return std::string(g.ptr);
    }
};

/* ============================================================================
 * Out-of-line Member Definitions (mpq_class(N,D), Compound Assigns, Static Fns)
 * ============================================================================ */
template <class N, class D, class>
inline mpq_class::__gmp_expr(const N &num, const D &den) {
    mpq_init(mp);
    __mp_cxx_detail::as_mpz_arg<typename __mp_cxx_detail::arg_wrap_t<N>::type> an(
        __mp_cxx_detail::arg_wrap_t<N>::make(num));
    __mp_cxx_detail::as_mpz_arg<typename __mp_cxx_detail::arg_wrap_t<D>::type> ad(
        __mp_cxx_detail::arg_wrap_t<D>::make(den));
    mpz_set(mpq_numref(mp), an.ptr());
    mpz_set(mpq_denref(mp), ad.ptr());
}

/* Fused multiply-accumulate / subtract specializations: lowers `z += a * b` to `mpz_addmul`
 * and `z -= a * b` to `mpz_submul` (safe against operand aliasing in `mpz_addmul`/`submul`).
 */
template <class L, class R>
inline mpz_class &mpz_class::operator+=(
    const __gmp_expr<mpz_t, __mp_cxx_detail::binary_node<L, R, __mp_cxx_detail::op_mul>> &prod) {
    __mp_cxx_detail::as_mpz_arg<L> la(prod.get_expr().lhs);
    __mp_cxx_detail::as_mpz_arg<R> rb(prod.get_expr().rhs);
    mpz_addmul(mp, la.ptr(), rb.ptr());
    return *this;
}

template <class L, class R>
inline mpz_class &mpz_class::operator-=(
    const __gmp_expr<mpz_t, __mp_cxx_detail::binary_node<L, R, __mp_cxx_detail::op_mul>> &prod) {
    __mp_cxx_detail::as_mpz_arg<L> la(prod.get_expr().lhs);
    __mp_cxx_detail::as_mpz_arg<R> rb(prod.get_expr().rhs);
    mpz_submul(mp, la.ptr(), rb.ptr());
    return *this;
}

#define __MP_Z_COMPOUND_EXPR(OPSYM, FN) \
    template <class T, class U> \
    inline mpz_class &mpz_class::operator OPSYM(const __gmp_expr<T, U> &e) { \
        __mp_cxx_detail::as_mpz_arg<__gmp_expr<T, U>> a(e); \
        FN(mp, mp, a.ptr()); \
        return *this; \
    }

__MP_Z_COMPOUND_EXPR(+=, mpz_add)
__MP_Z_COMPOUND_EXPR(-=, mpz_sub)
__MP_Z_COMPOUND_EXPR(*=, mpz_mul)
__MP_Z_COMPOUND_EXPR(/=, mpz_tdiv_q)
#undef __MP_Z_COMPOUND_EXPR

#define __MP_Z_BIT_COMPOUND_EXPR(OPSYM, FN) \
    template <class U> \
    inline mpz_class &mpz_class::operator OPSYM(const __gmp_expr<mpz_t, U> &e) { \
        __mp_cxx_detail::as_mpz_arg<__gmp_expr<mpz_t, U>> a(e); \
        FN(mp, mp, a.ptr()); \
        return *this; \
    }

__MP_Z_BIT_COMPOUND_EXPR(%=, mpz_tdiv_r)
__MP_Z_BIT_COMPOUND_EXPR(&=, mpz_and)
__MP_Z_BIT_COMPOUND_EXPR(|=, mpz_ior)
__MP_Z_BIT_COMPOUND_EXPR(^=, mpz_xor)
#undef __MP_Z_BIT_COMPOUND_EXPR

#define __MP_Z_COMPOUND_SCALAR(OPSYM, OPNAME) \
    template <class S, class> \
    inline mpz_class &mpz_class::operator OPSYM(S s) { \
        __mp_cxx_detail::scalar_wrap<typename std::decay<S>::type> w(s); \
        __mp_cxx_detail::as_mpz_arg<__mp_cxx_detail::scalar_wrap<typename std::decay<S>::type>> a(w); \
        OPNAME(mp, mp, a.ptr()); \
        return *this; \
    }

__MP_Z_COMPOUND_SCALAR(+=, mpz_add)
__MP_Z_COMPOUND_SCALAR(-=, mpz_sub)
__MP_Z_COMPOUND_SCALAR(*=, mpz_mul)
__MP_Z_COMPOUND_SCALAR(/=, mpz_tdiv_q)
__MP_Z_COMPOUND_SCALAR(%=, mpz_tdiv_r)
__MP_Z_COMPOUND_SCALAR(&=, mpz_and)
__MP_Z_COMPOUND_SCALAR(|=, mpz_ior)
__MP_Z_COMPOUND_SCALAR(^=, mpz_xor)
#undef __MP_Z_COMPOUND_SCALAR

#define __MP_Q_COMPOUND(OPSYM, FN) \
    template <class T, class U> \
    inline mpq_class &mpq_class::operator OPSYM(const __gmp_expr<T, U> &e) { \
        __mp_cxx_detail::as_mpq_arg<__gmp_expr<T, U>> a(e); \
        FN(mp, mp, a.ptr()); \
        return *this; \
    } \
    template <class S, class> \
    inline mpq_class &mpq_class::operator OPSYM(S s) { \
        __mp_cxx_detail::temp_mpq tq; \
        __mp_cxx_detail::scalar_conv<typename std::decay<S>::type>::assign_mpq(tq.v, s); \
        FN(mp, mp, tq.v); \
        return *this; \
    }

__MP_Q_COMPOUND(+=, mpq_add)
__MP_Q_COMPOUND(-=, mpq_sub)
__MP_Q_COMPOUND(*=, mpq_mul)
__MP_Q_COMPOUND(/=, mpq_div)
#undef __MP_Q_COMPOUND

#define __MP_F_COMPOUND(OPSYM, FN) \
    template <class T, class U> \
    inline mpf_class &mpf_class::operator OPSYM(const __gmp_expr<T, U> &e) { \
        ensure_init(); \
        mp_bitcnt_t eff = std::max(get_prec(), e.raw_prec()); \
        __mp_cxx_detail::as_mpf_arg<__gmp_expr<T, U>> a(e, eff); \
        FN(mp, mp, a.ptr()); \
        return *this; \
    } \
    template <class S, class> \
    inline mpf_class &mpf_class::operator OPSYM(S s) { \
        ensure_init(); \
        __mp_cxx_detail::temp_mpf tf(get_prec()); \
        __mp_cxx_detail::scalar_conv<typename std::decay<S>::type>::assign_mpf(tf.v, s); \
        FN(mp, mp, tf.v); \
        return *this; \
    }

__MP_F_COMPOUND(+=, mpf_add)
__MP_F_COMPOUND(-=, mpf_sub)
__MP_F_COMPOUND(*=, mpf_mul)
__MP_F_COMPOUND(/=, mpf_div)
#undef __MP_F_COMPOUND

template <class E, class>
inline __gmp_expr<mpz_t, __mp_cxx_detail::unary_node<typename __mp_cxx_detail::arg_wrap_t<E>::type, __mp_cxx_detail::op_fac>>
mpz_class::factorial(const E &x) {
    typedef typename __mp_cxx_detail::arg_wrap_t<E>::type W;
    return __gmp_expr<mpz_t, __mp_cxx_detail::unary_node<W, __mp_cxx_detail::op_fac>>(
        __mp_cxx_detail::unary_node<W, __mp_cxx_detail::op_fac>(__mp_cxx_detail::arg_wrap_t<E>::make(x)));
}

template <class E, class>
inline __gmp_expr<mpz_t, __mp_cxx_detail::unary_node<typename __mp_cxx_detail::arg_wrap_t<E>::type, __mp_cxx_detail::op_primorial>>
mpz_class::primorial(const E &x) {
    typedef typename __mp_cxx_detail::arg_wrap_t<E>::type W;
    return __gmp_expr<mpz_t, __mp_cxx_detail::unary_node<W, __mp_cxx_detail::op_primorial>>(
        __mp_cxx_detail::unary_node<W, __mp_cxx_detail::op_primorial>(__mp_cxx_detail::arg_wrap_t<E>::make(x)));
}

template <class E, class>
inline __gmp_expr<mpz_t, __mp_cxx_detail::unary_node<typename __mp_cxx_detail::arg_wrap_t<E>::type, __mp_cxx_detail::op_fib>>
mpz_class::fibonacci(const E &x) {
    typedef typename __mp_cxx_detail::arg_wrap_t<E>::type W;
    return __gmp_expr<mpz_t, __mp_cxx_detail::unary_node<W, __mp_cxx_detail::op_fib>>(
        __mp_cxx_detail::unary_node<W, __mp_cxx_detail::op_fib>(__mp_cxx_detail::arg_wrap_t<E>::make(x)));
}

/* ============================================================================
 * Unary and Binary Operators
 * ============================================================================ */
template <class T, class U>
inline __gmp_expr<T, U> operator+(const __gmp_expr<T, U> &e) {
    return e;
}

template <class T, class U>
inline __gmp_expr<T, __mp_cxx_detail::unary_node<__gmp_expr<T, U>, __mp_cxx_detail::op_neg>>
operator-(const __gmp_expr<T, U> &e) {
    return __gmp_expr<T, __mp_cxx_detail::unary_node<__gmp_expr<T, U>, __mp_cxx_detail::op_neg>>(
        __mp_cxx_detail::unary_node<__gmp_expr<T, U>, __mp_cxx_detail::op_neg>(e));
}

template <class U>
inline __gmp_expr<mpz_t, __mp_cxx_detail::unary_node<__gmp_expr<mpz_t, U>, __mp_cxx_detail::op_com>>
operator~(const __gmp_expr<mpz_t, U> &e) {
    return __gmp_expr<mpz_t, __mp_cxx_detail::unary_node<__gmp_expr<mpz_t, U>, __mp_cxx_detail::op_com>>(
        __mp_cxx_detail::unary_node<__gmp_expr<mpz_t, U>, __mp_cxx_detail::op_com>(e));
}

#define __MP_BIN_ARITH_OP(OPSYM, OPTAG) \
    template <class T1, class U1, class T2, class U2> \
    inline __gmp_expr<typename __mp_cxx_detail::promote_tags<T1, T2>::type, \
                      __mp_cxx_detail::binary_node<__gmp_expr<T1, U1>, __gmp_expr<T2, U2>, __mp_cxx_detail::OPTAG>> \
    operator OPSYM(const __gmp_expr<T1, U1> &lhs, const __gmp_expr<T2, U2> &rhs) { \
        typedef typename __mp_cxx_detail::promote_tags<T1, T2>::type ResT; \
        return __gmp_expr<ResT, __mp_cxx_detail::binary_node<__gmp_expr<T1, U1>, __gmp_expr<T2, U2>, __mp_cxx_detail::OPTAG>>( \
            __mp_cxx_detail::binary_node<__gmp_expr<T1, U1>, __gmp_expr<T2, U2>, __mp_cxx_detail::OPTAG>(lhs, rhs)); \
    } \
    template <class T, class U, class S, typename = typename std::enable_if<__mp_cxx_detail::is_scalar<S>::value>::type> \
    inline __gmp_expr<T, __mp_cxx_detail::binary_node<__gmp_expr<T, U>, __mp_cxx_detail::scalar_wrap<typename std::decay<S>::type>, __mp_cxx_detail::OPTAG>> \
    operator OPSYM(const __gmp_expr<T, U> &lhs, const S &rhs) { \
        typedef __mp_cxx_detail::scalar_wrap<typename std::decay<S>::type> SW; \
        return __gmp_expr<T, __mp_cxx_detail::binary_node<__gmp_expr<T, U>, SW, __mp_cxx_detail::OPTAG>>( \
            __mp_cxx_detail::binary_node<__gmp_expr<T, U>, SW, __mp_cxx_detail::OPTAG>(lhs, SW(rhs))); \
    } \
    template <class S, class T, class U, typename = typename std::enable_if<__mp_cxx_detail::is_scalar<S>::value>::type> \
    inline __gmp_expr<T, __mp_cxx_detail::binary_node<__mp_cxx_detail::scalar_wrap<typename std::decay<S>::type>, __gmp_expr<T, U>, __mp_cxx_detail::OPTAG>> \
    operator OPSYM(const S &lhs, const __gmp_expr<T, U> &rhs) { \
        typedef __mp_cxx_detail::scalar_wrap<typename std::decay<S>::type> SW; \
        return __gmp_expr<T, __mp_cxx_detail::binary_node<SW, __gmp_expr<T, U>, __mp_cxx_detail::OPTAG>>( \
            __mp_cxx_detail::binary_node<SW, __gmp_expr<T, U>, __mp_cxx_detail::OPTAG>(SW(lhs), rhs)); \
    }

__MP_BIN_ARITH_OP(+, op_plus)
__MP_BIN_ARITH_OP(-, op_minus)
__MP_BIN_ARITH_OP(*, op_mul)
__MP_BIN_ARITH_OP(/, op_div)
#undef __MP_BIN_ARITH_OP

#define __MP_BIN_Z_OP(OPSYM, OPTAG) \
    template <class U1, class U2> \
    inline __gmp_expr<mpz_t, __mp_cxx_detail::binary_node<__gmp_expr<mpz_t, U1>, __gmp_expr<mpz_t, U2>, __mp_cxx_detail::OPTAG>> \
    operator OPSYM(const __gmp_expr<mpz_t, U1> &lhs, const __gmp_expr<mpz_t, U2> &rhs) { \
        return __gmp_expr<mpz_t, __mp_cxx_detail::binary_node<__gmp_expr<mpz_t, U1>, __gmp_expr<mpz_t, U2>, __mp_cxx_detail::OPTAG>>( \
            __mp_cxx_detail::binary_node<__gmp_expr<mpz_t, U1>, __gmp_expr<mpz_t, U2>, __mp_cxx_detail::OPTAG>(lhs, rhs)); \
    } \
    template <class U, class S, typename = typename std::enable_if<__mp_cxx_detail::is_int_scalar<S>::value>::type> \
    inline __gmp_expr<mpz_t, __mp_cxx_detail::binary_node<__gmp_expr<mpz_t, U>, __mp_cxx_detail::scalar_wrap<typename std::decay<S>::type>, __mp_cxx_detail::OPTAG>> \
    operator OPSYM(const __gmp_expr<mpz_t, U> &lhs, const S &rhs) { \
        typedef __mp_cxx_detail::scalar_wrap<typename std::decay<S>::type> SW; \
        return __gmp_expr<mpz_t, __mp_cxx_detail::binary_node<__gmp_expr<mpz_t, U>, SW, __mp_cxx_detail::OPTAG>>( \
            __mp_cxx_detail::binary_node<__gmp_expr<mpz_t, U>, SW, __mp_cxx_detail::OPTAG>(lhs, SW(rhs))); \
    } \
    template <class S, class U, typename = typename std::enable_if<__mp_cxx_detail::is_int_scalar<S>::value>::type> \
    inline __gmp_expr<mpz_t, __mp_cxx_detail::binary_node<__mp_cxx_detail::scalar_wrap<typename std::decay<S>::type>, __gmp_expr<mpz_t, U>, __mp_cxx_detail::OPTAG>> \
    operator OPSYM(const S &lhs, const __gmp_expr<mpz_t, U> &rhs) { \
        typedef __mp_cxx_detail::scalar_wrap<typename std::decay<S>::type> SW; \
        return __gmp_expr<mpz_t, __mp_cxx_detail::binary_node<SW, __gmp_expr<mpz_t, U>, __mp_cxx_detail::OPTAG>>( \
            __mp_cxx_detail::binary_node<SW, __gmp_expr<mpz_t, U>, __mp_cxx_detail::OPTAG>(SW(lhs), rhs)); \
    }

__MP_BIN_Z_OP(%, op_mod)
__MP_BIN_Z_OP(&, op_and)
__MP_BIN_Z_OP(|, op_ior)
__MP_BIN_Z_OP(^, op_xor)
#undef __MP_BIN_Z_OP

template <class T, class U, class S, typename = typename std::enable_if<__mp_cxx_detail::is_int_scalar<S>::value>::type>
inline __gmp_expr<T, __mp_cxx_detail::binary_node<__gmp_expr<T, U>, __mp_cxx_detail::scalar_wrap<typename std::decay<S>::type>, __mp_cxx_detail::op_lshift>>
operator<<(const __gmp_expr<T, U> &lhs, S count) {
    typedef __mp_cxx_detail::scalar_wrap<typename std::decay<S>::type> SW;
    return __gmp_expr<T, __mp_cxx_detail::binary_node<__gmp_expr<T, U>, SW, __mp_cxx_detail::op_lshift>>(
        __mp_cxx_detail::binary_node<__gmp_expr<T, U>, SW, __mp_cxx_detail::op_lshift>(lhs, SW(count)));
}

template <class T, class U, class S, typename = typename std::enable_if<__mp_cxx_detail::is_int_scalar<S>::value>::type>
inline __gmp_expr<T, __mp_cxx_detail::binary_node<__gmp_expr<T, U>, __mp_cxx_detail::scalar_wrap<typename std::decay<S>::type>, __mp_cxx_detail::op_rshift>>
operator>>(const __gmp_expr<T, U> &lhs, S count) {
    typedef __mp_cxx_detail::scalar_wrap<typename std::decay<S>::type> SW;
    return __gmp_expr<T, __mp_cxx_detail::binary_node<__gmp_expr<T, U>, SW, __mp_cxx_detail::op_rshift>>(
        __mp_cxx_detail::binary_node<__gmp_expr<T, U>, SW, __mp_cxx_detail::op_rshift>(lhs, SW(count)));
}

/* ============================================================================
 * Comparisons & cmp() / sgn()
 * ============================================================================ */
namespace __mp_cxx_detail {

inline int cmp_tags(mpz_srcptr a, mpz_srcptr b) { return mpz_cmp(a, b); }
inline int cmp_tags(mpq_srcptr a, mpq_srcptr b) { return mpq_cmp(a, b); }
inline int cmp_tags(mpf_srcptr a, mpf_srcptr b) { return mpf_cmp(a, b); }

template <class T1, class T2> struct cmp_pair;

template <> struct cmp_pair<mpz_t, mpz_t> {
    template <class E1, class E2> static int run(const E1 &a, const E2 &b) {
        as_mpz_arg<E1> va(a); as_mpz_arg<E2> vb(b); return mpz_cmp(va.ptr(), vb.ptr());
    }
};
template <> struct cmp_pair<mpq_t, mpz_t> {
    template <class E1, class E2> static int run(const E1 &a, const E2 &b) {
        as_mpq_arg<E1> va(a); as_mpz_arg<E2> vb(b); return mpq_cmp_z(va.ptr(), vb.ptr());
    }
};
template <> struct cmp_pair<mpz_t, mpq_t> {
    template <class E1, class E2> static int run(const E1 &a, const E2 &b) {
        return -cmp_pair<mpq_t, mpz_t>::run(b, a);
    }
};
template <> struct cmp_pair<mpq_t, mpq_t> {
    template <class E1, class E2> static int run(const E1 &a, const E2 &b) {
        as_mpq_arg<E1> va(a); as_mpq_arg<E2> vb(b); return mpq_cmp(va.ptr(), vb.ptr());
    }
};
template <> struct cmp_pair<mpf_t, mpz_t> {
    template <class E1, class E2> static int run(const E1 &a, const E2 &b) {
        as_mpf_arg<E1> va(a, a.get_prec()); as_mpz_arg<E2> vb(b); return mpf_cmp_z(va.ptr(), vb.ptr());
    }
};
template <> struct cmp_pair<mpz_t, mpf_t> {
    template <class E1, class E2> static int run(const E1 &a, const E2 &b) {
        return -cmp_pair<mpf_t, mpz_t>::run(b, a);
    }
};
template <> struct cmp_pair<mpf_t, mpq_t> {
    template <class E1, class E2> static int run(const E1 &a, const E2 &b) {
        as_mpf_arg<E1> va(a, a.get_prec()); as_mpq_arg<E2> vb(b);
        return cmp_raw_mpf_mpq(va.ptr(), vb.ptr());
    }
};
template <> struct cmp_pair<mpq_t, mpf_t> {
    template <class E1, class E2> static int run(const E1 &a, const E2 &b) {
        return -cmp_pair<mpf_t, mpq_t>::run(b, a);
    }
};
template <> struct cmp_pair<mpf_t, mpf_t> {
    template <class E1, class E2> static int run(const E1 &a, const E2 &b) {
        mp_bitcnt_t p = std::max(a.get_prec(), b.get_prec());
        as_mpf_arg<E1> va(a, p); as_mpf_arg<E2> vb(b, p); return mpf_cmp(va.ptr(), vb.ptr());
    }
};

template <class T, class S> struct cmp_scalar_dispatch;

template <class S> struct cmp_scalar_dispatch<mpz_t, S> {
    template <class E> static int run(const E &e, S s) {
        as_mpz_arg<E> v(e);
        return scalar_conv<S>::cmp_mpz(v.ptr(), s);
    }
};

template <class S> struct cmp_scalar_dispatch<mpq_t, S> {
    template <class E> static int run(const E &e, S s) {
        as_mpq_arg<E> v(e);
        if (is_float_scalar<S>::value) {
            temp_mpq tq;
            scalar_conv<S>::assign_mpq(tq.v, s);
            return mpq_cmp(v.ptr(), tq.v);
        } else if (std::is_signed<S>::value) {
            return mpq_cmp_si(v.ptr(), static_cast<long>(s), 1UL);
        } else {
            return mpq_cmp_ui(v.ptr(), static_cast<unsigned long>(s), 1UL);
        }
    }
};

template <class S> struct cmp_scalar_dispatch<mpf_t, S> {
    template <class E> static int run(const E &e, S s) {
        as_mpf_arg<E> v(e, e.get_prec());
        return scalar_conv<S>::cmp_mpf(v.ptr(), s);
    }
};

template <class T> struct sgn_dispatch;
template <> struct sgn_dispatch<mpz_t> {
    template <class E> static int run(const E &e) { as_mpz_arg<E> v(e); return mpz_sgn(v.ptr()); }
};
template <> struct sgn_dispatch<mpq_t> {
    template <class E> static int run(const E &e) { as_mpq_arg<E> v(e); return mpq_sgn(v.ptr()); }
};
template <> struct sgn_dispatch<mpf_t> {
    template <class E> static int run(const E &e) { as_mpf_arg<E> v(e, e.get_prec()); return mpf_sgn(v.ptr()); }
};

inline int norm_cmp(int r) { return (r > 0) - (r < 0); }

} /* namespace __mp_cxx_detail */

template <class T1, class U1, class T2, class U2>
inline int cmp(const __gmp_expr<T1, U1> &a, const __gmp_expr<T2, U2> &b) {
    return __mp_cxx_detail::norm_cmp(__mp_cxx_detail::cmp_pair<T1, T2>::run(a, b));
}

template <class T, class U, class S, typename = typename std::enable_if<__mp_cxx_detail::is_scalar<S>::value>::type>
inline int cmp(const __gmp_expr<T, U> &a, S b) {
    return __mp_cxx_detail::norm_cmp(
        __mp_cxx_detail::cmp_scalar_dispatch<T, typename std::decay<S>::type>::run(a, b));
}

template <class S, class T, class U, typename = typename std::enable_if<__mp_cxx_detail::is_scalar<S>::value>::type>
inline int cmp(S a, const __gmp_expr<T, U> &b) {
    return -cmp(b, a);
}

template <class T, class U>
inline int sgn(const __gmp_expr<T, U> &a) {
    return __mp_cxx_detail::sgn_dispatch<T>::run(a);
}

#define __MP_REL_OP(OP) \
    template <class T1, class U1, class T2, class U2> \
    inline bool operator OP(const __gmp_expr<T1, U1> &a, const __gmp_expr<T2, U2> &b) { \
        return __mp_cxx_detail::cmp_pair<T1, T2>::run(a, b) OP 0; \
    } \
    template <class T, class U, class S, typename = typename std::enable_if<__mp_cxx_detail::is_scalar<S>::value>::type> \
    inline bool operator OP(const __gmp_expr<T, U> &a, const S &b) { \
        return __mp_cxx_detail::cmp_scalar_dispatch<T, typename std::decay<S>::type>::run(a, b) OP 0; \
    } \
    template <class S, class T, class U, typename = typename std::enable_if<__mp_cxx_detail::is_scalar<S>::value>::type> \
    inline bool operator OP(const S &a, const __gmp_expr<T, U> &b) { \
        return 0 OP __mp_cxx_detail::cmp_scalar_dispatch<T, typename std::decay<S>::type>::run(b, a); \
    }

__MP_REL_OP(==)
__MP_REL_OP(!=)
__MP_REL_OP(<)
__MP_REL_OP(<=)
__MP_REL_OP(>)
__MP_REL_OP(>=)
#undef __MP_REL_OP

/* ============================================================================
 * Free Math Functions & swap()
 * ============================================================================ */
template <class T, class U>
inline __gmp_expr<T, __mp_cxx_detail::unary_node<__gmp_expr<T, U>, __mp_cxx_detail::op_abs>>
abs(const __gmp_expr<T, U> &e) {
    return __gmp_expr<T, __mp_cxx_detail::unary_node<__gmp_expr<T, U>, __mp_cxx_detail::op_abs>>(
        __mp_cxx_detail::unary_node<__gmp_expr<T, U>, __mp_cxx_detail::op_abs>(e));
}

template <class T, class U, typename = typename std::enable_if<std::is_same<T, mpz_t>::value || std::is_same<T, mpf_t>::value>::type>
inline __gmp_expr<T, __mp_cxx_detail::unary_node<__gmp_expr<T, U>, __mp_cxx_detail::op_sqrt>>
sqrt(const __gmp_expr<T, U> &e) {
    return __gmp_expr<T, __mp_cxx_detail::unary_node<__gmp_expr<T, U>, __mp_cxx_detail::op_sqrt>>(
        __mp_cxx_detail::unary_node<__gmp_expr<T, U>, __mp_cxx_detail::op_sqrt>(e));
}

template <class U>
inline __gmp_expr<mpf_t, __mp_cxx_detail::unary_node<__gmp_expr<mpf_t, U>, __mp_cxx_detail::op_trunc>>
trunc(const __gmp_expr<mpf_t, U> &e) {
    return __gmp_expr<mpf_t, __mp_cxx_detail::unary_node<__gmp_expr<mpf_t, U>, __mp_cxx_detail::op_trunc>>(
        __mp_cxx_detail::unary_node<__gmp_expr<mpf_t, U>, __mp_cxx_detail::op_trunc>(e));
}

template <class U>
inline __gmp_expr<mpf_t, __mp_cxx_detail::unary_node<__gmp_expr<mpf_t, U>, __mp_cxx_detail::op_floor>>
floor(const __gmp_expr<mpf_t, U> &e) {
    return __gmp_expr<mpf_t, __mp_cxx_detail::unary_node<__gmp_expr<mpf_t, U>, __mp_cxx_detail::op_floor>>(
        __mp_cxx_detail::unary_node<__gmp_expr<mpf_t, U>, __mp_cxx_detail::op_floor>(e));
}

template <class U>
inline __gmp_expr<mpf_t, __mp_cxx_detail::unary_node<__gmp_expr<mpf_t, U>, __mp_cxx_detail::op_ceil>>
ceil(const __gmp_expr<mpf_t, U> &e) {
    return __gmp_expr<mpf_t, __mp_cxx_detail::unary_node<__gmp_expr<mpf_t, U>, __mp_cxx_detail::op_ceil>>(
        __mp_cxx_detail::unary_node<__gmp_expr<mpf_t, U>, __mp_cxx_detail::op_ceil>(e));
}

#define __MP_Z_FN2(NAME, OPTAG) \
    template <class U1, class U2> \
    inline __gmp_expr<mpz_t, __mp_cxx_detail::binary_node<__gmp_expr<mpz_t, U1>, __gmp_expr<mpz_t, U2>, __mp_cxx_detail::OPTAG>> \
    NAME(const __gmp_expr<mpz_t, U1> &a, const __gmp_expr<mpz_t, U2> &b) { \
        return __gmp_expr<mpz_t, __mp_cxx_detail::binary_node<__gmp_expr<mpz_t, U1>, __gmp_expr<mpz_t, U2>, __mp_cxx_detail::OPTAG>>( \
            __mp_cxx_detail::binary_node<__gmp_expr<mpz_t, U1>, __gmp_expr<mpz_t, U2>, __mp_cxx_detail::OPTAG>(a, b)); \
    } \
    template <class U, class S, typename = typename std::enable_if<__mp_cxx_detail::is_int_scalar<S>::value>::type> \
    inline __gmp_expr<mpz_t, __mp_cxx_detail::binary_node<__gmp_expr<mpz_t, U>, __mp_cxx_detail::scalar_wrap<typename std::decay<S>::type>, __mp_cxx_detail::OPTAG>> \
    NAME(const __gmp_expr<mpz_t, U> &a, const S &b) { \
        typedef __mp_cxx_detail::scalar_wrap<typename std::decay<S>::type> SW; \
        return __gmp_expr<mpz_t, __mp_cxx_detail::binary_node<__gmp_expr<mpz_t, U>, SW, __mp_cxx_detail::OPTAG>>( \
            __mp_cxx_detail::binary_node<__gmp_expr<mpz_t, U>, SW, __mp_cxx_detail::OPTAG>(a, SW(b))); \
    } \
    template <class S, class U, typename = typename std::enable_if<__mp_cxx_detail::is_int_scalar<S>::value>::type> \
    inline __gmp_expr<mpz_t, __mp_cxx_detail::binary_node<__mp_cxx_detail::scalar_wrap<typename std::decay<S>::type>, __gmp_expr<mpz_t, U>, __mp_cxx_detail::OPTAG>> \
    NAME(const S &a, const __gmp_expr<mpz_t, U> &b) { \
        typedef __mp_cxx_detail::scalar_wrap<typename std::decay<S>::type> SW; \
        return __gmp_expr<mpz_t, __mp_cxx_detail::binary_node<SW, __gmp_expr<mpz_t, U>, __mp_cxx_detail::OPTAG>>( \
            __mp_cxx_detail::binary_node<SW, __gmp_expr<mpz_t, U>, __mp_cxx_detail::OPTAG>(SW(a), b)); \
    }

__MP_Z_FN2(gcd, op_gcd)
__MP_Z_FN2(lcm, op_lcm)
#undef __MP_Z_FN2

template <class U>
inline __gmp_expr<mpz_t, __mp_cxx_detail::unary_node<__gmp_expr<mpz_t, U>, __mp_cxx_detail::op_fac>>
factorial(const __gmp_expr<mpz_t, U> &a) { return mpz_class::factorial(a); }

template <class U>
inline __gmp_expr<mpz_t, __mp_cxx_detail::unary_node<__gmp_expr<mpz_t, U>, __mp_cxx_detail::op_primorial>>
primorial(const __gmp_expr<mpz_t, U> &a) { return mpz_class::primorial(a); }

template <class U>
inline __gmp_expr<mpz_t, __mp_cxx_detail::unary_node<__gmp_expr<mpz_t, U>, __mp_cxx_detail::op_fib>>
fibonacci(const __gmp_expr<mpz_t, U> &a) { return mpz_class::fibonacci(a); }

template <class U1, class U2>
inline __gmp_expr<mpf_t, __mp_cxx_detail::binary_node<__gmp_expr<mpf_t, U1>, __gmp_expr<mpf_t, U2>, __mp_cxx_detail::op_hypot>>
hypot(const __gmp_expr<mpf_t, U1> &a, const __gmp_expr<mpf_t, U2> &b) {
    return __gmp_expr<mpf_t, __mp_cxx_detail::binary_node<__gmp_expr<mpf_t, U1>, __gmp_expr<mpf_t, U2>, __mp_cxx_detail::op_hypot>>(
        __mp_cxx_detail::binary_node<__gmp_expr<mpf_t, U1>, __gmp_expr<mpf_t, U2>, __mp_cxx_detail::op_hypot>(a, b));
}

template <class U, class S, typename = typename std::enable_if<__mp_cxx_detail::is_scalar<S>::value>::type>
inline __gmp_expr<mpf_t, __mp_cxx_detail::binary_node<__gmp_expr<mpf_t, U>, __mp_cxx_detail::scalar_wrap<typename std::decay<S>::type>, __mp_cxx_detail::op_hypot>>
hypot(const __gmp_expr<mpf_t, U> &a, const S &b) {
    typedef __mp_cxx_detail::scalar_wrap<typename std::decay<S>::type> SW;
    return __gmp_expr<mpf_t, __mp_cxx_detail::binary_node<__gmp_expr<mpf_t, U>, SW, __mp_cxx_detail::op_hypot>>(
        __mp_cxx_detail::binary_node<__gmp_expr<mpf_t, U>, SW, __mp_cxx_detail::op_hypot>(a, SW(b)));
}

template <class S, class U, typename = typename std::enable_if<__mp_cxx_detail::is_scalar<S>::value>::type>
inline __gmp_expr<mpf_t, __mp_cxx_detail::binary_node<__mp_cxx_detail::scalar_wrap<typename std::decay<S>::type>, __gmp_expr<mpf_t, U>, __mp_cxx_detail::op_hypot>>
hypot(const S &a, const __gmp_expr<mpf_t, U> &b) {
    typedef __mp_cxx_detail::scalar_wrap<typename std::decay<S>::type> SW;
    return __gmp_expr<mpf_t, __mp_cxx_detail::binary_node<SW, __gmp_expr<mpf_t, U>, __mp_cxx_detail::op_hypot>>(
        __mp_cxx_detail::binary_node<SW, __gmp_expr<mpf_t, U>, __mp_cxx_detail::op_hypot>(SW(a), b));
}

inline void swap(mpz_class &a, mpz_class &b) __MP_NOEXCEPT { a.swap(b); }
inline void swap(mpq_class &a, mpq_class &b) __MP_NOEXCEPT { a.swap(b); }
inline void swap(mpf_class &a, mpf_class &b) __MP_NOEXCEPT { a.swap(b); }

/* ============================================================================
 * Stream I/O Operators
 * ============================================================================ */
inline std::ostream &operator<<(std::ostream &os, mpz_srcptr z) {
    return __mp_cxx_detail::format_mpz_stream(os, z);
}
inline std::ostream &operator<<(std::ostream &os, mpz_ptr z) {
    return __mp_cxx_detail::format_mpz_stream(os, z);
}
inline std::ostream &operator<<(std::ostream &os, mpq_srcptr q) {
    return __mp_cxx_detail::format_mpq_stream(os, q);
}
inline std::ostream &operator<<(std::ostream &os, mpq_ptr q) {
    return __mp_cxx_detail::format_mpq_stream(os, q);
}
inline std::ostream &operator<<(std::ostream &os, mpf_srcptr f) {
    return __mp_cxx_detail::format_mpf_stream(os, f);
}
inline std::ostream &operator<<(std::ostream &os, mpf_ptr f) {
    return __mp_cxx_detail::format_mpf_stream(os, f);
}

namespace __mp_cxx_detail {
template <class T> struct stream_out_tag;
template <> struct stream_out_tag<mpz_t> {
    template <class E> static std::ostream &run(std::ostream &os, const E &e) {
        as_mpz_arg<E> v(e);
        return format_mpz_stream(os, v.ptr());
    }
};
template <> struct stream_out_tag<mpq_t> {
    template <class E> static std::ostream &run(std::ostream &os, const E &e) {
        as_mpq_arg<E> v(e);
        return format_mpq_stream(os, v.ptr());
    }
};
template <> struct stream_out_tag<mpf_t> {
    template <class E> static std::ostream &run(std::ostream &os, const E &e) {
        as_mpf_arg<E> v(e, e.get_prec());
        return format_mpf_stream(os, v.ptr());
    }
};
} /* namespace __mp_cxx_detail */

template <class T, class U>
inline std::ostream &operator<<(std::ostream &os, const __gmp_expr<T, U> &e) {
    return __mp_cxx_detail::stream_out_tag<T>::run(os, e);
}

inline std::istream &operator>>(std::istream &is, mpz_ptr z) {
    return __mp_cxx_detail::parse_mpz_stream(is, z);
}
inline std::istream &operator>>(std::istream &is, mpq_ptr q) {
    return __mp_cxx_detail::parse_mpq_stream(is, q);
}
inline std::istream &operator>>(std::istream &is, mpf_ptr f) {
    return __mp_cxx_detail::parse_mpf_stream(is, f);
}
inline std::istream &operator>>(std::istream &is, mpz_class &z) {
    return __mp_cxx_detail::parse_mpz_stream(is, z.get_mpz_t());
}
inline std::istream &operator>>(std::istream &is, mpq_class &q) {
    return __mp_cxx_detail::parse_mpq_stream(is, q.get_mpq_t());
}
inline std::istream &operator>>(std::istream &is, mpf_class &f) {
    return __mp_cxx_detail::parse_mpf_stream(is, f.get_mpf_t());
}

/* ============================================================================
 * Random Number Class (gmp_randclass)
 * Note: Rule-of-Three copy constructor and copy-and-swap `operator=` via
 * `gmp_randinit_set`; wraps non-cryptographic `gmp_randstate_t`.
 * ============================================================================ */
class gmp_randclass {
    gmp_randstate_t state;

public:
    gmp_randclass() { gmp_randinit_default(state); }
    explicit gmp_randclass(void (*randinit)(gmp_randstate_t)) {
        randinit(state);
    }
    gmp_randclass(void (*randinit)(gmp_randstate_t, mpz_srcptr, unsigned long int, mp_bitcnt_t),
                  const mpz_class &a, unsigned long int c, mp_bitcnt_t m2exp) {
        randinit(state, a.get_mpz_t(), c, m2exp);
    }
    gmp_randclass(int (*randinit)(gmp_randstate_t, mp_bitcnt_t), mp_bitcnt_t size) {
        if (randinit(state, size) == 0) {
            throw std::length_error("gmp_randinit_lc_2exp_size");
        }
    }
    gmp_randclass(const gmp_randclass &other) {
        gmp_randinit_set(state, other.state);
    }
    gmp_randclass &operator=(const gmp_randclass &other) {
        if (this != &other) {
            gmp_randclass tmp(other);
            std::swap(state[0], tmp.state[0]);
        }
        return *this;
    }
    ~gmp_randclass() {
        gmp_randclear(state);
    }

    gmp_randstate_ptr get_randstate_t() { return state; }
    gmp_randstate_srcptr get_randstate_t() const { return state; }

    void seed(unsigned long int s) { gmp_randseed_ui(state, s); }
    void seed(const mpz_class &s) { gmp_randseed(state, s.get_mpz_t()); }

    mpz_class get_z_bits(mp_bitcnt_t bits) {
        mpz_class z;
        mpz_urandomb(z.get_mpz_t(), state, bits);
        return z;
    }
    mpz_class get_z_bits(const mpz_class &bits) {
        return get_z_bits(bits.get_ui());
    }
    mpz_class get_z_range(const mpz_class &n) {
        mpz_class z;
        mpz_urandomm(z.get_mpz_t(), state, n.get_mpz_t());
        return z;
    }
    mpf_class get_f() {
        mpf_class f;
        mpf_urandomb(f.get_mpf_t(), state, f.get_prec());
        return f;
    }
    mpf_class get_f(mp_bitcnt_t prec) {
        mpf_class f(0, prec);
        mpf_urandomb(f.get_mpf_t(), state, prec);
        return f;
    }
};

/* ============================================================================
 * C++11 User-Defined Literals (`123_mpz`, `3/4_mpq`, `0x1.8p2_mpf`)
 * Strips C++14 `'` digit separators and rewrites hex-float `p`/`P` to GMP `@`.
 * ============================================================================ */
#if defined(__cplusplus) && __cplusplus >= 201103L
namespace __mp_cxx_detail {
inline std::string strip_digit_seps(const char *s) {
    std::string out;
    for (; *s; ++s) {
        if (*s != '\'') out.push_back(*s);
    }
    return out;
}
} /* namespace __mp_cxx_detail */

inline mpz_class operator""_mpz(const char *s) {
    return mpz_class(__mp_cxx_detail::strip_digit_seps(s), 0);
}

inline mpq_class operator""_mpq(const char *s) {
    return mpq_class(__mp_cxx_detail::strip_digit_seps(s), 0);
}

inline mpf_class operator""_mpf(const char *s) {
    std::string clean = __mp_cxx_detail::strip_digit_seps(s);
    size_t pos = 0;
    bool neg = false;
    if (pos < clean.size() && (clean[pos] == '-' || clean[pos] == '+')) {
        neg = (clean[pos] == '-');
        pos++;
    }
    if (clean.size() - pos >= 2 && clean[pos] == '0' && (clean[pos + 1] == 'x' || clean[pos + 1] == 'X')) {
        size_t mant_start = pos + 2;
        size_t p_pos = clean.find_first_of("pP", mant_start);
        std::string mant = neg ? "-" : "";
        mant.append(clean, mant_start, p_pos == std::string::npos ? std::string::npos : (p_pos - mant_start));
        if (mant.empty() || (neg && mant.size() == 1)) {
            throw std::invalid_argument("operator\"\"_mpf");
        }
        unsigned long exp_mag = 0;
        bool exp_neg = false;
        if (p_pos != std::string::npos) {
            size_t ep = p_pos + 1;
            if (ep < clean.size() && (clean[ep] == '-' || clean[ep] == '+')) {
                exp_neg = (clean[ep] == '-');
                ep++;
            }
            if (ep >= clean.size()) {
                throw std::invalid_argument("operator\"\"_mpf");
            }
            for (; ep < clean.size(); ++ep) {
                if (clean[ep] < '0' || clean[ep] > '9') {
                    throw std::invalid_argument("operator\"\"_mpf");
                }
                unsigned long d = static_cast<unsigned long>(clean[ep] - '0');
                if (exp_mag > (ULONG_MAX - d) / 10UL) {
                    throw std::invalid_argument("operator\"\"_mpf");
                }
                exp_mag = exp_mag * 10UL + d;
            }
        }
        mpf_class f(mant, mpf_get_default_prec(), 16);
        if (exp_mag > 0) {
            if (exp_neg) mpf_div_2exp(f.get_mpf_t(), f.get_mpf_t(), static_cast<mp_bitcnt_t>(exp_mag));
            else mpf_mul_2exp(f.get_mpf_t(), f.get_mpf_t(), static_cast<mp_bitcnt_t>(exp_mag));
        }
        return f;
    }
    int base = 10;
    std::string digits;
    if (clean.size() - pos >= 2 && clean[pos] == '0' && (clean[pos + 1] == 'b' || clean[pos + 1] == 'B')) {
        base = 2;
        if (neg) digits.push_back('-');
        digits.append(clean, pos + 2, std::string::npos);
    } else {
        digits = clean;
    }
    return mpf_class(digits, mpf_get_default_prec(), base);
}
#endif

/* ============================================================================
 * std::numeric_limits Specializations
 * ============================================================================ */
namespace std {

template <>
class numeric_limits<mpz_class> {
public:
    static constexpr bool is_specialized = true;
    static mpz_class min() __MP_NOEXCEPT { return mpz_class(0); }
    static mpz_class max() __MP_NOEXCEPT { return mpz_class(0); }
    static mpz_class lowest() __MP_NOEXCEPT { return mpz_class(0); }
    static constexpr int digits = 0;
    static constexpr int digits10 = 0;
    static constexpr int max_digits10 = 0;
    static constexpr bool is_signed = true;
    static constexpr bool is_integer = true;
    static constexpr bool is_exact = true;
    static constexpr int radix = 2;
    static mpz_class epsilon() __MP_NOEXCEPT { return mpz_class(0); }
    static mpz_class round_error() __MP_NOEXCEPT { return mpz_class(0); }
    static constexpr int min_exponent = 0;
    static constexpr int min_exponent10 = 0;
    static constexpr int max_exponent = 0;
    static constexpr int max_exponent10 = 0;
    static constexpr bool has_infinity = false;
    static constexpr bool has_quiet_NaN = false;
    static constexpr bool has_signaling_NaN = false;
    static constexpr float_denorm_style has_denorm = denorm_absent;
    static constexpr bool has_denorm_loss = false;
    static mpz_class infinity() __MP_NOEXCEPT { return mpz_class(0); }
    static mpz_class quiet_NaN() __MP_NOEXCEPT { return mpz_class(0); }
    static mpz_class signaling_NaN() __MP_NOEXCEPT { return mpz_class(0); }
    static mpz_class denorm_min() __MP_NOEXCEPT { return mpz_class(0); }
    static constexpr bool is_iec559 = false;
    static constexpr bool is_bounded = false;
    static constexpr bool is_modulo = false;
    static constexpr bool traps = false;
    static constexpr bool tinyness_before = false;
    static constexpr float_round_style round_style = round_toward_zero;
};

template <>
class numeric_limits<mpq_class> {
public:
    static constexpr bool is_specialized = true;
    static mpq_class min() __MP_NOEXCEPT { return mpq_class(0); }
    static mpq_class max() __MP_NOEXCEPT { return mpq_class(0); }
    static mpq_class lowest() __MP_NOEXCEPT { return mpq_class(0); }
    static constexpr int digits = 0;
    static constexpr int digits10 = 0;
    static constexpr int max_digits10 = 0;
    static constexpr bool is_signed = true;
    static constexpr bool is_integer = false;
    static constexpr bool is_exact = true;
    static constexpr int radix = 2;
    static mpq_class epsilon() __MP_NOEXCEPT { return mpq_class(0); }
    static mpq_class round_error() __MP_NOEXCEPT { return mpq_class(0); }
    static constexpr int min_exponent = 0;
    static constexpr int min_exponent10 = 0;
    static constexpr int max_exponent = 0;
    static constexpr int max_exponent10 = 0;
    static constexpr bool has_infinity = false;
    static constexpr bool has_quiet_NaN = false;
    static constexpr bool has_signaling_NaN = false;
    static constexpr float_denorm_style has_denorm = denorm_absent;
    static constexpr bool has_denorm_loss = false;
    static mpq_class infinity() __MP_NOEXCEPT { return mpq_class(0); }
    static mpq_class quiet_NaN() __MP_NOEXCEPT { return mpq_class(0); }
    static mpq_class signaling_NaN() __MP_NOEXCEPT { return mpq_class(0); }
    static mpq_class denorm_min() __MP_NOEXCEPT { return mpq_class(0); }
    static constexpr bool is_iec559 = false;
    static constexpr bool is_bounded = false;
    static constexpr bool is_modulo = false;
    static constexpr bool traps = false;
    static constexpr bool tinyness_before = false;
    static constexpr float_round_style round_style = round_toward_zero;
};

template <>
class numeric_limits<mpf_class> {
public:
    static constexpr bool is_specialized = true;
    static mpf_class min() __MP_NOEXCEPT { return mpf_class(0); }
    static mpf_class max() __MP_NOEXCEPT { return mpf_class(0); }
    static mpf_class lowest() __MP_NOEXCEPT { return mpf_class(0); }
    static constexpr int digits = 0;
    static constexpr int digits10 = 0;
    static constexpr int max_digits10 = 0;
    static constexpr bool is_signed = true;
    static constexpr bool is_integer = false;
    static constexpr bool is_exact = false;
    static constexpr int radix = 2;
    static mpf_class epsilon() __MP_NOEXCEPT { return mpf_class(0); }
    static mpf_class round_error() __MP_NOEXCEPT { return mpf_class(0); }
    static constexpr int min_exponent = 0;
    static constexpr int min_exponent10 = 0;
    static constexpr int max_exponent = 0;
    static constexpr int max_exponent10 = 0;
    static constexpr bool has_infinity = false;
    static constexpr bool has_quiet_NaN = false;
    static constexpr bool has_signaling_NaN = false;
    static constexpr float_denorm_style has_denorm = denorm_absent;
    static constexpr bool has_denorm_loss = false;
    static mpf_class infinity() __MP_NOEXCEPT { return mpf_class(0); }
    static mpf_class quiet_NaN() __MP_NOEXCEPT { return mpf_class(0); }
    static mpf_class signaling_NaN() __MP_NOEXCEPT { return mpf_class(0); }
    static mpf_class denorm_min() __MP_NOEXCEPT { return mpf_class(0); }
    static constexpr bool is_iec559 = false;
    static constexpr bool is_bounded = false;
    static constexpr bool is_modulo = false;
    static constexpr bool traps = false;
    static constexpr bool tinyness_before = false;
    static constexpr float_round_style round_style = round_indeterminate;
};

} /* namespace std */

#undef __MP_NOEXCEPT
#endif /* LUMP_CXX_H */
