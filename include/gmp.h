/* SPDX-License-Identifier: MIT OR Apache-2.0
 * Clean-room GMP-compatible public C header (lump).
 * Dual-licensed under MIT OR Apache-2.0.
 *
 * Implements the public GNU MP 6.3.0 C ABI, data structures, and semantics
 * from scratch per the public GNU MP manual, ISO C99, and IEEE 754-2008/2019.
 *
 * Key integration & safety notes:
 * - Include <stdio.h> and/or <stdarg.h> BEFORE <gmp.h> to unlock FILE* and va_list
 *   declarations (`_GMP_H_HAVE_FILE`, `_GMP_H_HAVE_VA_LIST`).
 * - Supports 64-bit little-endian targets only (LP64 Unix and LLP64 64-bit Windows);
 *   non-64-bit and big-endian targets are rejected at compile time.
 * - Limbs are 64-bit unsigned integers (`unsigned long` on LP64 Unix, `unsigned long long`
 *   with `_LONG_LONG_LIMB == 1` on LLP64 Windows). `GMP_NAIL_BITS == 0` (full-limb binary).
 * - Multi-precision types `mpz_t`, `mpq_t`, `mpf_t`, and `gmp_randstate_t` use single-element
 *   arrays so arguments decay to pointers while stack variables allocate inline storage.
 */
#ifndef __GMP_H__
#define __GMP_H__

/* GNU MP API/ABI compatibility probe macros (matching GNU MP 6.3.0 ABI level). */
#define __GNU_MP__ 6
#define __GNU_MP_VERSION 6
#define __GNU_MP_VERSION_MINOR 3
#define __GNU_MP_VERSION_PATCHLEVEL 0
/* Downstream interoperability (C/C++ build probes): numeric release version macro. */
#define __GNU_MP_RELEASE ((__GNU_MP_VERSION * 10000) + (__GNU_MP_VERSION_MINOR * 100) + __GNU_MP_VERSION_PATCHLEVEL)

/* lump implementation identity & package version (distinct from GMP 6.3.0 compat macros above). */
#define __LUMP__ 1
#define __LUMP_VERSION__ "0.1.0"
#define __LUMP_VERSION_MAJOR 0
#define __LUMP_VERSION_MINOR 1
#define __LUMP_VERSION_PATCH 0

#ifdef __cplusplus
#  define __GMP_PLUSPLUS__ 1
#endif

#ifndef __GMP_CC
#define __GMP_CC "cc"
#endif
#ifndef __GMP_CFLAGS
#define __GMP_CFLAGS "-O2"
#endif

/* Downstream interoperability (MPFR/MPC/FLINT): DLL import/export specifier macro.
 * Defaults to 0 (static / non-DLL); headers installed under `-Dlinkage=dynamic` on Windows
 * set `__GMP_LIBGMP_DLL` to 1, or consumers may pass `-D__GMP_LIBGMP_DLL=1`.
 */
#ifndef __GMP_LIBGMP_DLL
#  define __GMP_LIBGMP_DLL 0
#endif

#if defined(_WIN32) || defined(__CYGWIN__)
#  if defined(__LUMP_BUILDING_DLL)
#    define __GMP_DECLSPEC __declspec(dllexport)
#  elif __GMP_LIBGMP_DLL
#    define __GMP_DECLSPEC __declspec(dllimport)
#  else
#    define __GMP_DECLSPEC
#  endif
#else
#  define __GMP_DECLSPEC
#endif

#include <limits.h>
#include <stddef.h>
#include <stdint.h>

/* Downstream interoperability (MPFR/MPC): expose FILE* and va_list APIs when
 * <stdio.h> / <stdarg.h> were included before <gmp.h> (ISO C requires EOF
 * and va_start to be defined as macros).
 */
#if !defined(_GMP_H_HAVE_FILE) && defined(EOF)
#  define _GMP_H_HAVE_FILE 1
#endif

#if !defined(_GMP_H_HAVE_VA_LIST) && defined(va_start)
#  define _GMP_H_HAVE_VA_LIST 1
#endif

/* Compile-time platform guards: lump supports 64-bit little-endian targets
 * (LP64 Unix and LLP64 64-bit Windows) plus wasm32 (little-endian with native 64-bit limbs).
 * Reject other 32-bit, ILP64/non-32-bit-int, and big-endian targets loudly.
 */
#if !defined(__wasm32__) && ( \
    (defined(__SIZEOF_POINTER__) && __SIZEOF_POINTER__ != 8) || \
    (defined(UINTPTR_MAX) && UINTPTR_MAX != 0xffffffffffffffffULL) || \
    (!defined(__SIZEOF_POINTER__) && !defined(UINTPTR_MAX) && !defined(__LP64__) && !defined(_WIN64) && !defined(__LLP64__)))
#  error "lump requires a 64-bit target (LP64 or LLP64) or wasm32"
#endif

#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__)
#  if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#    error "lump requires a little-endian target"
#  endif
#elif defined(__BIG_ENDIAN__) || defined(__ARMEB__) || defined(__THUMBEB__) || \
      defined(__AARCH64EB__) || defined(_MIPSEB) || defined(__MIPSEB) || defined(__MIPSEB__)
#  error "lump requires a little-endian target"
#elif !defined(_WIN64) && !defined(_M_X64) && !defined(_M_AMD64) && !defined(_M_ARM64)
#  error "lump cannot verify little-endian byte order on this compiler/target"
#endif

#if !defined(UINT_MAX) || UINT_MAX != 0xffffffffU
#  error "lump requires 32-bit int (__mpz_struct ABI layout)"
#endif

/* ABI types and integer limb width:
 * - On LP64 platforms (`ULONG_MAX == 0xffffffffffffffffUL`), limbs use `unsigned long`.
 * - On LLP64 platforms (`_WIN64` / `__LLP64__`, 64-bit pointer with 32-bit `long` and
 *   64-bit `unsigned long long`), defines `_LONG_LONG_LIMB 1` and uses `unsigned long long`.
 * - `mp_bitcnt_t` / `mp_size_t` / `mp_exp_t` match standard `unsigned long` / `long` widths
 *   expected by GMP C ABI consumers.
 */
#if (defined(__LP64__) || (defined(ULONG_MAX) && ULONG_MAX == 0xffffffffffffffffUL)) && \
    !defined(_WIN64) && !defined(__LLP64__)
typedef unsigned long mp_limb_t;
typedef long mp_limb_signed_t;
#elif (defined(_WIN64) || defined(__LLP64__)) && \
      defined(ULONG_MAX) && ULONG_MAX == 0xffffffffUL && \
      defined(ULLONG_MAX) && ULLONG_MAX == 0xffffffffffffffffULL && \
      (!defined(__SIZEOF_POINTER__) || __SIZEOF_POINTER__ == 8) && \
      (!defined(UINTPTR_MAX) || UINTPTR_MAX == 0xffffffffffffffffULL)
/* Downstream interoperability (MPFR/FLINT): LLP64 long-long limb indicator. */
#  define _LONG_LONG_LIMB 1
typedef unsigned long long mp_limb_t;
typedef long long mp_limb_signed_t;
#elif defined(ULONG_MAX) && ULONG_MAX == 0xffffffffUL && \
      defined(ULLONG_MAX) && ULLONG_MAX == 0xffffffffffffffffULL && \
      ((defined(__SIZEOF_POINTER__) && __SIZEOF_POINTER__ == 8) || \
       (defined(UINTPTR_MAX) && UINTPTR_MAX == 0xffffffffffffffffULL))
#  define _LONG_LONG_LIMB 1
typedef unsigned long long mp_limb_t;
typedef long long mp_limb_signed_t;
#elif defined(__wasm32__) && \
      defined(ULONG_MAX) && ULONG_MAX == 0xffffffffUL && \
      defined(ULLONG_MAX) && ULLONG_MAX == 0xffffffffffffffffULL
#  define _LONG_LONG_LIMB 1
typedef unsigned long long mp_limb_t;
typedef long long mp_limb_signed_t;
#else
#  error "lump requires a 64-bit LP64 or LLP64 data model (or wasm32)"
#endif

typedef unsigned long mp_bitcnt_t;
typedef long mp_size_t;
typedef long mp_exp_t;

typedef mp_limb_t *mp_ptr;
typedef const mp_limb_t *mp_srcptr;

#define GMP_LIMB_BITS 64
#define GMP_NAIL_BITS 0
#define GMP_NUMB_BITS (GMP_LIMB_BITS - GMP_NAIL_BITS)
#define GMP_NUMB_MASK (~((mp_limb_t)0) >> GMP_NAIL_BITS)
#define GMP_NUMB_MAX GMP_NUMB_MASK
#define GMP_NAIL_MASK (~GMP_NUMB_MASK)

/* Internal inline helper selection (`-D__GMP_NO_INLINE` forces outline library calls). */
#if !defined(__GMP_NO_INLINE)
#  if defined(__cplusplus)
#    define __GMP_HAVE_INLINE 1
#    define __GMP_INLINE static inline
#  elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 199901L
#    define __GMP_HAVE_INLINE 1
#    define __GMP_INLINE static inline
#  elif defined(__GNUC__) || defined(__clang__)
#    define __GMP_HAVE_INLINE 1
#    define __GMP_INLINE static __inline__
#  elif defined(_MSC_VER)
#    define __GMP_HAVE_INLINE 1
#    define __GMP_INLINE static __inline
#  else
#    define __GMP_HAVE_INLINE 0
#  endif
#else
#  define __GMP_HAVE_INLINE 0
#endif

/* Arbitrary-precision signed integer (`mpz_t`):
 * - Value equals `sgn(_mp_size) * sum_{i=0}^{|_mp_size|-1} _mp_d[i] * 2^(64*i)` (LSW-first).
 * - Canonical invariants: zero has `_mp_size == 0` (never `-0`); non-zero has `_mp_d[|_mp_size|-1] != 0`.
 * - `_mp_alloc == 0` marks either lazy unallocated zero (`_mp_d == NULL`) or read-only
 *   external storage from `MPZ_ROINIT_N` / `mpz_roinit_n` (copy-on-write promoted if written).
 */
typedef struct {
    int _mp_alloc;
    int _mp_size;
    mp_limb_t *_mp_d;
} __mpz_struct;

typedef __mpz_struct mpz_t[1];
typedef __mpz_struct *mpz_ptr;
typedef const __mpz_struct *mpz_srcptr;

/* Static initializer for a read-only stack/global `mpz_t` borrowing `xp[0..|xs|]` (`_mp_alloc = 0`).
 * Caller owns `xp` (`xs` may be negative for negative values; top limb of `xp` must be non-zero
 * unless `xs == 0`) and must NOT pass the resulting object to `mpz_clear` unless mutated first.
 */
#define MPZ_ROINIT_N(xp, xs) {{ 0, (xs), (xp) }}

/* Arbitrary-precision rational (`mpq_t`): `_mp_num / _mp_den`.
 * Canonical invariants required by arithmetic and comparisons: `_mp_den > 0`,
 * `gcd(|_mp_num|, _mp_den) == 1`, and zero represented uniquely as `0 / 1`.
 */
typedef struct {
    __mpz_struct _mp_num;
    __mpz_struct _mp_den;
} __mpq_struct;

typedef __mpq_struct mpq_t[1];
typedef __mpq_struct *mpq_ptr;
typedef const __mpq_struct *mpq_srcptr;

#define mpq_numref(Q) (&((Q)->_mp_num))
#define mpq_denref(Q) (&((Q)->_mp_den))

/* Arbitrary-precision floating-point (`mpf_t`):
 * - Value equals `sgn(_mp_size) * sum_{i=0}^{|_mp_size|-1} _mp_d[i] * 2^(64*(i + _mp_exp - |_mp_size|))`.
 * - Zero is uniquely `_mp_size == 0, _mp_exp == 0`; non-zero has `_mp_d[|_mp_size|-1] != 0`
 *   and trailing zero limbs stripped (`_mp_d[0] != 0`).
 * - Physical buffer capacity is `_mp_prec + 1` limbs (`_mp_prec >= 2`).
 */
typedef struct {
    int _mp_prec;
    int _mp_size;
    mp_exp_t _mp_exp;
    mp_limb_t *_mp_d;
} __mpf_struct;

typedef __mpf_struct mpf_t[1];
typedef __mpf_struct *mpf_ptr;
typedef const __mpf_struct *mpf_srcptr;

/* ABI-compatible opaque storage for gmp_randstate_t (32 bytes on LP64/LLP64;
 * fields are private to lump).
 */
typedef struct {
    void *_mp_state;
    uintptr_t _mp_reserved[3];
} __gmp_randstate_struct;

typedef __gmp_randstate_struct gmp_randstate_t[1];
typedef __gmp_randstate_struct *gmp_randstate_ptr;
typedef const __gmp_randstate_struct *gmp_randstate_srcptr;

#ifdef __cplusplus
extern "C" {
#endif

extern __GMP_DECLSPEC const int mp_bits_per_limb;
extern __GMP_DECLSPEC const char * const gmp_version;

/* Memory management:
 * Custom allocators apply to all library limb/state allocations as well as heap-allocated
 * strings returned by `mp*_get_str(NULL, ...)` and `gmp_asprintf`. When replacing hooks via
 * `mp_set_memory_functions`, note that `realloc_func(ptr, old_size, new_size)` and
 * `free_func(ptr, size)` receive exact previously requested byte counts, and changing
 * allocators while live objects exist makes subsequent clears use the new `free_func`.
 */
__GMP_DECLSPEC void mp_set_memory_functions(
    void *(*alloc_func_ptr)(size_t),
    void *(*realloc_func_ptr)(void *, size_t, size_t),
    void (*free_func_ptr)(void *, size_t));

__GMP_DECLSPEC void mp_get_memory_functions(
    void *(**alloc_func_ptr)(size_t),
    void *(**realloc_func_ptr)(void *, size_t, size_t),
    void (**free_func_ptr)(void *, size_t));

/* Low-level mpn arithmetic (unsigned LSW-first `mp_limb_t` arrays):
 * - Addition/subtraction (`mpn_add`, `mpn_sub`) and `mpn_mul` require `s1n >= s2n`
 *   (and `mpn_tdiv_qr` requires `nn >= dn >= 1`, `dp[dn-1] != 0`, `qxn == 0`).
 * - Output buffers of `mpn_mul*`/`mpn_sqr`/`mpn_tdiv_qr`/`mpn_gcd*` must not partially overlap
 *   inputs; linear ops allow exact `rp == s1p`; `mpn_lshift`/`mpn_copyd` allow `rp >= sp`,
 *   while `mpn_rshift`/`mpn_copyi` allow `rp <= sp`.
 * - **`mpn_gcd` and `mpn_gcdext` destroy (clobber) both input arrays in place.**
 * - **`mpn_get_str` destroys `s1p` in place** for non-power-of-two bases and emits raw
 *   byte digit values `0 .. base-1` (NOT ASCII); `mpn_set_str` likewise expects raw `0 .. base-1`.
 * - `mpn_scan0` / `mpn_scan1` have no length parameter and require a matching sentinel bit in memory.
 */
__GMP_DECLSPEC mp_limb_t mpn_add_n(mp_ptr rp, mp_srcptr s1p, mp_srcptr s2p, mp_size_t n);
__GMP_DECLSPEC mp_limb_t mpn_add_1(mp_ptr rp, mp_srcptr s1p, mp_size_t n, mp_limb_t s2limb);
__GMP_DECLSPEC mp_limb_t mpn_add(mp_ptr rp, mp_srcptr s1p, mp_size_t s1n, mp_srcptr s2p, mp_size_t s2n);

__GMP_DECLSPEC mp_limb_t mpn_sub_n(mp_ptr rp, mp_srcptr s1p, mp_srcptr s2p, mp_size_t n);
__GMP_DECLSPEC mp_limb_t mpn_sub_1(mp_ptr rp, mp_srcptr s1p, mp_size_t n, mp_limb_t s2limb);
__GMP_DECLSPEC mp_limb_t mpn_sub(mp_ptr rp, mp_srcptr s1p, mp_size_t s1n, mp_srcptr s2p, mp_size_t s2n);
__GMP_DECLSPEC mp_limb_t mpn_neg(mp_ptr rp, mp_srcptr sp, mp_size_t n);

__GMP_DECLSPEC mp_limb_t mpn_mul_1(mp_ptr rp, mp_srcptr s1p, mp_size_t n, mp_limb_t s2limb);
__GMP_DECLSPEC mp_limb_t mpn_addmul_1(mp_ptr rp, mp_srcptr s1p, mp_size_t n, mp_limb_t s2limb);
__GMP_DECLSPEC mp_limb_t mpn_submul_1(mp_ptr rp, mp_srcptr s1p, mp_size_t n, mp_limb_t s2limb);
__GMP_DECLSPEC void mpn_mul_n(mp_ptr rp, mp_srcptr s1p, mp_srcptr s2p, mp_size_t n);
__GMP_DECLSPEC mp_limb_t mpn_mul(mp_ptr rp, mp_srcptr s1p, mp_size_t s1n, mp_srcptr s2p, mp_size_t s2n);
__GMP_DECLSPEC void mpn_sqr(mp_ptr rp, mp_srcptr s1p, mp_size_t n);

__GMP_DECLSPEC void mpn_tdiv_qr(mp_ptr qp, mp_ptr rp, mp_size_t qxn, mp_srcptr np, mp_size_t nn, mp_srcptr dp, mp_size_t dn);
__GMP_DECLSPEC mp_limb_t mpn_divrem(mp_ptr r1p, mp_size_t qxn, mp_ptr rs2p, mp_size_t rs2n, mp_srcptr s3p, mp_size_t s3n);
#define mpn_divmod(qp, np, nn, dp, dn) mpn_divrem(qp, 0, np, nn, dp, dn)
__GMP_DECLSPEC mp_limb_t mpn_divrem_1(mp_ptr r1p, mp_size_t qxn, mp_srcptr s2p, mp_size_t s2n, mp_limb_t s3limb);
__GMP_DECLSPEC mp_limb_t mpn_divmod_1(mp_ptr r1p, mp_srcptr s2p, mp_size_t s2n, mp_limb_t s3limb);
__GMP_DECLSPEC mp_limb_t mpn_mod_1(mp_srcptr s1p, mp_size_t s1n, mp_limb_t s2limb);
__GMP_DECLSPEC mp_limb_t mpn_divexact_by3(mp_ptr rp, mp_srcptr sp, mp_size_t n);
__GMP_DECLSPEC mp_limb_t mpn_divexact_by3c(mp_ptr rp, mp_srcptr sp, mp_size_t n, mp_limb_t c);

/* Shifts, comparisons, copy, bitwise, bit scanning */
__GMP_DECLSPEC mp_limb_t mpn_lshift(mp_ptr rp, mp_srcptr sp, mp_size_t n, unsigned int count);
__GMP_DECLSPEC mp_limb_t mpn_rshift(mp_ptr rp, mp_srcptr sp, mp_size_t n, unsigned int count);

__GMP_DECLSPEC int mpn_cmp(mp_srcptr s1p, mp_srcptr s2p, mp_size_t n);
#if __GMP_HAVE_INLINE
__GMP_INLINE int mpn_zero_p(mp_srcptr sp, mp_size_t n) {
    mp_size_t i;
    for (i = 0; i < n; i++) {
        if (sp[i] != 0) return 0;
    }
    return 1;
}
#else
__GMP_DECLSPEC int mpn_zero_p(mp_srcptr sp, mp_size_t n);
#endif
__GMP_DECLSPEC void mpn_copyi(mp_ptr d, mp_srcptr s, mp_size_t n);
__GMP_DECLSPEC void mpn_copyd(mp_ptr d, mp_srcptr s, mp_size_t n);
__GMP_DECLSPEC void mpn_zero(mp_ptr rp, mp_size_t n);

__GMP_DECLSPEC void mpn_com(mp_ptr rp, mp_srcptr sp, mp_size_t n);
__GMP_DECLSPEC void mpn_and_n(mp_ptr rp, mp_srcptr s1p, mp_srcptr s2p, mp_size_t n);
__GMP_DECLSPEC void mpn_andn_n(mp_ptr rp, mp_srcptr s1p, mp_srcptr s2p, mp_size_t n);
__GMP_DECLSPEC void mpn_nand_n(mp_ptr rp, mp_srcptr s1p, mp_srcptr s2p, mp_size_t n);
__GMP_DECLSPEC void mpn_ior_n(mp_ptr rp, mp_srcptr s1p, mp_srcptr s2p, mp_size_t n);
__GMP_DECLSPEC void mpn_iorn_n(mp_ptr rp, mp_srcptr s1p, mp_srcptr s2p, mp_size_t n);
__GMP_DECLSPEC void mpn_nior_n(mp_ptr rp, mp_srcptr s1p, mp_srcptr s2p, mp_size_t n);
__GMP_DECLSPEC void mpn_xor_n(mp_ptr rp, mp_srcptr s1p, mp_srcptr s2p, mp_size_t n);
__GMP_DECLSPEC void mpn_xnor_n(mp_ptr rp, mp_srcptr s1p, mp_srcptr s2p, mp_size_t n);

__GMP_DECLSPEC mp_bitcnt_t mpn_popcount(mp_srcptr s1p, mp_size_t n);
__GMP_DECLSPEC mp_bitcnt_t mpn_hamdist(mp_srcptr s1p, mp_srcptr s2p, mp_size_t n);
__GMP_DECLSPEC mp_bitcnt_t mpn_scan0(mp_srcptr s1p, mp_bitcnt_t bit);
__GMP_DECLSPEC mp_bitcnt_t mpn_scan1(mp_srcptr s1p, mp_bitcnt_t bit);

/* Roots and GCD */
__GMP_DECLSPEC mp_size_t mpn_sqrtrem(mp_ptr r1p, mp_ptr r2p, mp_srcptr sp, mp_size_t n);
__GMP_DECLSPEC int mpn_perfect_square_p(mp_srcptr s1p, mp_size_t n);

__GMP_DECLSPEC mp_limb_t mpn_gcd_1(mp_srcptr xp, mp_size_t xsize, mp_limb_t ylimb);
__GMP_DECLSPEC mp_size_t mpn_gcd(mp_ptr gp, mp_ptr xp, mp_size_t xsize, mp_ptr yp, mp_size_t ysize);
__GMP_DECLSPEC mp_size_t mpn_gcdext(mp_ptr gp, mp_ptr sp, mp_size_t *sn, mp_ptr up, mp_size_t un, mp_ptr vp, mp_size_t vn);

/* Base conversions */
__GMP_DECLSPEC size_t mpn_get_str(unsigned char *str, int base, mp_ptr s1p, mp_size_t s1n);
__GMP_DECLSPEC mp_size_t mpn_set_str(mp_ptr rp, const unsigned char *str, size_t strsize, int base);
__GMP_DECLSPEC size_t mpn_sizeinbase(mp_srcptr xp, mp_size_t n, int base);

/* Random (legacy mpn) */
__GMP_DECLSPEC void mpn_random(mp_ptr r1p, mp_size_t r1n);
__GMP_DECLSPEC void mpn_random2(mp_ptr r1p, mp_size_t r1n);

/* Side-channel silent / constant-time arithmetic:
 * Control flow, loop counts, and memory addresses depend ONLY on public limb sizes, bit bounds
 * (`enb`, `nbcnt`), and table size (`nents`), never on secret limb values or table index `which`.
 * Callers must pass scratch `tp` with capacity at least `mpn_sec_*_itch(...)` limbs
 * (no internal heap allocations are performed).
 * - `mpn_sec_div_qr` and `mpn_sec_div_r` overwrite `np[0..dn]` in place with the remainder.
 * - `mpn_sec_invert` clobbers (zeroes) `ap` in place and returns `1` iff invertible (`0` otherwise).
 * - Legacy `mpn_random` / `mpn_random2` use a non-cryptographic PRNG and are NOT side-channel silent.
 */
__GMP_DECLSPEC mp_limb_t mpn_cnd_add_n(mp_limb_t cnd, mp_ptr rp, mp_srcptr s1p, mp_srcptr s2p, mp_size_t n);
__GMP_DECLSPEC mp_limb_t mpn_cnd_sub_n(mp_limb_t cnd, mp_ptr rp, mp_srcptr s1p, mp_srcptr s2p, mp_size_t n);
__GMP_DECLSPEC void mpn_cnd_swap(mp_limb_t cnd, volatile mp_limb_t *ap, volatile mp_limb_t *bp, mp_size_t n);

__GMP_DECLSPEC mp_limb_t mpn_sec_add_1(mp_ptr rp, mp_srcptr ap, mp_size_t n, mp_limb_t b, mp_ptr tp);
__GMP_DECLSPEC mp_size_t mpn_sec_add_1_itch(mp_size_t n);
__GMP_DECLSPEC mp_limb_t mpn_sec_sub_1(mp_ptr rp, mp_srcptr ap, mp_size_t n, mp_limb_t b, mp_ptr tp);
__GMP_DECLSPEC mp_size_t mpn_sec_sub_1_itch(mp_size_t n);
__GMP_DECLSPEC void mpn_sec_mul(mp_ptr rp, mp_srcptr ap, mp_size_t an, mp_srcptr bp, mp_size_t bn, mp_ptr tp);
__GMP_DECLSPEC mp_size_t mpn_sec_mul_itch(mp_size_t an, mp_size_t bn);
__GMP_DECLSPEC void mpn_sec_sqr(mp_ptr rp, mp_srcptr ap, mp_size_t an, mp_ptr tp);
__GMP_DECLSPEC mp_size_t mpn_sec_sqr_itch(mp_size_t an);
__GMP_DECLSPEC mp_limb_t mpn_sec_div_qr(mp_ptr qp, mp_ptr np, mp_size_t nn, mp_srcptr dp, mp_size_t dn, mp_ptr tp);
__GMP_DECLSPEC mp_size_t mpn_sec_div_qr_itch(mp_size_t nn, mp_size_t dn);
__GMP_DECLSPEC void mpn_sec_div_r(mp_ptr np, mp_size_t nn, mp_srcptr dp, mp_size_t dn, mp_ptr tp);
__GMP_DECLSPEC mp_size_t mpn_sec_div_r_itch(mp_size_t nn, mp_size_t dn);
__GMP_DECLSPEC void mpn_sec_powm(mp_ptr rp, mp_srcptr bp, mp_size_t bn, mp_srcptr ep, mp_bitcnt_t enb, mp_srcptr mp, mp_size_t n, mp_ptr tp);
__GMP_DECLSPEC mp_size_t mpn_sec_powm_itch(mp_size_t bn, mp_bitcnt_t enb, mp_size_t n);
__GMP_DECLSPEC int mpn_sec_invert(mp_ptr vp, mp_ptr ap, mp_srcptr mp, mp_size_t n, mp_bitcnt_t nbcnt, mp_ptr tp);
__GMP_DECLSPEC mp_size_t mpn_sec_invert_itch(mp_size_t n);
__GMP_DECLSPEC void mpn_sec_tabselect(volatile mp_limb_t *rp, volatile const mp_limb_t *tab, mp_size_t n, mp_size_t nents, mp_size_t which);

/* Integer (mpz) initialization, clearing, reallocation:
 * - `mpz_inits` / `mpz_clears` take a NULL-terminated `mpz_ptr` variadic argument list.
 * - `mpz_roinit_n` sets up a read-only `mpz_t` view with `_mp_alloc = 0` (must not be cleared unless mutated).
 * - `mpz_realloc2` preserves value only if existing magnitude fits within `n` bits (else resets to `0`).
 */
__GMP_DECLSPEC void mpz_init(mpz_ptr x);
__GMP_DECLSPEC void mpz_inits(mpz_ptr x, ...);
__GMP_DECLSPEC void mpz_init2(mpz_ptr x, mp_bitcnt_t n);
__GMP_DECLSPEC void mpz_clear(mpz_ptr x);
__GMP_DECLSPEC void mpz_clears(mpz_ptr x, ...);
__GMP_DECLSPEC void mpz_realloc2(mpz_ptr x, mp_bitcnt_t n);
__GMP_DECLSPEC mpz_srcptr mpz_roinit_n(mpz_ptr x, mp_srcptr xp, mp_size_t xs);
__GMP_DECLSPEC void mpz_array_init(mpz_ptr integer_array, mp_size_t array_size, mp_size_t fixed_num_bits);

/* Integer assignment and combined init-set */
__GMP_DECLSPEC void mpz_set(mpz_ptr rop, mpz_srcptr op);
__GMP_DECLSPEC void mpz_set_ui(mpz_ptr rop, unsigned long int op);
__GMP_DECLSPEC void mpz_set_si(mpz_ptr rop, signed long int op);
__GMP_DECLSPEC void mpz_set_d(mpz_ptr rop, double op);
__GMP_DECLSPEC int mpz_set_str(mpz_ptr rop, const char *str, int base);
__GMP_DECLSPEC void mpz_swap(mpz_ptr rop1, mpz_ptr rop2);

__GMP_DECLSPEC void mpz_init_set(mpz_ptr rop, mpz_srcptr op);
__GMP_DECLSPEC void mpz_init_set_ui(mpz_ptr rop, unsigned long int op);
__GMP_DECLSPEC void mpz_init_set_si(mpz_ptr rop, signed long int op);
__GMP_DECLSPEC void mpz_init_set_d(mpz_ptr rop, double op);
__GMP_DECLSPEC int mpz_init_set_str(mpz_ptr rop, const char *str, int base);

/* Integer conversion */
#if __GMP_HAVE_INLINE
__GMP_INLINE unsigned long int mpz_get_ui(mpz_srcptr op) {
    return op->_mp_size == 0 ? 0UL : (unsigned long int)op->_mp_d[0];
}
#else
__GMP_DECLSPEC unsigned long int mpz_get_ui(mpz_srcptr op);
#endif
__GMP_DECLSPEC signed long int mpz_get_si(mpz_srcptr op);
__GMP_DECLSPEC double mpz_get_d(mpz_srcptr op);
__GMP_DECLSPEC double mpz_get_d_2exp(signed long int *exp, mpz_srcptr op);
__GMP_DECLSPEC char *mpz_get_str(char *str, int base, mpz_srcptr op);

/* Integer inspection, fits, and direct limb access (`mpz_limbs_*`):
 * - `mpz_limbs_read` returns a readable non-null pointer (`&dummy_zero_limb` when zero).
 * - `mpz_limbs_write(x, n)` / `mpz_limbs_modify(x, n)` return writable storage for `n` limbs;
 *   caller MUST call `mpz_limbs_finish(x, s)` afterward to normalize `_mp_size` (`s` signed).
 */
#if __GMP_HAVE_INLINE
__GMP_INLINE int mpz_fits_ulong_p(mpz_srcptr op) {
    int s = op->_mp_size;
    if (s < 0 || s > 1) return 0;
    if (s == 0) return 1;
#if ULONG_MAX == 0xffffffffffffffffUL
    return 1;
#else
    return op->_mp_d[0] <= (mp_limb_t)ULONG_MAX;
#endif
}
__GMP_INLINE int mpz_fits_slong_p(mpz_srcptr op) {
    int s = op->_mp_size;
    if (s == 0) return 1;
    if (s == 1) return op->_mp_d[0] <= (mp_limb_t)LONG_MAX;
    if (s == -1) return op->_mp_d[0] <= (mp_limb_t)LONG_MAX + 1;
    return 0;
}
__GMP_INLINE int mpz_fits_uint_p(mpz_srcptr op) {
    int s = op->_mp_size;
    if (s < 0 || s > 1) return 0;
    return s == 0 || op->_mp_d[0] <= (mp_limb_t)UINT_MAX;
}
__GMP_INLINE int mpz_fits_sint_p(mpz_srcptr op) {
    int s = op->_mp_size;
    if (s == 0) return 1;
    if (s == 1) return op->_mp_d[0] <= (mp_limb_t)INT_MAX;
    if (s == -1) return op->_mp_d[0] <= (mp_limb_t)INT_MAX + 1;
    return 0;
}
__GMP_INLINE int mpz_fits_ushort_p(mpz_srcptr op) {
    int s = op->_mp_size;
    if (s < 0 || s > 1) return 0;
    return s == 0 || op->_mp_d[0] <= (mp_limb_t)USHRT_MAX;
}
__GMP_INLINE int mpz_fits_sshort_p(mpz_srcptr op) {
    int s = op->_mp_size;
    if (s == 0) return 1;
    if (s == 1) return op->_mp_d[0] <= (mp_limb_t)SHRT_MAX;
    if (s == -1) return op->_mp_d[0] <= (mp_limb_t)SHRT_MAX + 1;
    return 0;
}
__GMP_INLINE int mpz_odd_p(mpz_srcptr op) {
    return op->_mp_size != 0 && (op->_mp_d[0] & 1) != 0;
}
__GMP_INLINE int mpz_even_p(mpz_srcptr op) {
    return !mpz_odd_p(op);
}
__GMP_INLINE size_t mpz_size(mpz_srcptr op) {
    int s = op->_mp_size;
    return (size_t)(s < 0 ? (0U - (unsigned int)s) : (unsigned int)s);
}
__GMP_INLINE mp_limb_t mpz_getlimbn(mpz_srcptr op, mp_size_t n) {
    if (n < 0) return 0;
    return (size_t)n < mpz_size(op) ? op->_mp_d[n] : (mp_limb_t)0;
}
#else
__GMP_DECLSPEC int mpz_fits_ulong_p(mpz_srcptr op);
__GMP_DECLSPEC int mpz_fits_slong_p(mpz_srcptr op);
__GMP_DECLSPEC int mpz_fits_uint_p(mpz_srcptr op);
__GMP_DECLSPEC int mpz_fits_sint_p(mpz_srcptr op);
__GMP_DECLSPEC int mpz_fits_ushort_p(mpz_srcptr op);
__GMP_DECLSPEC int mpz_fits_sshort_p(mpz_srcptr op);
__GMP_DECLSPEC int mpz_odd_p(mpz_srcptr op);
__GMP_DECLSPEC int mpz_even_p(mpz_srcptr op);
__GMP_DECLSPEC size_t mpz_size(mpz_srcptr op);
__GMP_DECLSPEC mp_limb_t mpz_getlimbn(mpz_srcptr op, mp_size_t n);
#endif
__GMP_DECLSPEC size_t mpz_sizeinbase(mpz_srcptr op, int base);
__GMP_DECLSPEC mp_srcptr mpz_limbs_read(mpz_srcptr x);
__GMP_DECLSPEC mp_ptr mpz_limbs_write(mpz_ptr x, mp_size_t n);
__GMP_DECLSPEC mp_ptr mpz_limbs_modify(mpz_ptr x, mp_size_t n);
__GMP_DECLSPEC void mpz_limbs_finish(mpz_ptr x, mp_size_t s);

/* Integer arithmetic and comparison */
__GMP_DECLSPEC void mpz_add(mpz_ptr rop, mpz_srcptr op1, mpz_srcptr op2);
__GMP_DECLSPEC void mpz_add_ui(mpz_ptr rop, mpz_srcptr op1, unsigned long int op2);
__GMP_DECLSPEC void mpz_sub(mpz_ptr rop, mpz_srcptr op1, mpz_srcptr op2);
__GMP_DECLSPEC void mpz_sub_ui(mpz_ptr rop, mpz_srcptr op1, unsigned long int op2);
__GMP_DECLSPEC void mpz_ui_sub(mpz_ptr rop, unsigned long int op1, mpz_srcptr op2);
__GMP_DECLSPEC void mpz_mul(mpz_ptr rop, mpz_srcptr op1, mpz_srcptr op2);
__GMP_DECLSPEC void mpz_mul_si(mpz_ptr rop, mpz_srcptr op1, long int op2);
__GMP_DECLSPEC void mpz_mul_ui(mpz_ptr rop, mpz_srcptr op1, unsigned long int op2);
__GMP_DECLSPEC void mpz_addmul(mpz_ptr rop, mpz_srcptr op1, mpz_srcptr op2);
__GMP_DECLSPEC void mpz_addmul_ui(mpz_ptr rop, mpz_srcptr op1, unsigned long int op2);
__GMP_DECLSPEC void mpz_submul(mpz_ptr rop, mpz_srcptr op1, mpz_srcptr op2);
__GMP_DECLSPEC void mpz_submul_ui(mpz_ptr rop, mpz_srcptr op1, unsigned long int op2);
__GMP_DECLSPEC void mpz_mul_2exp(mpz_ptr rop, mpz_srcptr op1, mp_bitcnt_t op2);
__GMP_DECLSPEC void mpz_neg(mpz_ptr rop, mpz_srcptr op);
__GMP_DECLSPEC void mpz_abs(mpz_ptr rop, mpz_srcptr op);

__GMP_DECLSPEC int mpz_cmp(mpz_srcptr op1, mpz_srcptr op2);
__GMP_DECLSPEC int mpz_cmp_d(mpz_srcptr op1, double op2);
__GMP_DECLSPEC int mpz_cmp_si(mpz_srcptr op1, signed long int op2);
__GMP_DECLSPEC int mpz_cmp_ui(mpz_srcptr op1, unsigned long int op2);
__GMP_DECLSPEC int mpz_cmpabs(mpz_srcptr op1, mpz_srcptr op2);
__GMP_DECLSPEC int mpz_cmpabs_d(mpz_srcptr op1, double op2);
__GMP_DECLSPEC int mpz_cmpabs_ui(mpz_srcptr op1, unsigned long int op2);
#if __GMP_HAVE_INLINE
__GMP_INLINE int mpz_sgn(mpz_srcptr op) {
    return op->_mp_size < 0 ? -1 : (op->_mp_size > 0 ? 1 : 0);
}
#else
__GMP_DECLSPEC int mpz_sgn(mpz_srcptr op);
#endif

/* Integer division:
 * - `tdiv_*`: truncates quotient toward 0; remainder has sign of numerator `n` (or 0).
 * - `fdiv_*`: floors quotient toward -inf; remainder has sign of divisor `d` (or 0).
 * - `cdiv_*`: ceils quotient toward +inf; remainder has opposite sign to divisor `d` (or 0).
 * - Note: all `*_ui` variants return the unsigned remainder magnitude `|r|`, while `mpz_mod` ignores sign of `d`.
 * - `mpz_divexact*` assumes exact divisibility `d | n` (undefined if not divisible).
 */
__GMP_DECLSPEC void mpz_tdiv_q(mpz_ptr q, mpz_srcptr n, mpz_srcptr d);
__GMP_DECLSPEC void mpz_tdiv_r(mpz_ptr r, mpz_srcptr n, mpz_srcptr d);
__GMP_DECLSPEC void mpz_tdiv_qr(mpz_ptr q, mpz_ptr r, mpz_srcptr n, mpz_srcptr d);
__GMP_DECLSPEC unsigned long int mpz_tdiv_q_ui(mpz_ptr q, mpz_srcptr n, unsigned long int d);
__GMP_DECLSPEC unsigned long int mpz_tdiv_r_ui(mpz_ptr r, mpz_srcptr n, unsigned long int d);
__GMP_DECLSPEC unsigned long int mpz_tdiv_qr_ui(mpz_ptr q, mpz_ptr r, mpz_srcptr n, unsigned long int d);
__GMP_DECLSPEC unsigned long int mpz_tdiv_ui(mpz_srcptr n, unsigned long int d);
__GMP_DECLSPEC void mpz_tdiv_q_2exp(mpz_ptr q, mpz_srcptr n, mp_bitcnt_t b);
__GMP_DECLSPEC void mpz_tdiv_r_2exp(mpz_ptr r, mpz_srcptr n, mp_bitcnt_t b);

__GMP_DECLSPEC void mpz_fdiv_q(mpz_ptr q, mpz_srcptr n, mpz_srcptr d);
__GMP_DECLSPEC void mpz_fdiv_r(mpz_ptr r, mpz_srcptr n, mpz_srcptr d);
__GMP_DECLSPEC void mpz_fdiv_qr(mpz_ptr q, mpz_ptr r, mpz_srcptr n, mpz_srcptr d);
__GMP_DECLSPEC unsigned long int mpz_fdiv_q_ui(mpz_ptr q, mpz_srcptr n, unsigned long int d);
__GMP_DECLSPEC unsigned long int mpz_fdiv_r_ui(mpz_ptr r, mpz_srcptr n, unsigned long int d);
__GMP_DECLSPEC unsigned long int mpz_fdiv_qr_ui(mpz_ptr q, mpz_ptr r, mpz_srcptr n, unsigned long int d);
__GMP_DECLSPEC unsigned long int mpz_fdiv_ui(mpz_srcptr n, unsigned long int d);
__GMP_DECLSPEC void mpz_fdiv_q_2exp(mpz_ptr q, mpz_srcptr n, mp_bitcnt_t b);
__GMP_DECLSPEC void mpz_fdiv_r_2exp(mpz_ptr r, mpz_srcptr n, mp_bitcnt_t b);

__GMP_DECLSPEC void mpz_cdiv_q(mpz_ptr q, mpz_srcptr n, mpz_srcptr d);
__GMP_DECLSPEC void mpz_cdiv_r(mpz_ptr r, mpz_srcptr n, mpz_srcptr d);
__GMP_DECLSPEC void mpz_cdiv_qr(mpz_ptr q, mpz_ptr r, mpz_srcptr n, mpz_srcptr d);
__GMP_DECLSPEC unsigned long int mpz_cdiv_q_ui(mpz_ptr q, mpz_srcptr n, unsigned long int d);
__GMP_DECLSPEC unsigned long int mpz_cdiv_r_ui(mpz_ptr r, mpz_srcptr n, unsigned long int d);
__GMP_DECLSPEC unsigned long int mpz_cdiv_qr_ui(mpz_ptr q, mpz_ptr r, mpz_srcptr n, unsigned long int d);
__GMP_DECLSPEC unsigned long int mpz_cdiv_ui(mpz_srcptr n, unsigned long int d);
__GMP_DECLSPEC void mpz_cdiv_q_2exp(mpz_ptr q, mpz_srcptr n, mp_bitcnt_t b);
__GMP_DECLSPEC void mpz_cdiv_r_2exp(mpz_ptr r, mpz_srcptr n, mp_bitcnt_t b);

__GMP_DECLSPEC void mpz_mod(mpz_ptr r, mpz_srcptr n, mpz_srcptr d);
__GMP_DECLSPEC unsigned long int mpz_mod_ui(mpz_ptr r, mpz_srcptr n, unsigned long int d);
__GMP_DECLSPEC void mpz_divexact(mpz_ptr q, mpz_srcptr n, mpz_srcptr d);
__GMP_DECLSPEC void mpz_divexact_ui(mpz_ptr q, mpz_srcptr n, unsigned long d);
__GMP_DECLSPEC int mpz_divisible_p(mpz_srcptr n, mpz_srcptr d);
__GMP_DECLSPEC int mpz_divisible_ui_p(mpz_srcptr n, unsigned long d);
__GMP_DECLSPEC int mpz_divisible_2exp_p(mpz_srcptr n, mp_bitcnt_t b);
__GMP_DECLSPEC int mpz_congruent_p(mpz_srcptr n, mpz_srcptr c, mpz_srcptr d);
__GMP_DECLSPEC int mpz_congruent_ui_p(mpz_srcptr n, unsigned long c, unsigned long d);
__GMP_DECLSPEC int mpz_congruent_2exp_p(mpz_srcptr n, mpz_srcptr c, mp_bitcnt_t b);

/* Integer powers, constant-time `powm_sec`, and roots:
 * - `mpz_powm_sec` requires `exp > 0` and positive odd `mod`; uses full allocated exponent limbs,
 *   uniform base reduction, and branchless normalization so leading zero limbs of `exp` and
 *   sign/zero of `base` never leak.
 */
__GMP_DECLSPEC void mpz_powm(mpz_ptr rop, mpz_srcptr base, mpz_srcptr exp, mpz_srcptr mod);
__GMP_DECLSPEC void mpz_powm_ui(mpz_ptr rop, mpz_srcptr base, unsigned long int exp, mpz_srcptr mod);
__GMP_DECLSPEC void mpz_powm_sec(mpz_ptr rop, mpz_srcptr base, mpz_srcptr exp, mpz_srcptr mod);
__GMP_DECLSPEC void mpz_pow_ui(mpz_ptr rop, mpz_srcptr base, unsigned long int exp);
__GMP_DECLSPEC void mpz_ui_pow_ui(mpz_ptr rop, unsigned long int base, unsigned long int exp);

__GMP_DECLSPEC int mpz_root(mpz_ptr rop, mpz_srcptr op, unsigned long int n);
__GMP_DECLSPEC void mpz_rootrem(mpz_ptr root, mpz_ptr rem, mpz_srcptr u, unsigned long int n);
__GMP_DECLSPEC void mpz_sqrt(mpz_ptr rop, mpz_srcptr op);
__GMP_DECLSPEC void mpz_sqrtrem(mpz_ptr rop1, mpz_ptr rop2, mpz_srcptr op);
__GMP_DECLSPEC int mpz_perfect_power_p(mpz_srcptr op);
__GMP_DECLSPEC int mpz_perfect_square_p(mpz_srcptr op);

/* Number theoretic functions:
 * - `mpz_probab_prime_p` returns `2` (definitely prime), `1` (probably prime via Baillie-PSW
 *   + Miller-Rabin rounds), or `0` (composite).
 */
__GMP_DECLSPEC int mpz_probab_prime_p(mpz_srcptr n, int reps);
__GMP_DECLSPEC void mpz_nextprime(mpz_ptr rop, mpz_srcptr op);
__GMP_DECLSPEC int mpz_prevprime(mpz_ptr rop, mpz_srcptr op);

__GMP_DECLSPEC void mpz_gcd(mpz_ptr rop, mpz_srcptr op1, mpz_srcptr op2);
__GMP_DECLSPEC unsigned long int mpz_gcd_ui(mpz_ptr rop, mpz_srcptr op1, unsigned long int op2);
__GMP_DECLSPEC void mpz_gcdext(mpz_ptr g, mpz_ptr s, mpz_ptr t, mpz_srcptr a, mpz_srcptr b);
__GMP_DECLSPEC void mpz_lcm(mpz_ptr rop, mpz_srcptr op1, mpz_srcptr op2);
__GMP_DECLSPEC void mpz_lcm_ui(mpz_ptr rop, mpz_srcptr op1, unsigned long op2);
__GMP_DECLSPEC int mpz_invert(mpz_ptr rop, mpz_srcptr op1, mpz_srcptr op2);
__GMP_DECLSPEC int mpz_jacobi(mpz_srcptr a, mpz_srcptr b);
__GMP_DECLSPEC int mpz_legendre(mpz_srcptr a, mpz_srcptr p);
__GMP_DECLSPEC int mpz_kronecker(mpz_srcptr a, mpz_srcptr b);
__GMP_DECLSPEC int mpz_kronecker_si(mpz_srcptr a, long b);
__GMP_DECLSPEC int mpz_kronecker_ui(mpz_srcptr a, unsigned long b);
__GMP_DECLSPEC int mpz_si_kronecker(long a, mpz_srcptr b);
__GMP_DECLSPEC int mpz_ui_kronecker(unsigned long a, mpz_srcptr b);
__GMP_DECLSPEC mp_bitcnt_t mpz_remove(mpz_ptr rop, mpz_srcptr op, mpz_srcptr f);

__GMP_DECLSPEC void mpz_fac_ui(mpz_ptr rop, unsigned long int n);
__GMP_DECLSPEC void mpz_2fac_ui(mpz_ptr rop, unsigned long int n);
__GMP_DECLSPEC void mpz_mfac_uiui(mpz_ptr rop, unsigned long int n, unsigned long int m);
__GMP_DECLSPEC void mpz_primorial_ui(mpz_ptr rop, unsigned long int n);
__GMP_DECLSPEC void mpz_bin_ui(mpz_ptr rop, mpz_srcptr n, unsigned long int k);
__GMP_DECLSPEC void mpz_bin_uiui(mpz_ptr rop, unsigned long int n, unsigned long int k);
__GMP_DECLSPEC void mpz_fib_ui(mpz_ptr fn, unsigned long int n);
__GMP_DECLSPEC void mpz_fib2_ui(mpz_ptr fn, mpz_ptr fnsub1, unsigned long int n);
__GMP_DECLSPEC void mpz_lucnum_ui(mpz_ptr ln, unsigned long int n);
__GMP_DECLSPEC void mpz_lucnum2_ui(mpz_ptr ln, mpz_ptr lnsub1, unsigned long int n);

/* Logical and bit manipulation (infinite two's-complement model):
 * Negative values behave as two's complement with infinitely many leading `1` bits.
 * `mpz_popcount`, `mpz_hamdist` (opposite signs), `mpz_scan0`, and `mpz_scan1` return
 * `~((mp_bitcnt_t)0)` when the result would be infinite / not found.
 */
__GMP_DECLSPEC void mpz_and(mpz_ptr rop, mpz_srcptr op1, mpz_srcptr op2);
__GMP_DECLSPEC void mpz_ior(mpz_ptr rop, mpz_srcptr op1, mpz_srcptr op2);
__GMP_DECLSPEC void mpz_xor(mpz_ptr rop, mpz_srcptr op1, mpz_srcptr op2);
__GMP_DECLSPEC void mpz_com(mpz_ptr rop, mpz_srcptr op);
__GMP_DECLSPEC mp_bitcnt_t mpz_popcount(mpz_srcptr op);
__GMP_DECLSPEC mp_bitcnt_t mpz_hamdist(mpz_srcptr op1, mpz_srcptr op2);
__GMP_DECLSPEC mp_bitcnt_t mpz_scan0(mpz_srcptr op, mp_bitcnt_t starting_bit);
__GMP_DECLSPEC mp_bitcnt_t mpz_scan1(mpz_srcptr op, mp_bitcnt_t starting_bit);
__GMP_DECLSPEC void mpz_setbit(mpz_ptr rop, mp_bitcnt_t bit_index);
__GMP_DECLSPEC void mpz_clrbit(mpz_ptr rop, mp_bitcnt_t bit_index);
__GMP_DECLSPEC void mpz_combit(mpz_ptr rop, mp_bitcnt_t bit_index);
__GMP_DECLSPEC int mpz_tstbit(mpz_srcptr op, mp_bitcnt_t bit_index);

/* Raw word-array import/export:
 * `order`: `1` = MSW-first words, `-1` = LSW-first; `endian`: `1` = BE, `-1` = LE, `0` = host;
 * `nails` = high unused/zeroed bits per `size`-byte word. If `mpz_export` receives `rop == NULL`
 * and `op != 0`, it allocates the output buffer via the active GMP allocator; if `op == 0`,
 * it sets `*countp = 0` and returns `rop` without allocating.
 */
__GMP_DECLSPEC void mpz_import(mpz_ptr rop, size_t count, int order, size_t size, int endian, size_t nails, const void *op);
__GMP_DECLSPEC void *mpz_export(void *rop, size_t *countp, int order, size_t size, int endian, size_t nails, mpz_srcptr op);

/* Stream I/O (declared when <stdio.h> has been included) */
#if defined(_GMP_H_HAVE_FILE)
__GMP_DECLSPEC size_t mpz_out_str(FILE *stream, int base, mpz_srcptr op);
__GMP_DECLSPEC size_t mpz_inp_str(mpz_ptr rop, FILE *stream, int base);
__GMP_DECLSPEC size_t mpz_out_raw(FILE *stream, mpz_srcptr op);
__GMP_DECLSPEC size_t mpz_inp_raw(mpz_ptr rop, FILE *stream);
#endif

/* Cross-type mpz conversions and random functions */
__GMP_DECLSPEC void mpz_set_q(mpz_ptr rop, mpq_srcptr op);
__GMP_DECLSPEC void mpz_set_f(mpz_ptr rop, mpf_srcptr op);
__GMP_DECLSPEC void mpz_urandomb(mpz_ptr rop, gmp_randstate_ptr state, mp_bitcnt_t n);
__GMP_DECLSPEC void mpz_urandomm(mpz_ptr rop, gmp_randstate_ptr state, mpz_srcptr n);
__GMP_DECLSPEC void mpz_rrandomb(mpz_ptr rop, gmp_randstate_ptr state, mp_bitcnt_t n);
__GMP_DECLSPEC void mpz_random(mpz_ptr rop, mp_size_t max_size);
__GMP_DECLSPEC void mpz_random2(mpz_ptr rop, mp_size_t max_size);

/* Rational (mpq) functions:
 * Note: `mpq_set_ui`, `mpq_set_si`, `mpq_set_str`, `mpq_set_num`, and `mpq_set_den` do NOT
 * canonicalize automatically; call `mpq_canonicalize` before arithmetic or comparison.
 * `mpq_inits` / `mpq_clears` take a NULL-terminated `mpq_ptr` variadic list.
 */
__GMP_DECLSPEC void mpq_init(mpq_ptr x);
__GMP_DECLSPEC void mpq_inits(mpq_ptr x, ...);
__GMP_DECLSPEC void mpq_clear(mpq_ptr x);
__GMP_DECLSPEC void mpq_clears(mpq_ptr x, ...);
__GMP_DECLSPEC void mpq_canonicalize(mpq_ptr op);

__GMP_DECLSPEC void mpq_set(mpq_ptr rop, mpq_srcptr op);
__GMP_DECLSPEC void mpq_set_z(mpq_ptr rop, mpz_srcptr op);
__GMP_DECLSPEC void mpq_set_ui(mpq_ptr rop, unsigned long int op1, unsigned long int op2);
__GMP_DECLSPEC void mpq_set_si(mpq_ptr rop, signed long int op1, unsigned long int op2);
__GMP_DECLSPEC int mpq_set_str(mpq_ptr rop, const char *str, int base);
__GMP_DECLSPEC void mpq_swap(mpq_ptr rop1, mpq_ptr rop2);
__GMP_DECLSPEC void mpq_set_d(mpq_ptr rop, double op);
__GMP_DECLSPEC void mpq_set_f(mpq_ptr rop, mpf_srcptr op);

__GMP_DECLSPEC double mpq_get_d(mpq_srcptr op);
__GMP_DECLSPEC char *mpq_get_str(char *str, int base, mpq_srcptr op);
__GMP_DECLSPEC void mpq_get_num(mpz_ptr numerator, mpq_srcptr rational);
__GMP_DECLSPEC void mpq_get_den(mpz_ptr denominator, mpq_srcptr rational);
__GMP_DECLSPEC void mpq_set_num(mpq_ptr rational, mpz_srcptr numerator);
__GMP_DECLSPEC void mpq_set_den(mpq_ptr rational, mpz_srcptr denominator);

__GMP_DECLSPEC void mpq_add(mpq_ptr sum, mpq_srcptr addend1, mpq_srcptr addend2);
__GMP_DECLSPEC void mpq_sub(mpq_ptr difference, mpq_srcptr minuend, mpq_srcptr subtrahend);
__GMP_DECLSPEC void mpq_mul(mpq_ptr product, mpq_srcptr multiplier, mpq_srcptr multiplicand);
__GMP_DECLSPEC void mpq_mul_2exp(mpq_ptr rop, mpq_srcptr op1, mp_bitcnt_t op2);
__GMP_DECLSPEC void mpq_div(mpq_ptr quotient, mpq_srcptr dividend, mpq_srcptr divisor);
__GMP_DECLSPEC void mpq_div_2exp(mpq_ptr rop, mpq_srcptr op1, mp_bitcnt_t op2);
__GMP_DECLSPEC void mpq_neg(mpq_ptr negated_operand, mpq_srcptr operand);
__GMP_DECLSPEC void mpq_abs(mpq_ptr rop, mpq_srcptr op);
__GMP_DECLSPEC void mpq_inv(mpq_ptr inverted_number, mpq_srcptr number);

__GMP_DECLSPEC int mpq_cmp(mpq_srcptr op1, mpq_srcptr op2);
__GMP_DECLSPEC int mpq_cmp_z(mpq_srcptr op1, mpz_srcptr op2);
__GMP_DECLSPEC int mpq_cmp_ui(mpq_srcptr op1, unsigned long int num2, unsigned long int den2);
__GMP_DECLSPEC int mpq_cmp_si(mpq_srcptr op1, long int num2, unsigned long int den2);
#if __GMP_HAVE_INLINE
__GMP_INLINE int mpq_sgn(mpq_srcptr op) {
    return op->_mp_num._mp_size < 0 ? -1 : (op->_mp_num._mp_size > 0 ? 1 : 0);
}
#else
__GMP_DECLSPEC int mpq_sgn(mpq_srcptr op);
#endif
__GMP_DECLSPEC int mpq_equal(mpq_srcptr op1, mpq_srcptr op2);

/* Random state initialization, seeding, and generation:
 * Default (`gmp_randinit_mt`) uses standard Mersenne Twister MT19937 (`mt19937ar` seeding);
 * `gmp_randinit_lc_2exp_size` returns 0 if `size > 128`. NOT cryptographically secure.
 */
__GMP_DECLSPEC void gmp_randinit_default(gmp_randstate_ptr state);
__GMP_DECLSPEC void gmp_randinit_mt(gmp_randstate_ptr state);
__GMP_DECLSPEC void gmp_randinit_lc_2exp(gmp_randstate_ptr state, mpz_srcptr a, unsigned long int c, mp_bitcnt_t m2exp);
__GMP_DECLSPEC int gmp_randinit_lc_2exp_size(gmp_randstate_ptr state, mp_bitcnt_t size);
__GMP_DECLSPEC void gmp_randinit_set(gmp_randstate_ptr rop, gmp_randstate_srcptr op);
__GMP_DECLSPEC void gmp_randclear(gmp_randstate_ptr state);
__GMP_DECLSPEC void gmp_randseed(gmp_randstate_ptr state, mpz_srcptr seed);
__GMP_DECLSPEC void gmp_randseed_ui(gmp_randstate_ptr state, unsigned long int seed);
__GMP_DECLSPEC unsigned long int gmp_urandomb_ui(gmp_randstate_ptr state, unsigned long int n);
__GMP_DECLSPEC unsigned long int gmp_urandomm_ui(gmp_randstate_ptr state, unsigned long int n);

/* Floating-point (mpf) functions:
 * - `mpf_inits` / `mpf_clears` take a NULL-terminated `mpf_ptr` variadic list.
 * - `mpf_set_prec_raw` narrows precision metadata in place without reallocation: callers MUST
 *   restore the original precision via `mpf_set_prec_raw` before `mpf_clear` or `mpf_set_prec`.
 * - Note on `base` sign: in `mpf_set_str`, negative `base` parses the exponent in `|base|`;
 *   in `mpf_get_str`, negative `base` selects uppercase hex/alphabetic output digits.
 */
__GMP_DECLSPEC void mpf_set_default_prec(mp_bitcnt_t prec);
__GMP_DECLSPEC mp_bitcnt_t mpf_get_default_prec(void);
__GMP_DECLSPEC void mpf_init(mpf_ptr x);
__GMP_DECLSPEC void mpf_inits(mpf_ptr x, ...);
__GMP_DECLSPEC void mpf_init2(mpf_ptr x, mp_bitcnt_t prec);
__GMP_DECLSPEC void mpf_clear(mpf_ptr x);
__GMP_DECLSPEC void mpf_clears(mpf_ptr x, ...);
#if __GMP_HAVE_INLINE
__GMP_INLINE mp_bitcnt_t mpf_get_prec(mpf_srcptr op) {
    return (mp_bitcnt_t)(op->_mp_prec <= 1 ? 1 : op->_mp_prec - 1) * 64UL;
}
#else
__GMP_DECLSPEC mp_bitcnt_t mpf_get_prec(mpf_srcptr op);
#endif
__GMP_DECLSPEC void mpf_set_prec(mpf_ptr rop, mp_bitcnt_t prec);
__GMP_DECLSPEC void mpf_set_prec_raw(mpf_ptr rop, mp_bitcnt_t prec);

__GMP_DECLSPEC void mpf_set(mpf_ptr rop, mpf_srcptr op);
__GMP_DECLSPEC void mpf_set_ui(mpf_ptr rop, unsigned long int op);
__GMP_DECLSPEC void mpf_set_si(mpf_ptr rop, signed long int op);
__GMP_DECLSPEC void mpf_set_d(mpf_ptr rop, double op);
__GMP_DECLSPEC void mpf_set_z(mpf_ptr rop, mpz_srcptr op);
__GMP_DECLSPEC void mpf_set_q(mpf_ptr rop, mpq_srcptr op);
__GMP_DECLSPEC int mpf_set_str(mpf_ptr rop, const char *str, int base);
__GMP_DECLSPEC void mpf_swap(mpf_ptr rop1, mpf_ptr rop2);

__GMP_DECLSPEC void mpf_init_set(mpf_ptr rop, mpf_srcptr op);
__GMP_DECLSPEC void mpf_init_set_ui(mpf_ptr rop, unsigned long int op);
__GMP_DECLSPEC void mpf_init_set_si(mpf_ptr rop, signed long int op);
__GMP_DECLSPEC void mpf_init_set_d(mpf_ptr rop, double op);
__GMP_DECLSPEC int mpf_init_set_str(mpf_ptr rop, const char *str, int base);

__GMP_DECLSPEC double mpf_get_d(mpf_srcptr op);
__GMP_DECLSPEC double mpf_get_d_2exp(signed long int *exp, mpf_srcptr op);
__GMP_DECLSPEC long int mpf_get_si(mpf_srcptr op);
__GMP_DECLSPEC unsigned long int mpf_get_ui(mpf_srcptr op);
__GMP_DECLSPEC char *mpf_get_str(char *str, mp_exp_t *expptr, int base, size_t n_digits, mpf_srcptr op);

__GMP_DECLSPEC void mpf_add(mpf_ptr rop, mpf_srcptr op1, mpf_srcptr op2);
__GMP_DECLSPEC void mpf_add_ui(mpf_ptr rop, mpf_srcptr op1, unsigned long int op2);
__GMP_DECLSPEC void mpf_sub(mpf_ptr rop, mpf_srcptr op1, mpf_srcptr op2);
__GMP_DECLSPEC void mpf_ui_sub(mpf_ptr rop, unsigned long int op1, mpf_srcptr op2);
__GMP_DECLSPEC void mpf_sub_ui(mpf_ptr rop, mpf_srcptr op1, unsigned long int op2);
__GMP_DECLSPEC void mpf_mul(mpf_ptr rop, mpf_srcptr op1, mpf_srcptr op2);
__GMP_DECLSPEC void mpf_mul_ui(mpf_ptr rop, mpf_srcptr op1, unsigned long int op2);
__GMP_DECLSPEC void mpf_div(mpf_ptr rop, mpf_srcptr op1, mpf_srcptr op2);
__GMP_DECLSPEC void mpf_ui_div(mpf_ptr rop, unsigned long int op1, mpf_srcptr op2);
__GMP_DECLSPEC void mpf_div_ui(mpf_ptr rop, mpf_srcptr op1, unsigned long int op2);
__GMP_DECLSPEC void mpf_sqrt(mpf_ptr rop, mpf_srcptr op);
__GMP_DECLSPEC void mpf_sqrt_ui(mpf_ptr rop, unsigned long int op);
__GMP_DECLSPEC void mpf_pow_ui(mpf_ptr rop, mpf_srcptr op1, unsigned long int op2);
__GMP_DECLSPEC void mpf_neg(mpf_ptr rop, mpf_srcptr op);
__GMP_DECLSPEC void mpf_abs(mpf_ptr rop, mpf_srcptr op);
__GMP_DECLSPEC void mpf_mul_2exp(mpf_ptr rop, mpf_srcptr op1, mp_bitcnt_t op2);
__GMP_DECLSPEC void mpf_div_2exp(mpf_ptr rop, mpf_srcptr op1, mp_bitcnt_t op2);

__GMP_DECLSPEC int mpf_cmp(mpf_srcptr op1, mpf_srcptr op2);
__GMP_DECLSPEC int mpf_cmp_z(mpf_srcptr op1, mpz_srcptr op2);
__GMP_DECLSPEC int mpf_cmp_d(mpf_srcptr op1, double op2);
__GMP_DECLSPEC int mpf_cmp_ui(mpf_srcptr op1, unsigned long int op2);
__GMP_DECLSPEC int mpf_cmp_si(mpf_srcptr op1, signed long int op2);
__GMP_DECLSPEC int mpf_eq(mpf_srcptr op1, mpf_srcptr op2, mp_bitcnt_t op3);
__GMP_DECLSPEC void mpf_reldiff(mpf_ptr rop, mpf_srcptr op1, mpf_srcptr op2);
#if __GMP_HAVE_INLINE
__GMP_INLINE int mpf_sgn(mpf_srcptr op) {
    return op->_mp_size < 0 ? -1 : (op->_mp_size > 0 ? 1 : 0);
}
#else
__GMP_DECLSPEC int mpf_sgn(mpf_srcptr op);
#endif

__GMP_DECLSPEC void mpf_ceil(mpf_ptr rop, mpf_srcptr op);
__GMP_DECLSPEC void mpf_floor(mpf_ptr rop, mpf_srcptr op);
__GMP_DECLSPEC void mpf_trunc(mpf_ptr rop, mpf_srcptr op);
__GMP_DECLSPEC int mpf_integer_p(mpf_srcptr op);
__GMP_DECLSPEC int mpf_fits_ulong_p(mpf_srcptr op);
__GMP_DECLSPEC int mpf_fits_slong_p(mpf_srcptr op);
__GMP_DECLSPEC int mpf_fits_uint_p(mpf_srcptr op);
__GMP_DECLSPEC int mpf_fits_sint_p(mpf_srcptr op);
__GMP_DECLSPEC int mpf_fits_ushort_p(mpf_srcptr op);
__GMP_DECLSPEC int mpf_fits_sshort_p(mpf_srcptr op);

__GMP_DECLSPEC void mpf_urandomb(mpf_ptr rop, gmp_randstate_ptr state, mp_bitcnt_t nbits);
__GMP_DECLSPEC void mpf_random2(mpf_ptr rop, mp_size_t max_size, mp_exp_t exp);

/* Formatted output and input (`gmp_printf`, `gmp_scanf`, etc.):
 * Supports standard ISO C99 conversions plus GMP type modifiers `%Zd`/`%Zx`, `%Qd`/`%Qx`,
 * `%Ff`/`%Fe`/`%Fg` (and custom length modifiers `Z`, `Q`, `F` per the public GNU MP manual),
 * as well as `%Mu` for `mp_limb_t` and `%Nu`/`%Nx` for `(mp_srcptr, mp_size_t)` limb arrays.
 */
__GMP_DECLSPEC int gmp_printf(const char *fmt, ...);
__GMP_DECLSPEC int gmp_sprintf(char *buf, const char *fmt, ...);
__GMP_DECLSPEC int gmp_snprintf(char *buf, size_t size, const char *fmt, ...);
__GMP_DECLSPEC int gmp_asprintf(char **pp, const char *fmt, ...);
__GMP_DECLSPEC int gmp_scanf(const char *fmt, ...);
__GMP_DECLSPEC int gmp_sscanf(const char *s, const char *fmt, ...);

#if defined(_GMP_H_HAVE_FILE)
__GMP_DECLSPEC size_t mpq_out_str(FILE *stream, int base, mpq_srcptr op);
__GMP_DECLSPEC size_t mpq_inp_str(mpq_ptr rop, FILE *stream, int base);
__GMP_DECLSPEC size_t mpf_out_str(FILE *stream, int base, size_t n_digits, mpf_srcptr op);
__GMP_DECLSPEC size_t mpf_inp_str(mpf_ptr rop, FILE *stream, int base);
__GMP_DECLSPEC int gmp_fprintf(FILE *fp, const char *fmt, ...);
__GMP_DECLSPEC int gmp_fscanf(FILE *fp, const char *fmt, ...);
#endif

#if defined(_GMP_H_HAVE_VA_LIST)
__GMP_DECLSPEC int gmp_vprintf(const char *fmt, va_list ap);
__GMP_DECLSPEC int gmp_vsprintf(char *buf, const char *fmt, va_list ap);
__GMP_DECLSPEC int gmp_vsnprintf(char *buf, size_t size, const char *fmt, va_list ap);
__GMP_DECLSPEC int gmp_vasprintf(char **pp, const char *fmt, va_list ap);
__GMP_DECLSPEC int gmp_vscanf(const char *fmt, va_list ap);
__GMP_DECLSPEC int gmp_vsscanf(const char *s, const char *fmt, va_list ap);
#endif

#if defined(_GMP_H_HAVE_FILE) && defined(_GMP_H_HAVE_VA_LIST)
__GMP_DECLSPEC int gmp_vfprintf(FILE *fp, const char *fmt, va_list ap);
__GMP_DECLSPEC int gmp_vfscanf(FILE *fp, const char *fmt, va_list ap);
#endif

/* Downstream consumer interoperability shims (see CLEANROOM.md).
 * Header-declared shims required by FLINT 3.3.1 (not in the public GNU MP 6.3 manual):
 * - `mpn_divrem_2`: normalized 2-limb dividing remainder (`dp[1]` MSB set; `nn >= 2`).
 * - `mpn_divexact_1`: single-limb exact division assuming `divisor | src`.
 * - `mpn_gcdext_1`: single-limb signed extended GCD setting `g = gcd(u, v) = u*(*s) + v*(*t)`.
 * - `_mpz_realloc`: limb-count reallocation returning `_mp_d`.
 * - Legacy macro aliases `mpz_realloc`, `mpz_div_2exp`, `mpz_mod_2exp`.
 */
__GMP_DECLSPEC mp_limb_t mpn_divrem_2(mp_ptr r1p, mp_size_t qxn, mp_ptr np, mp_size_t nn, mp_srcptr dp);
__GMP_DECLSPEC void mpn_divexact_1(mp_ptr dst, mp_srcptr src, mp_size_t size, mp_limb_t divisor);
__GMP_DECLSPEC mp_limb_t mpn_gcdext_1(mp_limb_signed_t *s, mp_limb_signed_t *t, mp_limb_t u, mp_limb_t v);
__GMP_DECLSPEC void *_mpz_realloc(mpz_ptr x, mp_size_t new_alloc);
#define mpz_realloc _mpz_realloc
#define mpz_div_2exp mpz_fdiv_q_2exp
#define mpz_mod_2exp mpz_fdiv_r_2exp

#ifdef __cplusplus
}
#endif

#undef __GMP_HAVE_INLINE
#undef __GMP_INLINE

#endif /* __GMP_H__ */
