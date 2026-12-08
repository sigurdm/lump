#include <gmp.h>

#include <assert.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
    void (*free_fn)(void *, size_t) = NULL;
    mp_get_memory_functions(NULL, NULL, &free_fn);
    assert(free_fn != NULL);

    /* Core compile-time and runtime type/version checks */
    assert(GMP_LIMB_BITS == 64);
    assert(sizeof(mp_limb_t) == 8);
    assert(sizeof(mp_limb_signed_t) == 8);
    assert(mp_bits_per_limb == 64);
    assert(__GNU_MP__ == 6);
    assert(__GNU_MP_RELEASE == 60300);
    assert(__LUMP__ == 1);
    assert(strlen(__LUMP_VERSION__) > 0);
#ifndef __GMP_LIBGMP_DLL
#  error "__GMP_LIBGMP_DLL must be defined"
#endif
    assert(strlen(gmp_version) > 0);

#if defined(_WIN64)
    assert(_LONG_LONG_LIMB == 1);
    assert(sizeof(long) == 4);
#endif

    /* ULONG_MAX and ULONG_MAX + 1 boundary for LLP64 vs LP64 */
    {
        mpz_t z;
        mpz_init(z);
        mpz_set_ui(z, ULONG_MAX);
        assert(mpz_fits_ulong_p(z) != 0);
        assert(mpz_get_ui(z) == ULONG_MAX);
        assert(mpz_fits_uint_p(z) == (sizeof(unsigned long) == sizeof(unsigned int) ? 1 : 0));
        mpz_add_ui(z, z, 1UL);
        assert(mpz_fits_ulong_p(z) == 0);
        assert(mpz_fits_uint_p(z) == 0);

        mpf_t f;
        mpf_init2(f, 128);
        mpf_set_ui(f, ULONG_MAX);
        assert(mpf_fits_ulong_p(f) != 0);
        assert(mpf_get_ui(f) == ULONG_MAX);
        mpf_add_ui(f, f, 1UL);
        assert(mpf_fits_ulong_p(f) == 0);

        mpf_clear(f);
        mpz_clear(z);
    }

    /* mpq_set_d / mpq_get_d exact 53-bit mantissa roundtrips (even when sizeof(long)==4) */
    {
        mpq_t q;
        mpq_init(q);
        const double vals[] = {
            1.0 + 1.0 / 4503599627370496.0,
            5e-320,
            -123456789.375,
            9007199254740991.0
        };
        for (size_t i = 0; i < sizeof(vals) / sizeof(vals[0]); i++) {
            mpq_set_d(q, vals[i]);
            assert(mpq_get_d(q) == vals[i]);
        }
        mpq_clear(q);
    }

    /* mpn_divrem with qxn == 0 and qxn == 2 */
    {
        mp_limb_t np[4] = {0x1111111111111111ULL, 0x2222222222222222ULL, 0x9000000000000000ULL, 0};
        const mp_limb_t dp[2] = {0x3333333333333333ULL, 0x8000000000000000ULL};
        mp_limb_t qp[4] = {0};
        mp_limb_t qhi = mpn_divrem(qp, 0, np, 3, dp, 2);
        assert(qhi == 1);

        mp_limb_t np2[2] = {0x123456789abcdef0ULL, 0xfedcba9876543210ULL};
        mp_limb_t qp2[4] = {0};
        mp_limb_t qhi2 = mpn_divrem(qp2, 2, np2, 2, dp, 2);
        assert(qhi2 <= 1);
    }

    /* gmp_urandomb_ui / gmp_urandomm_ui across 1..unsigned long bit widths */
    {
        gmp_randstate_t rs;
        gmp_randinit_default(rs);
        gmp_randseed_ui(rs, 424242UL);
        unsigned ul_bits = (unsigned)(sizeof(unsigned long) * CHAR_BIT);
        for (unsigned b = 1; b <= ul_bits; b++) {
            unsigned long v = gmp_urandomb_ui(rs, b);
            if (b < ul_bits) {
                assert(v < (1UL << b));
            }
            unsigned long bound = (b < ul_bits) ? ((1UL << b) + 3UL) : ULONG_MAX;
            if (bound > 0) {
                unsigned long m = gmp_urandomm_ui(rs, bound);
                assert(m < bound);
            }
        }
        gmp_randclear(rs);
    }

    /* mpz_inits / mpz_clears / gmp_snprintf / gmp_sscanf */
    {
        mpz_t a, b, c;
        mpz_inits(a, b, c, NULL);
        mpz_set_si(a, 123456);
        mpz_set_si(b, -456);
        mpz_add(c, a, b);
        char buf[64];
        int n = gmp_snprintf(buf, sizeof(buf), "%Zd", c);
        assert(n == 6 && strcmp(buf, "123000") == 0);
        int nr = gmp_sscanf("-9876543210987654321", "%Zd", a);
        assert(nr == 1);
        char *s = mpz_get_str(NULL, 10, a);
        assert(strcmp(s, "-9876543210987654321") == 0);
        free_fn(s, strlen(s) + 1);
        mpz_clears(a, b, c, NULL);
    }

    /* Inline helpers + function-pointer taking + exported symbol consistency */
    {
        mpz_t z;
        mpz_init(z);
        assert(mpz_sgn(z) == 0);
        assert(mpz_size(z) == 0);
        assert(mpz_getlimbn(z, 0) == 0);
        assert(mpz_getlimbn(z, -1) == 0);
        assert(mpz_odd_p(z) == 0);
        assert(mpz_even_p(z) == 1);
        assert(mpz_get_ui(z) == 0);

        mpz_set_si(z, -5);
        assert(mpz_sgn(z) == -1);
        assert(mpz_size(z) == 1);
        assert(mpz_getlimbn(z, 0) == 5);
        assert(mpz_getlimbn(z, 1) == 0);
        assert(mpz_odd_p(z) == 1);
        assert(mpz_even_p(z) == 0);
        assert(mpz_get_ui(z) == 5);

        int (*sgn_fn)(mpz_srcptr) = &mpz_sgn;
        size_t (*size_fn)(mpz_srcptr) = &mpz_size;
        assert(sgn_fn(z) == -1);
        assert(size_fn(z) == 1);

        mp_limb_t arr[2] = {0, 0};
        assert(mpn_zero_p(arr, 2) == 1);
        arr[1] = 1;
        assert(mpn_zero_p(arr, 2) == 0);

        mpq_t q;
        mpq_init(q);
        assert(mpq_sgn(q) == 0);
        mpq_set_si(q, -3, 4);
        assert(mpq_sgn(q) == -1);
        mpq_clear(q);

        mpf_t f;
        mpf_init2(f, 128);
        assert(mpf_sgn(f) == 0);
        assert(mpf_get_prec(f) >= 128);
        mpf_set_si(f, 7);
        assert(mpf_sgn(f) == 1);
        mpf_clear(f);
        mpz_clear(z);
    }

    printf("Cross-platform smoke checks passed (sizeof(long)=%zu, sizeof(mp_limb_t)=%zu).\n",
           sizeof(long), sizeof(mp_limb_t));
    return 0;
}
