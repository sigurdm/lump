#include <gmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static uint64_t rng_state = 0x2718281828459045ULL;
static uint64_t next_u64(void) {
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void rand_mpz(mpz_ptr x, int max_limbs, int allow_neg) {
    int n = (int)(next_u64() % (uint64_t)(max_limbs + 1));
    if (n == 0) {
        mpz_set_ui(x, 0);
        return;
    }
    mp_ptr p = mpz_limbs_write(x, n);
    for (int i = 0; i < n; i++) p[i] = (mp_limb_t)next_u64();
    if (p[n - 1] == 0) p[n - 1] = 1;
    int neg = allow_neg && (next_u64() & 1);
    mpz_limbs_finish(x, neg ? -n : n);
}

static void print_z(const char *tag, mpz_srcptr x) {
    char *s = mpz_get_str(NULL, 16, x);
    printf("%s:%s\n", tag, s);
    free(s);
}

int main(void) {
    mpz_t a, b, m, r, rem, g, s, t;
    mpz_inits(a, b, m, r, rem, g, s, t, NULL);

    /* 1. pow_ui, ui_pow_ui, powm, powm_ui, powm_sec */
    mpz_ui_pow_ui(r, 0, 0); print_z("0pow0", r);
    mpz_ui_pow_ui(r, 0, 5); print_z("0pow5", r);
    mpz_ui_pow_ui(r, 7, 25); print_z("7pow25", r);
    mpz_set_si(a, -1234567);
    mpz_pow_ui(r, a, 7); print_z("negpow", r);
    mpz_set(t, a); mpz_pow_ui(t, t, 7);
    if (mpz_cmp(t, r) != 0) return 1;

    for (int iter = 0; iter < 60; iter++) {
        rand_mpz(a, 5, 1);
        rand_mpz(b, 3, 1);
        do { rand_mpz(m, 5, 1); } while (mpz_sgn(m) == 0);
        if (iter % 15 == 0) mpz_set_si(m, -1);
        else if (iter % 10 == 0) mpz_set_ui(b, 0);

        /* Ensure invertible when exp < 0 */
        if (mpz_sgn(b) < 0) {
            mpz_gcd(g, a, m);
            if (mpz_cmp_ui(g, 1) != 0) mpz_abs(b, b);
        }

        mpz_powm(r, a, b, m);
        mpz_set(t, a); mpz_powm(t, t, b, m);
        if (mpz_cmp(t, r) != 0) return 1;
        print_z("powm", r);

        unsigned long eu = (unsigned long)(next_u64() % 100);
        mpz_powm_ui(r, a, eu, m);
        print_z("powmu", r);

        /* powm_sec requires exp > 0, mod > 0, mod odd */
        mpz_abs(m, m);
        mpz_setbit(m, 0);
        mpz_abs(b, b);
        if (mpz_sgn(b) == 0) mpz_set_ui(b, 1);
        mpz_powm_sec(r, a, b, m);
        mpz_powm(t, a, b, m);
        if (mpz_cmp(r, t) != 0) {
            printf("MISMATCH powm_sec vs powm\n");
            return 1;
        }
        print_z("powms", r);
    }

    /* 2. sqrt, sqrtrem, root, rootrem, perfect_square_p, perfect_power_p */
    const long pp_cases[] = {-64, -27, -16, -8, -4, -1, 0, 1, 2, 4, 8, 9, 16, 27, 32, 64, 125, 1000};
    for (size_t i = 0; i < sizeof(pp_cases) / sizeof(pp_cases[0]); i++) {
        mpz_set_si(a, pp_cases[i]);
        printf("pp(%ld)=%d:%d\n", pp_cases[i], mpz_perfect_power_p(a), mpz_perfect_square_p(a));
    }
    mpz_set_ui(a, 1009);
    mpz_pow_ui(b, a, 3);
    printf("pp_1009^3=%d ", mpz_perfect_power_p(b));
    mpz_neg(b, b);
    printf("pp_-1009^3=%d ", mpz_perfect_power_p(b));
    mpz_add_ui(b, b, 1);
    printf("pp_-1009^3+1=%d\n", mpz_perfect_power_p(b));

    for (int iter = 0; iter < 50; iter++) {
        rand_mpz(a, 8, 0);
        mpz_sqrtrem(r, rem, a);
        mpz_set(t, a); mpz_sqrt(t, t);
        if (mpz_cmp(t, r) != 0) return 1;
        print_z("sqrt", r);
        print_z("sqrem", rem);

        unsigned long n = 1 + (unsigned long)(iter % 7);
        if ((n & 1) && (iter & 1)) mpz_neg(a, a);
        int ex = mpz_root(r, a, n);
        mpz_rootrem(t, rem, a, n);
        if (mpz_cmp(t, r) != 0 || ex != (mpz_sgn(rem) == 0)) return 1;
        printf("root_ex=%d ", ex);
        print_z("root", r);
        print_z("rrem", rem);
    }

    /* 3. probab_prime_p, nextprime, prevprime */
    const char *p_strs[] = {
        "-17", "0", "1", "2", "3", "4", "17", "561", "1000000007",
        "341550071728321",          /* strong pseudoprime / composite */
        "2305843009213693951",      /* 2^61 - 1 prime */
        "170141183460469231731687303715884105727", /* 2^127 - 1 prime */
        "170141183460469231731687303715884105729"  /* 2^127 + 1 composite */
    };
    for (size_t i = 0; i < sizeof(p_strs) / sizeof(p_strs[0]); i++) {
        mpz_set_str(a, p_strs[i], 10);
        int pp = mpz_probab_prime_p(a, 25);
        printf("prime[%zu]=%d\n", i, pp > 0 ? 1 : 0);
        mpz_nextprime(r, a);
        print_z("nextp", r);
        int prv = mpz_prevprime(t, a);
        printf("prevp_rc=%d ", prv > 0 ? 1 : 0);
        if (prv > 0) print_z("prevp", t);
        else putchar('\n');
    }

    /* 4. gcd, gcd_ui, gcdext, lcm, lcm_ui, invert */
    const long ge_edges[][2] = {
        {0, 0}, {0, 5}, {0, -5}, {5, 0}, {-5, 0},
        {5, 5}, {5, -5}, {-5, 5}, {-5, -5},
        {3, 2}, {2, 3}, {2, 6}, {6, 2}, {-6, -2}, {2, 4}, {4, 2}, {-4, 2}, {2, -4}
    };
    for (size_t i = 0; i < sizeof(ge_edges) / sizeof(ge_edges[0]); i++) {
        mpz_set_si(a, ge_edges[i][0]);
        mpz_set_si(b, ge_edges[i][1]);
        mpz_gcdext(g, s, t, a, b);
        printf("ge[%ld,%ld]:", ge_edges[i][0], ge_edges[i][1]);
        print_z("g", g);
        print_z("s", s);
        print_z("t", t);
    }

    for (int iter = 0; iter < 80; iter++) {
        rand_mpz(a, 6, 1);
        rand_mpz(b, 6, 1);
        mpz_gcd(g, a, b);
        print_z("gcd", g);
        unsigned long du = (iter == 0) ? 0UL : (unsigned long)next_u64();
        unsigned long gu = mpz_gcd_ui(r, a, du);
        printf("gcdui=%lu ", gu);
        print_z("gu_r", r);

        mpz_gcdext(g, s, t, a, b);
        print_z("ge_g", g);
        print_z("ge_s", s);
        print_z("ge_t", t);

        mpz_lcm(r, a, b); print_z("lcm", r);
        mpz_lcm_ui(r, a, du); print_z("lcmu", r);

        int inv_ok = mpz_invert(r, a, b);
        printf("inv_ok=%d ", inv_ok);
        if (inv_ok) print_z("inv", r);
        else putchar('\n');
    }

    /* Regression: 2-limb extendedGcdFast/mpz_invert u128 quotient overestimate near 2^128 - 1 */
    {
        const char *u128_pairs[][2] = {
            {"ffffffffffffffffffffffffffffff61", "333333333fffffffffffffffffffffff"},
            {"ffffffffffffffffffffffffffffffff", "333333333fffffffffffffffffffffff"},
            {"fffffffffffffffffffffffffffffffe", "555555555ffffffffffffffffffffffd"},
            {"ffffffffffffffffffffffffffffffff", "7ffffffffffffffffffffffffffffffb"},
        };
        for (size_t i = 0; i < sizeof(u128_pairs) / sizeof(u128_pairs[0]); i++) {
            mpz_set_str(a, u128_pairs[i][0], 16);
            mpz_set_str(b, u128_pairs[i][1], 16);
            mpz_gcdext(g, s, t, a, b);
            printf("ge128[%zu]:", i);
            print_z("g", g);
            print_z("s", s);
            print_z("t", t);
            int inv1 = mpz_invert(r, b, a);
            printf("inv128_a[%zu]=%d ", i, inv1);
            if (inv1) print_z("r", r); else putchar('\n');
            int inv2 = mpz_invert(r, a, b);
            printf("inv128_b[%zu]=%d ", i, inv2);
            if (inv2) print_z("r", r); else putchar('\n');
        }
    }

    /* 5. jacobi, legendre, kronecker*, remove */
    for (int iter = 0; iter < 80; iter++) {
        rand_mpz(a, 4, 1);
        rand_mpz(b, 4, 1);
        long sl = (long)next_u64();
        unsigned long ul = (unsigned long)next_u64();
        printf("kron=%d:%d:%d:%d:%d\n",
               mpz_kronecker(a, b), mpz_kronecker_si(a, sl), mpz_kronecker_ui(a, ul),
               mpz_si_kronecker(sl, b), mpz_ui_kronecker(ul, b));
        mpz_abs(m, b);
        mpz_setbit(m, 0);
        printf("jac=%d:%d\n", mpz_jacobi(a, m), mpz_legendre(a, m));
    }

    const long rem_factors[] = {-2, 2, 3, -3, 12, 1};
    mpz_set_ui(a, 1);
    mpz_mul_2exp(a, a, 20);
    mpz_mul_ui(a, a, 243 * 17);
    for (size_t i = 0; i < sizeof(rem_factors) / sizeof(rem_factors[0]); i++) {
        mpz_set_si(b, rem_factors[i]);
        mp_bitcnt_t cnt = mpz_remove(r, a, b);
        printf("rem[%ld]=%lu ", rem_factors[i], (unsigned long)cnt);
        print_z("r", r);
    }

    /* 6. fac_ui, 2fac_ui, mfac_uiui, primorial_ui, bin_ui, bin_uiui, fib/lucnum */
    for (unsigned long n = 0; n <= 40; n++) {
        mpz_fac_ui(r, n); print_z("fac", r);
        mpz_2fac_ui(r, n); print_z("2fac", r);
        mpz_mfac_uiui(r, n, 3); print_z("3fac", r);
        mpz_primorial_ui(r, n); print_z("prim", r);
        mpz_fib2_ui(r, rem, n); print_z("fib", r); print_z("fib1", rem);
        mpz_lucnum2_ui(r, rem, n); print_z("luc", r); print_z("luc1", rem);
    }
    mpz_fib_ui(r, 200); print_z("fib200", r);
    mpz_lucnum_ui(r, 200); print_z("luc200", r);

    for (unsigned long k = 0; k <= 12; k++) {
        mpz_bin_uiui(r, 30, k); print_z("binuu", r);
        mpz_set_si(a, -10);
        mpz_bin_ui(r, a, k); print_z("binneg", r);
        mpz_set_str(a, "12345678901234567890123", 10);
        mpz_bin_ui(r, a, k); print_z("binbig", r);
    }

    mpz_clears(a, b, m, r, rem, g, s, t, NULL);
    return 0;
}
