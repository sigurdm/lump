#include <gmp.h>
#include <stdio.h>

int main(void) {
    gmp_randstate_t s1, s2, s3;
    gmp_randinit_default(s1);
    gmp_randinit_mt(s2);
    gmp_randseed_ui(s1, 42);
    gmp_randseed_ui(s2, 42);
    gmp_randinit_set(s3, s1);

    mpz_t a, b, n;
    mpz_inits(a, b, n, NULL);
    mpz_set_str(n, "123456789012345678901234567890", 10);

    int det_ok = 1;
    int range_ok = 1;
    for (int i = 0; i < 30; i++) {
        unsigned long u1 = gmp_urandomb_ui(s1, 37);
        unsigned long u3 = gmp_urandomb_ui(s3, 37);
        if (u1 != u3 || u1 >= (1UL << 37)) det_ok = 0;

        unsigned long m1 = gmp_urandomm_ui(s1, 1000003UL);
        unsigned long m3 = gmp_urandomm_ui(s3, 1000003UL);
        if (m1 != m3 || m1 >= 1000003UL) det_ok = 0;

        mpz_urandomb(a, s1, 150);
        mpz_urandomb(b, s3, 150);
        if (mpz_cmp(a, b) != 0 || mpz_sizeinbase(a, 2) > 150) det_ok = 0;

        mpz_urandomm(a, s1, n);
        mpz_urandomm(b, s3, n);
        if (mpz_cmp(a, b) != 0 || mpz_sgn(a) < 0 || mpz_cmp(a, n) >= 0) range_ok = 0;

        /* Aliasing rop == n */
        mpz_set(b, n);
        mpz_urandomm(b, s2, b);
        if (mpz_sgn(b) < 0 || mpz_cmp(b, n) >= 0) range_ok = 0;

        mpz_rrandomb(a, s1, 129);
        if (mpz_sizeinbase(a, 2) != 129) range_ok = 0;
    }

    /* Re-seeding with mpz_t */
    gmp_randseed(s1, n);
    mpz_urandomb(a, s1, 200);
    gmp_randseed(s1, n);
    mpz_urandomb(b, s1, 200);
    if (mpz_cmp(a, b) != 0) det_ok = 0;

    /* LC generators */
    gmp_randstate_t lc1, lc2;
    mpz_set_str(a, "6364136223846793005", 10);
    gmp_randinit_lc_2exp(lc1, a, 1, 64);
    gmp_randseed_ui(lc1, 999);
    unsigned long lcv1 = gmp_urandomb_ui(lc1, 32);
    gmp_randseed_ui(lc1, 999);
    unsigned long lcv2 = gmp_urandomb_ui(lc1, 32);
    int lc_ok = (lcv1 == lcv2);

    int sz_ok = gmp_randinit_lc_2exp_size(lc2, 64);
    int sz_fail = gmp_randinit_lc_2exp_size(lc2, 100000);
    printf("lc_sz=%d:%d\n", sz_ok != 0, sz_fail == 0);
    if (sz_ok) {
        gmp_randseed_ui(lc2, 7);
        mpz_urandomb(a, lc2, 100);
        gmp_randclear(lc2);
    }

    /* mpf_urandomb & legacy mpz_random/random2 & mpf_random2 */
    mpf_t f;
    mpf_init2(f, 128);
    int f_ok = 1;
    for (int i = 0; i < 20; i++) {
        mpf_urandomb(f, s1, 128);
        if (mpf_cmp_ui(f, 0) < 0 || mpf_cmp_ui(f, 1) >= 0) f_ok = 0;
    }
    mpz_random(a, 4);
    mpz_random2(b, -4);
    mpf_random2(f, 3, 5);
    printf("det=%d:range=%d:lc=%d:f_ok=%d:r2_neg=%d\n",
           det_ok, range_ok, lc_ok, f_ok, mpz_sgn(b) <= 0);

    mpf_clear(f);
    mpz_clears(a, b, n, NULL);
    gmp_randclear(lc1);
    gmp_randclear(s1);
    gmp_randclear(s2);
    gmp_randclear(s3);
    return 0;
}
