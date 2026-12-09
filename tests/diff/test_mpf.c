#include <stdio.h>
#include <gmp.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define NORM_CMP(v) (((v) > 0) - ((v) < 0))

int main(void) {
    mpf_set_default_prec(128);
    printf("def_prec=%lu\n", (unsigned long)mpf_get_default_prec());

    mpf_t a, b, c, d;
    mpf_inits(a, b, c, d, NULL);
    printf("init_prec=%lu\n", (unsigned long)mpf_get_prec(a));

    mpf_set_prec(a, 256);
    mpf_set_prec(b, 256);
    mpf_set_prec(c, 256);
    mpf_set_prec(d, 256);
    printf("set_prec=%lu\n", (unsigned long)mpf_get_prec(a));

    /* set_d / get_d / get_d_2exp / get_ui / get_si / mpz_set_f */
    const double dvals[] = {0.0, -0.0, 0.5, -0.5, 1.0, -12.625, 1e-20, -1e40, 1e-320};
    for (size_t i = 0; i < sizeof(dvals) / sizeof(dvals[0]); i++) {
        mpf_set_d(a, dvals[i]);
        signed long e2 = 0;
        double m = mpf_get_d_2exp(&e2, a);
        printf("d[%zu]=%.17g:m=%.17g:e=%ld:si=%ld:ui=%lu:intp=%d\n",
               i, mpf_get_d(a), m, e2, mpf_get_si(a), mpf_get_ui(a), mpf_integer_p(a));
    }

    mpz_t z;
    mpz_init(z);
    mpf_set_d(a, -123456.875);
    mpz_set_f(z, a);
    printf("mpz_set_f=%ld\n", mpz_get_si(z));
    mpz_set_str(z, "-987654321098765432109876543210", 10);
    mpf_set_z(a, z);
    mpz_t z2;
    mpz_init(z2);
    mpz_set_f(z2, a);
    printf("z_roundtrip=%d\n", mpz_cmp(z, z2) == 0);
    mpz_clear(z2);

    /* set_q */
    mpq_t q;
    mpq_init(q);
    mpq_set_si(q, -22, 7);
    mpf_set_q(a, q);
    printf("set_q_d=%.12f\n", mpf_get_d(a));
    mpq_clear(q);

    /* set_str / get_str */
    const struct { const char *s; int base; } strs[] = {
        {"0.0", 10},
        {"-123.45e2", 10},
        {"0.000125", 10},
        {"1.5@10", 10},
        {"-ff.8@2", -16},
        {"1a.0@-2", 16},
        {"+bad", 10},
        {"1.2.3", 10},
    };
    for (size_t i = 0; i < sizeof(strs) / sizeof(strs[0]); i++) {
        int rc = mpf_set_str(a, strs[i].s, strs[i].base);
        printf("set_str[%zu]=%d", i, rc);
        if (rc == 0) {
            mp_exp_t ex = 0;
            char *gs = mpf_get_str(NULL, &ex, 10, 10, a);
            printf(":%s:%ld", gs, (long)ex);
            void (*ff)(void *, size_t) = NULL;
            mp_get_memory_functions(NULL, NULL, &ff);
            ff(gs, strlen(gs) + 1);
        }
        putchar('\n');
    }

    /* Arithmetic: exact + sqrt(2) accuracy + pow_ui + reldiff + eq */
    mpf_set_ui(a, 2);
    mpf_sqrt(b, a);
    mpf_mul(c, b, b);
    mpf_reldiff(d, c, a);
    printf("sqrt2_reldiff_ok=%d\n", mpf_cmp_d(d, 1e-70) < 0);
    mpf_sqrt_ui(c, 9);
    printf("sqrt9=%.17g\n", mpf_get_d(c));

    mpf_set_d(a, 1.5);
    mpf_pow_ui(b, a, 10);
    printf("1.5^10=%.17g\n", mpf_get_d(b));

    mpf_set_d(a, 10.25);
    mpf_set_d(b, -3.5);
    mpf_add(c, a, b); printf("add=%.17g\n", mpf_get_d(c));
    mpf_sub(c, a, b); printf("sub=%.17g\n", mpf_get_d(c));
    mpf_ui_sub(c, 100, b); printf("uisub=%.17g\n", mpf_get_d(c));
    mpf_sub_ui(c, a, 2); printf("subui=%.17g\n", mpf_get_d(c));
    mpf_add_ui(c, b, 10); printf("addui=%.17g\n", mpf_get_d(c));
    mpf_mul_ui(c, b, 3); printf("mului=%.17g\n", mpf_get_d(c));
    mpf_div_ui(c, a, 4); printf("divui=%.17g\n", mpf_get_d(c));
    mpf_ui_div(c, 7, b); printf("uidiv=%.17g\n", mpf_get_d(c));
    mpf_mul_2exp(c, a, 5); printf("m2e=%.17g\n", mpf_get_d(c));
    mpf_div_2exp(c, c, 5); printf("d2e=%.17g\n", mpf_get_d(c));

    /* eq, cmp*, ceil, floor, trunc, integer_p, fits_*_p */
    mpf_set_ui(a, 1);
    mpf_set_ui(b, 1);
    mpf_set_d(c, 1.0 + 1e-10);
    mpf_set_d(d, 1.5);
    mp_bitcnt_t big_bits = ((mp_bitcnt_t)1 << 63);
    printf("eq=%d:%d:%d:%d\n",
           mpf_eq(a, b, 100), mpf_eq(a, c, 20),
           mpf_eq(a, d, big_bits), mpf_eq(a, b, big_bits));

    /* mpf_eq exact leading-bit semantics across carry/borrow boundaries and nbits=0 */
    {
        mpf_set_d(a, 1.5);
        mpf_set_d(b, 1.5 - ldexp(1.0, -8));
        mpf_set_d(c, 1.5 + ldexp(1.0, -8));
        mpf_set_d(d, 2.0);
        printf("eq_bits=%d:%d:%d:%d:%d:%d\n",
               mpf_eq(a, b, 1), mpf_eq(a, b, 2), mpf_eq(a, b, 8),
               mpf_eq(a, c, 8), mpf_eq(a, c, 9), mpf_eq(a, d, 1));
    }

    /* mpf_get_str base validation: [-1..1] -> 10, [-36..-2] & [2..62] valid, outside -> NULL */
    {
        const int test_bases[] = { INT_MIN, -62, -37, -36, -16, -2, -1, 0, 1, 2, 10, 36, 62, 63, INT_MAX };
        mpf_set_d(a, 1234.5);
        for (size_t i = 0; i < sizeof(test_bases) / sizeof(test_bases[0]); i++) {
            char buf[64];
            memset(buf, 'X', sizeof(buf));
            buf[sizeof(buf) - 1] = '\0';
            mp_exp_t ex = 777;
            char *res = mpf_get_str(buf, &ex, test_bases[i], 6, a);
            if (res == NULL) {
                printf("gstr_b[%d]=NULL:ex=%ld:b0=%c\n", test_bases[i], (long)ex, buf[0]);
            } else {
                printf("gstr_b[%d]=%s:ex=%ld\n", test_bases[i], res, (long)ex);
            }
        }
    }

    /* Zero mantissa with huge exponent returns 0 (zero) */
    int rc_zexp = mpf_set_str(d, "0e999999999999999999999999", 10);
    printf("zero_huge_exp=%d:%.1f\n", rc_zexp, mpf_get_d(d));

    const double round_cases[] = {-3.75, -3.0, -0.5, 0.0, 0.5, 3.0, 3.75};
    for (size_t i = 0; i < sizeof(round_cases) / sizeof(round_cases[0]); i++) {
        mpf_set_d(a, round_cases[i]);
        mpf_ceil(b, a);
        mpf_floor(c, a);
        mpf_trunc(d, a);
        printf("rnd[%zu]:ceil=%.1f:floor=%.1f:trunc=%.1f:int=%d:ful=%d:fsl=%d:fui=%d:fsi=%d\n",
               i, mpf_get_d(b), mpf_get_d(c), mpf_get_d(d), mpf_integer_p(a),
               mpf_fits_ulong_p(a), mpf_fits_slong_p(a), mpf_fits_uint_p(a), mpf_fits_sint_p(a));
    }

    mpf_set_str(a, "18446744073709551615.5", 10);
    printf("fits_ul_max=%.1f ful=%d fsl=%d\n", mpf_get_d(a), mpf_fits_ulong_p(a), mpf_fits_slong_p(a));
    mpf_set_str(a, "-9223372036854775808.5", 10);
    printf("fits_sl_min fsl=%d\n", mpf_fits_slong_p(a));

    /* cmp variants */
    mpf_set_d(a, -5.25);
    mpz_set_si(z, -5);
    printf("cmps=%d:%d:%d:%d:sgn=%d\n",
           NORM_CMP(mpf_cmp_z(a, z)), NORM_CMP(mpf_cmp_d(a, -5.25)),
           NORM_CMP(mpf_cmp_ui(a, 0)), NORM_CMP(mpf_cmp_si(a, -6)), mpf_sgn(a));

    /* set_prec_raw contract */
    mp_bitcnt_t orig_p = mpf_get_prec(a);
    mpf_set_prec_raw(a, 64);
    mpf_set_d(a, 2.5);
    printf("raw_prec=%.17g\n", mpf_get_d(a));
    mpf_set_prec_raw(a, orig_p);

    /* 64-bit init2 precision truncation across the 2-limb -> 3-limb boundary */
    {
        mpf_t p1, p2, p_prev, inc;
        mpf_init2(p1, 64);
        mpf_init2(p2, 64);
        mpf_init2(p_prev, 64);
        mpf_init2(inc, 64);

        mpf_set_ui(p1, 1);
        mpf_mul_2exp(p1, p1, 128);
        mpf_set_ui(inc, 1);
        mpf_mul_2exp(inc, inc, 64);
        mpf_sub(p2, p1, inc);
        mpf_add(p1, p1, p2); /* 2^128 + (2^128 - 2^64) */
        mpf_set(p_prev, p1);

        mpf_div_2exp(inc, inc, 1); /* 2^63 */
        mpf_add(p1, p1, inc);

        mp_exp_t pex = 0;
        char *ps = mpf_get_str(NULL, &pex, 16, 0, p1);
        printf("prec64_cmp=%d:%s:%ld\n", NORM_CMP(mpf_cmp(p1, p_prev)), ps, (long)pex);
        void (*ff)(void *, size_t) = NULL;
        mp_get_memory_functions(NULL, NULL, &ff);
        ff(ps, strlen(ps) + 1);

        mpf_clears(p1, p2, p_prev, inc, NULL);
    }

    /* out_str / inp_str */
    FILE *fp = tmpfile();
    mpf_set_d(a, -12.5);
    size_t w1 = mpf_out_str(fp, 10, 6, a);
    fputc('\n', fp);
    mpf_set_d(b, 0.0);
    size_t w2 = mpf_out_str(fp, 10, 6, b);
    fputc('\n', fp);
    rewind(fp);
    size_t r1 = mpf_inp_str(c, fp, 10);
    size_t r2 = mpf_inp_str(d, fp, 10);
    printf("fio:w=%zu:%zu:r=%zu:%zu:c=%.17g:d=%.17g\n", w1, w2, r1, r2, mpf_get_d(c), mpf_get_d(d));
    fclose(fp);

    mpz_clear(z);
    mpf_clears(a, b, c, d, NULL);
    return 0;
}
