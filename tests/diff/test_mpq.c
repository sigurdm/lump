#include <stdio.h>
#include <gmp.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define NORM_CMP(v) (((v) > 0) - ((v) < 0))

static uint64_t rng_state = 0x9988776655443322ULL;
static uint64_t next_u64(void) {
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void print_q(const char *tag, mpq_srcptr q) {
    char *s = mpq_get_str(NULL, 10, q);
    printf("%s:%s\n", tag, s);
    void (*ff)(void *, size_t) = NULL;
    mp_get_memory_functions(NULL, NULL, &ff);
    ff(s, strlen(s) + 1);
}

int main(void) {
    mpq_t a, b, c, t;
    mpq_inits(a, b, c, t, NULL);
    mpz_t z;
    mpz_init(z);

    print_q("init", a);

    /* canonicalize & set* */
    mpq_set_si(a, -24, 36);
    mpq_canonicalize(a);
    print_q("canon1", a);
    mpq_set_si(a, 0, 99);
    mpq_canonicalize(a);
    print_q("canon0", a);

    mpq_set_str(a, "-15/25", 10);
    mpq_canonicalize(a);
    print_q("str", a);
    printf("bad_str=%d\n", mpq_set_str(b, "12/34/56", 10));

    /* set_d / get_d including subnormals, negatives, huge, tiny */
    const double dvals[] = {0.0, -0.0, 0.5, -0.75, 1.0 / 3.0, 1e-320, -5e-318, 123456.125, -1e100};
    for (size_t i = 0; i < sizeof(dvals) / sizeof(dvals[0]); i++) {
        mpq_set_d(a, dvals[i]);
        print_q("set_d", a);
        printf("get_d[%zu]=%.17g\n", i, mpq_get_d(a));
    }

    /* Rational get_d truncation & overflow */
    mpq_set_ui(a, 1, 3);
    printf("get_d_1/3=%.17g\n", mpq_get_d(a));
    mpq_set_si(a, -1, 3);
    printf("get_d_-1/3=%.17g\n", mpq_get_d(a));
    mpq_set_ui(a, 1, 1);
    mpq_mul_2exp(a, a, 1025);
    printf("get_d_inf=%d\n", isinf(mpq_get_d(a)) ? 1 : 0);

    /* set_f */
    mpf_t f;
    mpf_init2(f, 128);
    mpf_set_d(f, -12.625);
    mpq_set_f(a, f);
    print_q("set_f", a);
    mpf_clear(f);

    /* Arithmetic + aliasing */
    for (int iter = 0; iter < 120; iter++) {
        long n1 = (long)(next_u64() % 2000) - 1000;
        unsigned long d1 = 1 + (unsigned long)(next_u64() % 500);
        long n2 = (long)(next_u64() % 2000) - 1000;
        unsigned long d2 = 1 + (unsigned long)(next_u64() % 500);
        if (iter % 15 == 0) n2 = 0;

        mpq_set_si(a, n1, d1); mpq_canonicalize(a);
        mpq_set_si(b, n2, d2); mpq_canonicalize(b);

        mpq_add(c, a, b);
        mpq_set(t, a); mpq_add(t, t, b);
        if (!mpq_equal(c, t)) return 1;
        if (iter < 20) print_q("add", c);

        mpq_sub(c, a, b);
        mpq_set(t, b); mpq_sub(t, a, t);
        if (!mpq_equal(c, t)) return 1;
        if (iter < 20) print_q("sub", c);

        mpq_mul(c, a, b);
        mpq_set(t, a); mpq_mul(t, t, t);
        if (iter < 20) print_q("mul", c);

        if (mpq_sgn(b) != 0) {
            mpq_div(c, a, b);
            mpq_set(t, b); mpq_div(t, a, t);
            if (!mpq_equal(c, t)) return 1;
            if (iter < 20) print_q("div", c);

            mpq_inv(c, b);
            mpq_set(t, b); mpq_inv(t, t);
            if (!mpq_equal(c, t)) return 1;
        }

        mpq_mul_2exp(c, a, (mp_bitcnt_t)(iter % 20));
        mpq_div_2exp(t, c, (mp_bitcnt_t)(iter % 20));
        if (!mpq_equal(a, t)) return 1;

        mpq_neg(c, a);
        mpq_abs(t, a);

        mpz_set_si(z, n2);
        printf("cmp=%d:%d:%d:%d:sgn=%d:eq=%d\n",
               NORM_CMP(mpq_cmp(a, b)), NORM_CMP(mpq_cmp_z(a, z)),
               NORM_CMP(mpq_cmp_ui(a, (unsigned long)iter, 7)),
               NORM_CMP(mpq_cmp_si(a, n2, d2)), mpq_sgn(a), mpq_equal(a, b));

        mpz_set_q(z, a);
        if (iter < 20) {
            char *zs = mpz_get_str(NULL, 10, z);
            printf("mpz_set_q=%s\n", zs);
            free(zs);
        }
    }

    /* get_num / get_den / set_num / set_den / swap */
    mpq_set_si(a, -7, 12);
    mpq_get_num(z, a);
    mpq_set_den(b, z);
    mpq_get_den(z, a);
    mpq_set_num(b, z);
    mpq_canonicalize(b);
    print_q("flip", b);
    mpq_swap(a, b);
    print_q("swapped", a);

    /* out_str / inp_str */
    FILE *fp = tmpfile();
    mpq_set_si(a, -17, 29);
    size_t w = mpq_out_str(fp, 10, a);
    fputc(' ', fp);
    mpq_set_si(b, 42, 1);
    size_t w2 = mpq_out_str(fp, 16, b);
    fputc('\n', fp);
    rewind(fp);
    size_t r1 = mpq_inp_str(c, fp, 10);
    size_t r2 = mpq_inp_str(t, fp, 16);
    printf("io:w=%zu:%zu:r=%zu:%zu:", w, w2, r1, r2);
    print_q("c", c);
    print_q("t", t);
    fclose(fp);

    mpz_clear(z);
    mpq_clears(a, b, c, t, NULL);
    return 0;
}
