#include <gmp.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void print_mpz(const char *tag, mpz_srcptr x) {
    char *s = mpz_get_str(NULL, 10, x);
    printf("%s:%s\n", tag, s);
    void (*free_fn)(void *, size_t) = NULL;
    mp_get_memory_functions(NULL, NULL, &free_fn);
    free_fn(s, strlen(s) + 1);
}

int main(void) {
    mpz_t a, b, c;
    mpz_inits(a, b, c, NULL);
    print_mpz("inits", a);

    mpz_t arr[3];
    mpz_array_init(arr[0], 3, 128);
    mpz_set_si(arr[0], -42);
    mpz_set_ui(arr[2], 999999999UL);
    print_mpz("arr0", arr[0]);
    print_mpz("arr2", arr[2]);

    mpz_t d;
    mpz_init2(d, 256);
    mpz_set_si(d, LONG_MIN);
    print_mpz("lmin", d);
    printf("get_si_lmin=%ld get_ui_lmin=%lu\n", mpz_get_si(d), mpz_get_ui(d));

    mpz_set_si(d, LONG_MAX);
    print_mpz("lmax", d);
    printf("get_si_lmax=%ld get_ui_lmax=%lu\n", mpz_get_si(d), mpz_get_ui(d));

    mpz_sub_ui(a, d, 0);
    mpz_add_ui(a, a, 1); /* LONG_MAX + 1 */
    printf("lmax+1_si=%ld\n", mpz_get_si(a));

    mpz_set_si(a, LONG_MIN);
    mpz_sub_ui(a, a, 1); /* LONG_MIN - 1 */
    printf("lmin-1_si=%ld\n", mpz_get_si(a));

    /* -(2^64 + 5) and +(2^64 + 5) */
    mpz_set_str(a, "-18446744073709551621", 10);
    printf("neg2_64+5_si=%ld\n", mpz_get_si(a));
    mpz_neg(a, a);
    printf("pos2_64+5_si=%ld\n", mpz_get_si(a));

    /* roinit_n and MPZ_ROINIT_N */
    static const mp_limb_t ro_limbs[2] = {0x123456789abcdef0ULL, 0xfedcba9876543210ULL};
    mpz_t ro1;
    mpz_srcptr rop = mpz_roinit_n(ro1, ro_limbs, -2);
    print_mpz("roinit", rop);
    mpz_t ro2 = MPZ_ROINIT_N((mp_ptr)ro_limbs, 2);
    print_mpz("ro_macro", ro2);

    /* set_d, get_d, get_d_2exp */
    const double dvals[] = {0.0, -0.0, 0.5, -0.999, 1.0, -1.5, 123456.789,
                            (double)(1ULL << 53), (double)((1ULL << 53) + 2), -1e25, 1e100};
    for (size_t i = 0; i < sizeof(dvals) / sizeof(dvals[0]); i++) {
        mpz_set_d(a, dvals[i]);
        print_mpz("set_d", a);
        signed long exp2 = 0;
        double m = mpz_get_d_2exp(&exp2, a);
        printf("d2exp:%zu:%.17g:%ld:%.17g\n", i, m, exp2, mpz_get_d(a));
    }

    /* 2^53 + 1 truncation toward zero in get_d */
    mpz_set_ui(a, (1ULL << 53) + 1ULL);
    mpz_mul_2exp(b, a, 10);
    mpz_add_ui(b, b, 1023);
    printf("get_d_trunc:%.17g:%.17g\n", mpz_get_d(a), mpz_get_d(b));

    /* Overflow to +inf/-inf */
    mpz_set_ui(a, 1);
    mpz_mul_2exp(a, a, 1025);
    printf("get_d_inf:%d\n", isinf(mpz_get_d(a)) ? 1 : 0);
    mpz_neg(a, a);
    printf("get_d_ninf:%d\n", isinf(mpz_get_d(a)) && mpz_get_d(a) < 0 ? 1 : 0);

    /* set_str / init_set_str / get_str */
    const struct {
        const char *s;
        int base;
    } str_tests[] = {
        {"0", 0},
        {"-0", 0},
        {"  -0x 1a2b 3c4d  ", 0},
        {"  0b11010101 ", 0},
        {"0777", 0},
        {"+123", 10},
        {"0x", 0},
        {"", 10},
        {"   ", 0},
        {"-", 10},
        {"Zz10", 36},
        {"AaZz09", 62},
        {"-987654321098765432109876543210", 10},
    };
    for (size_t i = 0; i < sizeof(str_tests) / sizeof(str_tests[0]); i++) {
        mpz_t tmp;
        int rc = mpz_init_set_str(tmp, str_tests[i].s, str_tests[i].base);
        printf("set_str[%zu]=%d", i, rc);
        if (rc == 0) {
            char buf[256];
            mpz_get_str(buf, 10, tmp);
            printf(":%s", buf);
            mpz_get_str(buf, -16, tmp);
            printf(":%s", buf);
            mpz_get_str(buf, 62, tmp);
            printf(":%s", buf);
        }
        putchar('\n');
        mpz_clear(tmp);
    }

    /* fits_*_p around all type boundaries */
    const char *fit_strs[] = {
        "0", "-1", "1", "-32768", "-32769", "32767", "32768", "65535", "65536",
        "-2147483648", "-2147483649", "2147483647", "2147483648", "4294967295", "4294967296",
        "-9223372036854775808", "-9223372036854775809",
        "9223372036854775807", "9223372036854775808",
        "18446744073709551615", "18446744073709551616",
    };
    for (size_t i = 0; i < sizeof(fit_strs) / sizeof(fit_strs[0]); i++) {
        mpz_set_str(a, fit_strs[i], 10);
        printf("fits[%zu]:ul=%d:sl=%d:ui=%d:si=%d:us=%d:ss=%d:odd=%d:even=%d:sz=%zu:l0=%016lx\n",
               i,
               mpz_fits_ulong_p(a), mpz_fits_slong_p(a),
               mpz_fits_uint_p(a), mpz_fits_sint_p(a),
               mpz_fits_ushort_p(a), mpz_fits_sshort_p(a),
               mpz_odd_p(a), mpz_even_p(a),
               mpz_size(a), (unsigned long)mpz_getlimbn(a, 0));
    }

    /* limbs_write / limbs_modify / limbs_finish / limbs_read */
    mp_ptr lp = mpz_limbs_write(a, 3);
    lp[0] = 0x1111111111111111ULL;
    lp[1] = 0x2222222222222222ULL;
    lp[2] = 0ULL;
    mpz_limbs_finish(a, -3);
    print_mpz("limbs_w", a);
    lp = mpz_limbs_modify(a, 4);
    lp[3] = 5;
    mpz_limbs_finish(a, 4);
    print_mpz("limbs_m", a);
    mp_srcptr rdp = mpz_limbs_read(a);
    printf("limbs_r:%016lx:%016lx\n", (unsigned long)rdp[0], (unsigned long)rdp[3]);

    /* swap & realloc2 */
    mpz_set_si(b, 777);
    mpz_swap(a, b);
    print_mpz("swap_a", a);
    print_mpz("swap_b", b);
    mpz_realloc2(b, 512);
    print_mpz("realloc2_b", b);
    mpz_realloc2(b, 64);
    print_mpz("realloc2_shrink_b", b);

    /* sizeinbase */
    mpz_set_ui(a, 0);
    printf("sib0=%zu\n", mpz_sizeinbase(a, 10));
    mpz_set_str(a, "-123456789012345678901234567890", 10);
    printf("sib2=%zu sib16=%zu\n", mpz_sizeinbase(a, 2), mpz_sizeinbase(a, 16));
    size_t sib10 = mpz_sizeinbase(a, 10);
    printf("sib10_ok=%d\n", (sib10 == 30 || sib10 == 31) ? 1 : 0);

    mpz_clears(a, b, c, d, NULL);
    return 0;
}
