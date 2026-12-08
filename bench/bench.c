#define _POSIX_C_SOURCE 200809L
#include <gmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t rng = 0x9e3779b97f4a7c15ULL;
static uint64_t next_u64(void) {
    uint64_t z = (rng += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double elapsed_us(struct timespec t0, struct timespec t1) {
    double dt = (double)(t1.tv_sec - t0.tv_sec) * 1e6 + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-3;
    return dt;
}

static void fill_limbs(mp_limb_t *p, size_t n) {
    for (size_t i = 0; i < n; i++) p[i] = (mp_limb_t)next_u64();
    if (n > 0) p[n - 1] |= 1;
}

static volatile mp_limb_t sink = 0;

static double bench_mul(size_t n, int iters) {
    mp_limb_t *a = malloc(n * sizeof(mp_limb_t));
    mp_limb_t *b = malloc(n * sizeof(mp_limb_t));
    mp_limb_t *rp = malloc(2 * n * sizeof(mp_limb_t));
    fill_limbs(a, n);
    fill_limbs(b, n);
    mpn_mul_n(rp, a, b, (mp_size_t)n);

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < iters; i++) {
        a[0] ^= (mp_limb_t)i;
        mpn_mul_n(rp, a, b, (mp_size_t)n);
        sink ^= rp[0];
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    free(a);
    free(b);
    free(rp);
    return elapsed_us(t0, t1) / (double)iters;
}

static double bench_sqr(size_t n, int iters) {
    mp_limb_t *a = malloc(n * sizeof(mp_limb_t));
    mp_limb_t *rp = malloc(2 * n * sizeof(mp_limb_t));
    fill_limbs(a, n);
    mpn_sqr(rp, a, (mp_size_t)n);

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < iters; i++) {
        a[0] ^= (mp_limb_t)i;
        mpn_sqr(rp, a, (mp_size_t)n);
        sink ^= rp[0];
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    free(a);
    free(rp);
    return elapsed_us(t0, t1) / (double)iters;
}

static double bench_div(size_t dn, int iters) {
    size_t nn = 2 * dn;
    mp_limb_t *u = malloc(nn * sizeof(mp_limb_t));
    mp_limb_t *d = malloc(dn * sizeof(mp_limb_t));
    mp_limb_t *q = malloc((nn - dn + 1) * sizeof(mp_limb_t));
    mp_limb_t *r = malloc(dn * sizeof(mp_limb_t));
    fill_limbs(u, nn);
    fill_limbs(d, dn);
    d[dn - 1] |= (1ULL << 62);
    mpn_tdiv_qr(q, r, 0, u, (mp_size_t)nn, d, (mp_size_t)dn);

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < iters; i++) {
        u[0] ^= (mp_limb_t)i;
        mpn_tdiv_qr(q, r, 0, u, (mp_size_t)nn, d, (mp_size_t)dn);
        sink ^= q[0] ^ r[0];
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    free(u);
    free(d);
    free(q);
    free(r);
    return elapsed_us(t0, t1) / (double)iters;
}

static double bench_gcd(size_t n, int ext, int iters) {
    mp_limb_t *u0 = malloc(n * sizeof(mp_limb_t));
    mp_limb_t *v0 = malloc(n * sizeof(mp_limb_t));
    mp_limb_t *uw = malloc(n * sizeof(mp_limb_t));
    mp_limb_t *vw = malloc(n * sizeof(mp_limb_t));
    mp_limb_t *g = malloc(n * sizeof(mp_limb_t));
    mp_limb_t *s = malloc((n + 4) * sizeof(mp_limb_t));
    fill_limbs(u0, n);
    fill_limbs(v0, n);
    v0[0] |= 1;

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < iters; i++) {
        memcpy(uw, u0, n * sizeof(mp_limb_t));
        memcpy(vw, v0, n * sizeof(mp_limb_t));
        uw[0] ^= (mp_limb_t)(i * 2);
        if (ext) {
            mp_size_t sn = 0;
            sink ^= (mp_limb_t)mpn_gcdext(g, s, &sn, uw, (mp_size_t)n, vw, (mp_size_t)n);
        } else {
            sink ^= (mp_limb_t)mpn_gcd(g, uw, (mp_size_t)n, vw, (mp_size_t)n);
        }
        sink ^= g[0];
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    free(u0);
    free(v0);
    free(uw);
    free(vw);
    free(g);
    free(s);
    return elapsed_us(t0, t1) / (double)iters;
}

static double bench_str(size_t n, int is_set, int iters) {
    mp_limb_t *x0 = malloc(n * sizeof(mp_limb_t));
    mp_limb_t *xw = malloc((n + 4) * sizeof(mp_limb_t));
    unsigned char *sbuf = malloc(n * 22 + 32);
    fill_limbs(x0, n);
    memcpy(xw, x0, n * sizeof(mp_limb_t));
    size_t slen = mpn_get_str(sbuf, 10, xw, (mp_size_t)n);

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < iters; i++) {
        if (is_set) {
            sbuf[slen - 1] = (unsigned char)(i % 10);
            sink ^= (mp_limb_t)mpn_set_str(xw, sbuf, slen, 10);
        } else {
            memcpy(xw, x0, n * sizeof(mp_limb_t));
            xw[0] ^= (mp_limb_t)i;
            sink ^= (mp_limb_t)mpn_get_str(sbuf, 10, xw, (mp_size_t)n);
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    free(x0);
    free(xw);
    free(sbuf);
    return elapsed_us(t0, t1) / (double)iters;
}

static double bench_powm(mp_bitcnt_t bits, int iters) {
    gmp_randstate_t rs;
    gmp_randinit_default(rs);
    gmp_randseed_ui(rs, 1234567UL);
    mpz_t b, e, m, r;
    mpz_inits(b, e, m, r, NULL);
    mpz_urandomb(m, rs, bits);
    mpz_setbit(m, bits - 1);
    mpz_setbit(m, 0);
    mpz_urandomb(b, rs, bits);
    mpz_urandomb(e, rs, bits);
    mpz_powm(r, b, e, m);

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < iters; i++) {
        mpz_add_ui(b, b, 1UL);
        mpz_powm(r, b, e, m);
        sink ^= mpz_get_ui(r);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    mpz_clears(b, e, m, r, NULL);
    gmp_randclear(rs);
    return elapsed_us(t0, t1) / (double)iters;
}

int main(void) {
    struct { const char *name; double us; } rows[64];
    size_t nr = 0;

    const size_t mul_sizes[] = { 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768 };
    const int mul_iters[] =    { 8000, 4000, 2000, 800, 300, 120, 50, 20, 10, 5, 3, 2 };
    for (size_t i = 0; i < sizeof(mul_sizes) / sizeof(mul_sizes[0]); i++) {
        char buf[32];
        snprintf(buf, sizeof(buf), "mul_%zu", mul_sizes[i]);
        printf("%s %.3f\n", buf, bench_mul(mul_sizes[i], mul_iters[i]));
        nr++;
    }

    const size_t sqr_sizes[] = { 32, 128, 512, 2048, 8192 };
    const int sqr_iters[] =    { 4000, 1000, 160, 30, 8 };
    for (size_t i = 0; i < sizeof(sqr_sizes) / sizeof(sqr_sizes[0]); i++) {
        printf("sqr_%zu %.3f\n", sqr_sizes[i], bench_sqr(sqr_sizes[i], sqr_iters[i]));
    }

    const size_t div_sizes[] = { 32, 128, 512, 2048 };
    const int div_iters[] =    { 2000, 400, 50, 8 };
    for (size_t i = 0; i < sizeof(div_sizes) / sizeof(div_sizes[0]); i++) {
        printf("div_%zu %.3f\n", div_sizes[i], bench_div(div_sizes[i], div_iters[i]));
    }

    const size_t gcd_sizes[] = { 32, 128, 512 };
    const int gcd_iters[] =    { 500, 80, 10 };
    for (size_t i = 0; i < sizeof(gcd_sizes) / sizeof(gcd_sizes[0]); i++) {
        printf("gcd_%zu %.3f\n", gcd_sizes[i], bench_gcd(gcd_sizes[i], 0, gcd_iters[i]));
        printf("gcdext_%zu %.3f\n", gcd_sizes[i], bench_gcd(gcd_sizes[i], 1, gcd_iters[i]));
    }

    const size_t str_sizes[] = { 64, 256, 1024, 4096 };
    const int str_iters[] =    { 400, 80, 15, 3 };
    for (size_t i = 0; i < sizeof(str_sizes) / sizeof(str_sizes[0]); i++) {
        printf("get_str_%zu %.3f\n", str_sizes[i], bench_str(str_sizes[i], 0, str_iters[i]));
        printf("set_str_%zu %.3f\n", str_sizes[i], bench_str(str_sizes[i], 1, str_iters[i]));
    }

    printf("powm_2048 %.3f\n", bench_powm(2048, 8));
    printf("powm_4096 %.3f\n", bench_powm(4096, 3));
    (void)nr;
    return 0;
}
