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
    return (double)(t1.tv_sec - t0.tv_sec) * 1e6 + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-3;
}

#define LIMB_SCALE ((size_t)(64 / GMP_NUMB_BITS))
#define TOP_BIT_MASK ((mp_limb_t)1 << (GMP_NUMB_BITS - 2))

static void fill_limbs(mp_limb_t *p, size_t n) {
    for (size_t i = 0; i < n; i++) p[i] = (mp_limb_t)next_u64();
    if (n > 0) p[n - 1] |= 1;
}

/* Fill mpz deterministically from next_u64() so ours and refgmp test identical values
   regardless of mp_limb_t width (64-bit vs 32-bit on wasm32). */
static void fill_mpz_bits(mpz_t z, size_t bits) {
    size_t n = (bits + 63) / 64;
    uint64_t *buf = malloc(n * sizeof(uint64_t));
    for (size_t i = 0; i < n; i++) buf[i] = next_u64();
    size_t rem = bits % 64;
    if (rem != 0) {
        buf[n - 1] &= ((1ULL << rem) - 1ULL);
        buf[n - 1] |= (1ULL << (rem - 1));
    } else {
        buf[n - 1] |= (1ULL << 63);
    }
    mpz_import(z, n, -1, sizeof(uint64_t), 0, 0, buf);
    free(buf);
}

static volatile mp_limb_t sink = 0;

/* --- 1. Linear-time mpn primitives --- */

static double bench_linear(int kind, size_t n, int iters) {
    n *= LIMB_SCALE;
    mp_limb_t *a = malloc(n * sizeof(mp_limb_t));
    mp_limb_t *b = malloc(n * sizeof(mp_limb_t));
    mp_limb_t *rp = malloc(n * sizeof(mp_limb_t));
    fill_limbs(a, n);
    fill_limbs(b, n);
    memcpy(rp, a, n * sizeof(mp_limb_t));
    mp_limb_t s = (mp_limb_t)next_u64() | 1;

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < iters; i++) {
        a[0] ^= (mp_limb_t)i;
        mp_limb_t c = 0;
        if (kind == 0) {
            c = mpn_add_n(rp, a, b, (mp_size_t)n);
        } else if (kind == 1) {
            c = mpn_mul_1(rp, a, (mp_size_t)n, s);
        } else if (kind == 2) {
            c = mpn_addmul_1(rp, a, (mp_size_t)n, s);
        } else {
            c = mpn_lshift(rp, a, (mp_size_t)n, 17);
        }
        sink ^= rp[0] ^ c;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    free(a);
    free(b);
    free(rp);
    return elapsed_us(t0, t1) / (double)iters;
}

/* --- 2. Multiplication & squaring (balanced, small ECC, non-pow2, unbalanced, large) --- */

static double bench_mul(size_t n, int iters) {
    n *= LIMB_SCALE;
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

static double bench_mul_unbal(size_t n1, size_t n2, int iters) {
    n1 *= LIMB_SCALE;
    n2 *= LIMB_SCALE;
    mp_limb_t *a = malloc(n1 * sizeof(mp_limb_t));
    mp_limb_t *b = malloc(n2 * sizeof(mp_limb_t));
    mp_limb_t *rp = malloc((n1 + n2) * sizeof(mp_limb_t));
    fill_limbs(a, n1);
    fill_limbs(b, n2);
    mpn_mul(rp, a, (mp_size_t)n1, b, (mp_size_t)n2);

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < iters; i++) {
        a[0] ^= (mp_limb_t)i;
        mpn_mul(rp, a, (mp_size_t)n1, b, (mp_size_t)n2);
        sink ^= rp[0];
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    free(a);
    free(b);
    free(rp);
    return elapsed_us(t0, t1) / (double)iters;
}

static double bench_sqr(size_t n, int iters) {
    n *= LIMB_SCALE;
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

/* --- 3. Division (balanced 2n/n, unbalanced nn/dn, exact division) --- */

static double bench_div_shape(size_t nn, size_t dn, int iters) {
    nn *= LIMB_SCALE;
    dn *= LIMB_SCALE;
    mp_limb_t *u = malloc(nn * sizeof(mp_limb_t));
    mp_limb_t *d = malloc(dn * sizeof(mp_limb_t));
    mp_limb_t *q = malloc((nn - dn + 1) * sizeof(mp_limb_t));
    mp_limb_t *r = malloc(dn * sizeof(mp_limb_t));
    fill_limbs(u, nn);
    fill_limbs(d, dn);
    d[dn - 1] |= TOP_BIT_MASK;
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

static double bench_div(size_t dn, int iters) {
    return bench_div_shape(2 * dn, dn, iters);
}

static double bench_divexact(size_t dn, int iters) {
    mpz_t q_true, d, num, q;
    mpz_inits(q_true, d, num, q, NULL);
    fill_mpz_bits(q_true, dn * 64);
    fill_mpz_bits(d, dn * 64);
    mpz_mul(num, q_true, d);
    mpz_divexact(q, num, d);

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < iters; i++) {
        mpz_add(num, num, d);
        mpz_divexact(q, num, d);
        sink ^= mpz_get_ui(q);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    mpz_clears(q_true, d, num, q, NULL);
    return elapsed_us(t0, t1) / (double)iters;
}

/* --- 4. GCD, GCDEXT, modular inverse, Jacobi --- */

static double bench_gcd(size_t n, int ext, int iters) {
    n *= LIMB_SCALE;
    mp_limb_t *u0 = malloc(n * sizeof(mp_limb_t));
    mp_limb_t *v0 = malloc(n * sizeof(mp_limb_t));
    /* mpn_gcdext requires room for un + 1 and vn + 1 limbs in up/vp. */
    mp_limb_t *uw = malloc((n + 1) * sizeof(mp_limb_t));
    mp_limb_t *vw = malloc((n + 1) * sizeof(mp_limb_t));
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
        uw[n] = 0;
        vw[n] = 0;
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

static double bench_invert(size_t bits, int iters) {
    mpz_t a, m, r;
    mpz_inits(a, m, r, NULL);
    fill_mpz_bits(m, bits);
    mpz_nextprime(m, m);
    fill_mpz_bits(a, bits - 1);
    mpz_invert(r, a, m);

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < iters; i++) {
        mpz_add_ui(a, a, 2UL);
        int ok = mpz_invert(r, a, m);
        sink ^= (mp_limb_t)ok ^ mpz_get_ui(r);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    mpz_clears(a, m, r, NULL);
    return elapsed_us(t0, t1) / (double)iters;
}

static double bench_jacobi(size_t bits, int iters) {
    mpz_t a, b;
    mpz_inits(a, b, NULL);
    fill_mpz_bits(a, bits);
    fill_mpz_bits(b, bits);
    mpz_setbit(b, 0);

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < iters; i++) {
        mpz_add_ui(a, a, 1UL);
        sink ^= (mp_limb_t)(mpz_jacobi(a, b) + 2);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    mpz_clears(a, b, NULL);
    return elapsed_us(t0, t1) / (double)iters;
}

/* --- 5. Radix conversions & formatted I/O --- */

static double bench_str_base(size_t n, int base, int is_set, int iters) {
    n *= LIMB_SCALE;
    mp_limb_t *x0 = malloc(n * sizeof(mp_limb_t));
    mp_limb_t *xw = malloc((n + 4) * sizeof(mp_limb_t));
    unsigned char *sbuf = malloc(n * GMP_NUMB_BITS + 64);
    fill_limbs(x0, n);
    memcpy(xw, x0, n * sizeof(mp_limb_t));
    size_t slen = mpn_get_str(sbuf, base, xw, (mp_size_t)n);

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < iters; i++) {
        if (is_set) {
            sbuf[slen - 1] = (unsigned char)(i % base);
            sink ^= (mp_limb_t)mpn_set_str(xw, sbuf, slen, base);
        } else {
            memcpy(xw, x0, n * sizeof(mp_limb_t));
            xw[0] ^= (mp_limb_t)i;
            sink ^= (mp_limb_t)mpn_get_str(sbuf, base, xw, (mp_size_t)n);
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    free(x0);
    free(xw);
    free(sbuf);
    return elapsed_us(t0, t1) / (double)iters;
}

static double bench_str(size_t n, int is_set, int iters) {
    return bench_str_base(n, 10, is_set, iters);
}

static double bench_snprintf(int is_float, size_t bits, int iters) {
    char buf[16384];
    mpz_t z;
    mpf_t f;
    mpz_init(z);
    mpf_init2(f, bits);
    fill_mpz_bits(z, bits);
    mpf_set_z(f, z);
    mpf_div_ui(f, f, 3UL);

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < iters; i++) {
        int n = 0;
        if (is_float) {
            n = gmp_snprintf(buf, sizeof(buf), "%.60Ff", f);
        } else {
            mpz_add_ui(z, z, 1UL);
            n = gmp_snprintf(buf, sizeof(buf), "%Zd", z);
        }
        sink ^= (mp_limb_t)n ^ (mp_limb_t)(unsigned char)buf[0];
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    mpz_clear(z);
    mpf_clear(f);
    return elapsed_us(t0, t1) / (double)iters;
}

/* --- 6. Modular exponentiation (public, RSA verify, even modulus, constant-time) --- */

static double bench_powm_mode(size_t bits, int mode, int iters) {
    /* mode 0: odd full exp; 1: odd e=65537; 2: even mod (CRT); 3: mpz_powm_sec */
    mpz_t b, e, m, r;
    mpz_inits(b, e, m, r, NULL);
    fill_mpz_bits(m, bits);
    if (mode == 2) {
        mpz_clrbit(m, 0);
        mpz_clrbit(m, 1);
        mpz_clrbit(m, 2);
        mpz_setbit(m, 3);
    } else {
        mpz_setbit(m, 0);
    }
    fill_mpz_bits(b, bits - 1);
    if (mode == 1) {
        mpz_set_ui(e, 65537UL);
    } else {
        fill_mpz_bits(e, bits);
    }
    if (mode == 3) {
        mpz_powm_sec(r, b, e, m);
    } else {
        mpz_powm(r, b, e, m);
    }

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < iters; i++) {
        mpz_add_ui(b, b, 1UL);
        if (mode == 3) {
            mpz_powm_sec(r, b, e, m);
        } else {
            mpz_powm(r, b, e, m);
        }
        sink ^= mpz_get_ui(r);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    mpz_clears(b, e, m, r, NULL);
    return elapsed_us(t0, t1) / (double)iters;
}

static double bench_sec_mul(size_t n, int iters) {
    n *= LIMB_SCALE;
    mp_limb_t *a = malloc(n * sizeof(mp_limb_t));
    mp_limb_t *b = malloc(n * sizeof(mp_limb_t));
    mp_limb_t *rp = malloc(2 * n * sizeof(mp_limb_t));
    mp_size_t itch = mpn_sec_mul_itch((mp_size_t)n, (mp_size_t)n);
    mp_limb_t *tp = malloc(((size_t)itch + 1) * sizeof(mp_limb_t));
    fill_limbs(a, n);
    fill_limbs(b, n);
    mpn_sec_mul(rp, a, (mp_size_t)n, b, (mp_size_t)n, tp);

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < iters; i++) {
        a[0] ^= (mp_limb_t)i;
        mpn_sec_mul(rp, a, (mp_size_t)n, b, (mp_size_t)n, tp);
        sink ^= rp[0];
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    free(a);
    free(b);
    free(rp);
    free(tp);
    return elapsed_us(t0, t1) / (double)iters;
}

/* --- 7. Roots, primality, and combinatorics --- */

static double bench_sqrt(size_t n, int iters) {
    n *= LIMB_SCALE;
    mp_limb_t *a = malloc(n * sizeof(mp_limb_t));
    mp_limb_t *s = malloc(((n + 1) / 2 + 1) * sizeof(mp_limb_t));
    mp_limb_t *r = malloc(n * sizeof(mp_limb_t));
    fill_limbs(a, n);
    a[n - 1] |= TOP_BIT_MASK;
    mpn_sqrtrem(s, r, a, (mp_size_t)n);

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < iters; i++) {
        a[0] ^= (mp_limb_t)i;
        mp_size_t rn = mpn_sqrtrem(s, r, a, (mp_size_t)n);
        sink ^= s[0] ^ (mp_limb_t)rn;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    free(a);
    free(s);
    free(r);
    return elapsed_us(t0, t1) / (double)iters;
}

static double bench_root3(size_t limbs, int iters) {
    mpz_t a, r;
    mpz_inits(a, r, NULL);
    fill_mpz_bits(a, limbs * 64);
    mpz_root(r, a, 3UL);

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < iters; i++) {
        mpz_add_ui(a, a, 1UL);
        int exact = mpz_root(r, a, 3UL);
        sink ^= mpz_get_ui(r) ^ (mp_limb_t)exact;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    mpz_clears(a, r, NULL);
    return elapsed_us(t0, t1) / (double)iters;
}

static double bench_probab_prime(size_t bits, int iters) {
    mpz_t p;
    mpz_init(p);
    fill_mpz_bits(p, bits);
    mpz_nextprime(p, p);
    mpz_probab_prime_p(p, 25);

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < iters; i++) {
        sink ^= (mp_limb_t)mpz_probab_prime_p(p, 25);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    mpz_clear(p);
    return elapsed_us(t0, t1) / (double)iters;
}

static double bench_nextprime(size_t bits, int iters) {
    mpz_t start, cur;
    mpz_inits(start, cur, NULL);
    fill_mpz_bits(start, bits);
    mpz_nextprime(cur, start);

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < iters; i++) {
        mpz_add_ui(start, start, 2UL);
        mpz_nextprime(cur, start);
        sink ^= mpz_get_ui(cur);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    mpz_clears(start, cur, NULL);
    return elapsed_us(t0, t1) / (double)iters;
}

static double bench_comb(int kind, unsigned long a, unsigned long b, int iters) {
    mpz_t r;
    mpz_init(r);
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < iters; i++) {
        if (kind == 0) {
            mpz_fac_ui(r, a);
        } else if (kind == 1) {
            mpz_bin_uiui(r, a, b);
        } else {
            mpz_fib_ui(r, a);
        }
        sink ^= mpz_get_ui(r);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    mpz_clear(r);
    return elapsed_us(t0, t1) / (double)iters;
}

/* --- 8. Rational (mpq) and floating-point (mpf) --- */

static double bench_mpq(int is_mul, size_t limbs, int iters) {
    mpq_t a, b, r;
    mpq_inits(a, b, r, NULL);
    fill_mpz_bits(mpq_numref(a), limbs * 64);
    fill_mpz_bits(mpq_denref(a), limbs * 64);
    fill_mpz_bits(mpq_numref(b), limbs * 64);
    fill_mpz_bits(mpq_denref(b), limbs * 64);
    mpq_canonicalize(a);
    mpq_canonicalize(b);

    /* Adding den to num preserves gcd(num, den) == 1 so `a` stays canonical every iteration. */
    mpz_t a_num_init;
    mpz_init_set(a_num_init, mpq_numref(a));

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < iters; i++) {
        if ((i & 63) == 0) {
            mpz_set(mpq_numref(a), a_num_init);
        } else {
            mpz_add(mpq_numref(a), mpq_numref(a), mpq_denref(a));
        }
        if (is_mul) {
            mpq_mul(r, a, b);
        } else {
            mpq_add(r, a, b);
        }
        sink ^= mpz_get_ui(mpq_numref(r));
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    mpz_clear(a_num_init);
    mpq_clears(a, b, r, NULL);
    return elapsed_us(t0, t1) / (double)iters;
}

static double bench_mpf(int kind, size_t bits, int iters) {
    /* kind 0: mul, 1: div, 2: sqrt */
    mpz_t za, zb;
    mpf_t a, b, r;
    mpz_inits(za, zb, NULL);
    mpf_init2(a, bits);
    mpf_init2(b, bits);
    mpf_init2(r, bits);
    fill_mpz_bits(za, bits);
    fill_mpz_bits(zb, bits);
    mpf_set_z(a, za);
    mpf_set_z(b, zb);

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < iters; i++) {
        if (kind == 0) {
            mpf_mul(r, a, b);
        } else if (kind == 1) {
            mpf_div(r, a, b);
        } else {
            mpf_sqrt(r, a);
        }
        sink ^= (mp_limb_t)mpf_get_ui(r);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    mpz_clears(za, zb, NULL);
    mpf_clears(a, b, r, NULL);
    return elapsed_us(t0, t1) / (double)iters;
}

int main(void) {
    /* 1. Linear-time mpn primitives */
    printf("add_n_64 %.3f\n", bench_linear(0, 64, 100000));
    printf("add_n_1024 %.3f\n", bench_linear(0, 1024, 20000));
    printf("mul_1_64 %.3f\n", bench_linear(1, 64, 50000));
    printf("mul_1_1024 %.3f\n", bench_linear(1, 1024, 10000));
    printf("addmul_1_64 %.3f\n", bench_linear(2, 64, 50000));
    printf("addmul_1_1024 %.3f\n", bench_linear(2, 1024, 10000));
    printf("lshift_64 %.3f\n", bench_linear(3, 64, 100000));
    printf("lshift_1024 %.3f\n", bench_linear(3, 1024, 20000));

    /* 2. Multiplication: small ECC, balanced power-of-2, non-power-of-2, unbalanced, large */
    const size_t mul_sizes[] = { 4, 6, 8, 16, 32, 64, 128, 256, 300, 512, 1024, 1500, 2048, 4096, 6000, 8192, 16384, 32768, 131072 };
    const int mul_iters[] =    { 60000, 30000, 20000, 8000, 4000, 2000, 800, 300, 250, 120, 50, 30, 20, 10, 6, 5, 3, 2, 1 };
    for (size_t i = 0; i < sizeof(mul_sizes) / sizeof(mul_sizes[0]); i++) {
        printf("mul_%zu %.3f\n", mul_sizes[i], bench_mul(mul_sizes[i], mul_iters[i]));
    }
    printf("mul_unb_64x16 %.3f\n", bench_mul_unbal(64, 16, 4000));
    printf("mul_unb_512x128 %.3f\n", bench_mul_unbal(512, 128, 300));
    printf("mul_unb_1000x200 %.3f\n", bench_mul_unbal(1000, 200, 150));
    printf("mul_unb_4096x1024 %.3f\n", bench_mul_unbal(4096, 1024, 20));

    /* 3. Squaring */
    const size_t sqr_sizes[] = { 4, 8, 32, 128, 300, 512, 2048, 8192 };
    const int sqr_iters[] =    { 60000, 25000, 4000, 1000, 300, 160, 30, 8 };
    for (size_t i = 0; i < sizeof(sqr_sizes) / sizeof(sqr_sizes[0]); i++) {
        printf("sqr_%zu %.3f\n", sqr_sizes[i], bench_sqr(sqr_sizes[i], sqr_iters[i]));
    }

    /* 4. Division (balanced, unbalanced, exact) */
    const size_t div_sizes[] = { 4, 8, 32, 128, 512, 2048, 8192 };
    const int div_iters[] =    { 30000, 10000, 2000, 400, 50, 8, 2 };
    for (size_t i = 0; i < sizeof(div_sizes) / sizeof(div_sizes[0]); i++) {
        printf("div_%zu %.3f\n", div_sizes[i], bench_div(div_sizes[i], div_iters[i]));
    }
    printf("div_4n_n_128 %.3f\n", bench_div_shape(512, 128, 150));
    printf("div_n_1_256 %.3f\n", bench_div_shape(256, 1, 5000));
    printf("div_n_2_256 %.3f\n", bench_div_shape(256, 2, 3000));
    printf("divexact_32 %.3f\n", bench_divexact(32, 2000));
    printf("divexact_256 %.3f\n", bench_divexact(256, 200));
    printf("divexact_2048 %.3f\n", bench_divexact(2048, 15));

    /* 5. GCD, GCDEXT, modular inverse, Jacobi */
    const size_t gcd_sizes[] = { 4, 32, 128, 512, 2048 };
    const int gcd_iters[] =    { 6000, 500, 80, 10, 2 };
    for (size_t i = 0; i < sizeof(gcd_sizes) / sizeof(gcd_sizes[0]); i++) {
        printf("gcd_%zu %.3f\n", gcd_sizes[i], bench_gcd(gcd_sizes[i], 0, gcd_iters[i]));
        printf("gcdext_%zu %.3f\n", gcd_sizes[i], bench_gcd(gcd_sizes[i], 1, gcd_iters[i]));
    }
    printf("invert_256 %.3f\n", bench_invert(256, 4000));
    printf("invert_2048 %.3f\n", bench_invert(2048, 300));
    printf("jacobi_256 %.3f\n", bench_jacobi(256, 8000));
    printf("jacobi_2048 %.3f\n", bench_jacobi(2048, 600));

    /* 6. Radix conversion & formatted I/O */
    const size_t str_sizes[] = { 8, 64, 256, 1024, 4096 };
    const int str_iters[] =    { 5000, 400, 80, 15, 3 };
    for (size_t i = 0; i < sizeof(str_sizes) / sizeof(str_sizes[0]); i++) {
        printf("get_str_%zu %.3f\n", str_sizes[i], bench_str(str_sizes[i], 0, str_iters[i]));
        printf("set_str_%zu %.3f\n", str_sizes[i], bench_str(str_sizes[i], 1, str_iters[i]));
    }
    printf("get_str_hex_1024 %.3f\n", bench_str_base(1024, 16, 0, 1000));
    printf("set_str_hex_1024 %.3f\n", bench_str_base(1024, 16, 1, 1000));
    printf("get_str_b36_1024 %.3f\n", bench_str_base(1024, 36, 0, 15));
    printf("set_str_b36_1024 %.3f\n", bench_str_base(1024, 36, 1, 15));
    printf("snprintf_z_256 %.3f\n", bench_snprintf(0, 256, 5000));
    printf("snprintf_f_256 %.3f\n", bench_snprintf(1, 256, 2000));

    /* 7. Modular exponentiation (public, RSA verify, even mod, constant-time) */
    printf("powm_2048 %.3f\n", bench_powm_mode(2048, 0, 8));
    printf("powm_4096 %.3f\n", bench_powm_mode(4096, 0, 3));
    printf("powm_2048_e65537 %.3f\n", bench_powm_mode(2048, 1, 200));
    printf("powm_2048_even %.3f\n", bench_powm_mode(2048, 2, 6));
    printf("powm_sec_1024 %.3f\n", bench_powm_mode(1024, 3, 15));
    printf("powm_sec_2048 %.3f\n", bench_powm_mode(2048, 3, 4));
    printf("sec_mul_32 %.3f\n", bench_sec_mul(32, 3000));

    /* 8. Roots, primality, and combinatorics */
    printf("sqrt_64 %.3f\n", bench_sqrt(64, 1500));
    printf("sqrt_1024 %.3f\n", bench_sqrt(1024, 50));
    printf("sqrt_4096 %.3f\n", bench_sqrt(4096, 8));
    printf("root3_256 %.3f\n", bench_root3(256, 100));
    printf("root3_1024 %.3f\n", bench_root3(1024, 15));
    printf("prime_p_512 %.3f\n", bench_probab_prime(512, 30));
    printf("prime_p_1024 %.3f\n", bench_probab_prime(1024, 6));
    printf("nextprime_512 %.3f\n", bench_nextprime(512, 6));
    printf("fac_10000 %.3f\n", bench_comb(0, 10000, 0, 30));
    printf("bin_4000_2000 %.3f\n", bench_comb(1, 4000, 2000, 100));
    printf("fib_100000 %.3f\n", bench_comb(2, 100000, 0, 80));

    /* 9. Higher-level mpq and mpf */
    printf("mpq_add_16 %.3f\n", bench_mpq(0, 16, 1000));
    printf("mpq_mul_16 %.3f\n", bench_mpq(1, 16, 1500));
    printf("mpf_mul_256 %.3f\n", bench_mpf(0, 256, 40000));
    printf("mpf_mul_4096 %.3f\n", bench_mpf(0, 4096, 2000));
    printf("mpf_div_256 %.3f\n", bench_mpf(1, 256, 20000));
    printf("mpf_div_4096 %.3f\n", bench_mpf(1, 4096, 500));
    printf("mpf_sqrt_256 %.3f\n", bench_mpf(2, 256, 20000));
    printf("mpf_sqrt_4096 %.3f\n", bench_mpf(2, 4096, 800));
    return 0;
}
