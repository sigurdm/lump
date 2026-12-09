#include <stdio.h>
#include <gmp.h>

#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint64_t h1;
    uint64_t h2;
} Digest128;

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static Digest128 d128_init(void) {
    Digest128 d = { 0xcbf29ce484222325ULL, 0x9e3779b97f4a7c15ULL };
    return d;
}

static void d128_u64(Digest128 *d, uint64_t x) {
    d->h1 ^= x;
    d->h1 *= 0x100000001b3ULL;
    uint64_t m = x ^ 0x517cc1b727220a95ULL;
    m = (m ^ (m >> 30)) * 0xbf58476d1ce4e5b9ULL;
    d->h2 = (d->h2 ^ m) * 0x9e3779b97f4a7c15ULL;
    d->h2 ^= d->h2 >> 29;
}

static void d128_bytes(Digest128 *d, const unsigned char *p, size_t n) {
    d128_u64(d, (uint64_t)n);
    size_t i = 0;
    while (i + 8 <= n) {
        uint64_t w = 0;
        for (size_t k = 0; k < 8; k++) {
            w |= ((uint64_t)p[i + k]) << (k * 8);
        }
        d128_u64(d, w);
        i += 8;
    }
    if (i < n) {
        uint64_t tail = 0;
        for (size_t k = 0; i + k < n; k++) {
            tail |= ((uint64_t)p[i + k]) << (k * 8);
        }
        d128_u64(d, tail ^ 0xa5a5a5a55a5a5a5aULL);
    }
}

static void d128_z(Digest128 *d, mpz_srcptr z) {
    size_t sz = mpz_size(z);
    int sgn = mpz_sgn(z);
    d128_u64(d, (uint64_t)(sgn + 2));
    d128_u64(d, (uint64_t)sz);
    for (size_t i = 0; i < sz; i++) {
        d128_u64(d, (uint64_t)mpz_getlimbn(z, (mp_size_t)i));
    }
}

static void free_gmp_str(char *s) {
    if (!s) return;
    void (*free_fn)(void *, size_t) = NULL;
    mp_get_memory_functions(NULL, NULL, &free_fn);
    free_fn(s, strlen(s) + 1);
}

static void fill_adv_limbs(uint64_t *rng, mp_limb_t *out, size_t n, int force_nonzero_top) {
    if (n == 0) return;
    uint64_t mode = splitmix64(rng) % 7;
    if (mode == 0) {
        for (size_t i = 0; i < n; i++) out[i] = (mp_limb_t)splitmix64(rng);
    } else if (mode == 1) {
        for (size_t i = 0; i < n; i++) out[i] = ~(mp_limb_t)0;
        if ((splitmix64(rng) & 1) && n > 1) {
            size_t idx = (size_t)(splitmix64(rng) % n);
            out[idx] = (mp_limb_t)splitmix64(rng);
        }
    } else if (mode == 2) {
        memset(out, 0, n * sizeof(mp_limb_t));
        out[0] = (splitmix64(rng) & 1) ? 1 : (mp_limb_t)splitmix64(rng);
        out[n - 1] = ((mp_limb_t)1 << 63) | (mp_limb_t)(splitmix64(rng) & 0xff);
    } else if (mode == 3) {
        mp_limb_t pat = (splitmix64(rng) & 1) ? (mp_limb_t)0xaaaaaaaaaaaaaaaaULL : (mp_limb_t)0x5555555555555555ULL;
        for (size_t i = 0; i < n; i++) out[i] = pat;
        out[0] ^= (mp_limb_t)splitmix64(rng);
    } else if (mode == 4) {
        /* Small top limb 1..15 to hit hi == 0 with tmp >= 2*m cases */
        for (size_t i = 0; i + 1 < n; i++) out[i] = (mp_limb_t)splitmix64(rng);
        out[n - 1] = (mp_limb_t)(1 + (splitmix64(rng) % 15));
    } else if (mode == 5) {
        /* Near 2^k +/- delta */
        mp_limb_t fill = (splitmix64(rng) & 1) ? ~(mp_limb_t)0 : (mp_limb_t)0;
        for (size_t i = 0; i + 1 < n; i++) out[i] = fill;
        out[n - 1] = (fill == 0) ? 1 : ~(mp_limb_t)0;
        out[0] ^= (mp_limb_t)(splitmix64(rng) & 0xff);
    } else {
        /* Alternating 1..24-bit runs */
        uint64_t bit = splitmix64(rng) & 1;
        unsigned run = 1 + (unsigned)(splitmix64(rng) % 24);
        for (size_t i = 0; i < n; i++) {
            uint64_t w = 0;
            for (unsigned b = 0; b < 64; b++) {
                if (run == 0) {
                    bit ^= 1;
                    run = 1 + (unsigned)(splitmix64(rng) % 24);
                }
                w |= bit << b;
                run--;
            }
            out[i] = (mp_limb_t)w;
        }
    }
    if (force_nonzero_top && out[n - 1] == 0) {
        out[n - 1] = (mp_limb_t)(1 | (splitmix64(rng) & 0xff));
    }
}

static void fill_adv_z(uint64_t *rng, mpz_ptr rop, size_t nlimbs, int allow_neg, int force_nonzero_top) {
    if (nlimbs == 0) {
        mpz_set_ui(rop, 0);
        return;
    }
    mp_limb_t stack_buf[512];
    mp_limb_t *buf = stack_buf;
    if (nlimbs > 512) {
        buf = (mp_limb_t *)malloc(nlimbs * sizeof(mp_limb_t));
        if (!buf) abort();
    }
    fill_adv_limbs(rng, buf, nlimbs, force_nonzero_top);
    mpz_import(rop, nlimbs, -1, sizeof(mp_limb_t), 0, 0, buf);
    if (buf != stack_buf) free(buf);
    if (allow_neg && (splitmix64(rng) & 1)) {
        mpz_neg(rop, rop);
    }
}

static void run_str_checks(uint64_t *rng, size_t cases, int heavy) {
    static const int bases[] = { 3, 5, 7, 10, 12, 18, 20, 36, 62, 2, 8, 16, 32, -16, -36 };
    static const size_t sizes_std[] = { 1, 2, 31, 32, 33, 63, 64, 65, 127, 128, 129, 256, 384 };
    static const size_t sizes_heavy[] = { 1, 2, 31, 32, 33, 63, 64, 65, 127, 128, 129, 256, 384, 512 };
    const size_t *sizes = heavy ? sizes_heavy : sizes_std;
    size_t nsizes = heavy ? (sizeof(sizes_heavy) / sizeof(sizes_heavy[0])) : (sizeof(sizes_std) / sizeof(sizes_std[0]));

    mpz_t a, b;
    mpz_inits(a, b, NULL);

    for (size_t i = 0; i < cases; i++) {
        int base = bases[splitmix64(rng) % (sizeof(bases) / sizeof(bases[0]))];
        size_t nl = sizes[splitmix64(rng) % nsizes];

        if ((i & 7) == 0) {
            unsigned long exp10 = (unsigned long)(50 + (splitmix64(rng) % (heavy ? 12000 : 6000)));
            mpz_ui_pow_ui(a, 10, exp10);
            uint64_t tweak = splitmix64(rng) % 3;
            if (tweak == 0) mpz_sub_ui(a, a, 1);
            else if (tweak == 1) mpz_add_ui(a, a, 1);
            if (splitmix64(rng) & 1) mpz_neg(a, a);
        } else {
            fill_adv_z(rng, a, nl, 1, 1);
        }

        char *s = mpz_get_str(NULL, base, a);
        assert(s != NULL);
        size_t slen = strlen(s);
        Digest128 d = d128_init();
        d128_bytes(&d, (const unsigned char *)s, slen);

        int parse_base = base < 0 ? -base : base;
        int rc = mpz_set_str(b, s, parse_base);
        assert(rc == 0);
        assert(mpz_cmp(a, b) == 0);
        free_gmp_str(s);

        printf("str[%zu]:b=%d:len=%zu:h=%016llx%016llx\n",
               i, base, slen, (unsigned long long)d.h1, (unsigned long long)d.h2);
    }

    mpz_clears(a, b, NULL);
}

static void run_root_checks(uint64_t *rng, size_t cases, int heavy) {
    static const unsigned long ks[] = { 2, 3, 4, 5, 7, 9, 11, 17, 31, 65 };
    static const unsigned long boundary_ks[] = { 3, 4, 5, 7, 13 };
    static const size_t shape_sizes[] = { 1, 2, 4, 16, 32, 64, 128, 160 };

    mpz_t a, r1, r2, rem, abs_a, sq, sqrem, x, p, p2;
    mpz_inits(a, r1, r2, rem, abs_a, sq, sqrem, x, p, p2, NULL);

    for (size_t i = 0; i < cases; i++) {
        unsigned long k = ks[splitmix64(rng) % (sizeof(ks) / sizeof(ks[0]))];
        size_t nl = (i & 1)
            ? shape_sizes[splitmix64(rng) % (sizeof(shape_sizes) / sizeof(shape_sizes[0]))]
            : (size_t)(1 + (splitmix64(rng) % 160));
        int allow_neg = (k & 1) ? 1 : 0;
        fill_adv_z(rng, a, nl, allow_neg, (i % 9) != 0);

        int r_ex = mpz_root(r1, a, k);
        mpz_rootrem(r2, rem, a, k);
        assert(mpz_cmp(r1, r2) == 0);
        assert((r_ex != 0) == (mpz_sgn(rem) == 0));

        mpz_abs(abs_a, a);
        mpz_sqrtrem(sq, sqrem, abs_a);
        int pp = mpz_perfect_power_p(a) != 0;
        int ps = mpz_perfect_square_p(a) != 0;

        Digest128 d = d128_init();
        d128_z(&d, r2);
        d128_z(&d, rem);
        d128_z(&d, sq);
        d128_z(&d, sqrem);

        printf("root[%zu]:k=%lu:ex=%d:pp=%d:ps=%d:h=%016llx%016llx\n",
               i, k, r_ex != 0, pp, ps,
               (unsigned long long)d.h1, (unsigned long long)d.h2);
    }

    for (size_t i = 0; i < cases; i++) {
        unsigned long bk = boundary_ks[splitmix64(rng) % (sizeof(boundary_ks) / sizeof(boundary_ks[0]))];
        size_t xlimbs = (size_t)(1 + (splitmix64(rng) % 40));
        fill_adv_z(rng, x, xlimbs, 0, 1);
        if (mpz_cmp_ui(x, 2) < 0) mpz_set_ui(x, 2);
        mpz_pow_ui(p, x, bk);

        Digest128 d = d128_init();
        for (int delta = -1; delta <= 1; delta++) {
            if (delta < 0) mpz_sub_ui(p2, p, 1);
            else if (delta == 0) mpz_set(p2, p);
            else mpz_add_ui(p2, p, 1);

            mpz_rootrem(r2, rem, p2, bk);
            d128_u64(&d, (uint64_t)(mpz_sgn(rem) == 0));
            if (mpz_size(p2) <= 64) {
                d128_u64(&d, (uint64_t)(mpz_perfect_power_p(p2) != 0));
            }
            d128_z(&d, r2);
            d128_z(&d, rem);

            if (bk & 1) {
                mpz_neg(p2, p2);
                mpz_rootrem(r2, rem, p2, bk);
                d128_u64(&d, (uint64_t)(mpz_sgn(rem) == 0));
                if (mpz_size(p2) <= 64) {
                    d128_u64(&d, (uint64_t)(mpz_perfect_power_p(p2) != 0));
                }
                d128_z(&d, r2);
                d128_z(&d, rem);
            }
        }
        printf("rootb[%zu]:k=%lu:h=%016llx%016llx\n",
               i, bk, (unsigned long long)d.h1, (unsigned long long)d.h2);
    }

    size_t big_sqrt_trials = heavy ? 12 : 3;
    for (size_t i = 0; i < big_sqrt_trials; i++) {
        size_t nl = 510 + (size_t)(splitmix64(rng) % 131);
        fill_adv_z(rng, a, nl, 0, 1);

        mpz_sqrtrem(sq, sqrem, a);
        int ps = mpz_perfect_square_p(a) != 0;
        assert(ps == (mpz_sgn(sqrem) == 0));

        Digest128 d = d128_init();
        d128_u64(&d, (uint64_t)ps);
        d128_z(&d, sq);
        d128_z(&d, sqrem);

        size_t xlimbs = 256 + (size_t)(splitmix64(rng) % 35);
        fill_adv_z(rng, x, xlimbs, 0, 1);
        mpz_mul(p, x, x);
        for (int delta = -1; delta <= 1; delta++) {
            if (delta < 0) mpz_sub_ui(p2, p, 1);
            else if (delta == 0) mpz_set(p2, p);
            else mpz_add_ui(p2, p, 1);

            mpz_sqrtrem(sq, sqrem, p2);
            int ps2 = mpz_perfect_square_p(p2) != 0;
            assert(ps2 == (mpz_sgn(sqrem) == 0));
            d128_u64(&d, (uint64_t)(mpz_sgn(sqrem) == 0));
            d128_u64(&d, (uint64_t)ps2);
            d128_z(&d, sq);
            d128_z(&d, sqrem);
        }

        printf("sqrtbig[%zu]:h=%016llx%016llx\n",
               i, (unsigned long long)d.h1, (unsigned long long)d.h2);
    }

    mpz_clears(a, r1, r2, rem, abs_a, sq, sqrem, x, p, p2, NULL);
}

static void run_jacobi_gcd_checks(uint64_t *rng, size_t cases, int heavy) {
    static const size_t sizes_std[] = { 1, 2, 3, 4, 12, 40, 159, 160, 161, 200, 260 };
    static const size_t sizes_heavy[] = { 1, 2, 3, 4, 12, 40, 159, 160, 161, 200, 260, 320, 380 };
    const size_t *sizes = heavy ? sizes_heavy : sizes_std;
    size_t nsizes = heavy ? (sizeof(sizes_heavy) / sizeof(sizes_heavy[0])) : (sizeof(sizes_std) / sizeof(sizes_std[0]));

    mpz_t a, b, b_odd, g, ge, s, t, cf, chk1, chk2;
    mpz_inits(a, b, b_odd, g, ge, s, t, cf, chk1, chk2, NULL);

    mp_limb_t buf[384];

    for (size_t i = 0; i < cases; i++) {
        size_t na = sizes[splitmix64(rng) % nsizes];
        size_t nb = sizes[splitmix64(rng) % nsizes];

        fill_adv_limbs(rng, buf, na, 1);
        buf[0] = (buf[0] & ~(mp_limb_t)7) | (mp_limb_t)(i & 7);
        mpz_import(a, na, -1, sizeof(mp_limb_t), 0, 0, buf);
        if (splitmix64(rng) & 1) mpz_neg(a, a);

        fill_adv_z(rng, b, nb, 1, 1);

        if ((i & 3) == 1) {
            size_t nc = (size_t)(1 + (splitmix64(rng) % 8));
            fill_adv_z(rng, cf, nc, 0, 1);
            mpz_setbit(cf, 0);
            mpz_mul(a, a, cf);
            mpz_mul(b, b, cf);
        }

        int kron = mpz_kronecker(a, b);
        mpz_abs(b_odd, b);
        mpz_setbit(b_odd, 0);
        int jac = mpz_jacobi(a, b_odd);

        mpz_gcd(g, a, b);
        Digest128 d = d128_init();
        d128_z(&d, g);

        if (i < cases / 2) {
            mpz_gcdext(ge, s, t, a, b);
            assert(mpz_cmp(ge, g) == 0);
            mpz_mul(chk1, a, s);
            mpz_mul(chk2, b, t);
            mpz_add(chk1, chk1, chk2);
            assert(mpz_cmp(chk1, ge) == 0);
            d128_z(&d, ge);
            d128_z(&d, s);
            d128_z(&d, t);
        }

        printf("jac[%zu]:k=%d:j=%d:h=%016llx%016llx\n",
               i, kron, jac, (unsigned long long)d.h1, (unsigned long long)d.h2);
    }

    mpz_clears(a, b, b_odd, g, ge, s, t, cf, chk1, chk2, NULL);
}

static void force_mod5_1_or_4(uint64_t *rng, mp_limb_t *lo) {
    uint64_t want = (splitmix64(rng) & 1) ? 1ULL : 4ULL;
    uint64_t v = (uint64_t)(*lo);
    uint64_t r5 = v % 5ULL;
    if (v >= r5 + want) {
        v = v - r5 + want;
    } else {
        v = v + (5ULL - r5) + want;
    }
    /* Avoid wraparound while keeping in 64-bit */
    *lo = (mp_limb_t)v;
}

static void run_prime_checks(uint64_t *rng, size_t cases, int heavy) {
    static const struct {
        int neg;
        uint64_t mag;
    } fixed_inputs[] = {
        { 1, 17 }, { 0, 0 }, { 0, 1 }, { 0, 2 }, { 0, 3 },
        { 0, 996 }, { 0, 997 }, { 0, 998 }, { 0, 999 },
        { 0, 1008 }, { 0, 1009 },
        { 0, 4094 }, { 0, 4095 }, { 0, 4096 }, { 0, 4097 },
        { 0, 6143 }, { 0, 6144 }, { 0, 6145 },
        { 0, 4294967295ULL }, { 0, 4294967296ULL }
    };

    mpz_t a, np, pp;
    mpz_inits(a, np, pp, NULL);

    for (size_t i = 0; i < sizeof(fixed_inputs) / sizeof(fixed_inputs[0]); i++) {
        mpz_set_ui(a, (unsigned long)fixed_inputs[i].mag);
        if (fixed_inputs[i].neg) mpz_neg(a, a);
        int is_p = mpz_probab_prime_p(a, 25) > 0;
        mpz_nextprime(np, a);
        int prc = mpz_prevprime(pp, a) > 0;
        Digest128 d = d128_init();
        d128_z(&d, np);
        if (prc) d128_z(&d, pp);
        printf("primef[%zu]:p=%d:prc=%d:h=%016llx%016llx\n",
               i, is_p, prc, (unsigned long long)d.h1, (unsigned long long)d.h2);
    }

    for (size_t i = 0; i < cases; i++) {
        size_t kind = i % 3;
        if (kind == 0) {
            /* 1-limb 33..63 bits; force some to mod 5 in {1, 4} so (5/n)=+1 */
            unsigned bits = 33 + (unsigned)(splitmix64(rng) % 31);
            uint64_t mask = (bits == 64) ? ~0ULL : ((1ULL << bits) - 1ULL);
            uint64_t v = (splitmix64(rng) & mask) | (1ULL << (bits - 1));
            mp_limb_t w = (mp_limb_t)v;
            if ((i % 6) == 0) {
                force_mod5_1_or_4(rng, &w);
                if (w > mask) w -= 5;
            }
            mpz_import(a, 1, -1, sizeof(mp_limb_t), 0, 0, &w);
        } else if (kind == 1) {
            /* 2-limb with small top limb 1..15 */
            mp_limb_t limbs[2];
            limbs[0] = (mp_limb_t)splitmix64(rng);
            limbs[1] = (mp_limb_t)(1 + (splitmix64(rng) % 15));
            mpz_import(a, 2, -1, sizeof(mp_limb_t), 0, 0, limbs);
            if ((i % 6) == 1) {
                uint64_t r5 = (uint64_t)mpz_fdiv_ui(a, 5);
                uint64_t want = (splitmix64(rng) & 1) ? 1ULL : 4ULL;
                if (r5 != want) mpz_add_ui(a, a, (unsigned long)((want + 5ULL - r5) % 5ULL));
            }
        } else {
            size_t nl = (size_t)(3 + (splitmix64(rng) % 4));
            fill_adv_z(rng, a, nl, 0, 1);
        }

        int is_p = mpz_probab_prime_p(a, 25) > 0;
        mpz_nextprime(np, a);
        int prc = mpz_prevprime(pp, a) > 0;
        Digest128 d = d128_init();
        d128_z(&d, np);
        if (prc) d128_z(&d, pp);

        printf("prime[%zu]:p=%d:prc=%d:h=%016llx%016llx\n",
               i, is_p, prc, (unsigned long long)d.h1, (unsigned long long)d.h2);
    }

    /* mont_redc_n_min (>= 120 limbs): Mersenne prime M_9689 = 2^9689 - 1 */
    mpz_set_ui(a, 1);
    mpz_mul_2exp(a, a, 9689);
    mpz_sub_ui(a, a, 1);
    printf("prime_m9689=%d\n", mpz_probab_prime_p(a, 25) > 0);

    for (size_t i = 0; i < 8; i++) {
        size_t nl = 120 + (i % 9);
        fill_adv_z(rng, a, nl, 0, 1);
        mpz_setbit(a, 0);
        printf("prime_redcn[%zu]=%d\n", i, mpz_probab_prime_p(a, 25) > 0);
    }

    if (heavy) {
        mpz_set_ui(a, 1);
        mpz_mul_2exp(a, a, 6144);
        mpz_nextprime(np, a);
        int prc = mpz_prevprime(pp, a) > 0;
        int np_ok = mpz_probab_prime_p(np, 25) > 0;
        int pp_ok = prc ? (mpz_probab_prime_p(pp, 25) > 0) : 0;
        Digest128 d = d128_init();
        d128_z(&d, np);
        if (prc) d128_z(&d, pp);
        printf("prime_2_6144:prc=%d:np=%d:pp=%d:h=%016llx%016llx\n",
               prc, np_ok, pp_ok, (unsigned long long)d.h1, (unsigned long long)d.h2);
    }

    mpz_clears(a, np, pp, NULL);
}

static void run_muldiv_checks(uint64_t *rng, size_t cases, int heavy) {
    static const size_t dn_shapes[] = { 1, 2, 8, 48, 95, 96, 97, 128, 180, 240 };
    static const size_t dex_shapes[] = { 1, 2, 12, 23, 24, 47, 48, 49, 96, 180 };

    mpz_t a, b, p, sq, q, r, d, prod, r_ip, chk;
    mpz_inits(a, b, p, sq, q, r, d, prod, r_ip, chk, NULL);

    /* Balanced & unbalanced multiplication tiers (incl. n=8 squareBasecase8, Toom-22/32/42/33/44/6h) */
    for (size_t i = 0; i < cases; i++) {
        size_t n1 = 0, n2 = 0;
        switch (i % 8) {
            case 0:
                n1 = 30 + (size_t)(splitmix64(rng) % 36);
                n2 = 30 + (size_t)(splitmix64(rng) % 36);
                break;
            case 1:
                n1 = 90 + (size_t)(splitmix64(rng) % 30);
                n2 = 55 + (size_t)(splitmix64(rng) % 25);
                break;
            case 2:
                n1 = 140 + (size_t)(splitmix64(rng) % 40);
                n2 = 60 + (size_t)(splitmix64(rng) % 30);
                break;
            case 3:
                n1 = 127 + (size_t)(splitmix64(rng) % 34);
                n2 = 127 + (size_t)(splitmix64(rng) % 34);
                break;
            case 4:
                n1 = 64 + (size_t)(splitmix64(rng) % 32);
                n2 = 64 + (size_t)(splitmix64(rng) % 32);
                break;
            case 5:
                n1 = 383 + (size_t)(splitmix64(rng) % 48);
                n2 = 383 + (size_t)(splitmix64(rng) % 48);
                break;
            case 6:
                /* Specialized basecase squaring/multiplication sizes (n=4, 8, 12, 16) */
                n1 = 4 + 4 * (size_t)(splitmix64(rng) % 4);
                n2 = 4 + 4 * (size_t)(splitmix64(rng) % 4);
                break;
            default:
                /* Toom-6h tier (mul_toom6_min=768, sqr_toom6_min=768) */
                n1 = 768 + (size_t)(splitmix64(rng) % 128);
                n2 = 768 + (size_t)(splitmix64(rng) % 128);
                break;
        }
        fill_adv_z(rng, a, n1, 1, 1);
        fill_adv_z(rng, b, n2, 1, 1);
        mpz_mul(p, a, b);
        mpz_mul(sq, a, a);

        Digest128 dig = d128_init();
        d128_z(&dig, p);
        d128_z(&dig, sq);
        printf("mul[%zu]:h=%016llx%016llx\n",
               i, (unsigned long long)dig.h1, (unsigned long long)dig.h2);
    }

    /* SSA FFT squaring (>= 1408) & multiplication (>= 1792) + multi-block Barrett division (>= 768) */
    size_t fft_trials = heavy ? 24 : 6;
    for (size_t i = 0; i < fft_trials; i++) {
        size_t ns = (i & 1) ? (2048 + (size_t)(splitmix64(rng) % 153))
                            : (1408 + (size_t)(splitmix64(rng) % 128));
        fill_adv_z(rng, a, ns, 1, 1);
        mpz_mul(sq, a, a);

        size_t nm1 = (i & 1) ? (3072 + (size_t)(splitmix64(rng) % 229))
                             : (1792 + (size_t)(splitmix64(rng) % 128));
        size_t nm2 = (i & 1) ? (3072 + (size_t)(splitmix64(rng) % 229))
                             : (1792 + (size_t)(splitmix64(rng) % 128));
        fill_adv_z(rng, a, nm1, 1, 1);
        fill_adv_z(rng, b, nm2, 1, 1);
        mpz_mul(p, a, b);

        Digest128 dig = d128_init();
        d128_z(&dig, sq);
        d128_z(&dig, p);
        printf("fft[%zu]:h=%016llx%016llx\n",
               i, (unsigned long long)dig.h1, (unsigned long long)dig.h2);
    }

    /* Multi-block Mulders-Barrett division (dn >= div_barrett_min=768, rem_q >= 3 * dn) */
    size_t barrett_trials = heavy ? 4 : 2;
    for (size_t i = 0; i < barrett_trials; i++) {
        size_t dn = 768 + (size_t)(splitmix64(rng) % 256);
        size_t nn = 4 * dn + (size_t)(splitmix64(rng) % 256);
        fill_adv_z(rng, a, nn, 1, 1);
        fill_adv_z(rng, d, dn, 1, 1);
        Digest128 dig = d128_init();
        mpz_tdiv_qr(q, r, a, d);
        d128_z(&dig, q);
        d128_z(&dig, r);
        printf("barrett_div[%zu]:h=%016llx%016llx\n",
               i, (unsigned long long)dig.h1, (unsigned long long)dig.h2);
    }

    /* Cached Barrett reciprocals in str_dc (n >= 3600 limbs, non-pow2 bases) */
    {
        static const int barrett_str_bases[] = { 3, 10, 36 };
        size_t bstr_trials = heavy ? 2 : 1;
        for (size_t i = 0; i < bstr_trials; i++) {
            int base = barrett_str_bases[i % 3];
            fill_adv_z(rng, a, 3600 + (size_t)(splitmix64(rng) % 64), 1, 1);
            char *s = mpz_get_str(NULL, base, a);
            assert(s != NULL);
            int rc = mpz_set_str(b, s, base);
            assert(rc == 0 && mpz_cmp(a, b) == 0);
            Digest128 dig = d128_init();
            d128_bytes(&dig, (const unsigned char *)s, strlen(s));
            printf("barrett_str[%zu]:h=%016llx%016llx\n",
                   i, (unsigned long long)dig.h1, (unsigned long long)dig.h2);
            void (*ff)(void *, size_t);
            mp_get_memory_functions(NULL, NULL, &ff);
            ff(s, strlen(s) + 1);
        }
    }

    /* Burnikel-Ziegler & small division (tdiv, fdiv, cdiv, aliased fdiv_r) */
    for (size_t i = 0; i < cases; i++) {
        size_t dn = dn_shapes[splitmix64(rng) % (sizeof(dn_shapes) / sizeof(dn_shapes[0]))];
        size_t nn = dn + (size_t)(splitmix64(rng) % 181);
        fill_adv_z(rng, a, nn, 1, 1);
        fill_adv_z(rng, d, dn, 1, 1);

        Digest128 dig = d128_init();
        mpz_tdiv_qr(q, r, a, d);
        d128_z(&dig, q);
        d128_z(&dig, r);

        mpz_fdiv_qr(q, r, a, d);
        d128_z(&dig, q);
        d128_z(&dig, r);

        mpz_set(r_ip, a);
        mpz_fdiv_r(r_ip, r_ip, d);
        assert(mpz_cmp(r_ip, r) == 0);

        mpz_cdiv_qr(q, r, a, d);
        d128_z(&dig, q);
        d128_z(&dig, r);

        printf("div[%zu]:h=%016llx%016llx\n",
               i, (unsigned long long)dig.h1, (unsigned long long)dig.h2);
    }

    /* Hensel divexact (>= 48) odd and even divisors */
    for (size_t i = 0; i < cases; i++) {
        size_t dn = dex_shapes[splitmix64(rng) % (sizeof(dex_shapes) / sizeof(dex_shapes[0]))];
        size_t qn = dex_shapes[splitmix64(rng) % (sizeof(dex_shapes) / sizeof(dex_shapes[0]))];
        fill_adv_z(rng, d, dn, 1, 1);
        if (i & 1) {
            unsigned long sh = (unsigned long)(1 + (splitmix64(rng) % 192));
            mpz_mul_2exp(d, d, sh);
        } else {
            mpz_setbit(d, 0);
        }
        fill_adv_z(rng, q, qn, 1, (i % 5) != 0);
        mpz_mul(prod, q, d);

        mpz_divexact(chk, prod, d);
        assert(mpz_cmp(chk, q) == 0);

        Digest128 dig = d128_init();
        d128_z(&dig, chk);
        printf("divex[%zu]:h=%016llx%016llx\n",
               i, (unsigned long long)dig.h1, (unsigned long long)dig.h2);
    }

    mpz_clears(a, b, p, sq, q, r, d, prod, r_ip, chk, NULL);
}

static void run_powm_checks(uint64_t *rng, size_t cases, int heavy) {
    static const size_t redcn_sizes[] = { 119, 120, 121, 144 };

    mpz_t base, exp, mod, r1, r2, g;
    mpz_inits(base, exp, mod, r1, r2, g, NULL);

    for (size_t i = 0; i < cases; i++) {
        size_t nb = (size_t)(1 + (splitmix64(rng) % 16));
        size_t nm = (size_t)(1 + (splitmix64(rng) % 16));
        size_t ne = (size_t)(1 + (splitmix64(rng) % 6));
        fill_adv_z(rng, base, nb, 1, 0);
        fill_adv_z(rng, exp, ne, 0, 1);

        unsigned kind = (unsigned)(i % 3);
        if (kind == 0) {
            /* Odd modulus */
            fill_adv_z(rng, mod, nm, (i % 6) == 0, 1);
            mpz_setbit(mod, 0);
        } else if (kind == 1) {
            /* Pure 2^k even modulus */
            unsigned long k = (unsigned long)(1 + (splitmix64(rng) % 192));
            mpz_set_ui(mod, 1);
            mpz_mul_2exp(mod, mod, k);
        } else {
            /* Mixed 2^k * m_odd even modulus */
            unsigned long k = (unsigned long)(1 + (splitmix64(rng) % 192));
            fill_adv_z(rng, mod, nm, 0, 1);
            mpz_setbit(mod, 0);
            mpz_mul_2exp(mod, mod, k);
        }

        if ((i & 3) == 3) {
            mpz_gcd(g, base, mod);
            if (mpz_cmp_ui(g, 1) == 0) {
                mpz_neg(exp, exp);
            }
        }

        mpz_powm(r1, base, exp, mod);

        Digest128 dig = d128_init();
        d128_z(&dig, r1);
        if (mpz_sgn(exp) > 0 && mpz_odd_p(mod)) {
            mpz_abs(g, mod);
            mpz_powm_sec(r2, base, exp, g);
            assert(mpz_cmp(r1, r2) == 0);
            d128_z(&dig, r2);
        }
        printf("powm[%zu]:h=%016llx%016llx\n",
               i, (unsigned long long)dig.h1, (unsigned long long)dig.h2);
    }

    size_t redcn_trials = heavy ? 32 : 8;
    for (size_t i = 0; i < redcn_trials; i++) {
        size_t nm = redcn_sizes[i % (sizeof(redcn_sizes) / sizeof(redcn_sizes[0]))];
        fill_adv_z(rng, base, nm, 1, 1);
        fill_adv_z(rng, exp, 4, 0, 1);
        if (i & 1) {
            /* Even modulus at REDC_N scale */
            unsigned long k = (unsigned long)(1 + (splitmix64(rng) % 128));
            fill_adv_z(rng, mod, nm - 1, 0, 1);
            mpz_setbit(mod, 0);
            mpz_mul_2exp(mod, mod, k);
            mpz_powm(r1, base, exp, mod);
            Digest128 dig = d128_init();
            d128_z(&dig, r1);
            printf("powm_big[%zu]:h=%016llx%016llx\n",
                   i, (unsigned long long)dig.h1, (unsigned long long)dig.h2);
        } else {
            /* Odd modulus at REDC_N scale: check powm == powm_sec */
            fill_adv_z(rng, mod, nm, 0, 1);
            mpz_setbit(mod, 0);
            mpz_setbit(exp, 0);
            mpz_powm(r1, base, exp, mod);
            mpz_powm_sec(r2, base, exp, mod);
            assert(mpz_cmp(r1, r2) == 0);
            Digest128 dig = d128_init();
            d128_z(&dig, r1);
            printf("powm_big[%zu]:h=%016llx%016llx\n",
                   i, (unsigned long long)dig.h1, (unsigned long long)dig.h2);
        }
    }

    /* mpz_powm sliding-window k=6 (1024..4095 bits) and k=7 (>= 4096 bits) */
    size_t bigexp_trials = heavy ? 16 : 6;
    for (size_t i = 0; i < bigexp_trials; i++) {
        size_t nb = 1 + (size_t)(splitmix64(rng) % 10);
        size_t nm = 2 + (size_t)(splitmix64(rng) % 7);
        size_t ne = (i & 1) == 0
            ? (16 + (size_t)(splitmix64(rng) % 9))
            : (64 + (size_t)(splitmix64(rng) % 8));
        fill_adv_z(rng, base, nb, 1, 0);
        fill_adv_z(rng, exp, ne, 0, 1);

        if ((i & 1) == 0) {
            fill_adv_z(rng, mod, nm, 0, 1);
            mpz_setbit(mod, 0);
        } else {
            unsigned long k = (unsigned long)(1 + (splitmix64(rng) % 128));
            fill_adv_z(rng, mod, nm - 1, 0, 1);
            mpz_setbit(mod, 0);
            mpz_mul_2exp(mod, mod, k);
        }

        mpz_powm(r1, base, exp, mod);
        Digest128 dig = d128_init();
        d128_z(&dig, r1);
        printf("powm_bigexp[%zu]:h=%016llx%016llx\n",
               i, (unsigned long long)dig.h1, (unsigned long long)dig.h2);
    }

    /* Direct mpn_sec_powm fixed-window boundaries (secWindowWidth win_k in 1..5) */
    static const mp_bitcnt_t enb_shapes[] = {
        1, 2, 15, 16, 17, 63, 64, 65, 191, 192, 193, 511, 512, 513
    };
    mp_limb_t sec_bp[10];
    mp_limb_t sec_mp[8];
    mp_limb_t sec_rp[8];
    mp_limb_t sec_ep[9];
    size_t sec_trials = cases;
    for (size_t i = 0; i < sec_trials; i++) {
        size_t n = 1 + (size_t)(splitmix64(rng) % 8);
        size_t bn = 1 + (size_t)(splitmix64(rng) % 10);
        mp_bitcnt_t enb = (i & 1) == 0
            ? enb_shapes[(i >> 1) % (sizeof(enb_shapes) / sizeof(enb_shapes[0]))]
            : (mp_bitcnt_t)(1 + (splitmix64(rng) % 520));
        size_t en = (size_t)((enb + 63) / 64);

        fill_adv_limbs(rng, sec_bp, bn, 0);
        fill_adv_limbs(rng, sec_mp, n, 1);
        sec_mp[0] |= 1;
        if (sec_mp[n - 1] == 0) sec_mp[n - 1] = 1;
        if (n == 1 && sec_mp[0] < 3) sec_mp[0] = 3;

        fill_adv_limbs(rng, sec_ep, en, 0);
        if ((enb & 63) != 0) {
            sec_ep[en - 1] &= ((mp_limb_t)1 << (enb & 63)) - 1;
        }
        int all_zero = 1;
        for (size_t k = 0; k < en; k++) {
            if (sec_ep[k] != 0) {
                all_zero = 0;
                break;
            }
        }
        if (all_zero) sec_ep[0] = 1;

        mp_size_t itch = mpn_sec_powm_itch((mp_size_t)bn, enb, (mp_size_t)n);
        size_t tp_cnt = itch > 0 ? (size_t)itch : 1;
        mp_limb_t *tp = (mp_limb_t *)malloc(tp_cnt * sizeof(mp_limb_t));
        if (!tp) abort();

        mpn_sec_powm(sec_rp, sec_bp, (mp_size_t)bn, sec_ep, enb, sec_mp, (mp_size_t)n, tp);
        free(tp);

        Digest128 dig = d128_init();
        for (size_t k = 0; k < n; k++) d128_u64(&dig, (uint64_t)sec_rp[k]);
        printf("secpowm[%zu]:h=%016llx%016llx\n",
               i, (unsigned long long)dig.h1, (unsigned long long)dig.h2);
    }

    mpz_clears(base, exp, mod, r1, r2, g, NULL);
}

static void run_comb_checks(uint64_t *rng, size_t cases, int heavy) {
    size_t comb_cases = cases / 2;
    if (comb_cases < 20) comb_cases = 20;
    unsigned long max_n = heavy ? 5000UL : 2500UL;

    mpz_t a, b, n_big;
    mpz_inits(a, b, n_big, NULL);

    for (size_t i = 0; i < comb_cases; i++) {
        unsigned long n = 50UL + (unsigned long)(splitmix64(rng) % (max_n - 49UL));
        unsigned long m = 1UL + (unsigned long)(splitmix64(rng) % 7UL);

        Digest128 dig = d128_init();
        mpz_fac_ui(a, n);
        d128_z(&dig, a);

        mpz_2fac_ui(a, n);
        d128_z(&dig, a);

        mpz_mfac_uiui(a, n, m);
        d128_z(&dig, a);

        mpz_primorial_ui(a, n);
        d128_z(&dig, a);

        mpz_fib2_ui(a, b, n);
        d128_z(&dig, a);
        d128_z(&dig, b);

        mpz_lucnum2_ui(a, b, n);
        d128_z(&dig, a);
        d128_z(&dig, b);

        unsigned long bn = 40UL + (unsigned long)(splitmix64(rng) % 1461UL);
        unsigned long bk = (unsigned long)(splitmix64(rng) % (bn + 1UL));
        mpz_bin_uiui(a, bn, bk);
        d128_z(&dig, a);

        size_t n_limbs = (size_t)(1 + (splitmix64(rng) % 3));
        fill_adv_z(rng, n_big, n_limbs, 1, 1);
        unsigned long sk = (unsigned long)(splitmix64(rng) % 121UL);
        mpz_bin_ui(a, n_big, sk);
        d128_z(&dig, a);

        printf("comb[%zu]:h=%016llx%016llx\n",
               i, (unsigned long long)dig.h1, (unsigned long long)dig.h2);
    }

    mpz_clears(a, b, n_big, NULL);
}

static void run_divrem2_checks(uint64_t *rng, size_t cases) {
    mp_limb_t n_orig[36];
    mp_limb_t n_work[40];
    mp_limb_t n_alias[40];
    mp_limb_t q_out[40];
    mp_limb_t dp[2];

    size_t total = cases * 2;
    for (size_t i = 0; i < total; i++) {
        size_t nn = 2 + (size_t)(splitmix64(rng) % 35);
        mp_size_t qxn = (mp_size_t)(splitmix64(rng) % 5);

        if ((i & 3) == 0) {
            dp[0] = ~(mp_limb_t)0;
            dp[1] = (splitmix64(rng) & 1) ? ~(mp_limb_t)0 : ((mp_limb_t)1 << 63);
        } else {
            dp[0] = (mp_limb_t)splitmix64(rng);
            dp[1] = ((mp_limb_t)splitmix64(rng)) | ((mp_limb_t)1 << 63);
        }

        fill_adv_limbs(rng, n_orig, nn, 0);
        if ((i & 7) == 0 && nn >= 3) {
            /* Force r1 == d1 after optional initial subtraction */
            n_orig[nn - 1] = dp[1];
            n_orig[nn - 2] = dp[0] > 0 ? dp[0] - 1 : 0;
        }
        memcpy(n_work, n_orig, nn * sizeof(mp_limb_t));

        mp_limb_t qhi = mpn_divrem_2(q_out, qxn, n_work, (mp_size_t)nn, dp);

        Digest128 dig = d128_init();
        d128_u64(&dig, (uint64_t)qhi);
        size_t qlen = (nn - 2) + (size_t)qxn;
        for (size_t k = 0; k < qlen; k++) d128_u64(&dig, (uint64_t)q_out[k]);
        d128_u64(&dig, (uint64_t)n_work[0]);
        d128_u64(&dig, (uint64_t)n_work[1]);

        if (qxn == 0) {
            memcpy(n_alias, n_orig, nn * sizeof(mp_limb_t));
            mp_limb_t qhi2 = mpn_divrem_2(n_alias + 2, 0, n_alias, (mp_size_t)nn, dp);
            assert(qhi2 == qhi);
            assert(n_alias[0] == n_work[0] && n_alias[1] == n_work[1]);
            for (size_t k = 0; k < nn - 2; k++) {
                assert(n_alias[2 + k] == q_out[k]);
            }
        }

        printf("divrem2[%zu]:h=%016llx%016llx\n",
               i, (unsigned long long)dig.h1, (unsigned long long)dig.h2);
    }
}

static void run_inpstr_checks(uint64_t *rng, size_t cases) {
    static const int bases[] = { 0, 2, 8, 10, 16, 36, 62 };
    static const char *tokens[] = {
        "0", "0x", "0X", "0b", "0B", "0z", "-0x", "-0b",
        "0xzz", "-0xzz", "0b22", "blah", "  blah", "-blah",
        "+99", "123abc", "  -0x1a2b3c!rest", "   0b101101z",
        "007788", "0xDEADBEEF", "-ZZZZ", "  \t 12345"
    };
    const size_t ntok = sizeof(tokens) / sizeof(tokens[0]);

    mpz_t z;
    mpz_init(z);

    for (size_t i = 0; i < cases; i++) {
        int base = bases[splitmix64(rng) % (sizeof(bases) / sizeof(bases[0]))];
        char stream_buf[256];
        size_t pos = 0;

        unsigned nparts = 1 + (unsigned)(splitmix64(rng) % 4);
        for (unsigned p = 0; p < nparts; p++) {
            const char *tok = tokens[splitmix64(rng) % ntok];
            size_t tlen = strlen(tok);
            if (pos + tlen + 2 >= sizeof(stream_buf)) break;
            memcpy(stream_buf + pos, tok, tlen);
            pos += tlen;
            if (p + 1 < nparts && (splitmix64(rng) & 1)) {
                stream_buf[pos++] = (splitmix64(rng) & 1) ? ' ' : '\n';
            }
        }
        stream_buf[pos] = '\0';

        FILE *fp = tmpfile();
        assert(fp != NULL);
        fputs(stream_buf, fp);
        rewind(fp);

        Digest128 dig = d128_init();
        int reads = 0;
        while (!feof(fp) && reads < 16) {
            mpz_set_ui(z, 555);
            size_t nr = mpz_inp_str(z, fp, base);
            long fpos = ftell(fp);
            int is_eof = feof(fp) != 0;
            d128_u64(&dig, (uint64_t)nr);
            d128_u64(&dig, (uint64_t)fpos);
            d128_u64(&dig, (uint64_t)is_eof);
            d128_z(&dig, z);
            reads++;
        }
        fclose(fp);

        printf("inpstr[%zu]:b=%d:r=%d:h=%016llx%016llx\n",
               i, base, reads, (unsigned long long)dig.h1, (unsigned long long)dig.h2);
    }

    mpz_clear(z);
}

static void run_invert_and_mpf_checks(uint64_t *rng, size_t cases, int heavy) {
    /* 1. Direct mpz_invert & mpz_gcdext differential checks (2-limb full-128-bit boundaries + Lehmer + HGCD) */
    static const size_t inv_sizes[] = { 1, 2, 3, 4, 16, 40, 160, 210 };
    mpz_t a, b, inv, g, s, t, chk;
    mpz_inits(a, b, inv, g, s, t, chk, NULL);

    for (size_t i = 0; i < cases; i++) {
        if ((i & 3) == 0) {
            /* Full-128-bit top-heavy pairs stressing q_est*v_cur near 2^128 */
            mp_limb_t ul[2] = {
                ~(mp_limb_t)0 - (mp_limb_t)(splitmix64(rng) & 0x3ff),
                ~(mp_limb_t)0
            };
            mp_limb_t vl[2] = {
                ~(mp_limb_t)0 - (mp_limb_t)(splitmix64(rng) & 0x3ff),
                (mp_limb_t)(0x3333333330000000ULL + (splitmix64(rng) & 0x5fffffffULL))
            };
            mpz_import(a, 2, -1, sizeof(mp_limb_t), 0, 0, ul);
            mpz_import(b, 2, -1, sizeof(mp_limb_t), 0, 0, vl);
        } else {
            size_t na = inv_sizes[splitmix64(rng) % (sizeof(inv_sizes) / sizeof(inv_sizes[0]))];
            size_t nb = inv_sizes[splitmix64(rng) % (sizeof(inv_sizes) / sizeof(inv_sizes[0]))];
            fill_adv_z(rng, a, na, 1, 1);
            fill_adv_z(rng, b, nb, 1, 1);
        }

        int ok = mpz_invert(inv, a, b);
        mpz_gcdext(g, s, t, a, b);
        Digest128 dig = d128_init();
        d128_u64(&dig, (uint64_t)(ok != 0));
        if (ok) {
            d128_z(&dig, inv);
            mpz_mul(chk, a, inv);
            mpz_mod(chk, chk, b);
            assert(mpz_cmp_ui(chk, 1) == 0 || (mpz_cmpabs_ui(b, 1) == 0 && mpz_sgn(chk) == 0));
        }
        d128_z(&dig, g);
        d128_z(&dig, s);
        d128_z(&dig, t);
        printf("inv[%zu]:ok=%d:h=%016llx%016llx\n",
               i, ok != 0, (unsigned long long)dig.h1, (unsigned long long)dig.h2);
    }

    /* 2. mpf_div, mpf_sqrt, mpf_eq, mpf_get_str across precisions 64..4096 */
    static const mp_bitcnt_t precs_std[] = { 64, 256, 512, 1024, 4096 };
    static const int str_bases[] = { -62, -37, -36, -16, -1, 0, 1, 2, 10, 16, 36, 62, 63 };
    mpf_t fa, fb, fq, fs, fchk, frd, ftol;
    mpf_inits(fa, fb, fq, fs, fchk, frd, ftol, NULL);

    size_t mpf_trials = heavy ? (cases / 2 + 20) : (cases / 4 + 10);
    for (size_t i = 0; i < mpf_trials; i++) {
        mp_bitcnt_t prec = precs_std[i % (sizeof(precs_std) / sizeof(precs_std[0]))];
        size_t nl = (size_t)(prec / 64);
        mpf_set_prec(fa, prec);
        mpf_set_prec(fb, prec);
        mpf_set_prec(fq, prec);
        mpf_set_prec(fs, prec);
        mpf_set_prec(fchk, prec);
        mpf_set_prec(frd, 128);
        mpf_set_prec(ftol, 128);

        fill_adv_z(rng, a, nl, 1, 1);
        fill_adv_z(rng, b, nl, 1, 1);
        if (mpz_sgn(a) == 0) mpz_set_ui(a, 1);
        if (mpz_sgn(b) == 0) mpz_set_ui(b, 1);
        mpf_set_z(fa, a);
        mpf_set_z(fb, b);

        /* Tolerance = 2^-(prec - 4) for mpf_div & mpf_sqrt roundtrip checks */
        mpf_set_ui(ftol, 1);
        mpf_div_2exp(ftol, ftol, prec - 4);

        mpf_div(fq, fa, fb);
        mpf_mul(fchk, fq, fb);
        mpf_reldiff(frd, fchk, fa);
        int div_ok = (mpf_cmp(frd, ftol) < 0);
        assert(div_ok);

        mpf_abs(fchk, fa);
        mpf_sqrt(fs, fchk);
        mpf_mul(fq, fs, fs);
        mpf_reldiff(frd, fq, fchk);
        int sqrt_ok = (mpf_cmp(frd, ftol) < 0);
        assert(sqrt_ok);

        /* Exact mpf_eq differential check across bit positions */
        mpf_set(fq, fa);
        mp_bitcnt_t tweak_bit = (mp_bitcnt_t)(splitmix64(rng) % prec);
        mpf_set_ui(fs, 1);
        mpf_mul_2exp(fs, fs, tweak_bit);
        if (splitmix64(rng) & 1) mpf_add(fq, fq, fs); else mpf_sub(fq, fq, fs);
        mp_bitcnt_t eq_bits = (mp_bitcnt_t)(1 + (splitmix64(rng) % (prec + 8)));
        int eq_res = mpf_eq(fa, fq, eq_bits) != 0;

        /* Exact mpf_get_str differential check across valid & invalid bases */
        int base = str_bases[i % (sizeof(str_bases) / sizeof(str_bases[0]))];
        size_t nd = (i & 1) ? (size_t)(1 + (splitmix64(rng) % 24)) : 0;
        mp_exp_t ex = 777;
        char *gs = mpf_get_str(NULL, &ex, base, nd, fa);
        Digest128 dig = d128_init();
        d128_u64(&dig, (uint64_t)div_ok);
        d128_u64(&dig, (uint64_t)sqrt_ok);
        d128_u64(&dig, (uint64_t)eq_res);
        d128_u64(&dig, (uint64_t)(gs != NULL));
        d128_u64(&dig, (uint64_t)ex);
        if (gs != NULL) {
            d128_bytes(&dig, (const unsigned char *)gs, strlen(gs));
            free_gmp_str(gs);
        }
        printf("mpf[%zu]:p=%lu:b=%d:h=%016llx%016llx\n",
               i, (unsigned long)prec, base, (unsigned long long)dig.h1, (unsigned long long)dig.h2);
    }

    mpf_clears(fa, fb, fq, fs, fchk, frd, ftol, NULL);
    mpz_clears(a, b, inv, g, s, t, chk, NULL);
}

int main(int argc, char **argv) {
    size_t cases = 100;
    uint64_t seed = 20261205ULL;
    int heavy = 0;

    for (int i = 1; i < argc; i++) {
        if (strncmp(argv[i], "--cases=", 8) == 0) {
            cases = (size_t)strtoull(argv[i] + 8, NULL, 10);
        } else if (strncmp(argv[i], "--seed=", 7) == 0) {
            seed = (uint64_t)strtoull(argv[i] + 7, NULL, 10);
        } else if (strcmp(argv[i], "--heavy") == 0) {
            heavy = 1;
        } else {
            fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            return 1;
        }
    }

    if (cases == 0) cases = 1;
    uint64_t rng = seed ^ 0xa5a55a5af0f00f0fULL;

    run_str_checks(&rng, cases, heavy);
    run_root_checks(&rng, cases, heavy);
    run_jacobi_gcd_checks(&rng, cases, heavy);
    run_prime_checks(&rng, cases, heavy);
    run_muldiv_checks(&rng, cases, heavy);
    run_powm_checks(&rng, cases, heavy);
    run_comb_checks(&rng, cases, heavy);
    run_divrem2_checks(&rng, cases);
    run_inpstr_checks(&rng, cases);
    run_invert_and_mpf_checks(&rng, cases, heavy);

    return 0;
}
