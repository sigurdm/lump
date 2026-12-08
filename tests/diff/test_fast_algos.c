#include <gmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rng_state = 0x123456789abcdef0ULL;
static uint64_t next_u64(void) {
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static uint64_t fnv1a_limbs(uint64_t h, const mp_limb_t *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        uint64_t v = (uint64_t)p[i];
        h ^= v;
        h *= 0x100000001b3ULL;
    }
    return h;
}

static uint64_t fnv1a_bytes(uint64_t h, const unsigned char *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        h ^= p[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

static void fill_rand(mp_limb_t *p, size_t n) {
    for (size_t i = 0; i < n; i++) p[i] = (mp_limb_t)next_u64();
    if (n > 0 && p[n - 1] == 0) p[n - 1] = 1;
}

static void fill_rand_mpz(mpz_ptr z, size_t nlimbs) {
    mp_limb_t *tmp = malloc(nlimbs * sizeof(mp_limb_t));
    fill_rand(tmp, nlimbs);
    mpz_import(z, nlimbs, -1, sizeof(mp_limb_t), 0, 0, tmp);
    free(tmp);
}

int main(void) {
    /* 1. Multiplication & squaring across Basecase -> Toom22 -> Toom33 -> NTT */
    {
        const size_t sizes[] = {
            1, 4, 9, 17, 27, 28, 29, 35, 36, 37,
            63, 64, 95, 96, 97, 127, 128, 129,
            255, 383, 384, 385, 512, 767, 768, 769, 1024,
            1407, 1408, 1409, 1535, 1536, 1537,
            2048, 3000, 3071, 3072, 3073, 4096, 8192
        };
        const size_t ns = sizeof(sizes) / sizeof(sizes[0]);
        mp_limb_t *a = malloc(8192 * sizeof(mp_limb_t));
        mp_limb_t *b = malloc(8192 * sizeof(mp_limb_t));
        mp_limb_t *p = malloc(16384 * sizeof(mp_limb_t));

        uint64_t h_mul = 0xcbf29ce484222325ULL;
        uint64_t h_sqr = 0xcbf29ce484222325ULL;
        for (size_t k = 0; k < ns; k++) {
            size_t n = sizes[k];
            fill_rand(a, n);
            fill_rand(b, n);
            mpn_mul_n(p, a, b, (mp_size_t)n);
            h_mul = fnv1a_limbs(h_mul, p, 2 * n);

            mpn_sqr(p, a, (mp_size_t)n);
            h_sqr = fnv1a_limbs(h_sqr, p, 2 * n);
        }

        /* Unbalanced multiplication + all-0xFFFF... extremes */
        fill_rand(a, 3000);
        fill_rand(b, 1600);
        mpn_mul(p, a, 3000, b, 1600);
        h_mul = fnv1a_limbs(h_mul, p, 4600);

        fill_rand(a, 2500);
        fill_rand(b, 700);
        mpn_mul(p, a, 2500, b, 700);
        h_mul = fnv1a_limbs(h_mul, p, 3200);

        const size_t ext_sizes[] = { 64, 150, 1600 };
        for (size_t k = 0; k < 3; k++) {
            size_t n = ext_sizes[k];
            memset(a, 0xff, n * sizeof(mp_limb_t));
            memset(b, 0xff, n * sizeof(mp_limb_t));
            mpn_mul_n(p, a, b, (mp_size_t)n);
            h_mul = fnv1a_limbs(h_mul, p, 2 * n);
            mpn_sqr(p, a, (mp_size_t)n);
            h_sqr = fnv1a_limbs(h_sqr, p, 2 * n);
        }

        printf("mul_hash=%016llx sqr_hash=%016llx\n",
               (unsigned long long)h_mul, (unsigned long long)h_sqr);
        free(a);
        free(b);
        free(p);
    }

    /* 2. Division across Knuth D -> Burnikel-Ziegler (even/odd/unnormalized/large-tail >= 128) */
    {
        const struct { size_t nn; size_t dn; } div_cases[] = {
            { 60, 2 }, { 96, 47 }, { 96, 48 }, { 120, 49 },
            { 200, 65 }, { 350, 97 }, { 500, 128 }, { 800, 255 },
            { 1600, 513 }, { 2500, 1200 }, { 150, 100 }, { 260, 180 },
            { 339, 200 }, { 429, 300 }, { 539, 190 }, { 900, 380 },
            { 3100, 768 }, { 3400, 800 }, { 4600, 1100 }
        };
        mp_limb_t *u = malloc(5000 * sizeof(mp_limb_t));
        mp_limb_t *d = malloc(1500 * sizeof(mp_limb_t));
        mp_limb_t *q = malloc(5000 * sizeof(mp_limb_t));
        mp_limb_t *r = malloc(1500 * sizeof(mp_limb_t));

        uint64_t h_div = 0xcbf29ce484222325ULL;
        for (size_t k = 0; k < sizeof(div_cases) / sizeof(div_cases[0]); k++) {
            size_t nn = div_cases[k].nn;
            size_t dn = div_cases[k].dn;
            fill_rand(u, nn);
            fill_rand(d, dn);
            if ((k & 1) == 0) {
                d[dn - 1] >>= (k % 19 + 1);
                if (d[dn - 1] == 0) d[dn - 1] = 1;
            }
            mpn_tdiv_qr(q, r, 0, u, (mp_size_t)nn, d, (mp_size_t)dn);
            h_div = fnv1a_limbs(h_div, q, nn - dn + 1);
            h_div = fnv1a_limbs(h_div, r, dn);
        }

        /* Adversarial Burnikel-Ziegler large-tail cases (rem_q >= 128, normalized d):
           - u_top == d_hi (0xFF..FF fill) with 1-step add-back
           - u_top < d_hi with rem_q < k and 2-step add-back */
        {
            const size_t dn = 200, rem_q = 140, k = dn - rem_q, nn = dn + rem_q;
            memset(d, 0xff, k * sizeof(mp_limb_t));
            memset(d + k, 0, (dn - k) * sizeof(mp_limb_t));
            d[dn - 1] = 1ULL << 63;
            memset(u, 0, nn * sizeof(mp_limb_t));
            memcpy(u + dn, d + k, rem_q * sizeof(mp_limb_t));
            mpn_tdiv_qr(q, r, 0, u, (mp_size_t)nn, d, (mp_size_t)dn);
            h_div = fnv1a_limbs(h_div, q, nn - dn + 1);
            h_div = fnv1a_limbs(h_div, r, dn);
        }
        {
            const size_t dn = 300, rem_q = 135, k = dn - rem_q, nn = dn + rem_q;
            memset(d, 0xff, k * sizeof(mp_limb_t));
            memset(d + k, 0, (dn - k) * sizeof(mp_limb_t));
            d[dn - 1] = 1ULL << 63;
            memset(u, 0, nn * sizeof(mp_limb_t));
            u[k + rem_q - 1] = 1ULL << 63;
            memset(u + k + rem_q, 0xff, (rem_q - 1) * sizeof(mp_limb_t));
            u[nn - 1] = (1ULL << 63) - 1ULL;
            mpn_tdiv_qr(q, r, 0, u, (mp_size_t)nn, d, (mp_size_t)dn);
            h_div = fnv1a_limbs(h_div, q, nn - dn + 1);
            h_div = fnv1a_limbs(h_div, r, dn);
        }

        printf("div_hash=%016llx\n", (unsigned long long)h_div);
        free(u);
        free(d);
        free(q);
        free(r);
    }

    /* 3. GCD / GCDEXT / invert across Basecase -> Lehmer -> HGCD */
    {
        const size_t g_sizes[] = { 2, 4, 8, 25, 79, 80, 81, 160, 400, 900 };
        mp_limb_t *u = malloc(920 * sizeof(mp_limb_t));
        mp_limb_t *v = malloc(920 * sizeof(mp_limb_t));
        mp_limb_t *uw = malloc(920 * sizeof(mp_limb_t));
        mp_limb_t *vw = malloc(920 * sizeof(mp_limb_t));
        mp_limb_t *g = malloc(920 * sizeof(mp_limb_t));
        mp_limb_t *s = malloc(924 * sizeof(mp_limb_t));

        uint64_t h_gcd = 0xcbf29ce484222325ULL;
        for (size_t k = 0; k < sizeof(g_sizes) / sizeof(g_sizes[0]); k++) {
            size_t n = g_sizes[k];
            fill_rand(u, n);
            fill_rand(v, n);
            /* Force u >= v and odd v[0] per mpn_gcd precondition */
            u[n - 1] |= (1ULL << 62);
            v[n - 1] &= ((1ULL << 61) - 1);
            if (v[n - 1] == 0) v[n - 1] = 1;
            v[0] |= 1;

            memcpy(uw, u, n * sizeof(mp_limb_t));
            memcpy(vw, v, n * sizeof(mp_limb_t));
            mp_size_t gn = mpn_gcd(g, uw, (mp_size_t)n, vw, (mp_size_t)n);
            h_gcd ^= (uint64_t)gn;
            h_gcd = fnv1a_limbs(h_gcd, g, (size_t)gn);

            if (n <= 400) {
                memcpy(uw, u, n * sizeof(mp_limb_t));
                memcpy(vw, v, n * sizeof(mp_limb_t));
                mp_size_t sn = 0;
                mp_size_t gne = mpn_gcdext(g, s, &sn, uw, (mp_size_t)n, vw, (mp_size_t)n);
                h_gcd ^= (uint64_t)(gne * 17 + sn);
                h_gcd = fnv1a_limbs(h_gcd, g, (size_t)gne);
                size_t slen = (size_t)(sn < 0 ? -sn : sn);
                h_gcd = fnv1a_limbs(h_gcd, s, slen);
            }
        }

        /* Large common factor + mpz_invert */
        mpz_t mz1, mz2, mzg, mzc, mzi;
        mpz_inits(mz1, mz2, mzg, mzc, mzi, NULL);
        fill_rand_mpz(mzc, 32);
        fill_rand_mpz(mz1, 48);
        fill_rand_mpz(mz2, 44);
        mpz_mul(mz1, mz1, mzc);
        mpz_mul(mz2, mz2, mzc);
        mpz_gcd(mzg, mz1, mz2);
        char *gstr = mpz_get_str(NULL, 16, mzg);
        h_gcd = fnv1a_bytes(h_gcd, (const unsigned char *)gstr, strlen(gstr));
        void (*ff)(void *, size_t);
        mp_get_memory_functions(NULL, NULL, &ff);
        ff(gstr, strlen(gstr) + 1);

        mpz_setbit(mz2, 0);
        if (mpz_invert(mzi, mz1, mz2) != 0) {
            char *istr = mpz_get_str(NULL, 16, mzi);
            h_gcd = fnv1a_bytes(h_gcd, (const unsigned char *)istr, strlen(istr));
            ff(istr, strlen(istr) + 1);
        }

        printf("gcd_hash=%016llx\n", (unsigned long long)h_gcd);
        mpz_clears(mz1, mz2, mzg, mzc, mzi, NULL);
        free(u);
        free(v);
        free(uw);
        free(vw);
        free(g);
        free(s);
    }

    /* 4. D&C string conversion across bases up to 3600 limbs (hits str_set_dc_min=128 & cached Barrett reciprocals) */
    {
        const int bases[] = { 2, 3, 7, 10, 16, 36, 62 };
        const size_t str_sizes[] = { 10, 31, 32, 33, 64, 127, 128, 129, 150, 600, 1500, 3600 };
        mp_limb_t *x = malloc(3600 * sizeof(mp_limb_t));
        mp_limb_t *xc = malloc(3600 * sizeof(mp_limb_t));
        mp_limb_t *back = malloc(3620 * sizeof(mp_limb_t));
        unsigned char *sbuf = malloc(260000);

        uint64_t h_str = 0xcbf29ce484222325ULL;
        for (size_t si = 0; si < sizeof(str_sizes) / sizeof(str_sizes[0]); si++) {
            size_t n = str_sizes[si];
            fill_rand(x, n);
            for (size_t bi = 0; bi < sizeof(bases) / sizeof(bases[0]); bi++) {
                int base = bases[bi];
                memcpy(xc, x, n * sizeof(mp_limb_t));
                size_t slen = mpn_get_str(sbuf, base, xc, (mp_size_t)n);
                h_str = fnv1a_bytes(h_str, sbuf, slen);
                mp_size_t bn = mpn_set_str(back, sbuf, slen, base);
                h_str ^= (uint64_t)bn;
                h_str = fnv1a_limbs(h_str, back, (size_t)bn);
            }
        }
        printf("str_hash=%016llx\n", (unsigned long long)h_str);
        free(x);
        free(xc);
        free(back);
        free(sbuf);
    }

    /* 5. Large Montgomery & binary mpz_powm */
    {
        mpz_t base, exp, mod, res;
        mpz_inits(base, exp, mod, res, NULL);
        uint64_t h_powm = 0xcbf29ce484222325ULL;
        const size_t limbs_list[] = { 2, 8, 16, 32, 64, 96, 128 };
        void (*ff)(void *, size_t);
        mp_get_memory_functions(NULL, NULL, &ff);

        for (size_t k = 0; k < sizeof(limbs_list) / sizeof(limbs_list[0]); k++) {
            size_t nl = limbs_list[k];
            fill_rand_mpz(mod, nl);
            mpz_setbit(mod, nl * 64 - 1);
            mpz_setbit(mod, 0); /* odd modulus */
            fill_rand_mpz(base, nl + 1);
            if (k == 2) mpz_neg(base, base);
            fill_rand_mpz(exp, nl);
            if (k == 1) mpz_set_ui(exp, 65537UL);
            mpz_powm(res, base, exp, mod);

            char *rstr = mpz_get_str(NULL, 16, res);
            h_powm = fnv1a_bytes(h_powm, (const unsigned char *)rstr, strlen(rstr));
            ff(rstr, strlen(rstr) + 1);
        }

        /* Even modulus + negative exponent + aliasing */
        fill_rand_mpz(mod, 8);
        mpz_clrbit(mod, 0);
        mpz_setbit(mod, 511);
        fill_rand_mpz(base, 8);
        mpz_setbit(base, 0);
        fill_rand_mpz(exp, 4);
        mpz_powm(res, base, exp, mod);
        char *estr = mpz_get_str(NULL, 16, res);
        h_powm = fnv1a_bytes(h_powm, (const unsigned char *)estr, strlen(estr));
        ff(estr, strlen(estr) + 1);

        mpz_setbit(mod, 0);
        mpz_neg(exp, exp);
        mpz_set(res, base);
        mpz_powm(res, res, exp, mod);
        char *nstr = mpz_get_str(NULL, 16, res);
        h_powm = fnv1a_bytes(h_powm, (const unsigned char *)nstr, strlen(nstr));
        ff(nstr, strlen(nstr) + 1);

        printf("powm_hash=%016llx\n", (unsigned long long)h_powm);
        mpz_clears(base, exp, mod, res, NULL);
    }

    /* 6. Large Jacobi & 2^64+1 divisor regression vs reference GMP */
    {
        mpz_t ja, jb, jc, jac, f1, f2;
        mpz_inits(ja, jb, jc, jac, f1, f2, NULL);

        /* Fuzzer counterexample: a * c with gcd(c, b) = 2^64 + 1 */
        mp_limb_t a_limbs[160];
        mp_limb_t b_limbs[160];
        mp_limb_t c_limbs[32];
        memset(a_limbs, 0, sizeof(a_limbs));
        a_limbs[40] = 0x191eb43cd668aec1ULL;
        a_limbs[41] = 0x637463840f3ed940ULL;
        a_limbs[42] = 0xe3f4bb0e8ae88a68ULL;
        a_limbs[43] = 0xae605acd1c79c689ULL;
        a_limbs[159] = 1;
        memset(b_limbs, 0, sizeof(b_limbs));
        b_limbs[0] = 1;
        b_limbs[159] = 1;
        memset(c_limbs, 0xff, sizeof(c_limbs));

        mpz_import(ja, 160, -1, sizeof(mp_limb_t), 0, 0, a_limbs);
        mpz_import(jb, 160, -1, sizeof(mp_limb_t), 0, 0, b_limbs);
        mpz_import(jc, 32, -1, sizeof(mp_limb_t), 0, 0, c_limbs);
        mpz_mul(jac, ja, jc);

        mpz_set_ui(f1, 1);
        mpz_mul_2exp(f1, f1, 64);
        mpz_add_ui(f1, f1, 1); /* 2^64 + 1 */
        mpz_mul_ui(f2, f1, 3);

        printf("jacobi=%d,%d,%d,%d\n",
               mpz_jacobi(ja, jb),
               mpz_jacobi(jc, jb),
               mpz_jacobi(jac, jb),
               mpz_jacobi(f2, f1));
        mpz_clears(ja, jb, jc, jac, f1, f2, NULL);
    }

    return 0;
}
