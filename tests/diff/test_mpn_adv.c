#include <gmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rng_state = 0xa5a55a5a01234567ULL;
static uint64_t next_u64(void) {
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void print_limbs(const char *tag, long extra, const mp_limb_t *p, mp_size_t n) {
    printf("%s:%ld", tag, extra);
    for (mp_size_t i = 0; i < n; i++) {
        printf(":%016lx", (unsigned long)p[i]);
    }
    putchar('\n');
}

int main(void) {
    mp_limb_t a[64], b[64], g[64], s[64], r[64], root[64], rem[64], tmp[512];

    /* 1. sqrtrem & perfect_square_p */
    {
        /* Boundary cases: 1, ~0ULL, 2-limb max, exact squares */
        mp_limb_t cases[4][2] = {
            {1ULL, 0},
            {~0ULL, 0},
            {~0ULL, ~0ULL},
            {0ULL, 1ULL},
        };
        mp_size_t lens[4] = {1, 1, 2, 2};
        for (int i = 0; i < 4; i++) {
            mp_size_t rn = mpn_sqrtrem(root, rem, cases[i], lens[i]);
            mp_size_t rn_null = mpn_sqrtrem(root, NULL, cases[i], lens[i]);
            if (rn != rn_null) return 1;
            print_limbs("sq_edge", (long)rn, root, (lens[i] + 1) / 2);
            if (rn > 0) print_limbs("sq_erem", (long)rn, rem, rn);
            printf("psq=%d\n", mpn_perfect_square_p(cases[i], lens[i]));
        }
    }

    for (int iter = 0; iter < 200; iter++) {
        mp_size_t n = 1 + (iter % 30);
        if (iter % 3 == 0) {
            /* Construct exact square or s^2 +/- 1 */
            mp_size_t half = (n + 1) / 2;
            for (mp_size_t i = 0; i < half; i++) tmp[i] = (mp_limb_t)next_u64();
            if (tmp[half - 1] == 0) tmp[half - 1] = 1;
            mpn_sqr(a, tmp, half);
            mp_size_t an = 2 * half;
            while (an > 1 && a[an - 1] == 0) an--;
            if (iter % 6 == 3) mpn_sub_1(a, a, an, 1);
            else if (iter % 9 == 6) mpn_add_1(a, a, an, 1);
            while (an > 1 && a[an - 1] == 0) an--;
            n = an;
        } else {
            for (mp_size_t i = 0; i < n; i++) a[i] = (mp_limb_t)next_u64();
            if (a[n - 1] == 0) a[n - 1] = 1;
        }
        mp_size_t rn = mpn_sqrtrem(root, rem, a, n);
        int psq = mpn_perfect_square_p(a, n);
        if ((rn == 0) != (psq != 0)) {
            printf("MISMATCH sqrtrem vs perfect_square_p iter=%d\n", iter);
            return 1;
        }
        if (iter < 20 || iter % 25 == 0) {
            print_limbs("sqrt_r", (long)rn, root, (n + 1) / 2);
            if (rn > 0) print_limbs("sqrt_rem", (long)rn, rem, rn);
        }
    }

    /* 2. gcd_1, gcd, gcdext */
    {
        /* Specific edge cases for gcdext */
        const mp_limb_t edges[][2] = {
            {3, 2}, {2, 3}, {1, 2}, {2, 2}, {6, 2}, {4, 2}, {7, 5}, {5, 7},
        };
        for (int i = 0; i < 8; i++) {
            mp_limb_t u1 = edges[i][0], v1 = edges[i][1];
            mp_size_t sn = 0;
            mp_size_t gn = mpn_gcdext(g, s, &sn, &u1, 1, &v1, 1);
            print_limbs("ge_edge", (long)(gn * 100 + sn), g, gn);
            if (sn != 0) print_limbs("ge_es", (long)sn, s, sn < 0 ? -sn : sn);
        }
    }

    for (int iter = 0; iter < 200; iter++) {
        mp_size_t un = 1 + (iter % 20);
        mp_size_t vn = 1 + ((iter * 3) % un);
        for (mp_size_t i = 0; i < un; i++) a[i] = (mp_limb_t)next_u64();
        for (mp_size_t i = 0; i < vn; i++) b[i] = (mp_limb_t)next_u64();
        if (a[un - 1] == 0) a[un - 1] = 1;
        if (b[vn - 1] == 0) b[vn - 1] = 1;

        mp_limb_t ylimb = (mp_limb_t)next_u64() | 1;
        mp_limb_t g1 = mpn_gcd_1(a, un, ylimb);
        if (iter < 20 || iter % 30 == 0) printf("gcd1=%016lx\n", (unsigned long)g1);

        /* gcd requires U >= V and V odd */
        mp_limb_t u_copy[20], v_copy[20];
        memcpy(u_copy, a, (size_t)un * sizeof(mp_limb_t));
        memcpy(v_copy, b, (size_t)vn * sizeof(mp_limb_t));
        v_copy[0] |= 1;
        if (un == vn && mpn_cmp(u_copy, v_copy, un) < 0) {
            mp_limb_t t[20];
            memcpy(t, u_copy, (size_t)un * sizeof(mp_limb_t));
            memcpy(u_copy, v_copy, (size_t)un * sizeof(mp_limb_t));
            memcpy(v_copy, t, (size_t)un * sizeof(mp_limb_t));
        }
        mp_size_t gn_gcd = mpn_gcd(g, u_copy, un, v_copy, vn);
        if (iter < 20 || iter % 30 == 0) print_limbs("gcd", (long)gn_gcd, g, gn_gcd);

        /* gcdext */
        memcpy(u_copy, a, (size_t)un * sizeof(mp_limb_t));
        memcpy(v_copy, b, (size_t)vn * sizeof(mp_limb_t));
        mp_size_t sn = 0;
        mp_size_t gn_ext = mpn_gcdext(g, s, &sn, u_copy, un, v_copy, vn);
        if (iter < 20 || iter % 30 == 0) {
            print_limbs("gcdext_g", (long)gn_ext, g, gn_ext);
            print_limbs("gcdext_s", (long)sn, s, sn < 0 ? -sn : sn);
        }
    }

    /* 3. get_str, set_str, sizeinbase */
    const int bases[] = {2, 3, 7, 8, 10, 16, 36, 62, 64, 100, 256};
    unsigned char strbuf[2048];
    for (int bi = 0; bi < 11; bi++) {
        int base = bases[bi];
        /* Zero case (s1n == 0) */
        size_t zlen = mpn_get_str(strbuf, base, a, 0);
        printf("gstr_z base=%d len=%zu d0=%u\n", base, zlen, (unsigned)strbuf[0]);
        mp_size_t zrn = mpn_set_str(r, strbuf, zlen, base);
        printf("sstr_z base=%d rn=%ld\n", base, (long)zrn);

        for (int iter = 0; iter < 15; iter++) {
            mp_size_t n = 1 + (iter % 18);
            for (mp_size_t i = 0; i < n; i++) a[i] = (mp_limb_t)next_u64();
            if (a[n - 1] == 0) a[n - 1] = 1;
            memcpy(b, a, (size_t)n * sizeof(mp_limb_t));

            size_t est = mpn_sizeinbase(a, n, base);
            size_t slen = mpn_get_str(strbuf, base, b, n);
            if ((base & (base - 1)) == 0) {
                if (est != slen) {
                    printf("MISMATCH pow2 sizeinbase base=%d est=%zu slen=%zu\n", base, est, slen);
                    return 1;
                }
            } else {
                if (est < slen || est > slen + 1) {
                    printf("MISMATCH sizeinbase bounds base=%d est=%zu slen=%zu\n", base, est, slen);
                    return 1;
                }
            }

            /* Print digits */
            printf("gstr base=%d len=%zu:", base, slen);
            for (size_t k = 0; k < slen; k++) printf("%02x", strbuf[k]);
            putchar('\n');

            /* Roundtrip with leading zero bytes */
            unsigned char padded[2060];
            padded[0] = 0;
            padded[1] = 0;
            memcpy(padded + 2, strbuf, slen);
            mp_size_t rn = mpn_set_str(r, padded, slen + 2, base);
            if (rn != n || mpn_cmp(r, a, n) != 0) {
                printf("MISMATCH set_str roundtrip base=%d\n", base);
                return 1;
            }
        }
    }

    /* 4. cnd_* and sec_* functions */
    const mp_limb_t cnds[] = {0, 1, 2, ~0ULL};
    for (int iter = 0; iter < 60; iter++) {
        mp_size_t n = 1 + (iter % 6);
        for (mp_size_t i = 0; i < n; i++) {
            a[i] = (mp_limb_t)next_u64();
            b[i] = (mp_limb_t)next_u64();
        }
        mp_limb_t cnd = cnds[iter % 4];
        mp_limb_t c1 = mpn_cnd_add_n(cnd, r, a, b, n);
        print_limbs("cnd_add", (long)c1, r, n);
        mp_limb_t c2 = mpn_cnd_sub_n(cnd, r, a, b, n);
        print_limbs("cnd_sub", (long)c2, r, n);

        mp_limb_t sa[6], sb[6];
        memcpy(sa, a, (size_t)n * sizeof(mp_limb_t));
        memcpy(sb, b, (size_t)n * sizeof(mp_limb_t));
        mpn_cnd_swap(cnd, sa, sb, n);
        print_limbs("cnd_swa", 0, sa, n);
        print_limbs("cnd_swb", 0, sb, n);

        /* sec_add_1 / sec_sub_1 / sec_mul / sec_sqr / sec_tabselect */
        mp_limb_t limb = (mp_limb_t)next_u64();
        mp_limb_t *itp = malloc((size_t)(mpn_sec_add_1_itch(n) + 4) * sizeof(mp_limb_t));
        mp_limb_t ca1 = mpn_sec_add_1(r, a, n, limb, itp);
        free(itp);
        print_limbs("sec_a1", (long)ca1, r, n);
        itp = malloc((size_t)(mpn_sec_sub_1_itch(n) + 4) * sizeof(mp_limb_t));
        mp_limb_t cb1 = mpn_sec_sub_1(r, a, n, limb, itp);
        free(itp);
        print_limbs("sec_s1", (long)cb1, r, n);

        mp_size_t bn = 1 + (iter % n);
        itp = malloc((size_t)(mpn_sec_mul_itch(n, bn) + 4) * sizeof(mp_limb_t));
        mpn_sec_mul(tmp, a, n, b, bn, itp);
        free(itp);
        print_limbs("sec_mul", 0, tmp, n + bn);
        itp = malloc((size_t)(mpn_sec_sqr_itch(n) + 4) * sizeof(mp_limb_t));
        mpn_sec_sqr(tmp, a, n, itp);
        free(itp);
        print_limbs("sec_sqr", 0, tmp, 2 * n);

        mp_limb_t tab[32];
        for (int k = 0; k < 4 * (int)n; k++) tab[k] = (mp_limb_t)next_u64();
        mp_size_t which = iter % 4;
        mpn_sec_tabselect(r, tab, n, 4, which);
        print_limbs("tabsel", (long)which, r, n);
    }

    /* sec_div_qr, sec_div_r, sec_powm, sec_invert */
    for (int iter = 0; iter < 50; iter++) {
        mp_size_t dn = 1 + (iter % 5);
        mp_size_t nn = dn + (iter % 5);
        for (mp_size_t i = 0; i < nn; i++) a[i] = (mp_limb_t)next_u64();
        for (mp_size_t i = 0; i < dn; i++) b[i] = (mp_limb_t)next_u64();
        b[0] |= 1; /* odd modulus for powm/invert too */
        if (b[dn - 1] == 0) b[dn - 1] = 1;

        mp_limb_t num_copy[16];
        memcpy(num_copy, a, (size_t)nn * sizeof(mp_limb_t));
        mp_limb_t *tp = malloc((size_t)(mpn_sec_div_qr_itch(nn, dn) + 4) * sizeof(mp_limb_t));
        mp_limb_t q_top = mpn_sec_div_qr(s, num_copy, nn, b, dn, tp);
        free(tp);
        print_limbs("sec_dqr_q", (long)q_top, s, nn - dn);
        print_limbs("sec_dqr_r", 0, num_copy, dn);

        memcpy(num_copy, a, (size_t)nn * sizeof(mp_limb_t));
        tp = malloc((size_t)(mpn_sec_div_r_itch(nn, dn) + 4) * sizeof(mp_limb_t));
        mpn_sec_div_r(num_copy, nn, b, dn, tp);
        free(tp);
        print_limbs("sec_dr", 0, num_copy, dn);

        /* sec_powm */
        mp_size_t exp_limbs = 1 + (iter % 3);
        mp_limb_t e[3];
        for (mp_size_t i = 0; i < exp_limbs; i++) e[i] = (mp_limb_t)next_u64();
        mp_bitcnt_t enb = (mp_bitcnt_t)(1 + (iter % (int)(exp_limbs * 64)));
        mp_size_t b_len = 1 + (iter % 6);
        tp = malloc((size_t)(mpn_sec_powm_itch(b_len, enb, dn) + 4) * sizeof(mp_limb_t));
        mpn_sec_powm(r, a, b_len, e, enb, b, dn, tp);
        free(tp);
        print_limbs("sec_powm", 0, r, dn);

        /* sec_invert (0 <= A < M) */
        mp_limb_t inv_in[8];
        memcpy(inv_in, a, (size_t)dn * sizeof(mp_limb_t));
        /* Reduce inv_in < b */
        mpn_tdiv_qr(tmp, inv_in, 0, a, dn, b, dn);
        if (iter % 7 == 0) memset(inv_in, 0, (size_t)dn * sizeof(mp_limb_t)); /* non-invertible 0 */
        mp_bitcnt_t nbcnt = (mp_bitcnt_t)(2 * dn * GMP_NUMB_BITS);
        tp = malloc((size_t)(mpn_sec_invert_itch(dn) + 4) * sizeof(mp_limb_t));
        int ok = mpn_sec_invert(r, inv_in, b, dn, nbcnt, tp);
        free(tp);
        if (ok) {
            print_limbs("sec_inv", (long)ok, r, dn);
        } else {
            printf("sec_inv:%d\n", ok);
        }
    }

    return 0;
}
