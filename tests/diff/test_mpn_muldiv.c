#include <gmp.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uint64_t rng_state = 0x0123456789abcdefULL;
static uint64_t next_u64(void) {
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static uint64_t edge_limb(int idx) {
    switch (idx) {
        case 0: return 0ULL;
        case 1: return 1ULL;
        case 2: return ~0ULL;
        case 3: return ~0ULL - 1;
        case 4: return 1ULL << 63;
        case 5: return (1ULL << 63) - 1;
        default: return next_u64();
    }
}

static void print_limbs(const char *tag, mp_limb_t extra, const mp_limb_t *p, mp_size_t n) {
    printf("%s:%016lx", tag, (unsigned long)extra);
    for (mp_size_t i = 0; i < n; i++) {
        printf(":%016lx", (unsigned long)p[i]);
    }
    putchar('\n');
}

int main(void) {
    mp_limb_t a[120], b[120], p[240], q[120], r[120];

    /* 1. mul_1, addmul_1, submul_1 (including in-place rp == s1p and max limbs) */
    for (int iter = 0; iter < 500; iter++) {
        mp_size_t n = 1 + (iter % 20);
        int mode = iter < 6 ? iter : 99;
        for (mp_size_t i = 0; i < n; i++) {
            a[i] = (mode < 6) ? edge_limb(mode) : (mp_limb_t)next_u64();
            r[i] = (mode < 6) ? edge_limb(5 - mode) : (mp_limb_t)next_u64();
        }
        mp_limb_t s2 = (iter < 6) ? edge_limb(iter) : (mp_limb_t)next_u64();

        mp_limb_t c_m = mpn_mul_1(p, a, n, s2);
        mp_limb_t r_orig[20];
        memcpy(r_orig, r, (size_t)n * sizeof(mp_limb_t));
        mp_limb_t c_am = mpn_addmul_1(r, a, n, s2);
        mp_limb_t c_sm = mpn_submul_1(r, a, n, s2);
        if (c_am != c_sm || mpn_cmp(r, r_orig, n) != 0) {
            printf("MISMATCH addmul/submul roundtrip iter=%d\n", iter);
            return 1;
        }
        if (iter < 25 || iter % 50 == 0) {
            print_limbs("m1", c_m, p, n);
            memcpy(r, r_orig, (size_t)n * sizeof(mp_limb_t));
            mp_limb_t c1 = mpn_addmul_1(r, a, n, s2);
            print_limbs("am1", c1, r, n);
            memcpy(r, r_orig, (size_t)n * sizeof(mp_limb_t));
            mp_limb_t c2 = mpn_submul_1(r, a, n, s2);
            print_limbs("sm1", c2, r, n);
        }

        /* in-place rp == s1p */
        memcpy(q, a, (size_t)n * sizeof(mp_limb_t));
        mp_limb_t ci = mpn_mul_1(q, q, n, s2);
        if (ci != c_m || mpn_cmp(q, p, n) != 0) return 1;
    }

    /* 2. mul_n, mul, sqr */
    for (int iter = 0; iter < 300; iter++) {
        mp_size_t n1 = 1 + (iter % 60);
        mp_size_t n2 = 1 + ((iter * 7) % n1);
        for (mp_size_t i = 0; i < n1; i++) a[i] = (iter < 6) ? edge_limb(iter) : (mp_limb_t)next_u64();
        for (mp_size_t i = 0; i < n2; i++) b[i] = (iter < 6) ? edge_limb(5 - iter) : (mp_limb_t)next_u64();

        mp_limb_t top = mpn_mul(p, a, n1, b, n2);
        if (iter < 20 || iter % 40 == 0) print_limbs("mul", top, p, n1 + n2);

        mpn_sqr(p, a, n1);
        mpn_mul_n(q, a, a, n1); /* test s1p == s2p alias */
        if (mpn_cmp(p, q, 2 * n1) != 0) {
            printf("MISMATCH sqr vs mul_n(a,a)\n");
            return 1;
        }
        if (iter < 20 || iter % 40 == 0) print_limbs("sqr", 0, p, 2 * n1);
    }

    /* 3. tdiv_qr: Knuth add-back trigger + dn==1 + nn==dn + multi-limb up to 100x50 */
    {
        const mp_limb_t d_ab[3] = {~0ULL, 0ULL, (1ULL << 63) + 1ULL};
        const mp_limb_t n_ab[4] = {~0ULL, ~0ULL - 2ULL, (1ULL << 63) - 1ULL, 1ULL << 63};
        mpn_tdiv_qr(q, r, 0, n_ab, 4, d_ab, 3);
        print_limbs("ab_q", 0, q, 2);
        print_limbs("ab_r", 0, r, 3);
    }

    for (int iter = 0; iter < 550; iter++) {
        mp_size_t dn = (iter < 40) ? 1 : (1 + (iter % 50));
        mp_size_t nn = dn + ((iter % 7 == 0) ? 0 : (iter % 51));
        if (nn > 100) nn = 100;

        for (mp_size_t i = 0; i < nn; i++) a[i] = (iter < 6) ? edge_limb(iter) : (mp_limb_t)next_u64();
        for (mp_size_t i = 0; i < dn; i++) b[i] = (mp_limb_t)next_u64();
        if (b[dn - 1] == 0) b[dn - 1] = 1;
        if (iter % 4 == 1) b[dn - 1] |= (1ULL << 63);      /* shift = 0 */
        else if (iter % 4 == 2) b[dn - 1] &= 1ULL;         /* shift = 63 */
        else if (iter % 4 == 3) b[dn - 1] &= 0xffffffffULL;/* shift >= 32 */
        if (b[dn - 1] == 0) b[dn - 1] = 1;

        mpn_tdiv_qr(q, r, 0, a, nn, b, dn);
        if (iter < 25 || iter % 55 == 0) {
            print_limbs("td_q", 0, q, nn - dn + 1);
            print_limbs("td_r", 0, r, dn);
        }

        /* Self-check Q * D + R == N */
        if (nn - dn + 1 >= dn) {
            mpn_mul(p, q, nn - dn + 1, b, dn);
        } else {
            mpn_mul(p, b, dn, q, nn - dn + 1);
        }
        mp_limb_t c = mpn_add(p, p, nn + 1, r, dn);
        if (c != 0 || p[nn] != 0 || mpn_cmp(p, a, nn) != 0) {
            printf("MISMATCH tdiv identity iter=%d\n", iter);
            return 1;
        }
    }

    /* 4. divrem_1 (qxn=0,1,2,5), divmod_1, mod_1, divexact_by3, divexact_by3c */
    const mp_size_t qxns[] = {0, 1, 2, 5};
    for (int iter = 0; iter < 300; iter++) {
        mp_size_t n = 1 + (iter % 25);
        for (mp_size_t i = 0; i < n; i++) a[i] = (mp_limb_t)next_u64();
        mp_limb_t d = (mp_limb_t)next_u64();
        if (d == 0) d = 1;
        mp_size_t qxn = qxns[iter % 4];

        mp_limb_t rem_dr = mpn_divrem_1(q, qxn, a, n, d);
        mp_limb_t rem_dm = mpn_divmod_1(r, a, n, d);
        mp_limb_t rem_m = mpn_mod_1(a, n, d);
        if (qxn == 0 && (rem_dr != rem_dm || rem_dr != rem_m || mpn_cmp(q, r, n) != 0)) {
            printf("MISMATCH divrem/divmod/mod1\n");
            return 1;
        }
        if (iter < 24 || iter % 50 == 0) {
            print_limbs("dr1", rem_dr, q, n + qxn);
            printf("m1_rem=%016lx\n", (unsigned long)rem_m);
        }

        mp_limb_t c_in = (mp_limb_t)(iter % 3);
        mp_limb_t c_out0 = mpn_divexact_by3(q, a, n);
        mp_limb_t c_outc = mpn_divexact_by3c(r, a, n, c_in);
        if (iter < 24 || iter % 40 == 0) {
            print_limbs("d3", c_out0, q, n);
            print_limbs("d3c", c_outc, r, n);
        }
    }

    /* 5. mpn_divrem (normalized divisor, qxn=0,1,3, both dn==1 and dn>=2) */
    for (int iter = 0; iter < 160; iter++) {
        mp_size_t dn = (iter < 30) ? 1 : (2 + (iter % 20));
        mp_size_t nn = dn + (iter % 15);
        mp_size_t qxn = (iter % 4 == 0) ? 0 : (iter % 4);
        mp_limb_t np_copy[64], orig[64];

        for (mp_size_t i = 0; i < nn; i++) {
            a[i] = (mp_limb_t)next_u64();
            np_copy[i] = a[i];
            orig[i] = a[i];
        }
        for (mp_size_t i = 0; i < dn; i++) b[i] = (mp_limb_t)next_u64();
        b[dn - 1] |= (1ULL << 63); /* MSB must be set for mpn_divrem */

        mp_size_t low_q = qxn + nn - dn;
        mp_limb_t q_hi = mpn_divrem(q, qxn, np_copy, nn, b, dn);
        if (iter < 20 || iter % 32 == 0) {
            print_limbs("dr_q", q_hi, q, low_q);
            print_limbs("dr_r", 0, np_copy, dn);
        }

        /* Self-check for qxn == 0: q_full * b + r == orig */
        if (qxn == 0) {
            q[low_q] = q_hi;
            if (low_q + 1 >= dn) {
                mpn_mul(p, q, low_q + 1, b, dn);
            } else {
                mpn_mul(p, b, dn, q, low_q + 1);
            }
            mp_limb_t c = mpn_add(p, p, nn + 1, np_copy, dn);
            if (c != 0 || p[nn] != 0 || mpn_cmp(p, orig, nn) != 0) {
                printf("MISMATCH mpn_divrem identity iter=%d\n", iter);
                return 1;
            }
        }
    }

    return 0;
}
