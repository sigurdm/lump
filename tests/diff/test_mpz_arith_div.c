#include <gmp.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rng_state = 0x3141592653589793ULL;
static uint64_t next_u64(void) {
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void rand_mpz(mpz_ptr x, int max_limbs, int allow_neg) {
    int n = (int)(next_u64() % (uint64_t)(max_limbs + 1));
    if (n == 0) {
        mpz_set_ui(x, 0);
        return;
    }
    mp_ptr p = mpz_limbs_write(x, n);
    for (int i = 0; i < n; i++) p[i] = (mp_limb_t)next_u64();
    if (p[n - 1] == 0) p[n - 1] = 1;
    int neg = allow_neg && (next_u64() & 1);
    mpz_limbs_finish(x, neg ? -n : n);
}

#define NORM_CMP(v) (((v) > 0) - ((v) < 0))

static void print_z(const char *tag, mpz_srcptr x) {
    char *s = mpz_get_str(NULL, 16, x);
    printf("%s:%s\n", tag, s);
    free(s);
}

int main(void) {
    mpz_t a, b, c, q, r, t;
    mpz_inits(a, b, c, q, r, t, NULL);

    /* 1. add / sub / mul / addmul / submul / mul_2exp / neg / abs + aliasing */
    for (int iter = 0; iter < 150; iter++) {
        rand_mpz(a, 10, 1);
        rand_mpz(b, 10, 1);
        rand_mpz(c, 10, 1);
        unsigned long u = (unsigned long)next_u64();
        long s = (iter == 0) ? LONG_MIN : (long)next_u64();

        mpz_add(r, a, b);
        mpz_set(t, a); mpz_add(t, t, b);
        if (mpz_cmp(r, t) != 0) return 1;
        if (iter < 15 || iter % 15 == 0) print_z("add", r);

        mpz_sub(r, a, b);
        mpz_set(t, b); mpz_sub(t, a, t);
        if (mpz_cmp(r, t) != 0) return 1;
        if (iter < 15 || iter % 15 == 0) print_z("sub", r);

        mpz_add_ui(r, a, u); if (iter < 12) print_z("add_ui", r);
        mpz_sub_ui(r, a, u); if (iter < 12) print_z("sub_ui", r);
        mpz_ui_sub(r, u, a); if (iter < 12) print_z("ui_sub", r);

        mpz_mul(r, a, b);
        mpz_set(t, a); mpz_mul(t, t, b);
        if (mpz_cmp(r, t) != 0) return 1;
        mpz_mul(t, a, a);
        mpz_set(q, a); mpz_mul(q, q, q);
        if (mpz_cmp(t, q) != 0) return 1;
        if (iter < 15 || iter % 15 == 0) print_z("mul", r);

        mpz_mul_si(r, a, s); if (iter < 12) print_z("mul_si", r);
        mpz_mul_ui(r, a, u); if (iter < 12) print_z("mul_ui", r);

        mpz_set(r, c); mpz_addmul(r, a, b); if (iter < 12) print_z("am", r);
        mpz_set(r, c); mpz_addmul_ui(r, a, u); if (iter < 12) print_z("amu", r);
        mpz_set(r, c); mpz_submul(r, a, b); if (iter < 12) print_z("sm", r);
        mpz_set(r, c); mpz_submul_ui(r, a, u); if (iter < 12) print_z("smu", r);

        mp_bitcnt_t sh = (mp_bitcnt_t)(iter % 135);
        mpz_mul_2exp(r, a, sh);
        mpz_set(t, a); mpz_mul_2exp(t, t, sh);
        if (mpz_cmp(r, t) != 0) return 1;
        if (iter < 12) print_z("m2e", r);

        mpz_neg(t, a);
        mpz_abs(q, a);
        if (iter < 10) {
            printf("cmp=%d cmpabs=%d sgn=%d cmp_si=%d cmp_ui=%d cmpabs_ui=%d\n",
                   NORM_CMP(mpz_cmp(a, b)), NORM_CMP(mpz_cmpabs(a, b)), mpz_sgn(a),
                   NORM_CMP(mpz_cmp_si(a, s)), NORM_CMP(mpz_cmp_ui(a, u)), NORM_CMP(mpz_cmpabs_ui(a, u)));
        }
    }

    /* cmp_d / cmpabs_d */
    const double cmp_ds[] = {0.0, -0.0, 0.5, -0.5, 1.0, -1.0, (double)(1ULL << 53),
                             -1e30, 1e100, INFINITY, -INFINITY};
    for (int i = 0; i < 6; i++) {
        if (i == 0) mpz_set_ui(a, 0);
        else if (i == 1) mpz_set_si(a, -1);
        else if (i == 2) mpz_set_ui(a, (1ULL << 53) + 1ULL);
        else if (i == 3) mpz_set_si(a, -((long)(1ULL << 53) + 1));
        else { mpz_set_ui(a, 1); mpz_mul_2exp(a, a, 332); }
        for (size_t j = 0; j < sizeof(cmp_ds) / sizeof(cmp_ds[0]); j++) {
            printf("cmpd[%d,%zu]=%d:%d\n", i, j, NORM_CMP(mpz_cmp_d(a, cmp_ds[j])), NORM_CMP(mpz_cmpabs_d(a, cmp_ds[j])));
        }
    }

    /* 2. All 27 tdiv / fdiv / cdiv + mod + divexact + divisible + congruent */
    const mp_bitcnt_t shifts[] = {0, 1, 63, 64, 65, 130, 500};
    for (int iter = 0; iter < 120; iter++) {
        rand_mpz(a, 10, 1);
        do { rand_mpz(b, 6, 1); } while (mpz_sgn(b) == 0);
        if (iter % 10 == 0 && mpz_sgn(a) != 0) mpz_set(b, a);
        if (iter % 10 == 5 && mpz_sgn(a) != 0) mpz_neg(b, a);

        unsigned long du = (unsigned long)next_u64();
        if (du == 0) du = 1;

        /* tdiv */
        mpz_tdiv_qr(q, r, a, b);
        mpz_tdiv_q(t, a, b); if (mpz_cmp(q, t) != 0) return 1;
        mpz_tdiv_r(t, a, b); if (mpz_cmp(r, t) != 0) return 1;
        /* alias q == a, r == b */
        mpz_set(t, a); mpz_tdiv_q(t, t, b); if (mpz_cmp(t, q) != 0) return 1;
        mpz_set(t, b); mpz_tdiv_r(t, a, t); if (mpz_cmp(t, r) != 0) return 1;
        if (iter < 12 || iter % 20 == 0) { print_z("tq", q); print_z("tr", r); }

        /* fdiv */
        mpz_fdiv_qr(q, r, a, b);
        mpz_fdiv_q(t, a, b); if (mpz_cmp(q, t) != 0) return 1;
        mpz_fdiv_r(t, a, b); if (mpz_cmp(r, t) != 0) return 1;
        mpz_set(t, b); mpz_fdiv_qr(t, c, a, t); if (mpz_cmp(t, q) != 0 || mpz_cmp(c, r) != 0) return 1;
        if (iter < 12 || iter % 20 == 0) { print_z("fq", q); print_z("fr", r); }

        /* cdiv */
        mpz_cdiv_qr(q, r, a, b);
        mpz_cdiv_q(t, a, b); if (mpz_cmp(q, t) != 0) return 1;
        mpz_cdiv_r(t, a, b); if (mpz_cmp(r, t) != 0) return 1;
        if (iter < 12 || iter % 20 == 0) { print_z("cq", q); print_z("cr", r); }

        /* _ui variants */
        unsigned long rt = mpz_tdiv_qr_ui(q, r, a, du);
        if (mpz_tdiv_q_ui(t, a, du) != rt || mpz_cmp(t, q) != 0) return 1;
        if (mpz_tdiv_r_ui(t, a, du) != rt || mpz_cmp(t, r) != 0) return 1;
        if (mpz_tdiv_ui(a, du) != rt) return 1;

        unsigned long rf = mpz_fdiv_qr_ui(q, r, a, du);
        if (mpz_fdiv_q_ui(t, a, du) != rf || mpz_cmp(t, q) != 0) return 1;
        if (mpz_fdiv_r_ui(t, a, du) != rf || mpz_cmp(t, r) != 0) return 1;
        if (mpz_fdiv_ui(a, du) != rf) return 1;
        if (mpz_mod_ui(t, a, du) != rf || mpz_cmp(t, r) != 0) return 1;

        unsigned long rc = mpz_cdiv_qr_ui(q, r, a, du);
        if (mpz_cdiv_q_ui(t, a, du) != rc || mpz_cmp(t, q) != 0) return 1;
        if (mpz_cdiv_r_ui(t, a, du) != rc || mpz_cmp(t, r) != 0) return 1;
        if (mpz_cdiv_ui(a, du) != rc) return 1;
        if (iter < 12) printf("ui_rem:%lu:%lu:%lu\n", rt, rf, rc);

        /* mod and 2exp */
        mpz_mod(r, a, b);
        if (iter < 12) print_z("mod", r);

        mp_bitcnt_t sh = shifts[iter % 7];
        mpz_tdiv_q_2exp(q, a, sh); mpz_tdiv_r_2exp(r, a, sh);
        if (iter < 10) { print_z("t2q", q); print_z("t2r", r); }
        mpz_fdiv_q_2exp(q, a, sh); mpz_fdiv_r_2exp(r, a, sh);
        if (iter < 10) { print_z("f2q", q); print_z("f2r", r); }
        mpz_cdiv_q_2exp(q, a, sh); mpz_cdiv_r_2exp(r, a, sh);
        if (iter < 10) { print_z("c2q", q); print_z("c2r", r); }

        /* divexact, divisible_p, congruent_p */
        mpz_mul(c, a, b);
        mpz_divexact(q, c, b);
        if (mpz_cmp(q, a) != 0) return 1;
        mpz_mul_ui(c, a, du);
        mpz_divexact_ui(q, c, du);
        if (mpz_cmp(q, a) != 0) return 1;

        printf("div:%d:%d:%d:cong:%d:%d:%d\n",
               mpz_divisible_p(a, b), mpz_divisible_ui_p(a, du), mpz_divisible_2exp_p(a, sh),
               mpz_congruent_p(a, c, b), mpz_congruent_ui_p(a, (unsigned long)iter, du),
               mpz_congruent_2exp_p(a, c, sh));
    }

    /* Zero divisor edge cases for divisible_p / congruent_p */
    mpz_set_ui(a, 0); mpz_set_ui(b, 5); mpz_set_ui(c, 5);
    printf("zdiv:%d:%d:%d:%d:%d:%d\n",
           mpz_divisible_p(a, a), mpz_divisible_p(b, a),
           mpz_divisible_ui_p(a, 0), mpz_divisible_ui_p(b, 0),
           mpz_congruent_p(b, c, a), mpz_congruent_ui_p(b, 5, 0));

    mpz_clears(a, b, c, q, r, t, NULL);
    return 0;
}
